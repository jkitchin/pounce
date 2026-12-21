//! Column elimination for the HSDE's KKT: the normal equations of a wide LP
//! (gh#1407).
//!
//! The HSDE factors one symmetric indefinite matrix per iteration, laid out
//! `[x | y | z]`:
//!
//! ```text
//!     K = [ H  Bᵀ ]      H = P + δ_w I + Σ_bounds z/s
//!         [ B  C  ]      B = (A; G_kept),  C = −(δ_c I, S/Z + δ I)
//! ```
//!
//! Once the bound rows are folded onto `H` (`RowElim`, gh#1243) an LP's `H`
//! is a positive diagonal, so every column of it can be pivoted on exactly,
//! leaving `S = C − B H⁻¹ Bᵀ` on the rows alone. On a wide LP (columns ≫
//! rows) that is a far smaller matrix: 800 rows instead of 100 800 on the
//! set-partitioning model of gh#1407, where the ordering of the augmented
//! matrix alone cost a quarter of the solve.
//!
//! What the driver relies on:
//!
//! * **The step is the same.** The elimination is block Gaussian elimination
//!   on `K` ([`Reduced::solve`]), and iterative refinement still measures its
//!   residual on the full `K` ([`KktStructure::matvec`]).
//! * **The inertia test is the same.** By Haynsworth's formula
//!   `In(K) = In(H_elim) + In(S)`, and an eliminated pivot is positive by
//!   construction (checked at every factorization), so the reduced factor
//!   has exactly as many negative eigenvalues as the augmented one.
//! * **It is abandoned, not repaired.** `S` squares the conditioning of `B`,
//!   so it can break down where `K` does not. The first singular factor,
//!   wrong inertia or unrefinable solve makes the driver switch to the
//!   augmented factorization at the *same* regularization, for the rest of
//!   the solve, before anything is escalated ([`KktFactor::is_reduced`]).
//!
//! Not every column is eliminated. One stays in the factored matrix when it
//! has an off-diagonal `P` entry (`H` is not diagonal there), when nothing
//! but the regularization is on its diagonal (a free column, or one whose
//! bound rows were not folded: `1/H` would be `1e10`), or when it is much
//! denser than the rest (it alone would fill `S`). The algebra above holds
//! for any subset.

use crate::KktColElim;
use crate::cones::{CompositeCone, ConeKind};
use crate::ipm::KktStructure;
use pounce_common::types::{Index, Number};
use pounce_linsol::{Factorization, FactorizationError, SparseSymLinearSolverInterface};

/// `Auto`: fewest eliminated columns worth it. Below this the augmented
/// factorization is already cheap, and leaving small models on it keeps
/// their trajectories where they were.
const AUTO_MIN_COLS: usize = 2000;
/// `Auto`: eliminated columns per row of the reduced matrix.
const AUTO_MIN_ASPECT: usize = 4;
/// `Auto`: most entries `S` may have, relative to the matrix it replaces.
const AUTO_MAX_FILL: f64 = 1.0;
/// The same when `S` is to be factored dense, where an entry costs far less.
const AUTO_MAX_FILL_DENSE: f64 = 4.0;
/// Most column-pair products, relative to the entries of the matrix `S`
/// replaces. Each is one multiply-add and four bytes per factorization.
/// Binds `Auto` and `Yes` alike: beyond it the table itself is the problem.
const MAX_PAIRS_PER_NNZ: usize = 64;
/// A column is dense, and kept, above `max(DENSE_FLOOR, DENSE_RATIO · mean)`
/// entries.
const DENSE_FLOOR: usize = 40;
const DENSE_RATIO: usize = 10;
/// `S` is factored as a dense matrix at or above this share of its lower
/// triangle, up to this dimension (128 MB).
const DENSE_S_DENSITY: f64 = 0.4;
const DENSE_S_MAX_DIM: usize = 4000;

/// "No such column / not yet placed" in the index maps built here.
const KEPT: u32 = u32::MAX;

/// The factorization the HSDE steps through: of the augmented KKT, or of its
/// column-eliminated reduction.
pub(crate) enum KktFactor {
    Augmented(Factorization),
    Reduced(Box<Reduced>),
}

impl KktFactor {
    pub(crate) fn is_reduced(&self) -> bool {
        matches!(self, KktFactor::Reduced(_))
    }

    /// Numeric factorization of the KKT whose full values are `vals`.
    pub(crate) fn refactor(
        &mut self,
        kkt: &KktStructure,
        vals: &mut [Number],
    ) -> Result<(), FactorizationError> {
        match self {
            KktFactor::Augmented(f) => kkt.refactor(f, vals),
            KktFactor::Reduced(r) => kkt.refactor_with(vals, |v| r.refactor(v)),
        }
    }

    /// Solve the full KKT system in place.
    pub(crate) fn solve(
        &mut self,
        kkt: &KktStructure,
        vals: &[Number],
        rhs: &mut [Number],
    ) -> Result<(), FactorizationError> {
        match self {
            KktFactor::Augmented(f) => kkt.solve(f, vals, rhs),
            KktFactor::Reduced(r) => kkt.solve_with(vals, rhs, |v| r.solve(v)),
        }
    }

    /// Negative eigenvalues of the factored matrix; the eliminated columns
    /// contribute none, so the two arms are held to the same count.
    pub(crate) fn number_of_neg_evals(&self) -> Option<Index> {
        match self {
            KktFactor::Augmented(f) => f.number_of_neg_evals(),
            KktFactor::Reduced(r) => match &r.factor {
                SFactor::Sparse { fact, .. } => fact.number_of_neg_evals(),
                // A Cholesky of −S that completed: S is negative definite.
                SFactor::Dense(d) => Some(d.m as Index),
            },
        }
    }
}

/// The column-eliminated KKT and its factorization.
pub(crate) struct Reduced {
    /// Eliminated columns, ascending.
    cols: Vec<u32>,
    /// `diag[e]`: position of column `cols[e]`'s diagonal in the folded
    /// value array.
    diag: Vec<u32>,
    /// Column `e`'s entries of `B` are `ptr[e]..ptr[e+1]` of `brow` (reduced
    /// row, ascending) and `bval` (value: `A` and `G`, constant over the
    /// solve).
    ptr: Vec<usize>,
    brow: Vec<u32>,
    bval: Vec<f64>,
    /// `kept[r]`: the factored coordinate of reduced coordinate `r`.
    kept: Vec<u32>,
    /// Entries of the factored matrix carried over unchanged:
    /// `(source position, destination)`.
    carry: Vec<(u32, u32)>,
    /// `H` on the eliminated columns, as last factored.
    h: Vec<f64>,
    red: Vec<f64>,
    factor: SFactor,
}

enum SFactor {
    Sparse {
        fact: Factorization,
        /// Destination of each column-pair product, column by column, `(a,b)`
        /// with `b ≤ a` row-major.
        pair: Vec<u32>,
        vals: Vec<f64>,
    },
    Dense(DenseCholesky),
}

/// Everything about the elimination that depends on the pattern alone.
struct Plan {
    cols: Vec<u32>,
    diag: Vec<u32>,
    ptr: Vec<usize>,
    brow: Vec<u32>,
    bval: Vec<f64>,
    kept: Vec<u32>,
    carry: Vec<(u32, u32)>,
    /// `None`: factor `S` dense.
    sparse: Option<SparsePattern>,
}

struct SparsePattern {
    airn: Vec<Index>,
    ajcn: Vec<Index>,
    pair: Vec<u32>,
}

impl Plan {
    /// Decide whether to eliminate, and which columns. `None` factors the
    /// augmented matrix.
    fn new(kkt: &KktStructure, cone: &CompositeCone, mode: KktColElim) -> Option<Plan> {
        // Second-order and PSD blocks would go through the same algebra, but
        // their `(z, z)` scaling is what breaks a KKT down near the
        // boundary, and nothing measured asks for the reduction there.
        let orthant = cone
            .blocks()
            .iter()
            .all(|(_, k)| matches!(k, ConeKind::Nonneg(_)));
        if mode == KktColElim::No || !orthant {
            return None;
        }
        let n = kkt.n_cols();
        let nnz = kkt.airn.len();
        if nnz >= KEPT as usize || (mode == KktColElim::Auto && n < AUTO_MIN_COLS) {
            return None;
        }
        let coord = |k: usize| ((kkt.airn[k] - 1) as usize, (kkt.ajcn[k] - 1) as usize);

        let mut ok = kkt.cols_with_own_diagonal();
        let mut count = vec![0usize; n];
        for k in 0..nnz {
            let (r, c) = coord(k);
            if c < n && r >= n {
                count[c] += 1;
            } else if r < n && r != c {
                ok[r] = false;
                ok[c] = false;
            }
        }
        let n_ok = ok.iter().filter(|&&b| b).count();
        if n_ok == 0 {
            return None;
        }
        let total: usize = (0..n).filter(|&j| ok[j]).map(|j| count[j]).sum();
        let dense_above = DENSE_FLOOR.max(DENSE_RATIO * total / n_ok);
        for j in 0..n {
            ok[j] &= count[j] <= dense_above;
        }

        let mut elim_of = vec![KEPT; n];
        let mut cols = Vec::new();
        let mut ptr = vec![0usize];
        let mut pairs = 0usize;
        for j in 0..n {
            if ok[j] {
                elim_of[j] = cols.len() as u32;
                cols.push(j as u32);
                ptr.push(ptr[ptr.len() - 1] + count[j]);
                pairs += count[j] * (count[j] + 1) / 2;
            }
        }
        let rdim = kkt.fact_dim - cols.len();
        if cols.is_empty()
            || rdim == 0
            || pairs > MAX_PAIRS_PER_NNZ * nnz
            || pairs >= KEPT as usize
            || (mode == KktColElim::Auto
                && (cols.len() < AUTO_MIN_COLS || cols.len() < AUTO_MIN_ASPECT * rdim))
        {
            return None;
        }

        // Reduced coordinates: kept columns first, then the rows, in order.
        let mut to_red = vec![KEPT; kkt.fact_dim];
        let mut kept = Vec::with_capacity(rdim);
        for i in 0..kkt.fact_dim {
            if i >= n || elim_of[i] == KEPT {
                to_red[i] = kept.len() as u32;
                kept.push(i as u32);
            }
        }

        // The triplets are sorted by row, so each column's rows come out
        // ascending.
        let mut fill = ptr.clone();
        let mut diag = vec![0u32; cols.len()];
        let mut brow = vec![0u32; ptr[cols.len()]];
        let mut bval = vec![0.0; ptr[cols.len()]];
        let mut carried: Vec<u32> = Vec::new();
        for k in 0..nnz {
            let (r, c) = coord(k);
            if c < n && elim_of[c] != KEPT {
                let e = elim_of[c] as usize;
                if r == c {
                    diag[e] = k as u32;
                } else {
                    brow[fill[e]] = to_red[r];
                    bval[fill[e]] = kkt.values[k];
                    fill[e] += 1;
                }
            } else {
                carried.push(k as u32);
            }
        }

        // Pattern of the reduced matrix, a column at a time: the carried
        // entries, then every product landing in that column. `mark[i]` is
        // the position of `(i, j)` once seen.
        let mut carried_in = vec![Vec::new(); rdim];
        for &k in &carried {
            let (r, c) = coord(k as usize);
            carried_in[to_red[c] as usize].push((to_red[r], k));
        }
        let mut touch = vec![Vec::new(); rdim]; // (e, index within column e)
        for e in 0..cols.len() {
            for (b, &j) in brow[ptr[e]..ptr[e + 1]].iter().enumerate() {
                touch[j as usize].push((e as u32, b as u32));
            }
        }
        let mut pair_ptr = Vec::with_capacity(cols.len());
        let mut at = 0usize;
        for e in 0..cols.len() {
            pair_ptr.push(at);
            let c = ptr[e + 1] - ptr[e];
            at += c * (c + 1) / 2;
        }
        let mut pair = vec![0u32; pairs];
        let mut carry = Vec::with_capacity(carried.len());
        let (mut airn, mut ajcn) = (Vec::new(), Vec::new());
        let mut mark = vec![(KEPT, 0u32); rdim]; // (column, position)
        for j in 0..rdim {
            let mut place = |i: u32| -> u32 {
                let m = &mut mark[i as usize];
                if m.0 != j as u32 {
                    *m = (j as u32, airn.len() as u32);
                    airn.push(i as Index + 1);
                    ajcn.push(j as Index + 1);
                }
                m.1
            };
            for &(i, k) in &carried_in[j] {
                carry.push((k, place(i)));
            }
            for &(e, b) in &touch[j] {
                let (e, b) = (e as usize, b as usize);
                for a in b..ptr[e + 1] - ptr[e] {
                    pair[pair_ptr[e] + a * (a + 1) / 2 + b] = place(brow[ptr[e] + a]);
                }
            }
        }

        let full = rdim as f64 * (rdim as f64 + 1.0) / 2.0;
        let dense = rdim <= DENSE_S_MAX_DIM
            && kept[0] as usize >= n
            && airn.len() as f64 >= DENSE_S_DENSITY * full;
        let max_fill = if dense {
            AUTO_MAX_FILL_DENSE
        } else {
            AUTO_MAX_FILL
        };
        if mode == KktColElim::Auto && airn.len() as f64 > max_fill * nnz as f64 {
            return None;
        }
        let sparse = if dense {
            for (k, dst) in &mut carry {
                let (r, c) = coord(*k as usize);
                *dst = to_red[r] + to_red[c] * rdim as u32;
            }
            None
        } else {
            Some(SparsePattern { airn, ajcn, pair })
        };
        Some(Plan {
            cols,
            diag,
            ptr,
            brow,
            bval,
            kept,
            carry,
            sparse,
        })
    }
}

impl Reduced {
    /// Plan the elimination and factor the seed values `vals` (the full KKT
    /// values, as [`KktStructure::refactor`] takes them). `None` when the
    /// reduction does not apply, is not worth it, or already fails here.
    pub(crate) fn new(
        kkt: &KktStructure,
        cone: &CompositeCone,
        mode: KktColElim,
        vals: &[Number],
        make_backend: &mut dyn FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
    ) -> Option<Reduced> {
        let plan = Plan::new(kkt, cone, mode)?;
        let folded = kkt.factor_values(vals.to_vec());
        let rdim = plan.kept.len();
        let mut h = vec![0.0; plan.cols.len()];
        read_pivots(&plan.diag, &folded, &mut h)?;
        let factor = match plan.sparse {
            None => SFactor::Dense(DenseCholesky::new(rdim)),
            Some(p) => {
                let mut s = vec![0.0; p.airn.len()];
                assemble_sparse(
                    &plan.ptr,
                    &plan.bval,
                    &plan.carry,
                    &p.pair,
                    &h,
                    &folded,
                    &mut s,
                );
                let fact = Factorization::with_pattern(
                    rdim as Index,
                    &p.airn,
                    &p.ajcn,
                    s.clone(),
                    make_backend(),
                )
                .ok()?;
                SFactor::Sparse {
                    fact,
                    pair: p.pair,
                    vals: s,
                }
            }
        };
        Some(Reduced {
            cols: plan.cols,
            diag: plan.diag,
            ptr: plan.ptr,
            brow: plan.brow,
            bval: plan.bval,
            kept: plan.kept,
            carry: plan.carry,
            h,
            red: vec![0.0; rdim],
            factor,
        })
    }

    /// Form `S` from the folded values and factor it.
    fn refactor(&mut self, folded: &[Number]) -> Result<(), FactorizationError> {
        read_pivots(&self.diag, folded, &mut self.h).ok_or(FactorizationError::Singular)?;
        match &mut self.factor {
            SFactor::Sparse { fact, pair, vals } => {
                assemble_sparse(
                    &self.ptr,
                    &self.bval,
                    &self.carry,
                    pair,
                    &self.h,
                    folded,
                    vals,
                );
                fact.refactor(vals)
            }
            SFactor::Dense(d) => {
                // −S, positive definite.
                let (m, t) = (d.m, &mut d.a);
                t.fill(0.0);
                for &(src, dst) in &self.carry {
                    t[dst as usize] -= folded[src as usize];
                }
                for (e, &h) in self.h.iter().enumerate() {
                    let (lo, hi) = (self.ptr[e], self.ptr[e + 1]);
                    for b in lo..hi {
                        let w = self.bval[b] / h;
                        let col = self.brow[b] as usize * m;
                        for a in b..hi {
                            t[col + self.brow[a] as usize] += w * self.bval[a];
                        }
                    }
                }
                d.factor()
            }
        }
    }

    /// Solve the factored-coordinate system in place. With the eliminated
    /// columns `e` and the rest `r`:
    /// `S u_r = v_r − B (v_e / h)`, then `u_e = (v_e − Bᵀ u_r) / h`.
    fn solve(&mut self, v: &mut [f64]) -> Result<(), FactorizationError> {
        for (x, &i) in self.red.iter_mut().zip(&self.kept) {
            *x = v[i as usize];
        }
        for (e, &j) in self.cols.iter().enumerate() {
            let w = v[j as usize] / self.h[e];
            if w != 0.0 {
                for k in self.ptr[e]..self.ptr[e + 1] {
                    self.red[self.brow[k] as usize] -= self.bval[k] * w;
                }
            }
        }
        match &mut self.factor {
            SFactor::Sparse { fact, .. } => fact.solve_one(&mut self.red)?,
            SFactor::Dense(d) => {
                d.solve(&mut self.red);
                self.red.iter_mut().for_each(|x| *x = -*x);
            }
        }
        for (e, &j) in self.cols.iter().enumerate() {
            let mut w = v[j as usize];
            for k in self.ptr[e]..self.ptr[e + 1] {
                w -= self.bval[k] * self.red[self.brow[k] as usize];
            }
            v[j as usize] = w / self.h[e];
        }
        for (&x, &i) in self.red.iter().zip(&self.kept) {
            v[i as usize] = x;
        }
        Ok(())
    }
}

/// Copy the pivots out of the folded values. `None` if one is not a usable
/// positive number: the reduction, and the inertia argument, need `H > 0`.
fn read_pivots(diag: &[u32], folded: &[Number], h: &mut [f64]) -> Option<()> {
    for (h, &p) in h.iter_mut().zip(diag) {
        *h = folded[p as usize];
        if !(*h > 0.0 && h.is_finite() && (1.0 / *h).is_finite()) {
            return None;
        }
    }
    Some(())
}

/// `S`'s values: the carried entries less every column's `b bᵀ / h`.
fn assemble_sparse(
    ptr: &[usize],
    bval: &[f64],
    carry: &[(u32, u32)],
    pair: &[u32],
    h: &[f64],
    folded: &[Number],
    s: &mut [f64],
) {
    s.fill(0.0);
    for &(src, dst) in carry {
        s[dst as usize] += folded[src as usize];
    }
    let mut dst = pair.iter();
    for (e, &h) in h.iter().enumerate() {
        let b = &bval[ptr[e]..ptr[e + 1]];
        for a in 0..b.len() {
            let w = b[a] / h;
            for (&bb, &p) in b[..=a].iter().zip(&mut dst) {
                s[p as usize] -= w * bb;
            }
        }
    }
}

/// Rows of the packed kernel's tile, and its columns.
const MR: usize = 8;
const NR: usize = 4;
/// Panel width of the blocked factorization. A multiple of both.
const NB: usize = 64;
/// Trailing dimension above which the update is split over threads. The
/// split is by column and nothing is reduced across it, so the result does
/// not depend on the thread count.
const PAR_DIM: usize = 512;

/// Dense Cholesky `T = L Lᵀ`, lower triangle, column-major, in place.
struct DenseCholesky {
    m: usize,
    a: Vec<f64>,
    rows: Vec<f64>,
}

impl DenseCholesky {
    fn new(m: usize) -> Self {
        DenseCholesky {
            m,
            a: vec![0.0; m * m],
            rows: Vec::new(),
        }
    }

    /// Factor the lower triangle held in `a`. The strict upper triangle is
    /// scratch.
    fn factor(&mut self) -> Result<(), FactorizationError> {
        let m = self.m;
        let mut k = 0;
        while k < m {
            let nb = NB.min(m - k);
            // Diagonal block and the panel under it, a column at a time.
            for j in k..k + nb {
                let (done, rest) = self.a.split_at_mut(j * m);
                let col = &mut rest[j..m];
                for p in k..j {
                    let lp = &done[p * m + j..(p + 1) * m];
                    let w = lp[0];
                    for (x, &l) in col.iter_mut().zip(lp) {
                        *x -= w * l;
                    }
                }
                let d = col[0];
                if !(d > 0.0 && d.is_finite()) {
                    return Err(FactorizationError::Singular);
                }
                let root = d.sqrt();
                col[0] = root;
                for x in &mut col[1..] {
                    *x /= root;
                }
            }
            let t = k + nb;
            if t < m {
                self.update_trailing(k, nb, t);
            }
            k = t;
        }
        Ok(())
    }

    /// `A[t.., t..] −= L[t.., k..t] L[t.., k..t]ᵀ` on the lower triangle.
    fn update_trailing(&mut self, k: usize, nb: usize, t: usize) {
        use rayon::prelude::*;
        let m = self.m;
        let len = m - t;
        // The panel's rows in tiles of `MR`, each stored column by column and
        // padded with zeros.
        let strips = len.div_ceil(MR);
        self.rows.clear();
        self.rows.resize(strips * MR * nb, 0.0);
        let (done, trailing) = self.a.split_at_mut(t * m);
        for p in 0..nb {
            let col = &done[(k + p) * m + t..(k + p + 1) * m];
            for (s, part) in col.chunks(MR).enumerate() {
                let at = s * MR * nb + p * MR;
                self.rows[at..at + part.len()].copy_from_slice(part);
            }
        }
        let rows = &self.rows;
        // One block of `NR` trailing columns, starting at trailing index `c`.
        let update = |(q, cols): (usize, &mut [f64])| {
            let c = q * NR;
            let width = cols.len() / m;
            // The block's own rows of the panel, `NR` to a depth step.
            let mut own = [0.0f64; NB * NR];
            let (strip, off) = (c / MR, c % MR);
            for p in 0..nb {
                let src = &rows[strip * MR * nb + p * MR + off..];
                own[p * NR..p * NR + width].copy_from_slice(&src[..width]);
            }
            // Tiles straddling the diagonal write a few entries above it.
            for s in strip..strips {
                let tile = &rows[s * MR * nb..(s + 1) * MR * nb];
                let mut acc = [[0.0f64; MR]; NR];
                for (a, b) in tile.chunks_exact(MR).zip(own.chunks_exact(NR)) {
                    let a: &[f64; MR] = a.try_into().expect("tile width");
                    let b: &[f64; NR] = b.try_into().expect("block width");
                    for (acc, &b) in acc.iter_mut().zip(b) {
                        for (x, &a) in acc.iter_mut().zip(a) {
                            *x += a * b;
                        }
                    }
                }
                let lo = t + s * MR;
                let hi = (lo + MR).min(m);
                for (w, acc) in acc.iter().enumerate().take(width) {
                    for (x, &d) in cols[w * m + lo..w * m + hi].iter_mut().zip(acc) {
                        *x -= d;
                    }
                }
            }
        };
        if len >= PAR_DIM && rayon::current_num_threads() > 1 {
            trailing.par_chunks_mut(NR * m).enumerate().for_each(update);
        } else {
            trailing.chunks_mut(NR * m).enumerate().for_each(update);
        }
    }

    /// `v ← T⁻¹ v`.
    fn solve(&self, v: &mut [f64]) {
        let m = self.m;
        for j in 0..m {
            let col = &self.a[j * m + j..(j + 1) * m];
            let (head, tail) = v[j..].split_first_mut().expect("j < m");
            *head /= col[0];
            let w = *head;
            for (x, &l) in tail.iter_mut().zip(&col[1..]) {
                *x -= w * l;
            }
        }
        for j in (0..m).rev() {
            let col = &self.a[j * m + j..(j + 1) * m];
            let (head, tail) = v[j..].split_first_mut().expect("j < m");
            *head = (*head - dot_lanes(&col[1..], tail)) / col[0];
        }
    }
}

/// Dot product in eight running sums, so that it vectorizes.
fn dot_lanes(a: &[f64], b: &[f64]) -> f64 {
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f64 = ca
        .remainder()
        .iter()
        .zip(cb.remainder())
        .map(|(x, y)| x * y)
        .sum();
    let mut acc = [0.0f64; 8];
    for (x, y) in ca.zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    acc.iter().sum::<f64>() + tail
}

#[cfg(test)]
thread_local! {
    /// `(solves that started reduced, solves that went back)` on this thread.
    pub(crate) static USED: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

#[cfg(test)]
mod tests {
    //! Each test names the branch it is there for: a dense and a sparse `S`,
    //! every reason a column is kept, every reason the plan declines, and
    //! the driver's return to the augmented system.
    use super::*;
    use crate::cones::ConeSpec;
    use crate::qp::{QpProblem, QpSolution, QpStatus, Triplet};
    use crate::{QpOptions, solve_qp_ipm};
    use pounce_feral::FeralSolverInterface;

    fn backend() -> Box<dyn SparseSymLinearSolverInterface> {
        Box::new(FeralSolverInterface::new())
    }

    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*state >> 11) as f64) / ((1u64 << 53) as f64)
    }

    fn inf(v: &[f64]) -> f64 {
        v.iter().fold(0.0, |m, x| m.max(x.abs()))
    }

    /// `x ≥ 0` on every column not in `free`, as rows of `G`; `rows(j)` gives
    /// column `j`'s rows of `A`.
    fn wide(
        m: usize,
        n: usize,
        free: &[usize],
        rows: impl Fn(usize, &mut u64) -> Vec<usize>,
    ) -> QpProblem {
        let mut st = 7;
        let mut a = Vec::new();
        for j in 0..n {
            for i in rows(j, &mut st) {
                a.push(Triplet::new(i, j, 0.5 + lcg(&mut st)));
            }
        }
        let g: Vec<_> = (0..n)
            .filter(|j| !free.contains(j))
            .enumerate()
            .map(|(k, j)| Triplet::new(k, j, -1.0))
            .collect();
        QpProblem {
            n,
            p_lower: Vec::new(),
            c: (0..n).map(|_| lcg(&mut st)).collect(),
            a,
            b: vec![1.0; m],
            h: vec![0.0; g.len()],
            g,
            lb: Vec::new(),
            ub: Vec::new(),
        }
    }

    fn few(m: usize) -> impl Fn(usize, &mut u64) -> Vec<usize> {
        move |j, st| {
            let mut r = vec![j % m, (lcg(st) * m as f64) as usize, (j * 7 + 3) % m];
            r.sort_unstable();
            r.dedup();
            r
        }
    }

    /// Column `j` meets two neighbouring rows: `S` is tridiagonal.
    fn chain(m: usize) -> impl Fn(usize, &mut u64) -> Vec<usize> {
        move |j, _| vec![j % (m - 1), j % (m - 1) + 1]
    }

    fn structure(p: &QpProblem) -> (KktStructure, CompositeCone) {
        let cone = CompositeCone::from_specs(&[ConeSpec::Nonneg(p.m_ineq())]);
        let kkt = KktStructure::build(p, &cone, 1e-8, true);
        (kkt, cone)
    }

    /// Reduced and augmented solves of one KKT with slacks and multipliers
    /// spread over `10^±spread`: same negative-eigenvalue count, and a
    /// residual on the full matrix no worse than ten times the augmented
    /// one's (or roundoff). Returns the reduction.
    fn check(p: &QpProblem, spread: f64) -> Reduced {
        let (kkt, cone) = structure(p);
        let mut st = 99;
        let mut draw = || 10f64.powf(spread * (2.0 * lcg(&mut st) - 1.0));
        let s: Vec<f64> = (0..p.m_ineq()).map(|_| draw()).collect();
        let z: Vec<f64> = (0..p.m_ineq()).map(|_| draw()).collect();
        let mut vals = kkt.values.clone();
        kkt.update_blocks(&cone, &s, &z, 1e-8, &mut vals);
        kkt.update_eq_reg(1e-8, &mut vals);
        kkt.update_primal_reg(1e-8, &mut vals);

        let r = Reduced::new(&kkt, &cone, KktColElim::Yes, &vals, &mut backend)
            .expect("the fixture reduces");
        let mut arms = [
            KktFactor::Augmented(kkt.factorization(vals.clone(), backend()).unwrap()),
            KktFactor::Reduced(Box::new(r)),
        ];
        let rhs: Vec<f64> = (0..kkt.dim).map(|i| ((i * 37) % 19) as f64 - 9.0).collect();
        let mut res = [0.0; 2];
        let mut neg = [None; 2];
        for (k, f) in arms.iter_mut().enumerate() {
            let before = vals.clone();
            f.refactor(&kkt, &mut vals).unwrap();
            assert_eq!(before, vals, "the value array is handed back unchanged");
            neg[k] = f.number_of_neg_evals();
            let mut u = rhs.clone();
            f.solve(&kkt, &vals, &mut u).unwrap();
            let mut ku = vec![0.0; kkt.dim];
            kkt.matvec(&vals, &u, &mut ku);
            let d: Vec<f64> = ku.iter().zip(&rhs).map(|(a, b)| a - b).collect();
            res[k] = inf(&d) / inf(&rhs);
        }
        assert!(neg[0].is_some());
        assert_eq!(neg[0], neg[1], "same inertia test");
        assert!(res[1] <= (10.0 * res[0]).max(1e-9), "residuals {res:?}");
        match arms {
            [_, KktFactor::Reduced(r)] => *r,
            _ => unreachable!(),
        }
    }

    #[test]
    fn a_wide_lp_reduces_to_a_dense_matrix_on_its_rows() {
        let r = check(&wide(20, 300, &[], few(20)), 2.0);
        assert_eq!((r.cols.len(), r.kept.len()), (300, 20));
        assert!(matches!(r.factor, SFactor::Dense(_)));
    }

    #[test]
    fn a_banded_lp_reduces_to_a_sparse_matrix() {
        let r = check(&wide(40, 400, &[], chain(40)), 2.0);
        assert_eq!((r.cols.len(), r.kept.len()), (400, 40));
        match r.factor {
            SFactor::Sparse { vals, .. } => assert_eq!(vals.len(), 40 + 39),
            SFactor::Dense(_) => panic!("a tridiagonal S must be factored sparse"),
        }
    }

    #[test]
    fn free_columns_stay_in_the_matrix() {
        let r = check(&wide(20, 300, &[4, 150], few(20)), 2.0);
        assert_eq!(r.cols.len(), 298);
        assert_eq!(r.kept[..2], [4, 150]);
        assert!(matches!(r.factor, SFactor::Sparse { .. }));
    }

    #[test]
    fn a_dense_column_stays_in_the_matrix() {
        let m = 60;
        let r = check(
            &wide(m, 600, &[], |j, st| {
                if j == 11 {
                    (0..m).collect()
                } else {
                    few(m)(j, st)
                }
            }),
            2.0,
        );
        assert_eq!((r.cols.len(), r.kept[0]), (599, 11));
    }

    #[test]
    fn coupled_columns_stay_and_a_diagonal_quadratic_does_not() {
        let mut p = wide(20, 300, &[8], few(20));
        p.p_lower = vec![
            Triplet::new(5, 5, 2.0),
            Triplet::new(6, 5, 0.5), // couples 5 and 6
            Triplet::new(6, 6, 2.0),
            Triplet::new(8, 8, 1.5), // free, but with curvature of its own
        ];
        let r = check(&p, 2.0);
        assert_eq!(r.kept[..2], [5, 6]);
        assert!(r.cols.contains(&8));
    }

    #[test]
    fn general_inequality_rows_stay_as_rows() {
        let mut p = wide(20, 300, &[], few(20));
        for i in 0..5 {
            let row = p.h.len();
            p.g.push(Triplet::new(row, 3 * i, 1.0));
            p.g.push(Triplet::new(row, 3 * i + 40, 2.0));
            p.h.push(4.0);
        }
        let r = check(&p, 2.0);
        assert_eq!((r.cols.len(), r.kept.len()), (300, 25));
    }

    #[test]
    fn the_plan_declines_where_it_should() {
        let plan = |p: &QpProblem, mode| {
            let (kkt, cone) = structure(p);
            Plan::new(&kkt, &cone, mode).is_some()
        };
        let big = wide(20, 2 * AUTO_MIN_COLS, &[], few(20));
        assert!(plan(&big, KktColElim::Auto));
        assert!(!plan(&big, KktColElim::No));
        // Too few columns.
        let small = wide(20, 300, &[], few(20));
        assert!(!plan(&small, KktColElim::Auto) && plan(&small, KktColElim::Yes));
        // Enough columns, but not wide.
        let square = wide(AUTO_MIN_COLS, 2 * AUTO_MIN_COLS, &[], chain(AUTO_MIN_COLS));
        assert!(!plan(&square, KktColElim::Auto) && plan(&square, KktColElim::Yes));
        // Wide, but S (nearly full, too large to be stored dense) is bigger
        // than the matrix it would replace.
        let (m, n) = (DENSE_S_MAX_DIM + 1, 5 * DENSE_S_MAX_DIM);
        let filled = wide(m, n, &[], |_, st| {
            let mut r: Vec<usize> = (0..12).map(|_| (lcg(st) * m as f64) as usize).collect();
            r.sort_unstable();
            r.dedup();
            r
        });
        assert!(!plan(&filled, KktColElim::Auto) && plan(&filled, KktColElim::Yes));
        // Nothing to eliminate.
        assert!(!plan(
            &wide(4, 30, &(0..30).collect::<Vec<_>>(), few(4)),
            KktColElim::Yes
        ));
        // A cone that is not an orthant.
        let (kkt, _) = structure(&small);
        let soc = CompositeCone::from_specs(&[ConeSpec::Nonneg(297), ConeSpec::SecondOrder(3)]);
        assert!(Plan::new(&kkt, &soc, KktColElim::Yes).is_none());
    }

    #[test]
    fn a_pivot_that_is_not_positive_is_refused() {
        let mut h = [0.0; 1];
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, 1e-320] {
            assert!(read_pivots(&[0], &[bad], &mut h).is_none(), "{bad}");
        }
        assert!(read_pivots(&[0], &[1e-8], &mut h).is_some());
    }

    #[test]
    fn dense_cholesky_factors_every_block_shape() {
        // Below, at and above the tile, panel and threading boundaries.
        for m in [1, 3, 7, 8, 9, 63, 64, 65, 67, 130, NB + PAR_DIM + 5] {
            let mut st = m as u64;
            let mut t = vec![0.0; m * m];
            for j in 0..m {
                for i in j..m {
                    let v = lcg(&mut st) - 0.5;
                    t[j * m + i] = v;
                    t[i * m + j] = v;
                }
                t[j * m + j] += m as f64;
            }
            let mut d = DenseCholesky::new(m);
            d.a.copy_from_slice(&t);
            d.factor().unwrap();
            let b: Vec<f64> = (0..m).map(|i| (i % 5) as f64 - 2.0).collect();
            let mut x = b.clone();
            d.solve(&mut x);
            let r: Vec<f64> = (0..m)
                .map(|i| (0..m).map(|j| t[j * m + i] * x[j]).sum::<f64>() - b[i])
                .collect();
            assert!(inf(&r) < 1e-12, "m = {m}: residual {:e}", inf(&r));
            // Indefinite in its last pivot only.
            d.a.copy_from_slice(&t);
            d.a[m * m - 1] = -1.0;
            assert!(d.factor().is_err(), "m = {m}");
        }
    }

    fn solve(p: &QpProblem, mode: KktColElim) -> (QpSolution, (usize, usize)) {
        USED.set((0, 0));
        let opts = QpOptions {
            kkt_col_elim: mode,
            ..QpOptions::default()
        };
        let sol = solve_qp_ipm(p, &opts, backend);
        (sol, USED.get())
    }

    /// Feasible by construction (`b = A·1`), bounded by `x ≥ 0`, `c > 0`.
    fn solvable(mut p: QpProblem) -> QpProblem {
        p.b.fill(0.0);
        for t in &p.a {
            p.b[t.row] += t.val;
        }
        p
    }

    fn assert_same(p: &QpProblem, on: &QpSolution, off: &QpSolution) {
        assert_eq!(on.status, off.status);
        assert_eq!(on.status, QpStatus::Optimal);
        assert!((on.obj - off.obj).abs() <= 1e-7 * (1.0 + off.obj.abs()));
        let mut r: Vec<f64> = p.b.iter().map(|b| -b).collect();
        for t in &p.a {
            r[t.row] += t.val * on.x[t.col];
        }
        assert!(inf(&r) <= 1e-7, "A x − b = {:e}", inf(&r));
    }

    #[test]
    fn a_solve_carried_by_the_reduction_answers_the_same() {
        for p in [
            solvable(wide(20, 300, &[], few(20))),
            solvable(wide(40, 400, &[], chain(40))),
        ] {
            let (off, used) = solve(&p, KktColElim::No);
            assert_eq!(used, (0, 0));
            let (on, used) = solve(&p, KktColElim::Yes);
            assert_eq!(used, (1, 0), "reduced from start to finish");
            assert_same(&p, &on, &off);
            assert!(on.iters.abs_diff(off.iters) <= 1);
        }
    }

    #[test]
    fn the_default_reduces_a_wide_solve_and_no_other() {
        let p = solvable(wide(60, 3000, &[], few(60)));
        let (on, used) = solve(&p, KktColElim::default());
        assert_eq!(used, (1, 0));
        assert_same(&p, &on, &solve(&p, KktColElim::No).0);
        let narrow = solvable(wide(20, 300, &[], few(20)));
        assert_eq!(solve(&narrow, KktColElim::default()).1, (0, 0));
    }

    #[test]
    fn a_solve_the_reduction_cannot_carry_goes_back() {
        // Row 1 repeats row 0 at 1e6 times its size: consistent, but `S` has
        // an exact null vector there, and δ_c is far below its roundoff.
        let mut p = solvable(wide(20, 300, &[], few(20)));
        p.a.retain(|t| t.row != 1);
        let copy: Vec<_> =
            p.a.iter()
                .filter(|t| t.row == 0)
                .map(|t| Triplet::new(1, t.col, 1e6 * t.val))
                .collect();
        p.a.extend(copy);
        p.b[1] = 1e6 * p.b[0];
        let (off, _) = solve(&p, KktColElim::No);
        let (on, used) = solve(&p, KktColElim::Yes);
        assert_eq!(used, (1, 1), "started reduced, finished augmented");
        assert_eq!(on.status, off.status);
        assert!((on.obj - off.obj).abs() <= 1e-6 * (1.0 + off.obj.abs()));
    }
}
