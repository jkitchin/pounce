//! Condensed augmented-system solver (`kkt_system=condensed`).
//!
//! Eliminates the slacks and both multiplier blocks of the 4x4 augmented
//! system before factorizing, leaving an `n_x x n_x` matrix
//!
//! ```text
//!   K = W·f + D_x + δ_x + J_cᵀ diag(1/ε_c) J_c + J_dᵀ diag(ω) J_d
//!   ω = S / (1 + S·ε_d),   S = D_s + δ_s,   ε_c = D_c + δ_c,  ε_d = D_d + δ_d
//! ```
//!
//! The inequality elimination is exact. The equality one needs `ε_c > 0`, and
//! an unregularized iterate has `ε_c = 0`, so the elimination uses at least
//! `DUAL_SHIFT` there and the error is removed by iterative refinement
//! against the *unshifted* augmented system. The caller therefore sees a
//! solution of the system it asked for, and its own refinement still applies.
//!
//! **Where this comes from.** The equality-row shift with a condensed positive
//! definite matrix follows MadNLP's `SparseCondensedKKTSystem`, which grew out
//! of the condensed-space methods for GPUs of Shin, Anitescu & Pacaud (2024,
//! doi:10.1016/j.epsr.2024.110651) and Pacaud et al. (2026, arXiv:2405.14236). Those
//! relax the equality *constraints*; here only the linear system is shifted and
//! the shift is then refined away. Adding `J_cᵀ J_c / ε` to the leading block
//! is the augmented-Lagrangian treatment of saddle-point systems analysed by
//! Golub & Greif (2003, doi:10.1137/S1064827500375096), which HyKKT (Regev et
//! al. 2023, doi:10.1080/10556788.2022.2124990) pairs with conjugate gradients
//! instead of a shift. With both dual diagonals positive and `K` positive
//! definite the shifted system is close kin to the quasidefinite matrices of
//! Vanderbei (1995, doi:10.1137/0805005), which factor without pivoting.
//! Measurements: `dev-notes/acopf-78484-condensed-kkt.md`.
//!
//! **Inertia.** Each `(s, y_d)` pair contributes one positive and one negative
//! eigenvalue and each equality row one negative, so by Sylvester's law the
//! (shifted) augmented matrix has `n_c + n_d + neg(K)` negative eigenvalues:
//! right inertia is exactly "`K` is positive definite". A positive definite
//! `K` implies the reduced Hessian is positive definite, for any shift. The
//! converse holds only for a small enough shift, so with shifted rows the
//! full-space solver confirms a wrong inertia before the caller hears of it.
//!
//! **Dependent equality rows.** The shift makes a rank-deficient `J_c`
//! factorable, which hides the singularity the caller answers with `δ_c`. It
//! shows up as a wrong inertia the full-space solver calls singular, or as a
//! right-hand side that will not refine. Either turns condensing off for good.
//!
//! **`kkt_system=auto`.** The first regular matrix is factored full-space. Its
//! factorization work is compared with what the symbolic analysis predicts for
//! `K`, and condensing starts with the next matrix if the ratio is high enough.
//! It ends there if that matrix falls back. Restoration has a solver of its
//! own, which decides for itself. A solver built into a sink where an earlier
//! solver condensed and gave up does not try again: later restoration entries,
//! and the main phase of a re-solve of the whole problem.
//!
//! **Fallback.** [`StdAugSystemSolver`] takes over
//! * permanently, when condensing would fill `K` ([`MAX_FILL`]), when there
//!   are no rows to eliminate, when the equality rows turn out dependent, or
//!   when single-matrix fallbacks keep happening;
//! * for the current matrix only, when a shifted `K` has the wrong inertia, `K`
//!   cannot be factored, refinement does not reach [`REFINE_ACCEPT`], a weight
//!   has the wrong sign, or the caller asked for better quality (the pivoted
//!   full-space factorization *is* the better-quality answer here).

use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::kkt::aug_system_solver::{AugSysCoeffs, AugSysRhs, AugSysSol, AugSystemSolver};
use crate::kkt::std_aug_system_solver::{
    StdAugSystemSolver, copy_vec, fill_diag, gen_t_downcast, w_diag_values, w_nonzeros, write_vec,
};
use pounce_common::diagnostics::DiagnosticsState;
use pounce_common::timing::TimingStatistics;
use pounce_common::types::{Index, Number};
use pounce_linalg::diag_matrix::DiagMatrix;
use pounce_linalg::triplet::{GenTMatrix, SymTMatrix};
use pounce_linsol::summary::{CondensedSummary, LinearSolverSummary};
use pounce_linsol::{ESymSolverStatus, FactorPattern, SymLinearSolver, TSymLinearSolver};

type Sink = Arc<Mutex<LinearSolverSummary>>;

/// Smallest equality-row dual regularization the elimination uses, then the
/// one to retry with when the backend calls `K` singular. `1/DUAL_SHIFT` scales
/// the rounding error in `K`, so late in a solve that verdict can be noise, and
/// a retry is several times cheaper than the full-space factorization.
const DUAL_SHIFT: [Number; 2] = [1e-8, 1e-6];
/// A caller-supplied `ε_c` at or above this is used as it is, making the
/// elimination exact; below it `DUAL_SHIFT` replaces it.
const EXACT_SHIFT_MIN: Number = 1e-10;
/// Refuse to condense when the row products number more than this many times
/// the entries they came from. One dense row does it.
const MAX_FILL: u64 = 20;
/// Refinement target for the relative residual of the unshifted system: about
/// what the pivoted factorization delivers. Refinement stops earlier once it
/// no longer halves the residual. At `1e-10` the `cresc4` fixture needs a
/// rescue re-solve that the full-space path does not.
const REFINE_TARGET: Number = 1e-14;
/// Worst relative residual accepted before the matrix goes full-space; the
/// caller's own target (`residual_ratio_max`). `1e-8` sent polar
/// `case1888_rte` to a worse local optimum, depending on the last digits of
/// the starting point.
const REFINE_ACCEPT: Number = 1e-10;
const MAX_REFINE_STEPS: usize = 10;
/// Permanent fallback once this many matrices went full-space *and* they are
/// more than a quarter of the matrices seen.
const MIN_STRIKES: u64 = 3;
/// `kkt_system=auto` condenses when the augmented matrix takes at least this
/// many times the predicted factorization work. With equality rows the shift
/// costs refinement steps and fallbacks, so more is asked. Fitted to the models
/// in `dev-notes/acopf-78484-condensed-kkt.md`.
const AUTO_RATIO_EXACT: f64 = 1.5;
const AUTO_RATIO_SHIFTED: f64 = 2.0;
/// Below this augmented order `auto` does not look: a factorization takes
/// milliseconds, and a different path through the solve is all there is to get.
/// The backend's own scaling is kept below it for the same reason.
pub const AUTO_MIN_DIM: usize = 10_000;

/// Compressed rows with duplicates merged, plus the triplet → entry map.
#[derive(Default)]
struct Rows {
    ptr: Vec<usize>,
    col: Vec<u32>,
    val: Vec<Number>,
    map: Vec<u32>,
}

impl Rows {
    fn new(m: &GenTMatrix) -> Self {
        let n_rows = pounce_linalg::Matrix::n_rows(m) as usize;
        let (irn, jcn) = (m.irows(), m.jcols());
        let mut order: Vec<u32> = (0..irn.len() as u32).collect();
        order.sort_unstable_by_key(|&k| (irn[k as usize], jcn[k as usize]));
        let mut r = Rows {
            ptr: vec![0; n_rows + 1],
            map: vec![0; irn.len()],
            ..Rows::default()
        };
        let mut last = (0, 0);
        for k in order {
            let k = k as usize;
            let key = (irn[k], jcn[k]);
            if key != last {
                r.col.push((jcn[k] - 1) as u32);
                r.ptr[irn[k] as usize] += 1;
                last = key;
            }
            r.map[k] = (r.col.len() - 1) as u32;
        }
        for i in 0..n_rows {
            r.ptr[i + 1] += r.ptr[i];
        }
        r.val = vec![0.0; r.col.len()];
        r
    }

    fn refill(&mut self, m: &GenTMatrix) {
        self.val.fill(0.0);
        for (&slot, &v) in self.map.iter().zip(m.values()) {
            self.val[slot as usize] += v;
        }
    }

    fn n_rows(&self) -> usize {
        self.ptr.len() - 1
    }

    /// Lower-triangle entries of `Jᵀ D J` counted with repetition.
    fn n_products(&self) -> u64 {
        self.ptr
            .windows(2)
            .map(|w| {
                let k = (w[1] - w[0]) as u64;
                k * (k + 1) / 2
            })
            .sum()
    }

    /// `y -= Jᵀ x` and `z -= J dx`, in one pass.
    fn sub_products(&self, x: &[Number], y: &mut [Number], dx: &[Number], z: &mut [Number]) {
        for i in 0..self.n_rows() {
            let xi = x[i];
            let mut acc = 0.0;
            for k in self.ptr[i]..self.ptr[i + 1] {
                let (c, v) = (self.col[k] as usize, self.val[k]);
                y[c] -= v * xi;
                acc += v * dx[c];
            }
            z[i] -= acc;
        }
    }

    /// `y += Jᵀ x`.
    fn add_trans(&self, x: &[Number], y: &mut [Number]) {
        for i in 0..self.n_rows() {
            for k in self.ptr[i]..self.ptr[i + 1] {
                y[self.col[k] as usize] += self.val[k] * x[i];
            }
        }
    }

    fn row_dot(&self, i: usize, x: &[Number]) -> Number {
        (self.ptr[i]..self.ptr[i + 1])
            .map(|k| self.val[k] * x[self.col[k] as usize])
            .sum()
    }

    /// `K += Jᵀ diag(w) J` through the slot list, which holds one entry per
    /// product in the order [`Self::for_each_product`] visits them.
    fn add_normal(&self, w: &[Number], slots: &mut std::slice::Iter<'_, u32>, k: &mut [Number]) {
        for i in 0..self.n_rows() {
            for p in self.ptr[i]..self.ptr[i + 1] {
                let a = w[i] * self.val[p];
                let row = &self.val[self.ptr[i]..=p];
                for (&b, &slot) in row.iter().zip(slots.by_ref()) {
                    k[slot as usize] += a * b;
                }
            }
        }
    }

    /// Columns are ascending within a row, so `(col[p], col[q])` with `q <= p`
    /// is a lower-triangle position.
    fn for_each_product(&self, mut f: impl FnMut(u32, u32)) {
        for i in 0..self.n_rows() {
            for p in self.ptr[i]..self.ptr[i + 1] {
                for q in self.ptr[i]..=p {
                    f(self.col[p], self.col[q]);
                }
            }
        }
    }
}

/// `(w_nnz, jc_nnz, jd_nnz, n_x, n_c, n_d)`; a change rebuilds the pattern, as
/// in [`StdAugSystemSolver`].
type Signature = (usize, usize, usize, Index, Index, Index);

/// The pinned pattern and the current values of one augmented system.
#[derive(Default)]
struct System {
    n_x: usize,
    n_s: usize,
    n_c: usize,
    jc: Rows,
    jd: Rows,
    /// Hessian triplets, 0-based, lower triangle.
    w_row: Vec<u32>,
    w_col: Vec<u32>,
    w_val: Vec<Number>,
    /// Diagonals including the perturbations.
    hx: Vec<Number>,
    s: Vec<Number>,
    eps_c: Vec<Number>,
    eps_d: Vec<Number>,
    /// Elimination weights: `1/ε_c` (shifted) and `ω`.
    wc: Vec<Number>,
    wd: Vec<Number>,
    /// Some `1/ε_c` in the current `K` came from [`DUAL_SHIFT`].
    shifted: bool,
    /// Slot in `k_val` of each `W` triplet, each diagonal, and each `J_c` then
    /// `J_d` row product.
    w_slot: Vec<u32>,
    diag_slot: Vec<u32>,
    /// `K` is factored as `T K T` with `t_i = 1/sqrt(K_ii)`. If `K` is
    /// positive definite every row then has largest entry 1, which is what a
    /// backend's equilibration iterates towards. Empty on a model small enough
    /// to leave that to the backend: it costs nothing there, and the `deb7`
    /// fixture fails in restoration more often without it.
    t: Vec<Number>,
    product_slot: Vec<u32>,
    k_irn: Arc<Vec<Index>>,
    k_jcn: Arc<Vec<Index>>,
    k_val: Vec<Number>,
}

impl System {
    /// `None` when condensing is not worthwhile for this pattern.
    fn new(coeffs: &AugSysCoeffs<'_>) -> Option<Self> {
        let jc = Rows::new(gen_t_downcast(coeffs.j_c));
        let jd = Rows::new(gen_t_downcast(coeffs.j_d));
        let n_x = coeffs.j_c.n_cols() as usize;
        let (n_c, n_s) = (jc.n_rows(), jd.n_rows());
        if n_c + n_s == 0 {
            return None;
        }
        let (mut w_row, mut w_col) = (Vec::new(), Vec::new());
        if let Some(w) = coeffs.w {
            if let Some(t) = w.as_any().downcast_ref::<SymTMatrix>() {
                for (&i, &j) in t.irows().iter().zip(t.jcols()) {
                    w_row.push((i.max(j) - 1) as u32);
                    w_col.push((i.min(j) - 1) as u32);
                }
            } else {
                // `w_nonzeros` has already rejected anything but a `DiagMatrix`.
                w_row = (0..n_x as u32).collect();
                w_col = w_row.clone();
            }
        }
        let n_products = jc.n_products() + jd.n_products();
        let nnz_in = (w_row.len() + n_x + jc.col.len() + jd.col.len()) as u64;
        if n_products > MAX_FILL * nnz_in || n_products + nnz_in > i32::MAX as u64 {
            tracing::warn!(
                target: "pounce::kkt", n_products, nnz_in,
                "condensing would fill the KKT system; using the full-space solver"
            );
            return None;
        }

        // Column-major position keys, sorted and deduplicated, are `K`'s
        // pattern; a key's rank is its slot.
        let key = |r: u32, c: u32| (u64::from(c) << 32) | u64::from(r);
        let mut keys: Vec<u64> = Vec::with_capacity((n_products + nnz_in) as usize);
        keys.extend(w_row.iter().zip(&w_col).map(|(&r, &c)| key(r, c)));
        keys.extend((0..n_x as u32).map(|i| key(i, i)));
        jc.for_each_product(|r, c| keys.push(key(r, c)));
        jd.for_each_product(|r, c| keys.push(key(r, c)));
        keys.sort_unstable();
        keys.dedup();
        let mut col_start = vec![0usize; n_x + 1];
        for k in &keys {
            col_start[(k >> 32) as usize + 1] += 1;
        }
        for j in 0..n_x {
            col_start[j + 1] += col_start[j];
        }
        let slot = |r: u32, c: u32| -> u32 {
            let lo = col_start[c as usize];
            let col = &keys[lo..col_start[c as usize + 1]];
            (lo + col.partition_point(|&k| (k as u32) < r)) as u32
        };
        let w_slot = w_row
            .iter()
            .zip(&w_col)
            .map(|(&r, &c)| slot(r, c))
            .collect();
        let diag_slot = (0..n_x as u32).map(|i| slot(i, i)).collect();
        let mut product_slot = Vec::with_capacity(n_products as usize);
        jc.for_each_product(|r, c| product_slot.push(slot(r, c)));
        jd.for_each_product(|r, c| product_slot.push(slot(r, c)));

        Some(System {
            n_x,
            n_s,
            n_c,
            w_val: vec![0.0; w_row.len()],
            w_row,
            w_col,
            hx: vec![0.0; n_x],
            s: vec![0.0; n_s],
            eps_c: vec![0.0; n_c],
            eps_d: vec![0.0; n_s],
            wc: vec![0.0; n_c],
            wd: vec![0.0; n_s],
            shifted: false,
            w_slot,
            diag_slot,
            t: Vec::new(),
            product_slot,
            k_irn: Arc::new(keys.iter().map(|&k| k as u32 as Index + 1).collect()),
            k_jcn: Arc::new(keys.iter().map(|&k| (k >> 32) as Index + 1).collect()),
            k_val: vec![0.0; keys.len()],
            jc,
            jd,
        })
    }

    /// Load the coefficients. `false` when a weight has a sign the
    /// elimination's inertia count does not cover.
    fn refill(&mut self, coeffs: &AugSysCoeffs<'_>) -> bool {
        if let Some(w) = coeffs.w {
            if let Some(t) = w.as_any().downcast_ref::<SymTMatrix>() {
                for (d, &v) in self.w_val.iter_mut().zip(t.values()) {
                    *d = coeffs.w_factor * v;
                }
            } else if let Some(dm) = w.as_any().downcast_ref::<DiagMatrix>() {
                for (d, v) in self.w_val.iter_mut().zip(w_diag_values(dm)) {
                    *d = coeffs.w_factor * v;
                }
            }
        }
        self.jc.refill(gen_t_downcast(coeffs.j_c));
        self.jd.refill(gen_t_downcast(coeffs.j_d));
        fill_diag(&mut self.hx, coeffs.d_x, coeffs.delta_x, 1.0);
        fill_diag(&mut self.s, coeffs.d_s, coeffs.delta_s, 1.0);
        fill_diag(&mut self.eps_c, coeffs.d_c, coeffs.delta_c, 1.0);
        fill_diag(&mut self.eps_d, coeffs.d_d, coeffs.delta_d, 1.0);
        // Written so that a NaN fails too.
        let non_negative = |v: &[Number]| v.iter().all(|&x| x >= 0.0);
        if !(non_negative(&self.s) && non_negative(&self.eps_c) && non_negative(&self.eps_d)) {
            return false;
        }
        for ((w, &s), &e) in self.wd.iter_mut().zip(&self.s).zip(&self.eps_d) {
            *w = s / (1.0 + s * e);
        }
        true
    }

    /// Form `K` from the loaded coefficients.
    fn form(&mut self, shift: Number) {
        self.shifted = false;
        for (w, &e) in self.wc.iter_mut().zip(&self.eps_c) {
            let exact = e >= EXACT_SHIFT_MIN;
            self.shifted |= !exact;
            *w = 1.0 / if exact { e } else { shift };
        }

        self.k_val.fill(0.0);
        for (&slot, &v) in self.w_slot.iter().zip(&self.w_val) {
            self.k_val[slot as usize] += v;
        }
        for (&slot, &v) in self.diag_slot.iter().zip(&self.hx) {
            self.k_val[slot as usize] += v;
        }
        let mut slots = self.product_slot.iter();
        self.jc.add_normal(&self.wc, &mut slots, &mut self.k_val);
        self.jd.add_normal(&self.wd, &mut slots, &mut self.k_val);

        if self.t.is_empty() {
            return;
        }
        for (t, &slot) in self.t.iter_mut().zip(&self.diag_slot) {
            let d = self.k_val[slot as usize].abs();
            // The bounds keep the products below finite. A zero or a NaN
            // fails them too, and is the backend's to judge.
            *t = if d > 1e-100 && d < 1e100 {
                1.0 / d.sqrt()
            } else {
                1.0
            };
        }
        for ((v, &i), &j) in self
            .k_val
            .iter_mut()
            .zip(self.k_irn.iter())
            .zip(self.k_jcn.iter())
        {
            *v *= self.t[i as usize - 1] * self.t[j as usize - 1];
        }
    }

    /// `b = T b`: before and after a solve with the scaled matrix.
    fn scale(&self, b: &mut [Number]) {
        for (b, t) in b.iter_mut().zip(&self.t) {
            *b *= t;
        }
    }

    fn dim(&self) -> usize {
        self.n_x + 2 * self.n_s + self.n_c
    }

    /// Split a packed `(x, s, y_c, y_d)` vector.
    fn split<'a>(&self, v: &'a [Number]) -> [&'a [Number]; 4] {
        let (x, r) = v.split_at(self.n_x);
        let (s, r) = r.split_at(self.n_s);
        let (c, d) = r.split_at(self.n_c);
        [x, s, c, d]
    }

    fn split_mut<'a>(&self, v: &'a mut [Number]) -> [&'a mut [Number]; 4] {
        let (x, r) = v.split_at_mut(self.n_x);
        let (s, r) = r.split_at_mut(self.n_s);
        let (c, d) = r.split_at_mut(self.n_c);
        [x, s, c, d]
    }

    /// Right-hand side of the condensed system.
    fn condense_rhs(&self, rhs: &[Number]) -> Vec<Number> {
        let [rx, rs, rc, rd] = self.split(rhs);
        let mut out = rx.to_vec();
        let tc: Vec<Number> = rc.iter().zip(&self.wc).map(|(r, w)| r * w).collect();
        self.jc.add_trans(&tc, &mut out);
        let td: Vec<Number> = (0..self.n_s)
            .map(|i| self.wd[i] * rd[i] + rs[i] / (1.0 + self.s[i] * self.eps_d[i]))
            .collect();
        self.jd.add_trans(&td, &mut out);
        out
    }

    /// Recover `(x, s, y_c, y_d)` from `x` and add it to `sol`.
    fn expand_add(&self, dx: &[Number], rhs: &[Number], sol: &mut [Number]) {
        let [_, rs, rc, rd] = self.split(rhs);
        let [x, s, c, d] = self.split_mut(sol);
        for (a, b) in x.iter_mut().zip(dx) {
            *a += b;
        }
        for i in 0..self.n_c {
            c[i] += self.wc[i] * (self.jc.row_dot(i, dx) - rc[i]);
        }
        for i in 0..self.n_s {
            let t = self.jd.row_dot(i, dx) - rd[i];
            let yd = self.wd[i] * t - rs[i] / (1.0 + self.s[i] * self.eps_d[i]);
            d[i] += yd;
            s[i] += t - self.eps_d[i] * yd;
        }
    }

    /// `rhs - A sol` for the unshifted augmented matrix.
    fn residual(&self, rhs: &[Number], sol: &[Number]) -> Vec<Number> {
        let mut res = rhs.to_vec();
        let [x, s, c, d] = self.split(sol);
        let [rx, rs, rc, rd] = self.split_mut(&mut res);
        for i in 0..self.n_x {
            rx[i] -= self.hx[i] * x[i];
        }
        for ((&r, &j), &v) in self.w_row.iter().zip(&self.w_col).zip(&self.w_val) {
            let (r, j) = (r as usize, j as usize);
            rx[r] -= v * x[j];
            if r != j {
                rx[j] -= v * x[r];
            }
        }
        self.jc.sub_products(c, rx, x, rc);
        self.jd.sub_products(d, rx, x, rd);
        for i in 0..self.n_c {
            rc[i] += self.eps_c[i] * c[i];
        }
        for i in 0..self.n_s {
            rs[i] += d[i] - self.s[i] * s[i];
            rd[i] += s[i] + self.eps_d[i] * d[i];
        }
        res
    }
}

/// The largest magnitude, or infinity if there is a NaN: a NaN residual must
/// read as "not solved", and a comparison drops it. Eight lanes, so that it
/// vectorizes.
fn norm_inf(v: &[Number]) -> Number {
    let (mut max, mut nan) = ([0.0; 8], [0.0; 8]);
    let mut take = |c: &[Number]| {
        for ((m, n), x) in max.iter_mut().zip(&mut nan).zip(c) {
            let a = x.abs();
            *m = if a > *m { a } else { *m };
            // Zero for a finite entry, NaN for a NaN or an infinity.
            *n += x * 0.0;
        }
    };
    let chunks = v.chunks_exact(8);
    let rest = chunks.remainder();
    chunks.for_each(&mut take);
    take(rest);
    if nan.iter().any(|n| n.is_nan()) {
        return Number::INFINITY;
    }
    max.into_iter().fold(0.0, Number::max)
}

/// Which factorization the current matrix is held in.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Active {
    None,
    Condensed,
    Full,
}

pub struct CondensedAugSystemSolver {
    /// Full-space fallback. Does no work, symbolic included, until first used.
    full: StdAugSystemSolver,
    linsol: TSymLinearSolver,
    sys: System,
    sig: Option<Signature>,
    active: Active,
    /// Permanent fallback to `full`.
    disabled: bool,
    /// `kkt_system=auto` has not decided yet; everything goes to `full`.
    undecided: bool,
    /// `kkt_system=auto` chose to condense, and no condensed solve has been
    /// accepted yet. The first failure then ends it.
    on_trial: bool,
    min_dim: usize,
    /// The next matrix goes to `full` (a quality request).
    full_next: bool,
    /// `full` found the current matrix singular after a solve with it was
    /// accepted. `disabled` takes effect from the next matrix.
    hidden_singular: bool,
    neg_evals: Index,
    last_status: ESymSolverStatus,
    stats: CondensedSummary,
    /// What the sink held when this solver was built: a restoration phase
    /// entered several times builds one each time, for the same report.
    before: CondensedSummary,
    summary_sink: Option<Sink>,
    inertia_sink: Option<Sink>,
    timing: Option<Rc<TimingStatistics>>,
}

impl CondensedAugSystemSolver {
    /// `linsol` factors the condensed matrix, `full` the augmented one when
    /// condensing does not apply. They must not share a backend. `linsol`'s own
    /// refinement is turned off: it would converge on the shifted matrix.
    pub fn new(full: StdAugSystemSolver, mut linsol: TSymLinearSolver) -> Self {
        linsol.disable_inner_refinement();
        Self {
            full,
            linsol,
            sys: System::default(),
            sig: None,
            active: Active::None,
            disabled: false,
            undecided: false,
            on_trial: false,
            min_dim: AUTO_MIN_DIM,
            full_next: false,
            hidden_singular: false,
            neg_evals: 0,
            last_status: ESymSolverStatus::FatalError,
            stats: CondensedSummary::default(),
            before: CondensedSummary::default(),
            summary_sink: None,
            inertia_sink: None,
            timing: None,
        }
    }

    /// `kkt_system=auto`: start full-space, and switch only if the first
    /// regular matrix shows that condensing cuts the factorization work
    /// enough. Until then, and for good if it does not, every solve is exactly
    /// [`StdAugSystemSolver`]'s.
    pub fn auto(mut self) -> Self {
        self.undecided = true;
        self
    }

    /// Record the condensed-path counters, and the *augmented* system's
    /// inertia in place of the condensed one the backend saw, into `sink`.
    /// Counters already there are added to.
    pub fn with_summary_sink(mut self, sink: Sink) -> Self {
        if let Some(c) = sink.lock().ok().and_then(|g| g.condensed.clone()) {
            self.before = c;
        }
        self.summary_sink = Some(sink);
        self
    }

    /// Same contract as [`StdAugSystemSolver::with_inertia_sink`].
    pub fn with_inertia_sink(mut self, sink: Sink) -> Self {
        self.inertia_sink = Some(sink);
        self
    }

    /// Counters so far.
    pub fn stats(&self) -> &CondensedSummary {
        &self.stats
    }

    fn publish(&self) {
        if let Some(mut g) = self.summary_sink.as_ref().and_then(|s| s.lock().ok()) {
            let (was, now) = (&self.before, &self.stats);
            g.condensed = Some(CondensedSummary {
                n_factors: was.n_factors + now.n_factors,
                n_fallbacks: was.n_fallbacks + now.n_fallbacks,
                n_refinement_steps: was.n_refinement_steps + now.n_refinement_steps,
                form_secs: was.form_secs + now.form_secs,
                gave_up: was.gave_up || now.gave_up,
                ..now.clone()
            });
        }
    }

    /// Fall back permanently.
    fn disable(&mut self, why: &str) {
        tracing::warn!(
            target: "pounce::kkt",
            fallbacks = self.stats.n_fallbacks, factors = self.stats.n_factors, why,
            "condensed KKT is off; staying with the full-space solver"
        );
        self.disabled = true;
        self.stats.disabled = true;
        self.stats.gave_up = true;
        self.publish();
    }

    /// `kkt_system=auto`, after `full` factored the matrix of `coeffs`.
    fn decide(&mut self, coeffs: &AugSysCoeffs<'_>) {
        // The multiplier initialization has no Hessian: a different pattern.
        if coeffs.w.is_none() {
            return;
        }
        let (n_c, n_d) = (coeffs.j_c.n_rows() as usize, coeffs.j_d.n_rows() as usize);
        let full_dim = coeffs.j_c.n_cols() as usize + n_c + 2 * n_d;
        let why = if full_dim < self.min_dim {
            "the model is small"
        } else if self.before.gave_up {
            // Declining is not giving up: after a decline the next solver
            // decides for itself, since it may see other matrices.
            "it gave up earlier in this solve"
        } else if self.last_status == ESymSolverStatus::Singular && n_c > 0 {
            "the equality rows may be dependent"
        } else if self.last_status != ESymSolverStatus::Success {
            return;
        } else if !self.pin(coeffs) {
            "condensing does not apply or would fill the matrix"
        } else {
            if !self.sys.refill(coeffs) {
                return;
            }
            self.sys.form(DUAL_SHIFT[0]);
            let guard = self
                .timing
                .as_deref()
                .map(|t| t.linear_system_symbolic_factorization.guard());
            let condensed = self.linsol.predict_factor_flops(&self.sys.k_val);
            drop(guard);
            self.stats.work_ratio = match (self.full.factor_flops(), condensed) {
                (Some(f), Some(c)) if c > 0.0 => Some(f / c),
                _ => None,
            };
            let need = if n_c == 0 {
                AUTO_RATIO_EXACT
            } else {
                AUTO_RATIO_SHIFTED
            };
            match self.stats.work_ratio {
                Some(r) if r >= need => "",
                Some(_) => "it would not save enough work",
                None => "the linear solver does not predict its work",
            }
        };
        self.undecided = false;
        self.disabled = !why.is_empty();
        self.on_trial = !self.disabled;
        self.stats.disabled = self.disabled;
        tracing::info!(
            target: "pounce::kkt",
            work_ratio = self.stats.work_ratio, condensed = !self.disabled, why,
            "kkt_system=auto decided"
        );
        if self.disabled {
            self.sys = System::default();
        }
        if self.stats.work_ratio.is_some() {
            self.publish();
        }
    }

    /// Pin the pattern if it changed. `false` disables condensing.
    fn pin(&mut self, coeffs: &AugSysCoeffs<'_>) -> bool {
        let sig = (
            coeffs.w.map_or(0, w_nonzeros),
            gen_t_downcast(coeffs.j_c).nonzeros() as usize,
            gen_t_downcast(coeffs.j_d).nonzeros() as usize,
            coeffs.j_c.n_cols(),
            coeffs.j_c.n_rows(),
            coeffs.j_d.n_rows(),
        );
        if self.sig == Some(sig) {
            return true;
        }
        let _g = self
            .timing
            .as_deref()
            .map(|t| t.linear_system_symbolic_factorization.guard());
        let Some(sys) = System::new(coeffs) else {
            return false;
        };
        self.sys = sys;
        if self.sys.dim() >= self.min_dim {
            self.sys.t = vec![1.0; self.sys.n_x];
            self.linsol.matrix_arrives_scaled();
        }
        self.stats.dim = self.sys.n_x;
        self.stats.full_dim = self.sys.dim();
        self.stats.nnz = self.sys.k_val.len();
        let ok = self.linsol.initialize_structure_shared(
            self.sys.n_x as Index,
            Arc::clone(&self.sys.k_irn),
            Arc::clone(&self.sys.k_jcn),
        ) == ESymSolverStatus::Success;
        self.sig = ok.then_some(sig);
        ok
    }

    fn backsolve(&mut self, b: &mut [Number]) -> ESymSolverStatus {
        let _g = self
            .timing
            .as_deref()
            .map(|t| t.linear_system_back_solve.guard());
        self.sys.scale(b);
        let st = self
            .linsol
            .multi_solve(&self.sys.k_val, false, 1, b, false, 0);
        self.sys.scale(b);
        st
    }

    /// Expand the condensed solution `dx` and refine it. Returns the best
    /// solution found and whether its residual reached [`REFINE_ACCEPT`];
    /// `None` when a back-solve failed.
    fn refine(&mut self, rhs: &[Number], dx: &[Number]) -> Option<(Vec<Number>, bool)> {
        let mut sol = vec![0.0; rhs.len()];
        self.sys.expand_add(dx, rhs, &mut sol);
        let norm_rhs = norm_inf(rhs);
        let ratio = |sol: &[Number], res: &[Number]| {
            let r = norm_inf(res);
            if r == 0.0 {
                0.0
            } else {
                r / (norm_inf(sol).min(1e6 * norm_rhs) + norm_rhs)
            }
        };
        let mut res = self.sys.residual(rhs, &sol);
        let mut best = ratio(&sol, &res);
        for _ in 0..MAX_REFINE_STEPS {
            if best <= REFINE_TARGET {
                break;
            }
            let mut b = self.sys.condense_rhs(&res);
            if self.backsolve(&mut b) != ESymSolverStatus::Success {
                return None;
            }
            self.stats.n_refinement_steps += 1;
            let mut trial = sol.clone();
            self.sys.expand_add(&b, &res, &mut trial);
            let trial_res = self.sys.residual(rhs, &trial);
            let r = ratio(&trial, &trial_res);
            if r >= best || r.is_nan() {
                break;
            }
            let stalled = r > 0.5 * best;
            (sol, res, best) = (trial, trial_res, r);
            if stalled {
                break;
            }
        }
        if best > REFINE_ACCEPT {
            tracing::debug!(
                target: "pounce::kkt", residual = best,
                "condensed solve did not refine"
            );
        }
        Some((sol, best <= REFINE_ACCEPT))
    }

    fn pack(&self, rhs: &AugSysRhs<'_>) -> Vec<Number> {
        let mut v = vec![0.0; self.sys.dim()];
        let [x, s, c, d] = self.sys.split_mut(&mut v);
        copy_vec(rhs.rhs_x, x);
        copy_vec(rhs.rhs_s, s);
        copy_vec(rhs.rhs_c, c);
        copy_vec(rhs.rhs_d, d);
        v
    }

    fn unpack(&self, v: &[Number], sol: &mut AugSysSol<'_>) {
        let [x, s, c, d] = self.sys.split(v);
        write_vec(sol.sol_x, x);
        write_vec(sol.sol_s, s);
        write_vec(sol.sol_c, c);
        write_vec(sol.sol_d, d);
    }

    /// `None` hands this matrix to the full-space solver.
    fn solve_condensed(
        &mut self,
        coeffs: &AugSysCoeffs<'_>,
        rhs: &AugSysRhs<'_>,
        sol: &mut AugSysSol<'_>,
        check_neg_evals: bool,
    ) -> Option<ESymSolverStatus> {
        let timing = self.timing.clone();
        let guard = timing
            .as_deref()
            .map(|t| t.linear_system_factorization.guard());
        if !self.sys.refill(coeffs) {
            return None;
        }
        let packed = self.pack(rhs);
        let mut dx = Vec::new();
        let mut status = ESymSolverStatus::Singular;
        for shift in DUAL_SHIFT {
            let t0 = Instant::now();
            self.sys.form(shift);
            self.stats.form_secs += t0.elapsed().as_secs_f64();
            dx = self.sys.condense_rhs(&packed);
            self.sys.scale(&mut dx);
            status = self
                .linsol
                .multi_solve(&self.sys.k_val, true, 1, &mut dx, check_neg_evals, 0);
            self.sys.scale(&mut dx);
            self.stats.n_factors += 1;
            if status != ESymSolverStatus::Singular || self.sys.n_c == 0 {
                break;
            }
        }
        drop(guard);
        if !matches!(
            status,
            ESymSolverStatus::Success | ESymSolverStatus::WrongInertia
        ) {
            tracing::debug!(
                target: "pounce::kkt", ?status,
                "condensed matrix did not factor; using the full-space solver"
            );
            return None;
        }
        if status == ESymSolverStatus::WrongInertia && self.sys.shifted {
            tracing::debug!(
                target: "pounce::kkt",
                "wrong inertia of a shifted matrix; asking the full-space solver"
            );
            return None;
        }
        let m = self.sys.n_c + self.sys.n_s;
        let neg = if self.linsol.provides_inertia() {
            self.linsol.number_of_neg_evals()
        } else {
            0
        };
        self.neg_evals = m as Index + neg;
        self.publish_inertia(coeffs, neg as usize, m);
        if status == ESymSolverStatus::Success {
            let (full, converged) = self.refine(&packed, &dx)?;
            if !converged {
                return None;
            }
            self.unpack(&full, sol);
            self.active = Active::Condensed;
        }
        Some(status)
    }

    /// Another right-hand side for the matrix the condensed factor holds.
    ///
    /// When it does not refine, or the caller asked for better quality, the
    /// same matrix is factored full-space. If *that* is singular the equality
    /// rows are dependent, which the shift had hidden. The condensed step is
    /// then kept: the caller regularizes on `solve`'s verdict only, and would
    /// drop the whole direction on a `Singular` from here.
    fn resolve_condensed(
        &mut self,
        coeffs: &AugSysCoeffs<'_>,
        rhs: &AugSysRhs<'_>,
        sol: &mut AugSysSol<'_>,
    ) -> ESymSolverStatus {
        let want_full = std::mem::take(&mut self.full_next);
        let packed = self.pack(rhs);
        let mut dx = self.sys.condense_rhs(&packed);
        let best = if self.backsolve(&mut dx) == ESymSolverStatus::Success {
            self.refine(&packed, &dx)
        } else {
            None
        };
        let good = best.as_ref().is_some_and(|b| b.1) && !want_full;
        if !good && !self.hidden_singular {
            self.stats.n_fallbacks += 1;
            let st = self.full.solve(coeffs, rhs, sol, false, 0);
            if st != ESymSolverStatus::Singular {
                self.active = Active::Full;
                self.publish();
                return st;
            }
            self.hidden_singular = true;
        }
        self.publish();
        match best {
            Some((v, _)) => {
                self.unpack(&v, sol);
                ESymSolverStatus::Success
            }
            None => ESymSolverStatus::Singular,
        }
    }

    fn publish_inertia(&self, coeffs: &AugSysCoeffs<'_>, neg: usize, m: usize) {
        if !self.linsol.provides_inertia() {
            return;
        }
        let inertia = Some((self.sys.n_x - neg + self.sys.n_s, m + neg, 0));
        if let Some(mut g) = self.summary_sink.as_ref().and_then(|s| s.lock().ok()) {
            g.last_inertia = inertia;
        }
        if coeffs.delta_x == 0.0
            && coeffs.delta_s == 0.0
            && coeffs.delta_c == 0.0
            && coeffs.delta_d == 0.0
            && let Some(mut g) = self.inertia_sink.as_ref().and_then(|s| s.lock().ok())
        {
            g.last_inertia_unregularized = inertia;
        }
    }

    fn uses_full(&self) -> bool {
        self.disabled || self.undecided || self.active == Active::Full
    }
}

impl AugSystemSolver for CondensedAugSystemSolver {
    fn provides_inertia(&self) -> bool {
        self.linsol.provides_inertia()
    }

    fn singularity_certified(&self) -> bool {
        // The condensed path never returns `Singular`: it goes full-space.
        self.uses_full() && self.full.singularity_certified()
    }

    fn inertia_match_is_noise(&self) -> bool {
        self.uses_full() && self.full.inertia_match_is_noise()
    }

    fn number_of_neg_evals(&self) -> Index {
        if self.uses_full() {
            self.full.number_of_neg_evals()
        } else {
            self.neg_evals
        }
    }

    fn system_dim(&self) -> Index {
        if self.uses_full() {
            self.full.system_dim()
        } else {
            self.sys.dim() as Index
        }
    }

    fn kkt_triplets(&self) -> Option<(Index, Vec<Index>, Vec<Index>, Vec<Number>)> {
        // The condensed matrix is not the KKT matrix the debugger means.
        if self.uses_full() {
            self.full.kkt_triplets()
        } else {
            None
        }
    }

    fn l_factor(&self, want_values: bool) -> Option<FactorPattern> {
        if self.uses_full() {
            self.full.l_factor(want_values)
        } else {
            None
        }
    }

    fn increase_quality(&mut self) -> bool {
        if self.uses_full() {
            return self.full.increase_quality();
        }
        // Nothing better exists for a matrix the full-space solver found
        // singular; the caller then regularizes.
        self.full_next = !self.hidden_singular;
        self.full_next
    }

    fn last_solve_status(&self) -> ESymSolverStatus {
        self.last_status
    }

    fn set_timing_stats(&mut self, timing: Rc<TimingStatistics>) {
        self.timing = Some(Rc::clone(&timing));
        self.full.set_timing_stats(timing);
    }

    fn set_diagnostics(&mut self, diag: Rc<DiagnosticsState>) {
        // A KKT dump records what the full-space solver factors, so only
        // matrices that fell back are dumped.
        self.full.set_diagnostics(diag);
    }

    fn set_slack_scaling(&mut self, nx: Index, s_scale: &[Number]) {
        // Scales the slack block, which the condensed matrix does not have.
        self.full.set_slack_scaling(nx, s_scale);
    }

    fn solve(
        &mut self,
        coeffs: &AugSysCoeffs<'_>,
        rhs: &AugSysRhs<'_>,
        sol: &mut AugSysSol<'_>,
        check_neg_evals: bool,
        num_neg_evals: Index,
    ) -> ESymSolverStatus {
        self.active = Active::None;
        if std::mem::take(&mut self.hidden_singular) {
            self.disable("the equality rows are dependent");
        }
        let mut try_condensed = !self.disabled && !self.undecided;
        if try_condensed {
            let full_next = std::mem::take(&mut self.full_next);
            if !self.pin(coeffs) {
                self.disabled = true;
            } else {
                if !full_next
                    && let Some(st) = self.solve_condensed(coeffs, rhs, sol, check_neg_evals)
                {
                    self.on_trial &= st != ESymSolverStatus::Success;
                    self.publish();
                    self.last_status = st;
                    return st;
                }
                self.stats.n_fallbacks += 1;
                let n = self.stats.n_fallbacks;
                if self.on_trial {
                    self.disable("its first matrix fell back");
                    try_condensed = false;
                } else if n >= MIN_STRIKES && 4 * n > self.stats.n_factors {
                    self.disable("it keeps falling back");
                    try_condensed = false;
                }
                self.publish();
            }
        }
        self.active = Active::Full;
        self.last_status = self
            .full
            .solve(coeffs, rhs, sol, check_neg_evals, num_neg_evals);
        // Dependent equality rows. The shift hides them from `K`, so its
        // verdicts mean nothing until they are gone, which is rare.
        if try_condensed && self.sys.shifted && self.last_status == ESymSolverStatus::Singular {
            self.disable("the equality rows are dependent");
        }
        if self.undecided {
            self.decide(coeffs);
        }
        self.last_status
    }

    fn resolve(
        &mut self,
        coeffs: &AugSysCoeffs<'_>,
        rhs: &AugSysRhs<'_>,
        sol: &mut AugSysSol<'_>,
    ) -> ESymSolverStatus {
        self.last_status = match self.active {
            Active::Full => self.full.resolve(coeffs, rhs, sol),
            Active::None => return self.solve(coeffs, rhs, sol, false, 0),
            Active::Condensed => self.resolve_condensed(coeffs, rhs, sol),
        };
        self.last_status
    }

    fn try_resolve_many_flat(
        &mut self,
        coeffs: &AugSysCoeffs<'_>,
        packed_rhs: &mut [Number],
        nrhs: usize,
    ) -> Option<ESymSolverStatus> {
        // `None` has the caller solve one column at a time, which a condensed
        // factor needs: each column is refined on its own.
        if self.active != Active::Full {
            return None;
        }
        let st = self.full.try_resolve_many_flat(coeffs, packed_rhs, nrhs)?;
        self.last_status = st;
        Some(st)
    }

    fn multi_solve_matches_single_solve(&self, nrhs: usize) -> bool {
        // The same condition as `try_resolve_many_flat`, which declines
        // otherwise: the caller then solves one column at a time.
        self.active == Active::Full && self.full.multi_solve_matches_single_solve(nrhs)
    }
}

#[cfg(test)]
mod tests {
    //! One test per way out of the solver. Each asserts the counters as well
    //! as the answer: the fallback solves the same system, so a condensed path
    //! that never ran would return the right numbers too.

    use super::*;
    use pounce_feral::FeralSolverInterface;
    use pounce_linalg::dense_vector::{DenseVector, DenseVectorSpace};
    use pounce_linalg::triplet::{GenTMatrixSpace, SymTMatrixSpace};
    use pounce_linalg::{Matrix, Vector};
    use pounce_linsol::{EMatrixFormat, SparseSymLinearSolverInterface};

    fn vector(v: &[Number]) -> DenseVector {
        let mut out = DenseVectorSpace::new(v.len() as Index).make_new_dense();
        out.set_values(v);
        out
    }

    fn jacobian(rows: usize, cols: usize, t: &[(Index, Index, Number)]) -> GenTMatrix {
        let mut m = GenTMatrix::new(GenTMatrixSpace::new(
            rows as Index,
            cols as Index,
            t.iter().map(|e| e.0).collect(),
            t.iter().map(|e| e.1).collect(),
        ));
        m.set_values(&t.iter().map(|e| e.2).collect::<Vec<_>>());
        m
    }

    struct Case {
        w: SymTMatrix,
        d_x: DenseVector,
        d_s: DenseVector,
        d_c: Option<DenseVector>,
        d_d: Option<DenseVector>,
        j_c: GenTMatrix,
        j_d: GenTMatrix,
        delta_c: Number,
        delta_d: Number,
    }

    /// Four variables, two equalities, two inequalities. `j_c` repeats an
    /// entry and lists rows out of order; `w` has an off-diagonal. `w44` sets
    /// the curvature of the one direction (x4) no row restricts much.
    fn case(w44: Number) -> Case {
        let mut w = SymTMatrix::new(SymTMatrixSpace::new(
            4,
            vec![1, 2, 2, 3, 4],
            vec![1, 1, 2, 3, 4],
        ));
        w.set_values(&[2.0, 0.5, 3.0, 1.0, w44]);
        Case {
            w,
            d_x: vector(&[0.1, 0.0, 0.2, 0.0]),
            d_s: vector(&[1e-6, 1e5]),
            d_c: None,
            d_d: None,
            j_c: jacobian(
                2,
                4,
                &[
                    (2, 3, -1.0),
                    (1, 2, 0.25),
                    (1, 1, 1.0),
                    (1, 2, 0.75),
                    (2, 1, 2.0),
                ],
            ),
            j_d: jacobian(2, 4, &[(1, 4, 1.0), (1, 1, 1.0), (2, 2, 1.0), (2, 3, 3.0)]),
            delta_c: 0.0,
            delta_d: 0.0,
        }
    }

    impl Case {
        fn coeffs(&self) -> AugSysCoeffs<'_> {
            AugSysCoeffs {
                w: Some(&self.w),
                w_factor: 1.0,
                d_x: Some(&self.d_x),
                delta_x: 0.0,
                d_s: Some(&self.d_s),
                delta_s: 0.0,
                j_c: &self.j_c,
                d_c: self.d_c.as_ref().map(|v| v as &dyn Vector),
                delta_c: self.delta_c,
                j_d: &self.j_d,
                d_d: self.d_d.as_ref().map(|v| v as &dyn Vector),
                delta_d: self.delta_d,
            }
        }

        fn run(
            &self,
            solver: &mut dyn AugSystemSolver,
            scale: Number,
            reuse: bool,
        ) -> (ESymSolverStatus, Vec<Number>) {
            let n = self.j_c.n_cols() as usize;
            let (nc, nd) = (self.j_c.n_rows() as usize, self.j_d.n_rows() as usize);
            let rhs = |len: usize, off: usize| {
                vector(
                    &(0..len)
                        .map(|i| scale * ((i + off) as Number * 0.7 - 1.3))
                        .collect::<Vec<_>>(),
                )
            };
            let (rx, rs, rc, rd) = (rhs(n, 0), rhs(nd, 1), rhs(nc, 5), rhs(nd, 3));
            let zero = |len: usize| vector(&vec![0.0; len]);
            let (mut x, mut s, mut c, mut d) = (zero(n), zero(nd), zero(nc), zero(nd));
            let rhs = AugSysRhs {
                rhs_x: &rx,
                rhs_s: &rs,
                rhs_c: &rc,
                rhs_d: &rd,
            };
            let mut sol = AugSysSol {
                sol_x: &mut x,
                sol_s: &mut s,
                sol_c: &mut c,
                sol_d: &mut d,
            };
            let st = if reuse {
                solver.resolve(&self.coeffs(), &rhs, &mut sol)
            } else {
                solver.solve(&self.coeffs(), &rhs, &mut sol, true, (nc + nd) as Index)
            };
            let mut out = x.expanded_values();
            for v in [&s, &c, &d] {
                out.extend(v.expanded_values());
            }
            (st, out)
        }
    }

    fn backend() -> TSymLinearSolver {
        TSymLinearSolver::new(Box::new(FeralSolverInterface::new()), None, false)
    }

    fn full() -> StdAugSystemSolver {
        StdAugSystemSolver::new(backend())
    }

    fn condensed() -> CondensedAugSystemSolver {
        CondensedAugSystemSolver::new(full(), backend())
    }

    fn assert_close(got: &[Number], want: &[Number]) {
        let scale = norm_inf(want);
        for (i, (a, b)) in got.iter().zip(want).enumerate() {
            assert!((a - b).abs() <= 1e-8 * scale, "entry {i}: {a} vs {b}");
        }
    }

    #[test]
    fn matches_full_space_without_regularization() {
        let c = case(4.0);
        let (mut cond, mut std) = (condensed(), full());
        let ((st, x), (st_ref, x_ref)) =
            (c.run(&mut cond, 1.0, false), c.run(&mut std, 1.0, false));
        assert_eq!((st, st_ref), (ESymSolverStatus::Success, st));
        assert_close(&x, &x_ref);
        assert_eq!(cond.number_of_neg_evals(), 4);
        assert_eq!((cond.stats().n_factors, cond.stats().n_fallbacks), (1, 0));
        assert!(
            cond.stats().n_refinement_steps > 0,
            "the shift needs undoing"
        );

        // A second right-hand side reuses the condensed factor.
        let (st, x) = c.run(&mut cond, -3.0, true);
        assert_eq!(st, ESymSolverStatus::Success);
        assert_close(&x, &c.run(&mut std, -3.0, true).1);
        assert_eq!((cond.stats().n_factors, cond.stats().n_fallbacks), (1, 0));
    }

    /// The scaled matrix has a unit diagonal and, when positive definite,
    /// nothing larger. A diagonal entry that has no usable root is left alone.
    #[test]
    fn the_condensed_matrix_is_equilibrated() {
        let c = case(4.0);
        let mut s = condensed();
        s.min_dim = 0;
        assert!(s.pin(&c.coeffs()) && s.sys.refill(&c.coeffs()));
        s.sys.form(1e-8);
        assert!(s.sys.t.iter().any(|&t| t < 1e-3), "nothing to scale");
        for &d in &s.sys.diag_slot {
            assert!((s.sys.k_val[d as usize] - 1.0).abs() < 1e-12);
        }
        assert!(norm_inf(&s.sys.k_val) <= 1.0 + 1e-12);

        for (entry, t) in [(0.0, 1.0), (1e-200, 1.0), (1e200, 1.0), (-4.0, 0.5)] {
            let mut c = inequalities_only();
            c.w.set_values(&[0.0; 5]);
            c.j_d = jacobian(2, 4, &[]);
            c.d_x = vector(&[entry, 1.0, 1.0, 1.0]);
            let mut s = condensed();
            s.min_dim = 0;
            assert!(s.pin(&c.coeffs()) && s.sys.refill(&c.coeffs()));
            s.sys.form(1e-8);
            assert_eq!(s.sys.t[0], t, "{entry}");
        }
    }

    /// Scaled or not, for a new matrix and for another right-hand side.
    #[test]
    fn scaling_starts_at_the_size_floor() {
        let c = case(4.0);
        for (min_dim, scaled) in [(10, true), (11, false)] {
            let (mut cond, mut std) = (condensed(), full());
            cond.min_dim = min_dim;
            for (rhs, reuse) in [(1.0, false), (-3.0, true)] {
                let (st, x) = c.run(&mut cond, rhs, reuse);
                assert_eq!(st, ESymSolverStatus::Success);
                assert_close(&x, &c.run(&mut std, rhs, reuse).1);
            }
            assert_eq!(cond.sys.t.is_empty(), !scaled);
            assert_eq!((cond.stats().n_factors, cond.stats().n_fallbacks), (1, 0));
        }
    }

    #[test]
    fn the_norm_sees_every_entry() {
        for n in [0, 1, 7, 8, 9, 16, 23] {
            let v = vec![0.5; n];
            assert_eq!(norm_inf(&v), if n == 0 { 0.0 } else { 0.5 });
            for i in 0..n {
                let with = |x: Number| {
                    let mut v = v.clone();
                    v[i] = x;
                    norm_inf(&v)
                };
                assert_eq!(with(-3.0), 3.0);
                for x in [Number::NAN, Number::INFINITY, Number::NEG_INFINITY] {
                    assert_eq!(with(x), Number::INFINITY);
                }
            }
        }
    }

    /// With every dual diagonal present the elimination is exact.
    #[test]
    fn matches_full_space_with_dual_diagonals() {
        let mut c = case(4.0);
        c.d_c = Some(vector(&[0.3, 2.0]));
        c.d_d = Some(vector(&[0.4, 5.0]));
        c.delta_c = 1e-4;
        c.delta_d = 1e-4;
        let (mut cond, mut std) = (condensed(), full());
        let (st, x) = c.run(&mut cond, 1.0, false);
        assert_eq!(st, ESymSolverStatus::Success);
        assert_close(&x, &c.run(&mut std, 1.0, false).1);
        assert_eq!(cond.stats().n_fallbacks, 0);
        assert!(cond.stats().n_refinement_steps <= 1, "no shift to undo");
    }

    /// Exact elimination: the condensed verdict stands on its own.
    #[test]
    fn reports_the_full_space_inertia_when_it_is_wrong() {
        let mut c = case(-4.0);
        c.d_c = Some(vector(&[0.3, 2.0]));
        let (mut cond, mut std) = (condensed(), full());
        for s in [&mut cond as &mut dyn AugSystemSolver, &mut std] {
            assert_eq!(c.run(s, 1.0, false).0, ESymSolverStatus::WrongInertia);
            assert_eq!(s.number_of_neg_evals(), 5);
        }
        assert_eq!((cond.stats().n_factors, cond.stats().n_fallbacks), (1, 0));
    }

    /// Shifted elimination: `K` can be indefinite where the reduced Hessian is
    /// not, so the full-space solver decides. Here it agrees, then disagrees.
    #[test]
    fn a_shifted_inertia_verdict_is_confirmed_full_space() {
        let c = case(-4.0);
        let mut cond = condensed();
        assert_eq!(
            c.run(&mut cond, 1.0, false).0,
            ESymSolverStatus::WrongInertia
        );
        assert_eq!(cond.number_of_neg_evals(), 5);
        assert_eq!((cond.stats().n_factors, cond.stats().n_fallbacks), (1, 1));

        // Curvature -1e9 along x1, which the equality x1 = r pins: `K` has
        // `-1e9 + 1/1e-8 < 0` there although the reduced Hessian is positive.
        let mut c = case(4.0);
        c.d_x = vector(&[-1e9, 0.0, 0.0, 0.0]);
        c.j_c = jacobian(2, 4, &[(1, 1, 1.0), (2, 2, 1.0)]);
        let mut cond = condensed();
        let (st, x) = c.run(&mut cond, 1.0, false);
        assert_eq!(st, ESymSolverStatus::Success);
        assert_close(&x, &c.run(&mut full(), 1.0, false).1);
        assert_eq!((cond.stats().n_factors, cond.stats().n_fallbacks), (1, 1));
    }

    /// Two copies of a row with different right-hand sides: the shifted system
    /// factors, but no refinement can solve the singular one it stands for.
    /// The full-space factorization must be the one that answers.
    #[test]
    fn rank_deficient_rows_go_full_space() {
        let mut c = case(4.0);
        c.j_c = jacobian(2, 4, &[(1, 1, 1.0), (1, 2, 1.0), (2, 1, 1.0), (2, 2, 1.0)]);
        let (mut cond, mut std) = (condensed(), full());
        let (st, _) = c.run(&mut cond, 1.0, false);
        assert_eq!(st, c.run(&mut std, 1.0, false).0);
        assert_eq!((cond.stats().n_factors, cond.stats().n_fallbacks), (1, 1));

        // The δ_c the caller answers with is solved condensed again.
        c.delta_c = 1e-8;
        assert_eq!(c.run(&mut cond, 1.0, false).0, ESymSolverStatus::Success);
        assert_eq!((cond.stats().n_factors, cond.stats().n_fallbacks), (2, 1));

        // Kept up, the failures turn the path off.
        c.delta_c = 0.0;
        for _ in 0..3 {
            c.run(&mut cond, 1.0, false);
        }
        assert!(cond.stats().disabled);
        let n = cond.stats().n_factors;
        c.delta_c = 1e-8;
        assert_eq!(c.run(&mut cond, 1.0, false).0, ESymSolverStatus::Success);
        assert_eq!(cond.stats().n_factors, n, "no condensed attempt once off");
    }

    /// FERAL, except that the first `singular` factorizations are reported
    /// singular whatever the matrix.
    struct Flaky {
        inner: FeralSolverInterface,
        singular: usize,
    }

    impl SparseSymLinearSolverInterface for Flaky {
        fn initialize_structure(
            &mut self,
            dim: Index,
            nonzeros: Index,
            ia: &[Index],
            ja: &[Index],
        ) -> ESymSolverStatus {
            self.inner.initialize_structure(dim, nonzeros, ia, ja)
        }
        fn values_array_mut(&mut self) -> &mut [Number] {
            self.inner.values_array_mut()
        }
        fn multi_solve(
            &mut self,
            new_matrix: bool,
            ia: &[Index],
            ja: &[Index],
            nrhs: Index,
            rhs: &mut [Number],
            check: bool,
            neg: Index,
        ) -> ESymSolverStatus {
            if new_matrix && self.singular > 0 {
                self.singular -= 1;
                return ESymSolverStatus::Singular;
            }
            self.inner
                .multi_solve(new_matrix, ia, ja, nrhs, rhs, check, neg)
        }
        fn number_of_neg_evals(&self) -> Index {
            self.inner.number_of_neg_evals()
        }
        fn increase_quality(&mut self) -> bool {
            self.inner.increase_quality()
        }
        fn provides_inertia(&self) -> bool {
            true
        }
        fn matrix_format(&self) -> EMatrixFormat {
            self.inner.matrix_format()
        }
    }

    #[test]
    fn a_singular_verdict_is_retried_once_with_a_larger_shift() {
        let c = case(4.0);
        let want = c.run(&mut full(), 1.0, false).1;
        for (singular, fallbacks) in [(1, 0), (2, 1)] {
            let flaky = Flaky {
                inner: FeralSolverInterface::new(),
                singular,
            };
            let mut cond = CondensedAugSystemSolver::new(
                full(),
                TSymLinearSolver::new(Box::new(flaky), None, false),
            );
            let (st, x) = c.run(&mut cond, 1.0, false);
            assert_eq!(st, ESymSolverStatus::Success);
            assert_close(&x, &want);
            let s = cond.stats();
            assert_eq!((s.n_factors, s.n_fallbacks), (2, fallbacks));
        }
    }

    fn with_singular_full(singular: usize) -> CondensedAugSystemSolver {
        let flaky = Flaky {
            inner: FeralSolverInterface::new(),
            singular,
        };
        let full = StdAugSystemSolver::new(TSymLinearSolver::new(Box::new(flaky), None, false));
        CondensedAugSystemSolver::new(full, backend())
    }

    /// The caller answers a `Singular` from `solve` with `δ_c`, so it gets
    /// one, and condensing ends: the shift would hide the next one.
    #[test]
    fn a_singular_full_space_verdict_ends_condensing() {
        let c = case(-4.0);
        let mut cond = with_singular_full(1);
        assert_eq!(c.run(&mut cond, 1.0, false).0, ESymSolverStatus::Singular);
        assert!(cond.stats().disabled);
        let c = case(4.0);
        assert_eq!(c.run(&mut cond, 1.0, false).0, ESymSolverStatus::Success);
        assert_eq!((cond.stats().n_factors, cond.stats().n_fallbacks), (1, 1));
    }

    /// The caller drops the whole direction on a `Singular` from `resolve`,
    /// so there the condensed step stands and the next matrix goes full-space.
    #[test]
    fn a_singularity_found_on_resolve_keeps_the_condensed_step() {
        let c = case(4.0);
        let mut cond = with_singular_full(1);
        c.run(&mut cond, 1.0, false);
        assert!(cond.increase_quality());
        let want = c.run(&mut full(), -3.0, false).1;
        for _ in 0..2 {
            let (st, x) = c.run(&mut cond, -3.0, true);
            assert_eq!(st, ESymSolverStatus::Success);
            assert_close(&x, &want);
        }
        assert_eq!((cond.stats().n_factors, cond.stats().n_fallbacks), (1, 1));
        assert!(!cond.increase_quality(), "nothing better to offer");
        c.run(&mut cond, 1.0, false);
        assert!(cond.stats().disabled);
        assert_eq!(cond.stats().n_factors, 1);
    }

    #[test]
    fn a_quality_request_is_answered_full_space() {
        let c = case(4.0);
        let mut cond = condensed();
        c.run(&mut cond, 1.0, false);
        assert!(cond.increase_quality());
        let (st, x) = c.run(&mut cond, 1.0, true);
        assert_eq!(st, ESymSolverStatus::Success);
        assert_close(&x, &c.run(&mut full(), 1.0, false).1);
        assert_eq!((cond.stats().n_factors, cond.stats().n_fallbacks), (1, 1));
        // One matrix only.
        c.run(&mut cond, 1.0, false);
        assert_eq!((cond.stats().n_factors, cond.stats().n_fallbacks), (2, 1));
    }

    #[test]
    fn a_negative_weight_goes_full_space() {
        let mut c = case(4.0);
        c.d_s = vector(&[-1.0, 1.0]);
        let (mut cond, mut std) = (condensed(), full());
        assert_eq!(
            c.run(&mut cond, 1.0, false).0,
            c.run(&mut std, 1.0, false).0
        );
        assert_eq!((cond.stats().n_factors, cond.stats().n_fallbacks), (0, 1));
    }

    #[test]
    fn a_dense_row_is_never_condensed() {
        let n = 200;
        let diag: Vec<Index> = (1..=n).collect();
        let mut w = SymTMatrix::new(SymTMatrixSpace::new(n, diag.clone(), diag.clone()));
        w.set_values(&vec![2.0; n as usize]);
        let row: Vec<_> = diag.iter().map(|&j| (1, j, 1.0)).collect();
        let c = Case {
            w,
            d_x: vector(&vec![0.0; n as usize]),
            d_s: vector(&[1.0]),
            d_c: None,
            d_d: None,
            j_c: jacobian(1, n as usize, &row),
            j_d: jacobian(1, n as usize, &[(1, 1, 1.0)]),
            delta_c: 0.0,
            delta_d: 0.0,
        };
        let (mut cond, mut std) = (condensed(), full());
        let (st, x) = c.run(&mut cond, 1.0, false);
        assert_eq!(st, ESymSolverStatus::Success);
        assert_close(&x, &c.run(&mut std, 1.0, false).1);
        assert_eq!(cond.stats().n_factors, 0);
    }

    /// FERAL with a made-up work prediction.
    struct Predicts(FeralSolverInterface, Option<f64>);

    impl SparseSymLinearSolverInterface for Predicts {
        fn initialize_structure(
            &mut self,
            dim: Index,
            nonzeros: Index,
            ia: &[Index],
            ja: &[Index],
        ) -> ESymSolverStatus {
            self.0.initialize_structure(dim, nonzeros, ia, ja)
        }
        fn values_array_mut(&mut self) -> &mut [Number] {
            self.0.values_array_mut()
        }
        fn multi_solve(
            &mut self,
            new_matrix: bool,
            ia: &[Index],
            ja: &[Index],
            nrhs: Index,
            rhs: &mut [Number],
            check: bool,
            neg: Index,
        ) -> ESymSolverStatus {
            self.0
                .multi_solve(new_matrix, ia, ja, nrhs, rhs, check, neg)
        }
        fn number_of_neg_evals(&self) -> Index {
            self.0.number_of_neg_evals()
        }
        fn increase_quality(&mut self) -> bool {
            self.0.increase_quality()
        }
        fn provides_inertia(&self) -> bool {
            true
        }
        fn matrix_format(&self) -> EMatrixFormat {
            self.0.matrix_format()
        }
        fn predict_factor_flops(&mut self) -> Option<f64> {
            self.1
        }
    }

    /// `auto` with the size gate off and a chosen work ratio on `c`.
    fn auto(c: &Case, ratio: Option<f64>) -> CondensedAugSystemSolver {
        let mut f = full();
        c.run(&mut f, 1.0, false);
        let flops = f.factor_flops().expect("FERAL counts its work");
        let k = Predicts(FeralSolverInterface::new(), ratio.map(|r| flops / r));
        let k = TSymLinearSolver::new(Box::new(k), None, false);
        let mut s = CondensedAugSystemSolver::new(full(), k).auto();
        s.min_dim = 0;
        s
    }

    fn inequalities_only() -> Case {
        let mut c = case(4.0);
        c.j_c = jacobian(0, 4, &[]);
        c
    }

    /// Both thresholds from both sides, and a backend that cannot predict.
    /// The first matrix is full-space every time, digit for digit.
    #[test]
    fn auto_decides_on_the_work_ratio_after_one_full_space_matrix() {
        for (c, ratio, on) in [
            (case(4.0), Some(2.1), true),
            (case(4.0), Some(1.9), false),
            (inequalities_only(), Some(1.6), true),
            (inequalities_only(), Some(1.4), false),
            (inequalities_only(), None, false),
        ] {
            let (mut s, mut std) = (auto(&c, ratio), full());
            assert_eq!(c.run(&mut s, 1.0, false), c.run(&mut std, 1.0, false));
            assert_eq!(s.stats().n_factors, 0);
            assert_eq!(c.run(&mut s, 2.0, true), c.run(&mut std, 2.0, true));
            let (st, x) = c.run(&mut s, 1.0, false);
            assert_eq!(st, ESymSolverStatus::Success);
            assert_close(&x, &c.run(&mut std, 1.0, false).1);
            assert_eq!((s.stats().n_factors, s.stats().disabled), (on as u64, !on));
            match (s.stats().work_ratio, ratio) {
                (Some(a), Some(b)) => assert!((a - b).abs() < 1e-9),
                (a, b) => assert_eq!(a, b),
            }
        }
    }

    #[test]
    fn auto_leaves_small_models_alone() {
        let c = inequalities_only();
        let mut s = auto(&c, Some(100.0));
        s.min_dim = AUTO_MIN_DIM;
        for _ in 0..2 {
            c.run(&mut s, 1.0, false);
        }
        assert_eq!((s.stats().n_factors, s.stats().work_ratio), (0, None));
    }

    /// A wrong inertia puts the decision off; a singular matrix with equality
    /// rows settles it, since the shift would hide the next one.
    #[test]
    fn auto_waits_for_a_regular_matrix() {
        let good = case(4.0);
        let mut s = auto(&good, Some(100.0));
        let st = case(-4.0).run(&mut s, 1.0, false).0;
        assert_eq!(st, ESymSolverStatus::WrongInertia);
        assert!(s.undecided);
        good.run(&mut s, 1.0, false);
        good.run(&mut s, 1.0, false);
        assert_eq!(s.stats().n_factors, 1);

        let mut s = with_singular_full(1).auto();
        s.min_dim = 0;
        assert_eq!(good.run(&mut s, 1.0, false).0, ESymSolverStatus::Singular);
        assert!(!s.undecided);
        assert_eq!(good.run(&mut s, 1.0, false).0, ESymSolverStatus::Success);
        assert_eq!(s.stats().n_factors, 0);
    }

    /// One failure ends it before a condensed solve was accepted, not after.
    #[test]
    fn auto_ends_when_its_first_matrix_falls_back() {
        let (good, bad) = (case(4.0), case(-4.0));
        for (warm_up, off) in [(1, true), (2, false)] {
            let mut s = auto(&good, Some(100.0));
            for _ in 0..warm_up {
                good.run(&mut s, 1.0, false);
            }
            assert_eq!(s.stats().n_factors, warm_up - 1);
            assert_eq!(
                bad.run(&mut s, 1.0, false).0,
                ESymSolverStatus::WrongInertia
            );
            assert_eq!((s.stats().n_fallbacks, s.stats().disabled), (1, off));
        }
        // Not under `condensed`.
        let mut s = condensed();
        bad.run(&mut s, 1.0, false);
        assert_eq!((s.stats().n_fallbacks, s.stats().disabled), (1, false));
    }

    /// Restoration builds a solver each time it is entered, and the scale
    /// audit builds another for its re-solve. Once one of them condensed and
    /// gave up, the next does not try again; one that only declined does not
    /// stop the next from deciding for itself.
    #[test]
    fn auto_does_not_try_again_after_an_earlier_solver_gave_up() {
        let (good, bad) = (case(4.0), case(-4.0));
        let sink = Sink::default();
        let mut first = auto(&good, Some(100.0)).with_summary_sink(Arc::clone(&sink));
        good.run(&mut first, 1.0, false);
        bad.run(&mut first, 1.0, false);
        assert_eq!(
            (first.stats().n_fallbacks, first.stats().disabled),
            (1, true)
        );
        let mut next = auto(&good, Some(100.0)).with_summary_sink(Arc::clone(&sink));
        for _ in 0..3 {
            assert_eq!(good.run(&mut next, 1.0, false).0, ESymSolverStatus::Success);
        }
        assert_eq!(next.stats().n_factors, 0);
        assert!(next.stats().disabled);

        let sink = Sink::default();
        let mut first = auto(&good, Some(1.0)).with_summary_sink(Arc::clone(&sink));
        good.run(&mut first, 1.0, false);
        assert_eq!(
            (first.stats().n_fallbacks, first.stats().disabled),
            (0, true)
        );
        let mut next = auto(&good, Some(100.0)).with_summary_sink(sink);
        for _ in 0..2 {
            good.run(&mut next, 1.0, false);
        }
        assert_eq!((next.stats().n_factors, next.stats().disabled), (1, false));

        // The record adds counters up and keeps the latest `disabled`, so a
        // decline after a solver that fell back without giving up must not
        // read as giving up.
        let sink = Sink::default();
        let mut first = auto(&good, Some(100.0)).with_summary_sink(Arc::clone(&sink));
        for _ in 0..2 {
            good.run(&mut first, 1.0, false);
        }
        bad.run(&mut first, 1.0, false);
        assert_eq!(
            (first.stats().n_fallbacks, first.stats().disabled),
            (1, false)
        );
        let mut second = auto(&good, Some(1.0)).with_summary_sink(Arc::clone(&sink));
        good.run(&mut second, 1.0, false);
        let seen = sink.lock().unwrap().condensed.clone().unwrap();
        assert_eq!(
            (seen.n_fallbacks, seen.disabled, seen.gave_up),
            (1, true, false)
        );
        let mut third = auto(&good, Some(100.0)).with_summary_sink(sink);
        for _ in 0..2 {
            good.run(&mut third, 1.0, false);
        }
        assert_eq!(
            (third.stats().n_factors, third.stats().disabled),
            (1, false)
        );
    }

    /// Restoration builds a solver every time it is entered.
    #[test]
    fn a_second_solver_adds_to_the_same_report() {
        let c = case(4.0);
        let sink = Sink::default();
        for n in 1..=3 {
            let mut s = condensed().with_summary_sink(Arc::clone(&sink));
            c.run(&mut s, 1.0, false);
            let seen = sink.lock().unwrap().condensed.clone().unwrap();
            assert_eq!((seen.n_factors, s.stats().n_factors), (n, 1));
            assert_eq!(seen.n_refinement_steps, n * s.stats().n_refinement_steps);
        }
    }

    /// Several right-hand sides at once go straight to the full-space factor
    /// when that is what holds the matrix, and are declined otherwise.
    #[test]
    fn a_batch_of_right_hand_sides_needs_the_full_space_factor() {
        let c = inequalities_only();
        let columns: Vec<Number> = (0..16).map(|i| i as Number * 0.7 - 1.3).collect();
        let (mut off, mut std) = (auto(&c, Some(1.0)), full());
        c.run(&mut off, 1.0, false);
        c.run(&mut std, 1.0, false);
        let (mut a, mut b) = (columns.clone(), columns.clone());
        let st = off.try_resolve_many_flat(&c.coeffs(), &mut a, 2);
        assert_eq!(st, Some(ESymSolverStatus::Success));
        std.try_resolve_many_flat(&c.coeffs(), &mut b, 2);
        assert_eq!(a, b);
        for n in [1, 2, 16] {
            assert_eq!(
                off.multi_solve_matches_single_solve(n),
                std.multi_solve_matches_single_solve(n)
            );
        }

        let mut on = condensed();
        c.run(&mut on, 1.0, false);
        let mut a = columns.clone();
        assert_eq!(on.try_resolve_many_flat(&c.coeffs(), &mut a, 2), None);
        assert_eq!(a, columns);
        assert!(!on.multi_solve_matches_single_solve(2));
    }

    /// The prediction is the work FERAL then does.
    #[test]
    fn the_backend_predicts_its_own_work() {
        let c = case(4.0);
        let mut s = condensed();
        assert!(s.pin(&c.coeffs()) && s.sys.refill(&c.coeffs()));
        s.sys.form(1e-8);
        let predicted = s.linsol.predict_factor_flops(&s.sys.k_val);
        assert!(predicted.is_some_and(|f| f > 0.0), "{predicted:?}");
        c.run(&mut s, 1.0, false);
        assert_eq!(s.linsol.factor_flops(), predicted);
    }
}
