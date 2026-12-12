//! KKT-system assembly from a [`QpProblem`].
//!
//! For an equality-constrained QP `min ½xᵀHx + gᵀx s.t. Ax = b`, the
//! KKT system is the symmetric saddle-point matrix
//!
//! ```text
//!     ┌ H   Aᵀ ┐ ┌ x ┐   ┌ -g ┐
//!     │        │ │   │ = │    │
//!     └ A    0 ┘ └ λ ┘   └  b ┘
//! ```
//!
//! with Lagrangian sign convention `L = ½xᵀHx + gᵀx + λᵀ(Ax − b)` (so
//! `∇_x L = Hx + g + Aᵀλ`).
//!
//! The assembly emits triplets in the format
//! [`EMatrixFormat::TripletFormat`](pounce_linsol::EMatrixFormat::TripletFormat)
//! that FERAL / MA57 / MUMPS consume: **lower triangle, 1-based
//! indices**. Pounce-linalg's `SymTMatrix` stores one of each
//! symmetric pair (upper *or* lower; the convention is not pinned),
//! so we normalize each H entry to `irow ≥ jcol` defensively. A
//! entries land at rows `(n + i)`, which is automatically below the
//! diagonal of the augmented matrix and therefore lower-triangular
//! without further work.
//!
//! Phase 5a commit 2 covers the equality-only path. The inequality-
//! handling (bounds + general one-sided constraints + working-set
//! adds/drops) lands with the §4.2 homotopy machinery.

use crate::problem::QpProblem;
use pounce_common::{Index, Number};

/// A KKT system in FERAL-compatible triplet form.
///
/// `dim` is the dimension of the full symmetric matrix
/// (`n + n_active`, where `n_active` is the number of active rows of
/// `A` and active bound rows). `irn`, `jcn`, `vals` are parallel
/// arrays describing the lower-triangle nonzeros in 1-based
/// indexing.
#[derive(Debug, Clone)]
pub struct KktTriplet {
    pub dim: usize,
    pub irn: Vec<Index>,
    pub jcn: Vec<Index>,
    pub vals: Vec<Number>,
}

impl KktTriplet {
    /// Add `delta` to every diagonal entry on the H block (rows
    /// `1..=n_h_rows`). Existing diagonal entries are incremented in
    /// place; missing ones are appended. Used by the §4.5 inertia-
    /// control retry loop.
    ///
    /// A triplet matrix may legally store one diagonal as several
    /// entries (summed on assembly) — the SQP's convexification
    /// appends its shift as extra `(i, i)` entries, for one. Only the
    /// *first* `(i, i)` entry of each row is shifted, so the assembled
    /// diagonal moves by exactly `delta` however many times it is
    /// stored (gh#1206 B8: it used to move by `k·delta`, and the
    /// inertia ladder then reported a shift it had not applied).
    pub fn add_h_diagonal_shift(&mut self, n_h_rows: usize, delta: Number) {
        self.add_h_diagonal_shift_except(n_h_rows, delta, None);
    }

    /// [`Self::add_h_diagonal_shift`], leaving the diagonals of the 0-based
    /// columns `skip = (start, end)` alone — the residual columns of a
    /// stabilized subproblem ([`crate::QpOptions::stabilized_columns`]),
    /// whose `1/σ` is the dual regularization and must not be shifted
    /// (gh#1344). `None` shifts every row, as `add_h_diagonal_shift` does.
    pub fn add_h_diagonal_shift_except(
        &mut self,
        n_h_rows: usize,
        delta: Number,
        skip: Option<(usize, usize)>,
    ) {
        if delta == 0.0 {
            return;
        }
        let n_h = n_h_rows as Index;
        let mut have_diag = vec![false; n_h_rows];
        if let Some((s, e)) = skip {
            for d in have_diag.iter_mut().take(e.min(n_h_rows)).skip(s) {
                *d = true;
            }
        }
        for k in 0..self.irn.len() {
            let i = self.irn[k];
            let j = self.jcn[k];
            if i == j && i >= 1 && i <= n_h && !have_diag[(i - 1) as usize] {
                self.vals[k] += delta;
                have_diag[(i - 1) as usize] = true;
            }
        }
        for i in 0..n_h_rows {
            if !have_diag[i] {
                let i1 = (i + 1) as Index;
                self.irn.push(i1);
                self.jcn.push(i1);
                self.vals.push(delta);
            }
        }
    }
}

impl KktTriplet {
    /// Add `−delta_c` to the diagonal of every row below the `H` block whose
    /// assembled diagonal is zero — the live constraint rows — and return
    /// how many it shifted (gh#1206 B6). A row carrying the `(p, p) = 1`
    /// sentinel of a dropped or inactive slot ([`crate::schur`]'s K_max,
    /// [`assemble_soft_active_set_kkt`]) is decoupled already and is left
    /// alone. An existing diagonal entry is shifted in place; a missing one
    /// is appended.
    pub(crate) fn add_dual_shift(&mut self, n_h_rows: usize, delta_c: Number) -> usize {
        let n_rows = self.dim.saturating_sub(n_h_rows);
        let mut diag = vec![0.0; n_rows];
        let mut first = vec![None; n_rows];
        for k in 0..self.irn.len() {
            let (i, j) = (self.irn[k], self.jcn[k]);
            if i == j && i as usize > n_h_rows {
                let r = i as usize - n_h_rows - 1;
                diag[r] += self.vals[k];
                first[r].get_or_insert(k);
            }
        }
        let mut shifted = 0;
        for r in 0..n_rows {
            if diag[r] != 0.0 {
                continue;
            }
            shifted += 1;
            match first[r] {
                Some(k) => self.vals[k] -= delta_c,
                None => {
                    let i1 = (n_h_rows + r + 1) as Index;
                    self.irn.push(i1);
                    self.jcn.push(i1);
                    self.vals.push(-delta_c);
                }
            }
        }
        shifted
    }
}

impl KktTriplet {
    /// Assemble the equality-only KKT matrix `[H Aᵀ; A 0]` for the
    /// QP. Caller must have validated the QP (see
    /// [`QpProblem::validate`]) and verified
    /// `is_pure_equality_no_bounds(qp)`.
    pub fn assemble_equality_only(qp: &QpProblem) -> Self {
        let n = qp.n;
        let m = qp.m;
        let dim = n + m;

        let nh = qp.h.nonzeros() as usize;
        let na = qp.a.nonzeros() as usize;
        let cap = nh + na;

        let mut irn = Vec::with_capacity(cap);
        let mut jcn = Vec::with_capacity(cap);
        let mut vals = Vec::with_capacity(cap);

        // ---- H block (top-left), lower-triangle normalized ----
        push_h_block(qp, &mut irn, &mut jcn, &mut vals);

        // ---- A block (bottom-left), rows shifted by n ----
        let a_irows = qp.a.irows();
        let a_jcols = qp.a.jcols();
        let a_vals = qp.a.values();
        let n_i = n as Index;
        for k in 0..na {
            irn.push(n_i + a_irows[k]);
            jcn.push(a_jcols[k]);
            vals.push(a_vals[k]);
        }

        // ---- (2,2) zero block is implicit ----

        Self {
            dim,
            irn,
            jcn,
            vals,
        }
    }
}

/// Append `H`'s entries, normalized to the lower triangle (1-based), and
/// then an explicit `(i, i, 0.0)` for every row `i` of `H` that stores no
/// diagonal (gh#1206 P2).
///
/// Every KKT this crate factors starts with this block, and the §4.5
/// inertia-control retry adds `δ` to each `H` diagonal through
/// [`KktTriplet::add_h_diagonal_shift`]. On an `H` with structurally zero
/// columns that call used to *append* the missing diagonals, so the `δ > 0`
/// matrix had a different sparsity pattern from the `δ = 0` one and the
/// backend re-ran its symbolic analysis for it — on every new working set
/// whose first attempt needed a shift. With the zeros stored up front the
/// shift moves values only, and FERAL's pattern cache reuses the analysis.
/// gh#1206's collocation NLP has ≈3 700 such columns.
///
/// The appended zeros add nothing to the assembled matrix, but they are
/// stored entries, and FERAL's ordering and scaling read the stored pattern:
/// they are **not** inert to the factorization's round-off. Swept over the
/// CLI fixtures under `solver_selection=qp-active-set`, padding every KKT
/// moved four convex lines and lost Maros-Meszaros QFORPLAN (`Optimal` →
/// `MaxIter`; its outcome is known to flip on any change of pivoting,
/// gh#1076). So, like the soft-drop pattern (gh#1083, [`SOFT_DROP_MIN_DIM`])
/// whose saving is the same symbolic reuse, the padding applies from
/// `n + m ≥` [`H_DIAG_PAD_MIN_DIM`]: where a second symbolic analysis is
/// worth avoiding, and where the corpus says nothing either way.
///
/// [`SOFT_DROP_MIN_DIM`]: crate::solver::SOFT_DROP_MIN_DIM
pub(crate) fn push_h_block(
    qp: &QpProblem,
    irn: &mut Vec<Index>,
    jcn: &mut Vec<Index>,
    vals: &mut Vec<Number>,
) {
    let h_irows = qp.h.irows();
    let h_jcols = qp.h.jcols();
    let h_vals = qp.h.values();
    let mut has_diag = vec![false; qp.n];
    for k in 0..h_irows.len() {
        let i = h_irows[k];
        let j = h_jcols[k];
        let (lo, hi) = if i >= j { (j, i) } else { (i, j) };
        irn.push(hi);
        jcn.push(lo);
        vals.push(h_vals[k]);
        if i == j && i >= 1 && (i as usize) <= qp.n {
            has_diag[(i - 1) as usize] = true;
        }
    }
    if !pad_h_diagonal(qp) {
        return;
    }
    for (i, _) in has_diag.iter().enumerate().filter(|(_, d)| !**d) {
        let i1 = (i + 1) as Index;
        irn.push(i1);
        jcn.push(i1);
        vals.push(0.0);
    }
}

/// QP size `n + m` from which [`push_h_block`] stores an explicit zero on
/// every `H` diagonal that `H` omits (gh#1206 P2).
pub const H_DIAG_PAD_MIN_DIM: usize = crate::solver::SOFT_DROP_MIN_DIM;

#[cfg(test)]
thread_local! {
    /// Test-only: pad below [`H_DIAG_PAD_MIN_DIM`] too, so small fixtures
    /// reach the padded branch.
    pub(crate) static FORCE_H_DIAG_PAD: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

fn pad_h_diagonal(qp: &QpProblem) -> bool {
    #[cfg(test)]
    if FORCE_H_DIAG_PAD.with(|f| f.get()) {
        return true;
    }
    qp.n + qp.m >= H_DIAG_PAD_MIN_DIM
}

/// Right-hand side `[-g; b]` for the equality-only KKT.
///
/// For each general-constraint row the target value `b` is taken
/// from `bl` (caller has already verified `bl[i] == bu[i]`, which is
/// the equality-only contract).
pub fn rhs_equality_only(qp: &QpProblem) -> Vec<Number> {
    let mut rhs = Vec::with_capacity(qp.n + qp.m);
    rhs.extend(qp.g.iter().map(|&gi| -gi));
    rhs.extend_from_slice(qp.bl);
    rhs
}

/// Is this QP in the equality-only / no-variable-bounds subset that
/// the commit-2 fast path can solve directly? Caller routes to it
/// when the predicate holds.
///
/// Concretely:
/// * every general-constraint row is an equality (`bl[i] == bu[i]`);
/// * every variable is free (`xl[i] ≤ -1e19` and `xu[i] ≥ +1e19`,
///   matching the `NLP_*_BOUND_INF` convention pounce uses).
pub fn is_pure_equality_no_bounds(qp: &QpProblem) -> bool {
    use pounce_common::types::{NLP_LOWER_BOUND_INF, NLP_UPPER_BOUND_INF};
    for (&l, &u) in qp.bl.iter().zip(qp.bu.iter()) {
        if l != u {
            return false;
        }
    }
    for (&l, &u) in qp.xl.iter().zip(qp.xu.iter()) {
        if l > NLP_LOWER_BOUND_INF || u < NLP_UPPER_BOUND_INF {
            return false;
        }
    }
    true
}

/// Is this QP a pure-box problem (no general constraints)? Caller
/// routes to the box-constrained active-set path when this returns
/// true and the pure-equality predicate did not.
pub fn is_pure_box(qp: &QpProblem) -> bool {
    qp.m == 0
}

/// Are *all* general constraints equalities (`bl == bu`
/// element-wise)? Caller routes to the equality+bounds active-set
/// path when this returns true and the cheaper predicates above
/// did not.
pub fn is_all_equality_constraints(qp: &QpProblem) -> bool {
    qp.bl.iter().zip(qp.bu.iter()).all(|(&l, &u)| l == u)
}

/// Assemble `[H Eᵀ_W; E_W 0]` for a box-constrained QP where `E_W`
/// is the selection matrix for the currently-active bounds. Each
/// active bound contributes one unit row at the corresponding
/// variable's column. `active_bounds` lists the variable indices in
/// ascending order; the order determines the saddle-row order.
pub fn assemble_box_with_active(qp: &QpProblem, active_bounds: &[usize]) -> KktTriplet {
    let n = qp.n;
    let k = active_bounds.len();
    let dim = n + k;

    let nh = qp.h.nonzeros() as usize;
    let mut irn = Vec::with_capacity(nh + k);
    let mut jcn = Vec::with_capacity(nh + k);
    let mut vals = Vec::with_capacity(nh + k);

    // ---- H block ----
    push_h_block(qp, &mut irn, &mut jcn, &mut vals);

    // ---- E_W block: row (n+j+1), col (var+1), value 1 ----
    let n_i = n as Index;
    for (j, &var) in active_bounds.iter().enumerate() {
        irn.push(n_i + (j as Index) + 1);
        jcn.push((var as Index) + 1);
        vals.push(1.0);
    }

    KktTriplet {
        dim,
        irn,
        jcn,
        vals,
    }
}

/// `H · x` for a symmetric Hessian stored with one of each pair
/// (upper *or* lower triangle, never both — the pounce-linalg
/// convention).
pub fn h_times_x(h: &pounce_linalg::triplet::SymTMatrix, x: &[Number]) -> Vec<Number> {
    let n = h.space().dim() as usize;
    let mut out = vec![0.0; n];
    let irows = h.irows();
    let jcols = h.jcols();
    let vals = h.values();
    for k in 0..irows.len() {
        let i = (irows[k] - 1) as usize;
        let j = (jcols[k] - 1) as usize;
        let v = vals[k];
        if i == j {
            out[i] += v * x[i];
        } else {
            out[i] += v * x[j];
            out[j] += v * x[i];
        }
    }
    out
}

/// `A · x` for a sparse general Jacobian.
pub fn a_times_x(a: &pounce_linalg::triplet::GenTMatrix, x: &[Number], m: usize) -> Vec<Number> {
    let mut out = vec![0.0; m];
    let irows = a.irows();
    let jcols = a.jcols();
    let vals = a.values();
    for k in 0..irows.len() {
        let i = (irows[k] - 1) as usize;
        let j = (jcols[k] - 1) as usize;
        out[i] += vals[k] * x[j];
    }
    out
}

/// Assemble `[H Aᵀ_W Eᵀ_W; A_W 0 0; E_W 0 0]` for an arbitrary
/// active set — both general constraints (`active_cons`, listing
/// the row indices of `qp.a` currently in the working set) and
/// variable bounds (`active_bounds`, listing the column indices
/// currently active). Both lists must be in ascending index order;
/// the order determines saddle-row layout.
///
/// This generalizes [`assemble_equality_plus_bounds`]: when every
/// constraint is an equality `active_cons` lists all `m` rows; for
/// general inequality QPs `active_cons` is a strict subset chosen
/// by the active-set inner loop.
pub fn assemble_active_set_kkt(
    qp: &QpProblem,
    active_cons: &[usize],
    active_bounds: &[usize],
) -> KktTriplet {
    let n = qp.n;
    let m = qp.m;
    let k_c = active_cons.len();
    let k_b = active_bounds.len();
    let dim = n + k_c + k_b;

    let nh = qp.h.nonzeros() as usize;
    let na = qp.a.nonzeros() as usize;
    let cap = nh + na + k_b;

    let mut irn = Vec::with_capacity(cap);
    let mut jcn = Vec::with_capacity(cap);
    let mut vals = Vec::with_capacity(cap);

    // ---- H block ----
    push_h_block(qp, &mut irn, &mut jcn, &mut vals);

    // ---- A_W block: only rows whose 0-based index appears in active_cons ----
    // Build a row-map: for each problem-row, what's its saddle-row offset?
    // (None ⇒ row not in working set, skip its entries entirely.)
    let mut row_offset: Vec<Option<Index>> = vec![None; m];
    let n_i = n as Index;
    for (j, &row) in active_cons.iter().enumerate() {
        row_offset[row] = Some(n_i + (j as Index) + 1);
    }
    let a_irows = qp.a.irows();
    let a_jcols = qp.a.jcols();
    let a_vals = qp.a.values();
    for kk in 0..na {
        let a_row = (a_irows[kk] - 1) as usize;
        if let Some(saddle_row) = row_offset[a_row] {
            irn.push(saddle_row);
            jcn.push(a_jcols[kk]);
            vals.push(a_vals[kk]);
        }
    }

    // ---- E_W block: selection rows for active bounds ----
    let nm_i = (n + k_c) as Index;
    for (j, &var) in active_bounds.iter().enumerate() {
        irn.push(nm_i + (j as Index) + 1);
        jcn.push((var as Index) + 1);
        vals.push(1.0);
    }

    KktTriplet {
        dim,
        irn,
        jcn,
        vals,
    }
}

/// [`assemble_active_set_kkt`] over a fixed *pattern* of rows, some of which
/// may have left the working set since the pattern was built ("soft drops",
/// gh#1083). `cons_live[j]` / `bounds_live[j]` say whether `pattern_cons[j]` /
/// `pattern_bounds[j]` is still active. Both lists are ascending, as for
/// [`assemble_active_set_kkt`].
///
/// A live row is assembled as there. A dropped row keeps its entries
/// structurally, at value 0, and carries the `(p, p) = 1` sentinel of
/// [`crate::schur`]'s K_max, which decouples it from `x` and makes its
/// multiplier `rhs_p`; once any row is dropped, every pattern row carries the
/// diagonal entry, at 0 when live. So from the first drop on the triplet
/// pattern is a function of the pattern rows alone, and each further drop
/// changes values only: the backend's symbolic analysis, about half of every
/// factorization on the gh#1083 model, is reused across it.
///
/// Each sentinel adds one positive eigenvalue and no negative one, so the
/// expected inertia counts the live rows only.
pub(crate) fn assemble_soft_active_set_kkt(
    qp: &QpProblem,
    pattern_cons: &[usize],
    cons_live: &[bool],
    pattern_bounds: &[usize],
    bounds_live: &[bool],
) -> KktTriplet {
    debug_assert_eq!(pattern_cons.len(), cons_live.len());
    debug_assert_eq!(pattern_bounds.len(), bounds_live.len());
    let n = qp.n;
    let k_c = pattern_cons.len();
    let k_b = pattern_bounds.len();
    // With every row live this is `assemble_active_set_kkt`'s matrix
    // exactly: an explicit zero on the diagonal of a live row is not inert
    // to FERAL. A fixture whose elastic phase 1 reached a square vertex
    // (190 rows, `n = 190`) factored it without one and exhausted inertia
    // control, to `δ = 1e14`, with one. So the diagonals arrive with the
    // first sentinel, whose factorization is the one drop that pays a
    // symbolic analysis.
    if cons_live.iter().chain(bounds_live.iter()).all(|&l| l) {
        return assemble_active_set_kkt(qp, pattern_cons, pattern_bounds);
    }
    let mut kkt = assemble_active_set_kkt(qp, pattern_cons, pattern_bounds);

    // `assemble_active_set_kkt` emits the A_W entries in triplet order and
    // the E_W entries after them, one per bound, so the entries to zero are
    // found the same way it placed them. The H block — `H`'s entries and the
    // explicit zero diagonals `push_h_block` adds — is every entry before
    // the first row below it.
    let first_row = (n + 1) as Index;
    let nh = kkt.irn.iter().take_while(|&&r| r < first_row).count();
    for k in nh..kkt.irn.len() - k_b {
        let j = (kkt.irn[k] - first_row) as usize;
        if !cons_live[j] {
            kkt.vals[k] = 0.0;
        }
    }
    let e_start = kkt.irn.len() - k_b;
    for (j, &live) in bounds_live.iter().enumerate() {
        if !live {
            kkt.vals[e_start + j] = 0.0;
        }
    }

    let live = cons_live.iter().chain(bounds_live.iter());
    for (j, &live) in live.enumerate() {
        let p = (n + j + 1) as Index;
        kkt.irn.push(p);
        kkt.jcn.push(p);
        kkt.vals.push(if live { 0.0 } else { 1.0 });
    }
    debug_assert_eq!(kkt.dim, n + k_c + k_b);
    kkt
}

/// Assemble `[H Aᵀ_eq Eᵀ_W; A_eq 0 0; E_W 0 0]` for a QP whose
/// general constraints are all equalities and whose currently
/// active variable-bound working set is `active_bounds`
/// (ascending). Layout in K-row order:
///
/// * rows `1..=n`         — H rows
/// * rows `n+1..=n+m`     — `A_eq` rows
/// * rows `n+m+1..=n+m+k` — selection rows for active bounds
///
/// The off-diagonal blocks land at K-rows below the H block, so
/// each entry is lower-triangular by construction.
pub fn assemble_equality_plus_bounds(qp: &QpProblem, active_bounds: &[usize]) -> KktTriplet {
    let n = qp.n;
    let m = qp.m;
    let k = active_bounds.len();
    let dim = n + m + k;

    let nh = qp.h.nonzeros() as usize;
    let na = qp.a.nonzeros() as usize;
    let cap = nh + na + k;

    let mut irn = Vec::with_capacity(cap);
    let mut jcn = Vec::with_capacity(cap);
    let mut vals = Vec::with_capacity(cap);

    // ---- H block ----
    push_h_block(qp, &mut irn, &mut jcn, &mut vals);

    // ---- A_eq block at rows (n+1)..(n+m) ----
    let n_i = n as Index;
    let a_irows = qp.a.irows();
    let a_jcols = qp.a.jcols();
    let a_vals = qp.a.values();
    for kk in 0..na {
        irn.push(n_i + a_irows[kk]);
        jcn.push(a_jcols[kk]);
        vals.push(a_vals[kk]);
    }

    // ---- E_W block at rows (n+m+1)..(n+m+k) ----
    let nm_i = (n + m) as Index;
    for (j, &var) in active_bounds.iter().enumerate() {
        irn.push(nm_i + (j as Index) + 1);
        jcn.push((var as Index) + 1);
        vals.push(1.0);
    }

    KktTriplet {
        dim,
        irn,
        jcn,
        vals,
    }
}
