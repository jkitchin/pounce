//! §4.2 sparse Schur-complement parametric active-set updates.
//!
//! Standard SOTA mechanism (Kirches 2011, qpOASES-extended): maintain
//! a cached LDLᵀ factor of a *fixed-dimension* "K_max" matrix in which
//! every potentially-active constraint and bound gets a slot. Active
//! slots carry the actual constraint row; inactive slots carry a
//! `(p,p) = 1` sentinel so the slot decouples from `x` and the
//! corresponding multiplier is forced to zero.
//!
//! Working-set changes (flip a slot active ↔ inactive) are then
//! **symmetric rank-2 updates** of K_max:
//!
//! ```text
//! K_new = K_old + u vᵀ + v uᵀ
//! ```
//!
//! with `u = e_p` (basis vector for the slot's saddle row) and
//! `v` chosen so the row + column flip absorb correctly (the
//! diagonal-correction trick — `v_p = ±½` produces the desired
//! `±1` change at `(p, p)` after symmetrization).
//!
//! Solving against `K_W = K_0 + UVᵀ` (where `U`, `V` accumulate the
//! rank-2 updates since the last refactor) uses the Sherman-
//! Morrison-Woodbury formula:
//!
//! ```text
//! K_W⁻¹ b = K_0⁻¹ b − K_0⁻¹ U · (I + Vᵀ K_0⁻¹ U)⁻¹ · Vᵀ K_0⁻¹ b
//! ```
//!
//! `S = I + Vᵀ K_0⁻¹ U` is the dense Schur block; it grows by 2
//! rows + 2 cols per working-set change. When `S` reaches
//! `max_schur_updates_before_refactor`, we refactor with the
//! current working set as the new base and reset `U`, `V`, `S`.
//!
//! Costs per inner-loop iteration:
//! - One cached `resolve` per right-hand side (the `K_0⁻¹ b`
//!   step).
//! - One small dense `S y = w` solve (size `s_dim` ≤
//!   `max_schur_updates`).
//! - One more cached `resolve` per new flip (to compute
//!   `K_0⁻¹ u` and `K_0⁻¹ v` for the new rank-2 update).
//!
//! References:
//! - Kirches, *Fast Numerical Methods for Mixed-Integer Nonlinear
//!   Model-Predictive Control*, Vieweg+Teubner (2011), Ch. 5-7 —
//!   the canonical reference for the sparse-K_max Schur scheme.
//! - Ferreau, Kirches, Potschka, Bock, Diehl, "qpOASES: a parametric
//!   active-set algorithm for quadratic programming", *Math. Prog.
//!   Comp.* **6** (2014), 327-363 — the dense reference algorithm.
//! - Bartels, Reid lineage — the underlying basis-update theory
//!   (Reid 1982).
//!
//! Phase 5a.2 deliverable. This commit ships the standalone module
//! + opt-in wiring (`QpOptions::use_schur_updates`); the existing
//! refactor-per-iteration path remains the default and is unchanged.

use crate::error::QpError;
use crate::factor::LinearSolver;
use crate::kkt::KktTriplet;
use crate::options::QpOptions;
use crate::problem::QpProblem;
use crate::working_set::WorkingSet;
use pounce_common::types::{NLP_LOWER_BOUND_INF, NLP_UPPER_BOUND_INF};
use pounce_common::{Index, Number};

/// Cached Schur-complement state for one active-set solve.
///
/// Layout: K_max has `dim = n + m_total` (n primals plus `m_total =
/// m + n_b` slot rows). Slot indices `0..m` correspond to general
/// constraint rows of `A` (in their original order); slot indices
/// `m..m + n_b` correspond to the bounds of the `n_b` variables that have
/// one (slot `m + k` is the bound on `x[bound_var[k]]`).
///
/// Callers address slots in the **full** layout — `0..m` rows, `m + j` the
/// bound on `x[j]`, `m + n` slots in all — and pass right-hand sides of
/// length `n + m + n`, whatever K_max holds; see [`Self::for_problem`].
pub struct SchurState {
    pub n: usize,
    pub m: usize,
    pub m_total: usize,
    pub dim: usize,

    /// Variable of each bound slot (`bound_var[k]` for slot `m + k`), and
    /// the inverse (`bound_slot[j]`, `None` for a free variable). The
    /// identity when every variable has a slot.
    bound_var: Vec<usize>,
    bound_slot: Vec<Option<usize>>,

    /// Active flag per slot at the time of the LAST reset. This is
    /// what the cached factor in `LinearSolver` represents.
    base_active: Vec<bool>,

    /// The rank-2 updates accumulated since the last reset, one per
    /// working-set change, stored **sparse** (gh#1206 P3). Change `k`
    /// contributes columns `2k` and `2k + 1` of `U = [u, v, …]` and of
    /// `V = [v, u, …]`, with `u = e_p` held as its index alone and `v` as
    /// its nonzeros: one row of `A` plus the `(p, ±½)` diagonal correction,
    /// or two entries for a bound. They used to be four dense length-`dim`
    /// vectors per change (`V` held a second copy of `u` and `v`), and every
    /// Schur solve took `O(s_dim · dim)` dense dots over them.
    changes: Vec<SparseChange>,

    /// `K_0⁻¹ U_j` for each column of `U`, cached at apply-time so
    /// the per-iteration solve doesn't re-do them. Genuinely dense, except
    /// `K_0⁻¹ e_p = e_p` for a slot inactive at the last reset (P4), which
    /// is kept as the unit vector it is.
    kinv_u_cols: Vec<KinvCol>,

    /// `S = I + Vᵀ K_0⁻¹ U`, row-major, size `s_dim × s_dim`.
    s_matrix: Vec<Number>,
    s_dim: usize,

    /// The `K_0` triplet **as actually factored** at the last reset —
    /// including any §4.5 inertia shift, so it matches the cached factor
    /// rather than the unshifted ideal.
    ///
    /// Kept solely so [`Self::solve`] can form the residual
    /// `b − (K_0 + UVᵀ)x` for iterative refinement. Without a residual there
    /// is no way to detect that the SMW correction has drifted, and drift is
    /// exactly this path's failure mode (see the refinement note on `solve`).
    base_kkt: Option<KktTriplet>,

    /// The §4.5 inertia shift δ carried by that factor (0.0 when the
    /// unshifted KKT factored cleanly). Rank-2 updates never touch the
    /// H block, so this stays valid until the next reset. Callers need
    /// it to know whether the direction they just solved for is the
    /// true Newton step or a shifted one — see
    /// [`crate::solver::model_step_cap`].
    shift: Number,

    /// Negative eigenvalues of the cached `K_0`: the count its factorization
    /// was checked against at the last reset (zero pivots are a failed
    /// reset, so `K_0` is nonsingular). Read by [`Self::updated_neg_evals`].
    base_neg: i32,

    /// Row index of `A` ([`a_row_index`]), built at the last reset and
    /// reused by every general-row update until the next one. Without it
    /// each such update scanned all of `A` for one row — 1.44 M triplets per
    /// working-set change on the gh#1206 collocation model (P5).
    a_rows: Option<(Vec<usize>, Vec<usize>)>,

    /// The last right-hand side [`Self::solve`] started from and its
    /// back-solve `K_0⁻¹b`, both in K_max order (gh#1214).
    ///
    /// `K_0⁻¹b` depends on `b` and the base factor only, not on the updates
    /// layered on it since, so a solve whose `b` matches the last one to the
    /// bit reuses it instead of paying the back-solve again — same bits, no
    /// approximation. That is every step after a drop and after an add at
    /// `α = 0`: `x` does not move, so neither does `b = [−(Hx + g); pins]`.
    /// Cleared by [`Self::reset`], the only thing that changes `K_0`.
    first_solve: Option<(Vec<Number>, Vec<Number>)>,

    /// A factor the linear solver already holds, offered by
    /// [`Self::offer_factor`]: the matrix, the inertia it was checked
    /// against, and the factorization count it was taken at (gh#1360).
    /// Taken by the next [`Self::reset`], which uses it only when it would
    /// factor that same matrix and nothing was factored since.
    held_factor: Option<(KktTriplet, i32, u64)>,

    /// [`QpOptions::schur_lean_backsolves`]: the one-back-solve drop of a
    /// base-active slot and the round-off stop in refinement. Set with
    /// [`Self::with_lean_backsolves`].
    lean: bool,

    /// Pattern-stable K_max (gh#1345 P1), set by [`Self::for_problem_at`] on
    /// a QP of `n + m ≥ SOFT_DROP_MIN_DIM`. Every bound slot then carries
    /// both its `(p, var)` entry and its `(p, p)` diagonal, and every general
    /// row in `ever_active` both its `A` row and its diagonal, whatever the
    /// slot's state; the state is in the values alone (`1`/`0` or `0`/`1`).
    /// A reset after adds and drops among those slots then hands the backend
    /// the pattern it last analysed, and FERAL reuses the symbolic
    /// factorization instead of redoing it. The matrix is the same one, entry
    /// for entry: only explicit zeros are added.
    stable: bool,

    /// Bound slots are held for near-active bounds only and grown on demand
    /// ([`Self::for_problem_at`]). Stays set when `stable` is cleared.
    grows: bool,

    /// Growths since the layout ([`Self::grow_for_entering_bound`]).
    growths: u32,

    /// The stable layout failed a factorization the compact one passed, in
    /// this pass or one whose layout this state started from; `stable` stays
    /// off for good. See [`Self::reset`].
    stable_refused: bool,

    /// How many general rows the stable layout held *inactive* when its fill
    /// last passed the check against the compact layout ([`FILL_RATIO`]);
    /// a reset re-checks only once it holds more than twice as many. Active
    /// rows are in the compact layout too, so only the inactive ones carry
    /// the excess fill (review 8). See [`Self::reset`].
    fill_checked: usize,

    /// Resets of this pass whose stable K_max was singular and whose
    /// compact one failed unshifted as well: a rank-deficient set. After
    /// [`MAX_BOTH_SINGULAR`] of them the stable layout is off for the pass
    /// (review 9).
    both_singular: usize,

    /// Laid out by [`Self::for_problem_at`] above its gate: the state whose
    /// [`Self::layout`] the next solve starts from, stable or not.
    gated: bool,

    /// The bound slots held before a pass that turned the stable layout off
    /// without refusing it switched to `main`'s layout. [`Self::layout`]
    /// hands these on, so the next solve starts from the trimmed layout,
    /// not from every bound (review 13).
    trimmed_bound_var: Option<Vec<usize>>,

    /// [`pattern_fingerprint`] of the QP this state was laid out for; 0
    /// when it is not pattern-stable.
    fingerprint: u64,

    /// Per K_max slot, whether it has been active at a reset (or started
    /// near-active, P2), so its row stays in the pattern. Monotone over the
    /// life of this state. Read only when `stable`.
    ever_active: Vec<bool>,
}

/// What a pattern-stable K_max held when its Schur pass ended: its bound
/// slots and the general rows in its pattern (gh#1345 P3). Handed to the next
/// [`SchurState::for_problem_at`] of the same solver.
#[derive(Debug, Clone)]
pub struct SchurLayout {
    n: usize,
    m: usize,
    bound_var: Vec<usize>,
    ever_active: Vec<bool>,
    /// A reset of that pass gave the stable layout up for the compact one
    /// (gh#1345 review): the stable layout did not factor where the compact
    /// one did (gh#1083's explicit-zero class, or FERAL's byte budget), or
    /// its fill was over [`FILL_RATIO`] times the compact one's. The next
    /// pass starts compact instead of paying for that again.
    stable_refused: bool,
    fill_checked: usize,
    /// [`pattern_fingerprint`] of the QP the layout was made for. A prior
    /// layout is used only by a QP with the same one (gh#1345 review 6):
    /// its refusal and fill check describe that pattern, not any QP of the
    /// same shape.
    fingerprint: u64,
}

/// A fingerprint of a QP's sparsity: `n`, `m`, and the positions of `A`'s
/// and `H`'s entries. Values do not enter it: consecutive SQP step QPs
/// share the pattern and differ in values.
fn pattern_fingerprint(qp: &QpProblem) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (qp.n, qp.m).hash(&mut h);
    qp.a.irows().hash(&mut h);
    qp.a.jcols().hash(&mut h);
    qp.h.irows().hash(&mut h);
    qp.h.jcols().hash(&mut h);
    h.finish()
}

/// Growths of a pattern-stable K_max after which the next one admits every
/// bounded variable (gh#1345 review). Each growth is a reset on a new pattern
/// and so a fresh symbolic analysis; two batches of near-active bounds is
/// where the trimmed layout stops paying for itself on a QP whose iterate
/// keeps reaching bounds that were far at its warm start.
pub const MAX_GROWTHS: u32 = 2;

/// The stable K_max is given up when its factor holds more than this many
/// times the entries the compact layout's does on the same working set
/// (`nnz(L)`, [`LinearSolver::factor_nnz`]). The stable layout carries the
/// rows of inactive general slots (near-active at the start, or active once)
/// with zero values; their fill is paid at every reset, and on a model with
/// many dense such rows it dwarfs the symbolic analysis the layout saves
/// (gh#1345 review: 400 dense near-active rows, a solve 10× slower).
pub const FILL_RATIO: f64 = 2.0;

/// How many resets of one pass may pay both layouts on a rank-deficient
/// working set (stable singular, compact failing unshifted) before the
/// stable layout is off for the rest of the pass (gh#1345 review 9).
pub const MAX_BOTH_SINGULAR: usize = 2;

/// Fraction of a box's span (or, one-sided, of the bound's magnitude, at
/// least 1) within which a bound or inequality row counts as near-active when
/// a pattern-stable K_max is laid out (gh#1345 P1/P2).
///
/// Near-active bounds get a K_max slot up front, near-active rows a place in
/// the pattern. One that turns out further away costs a few explicit zeros
/// in every factorization; one that was missed costs a reset on a grown
/// pattern, and a fresh symbolic analysis, the first time it enters.
const NEAR_ACTIVE_REL: Number = 0.1;

/// Whether `v` lies within [`NEAR_ACTIVE_REL`] of `lo` or `hi` (either may be
/// infinite). A point outside the box is near; a NaN one is not.
fn near_active(v: Number, lo: Number, hi: Number) -> bool {
    let has_lo = lo > NLP_LOWER_BOUND_INF;
    let has_hi = hi < NLP_UPPER_BOUND_INF;
    let margin = NEAR_ACTIVE_REL
        * match (has_lo, has_hi) {
            (true, true) => hi - lo,
            (true, false) => lo.abs().max(1.0),
            (false, true) => hi.abs().max(1.0),
            (false, false) => return false,
        };
    (has_lo && v - lo <= margin) || (has_hi && hi - v <= margin)
}

/// One rank-2 update `e_p vᵀ + v e_pᵀ`, stored sparse: `u = e_p` by its
/// index and `v` by its nonzeros in ascending index order (gh#1206 P3).
///
/// Ascending order is what keeps the sparse dots below bit-identical to the
/// dense ones they replace: a dense dot sums `aᵢbᵢ` in index order, and the
/// terms a sparse one skips are exact zeros.
struct SparseChange {
    p: usize,
    v: Vec<(usize, Number)>,
}

impl SparseChange {
    /// Column `j ∈ {0, 1}` of this change's block of `U` (`[u, v]`).
    fn u_col(&self, j: usize) -> SparseCol<'_> {
        if j == 0 {
            SparseCol::Unit(self.p)
        } else {
            SparseCol::Entries(&self.v)
        }
    }

    /// Column `j ∈ {0, 1}` of this change's block of `V` (`[v, u]`).
    fn v_col(&self, j: usize) -> SparseCol<'_> {
        self.u_col(1 - j)
    }
}

/// A cached `K_0⁻¹ U_j`.
enum KinvCol {
    /// `e_p` itself: `u = e_p` on a slot inactive at the last reset (P4).
    Unit(usize),
    Dense(Vec<Number>),
}

impl KinvCol {
    /// `x ← x − y · self`.
    fn sub_scaled_from(&self, y: Number, x: &mut [Number]) {
        match self {
            KinvCol::Unit(p) => x[*p] -= y * 1.0,
            KinvCol::Dense(c) => {
                for (xi, &ci) in x.iter_mut().zip(c.iter()) {
                    *xi -= y * ci;
                }
            }
        }
    }
}

/// A column of `U` or `V`: `e_p`, or a sparse `v`.
#[derive(Clone, Copy)]
enum SparseCol<'a> {
    Unit(usize),
    Entries(&'a [(usize, Number)]),
}

impl SparseCol<'_> {
    /// `selfᵀ x` for a dense `x`.
    fn dot_dense(self, x: &[Number]) -> Number {
        match self {
            SparseCol::Unit(p) => x[p],
            SparseCol::Entries(e) => e.iter().map(|&(i, v)| v * x[i]).sum(),
        }
    }

    /// `selfᵀ k` for a cached `K_0⁻¹ U_j`.
    fn dot_kinv(self, k: &KinvCol) -> Number {
        match k {
            KinvCol::Dense(d) => self.dot_dense(d),
            KinvCol::Unit(q) => match self {
                SparseCol::Unit(p) => {
                    if p == *q {
                        1.0
                    } else {
                        0.0
                    }
                }
                SparseCol::Entries(e) => e.iter().find(|&&(i, _)| i == *q).map_or(0.0, |&(_, v)| v),
            },
        }
    }

    /// `y ← y + c · self`.
    fn add_scaled_to(self, c: Number, y: &mut [Number]) {
        match self {
            SparseCol::Unit(p) => y[p] += c * 1.0,
            SparseCol::Entries(e) => {
                for &(i, v) in e {
                    y[i] += c * v;
                }
            }
        }
    }
}

impl SchurState {
    /// A K_max with a bound slot for every variable.
    pub fn new(n: usize, m: usize) -> Self {
        Self::with_bound_vars(n, m, (0..n).collect())
    }

    /// A K_max with bound slots only for the variables of `qp` that have a
    /// finite bound (gh#1206 P7).
    ///
    /// A free variable's slot can never become active, so in K_max it is
    /// nothing but a decoupled `(p, p) = 1` sentinel row — and every dense
    /// Schur vector, back-solve and refinement matvec pays for it. The
    /// stabilized SQP subproblem adds one free variable per constraint row,
    /// which grows K_max from `2n + m` to `2(n + m) + m` (448 117 against
    /// ~270 000 on gh#1206's model). Leaving those slots out removes only
    /// decoupled identity rows, so the solve is the same linear system.
    pub fn for_problem(qp: &QpProblem) -> Self {
        let bounded = (0..qp.n)
            .filter(|&j| qp.xl[j] > NLP_LOWER_BOUND_INF || qp.xu[j] < NLP_UPPER_BOUND_INF)
            .collect();
        Self::with_bound_vars(qp.n, qp.m, bounded)
    }

    fn with_bound_vars(n: usize, m: usize, bound_var: Vec<usize>) -> Self {
        let m_total = m + bound_var.len();
        let dim = n + m_total;
        let mut bound_slot = vec![None; n];
        for (k, &j) in bound_var.iter().enumerate() {
            bound_slot[j] = Some(k);
        }
        Self {
            n,
            m,
            m_total,
            dim,
            bound_var,
            bound_slot,
            base_active: vec![false; m_total],
            changes: Vec::new(),
            kinv_u_cols: Vec::new(),
            s_matrix: Vec::new(),
            s_dim: 0,
            base_kkt: None,
            shift: 0.0,
            base_neg: 0,
            a_rows: None,
            first_solve: None,
            held_factor: None,
            lean: false,
            stable: false,
            grows: false,
            growths: 0,
            stable_refused: false,
            fill_checked: 0,
            both_singular: 0,
            gated: false,
            trimmed_bound_var: None,
            fingerprint: 0,
            ever_active: vec![false; m_total],
        }
    }

    /// [`Self::for_problem`], pattern-stable when the QP is large enough for
    /// that to pay (gh#1345 P1/P2): `n + m ≥ SOFT_DROP_MIN_DIM`, the gate the
    /// refactor path's soft-drop pattern uses (gh#1083), for the same reason
    /// — below it a symbolic analysis costs nothing worth saving, and a
    /// different pattern still moves round-off. Below the gate this *is*
    /// [`Self::for_problem`].
    ///
    /// Above it, K_max holds a bound slot only for a bound active in
    /// `working` or near-active at `x` ([`near_active`]), not for every
    /// bounded variable: on gh#1345's collocation step QP ~900 of ~50 000
    /// bounds are ever active, and the other ~49 000 slots were decoupled
    /// `(p, p) = 1` rows that every factorization, back-solve and refinement
    /// matvec paid for. A bound that is not held and becomes active is
    /// admitted by the next [`Self::reset`] (the caller resets rather than
    /// update; see [`Self::holds_slot`]), which grows K_max monotonically.
    /// General rows start in the pattern when active in `working` or, for an
    /// inequality, near-active at `x` (P2), so a first activation inside an
    /// update window does not change the pattern at the next reset.
    ///
    /// `prior` is the layout a previous Schur pass of the same caller ended
    /// with ([`Self::layout`]); when it is of a QP the same shape, its bound
    /// slots and pattern rows are kept too, so consecutive step QPs of one
    /// SQP run — whose near-active sets move with the iterate — hand the
    /// backend the pattern it analysed last instead of a new one per QP.
    pub fn for_problem_at(
        qp: &QpProblem,
        x: &[Number],
        working: &WorkingSet,
        prior: Option<&SchurLayout>,
        backend_reports_fill: bool,
        allow_indefinite: bool,
    ) -> Self {
        // gh#1345 review 5: the stable layout only where it is measured to
        // win — a PSD Hessian, on a backend whose fill the reset can check
        // (FERAL). Elsewhere `main`'s layout, unconditionally. An indefinite
        // step QP fails inertia at resets in either layout, and every
        // fallback to make the stable layout pay its way there cost a
        // factorization somewhere else; warm indefinite step QPs this size
        // are on the refactor path by default anyway
        // (`qp_schur_indefinite_max_dim`, 5000).
        //
        // gh#1354: `allow_indefinite` (`QpOptions::schur_stable_indefinite`)
        // lifts the PSD half of the gate for a caller who forced Schur
        // updates on such a QP, where `main`'s layout repeats the symbolic
        // analysis at every reset and a METIS analysis costs more than the
        // factorizations the stable layout adds.
        if qp.n + qp.m < crate::solver::SOFT_DROP_MIN_DIM
            || x.len() != qp.n
            || (qp.hessian_inertia != crate::HessianInertia::Psd && !allow_indefinite)
            || !backend_reports_fill
        {
            return Self::for_problem(qp);
        }
        let fingerprint = pattern_fingerprint(qp);
        let prior = prior.filter(|l| l.n == qp.n && l.m == qp.m && l.fingerprint == fingerprint);
        // A refused stable layout means `main`'s layout, every bounded
        // variable held and no growth, so a far bound entering is a rank-2
        // update as on `main` (review 10). The refusal is still carried in
        // the layout this state hands on.
        if let Some(l) = prior.filter(|l| l.stable_refused) {
            let mut st = Self::for_problem(qp);
            st.gated = true;
            st.stable_refused = true;
            st.fill_checked = l.fill_checked;
            st.fingerprint = fingerprint;
            return st;
        }
        let mut kept = vec![false; qp.n];
        if let Some(l) = prior {
            for &j in &l.bound_var {
                kept[j] = true;
            }
        }
        let bounded: Vec<usize> = (0..qp.n)
            .filter(|&j| {
                (qp.xl[j] > NLP_LOWER_BOUND_INF || qp.xu[j] < NLP_UPPER_BOUND_INF)
                    && (kept[j]
                        || working.bounds[j].is_active()
                        || near_active(x[j], qp.xl[j], qp.xu[j]))
            })
            .collect();
        let mut st = Self::with_bound_vars(qp.n, qp.m, bounded);
        st.fill_checked = prior.map_or(0, |l| l.fill_checked);
        st.fingerprint = fingerprint;
        st.stable = true;
        st.grows = true;
        st.gated = true;
        let mut ax = vec![0.0; qp.m];
        for ((&i, &j), &v) in qp.a.irows().iter().zip(qp.a.jcols()).zip(qp.a.values()) {
            ax[(i - 1) as usize] += v * x[(j - 1) as usize];
        }
        for i in 0..qp.m {
            st.ever_active[i] = prior.is_some_and(|l| l.ever_active[i])
                || working.constraints[i].is_active()
                || qp.bl[i] == qp.bu[i]
                || near_active(ax[i], qp.bl[i], qp.bu[i]);
        }
        st
    }

    /// The stable K_max the next Schur pass will most likely factor, for the
    /// warm-start pin that runs before it (gh#1360): `layout` as the last
    /// pass left it, plus a slot for every bound in `active_bounds` and a
    /// pattern row for every row in `active_cons`. `None` where
    /// [`Self::for_problem_at`] would not build a stable layout from
    /// `layout` (another QP shape or pattern, a refused layout, or its gate).
    ///
    /// The pass lays out its own K_max at the pinned point, from the same
    /// `layout`, so the two patterns agree unless a bound or row near-active
    /// at that point is new to it. Where they agree, the pin and the pass's
    /// first reset share one symbolic analysis; until now the pin factored
    /// the compact active-set KKT, so every warm step QP alternated two
    /// patterns and paid two analyses.
    pub(crate) fn for_pin(
        qp: &QpProblem,
        layout: &SchurLayout,
        active_cons: &[usize],
        active_bounds: &[usize],
        backend_reports_fill: bool,
        allow_indefinite: bool,
    ) -> Option<Self> {
        if qp.n + qp.m < crate::solver::SOFT_DROP_MIN_DIM
            || (qp.hessian_inertia != crate::HessianInertia::Psd && !allow_indefinite)
            || !backend_reports_fill
            || layout.n != qp.n
            || layout.m != qp.m
            || layout.stable_refused
            || layout.fingerprint != pattern_fingerprint(qp)
        {
            return None;
        }
        let mut held = vec![false; qp.n];
        for &j in layout.bound_var.iter().chain(active_bounds) {
            held[j] = true;
        }
        let bound_var: Vec<usize> = (0..qp.n).filter(|&j| held[j]).collect();
        let mut st = Self::with_bound_vars(qp.n, qp.m, bound_var);
        st.stable = true;
        st.gated = true;
        st.fingerprint = layout.fingerprint;
        st.ever_active[..qp.m].copy_from_slice(&layout.ever_active);
        for &i in active_cons {
            st.ever_active[i] = true;
        }
        for i in 0..qp.m {
            st.ever_active[i] |= qp.bl[i] == qp.bu[i];
        }
        Some(st)
    }

    /// Offer the next [`Self::reset`] the factor of `kkt` the linear solver
    /// holds, taken when its factorization count was `n_factor` and checked
    /// against `expected_neg` negative eigenvalues (gh#1360: a warm start's
    /// pin on this layout). The reset skips its unshifted stable
    /// factorization only when it would factor exactly this matrix, bit for
    /// bit, against the same inertia, with no factorization since: then the
    /// factor it would compute is the one held.
    pub(crate) fn offer_factor(&mut self, kkt: KktTriplet, expected_neg: i32, n_factor: u64) {
        self.held_factor = Some((kkt, expected_neg, n_factor));
    }

    /// The K_max of [`Self::for_pin`] with `active_cons` and `active_bounds`
    /// active and every other slot decoupled, and the K_max row of each,
    /// in the same order.
    pub(crate) fn pin_kkt(
        &self,
        qp: &QpProblem,
        active_cons: &[usize],
        active_bounds: &[usize],
    ) -> (KktTriplet, Vec<usize>, Vec<usize>) {
        let mut on = vec![false; self.m_total];
        let cons_rows: Vec<usize> = active_cons.iter().map(|&i| self.n + i).collect();
        let bound_rows: Vec<usize> = active_bounds
            .iter()
            .map(|&j| {
                self.n
                    + self
                        .compact_slot(self.m + j)
                        .expect("for_pin holds every active bound")
            })
            .collect();
        for &r in cons_rows.iter().chain(&bound_rows) {
            on[r - self.n] = true;
        }
        let kkt = self.build_k_max_triplet_indexed(qp, &on, &a_row_index(qp));
        (kkt, cons_rows, bound_rows)
    }

    /// The bound slots and pattern rows of a pattern-stable K_max, for the
    /// next [`Self::for_problem_at`]; `None` for any other.
    pub fn layout(&self) -> Option<SchurLayout> {
        self.gated.then(|| SchurLayout {
            n: self.n,
            m: self.m,
            bound_var: self
                .trimmed_bound_var
                .clone()
                .unwrap_or_else(|| self.bound_var.clone()),
            ever_active: self.ever_active[..self.m].to_vec(),
            stable_refused: self.stable_refused,
            fill_checked: self.fill_checked,
            fingerprint: self.fingerprint,
        })
    }

    /// Whether K_max holds full-layout slot `slot` (every general row does;
    /// a bound only if it was given a slot). [`Self::apply_change`] refuses a
    /// slot it does not hold; a caller about to activate one resets instead,
    /// and the reset admits it.
    pub fn holds_slot(&self, slot: usize) -> bool {
        self.compact_slot(slot).is_some()
    }

    /// Whether this K_max is pattern-stable (see [`Self::for_problem_at`]).
    pub fn is_pattern_stable(&self) -> bool {
        self.stable
    }

    /// Bound slots K_max holds.
    pub fn n_bound_slots(&self) -> usize {
        self.bound_var.len()
    }

    /// Admit every bound active in `working` that K_max holds no slot for,
    /// growing it (pattern-stable states only; a [`Self::for_problem`] state
    /// holds every bound that can be active). The safety net under
    /// [`Self::grow_for_entering_bound`], which is the growth path the solver
    /// takes.
    fn admit_active_bounds(&mut self, working: &WorkingSet) {
        if !self.grows {
            return;
        }
        let missing: Vec<usize> = (0..self.n)
            .filter(|&j| self.bound_slot[j].is_none() && working.bounds[j].is_active())
            .collect();
        self.admit(missing);
    }

    /// Grow K_max before the reset that lets a bound it holds no slot for
    /// enter (gh#1345 review). One entering bound is a symptom: an iterate
    /// moving toward bounds that were far at the warm start. So this admits,
    /// with the bound itself, every bound active in `working` or near-active
    /// at the current `x` ([`near_active`]), and after [`MAX_GROWTHS`]
    /// growths every bounded variable — the layout of [`Self::for_problem`],
    /// still pattern-stable. A pass therefore pays at most `MAX_GROWTHS + 1`
    /// fresh patterns for growth, however many far bounds enter; without the
    /// cap a QP whose optimum has `k` bounds far from its start paid `k`
    /// resets, each on a new, larger pattern, where `main` paid `k` rank-2
    /// updates.
    pub fn grow_for_entering_bound(&mut self, qp: &QpProblem, x: &[Number], working: &WorkingSet) {
        if !self.grows {
            return;
        }
        let bounded = |j: usize| qp.xl[j] > NLP_LOWER_BOUND_INF || qp.xu[j] < NLP_UPPER_BOUND_INF;
        let all = self.growths >= MAX_GROWTHS || x.len() != self.n;
        let missing: Vec<usize> = (0..self.n)
            .filter(|&j| {
                self.bound_slot[j].is_none()
                    && bounded(j)
                    && (all
                        || working.bounds[j].is_active()
                        || near_active(x[j], qp.xl[j], qp.xu[j]))
            })
            .collect();
        self.admit(missing);
    }

    /// Give each variable of `missing` (none held) a bound slot, rebuilding
    /// the state around the grown layout; the caller resets next.
    fn admit(&mut self, missing: Vec<usize>) {
        if missing.is_empty() {
            return;
        }
        let mut bound_var = std::mem::take(&mut self.bound_var);
        bound_var.extend(missing);
        bound_var.sort_unstable();
        // Keep each general row's flag; bound slots are always in the
        // pattern-stable layout, so theirs is irrelevant.
        let general = self.ever_active[..self.m].to_vec();
        let (lean, stable, growths, refused, checked, fingerprint, both) = (
            self.lean,
            self.stable,
            self.growths,
            self.stable_refused,
            self.fill_checked,
            self.fingerprint,
            self.both_singular,
        );
        *self = Self::with_bound_vars(self.n, self.m, bound_var);
        self.lean = lean;
        self.stable = stable;
        self.stable_refused = refused;
        self.fill_checked = checked;
        self.fingerprint = fingerprint;
        self.both_singular = both;
        self.gated = true;
        self.grows = true;
        self.growths = growths + 1;
        self.ever_active[..self.m].copy_from_slice(&general);
    }

    /// How many times K_max has grown since it was laid out.
    pub fn n_growths(&self) -> u32 {
        self.growths
    }

    /// Turn [`QpOptions::schur_lean_backsolves`]'s two economies on or off.
    pub fn with_lean_backsolves(mut self, on: bool) -> Self {
        self.lean = on;
        self
    }

    /// The §4.5 inertia shift δ in the currently cached factor.
    pub fn shift(&self) -> Number {
        self.shift
    }

    /// Active flag for slot `s` derived from the user-facing
    /// `WorkingSet`. Slots `[0, m)` map to general constraint
    /// rows; slots `[m, m+n)` map to variable bounds.
    pub fn slot_active(working: &WorkingSet, slot: usize) -> bool {
        let m = working.m();
        if slot < m {
            working.constraints[slot].is_active()
        } else {
            working.bounds[slot - m].is_active()
        }
    }

    fn slot_is_general(&self, slot: usize) -> bool {
        slot < self.m
    }

    /// K_max slot of full-layout slot `slot`; `None` for a free variable's
    /// bound, which has no slot (P7).
    fn compact_slot(&self, slot: usize) -> Option<usize> {
        if slot < self.m {
            Some(slot)
        } else {
            self.bound_slot[slot - self.m].map(|k| self.m + k)
        }
    }

    /// Full-layout slot of K_max slot `cs`.
    fn full_slot(&self, cs: usize) -> usize {
        if cs < self.m {
            cs
        } else {
            self.m + self.bound_var[cs - self.m]
        }
    }

    /// Whether K_max holds a slot for every variable's bound.
    fn has_every_bound_slot(&self) -> bool {
        self.bound_var.len() == self.n
    }

    /// [`Self::build_k_max_triplet_indexed`] with the row index of `A`
    /// built here, from a **full-layout** active pattern (length `m + n`).
    /// Test-only: `reset` builds the index once and keeps it.
    #[cfg(test)]
    pub(crate) fn build_k_max_triplet(&self, qp: &QpProblem, slot_active: &[bool]) -> KktTriplet {
        let compact: Vec<bool> = (0..self.m_total)
            .map(|cs| slot_active[self.full_slot(cs)])
            .collect();
        self.build_k_max_triplet_indexed(qp, &compact, &a_row_index(qp))
    }

    /// Build the K_max triplet for the given active-slot pattern, reading
    /// `A`'s rows through `a_rows` ([`a_row_index`]). Active slots carry the
    /// actual constraint row; inactive slots carry the `(p, p) = 1` sentinel.
    fn build_k_max_triplet_indexed(
        &self,
        qp: &QpProblem,
        slot_active: &[bool],
        a_rows: &(Vec<usize>, Vec<usize>),
    ) -> KktTriplet {
        let n_i = self.n as Index;
        let mut irn = Vec::new();
        let mut jcn = Vec::new();
        let mut vals = Vec::new();

        // H block (lower-triangle 1-based; normalize defensively), with an
        // explicit zero on every diagonal `H` does not store, so an inertia
        // shift changes values and not the pattern (gh#1206 P2).
        crate::kkt::push_h_block(qp, &mut irn, &mut jcn, &mut vals);

        // One row per slot.
        let a_jcols = qp.a.jcols();
        let a_vals = qp.a.values();
        let (row_ptr, row_entries) = (&a_rows.0, &a_rows.1);
        for slot in 0..self.m_total {
            let saddle_row = n_i + (slot as Index) + 1; // 1-based row in K_max
            if self.stable && (!self.slot_is_general(slot) || self.ever_active[slot]) {
                // gh#1345 P1: the slot's row and its diagonal, both always
                // present; the state picks which is zero. Numerically the
                // matrix assembled below in the other arm, plus explicit zeros.
                let on = slot_active[slot];
                if self.slot_is_general(slot) {
                    for &k in &row_entries[row_ptr[slot]..row_ptr[slot + 1]] {
                        irn.push(saddle_row);
                        jcn.push(a_jcols[k]);
                        vals.push(if on { a_vals[k] } else { 0.0 });
                    }
                } else {
                    let var = self.bound_var[slot - self.m];
                    irn.push(saddle_row);
                    jcn.push((var + 1) as Index);
                    vals.push(if on { 1.0 } else { 0.0 });
                }
                irn.push(saddle_row);
                jcn.push(saddle_row);
                vals.push(if on { 0.0 } else { 1.0 });
            } else if slot_active[slot] {
                if self.slot_is_general(slot) {
                    // This row's `A` entries, in triplet order.
                    for &k in &row_entries[row_ptr[slot]..row_ptr[slot + 1]] {
                        // (saddle_row, jcol, value) — saddle_row > n ≥ jcol ⇒ lower-tri.
                        irn.push(saddle_row);
                        jcn.push(a_jcols[k]);
                        vals.push(a_vals[k]);
                    }
                } else {
                    // Variable bound slot: single (saddle_row, var+1, 1).
                    let var = self.bound_var[slot - self.m];
                    irn.push(saddle_row);
                    jcn.push((var + 1) as Index);
                    vals.push(1.0);
                }
            } else {
                // Sentinel diagonal at (saddle_row, saddle_row, 1).
                irn.push(saddle_row);
                jcn.push(saddle_row);
                vals.push(1.0);
            }
        }

        KktTriplet {
            dim: self.dim,
            irn,
            jcn,
            vals,
        }
    }

    /// Build the rank-2 update vectors for slot `p` flipping from
    /// its current state in K_max (the BASE state, with all prior
    /// updates already applied) to the OPPOSITE state.
    ///
    /// `going_active = true`: slot transitions inactive ⇒ active.
    /// `going_active = false`: slot transitions active ⇒ inactive.
    ///
    /// Sign convention: with `u = e_p` and the rank-2 update
    /// `u vᵀ + v uᵀ`, an entry `v_p` contributes `2 v_p` to the
    /// `(p, p)` diagonal of the update. To get a `+1` diagonal
    /// change (going inactive: sentinel goes from 0 to 1) we set
    /// `v_p = +½`; for `-1` change (going active: 1 → 0) set
    /// `v_p = -½`.
    fn build_update_vectors(
        &self,
        qp: &QpProblem,
        slot: usize,
        going_active: bool,
    ) -> SparseChange {
        // 0-based row in K_max. `apply_change` has already refused a slot
        // K_max does not hold.
        let p = self.n + self.compact_slot(slot).unwrap_or(slot);
        let sign = if going_active { 1.0 } else { -1.0 };
        let mut v: Vec<(usize, Number)> = Vec::new();
        if self.slot_is_general(slot) {
            let (a_jcols, a_vals) = (qp.a.jcols(), qp.a.values());
            // The row index cached at the last reset, when it still describes
            // this `A`; a full scan otherwise. Both visit the row's triplets
            // in ascending order (the counting sort is stable), so `v` is the
            // same to the bit either way.
            match &self.a_rows {
                Some((ptr, entries)) if entries.len() == a_jcols.len() && ptr.len() == qp.m + 1 => {
                    for &k in &entries[ptr[slot]..ptr[slot + 1]] {
                        v.push(((a_jcols[k] - 1) as usize, sign * a_vals[k]));
                    }
                }
                _ => {
                    let row_1based = (slot + 1) as Index;
                    let a_irows = qp.a.irows();
                    for k in 0..a_irows.len() {
                        if a_irows[k] == row_1based {
                            v.push(((a_jcols[k] - 1) as usize, sign * a_vals[k]));
                        }
                    }
                }
            }
            // Ascending column, duplicates summed in triplet order — the
            // stable sort keeps that order — exactly as the dense
            // `v[col] += …` accumulation they replace.
            v.sort_by_key(|&(i, _)| i);
            let mut merged: Vec<(usize, Number)> = Vec::with_capacity(v.len() + 1);
            for (i, x) in v {
                match merged.last_mut() {
                    Some((j, acc)) if *j == i => *acc += x,
                    _ => merged.push((i, 0.0 + x)),
                }
            }
            v = merged;
        } else {
            v.push((slot - self.m, sign));
        }
        // `p ≥ n` exceeds every column index above, so this stays sorted.
        v.push((p, if going_active { -0.5 } else { 0.5 }));

        SparseChange { p, v }
    }

    /// Discard the update layer (U, V, `K_0⁻¹U`, S).
    fn clear_updates(&mut self) {
        self.changes.clear();
        self.kinv_u_cols.clear();
        self.s_matrix.clear();
        self.s_dim = 0;
    }

    /// Column `j` of `U`.
    fn u_col(&self, j: usize) -> SparseCol<'_> {
        self.changes[j / 2].u_col(j % 2)
    }

    /// Column `j` of `V`.
    fn v_col(&self, j: usize) -> SparseCol<'_> {
        self.changes[j / 2].v_col(j % 2)
    }

    /// Reset: discard any cached SMW state, build the K_max for
    /// the current working set, factor it via `linsol`. Runs
    /// inertia-control retries on `WrongInertia` / `Singular`
    /// per `QpOptions` (same δ-shift policy as the non-Schur
    /// `factorize_with_inertia_control`).
    pub fn reset(
        &mut self,
        linsol: &mut LinearSolver,
        qp: &QpProblem,
        working: &WorkingSet,
        expected_neg: i32,
        opts: &QpOptions,
    ) -> Result<(), QpError> {
        // Whatever this reset ends in, the factor `first_solve` was taken
        // against is gone.
        self.first_solve = None;
        // Only the first reset after `offer_factor` may use the held factor.
        let held = self.held_factor.take();
        // A refusal takes effect at the reset after it: a fill refusal whose
        // compact refactor failed kept the stable factor for its own reset
        // (review 6), and the updates since then are on that layout.
        if self.stable_refused {
            self.stable = false;
        }
        // With the stable layout off (refused, or off for this pass) the
        // trimmed bound slots and their growth buy nothing: lay out every
        // bounded variable, `main`'s layout, and stop growing, so a far
        // bound that enters later is a rank-2 update as on `main` rather
        // than a reset on a grown pattern (review 10). Done here, before the
        // reset builds anything, so a pass pays it once, at the reset after
        // the one that turned the stable layout off.
        if !self.stable && self.grows {
            let missing: Vec<usize> = (0..self.n)
                .filter(|&j| {
                    self.bound_slot[j].is_none()
                        && (qp.xl[j] > NLP_LOWER_BOUND_INF || qp.xu[j] < NLP_UPPER_BOUND_INF)
                })
                .collect();
            let trimmed = (!self.stable_refused).then(|| self.bound_var.clone());
            self.admit(missing);
            self.trimmed_bound_var = trimmed;
            self.grows = false;
        }
        self.admit_active_bounds(working);
        for cs in 0..self.m_total {
            self.base_active[cs] = Self::slot_active(working, self.full_slot(cs));
            self.ever_active[cs] |= self.base_active[cs];
        }
        let a_rows = a_row_index(qp);
        let mut kkt = self.build_k_max_triplet_indexed(qp, &self.base_active, &a_rows);
        self.a_rows = Some(a_rows);
        let mut rhs = vec![0.0; self.dim];

        // First attempt: no shift.
        // gh#1345 review: the stable layout hands FERAL one pattern reset
        // after reset, so its value-bounded MC64 cache now hits on them, and
        // a zero pivot read under a *reused* scaling is the artefact gh#1076
        // measured (44 of 47 such pivots on `pooling_rt2stp`). The active-set
        // wrapper turns FERAL's re-check of those off, because there the
        // pattern changed at nearly every factorization and the re-check
        // moved 63 of 138 Maros-Meszaros problems. On the stable layout's
        // factorizations, unshifted and every ladder rung, it is turned back
        // on: a spurious `Singular`
        // here would give up the layout, or send a full-rank set to the
        // rank-repair prune. The re-check costs one factorization, and only
        // when a zero pivot came from a cache hit.
        // Whether the stable attempt was refused over FERAL's byte budget
        // (`POUNCE_FERAL_MAX_FACTOR_BYTES`, gh#1249) — a refusal it latched
        // itself, not one an earlier factorization of this solve left.
        let mut over_budget = false;
        // The fill check (gh#1345 reviews 3-5). When the stable layout holds
        // general rows inactive at this reset, the compact layout is factored
        // first — the factorization `main` makes at this reset — and its
        // `nnz(L)` kept to compare the stable one's against ([`FILL_RATIO`]).
        // Bound slots add one entry each and no fill, so only general rows
        // can trigger it, and only the inactive ones: an active row is in the
        // compact layout as well. It runs once, and again only when the
        // held-but-inactive rows have more than doubled since the last
        // comparison, so a QP whose rows go inactive one at a time pays it a
        // logarithmic number of times, and a check passed while most held
        // rows were active is repeated once they drop (review 8).
        //
        // If the probe fails, there is nothing to compare, and the reset goes
        // on exactly as `main`'s does, from that failure, on the compact
        // layout, which this pass keeps: nothing more than `main` is paid.
        let held_inactive = (0..self.m)
            .filter(|&i| self.ever_active[i] && !self.base_active[i])
            .count();
        let probe_fill = self.stable && held_inactive > 2 * self.fill_checked;
        let mut compact_nnz = None;
        if probe_fill {
            let compact = self.compact_kkt(qp);
            let probe = linsol.factorize_and_solve(&compact, &mut rhs, Some(expected_neg));
            if probe.is_err() {
                self.stable = false;
                return self.finish_reset(linsol, compact, probe, expected_neg, opts);
            }
            compact_nnz = linsol.factor_nnz();
            rhs.fill(0.0);
        }
        let mut first = if self.stable {
            let latched_before = pounce_feral::budget_refusal().is_some();
            // gh#1360: the factor a warm start's pin left on this layout, if
            // it is of this exact matrix and nothing was factored since. The
            // pin factored it unshifted, with the same zero-pivot re-check
            // and the same inertia check, so the factorization below would
            // reproduce it.
            let reuse = held.is_some_and(|(h, neg, n_factor)| {
                neg == expected_neg
                    && n_factor == linsol.time_split().n_factor
                    && linsol.has_cached_factor()
                    && same_triplet(&h, &kkt)
            });
            let f = if reuse {
                Ok(())
            } else {
                linsol.set_reused_scaling_zero_pivot_recheck(true);
                let f = linsol.factorize_and_solve(&kkt, &mut rhs, Some(expected_neg));
                linsol.set_reused_scaling_zero_pivot_recheck(false);
                f
            };
            over_budget = f.is_err() && !latched_before && pounce_feral::budget_refusal().is_some();
            f
        } else {
            linsol.factorize_and_solve(&kkt, &mut rhs, Some(expected_neg))
        };
        // gh#1345 P1: the pattern-stable layout's explicit zeros are not
        // inert to FERAL — on a square vertex with every row live, a zero
        // diagonal on each live row exhausted inertia control where the
        // compact layout factored (gh#1083's fixture, see
        // `assemble_soft_active_set_kkt`). So a stable K_max reported
        // singular unshifted is tried on the compact layout before any shift,
        // and given up for good (`stable_refused`, kept in the layout the
        // next solve starts from) only when the compact layout factors. One
        // that fails on inertia keeps its pattern through the ladder below.
        //
        // When the compact layout fails too, the working set is at fault,
        // not the layout: a rank-deficient set, which the active-set loop
        // factors on purpose and repairs (gh#1076). The layout stays stable
        // for the next reset, and this one goes on — inertia ladder, B6
        // probe, the caller's prune — on the compact matrix already
        // factored, whose verdict `last_factor_singular` now reports. That
        // costs one factorization more than `main` per such reset (the
        // stable attempt), and nothing else.
        //
        // A refusal over the byte budget is neither: it is fatal, and FERAL
        // latches it so every later factorization of the solve is refused
        // too (gh#1249). The stable layout keeps the A rows of inactive
        // ever-active and near-active slots, so its fill can be over a budget
        // the compact layout is under, where `main` solved (gh#1345 review).
        // A refusal the stable attempt latched is therefore lifted and the
        // compact layout tried; if that is over budget as well, it latches
        // its own refusal and the solve ends as on `main`.
        let singular = matches!(&first, Err(e) if e.is_recoverable_factorization_failure())
            && linsol.last_factor_singular();
        if self.stable && (over_budget || singular) {
            if over_budget {
                pounce_feral::clear_budget_refusal();
            }
            self.stable = false;
            kkt = self.compact_kkt(qp);
            rhs.fill(0.0);
            first = linsol.factorize_and_solve(&kkt, &mut rhs, Some(expected_neg));
            let compact_factored = first.is_ok();
            let r = self.finish_reset(linsol, kkt, first, expected_neg, opts);
            // Over budget is a property of the layout, whatever the compact
            // retry returns (review 7). A singular stable K_max is the
            // layout's fault only when the compact one factors unshifted. A
            // compact factor reached on the ladder is not evidence: a
            // rank-deficient set (a duplicated equality row) fails both
            // layouts unshifted and then factors compact at a shift, and the
            // caller's prune repairs it; refusing the layout there gave it up
            // for a fault of the working set.
            if over_budget || compact_factored {
                self.stable_refused = true;
            } else {
                // The set is at fault, so the next reset, after the caller's
                // prune, tries the stable layout again (review 2). But each
                // such reset pays both layouts, and their patterns alternate,
                // so FERAL's one cached analysis misses on both: a prune loop
                // of many resets would pay that at every one. After
                // `MAX_BOTH_SINGULAR` of them the stable layout is off for
                // the rest of the pass, not refused: the next pass, on another
                // working set, starts stable (review 9).
                self.both_singular += 1;
                self.stable = self.both_singular < MAX_BOTH_SINGULAR;
            }
            return r;
        }
        if !self.stable {
            return self.finish_reset(linsol, kkt, first, expected_neg, opts);
        }
        // A stable K_max that failed unshifted on inertia keeps its pattern
        // through the ladder: an indefinite reduced Hessian fails the compact
        // layout the same way, so retrying compact first would cost a
        // factorization more than `main` at every such reset (review 4).
        // The zero-pivot re-check stays on for the ladder's rungs too: they
        // refactor the same stable pattern, whose scaling FERAL has cached
        // (gh#1345 review 6).
        linsol.set_reused_scaling_zero_pivot_recheck(true);
        let stable_result = self.finish_reset(linsol, kkt, first, expected_neg, opts);
        linsol.set_reused_scaling_zero_pivot_recheck(false);
        match stable_result {
            Ok(()) => {
                // The comparison, on the factor this reset keeps, shifted or
                // not: the shift is on the H diagonal and moves no pattern.
                if let Some(c) = compact_nnz
                    && let Some(nnz) = linsol.factor_nnz()
                {
                    if nnz as f64 > FILL_RATIO * c as f64 {
                        // The stable factor this reset reached, at its shift.
                        let (stable_base, shift) = (self.base_kkt.take(), self.shift);
                        let compact_err = match self.reset_compact(linsol, qp, expected_neg, opts) {
                            Err(e) if e.is_recoverable_factorization_failure() => e,
                            r => return r,
                        };
                        // The compact refactor failed where the probe
                        // factored (its ladder warm-started differently, a
                        // cache-dependent pivot): refactor the stable layout
                        // this reset already factored and keep it for this
                        // reset; the refusal stands for later ones (gh#1345
                        // review 6).
                        let Some(kkt) = stable_base else {
                            return Err(compact_err);
                        };
                        self.stable = true;
                        let mut rhs = vec![0.0; self.dim];
                        linsol.set_reused_scaling_zero_pivot_recheck(true);
                        let f = linsol.factorize_and_solve(&kkt, &mut rhs, Some(expected_neg));
                        linsol.set_reused_scaling_zero_pivot_recheck(false);
                        if f.is_err() {
                            // Both failed: the reset ends on the refused
                            // layout's terms, with the compact ladder's error,
                            // which describes the layout the pass keeps
                            // (review 12).
                            self.stable = false;
                            return Err(compact_err);
                        }
                        self.clear_updates();
                        self.base_kkt = Some(kkt);
                        self.shift = shift;
                        self.base_neg = expected_neg;
                        return Ok(());
                    }
                    self.fill_checked = held_inactive;
                }
                Ok(())
            }
            // The ladder was exhausted on the stable layout: gh#1083's
            // explicit-zero hazard as it showed, inertia control out to
            // `δ = 1e14`. The compact layout gets its own ladder. If that
            // fails as well, the stable layout is refused all the same, for
            // this pass and for later solves on the pattern, so no later
            // failing reset pays two ladders where `main` pays one (reviews
            // 5, 7). From the next reset the pass is on `main`'s layout
            // (review 10; see the start of this function).
            Err(e) if e.is_recoverable_factorization_failure() => {
                self.reset_compact(linsol, qp, expected_neg, opts)
            }
            r => r,
        }
    }

    /// The compact layout's K_max for the current `base_active`.
    fn compact_kkt(&mut self, qp: &QpProblem) -> KktTriplet {
        let stable = std::mem::replace(&mut self.stable, false);
        let kkt = self.build_k_max_triplet_indexed(
            qp,
            &self.base_active,
            self.a_rows.as_ref().expect("set by reset"),
        );
        self.stable = stable;
        kkt
    }

    /// Finish a reset on the compact layout after the stable one was given
    /// up: for excess fill, or after its inertia ladder was exhausted. The
    /// stable layout is refused (`stable_refused`, kept in the layout the
    /// next solve starts from) whatever the compact factorization returns.
    fn reset_compact(
        &mut self,
        linsol: &mut LinearSolver,
        qp: &QpProblem,
        expected_neg: i32,
        opts: &QpOptions,
    ) -> Result<(), QpError> {
        let kkt = self.compact_kkt(qp);
        self.stable = false;
        let mut rhs = vec![0.0; self.dim];
        let first = linsol.factorize_and_solve(&kkt, &mut rhs, Some(expected_neg));
        self.stable_refused = true;
        self.finish_reset(linsol, kkt, first, expected_neg, opts)
    }

    /// The rest of a [`Self::reset`] once the unshifted factorization of
    /// `kkt` has given `first`: accept it, or run the §4.5 inertia ladder
    /// (with gh#1206's B6 probe) on `kkt`.
    fn finish_reset(
        &mut self,
        linsol: &mut LinearSolver,
        mut kkt: KktTriplet,
        first: Result<(), QpError>,
        expected_neg: i32,
        opts: &QpOptions,
    ) -> Result<(), QpError> {
        let mut current = 0.0;
        let mut last_err: Option<QpError>;
        match first {
            Ok(()) => {
                crate::deadline::record_inertia_rung(
                    None,
                    opts.inertia_shift_initial,
                    opts.inertia_shift_factor,
                );
                self.clear_updates();
                self.base_kkt = Some(kkt.clone());
                self.shift = 0.0;
                self.base_neg = expected_neg;
                return Ok(());
            }
            Err(ref e) if e.is_recoverable_factorization_failure() => {
                last_err = Some(e.clone());
            }
            Err(e) => return Err(e),
        }

        let singular_unshifted = linsol.last_factor_singular();
        // The warm start of `factorize_with_inertia_control`, for the same
        // reason and with the same guarantees: begin one rung below the rung
        // that last succeeded in this top-level solve, replaying the skipped
        // rungs' shifts without factoring them, so any rung factors the
        // matrix the cold ladder would; never after a singular unshifted
        // factor (the B6 probe below needs rung 1).
        let start_rung = if singular_unshifted || !opts.inertia_warm_start {
            0
        } else {
            crate::deadline::last_inertia_rung(
                opts.inertia_shift_initial,
                opts.inertia_shift_factor,
            )
            .map_or(0, |k| k.saturating_sub(1))
        };
        let mut next = opts.inertia_shift_initial;
        for rung in 0..opts.inertia_max_shifts {
            // gh#1206 B6, as in `factorize_with_inertia_control`: singular
            // unshifted and at the first rung, and a dual shift on the active
            // slot rows (never the `(p, p) = 1` sentinels) factors — a
            // rank-deficient working set, which no rung of this ladder
            // repairs. The caller (`schur_reset_rank_repaired`) prunes it.
            if rung == 1
                && singular_unshifted
                && linsol.last_factor_singular()
                && !crate::deadline::expired()
                && linsol.probe_rank_deficiency(&kkt, self.n, expected_neg, opts)?
            {
                return Err(QpError::rank_deficient_working_set());
            }
            // As in `factorize_with_inertia_control`: a passed deadline ends
            // the ladder as a cut-off. Climbing on would factor every rung of
            // a matrix no shift may repair (the B6 probe above is skipped once
            // the deadline has passed), and the "singular" it then returned
            // reached the caller as a linear-solver failure, not a time limit.
            if crate::deadline::expired() {
                return Err(QpError::DeadlineExpired);
            }
            kkt.add_h_diagonal_shift_except(self.n, next - current, linsol.stabilized_columns());
            current = next;
            if rung < start_rung {
                next *= opts.inertia_shift_factor;
                continue;
            }
            let mut rhs_local = vec![0.0; self.dim];
            match linsol.factorize_and_solve(&kkt, &mut rhs_local, Some(expected_neg)) {
                Ok(()) => {
                    crate::deadline::record_inertia_rung(
                        Some(rung),
                        opts.inertia_shift_initial,
                        opts.inertia_shift_factor,
                    );
                    self.clear_updates();
                    self.base_kkt = Some(kkt.clone());
                    self.shift = current;
                    self.base_neg = expected_neg;
                    return Ok(());
                }
                Err(ref e) if e.is_recoverable_factorization_failure() => {
                    last_err = Some(e.clone());
                    next *= opts.inertia_shift_factor;
                }
                Err(e) => return Err(e),
            }
        }
        Err(last_err.unwrap_or_else(|| {
            QpError::LinearSolverFailure(format!(
                "Schur reset: inertia control exhausted {} shifts (final δ = {:.3e})",
                opts.inertia_max_shifts, current
            ))
        }))
    }

    /// Apply a working-set flip on slot `slot`. Computes the rank-
    /// 2 update vectors, requests `K_0⁻¹ u` and `K_0⁻¹ v` via the
    /// cached `LinearSolver::resolve`, appends them to `U`, `V`,
    /// `K_0⁻¹ U`, and grows the dense Schur block `S` by 2.
    pub fn apply_change(
        &mut self,
        linsol: &mut LinearSolver,
        qp: &QpProblem,
        slot: usize,
        going_active: bool,
    ) -> Result<(), QpError> {
        let Some(cs) = self.compact_slot(slot) else {
            // A free variable has no bound to activate or release.
            return Err(QpError::LinearSolverFailure(format!(
                "Schur update on the bound of free variable {}: K_max holds no slot for it",
                slot - self.m
            )));
        };
        let change = self.build_update_vectors(qp, slot, going_active);
        let p = change.p;
        // `u = e_p`. A slot inactive at the last reset has the sentinel row
        // `(p, p) = 1` and nothing else in row or column `p` of `K_0` (the
        // inertia shift touches the H block only), so `K_0 e_p = e_p` and
        // `K_0⁻¹ u = u` exactly — no back-solve needed (gh#1206 P4: 0.4 s
        // each at `dim = 448 117`). The base factor is what `resolve` uses,
        // so flips since the reset do not change this.
        //
        // A slot *active* at the last reset is the mirror case (gh#1214;
        // under `lean` only — see `QpOptions::schur_lean_backsolves`).
        // Column `p` of `K_0` is then the slot's constraint normal and nothing
        // else — `[a_p; 0]` for a row, `e_j` for the bound on `x_j`, with no
        // `(p, p)` entry — and that is exactly the `x`-part of `v`, up to its
        // sign: `v = sign·K_0 e_p + v_p e_p`. So
        //
        //     K_0⁻¹ v = sign·e_p + v_p·K_0⁻¹ e_p,
        //
        // and the one back-solve for `K_0⁻¹ e_p` serves both columns. A drop
        // pays two otherwise; on a step-3 crossover QP of a synthetic
        // 15 k-variable collocation model, 197 of 406 updates were such drops.
        // It is exact where the second back-solve is not, and still moves a
        // degenerate QP's pivots at round-off level, hence the gate.
        let (kinv_u, kinv_v) = if self.base_active[cs] && self.lean {
            let mut kinv_u = vec![0.0; self.dim];
            kinv_u[p] = 1.0;
            linsol.resolve(&mut kinv_u)?;
            let sign = if going_active { 1.0 } else { -1.0 };
            let v_p = if going_active { -0.5 } else { 0.5 };
            let mut kinv_v: Vec<Number> = kinv_u.iter().map(|&k| v_p * k).collect();
            kinv_v[p] += sign;
            (KinvCol::Dense(kinv_u), KinvCol::Dense(kinv_v))
        } else {
            let kinv_u = if self.base_active[cs] {
                let mut kinv_u = vec![0.0; self.dim];
                kinv_u[p] = 1.0;
                linsol.resolve(&mut kinv_u)?;
                KinvCol::Dense(kinv_u)
            } else {
                KinvCol::Unit(p)
            };
            let mut kinv_v = vec![0.0; self.dim];
            for &(i, x) in &change.v {
                kinv_v[i] = x;
            }
            linsol.resolve(&mut kinv_v)?;
            (kinv_u, KinvCol::Dense(kinv_v))
        };

        let old_dim = self.s_dim;
        let new_dim = old_dim + 2;
        let mut new_s = vec![0.0; new_dim * new_dim];

        // Copy old S into the top-left old_dim × old_dim block.
        for i in 0..old_dim {
            for j in 0..old_dim {
                new_s[i * new_dim + j] = self.s_matrix[i * old_dim + j];
            }
        }
        // New rows: V_new[i]ᵀ K_0⁻¹ U_j for the two new V rows.
        // V appended columns: [v, u] (we append v first, then u).
        // U appended columns: [u, v].
        // Index convention: new column index `old_dim`  → u
        //                                  `old_dim + 1` → v
        // For V: new row `old_dim`     → vᵀ
        //                `old_dim + 1` → uᵀ
        // Every product below is a sparse `V` column against a cached
        // `K_0⁻¹ U` column: O(nnz(v)), not O(dim) (P3).
        let v_new_rows = [change.v_col(0), change.v_col(1)];
        let u_new_cols = [&kinv_u, &kinv_v];

        // Top-right block: old V rows × new K_0⁻¹ U cols.
        for i in 0..old_dim {
            let vi = self.v_col(i);
            new_s[i * new_dim + old_dim] = vi.dot_kinv(&kinv_u);
            new_s[i * new_dim + old_dim + 1] = vi.dot_kinv(&kinv_v);
        }
        // Bottom-left block: new V rows × old K_0⁻¹ U cols.
        for ii in 0..2 {
            for j in 0..old_dim {
                new_s[(old_dim + ii) * new_dim + j] = v_new_rows[ii].dot_kinv(&self.kinv_u_cols[j]);
            }
        }
        // Bottom-right block: 2×2 from new V rows × new K_0⁻¹ U cols.
        for ii in 0..2 {
            for jj in 0..2 {
                let entry = v_new_rows[ii].dot_kinv(u_new_cols[jj]);
                let identity = if ii == jj { 1.0 } else { 0.0 };
                new_s[(old_dim + ii) * new_dim + old_dim + jj] = entry + identity;
            }
        }

        self.changes.push(change);
        self.kinv_u_cols.push(kinv_u);
        self.kinv_u_cols.push(kinv_v);
        self.s_matrix = new_s;
        self.s_dim = new_dim;

        Ok(())
    }

    /// Solve `K_W [x; λ] = rhs` using SMW. `rhs` is overwritten
    /// with the solution. Requires that `reset` has been called
    /// at least once.
    /// `y = (K_0 + UVᵀ) x` — a matvec against the operator the SMW formula
    /// inverts, used to form the refinement residual.
    ///
    /// `K_0` is stored as **lower-triangle** 1-based triplets, so off-diagonal
    /// entries must be applied to both `(i,j)` and `(j,i)`; getting that wrong
    /// would silently halve the symmetric part and make refinement diverge.
    /// Returns `None` when no base matrix has been recorded (no reset yet), in
    /// which case the caller simply skips refinement.
    fn kw_matvec(&self, x: &[Number]) -> Option<Vec<Number>> {
        let kkt = self.base_kkt.as_ref()?;
        let mut y = vec![0.0; self.dim];
        for k in 0..kkt.irn.len() {
            let i = (kkt.irn[k] - 1) as usize;
            let j = (kkt.jcn[k] - 1) as usize;
            let v = kkt.vals[k];
            y[i] += v * x[j];
            if i != j {
                y[j] += v * x[i];
            }
        }
        // + U (Vᵀ x)
        for j in 0..self.s_dim {
            let c = self.v_col(j).dot_dense(x);
            if c != 0.0 {
                self.u_col(j).add_scaled_to(c, &mut y);
            }
        }
        Some(y)
    }

    /// `r = b − (K_0 + UVᵀ)x`, computed as [`Self::kw_matvec`] computes the
    /// product, and whether `r` is **at the round-off floor**: every
    /// component inside the standard bound on the error of computing it,
    ///
    /// ```text
    ///     |r_i| ≤ γ_{k_i+1} · (|b_i| + (|K_0||x| + |U|(|V|ᵀ|x|))_i),
    ///     γ_k = k·u / (1 − k·u),   u = ε/2,
    /// ```
    ///
    /// where `k_i` counts the products summed into row `i` (Higham,
    /// *Accuracy and Stability of Numerical Algorithms*, 2nd ed., §3.1 and
    /// eq. (12.2)'s residual term). A residual within it carries no
    /// information about the error in `x`: the same `x` could have produced
    /// any vector of that size. Componentwise on purpose, so a row of `O(1)`
    /// operands is held to `O(1)·ε` however large other rows make `‖b‖`.
    ///
    /// **Rows with vanishing operands** take the Arioli–Demmel–Duff scale
    /// instead (*SIAM J. Matrix Anal. Appl.* 10 (1989), 165–190): where
    /// `|b_i| + (|K||x|)_i` falls below `1000·dim·u·(|b_i| + ‖K_i‖∞‖x‖∞)`,
    /// the row's scale is `(|K||x|)_i + ‖K_i‖∞‖x‖∞`. Without it the test
    /// almost never passed on the collocation QP: rows of K_max with
    /// `b_i = 0` and operands of ~1e-32 left `r_i = 3.7e-34` against
    /// `(|K||x|)_i = 4e-32` — a 1% componentwise error in a row that
    /// contributes nothing at a scale of `‖b‖∞ = 90` — and kept every
    /// solve refining.
    ///
    /// `None` when no base matrix is recorded, as for `kw_matvec`. Without
    /// `lean` the floor is never consulted, so this is `kw_matvec`'s residual
    /// and `false`.
    fn residual(&self, b: &[Number], x: &[Number]) -> Option<(Vec<Number>, bool)> {
        if !self.lean {
            // The floor is consulted only under `lean`; skip its bookkeeping.
            let kx = self.kw_matvec(x)?;
            let r = b.iter().zip(kx.iter()).map(|(&bi, &ki)| bi - ki).collect();
            return Some((r, false));
        }
        let kkt = self.base_kkt.as_ref()?;
        let mut y = vec![0.0; self.dim];
        let mut ay = vec![0.0; self.dim];
        let mut terms = vec![0u32; self.dim];
        // ‖K_i‖∞, for the Arioli–Demmel–Duff scale.
        let mut row_max = vec![0.0_f64; self.dim];
        for k in 0..kkt.irn.len() {
            let i = (kkt.irn[k] - 1) as usize;
            let j = (kkt.jcn[k] - 1) as usize;
            let v = kkt.vals[k];
            y[i] += v * x[j];
            ay[i] += (v * x[j]).abs();
            terms[i] += 1;
            row_max[i] = row_max[i].max(v.abs());
            if i != j {
                y[j] += v * x[i];
                ay[j] += (v * x[i]).abs();
                terms[j] += 1;
                row_max[j] = row_max[j].max(v.abs());
            }
        }
        // + U (Vᵀ x): `c = v_jᵀx` is itself a sum, so a row it lands in
        // carries that sum's terms as well as its own product.
        for j in 0..self.s_dim {
            let vj = self.v_col(j);
            let c = vj.dot_dense(x);
            let (ac, nc, vmax) = match vj {
                SparseCol::Unit(p) => (x[p].abs(), 1, 1.0),
                SparseCol::Entries(e) => (
                    e.iter().map(|&(i, v)| (v * x[i]).abs()).sum::<Number>(),
                    e.len() as u32,
                    e.iter().fold(0.0_f64, |a, &(_, v)| a.max(v.abs())),
                ),
            };
            let uj = self.u_col(j);
            if c != 0.0 {
                uj.add_scaled_to(c, &mut y);
            }
            match uj {
                SparseCol::Unit(p) => {
                    ay[p] += ac;
                    terms[p] += nc + 1;
                    row_max[p] = row_max[p].max(vmax);
                }
                SparseCol::Entries(e) => {
                    for &(i, v) in e {
                        ay[i] += v.abs() * ac;
                        terms[i] += nc + 1;
                        row_max[i] = row_max[i].max(v.abs() * vmax);
                    }
                }
            }
        }
        let u = 0.5 * Number::EPSILON;
        let x_inf = x.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
        let switch = 1000.0 * self.dim as Number * u;
        let mut at_floor = true;
        let r: Vec<Number> = (0..self.dim)
            .map(|i| {
                let ri = b[i] - y[i];
                // `+ 1` for the subtraction from `b_i`.
                let ku = Number::from(terms[i] + 1) * u;
                let gamma = ku / (1.0 - ku);
                let natural = b[i].abs() + ay[i];
                let wide = row_max[i] * x_inf;
                let scale = if natural > switch * (b[i].abs() + wide) {
                    natural
                } else {
                    ay[i] + wide
                };
                // A NaN residual or scale is never at the floor.
                let within = matches!(
                    ri.abs().partial_cmp(&(gamma * scale)),
                    Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
                );
                if !within {
                    at_floor = false;
                }
                ri
            })
            .collect();
        Some((r, at_floor))
    }

    /// Solve `(K_0 + UVᵀ) x = rhs` in place, **with iterative refinement**.
    ///
    /// Refinement is not a nicety here; it is what makes this path a
    /// performance switch rather than an accuracy trade. The SMW correction is
    /// computed against a factor of `K_0`, and its error grows with the number
    /// of accumulated rank-2 updates, so the returned step drifts as the update
    /// layer fills. That drift lands directly in the iterate: the active-set
    /// loop takes the (slightly wrong) step, and the final `x` inherits every
    /// step's error. Measured on the `tests/schur_vs_refactor.rs`
    /// singular-Hessian QP, whose exact optimum is `x₀ = 1.5`:
    ///
    /// | `max_schur_updates_before_refactor` | error vs refactor path |
    /// |---|---|
    /// | 1  | 0 (exact) |
    /// | 5  | 0 (exact) |
    /// | 50 (default) | 1.5e-6 |
    ///
    /// A `1e-6` primal error is far above the `1e-9` `opt_tol` this engine
    /// claims, and it was enough to drop the Maros-Mészáros spot check from
    /// 22/24 to 20/24 when the Schur path was enabled. Refining against the
    /// true operator removes the dependence on how full the update layer is.
    ///
    /// Mirrors the convex IPM's `solve_refined`, for the same reason: a single
    /// back-solve near a degenerate optimum loses digits.
    ///
    /// `rhs` is in the full layout (`n + m + n`; see the type docs). When
    /// K_max leaves free variables' slots out (P7) it is gathered into K_max
    /// order, solved, and scattered back; a left-out slot's row is the
    /// decoupled `(p, p) = 1` sentinel, whose solution is its right-hand side.
    pub fn solve(&mut self, linsol: &mut LinearSolver, rhs: &mut [Number]) -> Result<(), QpError> {
        if self.has_every_bound_slot() {
            return self.solve_compact(linsol, rhs);
        }
        let full = self.n + self.m + self.n;
        if rhs.len() != full {
            return Err(QpError::DimensionMismatch(format!(
                "Schur solve RHS length {} but the full slot layout is {full}",
                rhs.len()
            )));
        }
        let mut c = vec![0.0; self.dim];
        c[..self.n].copy_from_slice(&rhs[..self.n]);
        for cs in 0..self.m_total {
            c[self.n + cs] = rhs[self.n + self.full_slot(cs)];
        }
        self.solve_compact(linsol, &mut c)?;
        rhs[..self.n].copy_from_slice(&c[..self.n]);
        for cs in 0..self.m_total {
            rhs[self.n + self.full_slot(cs)] = c[self.n + cs];
        }
        Ok(())
    }

    /// [`Self::solve`] on a right-hand side already in K_max order.
    fn solve_compact(
        &mut self,
        linsol: &mut LinearSolver,
        rhs: &mut [Number],
    ) -> Result<(), QpError> {
        /// Refinement passes.
        ///
        /// Two used to be the cap, on the reasoning quoted above — "the drift
        /// is a small relative perturbation, not a conditioning wall". That
        /// holds for the update layer's own drift and does not hold once the
        /// objective is large: with `‖P‖ ≈ 2.4e8` the base factor's H block
        /// dwarfs the O(1) constraint rows the SMW columns carry, `S` is
        /// correspondingly ill-conditioned, and the first two passes take the
        /// residual from `1.7e7` down to only `1.3e3` — a *relative* KKT
        /// residual of `7e-5`, handed to the active-set loop as an exact
        /// direction (gh#958).
        ///
        /// The loop stops on `IR_MIN_GAIN` as soon as a pass buys less than a
        /// factor of two, so a well-scaled solve still converges in one or two
        /// passes and pays nothing for this ceiling; it is reached only where
        /// refinement is still making progress, which is exactly where it is
        /// worth spending. Measured on gh#958's 4-variable rank-deficient QP,
        /// `‖P‖ ≈ 2.4e8`: the passes actually used run 1–12 across the solve,
        /// the residual lands at `1e-10`–`1e-17` against `‖b‖ ≈ 1e6`–`1e7`,
        /// and the engine goes from `numerical_failure` at a point violating
        /// `Gx ≤ h` by `3.5e-3` to the true optimum at `12` iterations.
        ///
        /// **Where the number comes from.** Swept against
        /// `pounce-convex/tests/issue958_objective_scale_invariance.rs`, the
        /// verdict is a step function: caps 2, 4, 6 and 8 all leave at least
        /// one arm red, 10 is the first that passes, and 16 and 24 are
        /// bit-identical to 10 — the answer saturates there. 12 is the first
        /// round value above the saturation point, chosen so the ceiling has
        /// margin over the measurement rather than sitting on its edge. It is
        /// a ceiling, not a target: `IR_MIN_GAIN` decides when to stop, and on
        /// every solve that does not need the passes it stops long before
        /// this.
        const IR_MAX_PASSES: usize = 12;
        /// Minimum fractional residual reduction for a pass to count as
        /// progress. Below this the correction is round-off, not signal.
        const IR_MIN_GAIN: Number = 0.5;

        let b = rhs.to_vec();
        self.first_solve_once(linsol, rhs)?;

        // Deliberately NOT gated on `‖b‖`. The phase-1 elastic system carries
        // the penalty `γ = 1e6` in its RHS, so a `‖b‖`-relative test treats an
        // absolute residual of ~1e-8 as converged — and on an operator that
        // `γ` has made this ill-conditioned, 1e-8 of residual is ~1e-6 of
        // *solution* error, which is precisely the drift being fixed. Refine
        // while the residual keeps shrinking instead, and stop when it does
        // not: that is scale-free and cannot loop.
        //
        // **Best-so-far**, so refinement can only improve the answer. The loop
        // applies a correction before it can know whether that correction
        // helped, and near the precision floor one does not: the next pass
        // measures the *larger* residual, breaks on `IR_MIN_GAIN`, and leaves
        // the worse iterate behind. Measured on gh#958, a pass took the
        // residual from `4.5e5` to `7.4e5` and that was what came back. It is
        // also what makes the ceiling above safe to raise: an extra pass can
        // now cost time, and nothing else.
        //
        // One buffer, filled by `copy_from_slice`, so this is one allocation
        // per solve — the same order as `b` above — rather than one per pass.
        //
        // **Round-off floor** (gh#1214). The gain test alone cannot see that a
        // residual is nothing but the rounding error of computing it, and at
        // that level one ulp of noise reads as a halving: on a step-3 QP of
        // the synthetic collocation model the first SMW solve already left
        // `‖r‖∞ = 1.4e-14` against `‖b‖∞ = 90`, the next pass measured
        // `7.1e-15` — one ulp of `b` — and paid a second correction for it.
        // 434 of that QP's 621 step solves took two corrections and 179 one,
        // 1 692 back-solves where the answer needed about 900. So, under
        // `QpOptions::schur_lean_backsolves`, a pass also stops once every
        // component of `r` lies inside the bound on its own rounding error
        // (see [`Self::residual`]): a correction computed from such an `r` is
        // a solve of noise. The test is componentwise, never `‖b‖`-relative,
        // for the reason above — a row whose operands are `O(1)` is held to
        // `O(1)·ε` however large `γ` makes `‖b‖`. It is gated because the
        // corrections it skips, noise or not, round differently, and some
        // degenerate QPs' pivots follow the last bit (see that option).
        let mut best_x: Vec<Number> = rhs.to_vec();
        let mut best_norm = Number::INFINITY;
        let mut prev = Number::INFINITY;
        // The residual norm of `rhs` as it stands, once measured; `None`
        // while a correction applied to it has not been weighed (gh#1345 P4).
        let mut current_norm: Option<Number> = None;
        for _ in 0..IR_MAX_PASSES {
            let Some((mut r, at_floor)) = self.residual(&b, rhs) else {
                // No base matrix: `kw_matvec` has none either.
                current_norm = Some(Number::INFINITY);
                break;
            };
            let r_norm = r.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
            current_norm = Some(r_norm);
            if !r_norm.is_finite() {
                break;
            }
            if r_norm < best_norm {
                best_norm = r_norm;
                best_x.copy_from_slice(rhs);
            }
            if r_norm == 0.0 || (self.lean && at_floor) {
                break;
            }
            // No meaningful progress ⇒ further passes are noise.
            if r_norm > prev * (1.0 - IR_MIN_GAIN) {
                break;
            }
            prev = r_norm;
            // A correction that cannot be computed leaves the unrefined answer
            // in place rather than failing the solve — it is still usable, and
            // the caller's own verification decides whether it is good enough.
            if self.solve_once(linsol, &mut r).is_err() {
                break;
            }
            for (xi, &dxi) in rhs.iter_mut().zip(r.iter()) {
                *xi += dxi;
            }
            current_norm = None;
        }
        // The loop measures the residual at the TOP of a pass, so a
        // correction applied by the last pass it ran was never weighed. Weigh
        // it here — one matvec, no back-solve — and fall back to the best
        // iterate when the last correction was not an improvement. `is_nan()`
        // is spelled out rather than folded into a negated comparison so a NaN
        // residual takes the fallback explicitly.
        //
        // Only when `IR_MAX_PASSES` ran out with a correction applied, though
        // (gh#1345 P4). Every other exit breaks at the top of a pass, after
        // measuring the residual of `rhs` as it stands — by the same
        // arithmetic, in the same order, as `kw_matvec` here, so the norm it
        // measured is this one to the bit — and paying for the matvec again
        // bought nothing. At `dim ≈ 1.8e5` that was one `nnz(K_0)` pass per
        // Schur solve.
        let final_norm = match current_norm {
            Some(r_norm) => r_norm,
            None => self
                .kw_matvec(rhs)
                .map(|kx| {
                    b.iter()
                        .zip(kx.iter())
                        .map(|(&bi, &ki)| (bi - ki).abs())
                        .fold(0.0_f64, f64::max)
                })
                .unwrap_or(Number::INFINITY),
        };
        if final_norm.is_nan() || final_norm > best_norm {
            rhs.copy_from_slice(&best_x);
        }
        Ok(())
    }

    /// [`Self::solve_once`] for the right-hand side a solve starts from,
    /// reusing `K_0⁻¹b` when `b` is the last one's to the bit (see
    /// `first_solve`). Bitwise, not `==`, so `-0.0` and `0.0` are different
    /// right-hand sides and a hit returns exactly what a back-solve would.
    fn first_solve_once(
        &mut self,
        linsol: &mut LinearSolver,
        rhs: &mut [Number],
    ) -> Result<(), QpError> {
        self.check_dim(rhs)?;
        let cached = self.first_solve.as_ref().and_then(|(b, z)| {
            let same = b.len() == rhs.len()
                && b.iter()
                    .zip(rhs.iter())
                    .all(|(x, y)| x.to_bits() == y.to_bits());
            same.then_some(z)
        });
        if let Some(z) = cached {
            rhs.copy_from_slice(z);
        } else {
            let b = rhs.to_vec();
            linsol.resolve(rhs)?;
            self.first_solve = Some((b, rhs.to_vec()));
        }
        self.apply_smw(rhs)
    }

    fn check_dim(&self, rhs: &[Number]) -> Result<(), QpError> {
        if rhs.len() != self.dim {
            return Err(QpError::DimensionMismatch(format!(
                "Schur solve RHS length {} but K_max dim is {}",
                rhs.len(),
                self.dim
            )));
        }
        Ok(())
    }

    /// One unrefined SMW solve: `x = K_0⁻¹b − K_0⁻¹U · S⁻¹ · VᵀK_0⁻¹b`.
    fn solve_once(&self, linsol: &mut LinearSolver, rhs: &mut [Number]) -> Result<(), QpError> {
        self.check_dim(rhs)?;
        // z = K_0⁻¹ rhs
        linsol.resolve(rhs)?;
        self.apply_smw(rhs)
    }

    /// The SMW correction on `z = K_0⁻¹b`, in place:
    /// `z ← z − K_0⁻¹U · S⁻¹ · Vᵀz`.
    fn apply_smw(&self, rhs: &mut [Number]) -> Result<(), QpError> {
        if self.s_dim == 0 {
            return Ok(());
        }
        // w = Vᵀ z
        let mut w = vec![0.0; self.s_dim];
        for (j, wj) in w.iter_mut().enumerate() {
            *wj = self.v_col(j).dot_dense(rhs);
        }
        // y = S⁻¹ w
        let y = small_dense_lu_solve(&self.s_matrix, self.s_dim, &w)?;
        // x = z − K_0⁻¹ U y = z − Σ y_j · kinv_u_cols[j]
        for (kinv_uj, &y_j) in self.kinv_u_cols.iter().zip(y.iter()) {
            kinv_uj.sub_scaled_from(y_j, rhs);
        }
        Ok(())
    }

    /// Should the caller refactor? Returns true when the Schur
    /// block has reached the per-options threshold.
    pub fn needs_reset(&self, opts: &QpOptions) -> bool {
        self.s_dim >= opts.max_schur_updates_before_refactor as usize
    }

    /// Whether one more update fits before [`Self::needs_reset`] would ask
    /// for a refactorization anyway — so a caller that refactors on a full
    /// block does not pay the update's back-solves first.
    pub fn has_room_for_update(&self, opts: &QpOptions) -> bool {
        self.s_dim + 2 < opts.max_schur_updates_before_refactor as usize
    }

    pub fn n_schur_updates(&self) -> u32 {
        (self.s_dim / 2) as u32
    }

    /// Negative eigenvalues of `K_W = K_0 + UVᵀ`, from the base factor's
    /// count and the small Schur block alone — no factorization (gh#1206
    /// P1). `None` when the block cannot settle it: `K_W` singular or so
    /// close to it that the count would be a coin flip, or `S` failing the
    /// symmetry it has in exact arithmetic.
    ///
    /// **Derivation.** The update is `UVᵀ = Σ_k (u_k v_kᵀ + v_k u_kᵀ)` with
    /// `U = [u_0, v_0, u_1, v_1, …]` and `V = [v_0, u_0, …] = U C`, where
    /// `C = blockdiag([[0, 1], [1, 0]])` is symmetric with `C² = I`. So
    /// `K_W = K_0 + U C Uᵀ`, a symmetric rank-`2k` update, and the
    /// non-symmetric `S = I + VᵀK_0⁻¹U = I + C UᵀK_0⁻¹U` is `C·G` with
    /// `G = C + UᵀK_0⁻¹U` symmetric. Border `K_0` with
    ///
    /// ```text
    ///     M = ┌ K_0   U  ┐
    ///         └ Uᵀ   −C  ┘
    /// ```
    ///
    /// The Schur complement of `K_0` in `M` is `−C − UᵀK_0⁻¹U = −G`; that of
    /// `−C` (nonsingular, `(−C)⁻¹ = −C`) is `K_0 + U C Uᵀ = K_W`. Haynsworth
    /// inertia additivity applied both ways gives
    /// `In(K_0) + In(−G) = In(−C) + In(K_W)`, and `−C` has `k` eigenvalues of
    /// each sign, so
    ///
    /// ```text
    ///     neg(K_W) = neg(K_0) + pos(G) − k,   zero(K_W) = zero(K_0) + zero(G).
    /// ```
    ///
    /// This is Gill, Murray, Saunders & Wright (1990), "A Schur-complement
    /// method for sparse quadratic programming", for the rank-2 form used
    /// here rather than their bordered one. `G` is `S` with its rows swapped
    /// in pairs (row `2i` of `G` is row `2i + 1` of `S`), so no new data is
    /// needed; its eigenvalues come from a cyclic Jacobi sweep, which is
    /// `O(s_dim³)` on a block of at most `max_schur_updates_before_refactor`.
    pub fn updated_neg_evals(&self) -> Option<i32> {
        let s = self.s_dim;
        if s == 0 {
            return Some(self.base_neg);
        }
        let mut g = vec![0.0; s * s];
        for i in 0..s {
            let src = i ^ 1;
            g[i * s..(i + 1) * s].copy_from_slice(&self.s_matrix[src * s..(src + 1) * s]);
        }
        let g_max = g.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
        if !g_max.is_finite() {
            return None;
        }
        // Symmetric in exact arithmetic; an asymmetry above round-off means
        // the cached columns no longer describe one operator.
        for i in 0..s {
            for j in 0..i {
                let (a, b) = (g[i * s + j], g[j * s + i]);
                if (a - b).abs() > SCHUR_SYMMETRY_REL * g_max.max(1.0) {
                    return None;
                }
                let mean = 0.5 * (a + b);
                g[i * s + j] = mean;
                g[j * s + i] = mean;
            }
        }
        let eig = symmetric_eigenvalues(g, s)?;
        let e_max = eig.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
        let floor = SCHUR_INERTIA_REL * e_max.max(1.0);
        if eig.iter().any(|v| v.abs() <= floor) {
            return None;
        }
        let pos = eig.iter().filter(|&&v| v > 0.0).count() as i32;
        Some(self.base_neg + pos - (s / 2) as i32)
    }

    /// This state, pattern-stable over every bound slot it holds and the
    /// general rows flagged in `ever_active_general` — test-only, so the
    /// stable layout can be reached on a QP below `SOFT_DROP_MIN_DIM`.
    #[cfg(test)]
    pub(crate) fn force_pattern_stable(mut self, ever_active_general: &[bool]) -> Self {
        self.stable = true;
        self.ever_active[..self.m].copy_from_slice(ever_active_general);
        self
    }

    /// `(changes, stored v entries)` of the update layer — test-only, for
    /// the P3 storage check.
    #[cfg(test)]
    pub(crate) fn stored_update_entries(&self) -> (usize, usize) {
        (
            self.changes.len(),
            self.changes.iter().map(|c| c.v.len()).sum(),
        )
    }
}

/// Row index of `A`'s triplets: row `i`'s entries are
/// `entries[ptr[i]..ptr[i + 1]]`, each a position in `A`'s triplet arrays,
/// in the order they appear there.
///
/// `SchurState::build_k_max_triplet` used to find an active row's entries by
/// scanning every triplet of `A`, once per active row — `O(m · nnz(A))` per
/// reset, against the `O(nnz(A))` of the refactor path's assembly
/// (`kkt::assemble_active_set_kkt`). On gh#1061's SQP step QP (`m = 13 998`,
/// `nnz(A) = 138 654`) that is ~2e9 comparisons each time the base factor is
/// rebuilt, and with an exact Hessian every drop rebuilds it: the reporter
/// measured 2.2–2.4 s per Schur-path refactorization against 0.57 s on the
/// refactor path, flat across every QP. A counting sort is stable, so the
/// assembled triplet — and therefore the factorization — is unchanged.
fn a_row_index(qp: &QpProblem) -> (Vec<usize>, Vec<usize>) {
    let irows = qp.a.irows();
    let mut ptr = vec![0usize; qp.m + 1];
    for &r in irows {
        ptr[r as usize] += 1;
    }
    for i in 0..qp.m {
        ptr[i + 1] += ptr[i];
    }
    let mut next = ptr.clone();
    let mut entries = vec![0usize; irows.len()];
    for (k, &r) in irows.iter().enumerate() {
        let i = (r - 1) as usize;
        entries[next[i]] = k;
        next[i] += 1;
    }
    (ptr, entries)
}

/// Relative pivot below which the Schur block is treated as singular.
///
/// An exact-zero test let a *numerically* singular block through (gh#974). On
/// the convex `SHARE1B` QP, dropping one row left a zero-curvature direction;
/// the refactor path would have met that with inertia control, but the update
/// layer solved `S` with a smallest pivot of `6.3e-16` against `‖S‖max = 208`
/// and returned `‖p‖∞ = 6e19`. The step that followed left rows violated by
/// 8.6e4, and the solve ended `Unbounded` from there. Over the healthy
/// iterations of the same solve the smallest pivot ratio was `3.3e-9`, so this
/// sits four orders from either side. The error it returns says "singular",
/// which is what makes it recoverable: the loop discards the update layer and
/// refactors under inertia control.
const SCHUR_PIVOT_REL: Number = 1e-13;

/// Relative eigenvalue magnitude of `G = C·S` below which
/// [`SchurState::updated_neg_evals`] declines to count signs (gh#1206 P1).
///
/// An eigenvalue that small makes `K_W` numerically singular, and its sign is
/// round-off. Declining costs one refactorization under inertia control —
/// exactly what every drop paid before P1 — so the floor errs high: three
/// orders above [`SCHUR_PIVOT_REL`], and still below the `3.3e-9` smallest
/// healthy pivot ratio measured on gh#974's solve.
const SCHUR_INERTIA_REL: Number = 1e-10;

/// Relative asymmetry of `G = C·S` (symmetric in exact arithmetic) above
/// which the block is not trusted for an inertia count (gh#1206 P1).
const SCHUR_SYMMETRY_REL: Number = 1e-8;

/// Eigenvalues of the dense symmetric `s × s` matrix `a` (row-major), by
/// cyclic Jacobi rotations. `None` if the sweeps do not converge or a
/// non-finite value appears. For the Schur block (`s` at most
/// `max_schur_updates_before_refactor`, 50 by default) this is microseconds
/// against a back-solve.
fn symmetric_eigenvalues(mut a: Vec<Number>, s: usize) -> Option<Vec<Number>> {
    const MAX_SWEEPS: usize = 100;
    let frob: Number = a.iter().map(|v| v * v).sum::<Number>().sqrt();
    if !frob.is_finite() {
        return None;
    }
    for _ in 0..MAX_SWEEPS {
        let mut off = 0.0;
        for i in 0..s {
            for j in 0..i {
                off += a[i * s + j] * a[i * s + j];
            }
        }
        if off.sqrt() <= Number::EPSILON * frob {
            return Some((0..s).map(|i| a[i * s + i]).collect());
        }
        for p in 0..s {
            for q in (p + 1)..s {
                let apq = a[p * s + q];
                if apq == 0.0 {
                    continue;
                }
                let (app, aqq) = (a[p * s + p], a[q * s + q]);
                let theta = (aqq - app) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let sn = t * c;
                for k in 0..s {
                    let (akp, akq) = (a[k * s + p], a[k * s + q]);
                    a[k * s + p] = c * akp - sn * akq;
                    a[k * s + q] = sn * akp + c * akq;
                }
                for k in 0..s {
                    let (apk, aqk) = (a[p * s + k], a[q * s + k]);
                    a[p * s + k] = c * apk - sn * aqk;
                    a[q * s + k] = sn * apk + c * aqk;
                }
            }
        }
        if a.iter().any(|v| !v.is_finite()) {
            return None;
        }
    }
    None
}

/// In-place Gauss elimination with partial pivoting for a small
/// dense matrix `s` of size `dim × dim` (row-major). Returns
/// `S⁻¹ b`. For the Schur block (`dim ≤ max_schur_updates`, ≤ a
/// few hundred) this is fast enough.
fn small_dense_lu_solve(
    s_in: &[Number],
    dim: usize,
    b_in: &[Number],
) -> Result<Vec<Number>, QpError> {
    let mut a = s_in.to_vec();
    let mut b = b_in.to_vec();
    let smax = a.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    // Gaussian elimination with partial pivoting.
    for k in 0..dim {
        // Find pivot.
        let mut piv = k;
        let mut piv_mag = a[k * dim + k].abs();
        for i in (k + 1)..dim {
            let v = a[i * dim + k].abs();
            if v > piv_mag {
                piv_mag = v;
                piv = i;
            }
        }
        if piv_mag <= SCHUR_PIVOT_REL * smax.max(1.0) {
            return Err(QpError::LinearSolverFailure(format!(
                "Schur block is singular at column {k}"
            )));
        }
        if piv != k {
            for j in 0..dim {
                a.swap(k * dim + j, piv * dim + j);
            }
            b.swap(k, piv);
        }
        // Eliminate below.
        let pivot = a[k * dim + k];
        for i in (k + 1)..dim {
            let m = a[i * dim + k] / pivot;
            for j in k..dim {
                a[i * dim + j] -= m * a[k * dim + j];
            }
            b[i] -= m * b[k];
        }
    }
    // Back-substitute.
    let mut x = vec![0.0; dim];
    for k in (0..dim).rev() {
        let mut s = b[k];
        for j in (k + 1)..dim {
            s -= a[k * dim + j] * x[j];
        }
        x[k] = s / a[k * dim + k];
    }
    Ok(x)
}

/// Whether `a` and `b` are the same matrix entry for entry, values compared
/// bitwise (gh#1360), so a factor of one is a factor of the other.
fn same_triplet(a: &KktTriplet, b: &KktTriplet) -> bool {
    a.dim == b.dim
        && a.irn == b.irn
        && a.jcn == b.jcn
        && a.vals.len() == b.vals.len()
        && a.vals
            .iter()
            .zip(&b.vals)
            .all(|(x, y)| x.to_bits() == y.to_bits())
}
