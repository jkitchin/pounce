//! Linear-solver wrapper used by the QP solver.
//!
//! Owns a `Box<dyn SparseSymLinearSolverInterface>` and exposes a
//! single high-level entry point — `factorize_and_solve` — that
//! drives the backend through its four-step lifecycle (initialize
//! structure → fill values → factor → back-substitute) in one call.
//!
//! ## §4.7 iterative refinement
//!
//! Refinement is *implicit* in this layer: it runs inside the
//! backend's `multi_solve` whenever the backend's `refine` flag is
//! set, which is the default for both pounce-feral and pounce-hsl
//! (MA57). The qp-side code does not need to drive refinement
//! explicitly — every solve we issue is already refined to
//! near-machine-precision provided the factor is non-singular.
//! Reference: Wilkinson 1965 §3.5; Higham 2002 §12 — refinement
//! is the standard practice for sparse-direct symmetric saddle-
//! point solves and is what FERAL implements via
//! `solver.solve_refined`.
//!
//! ## §4.2 Schur-complement update path
//!
//! The Schur-complement update path will extend this module with
//! a cached-factor `resolve` entry point and a state machine
//! tracking which working-set increment is currently absorbed in
//! the Schur complement vs in the base factor. Phase 5a ships the
//! one-shot factor-and-solve at every iteration; Schur updates
//! are a follow-up performance commit (Phase 5a.1).

use crate::error::QpError;
use crate::kkt::KktTriplet;
use pounce_common::timing::{LinearSystemPhase, time_linear_system};
use pounce_common::{Index, Number};
use pounce_linsol::status::ESymSolverStatus;
use pounce_linsol::{EMatrixFormat, SparseSymLinearSolverInterface};
use std::time::{Duration, Instant};

/// A boxed linear-solver backend (FERAL by default; MA57 when the
/// caller wires the `ma57` feature in pounce-hsl).
///
/// Maintains the last (irn, jcn) so that [`Self::resolve`] can
/// back-substitute against the cached factor without supplying
/// the structure arrays again. This is the wrapper-layer
/// infrastructure on which the §4.2 Schur-complement update path
/// builds.
pub struct LinearSolver {
    backend: Box<dyn SparseSymLinearSolverInterface>,
    cached_irn: Option<Vec<Index>>,
    cached_jcn: Option<Vec<Index>>,
    cached_dim: usize,
    /// The `(dim, irn, jcn)` last handed to the backend's
    /// `initialize_structure` successfully (gh#1345 P3). A factorization on
    /// the same pattern skips the call: the backend already holds that
    /// structure, and FERAL rebuilds its triplet → CSC map on every call
    /// whether the pattern changed or not. Cleared on a failed call.
    structure: Option<(usize, Vec<Index>, Vec<Index>)>,
    /// How many `initialize_structure` calls were skipped; see
    /// [`Self::structure_reuses`].
    structure_reuses: u64,
    factored: bool,
    /// Linear-independence rank tests run against this solver; see
    /// [`Self::rank_guard_calls`].
    rank_guard_calls: u32,
    /// Where this solver's time went; see [`Self::time_split`].
    times: LinsolTimes,
    /// Whether the most recent factorization failed as `Singular` (a zero
    /// pivot), as opposed to a wrong inertia count or anything else; see
    /// [`Self::last_factor_singular`].
    last_singular: bool,
    /// [`crate::QpOptions::stabilized_columns`] of the solve in progress.
    stabilized: Option<(usize, usize)>,
    /// How the cached factor was condensed, when it was (gh#1344).
    condensed: Option<Condensation>,
}

/// An exact elimination of stabilized residual columns from a KKT before it
/// reaches the backend (gh#1344).
///
/// A column `j` qualifies when it stores a positive diagonal `d` and couples
/// to at most one other row/column `k` (by the sum `a` of its stored
/// entries there), `k` not itself in the stabilized range. Block-eliminating
/// it — a positive pivot — leaves `K_kk − a²/d` on the neighbour and
/// changes neither the solution of the remaining rows nor the number of
/// negative eigenvalues. For a stabilized subproblem `d = 1/σ` and `a = −1`
/// on the residual's own general-row slot, so an active slot carries the
/// `−σ` of `[H Jᵀ; J −σI]`; a slot that is not in the KKT leaves `r_j`
/// decoupled, solved by `d` alone.
#[derive(Debug, Clone)]
struct Condensation {
    /// Full KKT dimension.
    dim: usize,
    /// Full index → reduced index, `usize::MAX` for an eliminated one.
    map: Vec<usize>,
    /// `(j, neighbour k, coupling a, pivot d)` per eliminated column.
    elim: Vec<(usize, Option<usize>, Number, Number)>,
}

impl Condensation {
    /// The condensation of `kkt` for the 0-based stabilized range `(s, e)`,
    /// with the reduced triplet; `None` when no column qualifies.
    fn plan(kkt: &KktTriplet, (s, e): (usize, usize)) -> Option<(Self, KktTriplet)> {
        let dim = kkt.dim;
        let e = e.min(dim);
        if s >= e {
            return None;
        }
        let in_range = |x: usize| x >= s && x < e;
        let w = e - s;
        let mut diag = vec![0.0; w];
        let mut has_diag = vec![false; w];
        let mut nb: Vec<Option<usize>> = vec![None; w];
        let mut coup = vec![0.0; w];
        let mut bad = vec![false; w];
        for t in 0..kkt.irn.len() {
            let (i, j) = ((kkt.irn[t] - 1) as usize, (kkt.jcn[t] - 1) as usize);
            let v = kkt.vals[t];
            if i == j {
                if in_range(i) {
                    diag[i - s] += v;
                    has_diag[i - s] = true;
                }
                continue;
            }
            for (x, other) in [(i, j), (j, i)] {
                if !in_range(x) {
                    continue;
                }
                let c = x - s;
                if in_range(other) {
                    bad[c] = true;
                    continue;
                }
                match nb[c] {
                    None => {
                        nb[c] = Some(other);
                        coup[c] = v;
                    }
                    Some(o) if o == other => coup[c] += v,
                    Some(_) => bad[c] = true,
                }
            }
        }
        let mut map = vec![0usize; dim];
        let mut elim = Vec::new();
        let mut next = 0;
        for (x, slot) in map.iter_mut().enumerate() {
            if in_range(x) {
                let c = x - s;
                let d = diag[c];
                if has_diag[c] && !bad[c] && d.is_finite() && d > 0.0 {
                    *slot = usize::MAX;
                    elim.push((x, nb[c], coup[c], d));
                    continue;
                }
            }
            *slot = next;
            next += 1;
        }
        if elim.is_empty() {
            return None;
        }
        let mut irn = Vec::with_capacity(kkt.irn.len());
        let mut jcn = Vec::with_capacity(kkt.irn.len());
        let mut vals = Vec::with_capacity(kkt.irn.len());
        for t in 0..kkt.irn.len() {
            let (i, j) = (
                map[(kkt.irn[t] - 1) as usize],
                map[(kkt.jcn[t] - 1) as usize],
            );
            if i == usize::MAX || j == usize::MAX {
                continue;
            }
            irn.push((i + 1) as Index);
            jcn.push((j + 1) as Index);
            vals.push(kkt.vals[t]);
        }
        for &(_, k, a, d) in &elim {
            if let Some(k) = k {
                let k1 = (map[k] + 1) as Index;
                irn.push(k1);
                jcn.push(k1);
                vals.push(-a * a / d);
            }
        }
        let reduced = KktTriplet {
            dim: next,
            irn,
            jcn,
            vals,
        };
        Some((Self { dim, map, elim }, reduced))
    }

    /// The reduced right-hand side of the full `rhs`.
    fn reduce(&self, rhs: &[Number]) -> Vec<Number> {
        let mut out = vec![0.0; self.dim - self.elim.len()];
        for (x, &r) in self.map.iter().enumerate() {
            if r != usize::MAX {
                out[r] = rhs[x];
            }
        }
        for &(j, k, a, d) in &self.elim {
            if let Some(k) = k {
                out[self.map[k]] -= a / d * rhs[j];
            }
        }
        out
    }

    /// Write the full solution into `rhs` (which still holds the full
    /// right-hand side) from the reduced solution `sol`.
    fn expand(&self, sol: &[Number], rhs: &mut [Number]) {
        for &(j, k, a, d) in &self.elim {
            let coupled = k.map_or(0.0, |k| a * sol[self.map[k]]);
            rhs[j] = (rhs[j] - coupled) / d;
        }
        for (x, &r) in self.map.iter().enumerate() {
            if r != usize::MAX {
                rhs[x] = sol[r];
            }
        }
    }
}

/// Cumulative wall time a [`LinearSolver`] spent in each kind of linear
/// algebra, and how many back-solves it ran (gh#1061).
///
/// A step QP's debug line reports its wall time; this splits it. A caller
/// takes [`LinearSolver::time_split`] before and after a solve and
/// [`Self::since`] the difference. What none of the buckets hold — assembling
/// the KKT, the ratio test, the drop test, the SMW correction's dense
/// arithmetic — is the solve's wall time minus their sum.
#[derive(Debug, Clone, Copy, Default)]
pub struct LinsolTimes {
    /// Symbolic analysis plus numeric factorization, including every
    /// inertia-control retry.
    pub factor: Duration,
    /// Number of factorizations, inertia-control retries included.
    pub n_factor: u64,
    /// Back-solves against a cached factor: the Schur path's per-iteration
    /// solve, its refinement passes, and the two per rank-2 update.
    pub resolve: Duration,
    /// Number of those back-solves.
    pub n_resolve: u64,
    /// The linear-independence guard, sparse probe or dense fallback.
    pub rank_test: Duration,
}

impl LinsolTimes {
    /// `self − earlier`, bucket by bucket.
    pub fn since(&self, earlier: &LinsolTimes) -> LinsolTimes {
        LinsolTimes {
            factor: self.factor.saturating_sub(earlier.factor),
            n_factor: self.n_factor.saturating_sub(earlier.n_factor),
            resolve: self.resolve.saturating_sub(earlier.resolve),
            n_resolve: self.n_resolve.saturating_sub(earlier.n_resolve),
            rank_test: self.rank_test.saturating_sub(earlier.rank_test),
        }
    }
}

impl LinearSolver {
    pub fn new(mut backend: Box<dyn SparseSymLinearSolverInterface>) -> Self {
        // gh#1076: the active-set loop factors rank-deficient working sets
        // on purpose and repairs them itself, so a zero pivot is expected
        // here, not a verdict to confirm. The IPM-side re-check of one read
        // under a reused MC64 scaling moved 63 of 138 Maros-Meszaros
        // problems under `solver_selection=qp-active-set` and lost
        // QFORPLAN, QFFFFF80, QSCSD8 and QSCTAP2.
        backend.set_reused_scaling_zero_pivot_recheck(false);
        Self {
            backend,
            cached_irn: None,
            cached_jcn: None,
            cached_dim: 0,
            structure: None,
            structure_reuses: 0,
            factored: false,
            rank_guard_calls: 0,
            times: LinsolTimes::default(),
            last_singular: false,
            stabilized: None,
            condensed: None,
        }
    }

    /// Set [`crate::QpOptions::stabilized_columns`] for the solves that
    /// follow; the QP entry points call it with their options' value.
    pub fn set_stabilized_columns(&mut self, cols: Option<(usize, usize)>) {
        self.stabilized = cols;
    }

    /// How many columns the most recent successful factorization eliminated
    /// before the backend saw it (gh#1344); `0` when it was not condensed.
    pub fn condensed_columns(&self) -> usize {
        self.condensed.as_ref().map_or(0, |c| c.elim.len())
    }

    /// The stabilized residual columns of the solve in progress — the
    /// columns the inertia ladder must not shift (gh#1344).
    pub fn stabilized_columns(&self) -> Option<(usize, usize)> {
        self.stabilized
    }

    /// Factor a fresh KKT and back-substitute against a single RHS.
    /// The solution overwrites `rhs` in place.
    ///
    /// `expected_neg_evals` is the expected count of negative
    /// eigenvalues. For the equality-only KKT `[H Aᵀ; A 0]` with
    /// full-rank `A` and reduced Hessian PD on `null(A)`, this is
    /// exactly `m` (Gould-Hribar-Nocedal 2001 §3.2). Passing
    /// `None` skips the inertia check.
    pub fn factorize_and_solve(
        &mut self,
        kkt: &KktTriplet,
        rhs: &mut [Number],
        expected_neg_evals: Option<i32>,
    ) -> Result<(), QpError> {
        let format = self.backend.matrix_format();
        if format != EMatrixFormat::TripletFormat {
            return Err(QpError::LinearSolverFailure(format!(
                "backend requires {format:?} but pounce-qp emits TripletFormat"
            )));
        }
        if rhs.len() != kkt.dim {
            return Err(QpError::DimensionMismatch(format!(
                "RHS length {} but KKT dim is {}",
                rhs.len(),
                kkt.dim
            )));
        }

        // A factor in progress invalidates the cache before any
        // backend operation, so a partial failure leaves us in a
        // consistent "no cache" state.
        self.factored = false;
        self.last_singular = false;
        self.condensed = None;
        let started = Instant::now();
        let plan = self
            .stabilized
            .and_then(|cols| Condensation::plan(kkt, cols));
        let res = match plan {
            // Factor the condensed system; the eliminated pivots are positive,
            // so the expected negative-eigenvalue count is the same.
            Some((cond, reduced)) => {
                let mut r = cond.reduce(rhs);
                let res = self.factorize_and_solve_inner(&reduced, &mut r, expected_neg_evals);
                if res.is_ok() {
                    cond.expand(&r, rhs);
                    self.cached_dim = kkt.dim;
                    self.condensed = Some(cond);
                }
                res
            }
            None => self.factorize_and_solve_inner(kkt, rhs, expected_neg_evals),
        };
        self.times.factor += started.elapsed();
        self.times.n_factor += 1;
        res
    }

    fn factorize_and_solve_inner(
        &mut self,
        kkt: &KktTriplet,
        rhs: &mut [Number],
        expected_neg_evals: Option<i32>,
    ) -> Result<(), QpError> {
        let dim = kkt.dim as Index;
        let nnz = kkt.irn.len() as Index;

        // Charged to the convex path's timing sink when one is open (gh
        // #767); a no-op otherwise. Without this the active-set engine's
        // three `LinearSystem*` rows read 0.000s beside a `ConvexSolve` row
        // carrying the whole solve — the same "0% everywhere" report the
        // issue is about, one engine down.
        //
        // gh#1345 P3: an unchanged pattern skips the call. The backend keeps
        // the structure between factorizations (that is what the IPM relies
        // on), and a FERAL `initialize_structure` discards its triplet → CSC
        // map, which the next factorization then rebuilds from scratch. The
        // Schur path's pattern-stable K_max ([`crate::schur`]) refactors on
        // one pattern over and over. The values are always refilled below.
        let same_structure = self
            .structure
            .as_ref()
            .is_some_and(|(d, i, j)| *d == kkt.dim && i[..] == kkt.irn[..] && j[..] == kkt.jcn[..]);
        if same_structure {
            self.structure_reuses += 1;
        } else {
            self.structure = None;
            let st = time_linear_system(LinearSystemPhase::SymbolicFactorization, || {
                self.backend
                    .initialize_structure(dim, nnz, &kkt.irn, &kkt.jcn)
            });
            if st != ESymSolverStatus::Success {
                return Err(QpError::LinearSolverFailure(format!(
                    "initialize_structure → {st:?}"
                )));
            }
            self.structure = Some((kkt.dim, kkt.irn.clone(), kkt.jcn.clone()));
        }

        // Fill values in the order the backend laid out internally
        // (which matches the (irn, jcn) order we just supplied).
        self.backend.values_array_mut().copy_from_slice(&kkt.vals);

        let (check, expected) = match expected_neg_evals {
            Some(e) => (true, e),
            None => (false, 0),
        };

        let st = time_linear_system(LinearSystemPhase::Factorization, || {
            self.backend.multi_solve(
                true, // new_matrix
                &kkt.irn, &kkt.jcn, 1, rhs, check, expected,
            )
        });
        match st {
            ESymSolverStatus::Success => {
                self.cached_irn = Some(kkt.irn.clone());
                self.cached_jcn = Some(kkt.jcn.clone());
                self.cached_dim = kkt.dim;
                self.factored = true;
                Ok(())
            }
            ESymSolverStatus::Singular => {
                self.last_singular = true;
                Err(QpError::LinearSolverFailure(
                    "KKT matrix is singular (LICQ violation or rank-deficient Jacobian)".into(),
                ))
            }
            ESymSolverStatus::WrongInertia => Err(QpError::LinearSolverFailure(format!(
                "KKT inertia mismatch: expected {} negative eigenvalues, got {}",
                expected,
                self.backend.number_of_neg_evals()
            ))),
            ESymSolverStatus::CallAgain => Err(QpError::LinearSolverFailure(
                "backend requested re-call; not yet supported in pounce-qp".into(),
            )),
            ESymSolverStatus::FatalError => Err(QpError::LinearSolverFailure(
                "backend reported fatal error".into(),
            )),
        }
    }

    /// Back-substitute against the cached factor from the last
    /// successful [`Self::factorize_and_solve`]. Errors if no factor
    /// has succeeded since construction. The structure must not
    /// have changed since the last factor — the caller is
    /// responsible for invariance; this is the building block on
    /// which §4.2 Schur-complement updates layer.
    pub fn resolve(&mut self, rhs: &mut [Number]) -> Result<(), QpError> {
        if !self.factored {
            return Err(QpError::LinearSolverFailure(
                "resolve called before a successful factorize_and_solve".into(),
            ));
        }
        if rhs.len() != self.cached_dim {
            return Err(QpError::DimensionMismatch(format!(
                "resolve RHS length {} but cached factor has dim {}",
                rhs.len(),
                self.cached_dim
            )));
        }
        let irn = self.cached_irn.as_ref().expect("factored ⇒ cache present");
        let jcn = self.cached_jcn.as_ref().expect("factored ⇒ cache present");
        let started = Instant::now();
        let mut reduced = self.condensed.as_ref().map(|c| c.reduce(rhs));
        let st = time_linear_system(LinearSystemPhase::BackSolve, || {
            self.backend.multi_solve(
                false, // new_matrix=false ⇒ reuse cached factor
                irn,
                jcn,
                1,
                reduced.as_deref_mut().unwrap_or(rhs),
                false,
                0,
            )
        });
        if let (Some(c), Some(r)) = (self.condensed.as_ref(), reduced.as_ref())
            && st == ESymSolverStatus::Success
        {
            c.expand(r, rhs);
        }
        self.times.resolve += started.elapsed();
        self.times.n_resolve += 1;
        match st {
            ESymSolverStatus::Success => Ok(()),
            other => Err(QpError::LinearSolverFailure(format!(
                "resolve backend status: {other:?}"
            ))),
        }
    }

    /// Number of negative eigenvalues found in the most recent
    /// factorization. Useful for the §4.5 inertia-control path.
    /// Returns `None` if the backend does not provide inertia.
    pub fn number_of_neg_evals(&self) -> Option<i32> {
        if self.backend.provides_inertia() {
            Some(self.backend.number_of_neg_evals())
        } else {
            None
        }
    }

    /// Whether the most recent [`Self::factorize_and_solve`] failed because
    /// the backend found a zero pivot (`Singular`), rather than a wrong
    /// inertia count. The §4.5 ladders read it to tell a singularity no
    /// `H`-block shift removes — a rank-deficient constraint block — from
    /// an indefinite reduced Hessian (gh#1206 B6).
    pub fn last_factor_singular(&self) -> bool {
        self.last_singular
    }

    /// How many factorizations reused the backend's structure instead of
    /// calling `initialize_structure` again (gh#1345 P3). Cumulative.
    pub fn structure_reuses(&self) -> u64 {
        self.structure_reuses
    }

    /// Switch the backend's re-check of a zero pivot read under a reused
    /// scaling on or off for the factorizations that follow. [`Self::new`]
    /// turns it off (gh#1076); the Schur path's pattern-stable K_max turns it
    /// back on around its own factorization (gh#1345 review).
    pub(crate) fn set_reused_scaling_zero_pivot_recheck(&mut self, on: bool) {
        self.backend.set_reused_scaling_zero_pivot_recheck(on);
    }

    /// `nnz(L)` of the last successful factorization, if the backend
    /// reports it. See `SparseSymLinearSolverInterface::factor_nnz`.
    pub(crate) fn factor_nnz(&self) -> Option<usize> {
        self.backend.factor_nnz()
    }

    /// Whether [`Self::factor_nnz`] reports anything on this backend.
    pub(crate) fn reports_factor_nnz(&self) -> bool {
        self.backend.reports_factor_nnz()
    }

    /// Whether a cached factor is currently available.
    pub fn has_cached_factor(&self) -> bool {
        self.factored
    }

    /// The gh#1206 B6 rank-deficiency probe: does `kkt`, which has just
    /// failed `Singular` both unshifted and at the first `H`-block shift,
    /// factor once its live constraint rows carry `−opts.dual_shift_probe`
    /// on the diagonal ([`KktTriplet::add_dual_shift`])? `true` means the
    /// singularity is a dependent set of constraint rows, which no `H`-block
    /// shift repairs — see [`crate::QpOptions::dual_shift_probe`].
    ///
    /// Costs one factorization. The regularized factor is discarded, never
    /// handed out: afterwards there is no cached factor, exactly as after
    /// the failed attempts that led here, so nothing can back-solve against
    /// a matrix other than the one its caller assembled.
    pub(crate) fn probe_rank_deficiency(
        &mut self,
        kkt: &KktTriplet,
        n_h_rows: usize,
        expected_neg: i32,
        opts: &crate::options::QpOptions,
    ) -> Result<bool, QpError> {
        if opts.dual_shift_probe.is_nan()
            || opts.dual_shift_probe <= 0.0
            || kkt.dim < opts.dual_shift_probe_min_dim
        {
            return Ok(false);
        }
        let mut probe = kkt.clone();
        if probe.add_dual_shift(n_h_rows, opts.dual_shift_probe) == 0 {
            return Ok(false);
        }
        let mut rhs = vec![0.0; probe.dim];
        let out = match self.factorize_and_solve(&probe, &mut rhs, Some(expected_neg)) {
            Ok(()) => Ok(true),
            Err(QpError::DeadlineExpired) => Err(QpError::DeadlineExpired),
            Err(_) => Ok(false),
        };
        self.factored = false;
        out
    }

    /// How many rank tests the linear-independence guard has run against
    /// this solver since it was built, sparse or dense (or skipped as over
    /// budget). One guard pass runs a second test when its first answer
    /// dropped a permanent row (gh#974), so this can exceed the passes.
    /// Cumulative, never reset: a QP that spends its time pruning dependent
    /// rows is otherwise indistinguishable from one that spends it pivoting
    /// (gh#1061).
    pub fn rank_guard_calls(&self) -> u32 {
        self.rank_guard_calls
    }

    pub(crate) fn note_rank_guard_call(&mut self) {
        self.rank_guard_calls = self.rank_guard_calls.saturating_add(1);
    }

    /// Cumulative time spent factoring, back-solving and rank-testing since
    /// this solver was built; never reset (gh#1061). See [`LinsolTimes`].
    pub fn time_split(&self) -> LinsolTimes {
        self.times
    }

    pub(crate) fn note_rank_test_time(&mut self, d: Duration) {
        self.times.rank_test += d;
    }

    /// Whether [`Self::determine_dependent_rows`] is available. Always
    /// `true`: a backend without a rank-reveal of its own (MA57) borrows
    /// FERAL's sparse probe, so the QP's linear-independence guard never
    /// depends on `linear_solver` (gh#1061).
    pub fn provides_degeneracy_detection(&self) -> bool {
        true
    }

    /// Rank-reveal the dependent rows of the constraint Jacobian `J`
    /// (1-based triplet, `n_rows × n_cols`); fills `c_deps` with the
    /// 0-based indices of a maximal set of redundant rows. The backend
    /// factors a throwaway system internal to itself, leaving this
    /// wrapper's cached KKT factor untouched.
    ///
    /// A backend that does not rank-reveal (MA57 keeps the trait default)
    /// is answered by FERAL's sparse LU probe instead. Before gh#1061 the
    /// caller fell back to dense modified Gram-Schmidt for it — one length-`n`
    /// normal per active row, `O(k·n)` memory and `O(k²·n)` time — so picking
    /// MA57 for the interior point put that in every SQP QP: on an NLP with
    /// `n ≈ 15 000` and `≈ 10 800` equalities, gigabytes and `~10¹²` flops
    /// per pass. The probe factors a throwaway matrix, so which backend owns
    /// the KKT factor is irrelevant to it.
    ///
    /// Either way the FERAL probe runs under the solve's wall-clock deadline
    /// ([`pounce_feral::rank_probe_deadline`]) and its own fill and work caps,
    /// and past any of them reports "could not determine" (gh#1206 B5).
    /// Unbudgeted, one call on a 1.8·10⁵-dimension augmented system ran for
    /// more than 2 400 s of CPU and 11.6 GB, past the IPM→SQP handover's
    /// deadline, which this solver otherwise checks only between its steps.
    pub fn determine_dependent_rows(
        &mut self,
        n_rows: Index,
        n_cols: Index,
        irn: &[Index],
        jcn: &[Index],
        vals: &[Number],
        c_deps: &mut Vec<Index>,
    ) -> ESymSolverStatus {
        let _deadline = pounce_feral::rank_probe_deadline(crate::deadline::wall_deadline());
        if self.backend.provides_degeneracy_detection() {
            self.backend
                .determine_dependent_rows(n_rows, n_cols, irn, jcn, vals, c_deps)
        } else {
            pounce_feral::determine_dependent_rows(n_rows, n_cols, irn, jcn, vals, c_deps)
        }
    }
}

#[cfg(test)]
mod recheck_scope_tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU8, Ordering};

    use pounce_common::{Index, Number};
    use pounce_linsol::{EMatrixFormat, ESymSolverStatus, SparseSymLinearSolverInterface};

    use super::LinearSolver;

    /// Records the last value the wrapper set: 0 never set, 1 off, 2 on.
    struct Recorder(Arc<AtomicU8>);

    impl SparseSymLinearSolverInterface for Recorder {
        fn initialize_structure(
            &mut self,
            _dim: Index,
            _nonzeros: Index,
            _ia: &[Index],
            _ja: &[Index],
        ) -> ESymSolverStatus {
            ESymSolverStatus::Success
        }
        fn values_array_mut(&mut self) -> &mut [Number] {
            &mut []
        }
        fn multi_solve(
            &mut self,
            _new_matrix: bool,
            _ia: &[Index],
            _ja: &[Index],
            _nrhs: Index,
            _rhs_vals: &mut [Number],
            _check_neg_evals: bool,
            _number_of_neg_evals: Index,
        ) -> ESymSolverStatus {
            ESymSolverStatus::Success
        }
        fn number_of_neg_evals(&self) -> Index {
            0
        }
        fn increase_quality(&mut self) -> bool {
            false
        }
        fn provides_inertia(&self) -> bool {
            true
        }
        fn matrix_format(&self) -> EMatrixFormat {
            EMatrixFormat::TripletFormat
        }
        fn set_reused_scaling_zero_pivot_recheck(&mut self, on: bool) {
            self.0.store(if on { 2 } else { 1 }, Ordering::Relaxed);
        }
    }

    /// gh#1076: the IPM's re-check of a zero pivot read under a reused MC64
    /// scaling is off for the active-set QP, which expects zero pivots and
    /// repairs them itself. Left on, it moved 63 of 138 Maros-Meszaros
    /// problems and lost four.
    #[test]
    fn the_active_set_wrapper_turns_the_reused_scaling_recheck_off() {
        let seen = Arc::new(AtomicU8::new(0));
        let _ls = LinearSolver::new(Box::new(Recorder(Arc::clone(&seen))));
        assert_eq!(seen.load(Ordering::Relaxed), 1);
    }
}
