//! The [`QpSolver`] trait and its concrete implementation
//! [`ParametricActiveSetSolver`].
//!
//! Phase 5a commit 2 ships the cold-start equality-only path: KKT
//! assembly via [`crate::kkt`] + one factor-and-solve through a
//! caller-provided linear-solver backend. Working-set machinery,
//! Schur-complement updates, EXPAND anti-cycling, l1-elastic
//! phase-1, and the parametric homotopy land in subsequent commits.

use std::time::Instant;

use crate::error::{QpError, QpStatus};
use crate::factor::LinearSolver;
use crate::kkt::{
    KktTriplet, a_times_x, assemble_active_set_kkt, assemble_box_with_active,
    assemble_equality_plus_bounds, assemble_soft_active_set_kkt, h_times_x,
    is_all_equality_constraints, is_pure_box, is_pure_equality_no_bounds, rhs_equality_only,
};
use crate::negcurv::SecondOrder;
use crate::options::{AntiCyclingChoice, QpOptions};
use crate::problem::{
    HessianInertia, ParametricSource, QpProblem, QpReduction, QpSolution, QpSolverDiagnostics,
    QpStats, QpWarmStart, SecondOrderVerdict,
};
use crate::working_set::{BoundStatus, ConsStatus, WorkingSet};
use pounce_common::types::{NLP_LOWER_BOUND_INF, NLP_UPPER_BOUND_INF};
use pounce_common::{Index, Number};
use pounce_linalg::triplet::{GenTMatrix, GenTMatrixSpace, SymTMatrix, SymTMatrixSpace};
use pounce_linsol::SparseSymLinearSolverInterface;
use pounce_linsol::status::ESymSolverStatus;

/// Re-pin rounds [`ParametricActiveSetSolver::repair_pinned_hint`] will spend
/// on an infeasible warm-start primal before giving up on it. Each round adds
/// the rows the current pinned point violates and re-factors, so the cost of a
/// failed repair is bounded by this many pinned-KKT factorizations. One round
/// suffices for the parametric case the repair targets (a hint whose active
/// set has drifted by a few entries); the extra rounds cover a re-pin that
/// exposes a second row behind the first.
const PIN_REPAIR_MAX_ROUNDS: usize = 3;

/// Re-pin rounds for the drift repair in
/// `ParametricActiveSetSolver::repin_and_resolve` (gh#974). EXPAND lets
/// inactive rows drift by up to its τ, so a converged phase-2 can end with
/// many entries a hair past their bounds; each projection that pins some of
/// them nudges the rest. On `lp_degen2` the count went 16 → 10 → 1 over three
/// rounds, one short of [`PIN_REPAIR_MAX_ROUNDS`]. Each round is one pinned
/// factorization, against the elastic phase-1 the failure falls back to.
const DRIFT_REPAIR_MAX_ROUNDS: usize = 8;

/// Violated rows [`ParametricActiveSetSolver::repair_pinned_hint`] will always
/// try to re-pin, however small the hint's active set. Beyond this floor the
/// budget scales with the active set (a quarter of it): a hint wrong in a few
/// entries is worth repairing, one wrong in a large fraction of its rows is
/// the badly-wrong hint that l1-elastic phase-1 exists for.
const PIN_REPAIR_MIN_ROWS: usize = 4;

/// QP subproblem solver.
///
/// Two entry points: [`solve`](Self::solve) for a single QP with an
/// optional warm-start seed, and [`solve_parametric`](Self::solve_parametric)
/// for the SQP outer-loop case where the new QP is a perturbation of
/// the previous one and the parametric homotopy of §4.2 can reuse
/// the cached factorization across consecutive QPs without
/// rebuilding it.
///
/// [`ParametricActiveSetSolver`] is POUNCE's own implementation. An
/// embedding build can supply another for the SQP's step QPs and for
/// crossover through `pounce-algorithm`'s `LinearSolverProvider::qp_solver`
/// (gh#1483). The methods with default bodies are for that caller: each
/// default is correct for a solver that treats every QP on its own.
///
/// # What an implementation must return
///
/// The caller takes a returned status as true of the QP it posed.
///
/// * [`QpStatus::Optimal`](crate::QpStatus::Optimal) means a KKT point to
///   [`QpOptions::feas_tol`] and [`QpOptions::opt_tol`], with
///   `Hx + g + Aᵀλ_g − λ_x = 0`: a row's multiplier is negative at its lower
///   bound and positive at its upper, and a variable's the reverse. On an
///   indefinite `H` it must also be a local minimum of the QP, not only a
///   first-order point: the SQP can stop at a saddle point otherwise, and
///   report it as solved.
/// * [`QpStatus::Infeasible`](crate::QpStatus::Infeasible) is a claim that no
///   point meets the bounds and rows, and [`QpSolution::x`] is then a point of
///   least violation. If that point does not reduce the violation much,
///   `active-set-sqp` ends and reports the *model* infeasible. A solver that
///   merely failed to find a feasible point returns `NumericalError`.
/// * [`QpStatus::Unbounded`](crate::QpStatus::Unbounded) comes with
///   [`QpSolution::unbounded_ray`], a feasible direction of descent without
///   end. The SQP tests the ray on the model before it reports it unbounded.
/// * [`QpSolution::working`] is the active set at that point. The next QP is
///   warm-started from it.
/// * Running out of [`QpOptions::time_limit`] or [`QpOptions::max_iter`] is a
///   status on an `Ok` solution, `TimeLimit` or `MaxIter`, not an error.
pub trait QpSolver {
    /// Solve a single QP. `ws == None` ⇒ cold start (phase-1
    /// elastic mode infers the initial working set when the
    /// machinery lands).
    fn solve(
        &mut self,
        qp: &QpProblem,
        ws: Option<&QpWarmStart>,
        opts: &QpOptions,
    ) -> Result<QpSolution, QpError>;

    /// Parametric solve: trace the homotopy from `(qp_prev,
    /// sol_prev)` to `qp_new`.
    ///
    /// The path interpolates `g` and the row bounds, and is traced when the
    /// two problems have the same shape and a bit-identical `H`. A pair
    /// that fails that — or a previous solve that did not reach
    /// [`QpStatus::Optimal`], or a path the tracer cannot complete — falls
    /// back to [`solve_with_working_set`](Self::solve_with_working_set) on
    /// `sol_prev`'s working set, and to a cold [`solve`](Self::solve) when
    /// that working set is unusable too. So handing over a previous solve
    /// that turns out ineligible costs nothing beyond the cold solve the
    /// caller would have done anyway.
    ///
    /// **`A` and `xl`/`xu` are not interpolated and not guarded on.** A pair
    /// differing in either is still traced, and the path then extrapolates
    /// about a point that is not on the previous problem's solution
    /// manifold. The result stays correct — the path is a predictor and the
    /// corrector re-solves — but the active-set prediction degrades, and how
    /// much is not predictable from the size of the change. Callers wanting
    /// the path to model what it is given should keep `A` and the variable
    /// bounds fixed and vary `g` and the row bounds, which is the parametric
    /// family this entry point is for. See gh #602.
    fn solve_parametric(
        &mut self,
        qp_prev: &QpProblem,
        sol_prev: &QpSolution,
        qp_new: &QpProblem,
        opts: &QpOptions,
    ) -> Result<QpSolution, QpError>;

    /// Warm-start variant that takes ONLY the working set from a
    /// previous solve (not a primal `x`). Useful when the caller
    /// — e.g., the SQP outer loop — has a previous QP's working
    /// set but no compatible primal, because the new QP's
    /// constraint RHS has shifted (each SQP linearization
    /// translates `bl ≤ Ax ≤ bu` by `-c(x_k)`).
    ///
    /// Internally: build the KKT for the active rows of
    /// `working` and solve for a primal that exactly satisfies
    /// those rows. Pass that primal plus the supplied working
    /// set as a regular `QpWarmStart` to
    /// [`Self::solve`].
    ///
    /// Returns the same `QpSolution` shape as
    /// [`Self::solve`].
    fn solve_with_working_set(
        &mut self,
        qp: &QpProblem,
        working: &crate::working_set::WorkingSet,
        opts: &QpOptions,
    ) -> Result<QpSolution, QpError>;

    /// [`Self::solve_with_working_set`], for a caller with another way to
    /// start this QP: `Ok(None)` says `working` is not worth starting from,
    /// and the caller then tries that other way. The default never declines.
    fn solve_with_working_set_if_feasible(
        &mut self,
        qp: &QpProblem,
        working: &crate::working_set::WorkingSet,
        opts: &QpOptions,
    ) -> Result<Option<QpSolution>, QpError> {
        self.solve_with_working_set(qp, working, opts).map(Some)
    }

    /// Whether this solver finds its own way into a large QP that comes with
    /// no usable working set.
    ///
    /// `false`, the default, suits an active-set method. The SQP then solves
    /// such a QP with POUNCE's convex interior point first and hands this
    /// solver the active set that identifies (gh#1061), which factors on
    /// POUNCE's own sparse backend. `true` turns that off: a cold QP comes to
    /// [`Self::solve`] with no warm start and a warm one to
    /// [`Self::solve_with_working_set`], and POUNCE factors nothing.
    fn handles_cold_start(&self) -> bool {
        false
    }

    /// The QPs that follow, until [`Self::end_presolved`], are reductions of
    /// the one the caller holds (the SQP's `sqp_qp_presolve`), related to it
    /// by `reduction`. Returns whether this solver will take them; on `false`
    /// the caller poses the unreduced QP instead.
    ///
    /// A solver that keeps something per variable or row of the model, such
    /// as a block label, maps it to the reduced QP here. The default takes
    /// every reduction.
    fn begin_presolved(&mut self, _reduction: &QpReduction<'_>) -> bool {
        true
    }

    /// The reduction [`Self::begin_presolved`] accepted no longer applies.
    /// Not called after one it declined.
    fn end_presolved(&mut self) {}

    /// The QPs that follow are built from other matrices, by another part of
    /// the caller. Drop anything recognized by the address of a matrix: a new
    /// matrix can have the address of a freed one.
    ///
    /// Called between crossover's step-3 QP and the SQP that follows it. The
    /// SQP builds new matrices at every iteration without saying so, so a
    /// solver that keeps something from one QP to the next should compare
    /// patterns or values, not addresses.
    fn forget_matrices(&mut self) {}

    /// Counters for the caller's log, across every solve since this solver
    /// was built. The default reports none.
    fn diagnostics(&self) -> QpSolverDiagnostics {
        QpSolverDiagnostics::default()
    }
}

/// The sparse parametric active-set QP solver (§4.2 of the design
/// note). Owns a single linear-solver backend; future Schur-
/// complement state lives here too.
pub struct ParametricActiveSetSolver {
    /// Crate-visible so sibling modules — notably [`crate::homotopy`] — can
    /// reuse the rank-repair helpers, which take the shared linear-solver
    /// backend rather than owning one.
    pub(crate) linsol: LinearSolver,
    /// Set only while [`Self::solve_elastic_rows`] runs its phase-1 solve:
    /// enables the Schur loop's pin repair (see `solve_general_schur`).
    pin_repair: bool,
    /// The counting prune's memory for the Schur pass in progress (see
    /// [`Self::schur_reset_rank_repaired`]); each pass starts with its own.
    count_prune: CountPrune,
    /// Cleared only while [`Self::solve_with_working_set_if_feasible`] pins
    /// its hint: a hint whose pinned KKT does not factor, or factors only with
    /// an inertia shift, is then reported unusable at once instead of
    /// rank-tested and pruned (see `pin_working_set`, `factor_pinned_primal`).
    pin_prunes: bool,
    /// The KKT the pinned hint was just factored on, unshifted, so the
    /// general pass's first iteration can back-solve against it instead of
    /// factoring the same matrix again (see `factor_pinned_primal`).
    pinned_factor: Option<PinnedFactor>,
    /// The layout the last top-level pattern-stable Schur pass left K_max in
    /// (gh#1345 P3), so the next solve of a QP the same shape starts from
    /// the pattern the backend analysed last. Not taken from or given to
    /// the elastic phase-1 passes (`pin_repair`), whose QP is another one.
    schur_layout: Option<crate::schur::SchurLayout>,
}

/// What identifies the factor `factor_pinned_primal` left cached: the active
/// rows and bounds in assembly order, the matrices they were assembled from,
/// and the factor and rank-test counts when it was made. Any other
/// factorization or rank test since, or another problem, and it is stale.
struct PinnedFactor {
    /// Factored on a stable K_max (gh#1360), not the compact active-set
    /// KKT the refactor path's first iteration assembles; never reused there.
    on_k_max: bool,
    /// The stable K_max the pin factored, when `on_k_max`: offered to the
    /// Schur pass's first reset, which skips its factorization when it
    /// would factor the same matrix (gh#1360). Taken by that reset.
    k_max: Option<KktTriplet>,
    /// The negative-eigenvalue count the pin's factorization was checked
    /// against.
    expected_neg: i32,
    cons: Vec<usize>,
    bounds: Vec<usize>,
    h: *const SymTMatrix,
    a: *const GenTMatrix,
    n_factor: u64,
    rank_guard_calls: u32,
}

/// QP size `n + m` from which the refactor path keeps dropped rows in the KKT
/// pattern (gh#1083); below it every iteration assembles the compact
/// active-set KKT, as before.
///
/// Reusing the symbolic analysis is the whole gain, and on a small KKT it is
/// worth nothing, while the trajectory still moves: the new pattern orders
/// the factorization differently, and round-off then goes its own way. Swept
/// ungated over the CLI fixture corpus under `algorithm=active-set-sqp`, it
/// moved 12 fixture-legs, every one a QP below 500. Two of them were
/// regressions: `pooling_rt2stp` went from `MaximumIterationsExceeded` to a
/// local-infeasibility verdict on both legs, and the SQP stopped solving
/// `square_flowsheet_resto` (exact), which fell through to `square-lm`.
/// 5000 is the size from which a warm-started step QP not known PSD is on
/// this path by default (`pounce-algorithm`'s `qp_schur_indefinite_max_dim`),
/// which is where the drop-dominated QPs the change is for are solved. The
/// two are separate constants measured on different `n + m`: this one the
/// QP's (an elastic or lifted QP is larger than its NLP), that one the NLP's.
pub const SOFT_DROP_MIN_DIM: usize = 5000;

/// Whether every entry of the ascending list `sub` occurs in the ascending
/// list `sup`.
fn is_sorted_subset(sub: &[usize], sup: &[usize]) -> bool {
    let mut it = sup.iter();
    sub.iter().all(|x| it.any(|y| y == x))
}

/// How many times the counting prune in
/// [`ParametricActiveSetSolver::schur_reset_rank_repaired`] has run during one
/// Schur pass; it stands down at [`COUNT_PRUNE_CAP`].
#[derive(Default)]
struct CountPrune {
    prunes: u32,
}

/// Counting prunes one Schur pass may perform before the counting trigger
/// stands down for the rest of the pass (gh#1076). See
/// [`ParametricActiveSetSolver::schur_reset_rank_repaired`] for why it is a
/// cap and for the measurements behind the value. What the cap costs, and
/// what a rule replacing it has to solve, is in `dev-notes/known-limitations.md`.
const COUNT_PRUNE_CAP: u32 = 32;

impl ParametricActiveSetSolver {
    pub fn new(backend: Box<dyn SparseSymLinearSolverInterface>) -> Self {
        Self {
            linsol: LinearSolver::new(backend),
            pin_repair: false,
            count_prune: CountPrune::default(),
            pin_prunes: true,
            pinned_factor: None,
            schur_layout: None,
        }
    }

    /// Forget the pinned hint's cached factor (see `factor_pinned_primal`),
    /// for a caller handing this solver to code that solves QPs built from
    /// other matrices (gh#1360: crossover step 3 to step 4). The cache is
    /// identified by the addresses of the matrices it was made from and by
    /// factor counts; once those matrices are freed, a new one allocated at
    /// the same address would read as the same problem. Everything else the
    /// solver keeps is checked against the problem it is next given: the
    /// linear solver's structure against the full pattern, the Schur layout
    /// against the QP's shape and pattern fingerprint.
    pub fn discard_pinned_factor(&mut self) {
        self.pinned_factor = None;
    }

    /// Linear-independence rank tests this solver has run, across every
    /// solve since it was built. See [`LinearSolver::rank_guard_calls`].
    pub fn rank_guard_calls(&self) -> u32 {
        self.linsol.rank_guard_calls()
    }

    /// How many factorizations reused the linear solver's structure instead
    /// of handing the backend the same pattern again (gh#1345 P3); across
    /// every solve since this solver was built.
    pub fn structure_reuses(&self) -> u64 {
        self.linsol.structure_reuses()
    }

    /// Where this solver's linear algebra spent its time, across every solve
    /// since it was built. See [`LinearSolver::time_split`].
    pub fn linsol_time_split(&self) -> crate::factor::LinsolTimes {
        self.linsol.time_split()
    }

    /// §4.5 inertia-controlled factorization. Tries the factor
    /// without shift first; on `WrongInertia` or `Singular`, shifts
    /// the H-block diagonal by progressively larger δ and re-tries.
    /// Returns the final δ used (0.0 when no shift was needed) for
    /// logging / diagnostics.
    ///
    /// `expected_neg` is required (no bypass) so the inertia signal
    /// is always checked. The `HessianInertia::Indefinite` hint
    /// merely tells the caller "shifts may be needed"; the
    /// algorithm decides what to do based on the factor's report.
    pub(crate) fn factorize_with_inertia_control(
        &mut self,
        mut kkt: KktTriplet,
        rhs: &mut [Number],
        expected_neg: i32,
        n_h_rows: usize,
        opts: &QpOptions,
    ) -> Result<Number, QpError> {
        // First attempt: no shift.
        let rhs_snapshot = rhs.to_vec();
        let mut rhs_local = rhs_snapshot.clone();
        match self
            .linsol
            .factorize_and_solve(&kkt, &mut rhs_local, Some(expected_neg))
        {
            Ok(()) => {
                rhs.copy_from_slice(&rhs_local);
                crate::deadline::record_inertia_rung(
                    None,
                    opts.inertia_shift_initial,
                    opts.inertia_shift_factor,
                );
                return Ok(0.0);
            }
            Err(ref e) if e.is_recoverable_factorization_failure() => {}
            Err(e) => return Err(e),
        }
        let singular_unshifted = self.linsol.last_factor_singular();

        // Warm start: begin one rung below the rung that last succeeded in this
        // top-level solve, instead of at `inertia_shift_initial` (see
        // `deadline::last_inertia_rung`). The unshifted attempt above still
        // runs first, every time, so a reduced Hessian that has become PD is
        // never shifted on memory alone. Rungs below the start are skipped as
        // factorizations but their shifts are still added one by one, so the
        // matrix factored at any rung is bit-for-bit the one the cold ladder
        // would factor there: when the ladder would have stopped at the same
        // rung, nothing about the step changes. The memory holds only since
        // the last unshifted success (recorded above as `None`) and only for
        // a ladder with these parameters. Not after a *singular*
        // unshifted factor: that is the gh#1206 B6 rank-deficiency path below,
        // which needs rung 1 to be factored.
        let start_rung = if singular_unshifted || !opts.inertia_warm_start {
            0
        } else {
            crate::deadline::last_inertia_rung(
                opts.inertia_shift_initial,
                opts.inertia_shift_factor,
            )
            .map_or(0, |k| k.saturating_sub(1))
        };

        let mut current = 0.0;
        let mut next = opts.inertia_shift_initial;
        for rung in 0..opts.inertia_max_shifts {
            // gh#1206 B6. Singular unshifted *and* at the first rung: a zero
            // pivot an `H`-block shift does not remove. If a dual shift on
            // the constraint rows does, the rows are dependent, no rung of
            // this ladder can help (`[H + δI, Aᵀ; A, 0]` is singular for
            // every δ), and climbing to `1e14` would only cost ten more
            // factorizations — or, past `δ ≈ 1e8`, return a factor that
            // masks the null direction. Report it for the caller's prune.
            if rung == 1
                && singular_unshifted
                && self.linsol.last_factor_singular()
                && !crate::deadline::expired()
                && self
                    .linsol
                    .probe_rank_deficiency(&kkt, n_h_rows, expected_neg, opts)?
            {
                return Err(QpError::rank_deficient_working_set());
            }
            if crate::deadline::expired() {
                // Cancellation is an *error*, not a value. `Ok(current)` here
                // would hand the caller an `rhs` that was never solved — it
                // still holds `[-g; targets]` — while claiming a shift of
                // `current` succeeded. `solve_equality_only` reads that back as
                // `[x*; λ*]`, sees `delta == 0` (so it also skips the
                // masked-rank-deficiency probe and the recession-ray test), and
                // returns `x = -g` as `QpStatus::Optimal`; `audit_and_repair`
                // only checks primal feasibility, so any such point that
                // happens to satisfy `Ax = b` reaches the user as a certified
                // optimum. Propagating an error instead makes `?` force every
                // caller to deal with it, and the entry points below convert it
                // to the soft `QpStatus::TimeLimit`.
                return Err(QpError::DeadlineExpired);
            }
            kkt.add_h_diagonal_shift_except(
                n_h_rows,
                next - current,
                self.linsol.stabilized_columns(),
            );
            current = next;
            if rung < start_rung {
                next *= opts.inertia_shift_factor;
                continue;
            }
            let mut rhs_local = rhs_snapshot.clone();
            match self
                .linsol
                .factorize_and_solve(&kkt, &mut rhs_local, Some(expected_neg))
            {
                Ok(()) => {
                    rhs.copy_from_slice(&rhs_local);
                    crate::deadline::record_inertia_rung(
                        Some(rung),
                        opts.inertia_shift_initial,
                        opts.inertia_shift_factor,
                    );
                    return Ok(current);
                }
                Err(ref e) if e.is_recoverable_factorization_failure() => {
                    next *= opts.inertia_shift_factor;
                }
                Err(e) => return Err(e),
            }
        }
        Err(QpError::LinearSolverFailure(format!(
            "inertia control exhausted {} shifts (final δ = {:.3e}); reduced Hessian \
             remains non-PD on null(A_W) — consider an `HessianInertia::Indefinite` \
             problem with no PD reduced direction, or relax `inertia_shift_factor`",
            opts.inertia_max_shifts, current
        )))
    }

    /// [`Self::factor_pinned_primal`] on the stable K_max the Schur pass that
    /// follows will factor (gh#1360), or `None` to pin as before, on the
    /// compact active-set KKT.
    ///
    /// The Schur pass lays out a pattern-stable K_max and FERAL keeps one
    /// symbolic analysis, so a compact pin before it meant two patterns per
    /// warm step QP, each a fresh analysis: under METIS, most of the cost of
    /// a large step QP. The stable K_max with the hint's slots active holds
    /// the same numbers as the compact KKT plus explicit zeros and decoupled
    /// `(p, p) = 1` slots, whose components solve to zero, so its first `n`
    /// solution entries are the pinned primal.
    ///
    /// Only where the solver kept a stable layout of this QP's shape from an
    /// earlier Schur pass ([`crate::schur::SchurState::for_pin`]), so the
    /// first step QP of a run pins as before. One unshifted attempt, with
    /// the zero-pivot re-check the stable layout's resets use; anything but
    /// a factorization of the expected inertia goes back to the compact pin,
    /// which has the inertia ladder and the rank guard. A stable K_max that
    /// fails where the compact one would not is gh#1083's explicit-zero
    /// class, and costs one factorization more than before, at that pin only.
    fn factor_pinned_primal_on_k_max(
        &mut self,
        qp: &QpProblem,
        active_cons: &[usize],
        cons_targets: &[Number],
        active_bounds: &[usize],
        bound_targets: &[Number],
        opts: &QpOptions,
    ) -> Option<Vec<Number>> {
        if !opts.use_schur_updates || self.pin_repair {
            return None;
        }
        let state = crate::schur::SchurState::for_pin(
            qp,
            self.schur_layout.as_ref()?,
            active_cons,
            active_bounds,
            self.linsol.reports_factor_nnz(),
            opts.schur_stable_indefinite,
        )?;
        let (kkt, cons_rows, bound_rows) = state.pin_kkt(qp, active_cons, active_bounds);
        let mut rhs = vec![0.0; kkt.dim];
        for (rhs_i, &g_i) in rhs[..qp.n].iter_mut().zip(qp.g.iter()) {
            *rhs_i = -g_i;
        }
        for (&r, &t) in cons_rows.iter().zip(cons_targets) {
            rhs[r] = t;
        }
        for (&r, &t) in bound_rows.iter().zip(bound_targets) {
            rhs[r] = t;
        }
        self.pinned_factor = None;
        self.linsol.set_reused_scaling_zero_pivot_recheck(true);
        let expected_neg = (active_cons.len() + active_bounds.len()) as i32;
        let f = self
            .linsol
            .factorize_and_solve(&kkt, &mut rhs, Some(expected_neg));
        self.linsol.set_reused_scaling_zero_pivot_recheck(false);
        if f.is_err() || rhs[..qp.n].iter().any(|v| !v.is_finite()) {
            return None;
        }
        self.pinned_factor = Some(PinnedFactor {
            on_k_max: true,
            k_max: Some(kkt),
            expected_neg,
            cons: active_cons.to_vec(),
            bounds: active_bounds.to_vec(),
            h: qp.h,
            a: qp.a,
            n_factor: self.linsol.time_split().n_factor,
            rank_guard_calls: self.linsol.rank_guard_calls(),
        });
        rhs.truncate(qp.n);
        Some(rhs)
    }

    /// Assemble and factor the pinned active-set KKT
    /// `[H Aᵀ_W Eᵀ_W; A_W 0 0; E_W 0 0]` with right-hand side
    /// `[-g; cons_targets; bound_targets]`, returning the primal `x`
    /// (the first `n` entries of the KKT solution). `cons_targets` is
    /// parallel to `active_cons`, `bound_targets` to `active_bounds`.
    ///
    /// Shared by the cold-start equality factor and the warm-start
    /// `solve_with_working_set` factor; multipliers are recomputed by
    /// the inner loop, so they are not returned here.
    fn factor_pinned_primal(
        &mut self,
        qp: &QpProblem,
        active_cons: &[usize],
        cons_targets: &[Number],
        active_bounds: &[usize],
        bound_targets: &[Number],
        opts: &QpOptions,
    ) -> Result<Vec<Number>, QpError> {
        if let Some(x) = self.factor_pinned_primal_on_k_max(
            qp,
            active_cons,
            cons_targets,
            active_bounds,
            bound_targets,
            opts,
        ) {
            return Ok(x);
        }
        let n = qp.n;
        let k_c = active_cons.len();
        let k_b = active_bounds.len();
        let kkt = assemble_active_set_kkt(qp, active_cons, active_bounds);
        let mut rhs = vec![0.0; n + k_c + k_b];
        for (rhs_i, &g_i) in rhs[..n].iter_mut().zip(qp.g.iter()) {
            *rhs_i = -g_i;
        }
        rhs[n..n + k_c].copy_from_slice(cons_targets);
        rhs[n + k_c..n + k_c + k_b].copy_from_slice(bound_targets);
        self.pinned_factor = None;
        // A caller that will not prune (`pin_prunes` off) rejects a pin that
        // needs an inertia shift, so it gets one unshifted attempt rather
        // than the ladder: gh#1061's correction QP spent 13 factorizations
        // (1 + 12 shifts, 5.3 s) before declining a hint it could not use.
        let delta = if self.pin_prunes {
            self.factorize_with_inertia_control(kkt, &mut rhs, (k_c + k_b) as i32, n, opts)?
        } else {
            self.linsol
                .factorize_and_solve(&kkt, &mut rhs, Some((k_c + k_b) as i32))?;
            0.0
        };
        if delta == 0.0 {
            self.pinned_factor = Some(PinnedFactor {
                on_k_max: false,
                k_max: None,
                expected_neg: (k_c + k_b) as i32,
                cons: active_cons.to_vec(),
                bounds: active_bounds.to_vec(),
                h: qp.h,
                a: qp.a,
                n_factor: self.linsol.time_split().n_factor,
                rank_guard_calls: self.linsol.rank_guard_calls(),
            });
        }

        // Masked-rank-deficiency guard. No H-block δ·I shift can repair a
        // rank-deficient *constraint* block — but a large enough δ can grow
        // the H diagonal until the backend stops flagging the singular block
        // and returns a garbage solution instead of a failure (feral masks
        // the null direction around δ≈1e8). The pinned callers
        // (`cold_general_initial`, `solve_with_working_set`, and the #313
        // equality+bounds path) rely on a *reported* recoverable failure to
        // trigger their linear-independence prune; a masked deficiency slips
        // past silently and the solve churns to `MaxIter` (or worse, reports a
        // wrong `Optimal`). A nonzero δ on a pinned KKT is the tell: only then
        // do we rank-reveal the pinned rows, and if any is redundant we
        // convert the spurious success into the recoverable failure the
        // callers already know how to prune. A δ > 0 with a full-rank
        // constraint block is a legitimate indefinite-reduced-Hessian shift
        // and passes through untouched (the common case is δ == 0, which skips
        // the probe entirely).
        //
        // A rank test that could not run (the sparse probe failed and the
        // dense fallback is over budget, gh#1061) is not a full-rank verdict:
        // here "nothing dropped" would *accept* the shifted factor, which is
        // the one outcome this guard exists to prevent. Report it as the same
        // recoverable failure; the callers' prune then finds nothing to drop
        // either and moves to its next recovery.
        // A caller that will not prune (`pin_prunes` off) never gets here
        // with a shift: its single attempt above reports the failure instead.
        if delta > 0.0 {
            match checked_independent_active_subset(
                &mut self.linsol,
                qp,
                active_cons,
                active_bounds,
            ) {
                Some((kc, kb)) if kc.len() == k_c && kb.len() == k_b => {}
                Some(_) => {
                    return Err(QpError::LinearSolverFailure(
                        "pinned KKT constraint block is rank-deficient (inertia shift masked \
                         a singular constraint block); prune to a linearly-independent subset"
                            .into(),
                    ));
                }
                None => {
                    return Err(QpError::LinearSolverFailure(
                        "pinned KKT needed an inertia shift and its constraint block could not \
                         be rank-checked; treating it as singular rather than trusting the \
                         shifted factor"
                            .into(),
                    ));
                }
            }
        }
        Ok(rhs[..n].to_vec())
    }

    /// Pin every active row / bound of `working` to its boundary value and
    /// factor that KKT for a primal `x`, returning `x` together with the
    /// working set actually pinned.
    ///
    /// If the hint is rank-deficient — a degenerate optimum can pin more
    /// binding rows than there are variables, and the LP-crossover bridge
    /// hands over redundant equality rows — the saddle KKT is singular and
    /// the §4.5 H-shift cannot repair a rank-deficient *constraint* block.
    /// Linear-independence guard: prune the active set to a maximal
    /// independent subset and retry, and return the pruned working set so
    /// the inner loop starts from a full-rank state.
    ///
    /// The prune is a *loop* while the subset keeps shrinking, for the reason
    /// `cold_general_initial` gives: the rank test's verdict depends on the
    /// shift the factorization settled at, so the retry's own masked-deficiency
    /// guard can reject a subset the first prune called independent. gh#974 is
    /// that case on this path — the homotopy's `t = 1` handoff pinned 14 rows,
    /// the prune kept 13, the retry found only 12 of those independent, and
    /// the single-shot `?` surfaced a hard `LinearSolverFailure` that
    /// `pounce-convex` reports as `numerical_failure` at iteration 0, on a
    /// feasible QP whose only defect is one consistent redundant equality.
    ///
    /// Dropped rows are linear
    /// combinations of the kept ones, hence satisfied at the recovered primal
    /// — and they stay `Inactive` in the returned set, since the ratio test
    /// skips `bl == bu` rows so a dropped equality can never re-enter.
    fn pin_working_set(
        &mut self,
        qp: &QpProblem,
        working: &WorkingSet,
        opts: &QpOptions,
    ) -> Result<(Vec<Number>, WorkingSet), QpError> {
        let active_cons: Vec<usize> = (0..qp.m)
            .filter(|&i| working.constraints[i].is_active())
            .collect();
        let active_bounds: Vec<usize> = (0..qp.n)
            .filter(|&i| working.bounds[i].is_active())
            .collect();

        // The boundary value each active row / bound is pinned to.
        let cons_target = |i: usize| match working.constraints[i] {
            ConsStatus::AtLower | ConsStatus::Equality => qp.bl[i],
            ConsStatus::AtUpper => qp.bu[i],
            ConsStatus::Inactive => unreachable!(),
        };
        let bound_target = |i: usize| match working.bounds[i] {
            BoundStatus::AtLower | BoundStatus::Fixed => qp.xl[i],
            BoundStatus::AtUpper => qp.xu[i],
            BoundStatus::Inactive => unreachable!(),
        };
        let cons_targets: Vec<Number> = active_cons.iter().map(|&i| cons_target(i)).collect();
        let bound_targets: Vec<Number> = active_bounds.iter().map(|&i| bound_target(i)).collect();

        match self.factor_pinned_primal(
            qp,
            &active_cons,
            &cons_targets,
            &active_bounds,
            &bound_targets,
            opts,
        ) {
            Ok(x) => Ok((x, working.clone())),
            // A caller with another way to a feasible point does not want the
            // rank prune: each sparse rank test over gh#1061's ~11 000 active
            // rows cost ~13 s, and the correction QP's hint spent 40 s in three
            // of them before turning out infeasible anyway.
            Err(e) if e.is_recoverable_factorization_failure() && !self.pin_prunes => Err(e),
            Err(e) if e.is_recoverable_factorization_failure() => {
                // Shrink until the pinned set factors. Terminates: every pass
                // either factors, returns, or strictly shrinks `kc ∪ kb`.
                let (mut kc, mut kb) = (active_cons.clone(), active_bounds.clone());
                let mut err = e;
                let x = loop {
                    let (nc, nb) = independent_active_subset(&mut self.linsol, qp, &kc, &kb);
                    if nc.len() == kc.len() && nb.len() == kb.len() {
                        // Not shrinking: full rank already, or the rank test
                        // disagrees with the factorization — not a deficiency
                        // this repairs.
                        return Err(err);
                    }
                    (kc, kb) = (nc, nb);
                    let kc_targets: Vec<Number> = kc.iter().map(|&i| cons_target(i)).collect();
                    let kb_targets: Vec<Number> = kb.iter().map(|&i| bound_target(i)).collect();
                    match self.factor_pinned_primal(qp, &kc, &kc_targets, &kb, &kb_targets, opts) {
                        Ok(x) => break x,
                        Err(e) if e.is_recoverable_factorization_failure() => err = e,
                        Err(e) => return Err(e),
                    }
                };

                // Forward a pruned working set: dropped active rows /
                // bounds revert to Inactive. A dropped row has `a·p = 0`
                // along every active-set step (it lies in the kept rows'
                // span), so the inner loop never re-adds it and it stays
                // at its boundary.
                let mut fwd = working.clone();
                let mut keep_c = vec![false; qp.m];
                for &i in &kc {
                    keep_c[i] = true;
                }
                let mut keep_b = vec![false; qp.n];
                for &i in &kb {
                    keep_b[i] = true;
                }
                for i in 0..qp.m {
                    if working.constraints[i].is_active() && !keep_c[i] {
                        fwd.constraints[i] = ConsStatus::Inactive;
                    }
                }
                for i in 0..qp.n {
                    if working.bounds[i].is_active() && !keep_b[i] {
                        fwd.bounds[i] = BoundStatus::Inactive;
                    }
                }
                Ok((x, fwd))
            }
            Err(e) => Err(e),
        }
    }

    /// Repair a pinned warm-start primal that came out infeasible, rather than
    /// let `solve`'s admission pre-check discard the whole hint (#428).
    ///
    /// When the true active set has moved, the hint still pins a row that
    /// should have been released, so the pinned primal overshoots some *other*
    /// row or bound — by roughly the distance the problem moved. The old
    /// behavior was all-or-nothing: that point failed the admission pre-check
    /// and the entire working set was thrown away for a cold l1-elastic
    /// phase-1, whose recovery re-solve starts from `WorkingSet::cold`. A hint
    /// wrong by *one* entry cost the same as one wrong by hundreds — on a
    /// parametric MPC sweep, roughly one working-set change per constraint row
    /// (issue #428: 403 pivots where 2 were needed, and past `m ≈ max_iter` no
    /// answer at all), while the |A| − 1 entries the hint got *right* were
    /// exactly its value.
    ///
    /// The repair keeps them: the rows the pinned point violates are known, so
    /// add them to the working set at the boundary they overshot and re-pin.
    /// The result satisfies both the hint's rows and the violated ones, and
    /// the inner loop then drops whichever the multiplier signs reject — a
    /// couple of pivots instead of `m`. Nothing here relaxes a tolerance: the
    /// admission pre-check keeps its exact meaning and is simply handed a
    /// feasible point.
    ///
    /// Returns `None` — leaving the caller's original hint, hence the old
    /// elastic recovery — when the hint is not one repair is meant for:
    ///
    ///   * an *active* row is itself violated (re-pinning cannot help);
    ///   * too many rows are violated relative to the hint's active set, the
    ///     badly-wrong-hint case the pre-check was written for (a degenerate
    ///     NETLIB `gen` crossover vertex violating hundreds of inactive rows);
    ///   * the repaired pin set would exceed `n` rows, hence be necessarily
    ///     rank-deficient. A hint that already pins a full vertex therefore
    ///     needs a *drop* the repair cannot choose without a ratio test, and
    ///     keeps the old path;
    ///   * the re-pin fails to factor, or does not reach feasibility within
    ///     `max_rounds`.
    fn repair_pinned_hint(
        &mut self,
        qp: &QpProblem,
        x: &[Number],
        working: &WorkingSet,
        opts: &QpOptions,
        max_rounds: usize,
    ) -> Option<(Vec<Number>, WorkingSet)> {
        let mut x_cur = x.to_vec();
        let mut w_cur = working.clone();

        for _ in 0..max_rounds {
            let (cons, bounds) = violated_inactive(qp, &x_cur, &w_cur, opts.feas_tol)?;
            if cons.is_empty() && bounds.is_empty() {
                return Some((x_cur, w_cur));
            }
            let n_violated = cons.len() + bounds.len();
            let active_total = w_cur.active_count();
            if n_violated > (active_total / 4).max(PIN_REPAIR_MIN_ROWS)
                || active_total + n_violated > qp.n
            {
                return None;
            }
            for (i, status) in cons {
                w_cur.constraints[i] = status;
            }
            for (i, status) in bounds {
                w_cur.bounds[i] = status;
            }
            let (x_new, w_new) = self.pin_working_set(qp, &w_cur, opts).ok()?;
            x_cur = x_new;
            w_cur = w_new;
        }

        point_is_feasible_scaled(qp, &x_cur, opts.feas_tol).then_some((x_cur, w_cur))
    }

    /// How wrong the caller's working set turns out to be, measured on `qp`
    /// itself rather than predicted from it.
    ///
    /// Pins the hinted active rows and counts how many *other* rows and bounds
    /// the resulting point violates. That count is the cheapest honest answer
    /// available to "is this active set a good guess for this problem": it is a
    /// property of the hint applied to the target, so it needs no model of what
    /// changed between the two problems and no threshold on problem data — the
    /// approach gh #434 refuted when `n_eq / n` failed to discriminate.
    ///
    /// Costs one pinned-KKT factorization, which
    /// [`Self::solve_with_working_set`] already pays, so a caller that goes on
    /// to take the working-set route pays nothing extra for having asked.
    ///
    /// `None` when the pin does not take at all — an active row itself
    /// violated, or a factorization failure. That is a hint too broken to
    /// measure, which callers should read the same way as a large count.
    ///
    /// **Test-only, deliberately.** This measures cleanly and cheaply; what it
    /// does not do is answer the question the solver actually has. See
    /// `tests::hint_signal` for the sweep that declined it, and
    /// `dev-notes/issue-602-parametric-eligibility.md` for why. It stays in the
    /// tree because the next person to reach for this idea should find the
    /// instrument and the negative result, not just the idea.
    #[cfg(test)]
    pub(crate) fn hint_pin_quality(
        &mut self,
        qp: &QpProblem,
        working: &WorkingSet,
        opts: &QpOptions,
    ) -> Option<HintPinQuality> {
        let (x, w) = self.pin_working_set(qp, working, opts).ok()?;
        let (cons, bounds) = violated_inactive(qp, &x, &w, opts.feas_tol)?;
        Some(HintPinQuality {
            active: w.active_count(),
            violated: cons.len() + bounds.len(),
        })
    }

    /// Primal active-set path for box-constrained QPs
    /// (no general constraints, finite or infinite variable
    /// bounds). Standard add/drop loop with refactor-per-change —
    /// the Schur-complement update path (§4.2) replaces the
    /// refactor in a later commit.
    ///
    /// Each iteration:
    ///   1. assemble `[H Eᵀ_W; E_W 0]` from the current active set;
    ///   2. solve for step `(p, λ_sat)` against RHS `[-(Hx+g); 0]`;
    ///   3. if `‖p‖ < opt_tol`, examine multiplier signs — drop
    ///      one wrong-sign active bound, else declare optimal;
    ///   4. otherwise ratio-test along `p` to the first blocking
    ///      bound, take that step, add the blocker to `W`.
    ///
    /// Sign convention for dropping (with our saddle Lagrangian
    /// `L = ½xᵀHx + gᵀx + λᵀ_sat(E_W x − β_W)` and IPOPT-style
    /// user-facing multipliers `lambda_x = z_l − z_u`):
    ///   * AtLower → `λ_sat ≤ 0` at optimum; drop if `λ_sat > tol`.
    ///   * AtUpper → `λ_sat ≥ 0` at optimum; drop if `λ_sat < -tol`.
    ///   * Fixed → never dropped.
    fn solve_box_constrained(
        &mut self,
        qp: &QpProblem,
        opts: &QpOptions,
    ) -> Result<QpSolution, QpError> {
        let started = Instant::now();
        let n = qp.n;

        // ---- 1. Initial primal x: project 0 into the box ----
        let mut x = vec![0.0; n];
        for (xi, (&l, &u)) in x.iter_mut().zip(qp.xl.iter().zip(qp.xu.iter())) {
            if l > NLP_LOWER_BOUND_INF && *xi < l {
                *xi = l;
            }
            if u < NLP_UPPER_BOUND_INF && *xi > u {
                *xi = u;
            }
        }

        // ---- 2. Initial working set ----
        let mut working = WorkingSet::cold(n, 0);
        for (i, (status, xi)) in working.bounds.iter_mut().zip(x.iter_mut()).enumerate() {
            let l = qp.xl[i];
            let u = qp.xu[i];
            let l_finite = l > NLP_LOWER_BOUND_INF;
            let u_finite = u < NLP_UPPER_BOUND_INF;
            if l_finite && u_finite && (l - u).abs() <= opts.feas_tol {
                *status = BoundStatus::Fixed;
                *xi = l;
            } else if l_finite && (*xi - l).abs() <= opts.feas_tol {
                *status = BoundStatus::AtLower;
                *xi = l;
            } else if u_finite && (*xi - u).abs() <= opts.feas_tol {
                *status = BoundStatus::AtUpper;
                *xi = u;
            }
        }

        let mut n_refactor: u32 = 0;
        let mut n_changes: u32 = 0;

        for _iter in 0..opts.max_iter {
            crate::deadline::charge_iteration();
            if crate::deadline::expired() {
                return Ok(cut_off_solution(
                    qp,
                    Some(&x),
                    n_refactor,
                    n_changes,
                    0,
                    false,
                ));
            }
            // Build active-bound index list (ascending = problem
            // order) and assemble the KKT.
            let active: Vec<usize> = (0..n).filter(|&i| working.bounds[i].is_active()).collect();
            let k = active.len();

            let kkt = assemble_box_with_active(qp, &active);

            // RHS = [ -(H x + g) ; 0_k ]
            let hx = h_times_x(qp.h, &x);
            let mut rhs = vec![0.0; n + k];
            for i in 0..n {
                rhs[i] = -(hx[i] + qp.g[i]);
            }

            // Inertia expectation: k negative eigenvalues for full-
            // rank E_W (always full rank since selection rows pick
            // distinct columns) and PD reduced H. Inertia-control
            // retry handles indefinite reduced H via §4.5.
            let delta = self.factorize_with_inertia_control(kkt, &mut rhs, k as i32, qp.n, opts)?;
            n_refactor += 1;
            if crate::deadline::expired() {
                return Ok(cut_off_solution(
                    qp,
                    Some(&x),
                    n_refactor,
                    n_changes,
                    0,
                    false,
                ));
            }

            // ---- 3. Check ‖p‖ ----
            let p_inf = step_inf_norm(&rhs[..n]);
            if p_inf.is_nan() {
                return Ok(numerical_breakdown(
                    qp,
                    x,
                    working,
                    Vec::new(),
                    QpStats {
                        n_working_set_changes: n_changes,
                        n_refactor,
                        time: started.elapsed(),
                        ..Default::default()
                    },
                ));
            }

            let mut lambda = vec![0.0; n];
            for (j, &i) in active.iter().enumerate() {
                lambda[i] = rhs[n + j];
            }
            let (kind, slope) = judge_step(
                qp,
                &working,
                &hx,
                &rhs[..n],
                &lambda,
                delta,
                self.linsol.stabilized_columns(),
                opts.opt_tol,
            );
            let hidden = shift_hides_gradient(p_inf, delta, &hx, qp.g);
            if (p_inf <= opts.opt_tol && !hidden) || kind == StepKind::RoundOff {
                // At KKT-stationary point for current W. Examine
                // multiplier signs.
                let mut worst: Option<(usize, Number)> = None;
                for (j, &i) in active.iter().enumerate() {
                    let lam = rhs[n + j];
                    let viol = match working.bounds[i] {
                        BoundStatus::AtLower => lam,  // want ≤ 0
                        BoundStatus::AtUpper => -lam, // want ≥ 0
                        BoundStatus::Fixed => 0.0,    // never drop
                        BoundStatus::Inactive => unreachable!(),
                    };
                    if viol > worst.map(|(_, v)| v).unwrap_or(opts.opt_tol) {
                        worst = Some((i, viol));
                    }
                }

                if let Some((i_drop, _)) = worst {
                    working.bounds[i_drop] = BoundStatus::Inactive;
                    n_changes += 1;
                    crate::deadline::charge_working_set_change();
                    continue;
                }

                // Optimal — pack user-facing multipliers.
                // lambda_x = z_l − z_u = −λ_sat for active i, 0 else.
                let mut lambda_x = vec![0.0; n];
                for (j, &i) in active.iter().enumerate() {
                    lambda_x[i] = -rhs[n + j];
                }

                return Ok(QpSolution {
                    obj: quad_objective(qp, &x),
                    x,
                    lambda_g: Vec::new(),
                    lambda_x,
                    working,
                    status: QpStatus::Optimal,
                    stats: QpStats {
                        n_working_set_changes: n_changes,
                        n_refactor,
                        n_schur_updates: 0,
                        used_phase1: false,
                        time: started.elapsed(),
                        ..Default::default()
                    },
                    unbounded_ray: None,
                });
            }

            // ---- 4. Ratio test along p ----
            // First snapshot p so the in-place RHS solve doesn't
            // alias the step buffer later.
            let p: Vec<Number> = rhs[..n].to_vec();

            // §4.5 companion (gh #416): a δ-shifted direction is not
            // minimized by the unit step — see `model_step_cap`.
            let cap = drift_step_cap(
                qp,
                &working,
                &p,
                &a_times_x(qp.a, &p, qp.m),
                None,
                model_step_cap(
                    qp.h,
                    qp.g,
                    &hx,
                    &p,
                    slope,
                    delta > 0.0 || kind == StepKind::BadFactor,
                    kind,
                    &working.bounds,
                ),
                opts.feas_tol,
            );
            let (mut alpha, blocker) = first_bound_hit(qp, &working, &x, &p, cap, opts.feas_tol);

            if !alpha.is_finite() && !opts.certify_recession_ray {
                // The caller wants a point, not a verdict (gh #423): take
                // the δ-shifted proximal step and keep iterating. See
                // `QpOptions::certify_recession_ray`.
                alpha = 1.0;
            }

            if !alpha.is_finite() {
                // The model falls forever along `p` and no bound blocks:
                // a certified recession ray (same F2 certificate as
                // `solve_general`, with `pᵀHp < 0` in place of `Hp = 0`).
                return Ok(QpSolution {
                    obj: Number::NEG_INFINITY,
                    x,
                    lambda_g: Vec::new(),
                    lambda_x: vec![0.0; n],
                    working,
                    status: QpStatus::Unbounded,
                    stats: QpStats {
                        n_working_set_changes: n_changes,
                        n_refactor,
                        n_schur_updates: 0,
                        used_phase1: false,
                        time: started.elapsed(),
                        ..Default::default()
                    },
                    unbounded_ray: Some(p),
                });
            }

            if alpha < 0.0 {
                // Defensive: numerical noise shouldn't drive α
                // negative, but clip if it does.
                alpha = 0.0;
            }

            for i in 0..n {
                x[i] += alpha * p[i];
            }

            if let Some((i_block, status)) = blocker {
                // Snap to the exact bound to avoid drift.
                match status {
                    BoundStatus::AtLower => x[i_block] = qp.xl[i_block],
                    BoundStatus::AtUpper => x[i_block] = qp.xu[i_block],
                    _ => unreachable!(),
                }
                working.bounds[i_block] = status;
                n_changes += 1;
                crate::deadline::charge_working_set_change();
            }
        }

        // Hit max_iter.
        Ok(QpSolution {
            obj: quad_objective(qp, &x),
            x,
            lambda_g: Vec::new(),
            lambda_x: vec![0.0; n],
            working,
            status: QpStatus::MaxIter,
            stats: QpStats {
                n_working_set_changes: n_changes,
                n_refactor,
                n_schur_updates: 0,
                used_phase1: false,
                time: started.elapsed(),
                ..Default::default()
            },
            unbounded_ray: None,
        })
    }

    /// Active-set path for QPs with general equality constraints
    /// *and* finite variable bounds. The cold start solves the
    /// equality-relaxed KKT (ignoring bounds) and routes to the
    /// active-set inner loop when that solution is bound-feasible.
    ///
    /// Bound-infeasible equality solutions fall through to
    /// [`Self::solve_elastic`] — the same §4.3 phase-1 recovery
    /// `solve_general` uses via `cold_general_initial`.
    ///
    /// In the inner loop the equality rows live permanently in the
    /// working set (`ConsStatus::Equality`) and are never dropped;
    /// only variable bounds add and drop. The KKT layout is
    /// `[H Aᵀ_eq Eᵀ_W; A_eq 0 0; E_W 0 0]` with expected inertia
    /// `(n, m + k, 0)` for full-rank rows and PD reduced H.
    fn solve_equality_plus_bounds(
        &mut self,
        qp: &QpProblem,
        opts: &QpOptions,
    ) -> Result<QpSolution, QpError> {
        let started = Instant::now();
        let n = qp.n;
        let m = qp.m;

        // ---- 1. Equality-relaxed initial point ----
        // A rank-deficient equality block — redundant / linearly dependent
        // rows, e.g. one row an exact scalar multiple of another — makes the
        // saddle KKT singular, and no §4.5 H-block shift can rescue a
        // rank-deficient *constraint* block. This path pins ALL `m` equality
        // rows in every inner-loop KKT (`assemble_equality_plus_bounds` has no
        // per-row selection), so it cannot prune the dependent rows itself.
        // Factor through `factor_pinned_primal`, which reports a recoverable
        // failure on such a block (whether the backend exhausted the inertia
        // loop or a large shift masked the singular block — see its
        // masked-rank-deficiency guard); on that signal, delegate to
        // `solve_general`, whose `cold_general_initial` + inner-loop
        // linear-independence guard prune the equalities to a maximal
        // independent subset (a dropped row is a linear combination of the
        // kept ones, hence satisfied at any constraint-consistent point) and
        // reach the exact vertex. Without this the solve surfaced to the user
        // as `InternalError` / exit 1, or churned to `MaxIter` (#313).
        let eq_rows: Vec<usize> = (0..m).collect();
        let eq_targets: Vec<Number> = eq_rows.iter().map(|&r| qp.bl[r]).collect();
        let mut x: Vec<Number> =
            match self.factor_pinned_primal(qp, &eq_rows, &eq_targets, &[], &[], opts) {
                Ok(x) => x,
                Err(ref e) if e.is_recoverable_factorization_failure() => {
                    return self.solve_general(qp, None, opts);
                }
                Err(e) => return Err(e),
            };
        let mut n_refactor: u32 = 1;
        let mut n_changes: u32 = 0;

        // ---- 2. Bound-feasibility check ----
        // The cheap equality-relaxed cold start may land outside
        // the box; fall through to the §4.3 elastic mode in that
        // case (same recovery `solve_general` uses; see
        // `cold_general_initial` → `solve_elastic` fall-through).
        for (i, &xi) in x.iter().enumerate() {
            let l = qp.xl[i];
            let u = qp.xu[i];
            if (l > NLP_LOWER_BOUND_INF && xi < l - opts.feas_tol)
                || (u < NLP_UPPER_BOUND_INF && xi > u + opts.feas_tol)
            {
                return self.solve_elastic(qp, opts);
            }
        }

        // ---- 3. Initial working set ----
        let mut working = WorkingSet::cold(n, m);
        for c in working.constraints.iter_mut() {
            *c = ConsStatus::Equality;
        }
        for (i, (status, xi)) in working.bounds.iter_mut().zip(x.iter_mut()).enumerate() {
            let l = qp.xl[i];
            let u = qp.xu[i];
            let l_finite = l > NLP_LOWER_BOUND_INF;
            let u_finite = u < NLP_UPPER_BOUND_INF;
            if l_finite && u_finite && (l - u).abs() <= opts.feas_tol {
                *status = BoundStatus::Fixed;
                *xi = l;
            } else if l_finite && (*xi - l).abs() <= opts.feas_tol {
                *status = BoundStatus::AtLower;
                *xi = l;
            } else if u_finite && (*xi - u).abs() <= opts.feas_tol {
                *status = BoundStatus::AtUpper;
                *xi = u;
            }
        }

        // ---- 4. Active-set inner loop ----
        for _iter in 0..opts.max_iter {
            crate::deadline::charge_iteration();
            if crate::deadline::expired() {
                return Ok(cut_off_solution(
                    qp,
                    Some(&x),
                    n_refactor,
                    n_changes,
                    0,
                    false,
                ));
            }
            let active: Vec<usize> = (0..n).filter(|&i| working.bounds[i].is_active()).collect();
            let k = active.len();

            let kkt = assemble_equality_plus_bounds(qp, &active);

            let hx = h_times_x(qp.h, &x);
            let mut rhs = vec![0.0; n + m + k];
            for (rhs_i, (hx_i, &g_i)) in rhs[..n].iter_mut().zip(hx.iter().zip(qp.g.iter())) {
                *rhs_i = -(hx_i + g_i);
            }
            // rhs[n..n+m] and rhs[n+m..n+m+k] stay zero.

            // A bound pinning a variable the equalities already fix makes the
            // block rank-deficient. The ladder used to climb to `1e14` on it
            // and return either that failure or, past `δ ≈ 1e8`, a factor
            // masking the null direction; it now reports the deficiency at
            // once (gh#1206 B6), and the rank-aware general path takes the
            // problem, as `solve_equality_only` does for the same cause.
            let delta = match self.factorize_with_inertia_control(
                kkt,
                &mut rhs,
                (m + k) as i32,
                qp.n,
                opts,
            ) {
                Ok(d) => d,
                Err(e) if e.is_recoverable_factorization_failure() => {
                    return self.solve_general(qp, None, opts);
                }
                Err(e) => return Err(e),
            };
            n_refactor += 1;
            if crate::deadline::expired() {
                return Ok(cut_off_solution(
                    qp,
                    Some(&x),
                    n_refactor,
                    n_changes,
                    0,
                    false,
                ));
            }

            let p_inf = step_inf_norm(&rhs[..n]);
            if p_inf.is_nan() {
                return Ok(numerical_breakdown(
                    qp,
                    x,
                    working,
                    vec![0.0; m],
                    QpStats {
                        n_working_set_changes: n_changes,
                        n_refactor,
                        time: started.elapsed(),
                        ..Default::default()
                    },
                ));
            }

            let mut lambda = vec![0.0; m + n];
            lambda[..m].copy_from_slice(&rhs[n..n + m]);
            for (j, &i) in active.iter().enumerate() {
                lambda[m + i] = rhs[n + m + j];
            }
            let (kind, slope) = judge_step(
                qp,
                &working,
                &hx,
                &rhs[..n],
                &lambda,
                delta,
                self.linsol.stabilized_columns(),
                opts.opt_tol,
            );
            let hidden = shift_hides_gradient(p_inf, delta, &hx, qp.g);
            // Flat descent goes to the exit below, which hands a gradient that
            // does not balance to `solve_general`. Only that one looks for a
            // ray: taken here, such a step goes `1e16` times its length, and an
            // unbounded QP is `Optimal` at `‖x‖ = 4e30`.
            let stationary = (p_inf <= opts.opt_tol && !hidden)
                || matches!(kind, StepKind::RoundOff | StepKind::FlatDescent);
            // A row and a bound that are dependent, such as `2x = 2` at `x ≤ 1`,
            // spoil the factor, and only `solve_general` can prune one. Here the
            // same bound left and came back until `max_iter`.
            if !stationary && kind == StepKind::BadFactor {
                return self.solve_general(qp, None, opts);
            }
            if stationary {
                // Check drop on bound multipliers in rhs[n+m..n+m+k].
                let mut worst: Option<(usize, Number)> = None;
                for (j, &i) in active.iter().enumerate() {
                    let lam = rhs[n + m + j];
                    let viol = match working.bounds[i] {
                        BoundStatus::AtLower => lam,
                        BoundStatus::AtUpper => -lam,
                        BoundStatus::Fixed => 0.0,
                        BoundStatus::Inactive => unreachable!(),
                    };
                    if viol > worst.map(|(_, v)| v).unwrap_or(opts.opt_tol) {
                        worst = Some((i, viol));
                    }
                }

                if let Some((i_drop, _)) = worst {
                    working.bounds[i_drop] = BoundStatus::Inactive;
                    n_changes += 1;
                    crate::deadline::charge_working_set_change();
                    continue;
                }

                // Optimal — pack multipliers.
                let lambda_g: Vec<Number> = rhs[n..n + m].to_vec();
                let mut lambda_x = vec![0.0; n];
                for (j, &i) in active.iter().enumerate() {
                    lambda_x[i] = -rhs[n + m + j];
                }

                // Not optimal after all, and this path can neither prune nor
                // take the step that says so.
                if gradient_is_unbalanced(qp, &hx, &lambda_g, &lambda_x, opts.opt_tol) {
                    return self.solve_general(qp, None, opts);
                }

                return Ok(QpSolution {
                    obj: quad_objective(qp, &x),
                    x,
                    lambda_g,
                    lambda_x,
                    working,
                    status: QpStatus::Optimal,
                    stats: QpStats {
                        n_working_set_changes: n_changes,
                        n_refactor,
                        n_schur_updates: 0,
                        used_phase1: false,
                        time: started.elapsed(),
                        ..Default::default()
                    },
                    unbounded_ray: None,
                });
            }

            // Ratio test along p.
            let p: Vec<Number> = rhs[..n].to_vec();
            // §4.5 companion (gh #416): a δ-shifted direction is not
            // minimized by the unit step — see `model_step_cap`.
            let cap = drift_step_cap(
                qp,
                &working,
                &p,
                &a_times_x(qp.a, &p, qp.m),
                None,
                model_step_cap(
                    qp.h,
                    qp.g,
                    &hx,
                    &p,
                    slope,
                    delta > 0.0 || kind == StepKind::BadFactor,
                    kind,
                    &working.bounds,
                ),
                opts.feas_tol,
            );
            let (mut alpha, blocker) = first_bound_hit(qp, &working, &x, &p, cap, opts.feas_tol);
            if !alpha.is_finite() && !opts.certify_recession_ray {
                // Point, not verdict (gh #423) — see
                // `QpOptions::certify_recession_ray`.
                alpha = 1.0;
            }
            if !alpha.is_finite() {
                // Nonpositive curvature along `p` with no blocking bound:
                // certified recession ray (see `solve_box_constrained`).
                return Ok(QpSolution {
                    obj: Number::NEG_INFINITY,
                    x,
                    lambda_g: vec![0.0; m],
                    lambda_x: vec![0.0; n],
                    working,
                    status: QpStatus::Unbounded,
                    stats: QpStats {
                        n_working_set_changes: n_changes,
                        n_refactor,
                        n_schur_updates: 0,
                        used_phase1: false,
                        time: started.elapsed(),
                        ..Default::default()
                    },
                    unbounded_ray: Some(p),
                });
            }
            if alpha < 0.0 {
                alpha = 0.0;
            }
            for (xi, &pi) in x.iter_mut().zip(p.iter()) {
                *xi += alpha * pi;
            }
            if let Some((i_block, status)) = blocker {
                match status {
                    BoundStatus::AtLower => x[i_block] = qp.xl[i_block],
                    BoundStatus::AtUpper => x[i_block] = qp.xu[i_block],
                    _ => unreachable!(),
                }
                working.bounds[i_block] = status;
                n_changes += 1;
                crate::deadline::charge_working_set_change();
            }
        }

        Ok(QpSolution {
            obj: quad_objective(qp, &x),
            x,
            lambda_g: vec![0.0; m],
            lambda_x: vec![0.0; n],
            working,
            status: QpStatus::MaxIter,
            stats: QpStats {
                n_working_set_changes: n_changes,
                n_refactor,
                n_schur_updates: 0,
                used_phase1: false,
                time: started.elapsed(),
                ..Default::default()
            },
            unbounded_ray: None,
        })
    }

    /// Cold-start path for QPs that have only equality constraints
    /// and no variable bounds. Builds the saddle-point KKT and
    /// hands it to the linear solver in one shot.
    fn solve_equality_only(
        &mut self,
        qp: &QpProblem,
        opts: &QpOptions,
    ) -> Result<QpSolution, QpError> {
        let started = Instant::now();
        let kkt = KktTriplet::assemble_equality_only(qp);
        let mut rhs = rhs_equality_only(qp);

        // Inertia expectation for [H Aᵀ; A 0] with full-rank A and
        // reduced Hessian PD on null(A): exactly m negative
        // eigenvalues (Gould-Hribar-Nocedal 2001 §3.2). The
        // inertia-control retry handles indefinite reduced H via
        // §4.5.
        //
        // A rank-deficient equality block — redundant / linearly
        // dependent rows, e.g. three identical rows or one row an
        // integer combination of the others (#326) — makes the saddle
        // KKT singular, and no §4.5 H-block shift can rescue a
        // rank-deficient *constraint* block: the inertia loop exhausts
        // and reports a recoverable failure. This fast path pins ALL `m`
        // equality rows in one shot and has no per-row selection, so it
        // cannot prune the dependent rows itself. On that signal,
        // delegate to the rank-deficiency-aware `solve_general`, whose
        // `cold_general_initial` prunes the equalities to a maximal
        // independent subset (a dropped row is a linear combination of
        // the kept ones, hence satisfied at any constraint-consistent
        // point) and reaches the exact vertex. Without this the solve
        // surfaced to the user as `InternalError` / exit 1 (#326).
        let delta =
            match self.factorize_with_inertia_control(kkt, &mut rhs, qp.m as i32, qp.n, opts) {
                Ok(d) => d,
                Err(ref e) if e.is_recoverable_factorization_failure() => {
                    return self.solve_general(qp, None, opts);
                }
                Err(e) => return Err(e),
            };

        // Refined recession-ray candidate, taken while the shifted factor is
        // still the cached one (the rank probe below refactors). See the N1
        // block further down for how it is used.
        let refined_ray: Option<Vec<Number>> = if delta > 0.0 && opts.certify_recession_ray {
            let mut r = vec![0.0; qp.n + qp.m];
            let skip = self.linsol.stabilized_columns();
            for (i, (ri, &xi)) in r.iter_mut().zip(rhs[..qp.n].iter()).enumerate() {
                // Not on a stabilized residual column: the shift skipped it.
                if !skip.is_some_and(|(s, e)| (s..e).contains(&i)) {
                    *ri = delta * xi;
                }
            }
            self.linsol.resolve(&mut r).ok().map(|()| {
                r.truncate(qp.n);
                r
            })
        } else {
            None
        };

        // Masked-rank-deficiency guard (companion to the one in
        // `factor_pinned_primal`). A large enough δ can grow the H
        // diagonal until the backend stops flagging the singular
        // constraint block and returns a solution instead of a failure
        // (feral masks the null direction around δ≈1e8), which would slip
        // a redundant — or worse, *inconsistent* — equality block past the
        // check above. A nonzero δ on this pinned equality KKT is the tell:
        // only then rank-reveal the rows, and if any is redundant delegate
        // to `solve_general` (same recovery as the exact-failure branch).
        // A δ > 0 with a full-rank block is a legitimate indefinite /
        // unbounded reduced-Hessian shift and falls through to the
        // recession-ray test below unchanged (#326). A rank test that could
        // not run is no evidence of full rank, so it delegates too (gh#1061).
        if delta > 0.0 {
            let eq_rows: Vec<usize> = (0..qp.m).collect();
            match checked_independent_active_subset(&mut self.linsol, qp, &eq_rows, &[]) {
                Some((kept, _)) if kept.len() == qp.m => {}
                _ => return self.solve_general(qp, None, opts),
            }
        }

        // RHS now holds [x*; λ*].
        let mut x = vec![0.0; qp.n];
        x.copy_from_slice(&rhs[..qp.n]);
        let mut lambda_g = vec![0.0; qp.m];
        lambda_g.copy_from_slice(&rhs[qp.n..]);

        // H1 / N1: the inertia-control retry solved the *shifted* system
        // `(H+δI)` when `δ > 0`, which it must do whenever the reduced
        // Hessian is not PD on null(A). A `δ > 0` solve is consistent with
        // BOTH a bounded QP (the regularizer merely picks the min-norm
        // point along a flat, gradient-free direction) and an unbounded
        // one — so the shift alone proves nothing.
        //
        // The discriminator is a *certified recession ray*. A QP
        // `min ½xᵀHx + gᵀx  s.t. Ax = b` is unbounded below iff there is a
        // direction `d` with `Hd = 0` (zero curvature — for PSD H
        // equivalent to `dᵀHd = 0`), `Ad = 0` (stays feasible), and
        // `gᵀd < 0` (descent). The shifted solve manufactures exactly
        // this witness when one exists: any descent component of `-g`
        // lying in a zero-curvature, feasible direction is amplified by
        // `1/δ`, so the normalized iterate `d = x/‖x‖` converges to that
        // recession ray as `δ → 0`. We therefore certify the three
        // conditions directly on `d`.
        //
        // This replaces the earlier magnitude heuristic `δ·‖x‖∞ >
        // 1e-3·‖g‖∞`, which fired on any large `‖x‖` and could not
        // distinguish a large-but-finite minimizer in a *curved*
        // direction (e.g. `H = diag(1e-6, 0)`, `g = (-1, 0)`: the curved
        // x₁ runs out to its finite optimum ≈ 1e6) from a genuine blow-up
        // along a *flat* descent ray (N1 false positive). The curvature
        // clause `‖Hd‖∞ ≈ 0` (structural-zero floor, see
        // `ray_is_unbounded_descent`) rejects the former (there `‖Hd‖∞ ≈
        // ‖H‖`) and admits the latter.
        // `certify_recession_ray = false` skips the N1 test outright (gh
        // #423): `x` here IS the δ-shifted proximal point — the exact
        // minimizer of `q(y) + ½δ‖y‖²` over `Ay = b` — which is the step
        // the caller asked for in place of the certificate.
        if delta > 0.0 && opts.certify_recession_ray {
            // Feasibility of the candidate ray `d = x/‖x‖`: the saddle
            // solve enforced `Ax = b` exactly, so `Ad = b/‖x‖`, which the
            // blow-up drives to ~0. Verify it explicitly (cheap guard;
            // trivially satisfied in the unconstrained `m = 0` case), then
            // delegate the curvature + descent clauses to the shared test.
            let x_norm = x.iter().map(|v| v * v).sum::<Number>().sqrt();
            let feasible_ray = if x_norm > 0.0 {
                let inv = 1.0 / x_norm;
                let mut ad = vec![0.0; qp.m];
                let mut a_scale: Number = 0.0;
                let irows = qp.a.irows();
                let jcols = qp.a.jcols();
                let vals = qp.a.values();
                for k in 0..irows.len() {
                    let i = (irows[k] - 1) as usize;
                    let j = (jcols[k] - 1) as usize;
                    a_scale = a_scale.max(vals[k].abs());
                    ad[i] += vals[k] * x[j] * inv;
                }
                let ad_inf = ad.iter().map(|v| v.abs()).fold(0.0, f64::max);
                ad_inf <= 1e-6 * (1.0 + a_scale)
            } else {
                false
            };

            // The candidate is not `x` itself but one refinement step past it,
            // `d = δ(K + δI)⁻¹ [x; 0]` on the same shifted factor (gh#974).
            // `x = x_null + x_range`, and the shifted solve leaves `x_range`
            // at O(1) while `x_null` grows like `1/δ`, so `x/‖x‖` still
            // carries an O(δ) range component — and `‖Hd‖∞` is measured on
            // exactly that component. At the δ = 1e-8 the shift loop lands on
            // first it read 8.8e-10 against a `1e-10·‖H‖` floor of 2.7e-10 on
            // a rank-1 `H` with no rows: a genuine recession ray, `dᵀHd ≈
            // 1e-16`, rejected — and the unbounded QP returned `Optimal` at
            // `‖x‖ = 5.5e8` with `‖Hx + g‖ = δ‖x‖ ≈ 5.5`. That was the
            // homotopy's box relaxation on seed 136 of the issue's generator,
            // and the path it started from there never recovered. The
            // refinement multiplies each range eigencomponent by a further
            // `δ/(λ + δ)` and keeps the null component, and `A d = 0` holds
            // exactly because it is a constraint of the solve. It does not turn
            // a curved direction into a ray: on `H = diag(1e-6, 0)`, `g =
            // (−1, 0)` the refined `d` is still `e₁`, where `‖Hd‖∞ = 1e-6·‖H‖`.
            let ray_dir = refined_ray.as_deref().unwrap_or(&x);
            if feasible_ray && ray_is_unbounded_descent(qp.h, qp.g, &x, ray_dir) {
                let ray = ray_dir.to_vec();
                return Ok(QpSolution {
                    x,
                    lambda_g,
                    lambda_x: vec![0.0; qp.n],
                    working: WorkingSet::cold(qp.n, qp.m),
                    obj: Number::NEG_INFINITY,
                    status: QpStatus::Unbounded,
                    stats: QpStats {
                        n_working_set_changes: 0,
                        n_refactor: 1,
                        n_schur_updates: 0,
                        used_phase1: false,
                        time: started.elapsed(),
                        ..Default::default()
                    },
                    unbounded_ray: Some(ray),
                });
            }
        }

        // A zero pivot that came out as round-off, so no shift either; see
        // `judge_step`. `solve_general` can tell a ray from dependent rows.
        if delta == 0.0
            && gradient_is_unbalanced(
                qp,
                &h_times_x(qp.h, &x),
                &lambda_g,
                &vec![0.0; qp.n],
                opts.opt_tol,
            )
        {
            return self.solve_general(qp, None, opts);
        }

        let obj = quad_objective(qp, &x);

        // All general constraints are equalities (precondition of
        // this entry point) — mark them as such in the working set.
        let mut working = WorkingSet::cold(qp.n, qp.m);
        for c in working.constraints.iter_mut() {
            *c = ConsStatus::Equality;
        }

        let _ = opts; // QpOptions reserved for the working-set path.

        Ok(QpSolution {
            x,
            lambda_g,
            lambda_x: vec![0.0; qp.n],
            working,
            obj,
            status: QpStatus::Optimal,
            stats: QpStats {
                n_working_set_changes: 0,
                n_refactor: 1,
                n_schur_updates: 0,
                used_phase1: false,
                time: started.elapsed(),
                ..Default::default()
            },
            unbounded_ray: None,
        })
    }

    /// General-purpose active-set path: handles arbitrary mix of
    /// equality and inequality general constraints, plus variable
    /// bounds, plus optional warm-start. This is the path the
    /// dispatcher routes to whenever a warm start is supplied or
    /// when the problem has at least one one-sided / two-sided
    /// general inequality row.
    ///
    /// Cold-start initial point: solves the equality-relaxed KKT
    /// (only rows with `bl == bu` participate) and accepts the
    /// solution if it is feasible w.r.t. inequality rows and
    /// variable bounds. Bound- or inequality-infeasible cases are
    /// rejected with [`QpError::UnsupportedFeature`] pointing at
    /// the §4.3 elastic-mode commit.
    ///
    /// Warm-start initial point: trusts the caller's `(x, working)`
    /// pair. No correctness check; an infeasible warm start may
    /// diverge or hit max_iter. (Validation is deferred to a
    /// follow-up commit that adds an `OptimalityCheck` audit pass.)
    fn solve_general(
        &mut self,
        qp: &QpProblem,
        ws: Option<&QpWarmStart>,
        opts: &QpOptions,
    ) -> Result<QpSolution, QpError> {
        let out = self.solve_general_pass(qp, ws, opts);
        #[cfg(test)]
        pass_ledger::record(ws.is_some(), &out);
        out
    }

    /// [`Self::solve_general`]'s body: one refactor-path pass.
    fn solve_general_pass(
        &mut self,
        qp: &QpProblem,
        ws: Option<&QpWarmStart>,
        opts: &QpOptions,
    ) -> Result<QpSolution, QpError> {
        let started = Instant::now();
        let n = qp.n;
        let m = qp.m;
        let mut n_refactor: u32 = 0;
        let mut n_changes: u32 = 0;

        // ---- 1. Initial (x, working) — warm-start or cold solve ----
        let (mut x, mut working) = if let Some(w) = ws {
            (w.x.clone(), w.working.clone())
        } else {
            // Try the cheap eq-relaxed cold start first; if it
            // produces an infeasible point, route through §4.3
            // l1-elastic mode instead.
            match self.cold_general_initial(qp, opts, &mut n_refactor)? {
                Some(p) => p,
                None => return self.solve_elastic(qp, opts),
            }
        };

        // Snap primal coordinates of active bounds to their exact
        // bound values; protects against caller drift in warm-start
        // mode and against floating-point noise after the cold-init
        // KKT solve.
        for (i, &status) in working.bounds.iter().enumerate() {
            match status {
                BoundStatus::AtLower | BoundStatus::Fixed => x[i] = qp.xl[i],
                BoundStatus::AtUpper => x[i] = qp.xu[i],
                BoundStatus::Inactive => {}
            }
        }

        // ---- 2. Active-set inner loop ----
        // GMSW EXPAND τ — primal-perturbation tolerance.
        // Consumed by `select_blocker` only when
        // `opts.anti_cycling = Expand`; tracked unconditionally
        // so the snap-and-reset logic below is a no-op for the
        // other anti-cycling choices.
        let mut expand_tol = opts.expand_tol_initial;

        // Linear-independence anti-cycling tabu. When the rank guard
        // prunes a linearly-dependent row at a *stationary* (degenerate)
        // vertex, that row is satisfied at `x` and has true `a·p = 0`
        // along every feasible direction — yet numerical drift can give
        // it a tiny `|a·p| > feas_tol`, so the ratio test keeps re-adding
        // it, the factor goes rank-deficient again, and the engine cycles
        // (prune → re-add → prune …). Forbidding a pruned row from
        // re-entering until `x` actually moves breaks that cycle: while
        // the vertex is stationary the active set can only shrink, so the
        // degenerate phase terminates finitely; the tabu is cleared on the
        // first real step (`α > feas_tol`), after which the null space has
        // changed and a previously-dependent row may legitimately re-enter.
        let mut tabu_cons = vec![false; m];
        let mut tabu_bounds = vec![false; n];

        // Anti-stall fallback to Bland's rule (§4.4). The default
        // steepest-violation drop + Harris/largest-pivot add is fast
        // but NOT cycle-free: on a degenerate vertex (notably the
        // elastic phase-1 high-penalty vertices the GEN family and even
        // trivial LPs like `afiro` park at) it can churn the working set
        // without improving the objective until `max_iter`. Bland's rule
        // (lowest-index drop/add) is provably finite. We monitor the
        // objective and, once it fails to improve for `stall_limit`
        // consecutive iterations, latch into Bland selection for the
        // remainder of the solve — the textbook "Bland as anti-cycling
        // fallback after stalling" safeguard. The latch is sticky (never
        // reverts) so it cannot flip-flop, and it is a no-op on problems
        // that make steady progress.
        let mut force_bland = false;
        let mut best_obj = Number::INFINITY;
        let mut stall_iters: u32 = 0;
        // A problem making genuine progress rarely goes this many
        // consecutive iterations without any objective improvement; a
        // degenerate cycle does. Constant (not size-scaled) so it fires
        // well inside the default `max_iter` on large problems too.
        const STALL_LIMIT: u32 = 50;
        // Same `[qp]` lines as the Schur path's trace, so a stall reads the
        // same whichever path took it (gh#1061: the Schur-off run printed
        // nothing).
        let trace = std::env::var("POUNCE_QP_TRACE").is_ok();
        // Null-iteration guard, the refactor path's half of the one
        // `solve_general_schur` documents: after a full unblocked step the
        // next `‖p‖∞` is round-off in exact arithmetic, so one that does not
        // at least halve says the iterate is stationary for this working set
        // to attainable precision. Without it this loop repeated the same
        // no-op until `max_iter` — gh#1061 sweep: `infeasible_equalities`'s
        // `γ = 1e6` elastic step QP, 2 variables, `‖p‖∞ = 1.907e-6` on each of
        // 197 iterations against `opt_tol = 1e-9`. Every iteration here
        // factors afresh, so the Schur path's first remedy (refactor) is
        // already spent and the guard accepts at once.
        let mut prev_was_null_step = false;
        let mut prev_p_inf = Number::INFINITY;
        const NULL_STEP_GAIN: Number = 0.5;
        let mut factor_reusable = false;
        // The pinned hint's factor, if it is of the matrix the first
        // iteration is about to assemble (gh#1061: one factorization, about
        // 0.5 s on the reporter's model, per warm-started QP).
        let mut pinned = self.pinned_factor.take();
        // The rows the KKT pattern holds (gh#1083): the working set as of the
        // last add, plus any row dropped since, kept as an inert sentinel so a
        // drop refactors on the same pattern and the backend reuses its
        // symbolic analysis (`assemble_soft_active_set_kkt`). Rebuilt from
        // the working set whenever an active row is missing from it.
        let mut pattern: Option<(Vec<usize>, Vec<usize>)> = None;
        // Cleared for the rest of the pass the first time a pattern holding
        // sentinels fails to factor or needs an inertia shift: from then on
        // the pass is the compact path, so the backend's view of that matrix
        // costs at most one inertia ladder per pass.
        let mut soft_ok = n + m >= SOFT_DROP_MIN_DIM;
        let mut prune_cycle = PruneCycleGuard::default();
        // The slot dropped on the previous iteration, and those `judge_reblock`
        // put back, which stay active until `x` moves.
        let mut just_dropped: Option<BlockerTarget> = None;
        let mut undroppable = vec![false; m + n];
        // Shifted steps in a row that nothing blocked. One lands short of the
        // working set's minimizer whatever its length, so on a strictly convex
        // Hessian a second says the shift stands in for dependent rows; each
        // is a gradient step, and `max_iter` of them were taken.
        let mut shifted_steps = 0;
        // The objective at the last prune for a bad factor. A second one before
        // it falls only undoes the steps between them: at a degenerate vertex
        // each let some 15 rows go, and as many steps of length 0 took them back.
        let mut pruned_at: Option<Number> = None;
        // Whether this pass has taken its last correction; see
        // `newton_step_is_left`.
        let mut corrected = false;

        for _iter in 0..opts.max_iter {
            crate::deadline::charge_iteration();
            if crate::deadline::expired() {
                return Ok(cut_off_solution(
                    qp,
                    Some(&x),
                    n_refactor,
                    n_changes,
                    0,
                    false,
                ));
            }
            let active_cons: Vec<usize> = (0..m)
                .filter(|&i| working.constraints[i].is_active())
                .collect();
            let active_bounds: Vec<usize> =
                (0..n).filter(|&i| working.bounds[i].is_active()).collect();
            let k_c = active_cons.len();
            let k_b = active_bounds.len();
            // Rebuilt when an active row is missing from the pattern, and when
            // sentinels outnumber a quarter of it: each keeps its row's
            // dimension and fill in every factorization and back-solve, so on
            // a long run of drops they would eat the saving.
            if !soft_ok
                || !pattern.as_ref().is_some_and(|(pc, pb)| {
                    let held = pc.len() + pb.len();
                    // The subset test first: it is what makes `held ≥ k_c + k_b`.
                    is_sorted_subset(&active_cons, pc)
                        && is_sorted_subset(&active_bounds, pb)
                        && 4 * (held - k_c - k_b) <= held
                })
            {
                pattern = Some((active_cons.clone(), active_bounds.clone()));
            }
            let (pattern_cons, pattern_bounds) = pattern.as_ref().expect("set just above");
            let cons_live: Vec<bool> = pattern_cons
                .iter()
                .map(|&i| working.constraints[i].is_active())
                .collect();
            let bounds_live: Vec<bool> = pattern_bounds
                .iter()
                .map(|&i| working.bounds[i].is_active())
                .collect();
            // Each active row's position in the KKT solution.
            let cons_pos: Vec<(usize, usize)> = pattern_cons
                .iter()
                .zip(&cons_live)
                .enumerate()
                .filter(|(_, (_, live))| **live)
                .map(|(j, (&i, _))| (i, n + j))
                .collect();
            let bounds_pos: Vec<(usize, usize)> = pattern_bounds
                .iter()
                .zip(&bounds_live)
                .enumerate()
                .filter(|(_, (_, live))| **live)
                .map(|(j, (&i, _))| (i, n + pattern_cons.len() + j))
                .collect();
            let compact = pattern_cons.len() == k_c && pattern_bounds.len() == k_b;

            let hx = h_times_x(qp.h, &x);
            let mut rhs = vec![0.0; n + pattern_cons.len() + pattern_bounds.len()];
            for (rhs_i, (hx_i, &g_i)) in rhs[..n].iter_mut().zip(hx.iter().zip(qp.g.iter())) {
                *rhs_i = -(hx_i + g_i);
            }

            // After an unshifted step nothing blocked, the working set — and
            // so the KKT matrix — is the one just factored; only `x`, and with
            // it the right-hand side, moved. Back-solve against that factor
            // instead of factoring the same matrix again. This iteration is
            // almost always the stationary check that reads the multipliers
            // and picks the next drop, so it was half of every drop's cost:
            // gh#1061's warm step QP took 306 factorizations for 156
            // working-set changes.
            let pin_matches = pinned.take().is_some_and(|f| {
                compact
                    && !f.on_k_max
                    && f.cons == active_cons
                    && f.bounds == active_bounds
                    && std::ptr::eq(f.h, qp.h)
                    && std::ptr::eq(f.a, qp.a)
                    && f.n_factor == self.linsol.time_split().n_factor
                    && f.rank_guard_calls == self.linsol.rank_guard_calls()
            });
            // A back-solve that fails falls through to the fresh factor.
            let reused = (std::mem::take(&mut factor_reusable) || pin_matches)
                && self.linsol.has_cached_factor()
                && {
                    let mut solved = rhs.clone();
                    let ok = self.linsol.resolve(&mut solved).is_ok();
                    if ok {
                        rhs = solved;
                    }
                    ok
                };
            let factored = if reused {
                Ok(0.0)
            } else {
                let kkt = assemble_soft_active_set_kkt(
                    qp,
                    pattern_cons,
                    &cons_live,
                    pattern_bounds,
                    &bounds_live,
                );
                self.factorize_with_inertia_control(kkt, &mut rhs, (k_c + k_b) as i32, qp.n, opts)
            };
            let delta = match factored {
                Ok(d) => d,
                // A pattern holding sentinels carries explicit zeros the
                // compact one does not, and those can change what the
                // backend makes of the matrix (`assemble_soft_active_set_kkt`).
                // Whatever the failure, the compact pattern gets the first
                // say, exactly as before gh#1083.
                Err(e) if e.is_recoverable_factorization_failure() && !compact => {
                    soft_ok = false;
                    pattern = None;
                    continue;
                }
                Err(e) if e.is_recoverable_factorization_failure() => {
                    // The active set went rank-deficient: at a degenerate
                    // vertex more binding rows than variables can be linearly
                    // dependent, and numerical drift can let a dependent row
                    // (whose `a·p` should be 0) slip past the ratio test's
                    // `feas_tol`. No H-block shift can repair a rank-deficient
                    // *constraint* block, so the inertia loop just exhausted.
                    // Linear-independence guard: prune the active set to a
                    // maximal independent subset, deactivate the redundant
                    // rows (still satisfied at `x` — they are combinations of
                    // the kept ones), and retry on the next iteration.
                    let (kc, kb) = independent_active_subset(
                        &mut self.linsol,
                        qp,
                        &active_cons,
                        &active_bounds,
                    );
                    // Nothing pruned: retry at the probe's rank before giving up
                    // (gh#1195; `independent_active_subset_at_probe_rank`).
                    let (kc, kb) =
                        if kc.len() == active_cons.len() && kb.len() == active_bounds.len() {
                            independent_active_subset_at_probe_rank(
                                &mut self.linsol,
                                qp,
                                &active_cons,
                                &active_bounds,
                            )
                        } else {
                            (kc, kb)
                        };
                    // Still nothing: a dependency neither test can see.
                    let kc = if kc.len() == active_cons.len() && kb.len() == active_bounds.len() {
                        independent_active_rows_pivoted(qp, &active_cons, &active_bounds)
                            .unwrap_or(kc)
                    } else {
                        kc
                    };
                    if kc.len() == active_cons.len() && kb.len() == active_bounds.len() {
                        return Err(e);
                    }
                    let mut keep_c = vec![false; m];
                    for &i in &kc {
                        keep_c[i] = true;
                    }
                    let mut keep_b = vec![false; n];
                    for &i in &kb {
                        keep_b[i] = true;
                    }
                    for &i in &active_cons {
                        if !keep_c[i] {
                            working.constraints[i] = ConsStatus::Inactive;
                            tabu_cons[i] = true;
                            n_changes += 1;
                            crate::deadline::charge_working_set_change();
                        }
                    }
                    for &i in &active_bounds {
                        if !keep_b[i] {
                            working.bounds[i] = BoundStatus::Inactive;
                            tabu_bounds[i] = true;
                            n_changes += 1;
                            crate::deadline::charge_working_set_change();
                        }
                    }
                    // The pruned rows are not drops to keep: the pattern
                    // restarts from the independent subset, as before gh#1083.
                    pattern = None;
                    just_dropped = None;
                    shifted_steps = 0;
                    continue;
                }
                // The deadline fired inside the factorization: a timeout, and
                // the work done so far is part of it (gh#1061).
                Err(QpError::DeadlineExpired) => {
                    return Ok(cut_off_solution(
                        qp,
                        Some(&x),
                        n_refactor,
                        n_changes,
                        0,
                        false,
                    ));
                }
                Err(e) => return Err(e),
            };
            if !reused {
                n_refactor += 1;
            }
            // A shift the compact matrix may not have needed: the explicit
            // zeros a sentinel pattern carries can move the backend's inertia
            // verdict (`assemble_soft_active_set_kkt`). The compact pattern
            // decides instead.
            if delta > 0.0 && !compact {
                soft_ok = false;
                pattern = None;
                continue;
            }
            if crate::deadline::expired() {
                return Ok(cut_off_solution(
                    qp,
                    Some(&x),
                    n_refactor,
                    n_changes,
                    0,
                    false,
                ));
            }

            let mut p_inf = step_inf_norm(&rhs[..n]);
            if p_inf.is_nan() {
                return Ok(numerical_breakdown(
                    qp,
                    x,
                    working,
                    vec![0.0; m],
                    QpStats {
                        n_working_set_changes: n_changes,
                        n_refactor,
                        time: started.elapsed(),
                        ..Default::default()
                    },
                ));
            }
            let floor = prev_was_null_step && p_inf > NULL_STEP_GAIN * prev_p_inf;
            prev_was_null_step = false;
            prev_p_inf = p_inf;

            // Rate below which a row or bound does not block. Lowered with `p`
            // for a step taken only because the point is no optimum: every
            // component is then below `opt_tol`, and its length is the ratio
            // test's to choose.
            let mut rate_tol = opts.feas_tol;
            let mut lambda = vec![0.0; m + n];
            for &(i, pos) in &cons_pos {
                lambda[i] = rhs[pos];
            }
            for &(j, pos) in &bounds_pos {
                lambda[m + j] = rhs[pos];
            }
            let (kind, slope) = judge_step(
                qp,
                &working,
                &hx,
                &rhs[..n],
                &lambda,
                delta,
                self.linsol.stabilized_columns(),
                opts.opt_tol,
            );
            let hidden = kind != StepKind::RoundOff
                && p_inf <= opts.opt_tol
                && shift_hides_gradient(p_inf, delta, &hx, qp.g);
            let mut stationary =
                !hidden && (p_inf <= opts.opt_tol || floor || kind == StepKind::RoundOff);
            let pruned_here =
                pruned_at.is_some_and(|o| same_to_roundoff(o, quad_objective(qp, &x)));
            if !stationary
                && !pruned_here
                && (hidden || kind == StepKind::BadFactor || shifted_steps == 2)
            {
                let before = working.clone();
                if self.prune_dependent_active(qp, &mut working, &mut n_changes) {
                    mark_dropped(&before, &working, &mut tabu_cons, &mut tabu_bounds);
                    just_dropped = None;
                    shifted_steps = 0;
                    pruned_at = Some(quad_objective(qp, &x));
                    if trace {
                        eprintln!(
                            "[qp] it={_iter} PRUNE bad factor nact={}",
                            active_slot_count(&working)
                        );
                    }
                    pattern = None;
                    if prune_cycle.closes(quad_objective(qp, &x), working_set_key(&working)) {
                        break;
                    }
                    continue;
                }
            }
            if hidden {
                match free_step(&working, &mut rhs[..n]) {
                    Some(len) => {
                        p_inf = len;
                        rate_tol = opts.feas_tol * len.min(1.0);
                    }
                    // Nothing left to move.
                    None => stationary = true,
                }
            }
            if stationary {
                // KKT-stationary for current W. Pick a wrong-sign
                // active row to drop.
                //
                // Tie-breaking rule (§4.4): `AntiCyclingChoice::Bland`
                // picks the lowest-indexed violation (Bland 1977 —
                // guarantees finite termination at the cost of slower
                // convergence); the default `Expand`/`None` picks
                // the largest-magnitude violation (Dantzig's
                // steepest-violation rule — faster but not cycle-
                // free under pathological degeneracy).
                //
                // Scope note: EXPAND (Gill-Murray-Saunders-Wright
                // 1989) governs the *ratio test*, and its τ
                // primal-perturbation machinery is implemented —
                // τ-relaxed blocker selection in `select_blocker`,
                // plus the τ-growth and snap-reset below. It does
                // **not** supply a drop rule, so under
                // `AntiCyclingChoice::Expand` this choice is
                // Dantzig's steepest-violation: correct on every
                // non-cycling problem in the analytical ladder, and
                // the qpOASES default, but not cycle-free on its own.
                // The anti-stall Bland latch (`force_bland`) is what
                // bounds the pathological case.
                //
                // (This comment previously said EXPAND's perturbation
                // machinery had not landed and that `Expand` aliased
                // wholesale to steepest-violation. That was true before
                // c20 and stale after it — the aliasing is specific to
                // the drop rule, not to EXPAND as a whole.)
                let use_bland =
                    force_bland || matches!(opts.anti_cycling, AntiCyclingChoice::Bland);

                let mut worst: Option<(DropTarget, Number)> = None;
                let consider =
                    |worst: &mut Option<(DropTarget, Number)>, target: DropTarget, viol: Number| {
                        if viol <= opts.opt_tol {
                            return;
                        }
                        let take = match *worst {
                            None => true,
                            Some((prev_target, prev_viol)) => {
                                if use_bland {
                                    // Smallest index wins. Compare
                                    // problem-space indices regardless
                                    // of cons-vs-bound; cons indices
                                    // come first.
                                    let new_key = drop_target_key(target);
                                    let prev_key = drop_target_key(prev_target);
                                    new_key < prev_key
                                } else {
                                    viol > prev_viol
                                }
                            }
                        };
                        if take {
                            *worst = Some((target, viol));
                        }
                    };

                // The worst multiplier among the slots put back.
                let mut withheld = 0.0_f64;
                for &(i, pos) in &cons_pos {
                    let lam = rhs[pos];
                    let viol = match working.constraints[i] {
                        ConsStatus::AtLower => lam,
                        ConsStatus::AtUpper => -lam,
                        ConsStatus::Equality => 0.0,
                        ConsStatus::Inactive => unreachable!(),
                    };
                    if undroppable[i] {
                        withheld = withheld.max(viol);
                    } else {
                        consider(&mut worst, DropTarget::Cons(i), viol);
                    }
                }
                for &(i, pos) in &bounds_pos {
                    let lam = rhs[pos];
                    let viol = match working.bounds[i] {
                        BoundStatus::AtLower => lam,
                        BoundStatus::AtUpper => -lam,
                        BoundStatus::Fixed => 0.0,
                        BoundStatus::Inactive => unreachable!(),
                    };
                    if undroppable[m + i] {
                        withheld = withheld.max(viol);
                    } else {
                        consider(&mut worst, DropTarget::Bound(i), viol);
                    }
                }

                if let Some((target, viol)) = worst {
                    shifted_steps = 0;
                    let slot = match target {
                        DropTarget::Cons(i) => {
                            just_dropped = Some(BlockerTarget::Cons(i, working.constraints[i]));
                            working.constraints[i] = ConsStatus::Inactive;
                            i
                        }
                        DropTarget::Bound(i) => {
                            just_dropped = Some(BlockerTarget::Bound(i, working.bounds[i]));
                            working.bounds[i] = BoundStatus::Inactive;
                            m + i
                        }
                    };
                    if trace {
                        eprintln!(
                            "[qp] it={_iter} DROP slot={slot} viol={viol:.3e} obj={:.12e} nact={} pinf={p_inf:.2e} bland={use_bland}",
                            quad_objective(qp, &x),
                            active_slot_count(&working),
                        );
                    }
                    n_changes += 1;
                    crate::deadline::charge_working_set_change();
                    continue;
                }

                if !withheld_is_round_off(withheld, &lambda) {
                    break;
                }
                let mut lambda_g = vec![0.0; m];
                for &(i, pos) in &cons_pos {
                    lambda_g[i] = rhs[pos];
                }
                let mut lambda_x = vec![0.0; n];
                for &(i, pos) in &bounds_pos {
                    lambda_x[i] = -rhs[pos];
                }

                let unbalanced =
                    gradient_is_unbalanced(qp, &hx, &lambda_g, &lambda_x, opts.opt_tol);
                if unbalanced {
                    let before = working.clone();
                    if self.prune_dependent_active(qp, &mut working, &mut n_changes) {
                        mark_dropped(&before, &working, &mut tabu_cons, &mut tabu_bounds);
                        just_dropped = None;
                        shifted_steps = 0;
                        if trace {
                            eprintln!(
                                "[qp] it={_iter} PRUNE no optimum: gradient unbalanced nact={}",
                                active_slot_count(&working)
                            );
                        }
                        pattern = None;
                        if prune_cycle.closes(quad_objective(qp, &x), working_set_key(&working)) {
                            break;
                        }
                        continue;
                    }
                }
                // Independent rows: the step is short, but it is a descent
                // direction, and is taken below.
                let correct = !corrected
                    && !unbalanced
                    && p_inf > opts.opt_tol
                    && newton_step_is_left(qp, &working, &rhs[..n], delta);
                match free_step(&working, &mut rhs[..n]) {
                    Some(_) if correct => corrected = true,
                    Some(len) if unbalanced && delta > 0.0 => {
                        p_inf = len;
                        rate_tol = opts.feas_tol * len.min(1.0);
                    }
                    _ => {
                        return Ok(QpSolution {
                            obj: quad_objective(qp, &x),
                            x,
                            lambda_g,
                            lambda_x,
                            working,
                            status: QpStatus::Optimal,
                            stats: QpStats {
                                n_working_set_changes: n_changes,
                                n_refactor,
                                n_schur_updates: 0,
                                used_phase1: false,
                                time: started.elapsed(),
                                ..Default::default()
                            },
                            unbounded_ray: None,
                        });
                    }
                }
            }

            // Ratio test along p — scan inactive constraints AND
            // inactive bounds. For inactive constraint i, the rate
            // of change of `a_iᵀ x` along p is `a_iᵀ p`.
            let p: Vec<Number> = rhs[..n].to_vec();
            let ap = a_times_x(qp.a, &p, m);
            let ax = a_times_x(qp.a, &x, m);

            // Collect every blocking direction as
            //   (target, ratio, |a·p|).
            // The first pass below populates this list; the second
            // pass selects a winner per the active-cycling rule.
            // For Bland / steepest-violation the selection is the
            // strict-minimum ratio (with index- or step-magnitude
            // tie-break baked into the encounter order); for
            // EXPAND we use a Harris-style two-pass that picks the
            // largest-|a·p| direction among constraints within
            // tolerance of the minimum — this is the "guarantee
            // strict progress at degenerate vertices" half of GMSW
            // EXPAND (Hattingh 1989; Maros 1996 §4.2). The
            // primal-perturbation half (τ-growth + snap-reset) is
            // a follow-up commit.
            let mut tabu = Tabu {
                bounds: &tabu_bounds,
                cons: &tabu_cons,
                p_inf,
                held_out: None,
            };
            rate_tol = rate_tol.max(RATE_PRECISION * p_inf);
            let mut candidates =
                blockers_above(qp, &working, &x, &ax, &p, &ap, Some(tabu), rate_tol);

            // §4.5 companion: a δ-shifted direction is not minimized by
            // the unit step (see `model_step_cap`), so let the ratio test
            // run out to the model's own minimizer along `p`.
            let no_newton_step = delta > 0.0 || kind == StepKind::BadFactor;
            let model_cap = model_step_cap(
                qp.h,
                qp.g,
                &hx,
                &p,
                slope,
                no_newton_step,
                kind,
                &working.bounds,
            );
            let alpha_cap = drift_step_cap(
                qp,
                &working,
                &p,
                &a_times_x(qp.a, &p, qp.m),
                None,
                model_cap,
                opts.feas_tol,
            );

            // The slot dropped last cannot block this step; if it does, see
            // `judge_reblock`.
            let reblock = just_dropped.take().and_then(|t| {
                let slot = blocker_slot(t, m);
                candidates
                    .iter()
                    .find(|c| c.0 == t)
                    .map(|c| (t, slot, judge_reblock(qp, slot, c.2, p_inf, alpha_cap)))
            });
            let mut held_out = None;
            match reblock {
                Some((_, slot, Reblock::HoldOut)) => {
                    candidates.retain(|c| blocker_slot(c.0, m) != slot);
                    held_out = Some(slot);
                }
                Some((target, slot, Reblock::PutBack)) => {
                    match target {
                        BlockerTarget::Cons(i, side) => working.constraints[i] = side,
                        BlockerTarget::Bound(i, side) => working.bounds[i] = side,
                    }
                    undroppable[slot] = true;
                    if trace {
                        eprintln!("[qp] it={_iter} KEEP slot={slot}: its multiplier was round-off");
                    }
                    n_changes += 1;
                    crate::deadline::charge_working_set_change();
                    continue;
                }
                None => {}
            }
            tabu.held_out = held_out;

            let (mut alpha, mut blocker) =
                select_blocker(&candidates, opts, expand_tol, force_bland, alpha_cap);
            alpha = unblocked_unbounded_step(&candidates, model_cap, alpha);
            if let Some(tol) = long_step_rate_tol(alpha, rate_tol, opts.feas_tol) {
                candidates = blockers_above(qp, &working, &x, &ax, &p, &ap, Some(tabu), tol);
                (alpha, blocker) =
                    select_blocker(&candidates, opts, expand_tol, force_bland, alpha_cap);
            }
            // Only where the F2 certificate below would fire, so no other
            // step changes: re-ask "does anything block?" per unit of `p`.
            if candidates.is_empty()
                && no_newton_step
                && opts.certify_recession_ray
                && (!alpha.is_finite() || ray_is_unbounded_descent(qp.h, qp.g, &x, &p))
            {
                candidates = direction_scaled_blockers(
                    qp,
                    &working,
                    &x,
                    &ax,
                    &p,
                    &ap,
                    Some(tabu),
                    opts.feas_tol,
                );
                if !candidates.is_empty() {
                    (alpha, blocker) =
                        select_blocker(&candidates, opts, expand_tol, force_bland, alpha_cap);
                }
            }

            // F2(a): certified unboundedness on the active-set path. An
            // empty candidate list means NO inactive row or bound blocks
            // along `+p` (and `ray_keeps_active_rows` that `p` lies in the
            // active constraints' null space), so `+p` is feasible for every
            // step length — a recession ray if it is also zero-curvature and
            // descent.
            // We only reach for this when the inertia shift fired
            // (`delta > 0`, i.e. the reduced Hessian was singular on the
            // active null space) or should have (`StepKind::BadFactor`); a PD
            // reduced Hessian gives a finite Newton step and never trips here.
            // Without this the loop
            // takes unbounded full steps until `MaxIter` (δ discarded).
            //
            // F2(b) is the negative-curvature sibling: `alpha_cap` is
            // infinite exactly when the model falls forever along `p`, and
            // `select_blocker` only returns it when nothing blocks — the
            // same recession-ray certificate with `pᵀHp < 0` in place of
            // `Hp = 0`. `ray_is_unbounded_descent` cannot see that case (it
            // demands zero curvature, correctly, since it also serves the
            // PSD paths), so it is checked separately below.
            //
            // Both are suppressed by `certify_recession_ray = false`, which
            // asks for a point rather than a verdict (gh #423); the α clamp
            // below then turns the unblocked direction into the δ-shifted
            // proximal step and the loop carries on.
            let certified = candidates.is_empty()
                && no_newton_step
                && opts.certify_recession_ray
                && (!alpha.is_finite() || ray_is_unbounded_descent(qp.h, qp.g, &x, &p))
                && ray_keeps_active_rows(qp, &working, &p, &ap);
            let ray = if certified {
                Some(p.clone())
            } else if opts.certify_recession_ray
                && may_contain_a_ray(&p, delta, &hx, qp.g, &candidates)
            {
                let skip = self.linsol.stabilized_columns();
                let mut r = vec![0.0; rhs.len()];
                r[..n].copy_from_slice(&ray_refinement_rhs(&p, delta, skip));
                self.linsol.resolve(&mut r).ok().map(|()| r).and_then(|r| {
                    recession_ray(qp, &working, &x, &ax, &r[..n], tabu, opts.feas_tol)
                })
            } else {
                None
            };
            if let Some(ray) = ray {
                return Ok(QpSolution {
                    obj: Number::NEG_INFINITY,
                    x,
                    lambda_g: vec![0.0; m],
                    lambda_x: vec![0.0; n],
                    working,
                    status: QpStatus::Unbounded,
                    stats: QpStats {
                        n_working_set_changes: n_changes,
                        n_refactor,
                        n_schur_updates: 0,
                        used_phase1: false,
                        time: started.elapsed(),
                        ..Default::default()
                    },
                    unbounded_ray: Some(ray),
                });
            }

            if alpha < 0.0 {
                alpha = 0.0;
            }
            if !alpha.is_finite() {
                // The δ-shifted proximal step. Reached either when
                // `certify_recession_ray` declined the F2 return just above,
                // or — in principle unreachably, since an infinite
                // `alpha_cap` survives `select_blocker` only with an empty
                // candidate list — if a NaN ratio ever gets here; clamping
                // beats propagating a non-finite iterate.
                alpha = 1.0;
            }

            // A genuine step changes the iterate, so the null space of the
            // active set moves and the rank-tabu list (built at the prior
            // stationary vertex) no longer applies — lift it so legitimately
            // independent rows can re-enter. Degenerate `α ≈ 0` pivots leave
            // the vertex fixed, so the tabu persists and keeps breaking the
            // prune→re-add cycle.
            if alpha > opts.feas_tol {
                tabu_cons.iter_mut().for_each(|t| *t = false);
                tabu_bounds.iter_mut().for_each(|t| *t = false);
            }
            if let Some(slot) = held_out {
                if slot < m {
                    tabu_cons[slot] = true;
                } else {
                    tabu_bounds[slot - m] = true;
                }
            }
            if alpha * p_inf > opts.feas_tol {
                undroppable.fill(false);
            }

            if trace && blocker.is_none() {
                eprintln!(
                    "[qp] it={_iter} NOBLOCK alpha={alpha:.3e} pinf={p_inf:.3e} obj={:.12e} nact={} ncand={} delta={delta:.1e}",
                    quad_objective(qp, &x),
                    active_slot_count(&working),
                    candidates.len()
                );
            }
            for (xi, &pi) in x.iter_mut().zip(p.iter()) {
                *xi += alpha * pi;
            }

            // Only an unshifted Newton step lands on the working set's
            // minimizer; a δ-shifted one is a proximal step, and the next one
            // from where it lands is no round-off. Arming the guard on it
            // stopped a gh#1042 elastic pass short at `‖p‖∞ = 4.4e-4`.
            prev_was_null_step = blocker.is_none() && delta == 0.0;
            shifted_steps = if blocker.is_none() && delta > 0.0 {
                shifted_steps + 1
            } else {
                0
            };
            // The same condition leaves the working set, and so the factor,
            // unchanged for the next iteration.
            factor_reusable = prev_was_null_step;
            if let Some(blk) = blocker {
                match blk {
                    BlockerTarget::Bound(i, status) => {
                        match status {
                            BoundStatus::AtLower => x[i] = qp.xl[i],
                            BoundStatus::AtUpper => x[i] = qp.xu[i],
                            _ => unreachable!(),
                        }
                        working.bounds[i] = status;
                    }
                    BlockerTarget::Cons(i, status) => {
                        // No primal snap: `α` was chosen so that
                        // a_iᵀ (x + α p) is exactly at the boundary
                        // by construction.
                        working.constraints[i] = status;
                    }
                }
                if trace {
                    let slot = match blk {
                        BlockerTarget::Bound(i, _) => m + i,
                        BlockerTarget::Cons(i, _) => i,
                    };
                    eprintln!(
                        "[qp] it={_iter} ADD  slot={slot} alpha={alpha:.3e} obj={:.12e} nact={} pinf={p_inf:.2e}",
                        quad_objective(qp, &x),
                        active_slot_count(&working),
                    );
                }
                n_changes += 1;
                crate::deadline::charge_working_set_change();
            }

            // EXPAND τ growth / hard reset. Per Gill-Murray-
            // Saunders-Wright 1989 §3, τ only grows when a
            // constraint actually blocked (α < 1 with a blocker
            // picked). Growing on every iteration regardless
            // (PR #50 review C5) unnecessarily forces the hard
            // reset on non-degenerate problems. No-op when
            // `anti_cycling != Expand` (select_blocker ignores τ).
            if matches!(opts.anti_cycling, AntiCyclingChoice::Expand) && blocker.is_some() {
                expand_tol += opts.expand_tol_growth;
            }
            if expand_tol > opts.expand_tol_max {
                // Cycling-protection hard reset: snap every
                // active-bound primal exactly to its bound to
                // clean out accumulated τ-relaxation drift.
                for (i, &status) in working.bounds.iter().enumerate() {
                    match status {
                        BoundStatus::AtLower | BoundStatus::Fixed => x[i] = qp.xl[i],
                        BoundStatus::AtUpper => x[i] = qp.xu[i],
                        BoundStatus::Inactive => {}
                    }
                }
                expand_tol = opts.expand_tol_initial;
            }

            // Anti-stall monitor: latch into Bland's rule once the
            // objective stops improving for `stall_limit` consecutive
            // iterations. Uses a relative-plus-absolute improvement test
            // so it is scale-invariant (the elastic phase-1 objective is
            // ~γ·infeasibility, often 1e7+). Once latched it stays
            // latched; Bland then guarantees finite termination.
            //
            // With `max_stall_iters` set the count runs on past the latch,
            // and a pass that reaches it ends here as on `max_iter` (gh#1195).
            if !force_bland || opts.max_stall_iters.is_some() {
                let obj_now = quad_objective(qp, &x);
                // The first iteration sets the reference. Written as a
                // comparison against `best_obj = +∞` this was
                // `obj < ∞ − ∞ = NaN`, false on every iteration: `best_obj`
                // never left `+∞`, and the latch fired on the 50th
                // blocking step of every solve, progress or not (gh#1061).
                // Bland has no EXPAND floor, so from there each pivot at a
                // degenerate vertex was a literal `α = 0`: a 50-variable,
                // 100-row cone that EXPAND leaves in ~140 changes ran
                // 100 000 at `x = 0`.
                let improved =
                    !best_obj.is_finite() || obj_now < best_obj - 1e-9 * best_obj.abs() - 1e-12;
                if improved {
                    best_obj = obj_now;
                    stall_iters = 0;
                } else {
                    stall_iters += 1;
                    if stall_iters >= STALL_LIMIT {
                        force_bland = true;
                    }
                    if opts.max_stall_iters.is_some_and(|k| stall_iters >= k) {
                        if trace {
                            eprintln!(
                                "[qp] stalled: {stall_iters} iterations without improving on \
                                 obj={best_obj:.12e}; pass ends (max_stall_iters)"
                            );
                        }
                        break;
                    }
                }
            }
        }

        Ok(QpSolution {
            obj: quad_objective(qp, &x),
            x,
            lambda_g: vec![0.0; m],
            lambda_x: vec![0.0; n],
            working,
            status: QpStatus::MaxIter,
            stats: QpStats {
                n_working_set_changes: n_changes,
                n_refactor,
                n_schur_updates: 0,
                used_phase1: false,
                time: started.elapsed(),
                ..Default::default()
            },
            unbounded_ray: None,
        })
    }

    /// Build a cold-start `(x, working)` for [`Self::solve_general`].
    /// Solves the equality-relaxed KKT (only rows with `bl == bu`
    /// participate). Returns `Ok(None)` when the resulting `x`
    /// violates an inequality row or variable bound — the caller
    /// (typically [`Self::solve_general`]) then dispatches to the
    /// §4.3 elastic mode.
    fn cold_general_initial(
        &mut self,
        qp: &QpProblem,
        opts: &QpOptions,
        n_refactor: &mut u32,
    ) -> Result<Option<(Vec<Number>, WorkingSet)>, QpError> {
        let n = qp.n;
        let m = qp.m;

        let eq_rows: Vec<usize> = (0..m).filter(|&i| qp.bl[i] == qp.bu[i]).collect();
        let eq_targets: Vec<Number> = eq_rows.iter().map(|&r| qp.bl[r]).collect();

        // Factor the equality block `[H Aᵀ_eq; A_eq 0]`. If the
        // equalities are rank-deficient — redundant rows, the
        // degenerate case a pure interior-point method hands the
        // LP-crossover bridge — the saddle KKT is singular and no
        // §4.5 H-block shift can rescue a rank-deficient *constraint*
        // block (the shift exhausts and reports a recoverable failure).
        // Linear-independence guard: prune the equalities to a maximal
        // independent subset and retry once. A dropped row is a linear
        // combination of the kept ones, so at the constraint-consistent
        // cold point it is automatically satisfied — the feasible set is
        // unchanged, only the rank deficiency is removed.
        // The prune is a *loop*, not a single retry. `independent_active_subset`
        // is a numerical rank test, and its answer depends on the shift the
        // factorization settled at — so a subset it called independent at one δ
        // can be rejected at the next. Pruning 4 equality rows to 2 and
        // factoring those 2 hit exactly that: the retry's own masked-deficiency
        // guard found only 1 of them independent, and the single-shot `?`
        // turned a solvable QP into a hard `LinearSolverFailure` for the user.
        //
        // Iterate while the subset keeps shrinking (so termination is
        // guaranteed — it is a strictly decreasing set), and if it still will
        // not factor, return `Ok(None)`. That is this function's existing
        // "fall through to elastic mode" signal, and elastic is precisely the
        // general recovery for a cold start that cannot be formed. An `Err`
        // here is the one outcome that helps nobody: the caller has a
        // perfectly good next thing to try.
        let mut rows: Vec<usize> = eq_rows.clone();
        let mut targets: Vec<Number> = eq_targets.clone();
        let (x, kept_eq): (Vec<Number>, Vec<usize>) = loop {
            match self.factor_pinned_primal(qp, &rows, &targets, &[], &[], opts) {
                Ok(x) => break (x, rows),
                Err(e) if e.is_recoverable_factorization_failure() => {
                    let (kept, _) = independent_active_subset(&mut self.linsol, qp, &rows, &[]);
                    if kept.len() >= rows.len() {
                        // Not shrinking: either genuinely full rank (so the
                        // failure is something this guard cannot repair) or the
                        // rank test disagrees with the factorization. Either
                        // way, hand it to elastic rather than to the user.
                        return Ok(None);
                    }
                    targets = kept.iter().map(|&r| qp.bl[r]).collect();
                    rows = kept;
                }
                Err(e) => return Err(e),
            }
        };
        *n_refactor += 1;

        // Row feasibility check — any violation routes the caller to
        // elastic mode.
        let ax = a_times_x(qp.a, &x, m);

        // Equality rows first. Every equality was *pinned* in the KKT
        // above, so the kept ones are satisfied by construction and
        // this costs nothing — but the rank guard may have PRUNED
        // some, and a pruned equality is only satisfied if it is both
        // linearly dependent on the kept ones *and consistent* with
        // them. Contradictory equalities (`x₀+x₁ = 1` and `x₀+x₁ = 3`)
        // are exactly the dependent-but-inconsistent case: the guard
        // prunes one, `x` satisfies the survivor, and the pruned row
        // is violated by 2.
        //
        // This loop used to `continue` past every `bl == bu` row, so
        // that violation was never seen: the caller took the returned
        // point as feasible, ran phase-2 on an infeasible iterate, and
        // reported `NumericalError` instead of routing to the elastic
        // phase-1 that would have certified the QP infeasible.
        //
        // It stayed hidden because the homotopy masked it — the path
        // reached `t = 1`, the corrector's own warm-start pre-check
        // caught the bad point, and elastic got its chance anyway. Only
        // the *seedless* cold route reaches this loop with a pruned
        // equality, and before #413 added a seeded retry nothing
        // exercised it on an infeasible model.
        for i in 0..m {
            if qp.bl[i] != qp.bu[i] {
                continue;
            }
            if (ax[i] - qp.bl[i]).abs() > opts.feas_tol {
                return Ok(None);
            }
        }

        for i in 0..m {
            if qp.bl[i] == qp.bu[i] {
                continue;
            }
            if qp.bl[i] > NLP_LOWER_BOUND_INF && ax[i] < qp.bl[i] - opts.feas_tol {
                return Ok(None);
            }
            if qp.bu[i] < NLP_UPPER_BOUND_INF && ax[i] > qp.bu[i] + opts.feas_tol {
                return Ok(None);
            }
        }
        for (i, &xi) in x.iter().enumerate() {
            if qp.xl[i] > NLP_LOWER_BOUND_INF && xi < qp.xl[i] - opts.feas_tol {
                return Ok(None);
            }
            if qp.xu[i] < NLP_UPPER_BOUND_INF && xi > qp.xu[i] + opts.feas_tol {
                return Ok(None);
            }
        }

        // Build the working set: equalities always active; rows /
        // bounds exactly at their boundary value snapped to active.
        let mut working = WorkingSet::cold(n, m);
        let mut kept_eq_flag = vec![false; m];
        for &r in &kept_eq {
            kept_eq_flag[r] = true;
        }
        for (i, c) in working.constraints.iter_mut().enumerate() {
            if qp.bl[i] == qp.bu[i] {
                if kept_eq_flag[i] {
                    *c = ConsStatus::Equality;
                }
                // A redundant equality dropped by the rank-repair guard
                // stays Inactive: the ratio test skips `bl == bu` rows,
                // so it never re-enters the working set, and it remains
                // satisfied as a combination of the kept equalities.
            } else if qp.bl[i] > NLP_LOWER_BOUND_INF && (ax[i] - qp.bl[i]).abs() <= opts.feas_tol {
                *c = ConsStatus::AtLower;
            } else if qp.bu[i] < NLP_UPPER_BOUND_INF && (ax[i] - qp.bu[i]).abs() <= opts.feas_tol {
                *c = ConsStatus::AtUpper;
            }
        }
        for (i, status) in working.bounds.iter_mut().enumerate() {
            let l = qp.xl[i];
            let u = qp.xu[i];
            let l_finite = l > NLP_LOWER_BOUND_INF;
            let u_finite = u < NLP_UPPER_BOUND_INF;
            if l_finite && u_finite && (l - u).abs() <= opts.feas_tol {
                *status = BoundStatus::Fixed;
            } else if l_finite && (x[i] - l).abs() <= opts.feas_tol {
                *status = BoundStatus::AtLower;
            } else if u_finite && (x[i] - u).abs() <= opts.feas_tol {
                *status = BoundStatus::AtUpper;
            }
        }

        Ok(Some((x, working)))
    }

    /// Feasibility audit (M5) + elastic repair, applied to whatever a
    /// solve path produced.
    ///
    /// A solve that converged to a constraint-violating point and labelled
    /// it `Optimal` is a wrong answer, however it got there. Two routes
    /// reach that state: the warm-start inner loop steps with a zero-RHS
    /// active-set system, so caller-marked-active residuals are frozen and
    /// an `Inactive` equality can never enter the working set; and the
    /// cold fast paths never run that loop at all, so an inconsistent
    /// equality system passes straight through them.
    ///
    /// On violation, recover through elastic mode. `solve_elastic`
    /// recurses through `solve_general` / `solve_general_schur` *directly*,
    /// bypassing `solve`, and seeds a slack-feasible augmented problem —
    /// so the recursive solve is never re-audited and the recovery cannot
    /// loop.
    fn audit_and_repair(
        &mut self,
        qp: &QpProblem,
        sol: QpSolution,
        opts: &QpOptions,
    ) -> Result<QpSolution, QpError> {
        // Row-scaled (gh#1219 §3.3), as every other feasibility gate on a
        // solved point in this file already was: a backward-stable solve
        // leaves `|aᵢᵀx − bᵢ|` at the round-off of row `i`'s largest term, so
        // an absolute `feas_tol` sent a correct optimum on a large-coefficient
        // row to the repin and, failing that, to elastic.
        if !matches!(sol.status, QpStatus::Optimal)
            || point_is_feasible_scaled(qp, &sol.x, opts.feas_tol)
        {
            return Ok(sol);
        }
        // Cheapest repair first: move the point back onto the working set it
        // converged on (gh#974). The loop steps with a zero right-hand side, so
        // round-off and EXPAND's deliberate overshoot (up to its τ per step)
        // accumulate: NETLIB `SHARE1B` phase-2 from a feasible simplex vertex
        // reached the right objective, `−76589.3186`, at 1.8e-6 of violation
        // built up over 180 steps. Sending that to elastic cost several solves
        // and ended in a false `Unbounded` further away (5.5e3). `solve_general*`
        // bypass this audit, so this cannot recurse, and a repair that does not
        // land feasible and `Optimal` falls through to elastic exactly as before.
        // Whichever point is returned below, the audited solve and a repin
        // that did not land were both run, and are charged to it (gh#1042).
        let mut spent = sol.stats.clone();
        if let Some(repaired) = self.repin_and_resolve(qp, &sol, opts, &mut spent)? {
            return Ok(repaired);
        }
        // Never-regress on the recovery. Elastic phase-1 is a *repair* for a
        // solve that converged to a constraint-violating point, but it is not
        // guaranteed to land somewhere better, and when it does not the
        // substitution is destructive: on Maros-Meszaros `QADLITTL` (optimum
        // 480319) the audited iterate sits at 500918 with a small violation,
        // and the elastic result that replaced it was 8.07 — the elastic seed
        // (origin projected into the box), essentially no answer at all. The
        // symptom from outside was a *larger* `max_iter` producing a far worse
        // objective, because only the bigger budget got far enough to reach
        // `Optimal` and trip this audit.
        //
        // Keep whichever point is less infeasible. Elastic still wins whenever
        // it does its job — driving the slacks out — which is the case this
        // path exists for.
        let before = max_violation(qp, &sol.x);
        let mut repaired = self.solve_elastic(qp, opts)?;
        let after = max_violation(qp, &repaired.x);
        if after <= before {
            // NOTE (gh#958): a repair that is "no worse" is not necessarily
            // feasible, and this returns it with whatever status
            // `solve_elastic` gave it — `Optimal` included, at a point the
            // audit three lines up measured as violating the constraints. On
            // gh#958's QP that was `Optimal` at `max(Gx − h) = 3.5e-3`.
            // `pounce-convex` re-derives its own verdict and saw through it;
            // the SQP outer loop and every direct `pounce-qp` caller do not.
            //
            // Demoting on `!point_is_feasible(qp, &repaired.x, opts.feas_tol)`
            // is NOT the fix, and was tried: this path's whole reason for
            // existing is the near-miss, and `sqp_near_solution_start.rs`
            // is the case — HS071 started at `x* + 1e-6·e₁` lands here with a
            // step-QP point missing `feas_tol` by a factor of two (1.95e-9
            // against 1e-9) on a QP with points feasible to slack 1.66, and
            // the absolute test turns that into `QpIterationLimit` at
            // iteration 0. Telling a hair's-breadth miss from `3.5e-3` needs a
            // scale-relative feasibility test, which is a change of its own
            // with its own measurement — not a rider on this one. The gh#958
            // fixes in `schur.rs` mean this model no longer reaches here at
            // all; the gap is real and recorded, not closed.
            repaired.stats.add_work(&spent);
            return Ok(repaired);
        }
        // Repair regressed feasibility: keep the audited point, but do not
        // dress it up as `Optimal` — it violates constraints, which is exactly
        // what the audit established.
        let mut kept = sol;
        kept.status = QpStatus::MaxIter;
        spent.add_work(&repaired.stats);
        kept.stats.set_work(&spent);
        Ok(kept)
    }

    /// `x`, moved the least distance that puts the working set's own rows and
    /// bounds exactly on their targets — or `None` when they already are, or
    /// when that move would leave any other row or bound further out than `x`
    /// already is (gh#974).
    ///
    /// The Schur loop steps with a zero right-hand side on the active rows, so
    /// every step's residual on them stays in the iterate, and the drift cap
    /// (see [`drift_step_cap`]) deliberately lets it reach `feas_tol`. At an
    /// optimum that residual multiplies the rows' multipliers in the
    /// complementarity measure: on gh#974's generator seeds 7 and 66, active
    /// rows 1e-9 off their bounds with multipliers of 10–60 left
    /// complementarity at 6.5e-8 and 3.3e-8, and a correct optimum was
    /// reported `optimal_inaccurate`. On Maros-Meszaros `QSCFXM1` the same
    /// drift fed the rest of the solve: unpolished, every attempt ends at the
    /// cycle guard with complementarity 4e-5 (`MaxIter`, 195 s); polished, the
    /// first attempt certifies `Optimal` in 67 s. The projection solves one pinned KKT with
    /// `H = I`, so it moves `x` by no more than the residual; the caller takes
    /// one more iteration from the moved point so the multipliers it reports
    /// are the ones that belong to it (returning them unchanged left seed 7's
    /// dual residual at 2.1e-7).
    fn polish_onto_working_set(
        &mut self,
        qp: &QpProblem,
        x: &[Number],
        working: &WorkingSet,
        opts: &QpOptions,
    ) -> Option<Vec<Number>> {
        let ax = a_times_x(qp.a, x, qp.m);
        let mut resid: Number = 0.0;
        for i in 0..qp.m {
            let target = match working.constraints[i] {
                ConsStatus::AtLower | ConsStatus::Equality => qp.bl[i],
                ConsStatus::AtUpper => qp.bu[i],
                ConsStatus::Inactive => continue,
            };
            resid = resid.max((ax[i] - target).abs());
        }
        for j in 0..qp.n {
            let target = match working.bounds[j] {
                BoundStatus::AtLower | BoundStatus::Fixed => qp.xl[j],
                BoundStatus::AtUpper => qp.xu[j],
                BoundStatus::Inactive => continue,
            };
            resid = resid.max((x[j] - target).abs());
        }
        if resid <= 1e-3 * opts.feas_tol {
            return None;
        }
        let (h_id, g_proj) = projection_objective(x);
        let qp_proj = QpProblem {
            h: &h_id,
            g: &g_proj,
            hessian_inertia: HessianInertia::Psd,
            ..*qp
        };
        match self.pin_working_set(&qp_proj, working, opts) {
            Ok((y, _)) if max_violation(qp, &y) <= max_violation(qp, x) => Some(y),
            _ => None,
        }
    }

    /// [`Self::audit_and_repair`]'s first recovery: project `sol.x` onto the
    /// rows and bounds of `sol.working`, and if that point is feasible, re-solve
    /// warm from it. `None` when that does not produce a feasible `Optimal`.
    fn repin_and_resolve(
        &mut self,
        qp: &QpProblem,
        sol: &QpSolution,
        opts: &QpOptions,
        spent: &mut QpStats,
    ) -> Result<Option<QpSolution>, QpError> {
        // Least-change correction, not a re-solve: `min ½‖y − x‖²` over the
        // working set's rows, i.e. the pinned KKT with `H = I`, `g = −x`.
        // Pinning with the problem's own `H` determines the point only at a
        // vertex; on `lp_degen2` phase-2 stopped with 385 rows active for
        // `n = 473`, `H = 0` left the pinned KKT singular, and the shift the
        // factorization settled on put the "repaired" point 4.4e8 off.
        let (h_id, g_proj) = projection_objective(&sol.x);
        let qp_proj = QpProblem {
            h: &h_id,
            g: &g_proj,
            hessian_inertia: HessianInertia::Psd,
            ..*qp
        };
        let (x, working) = match self.pin_working_set(&qp_proj, &sol.working, opts) {
            Ok(p) => p,
            Err(QpError::DeadlineExpired) => return Err(QpError::DeadlineExpired),
            Err(_) => return Ok(None),
        };
        // The projection makes the working set's rows exact; rows outside it
        // that the drift pushed past their bound are still past it. Pin those
        // too and project again — the same repair a warm-start hint gets, run
        // on the projection problem.
        //
        // Both this and the acceptance below measure feasibility against each
        // row's own scale (see `point_is_feasible_scaled`), not the absolute
        // `feas_tol` that sent the point here. A row the rank prune dropped as
        // dependent is satisfied only to the round-off of the combination that
        // implies it, and that round-off grows with the terms that cancel:
        // `lp_degen2`'s projected point sat 3.0e-9 off in absolute terms, which
        // no amount of re-pinning moves, and phase-2 had already reached the
        // optimum. Without this the point went to elastic and spent 600 s.
        let (x, working) = if point_is_feasible_scaled(qp, &x, opts.feas_tol) {
            (x, working)
        } else {
            match self.repair_pinned_hint(&qp_proj, &x, &working, opts, DRIFT_REPAIR_MAX_ROUNDS) {
                Some(p) => p,
                None => return Ok(None),
            }
        };
        let ws = QpWarmStart {
            x,
            lambda_g: vec![0.0; qp.m],
            lambda_x: vec![0.0; qp.n],
            working,
        };
        let out = if opts.use_schur_updates {
            self.solve_general_schur(qp, Some(&ws), opts)
        } else {
            self.solve_general(qp, Some(&ws), opts)
        };
        match out {
            Ok(r)
                if r.status == QpStatus::Optimal
                    && point_is_feasible_scaled(qp, &r.x, opts.feas_tol) =>
            {
                let mut r = r;
                r.stats.n_working_set_changes += sol.stats.n_working_set_changes;
                r.stats.n_refactor += sol.stats.n_refactor;
                Ok(Some(r))
            }
            Err(QpError::DeadlineExpired) => Err(QpError::DeadlineExpired),
            // The re-solve ran and its point is discarded; the caller charges
            // its work to whatever it returns instead (gh#1042).
            Ok(r) => {
                spent.add_work(&r.stats);
                Ok(None)
            }
            Err(_) => Ok(None),
        }
    }

    /// l1-elastic mode — §4.3, with **consistent redundant equality rows
    /// taken out first** (gh#971).
    ///
    /// The reformulation gives every row its own slack pair, so a row that is
    /// a linear combination of other equality rows no longer makes the KKT
    /// matrix singular — the rank guards the other paths rely on never fire.
    /// What it leaves instead is a multiplier with a null space: stationarity
    /// only sees `Aᵀλ`, so `λ + t·w` for any `w ∈ null(Aᵀ)` is equally
    /// stationary, and the only thing bounding `t` is the slack pairs' own
    /// multipliers, `|λᵢ| ≤ γ`. The active-set pivots walk `λ` along that
    /// direction until a row hits `±γ` — `±1e6` at the default — where a slack
    /// goes degenerate and the recovered point misses `Ax = b` by the round-off
    /// of `Aᵀλ` at that magnitude. On the issue's QP (row 3 = row 1 + row 2)
    /// that was `λ = (1e6, 1e6, −1e6)`, `|Ax − b| = 3.1e-6`, and
    /// `Solved_To_Acceptable_Level`, while the same engine on the two
    /// independent rows returned `Optimal` with `|λ| ≈ 1`.
    ///
    /// So rank-reveal the equality rows here — the same guard
    /// `cold_general_initial` applies — and run elastic on a maximal
    /// independent subset. A dropped row gets `λ = 0` and stays `Inactive`,
    /// the convention every other prune in this file already uses.
    ///
    /// Dropping a row is only exact when it is *consistent* with the kept
    /// ones, and that is not something the rank test can see: `x₀ + x₁ = 1`
    /// and `x₀ + x₁ = 3` are dependent too. So a pruned result is accepted
    /// only if it satisfies every dropped row; otherwise the full-row elastic
    /// solve runs exactly as before, and it — not this shortcut — owns the
    /// infeasibility verdict.
    ///
    /// #973 also carried a warm "polish" for when the reduced elastic solve
    /// stalled at `MaxIter` while the full-row one landed. The stall was a
    /// Schur-path defect — an active pin driven past `feas_tol` by an
    /// amplified step, repaired in `solve_general_schur` — and with it fixed the
    /// polish was reached by none of the issue generator's 200 seeds, so it is
    /// gone rather than kept as an untested branch.
    fn solve_elastic(&mut self, qp: &QpProblem, opts: &QpOptions) -> Result<QpSolution, QpError> {
        self.solve_elastic_seeded(qp, opts, None)
    }

    /// [`Self::solve_elastic`], with the phase-1 seeded at `seed` (projected
    /// into the variable box) instead of at the origin; see
    /// [`Self::solve_elastic_rows`].
    fn solve_elastic_seeded(
        &mut self,
        qp: &QpProblem,
        opts: &QpOptions,
        seed: Option<&[Number]>,
    ) -> Result<QpSolution, QpError> {
        let mut spent = QpStats::default();
        if let Some(sol) = self.solve_pruned(
            qp,
            opts,
            |s, q, o| s.solve_elastic_rows(q, o, seed),
            &mut spent,
        )? {
            return Ok(sol);
        }
        let mut sol = self.solve_elastic_rows(qp, opts, seed)?;
        sol.stats.add_work(&spent);
        Ok(sol)
    }

    /// Run `inner` on `qp` with its linearly dependent equality rows taken
    /// out, and hand the answer back in `qp`'s row space — or `Ok(None)` when
    /// there is nothing to drop or the reduced answer cannot be trusted for
    /// the full row set, in which case the caller runs `inner` on `qp` itself.
    ///
    /// "Trusted" is the consistency gate: an `Optimal` / `Unbounded` reduced
    /// answer must satisfy every dropped row. `Infeasible` needs no check — a
    /// subset of the rows admitting no point proves the full set admits
    /// none — and a timeout claims nothing and must not start a second solve.
    ///
    /// A reduced run that is not decisive still did its work: it is added to
    /// `spent`, for the caller to charge to the full-row solve it runs next
    /// (gh#1042). A decisive one carries its own counts out.
    fn solve_pruned(
        &mut self,
        qp: &QpProblem,
        opts: &QpOptions,
        mut inner: impl FnMut(&mut Self, &QpProblem, &QpOptions) -> Result<QpSolution, QpError>,
        spent: &mut QpStats,
    ) -> Result<Option<QpSolution>, QpError> {
        let Some(pruned) = PrunedEqualities::build(&mut self.linsol, qp) else {
            return Ok(None);
        };
        let qp_red = pruned.problem(qp);
        let mut red = inner(self, &qp_red, opts)?;
        let decisive = match red.status {
            QpStatus::Infeasible => true,
            QpStatus::Optimal | QpStatus::Unbounded => {
                pruned.dropped_rows_hold(qp, &red.x, opts.feas_tol)
            }
            // Cut off: no second solve, but the reduced run's own status (a
            // per-pass `MaxIter`, a `NumericalFailure`) is no verdict on `qp`.
            status if crate::deadline::cut_off(status) => {
                red.status = crate::deadline::cut_off_status();
                true
            }
            _ => false,
        };
        if !decisive {
            spent.add_work(&red.stats);
            return Ok(None);
        }
        Ok(Some(pruned.expand(qp, red)))
    }

    /// l1-elastic mode — §4.3. Builds an
    /// [`ElasticReformulation`], seeds the augmented problem so
    /// the elastic slacks absorb any infeasibility at the initial
    /// `x`, and routes the augmented problem through
    /// [`Self::solve_general`] via the standard warm-start path.
    /// Unpacks the augmented solution into the original variable
    /// space and reports `QpStatus::Infeasible` when residual
    /// slacks exceed `feas_tol`.
    ///
    /// `seed` replaces the origin as the point the elastic slacks are
    /// measured from (gh#1206 B7): a warm start whose pinned point is
    /// infeasible — the hint repair having given up — is still near a
    /// feasible point, and every row it pins is at its boundary there, so
    /// [`ElasticReformulation::initial_seed`] puts those rows back in the
    /// working set and the slacks only have to absorb the violated rows. The
    /// origin is kept as a recovery seed below, so nothing the cold seed
    /// could reach is lost.
    fn solve_elastic_rows(
        &mut self,
        qp: &QpProblem,
        opts: &QpOptions,
        seed: Option<&[Number]>,
    ) -> Result<QpSolution, QpError> {
        let started = Instant::now();
        let n = qp.n;
        let m = qp.m;

        let reform = crate::elastic::ElasticReformulation::build(qp, opts.elastic_gamma);
        let qp_aug = reform.as_qp();

        // Initial `x_orig` for the augmented seed: project 0 (or the
        // caller's seed) into the original variable box. Slacks then absorb
        // any remaining infeasibility.
        let project = |x: &mut [Number]| {
            for (xi, (&l, &u)) in x.iter_mut().zip(qp.xl.iter().zip(qp.xu.iter())) {
                if l > NLP_LOWER_BOUND_INF && *xi < l {
                    *xi = l;
                }
                if u < NLP_UPPER_BOUND_INF && *xi > u {
                    *xi = u;
                }
            }
        };
        let mut x_zero = vec![0.0; n];
        project(&mut x_zero);
        let x_orig = match seed {
            Some(s) if s.len() == n && s.iter().all(|v| v.is_finite()) => {
                let mut x = s.to_vec();
                project(&mut x);
                x
            }
            _ => x_zero.clone(),
        };
        let seeded = x_orig != x_zero;
        let (x_aug, working_aug) = reform.initial_seed(qp, &x_orig, opts.feas_tol);

        let ws = QpWarmStart {
            x: x_aug,
            lambda_g: vec![0.0; reform.m_aug],
            lambda_x: vec![0.0; reform.n_aug],
            working: working_aug,
        };

        // Recursive solve through the standard path, honoring the
        // same Schur-vs-refactor choice the top-level `solve` makes
        // (L15: this previously hard-called `solve_general`, so an
        // infeasible problem solved with `use_schur_updates = true`
        // silently fell back to the refactor path). Both inner solvers
        // bypass the `solve` feasibility audit, so the recursive solve
        // is still never re-audited and the recovery cannot loop.
        // Phase-1 infeasibility minimization is inherently highly
        // degenerate (many slacks sit exactly at zero), so the
        // steepest-violation default cycles at the elastic vertices the
        // GEN family and even trivial LPs like `afiro` park at. Bland's
        // rule is provably finite; use it for the recovery solve.
        let mut opts_p1 = opts.clone();
        opts_p1.anti_cycling = AntiCyclingChoice::Bland;
        // The caller's iteration budget is left alone. An earlier draft
        // raised it here, on the theory that passes exiting at `MaxIter`
        // near-feasible were short of iterations — the fuzz says
        // otherwise: dropping the bump changes neither the false-
        // certificate count (0) nor the certification rate (108/143). The
        // γ schedule below is what does the work. Overriding the budget
        // was also actively wrong: `sqp_qp_max_iter = 3` asks for a
        // bounded solve, and a phase-1 quietly spending 2000 is not that
        // (`sqp_qp_options_reach_the_active_set_engine` caught it).
        let outer_pin_repair = std::mem::replace(&mut self.pin_repair, true);
        let sol_aug = if opts_p1.use_schur_updates {
            self.solve_general_schur(&qp_aug, Some(&ws), &opts_p1)
        } else {
            self.solve_general(&qp_aug, Some(&ws), &opts_p1)
        };
        self.pin_repair = outer_pin_repair;
        let sol_aug = sol_aug?;
        // Every pass below adds its work here, and every exit reports it: the
        // returned stats are the whole recovery, not the one pass whose point
        // is handed back. They used to be: when phase-1 ended infeasible, the
        // seed passes and the Farkas probe were never counted, and a
        // successful recovery reported only its own changes — NETLIB `SHARE1B`
        // under `qp-active-set` reported 2004 for 4125 (gh#1042). Nothing
        // reads these counts to decide anything; every budget on this path is
        // the inner solve's own counter.
        let mut spent = QpStats::default();
        spent.add_work(&sol_aug.stats);

        // Pack the original-space solution.
        let x = sol_aug.x[..n].to_vec();
        let lambda_g = sol_aug.lambda_g.clone();
        let lambda_x = sol_aug.lambda_x[..n].to_vec();
        let mut working = WorkingSet::cold(n, m);
        working
            .constraints
            .copy_from_slice(&sol_aug.working.constraints);
        working.bounds.copy_from_slice(&sol_aug.working.bounds[..n]);
        if crate::deadline::cut_off(sol_aug.status) {
            return Ok(cut_off_solution(
                qp,
                Some(&x),
                spent.n_refactor,
                spent.n_working_set_changes,
                spent.n_schur_updates,
                true,
            ));
        }

        // Zero slacks prove feasibility only if the augmented rows hold at the
        // point, and a Schur pass can return a point that has left its own
        // active rows. QGFRDXPN's phase-1 (gh#1076) came back with every
        // slack at zero and the original rows violated by 5.2e4, and was
        // returned as a feasible optimum: the convex driver demoted it to
        // `NumericalFailure` and the attempt was lost. Checking the original
        // rows directly sends such a point to the recovery below instead.
        let feasible = elastic_point_is_feasible(&reform, qp, &sol_aug.x, opts.feas_tol);
        // A ray that grows a slack says that the penalty is smaller than what
        // the objective gains by leaving the rows, and nothing about `qp`. The
        // recovery below goes on from the point on `qp` itself.
        let slack_moves = sol_aug
            .unbounded_ray
            .as_ref()
            .is_some_and(|d| step_inf_norm(&d[n..]) > opts.feas_tol.min(1e-9) * step_inf_norm(d));
        if feasible && !slack_moves {
            // Elastic drove every slack to zero ⇒ the recovered `x` is
            // feasible for the original QP, and optimal for it iff the
            // phase-1 solve *converged*: past the point where the slacks
            // vanish the augmented objective is the original one plus a
            // zero penalty, so an unconverged phase-1 leaves an ordinary
            // feasible-but-suboptimal iterate. That caveat used to be a
            // parenthetical in this comment while the code labelled the
            // point `Optimal` regardless — a claim contradicted by the
            // returned KKT residual (afiro, `sqp_qp_max_iter=3`: phase-1
            // exits `MaxIter` slack-feasible at objective 440 against a
            // −464.75 optimum, and the driver reported `Optimal` with a
            // KKT error of 10). Carry the inner verdict instead; the point
            // is still returned, just not dressed up.
            let obj = quad_objective(qp, &x);
            // An `Unbounded` phase-1 verdict is about the *original*
            // objective and must survive (gh#969). Where the slacks have
            // vanished the augmented objective is the original one plus a
            // zero penalty, so a recession ray of the augmented problem
            // whose slack block is zero is a recession ray of the original
            // feasible set — the same reasoning the `feasible` branch
            // already rests on to return `x` at all. Flattening it to
            // `MaxIter` cost the model-level verdict: an unbounded
            // free-variable LP came back `iteration_limit` after 4
            // iterations with the budget untouched, i.e.
            // `solve_result_num=400` ("raise the limit and retry") on a
            // model where retrying can never help, while `lp-ipm`, `nlp`
            // and `auto` all said `DivergingIterates`/300 on the same file.
            //
            // The claim is *not* trusted from here. The ray is handed up and
            // `pounce_convex::active_set::verify_status` re-derives the
            // certificate against the original problem with
            // `ray_certifies_unbounded`, exactly as gh#388 routed this
            // engine's other `Unbounded` claim; a ray that does not stand up
            // is downgraded there. The slack-block test above is only what
            // makes the *projection* meaningful: a direction that buys its
            // descent by growing an elastic slack is relaxing the model, not
            // travelling in it.
            let ray = sol_aug.unbounded_ray.as_ref().map(|d| d[..n].to_vec());
            return Ok(QpSolution {
                x,
                lambda_g,
                lambda_x,
                working,
                obj,
                status: match sol_aug.status {
                    QpStatus::Optimal => QpStatus::Optimal,
                    QpStatus::Unbounded if ray.is_some() => QpStatus::Unbounded,
                    _ => QpStatus::MaxIter,
                },
                stats: QpStats {
                    n_working_set_changes: spent.n_working_set_changes,
                    n_refactor: spent.n_refactor,
                    n_schur_updates: spent.n_schur_updates,
                    used_phase1: true,
                    time: started.elapsed(),
                    ..Default::default()
                },
                unbounded_ray: ray,
            });
        }

        // Residual elastic slacks remain. This is *not* automatically an
        // infeasibility certificate: a phase-1 active-set solve can stall
        // at an extremely degenerate vertex — many more active rows than
        // variables and no interior (Slater fails), the m/n ≫ 1 collapsed-
        // cone geometry of #282 — and leave sub-feas_tol residual slacks
        // even though a feasible point plainly exists (e.g. the QP whose
        // feasible set is exactly {0}). Emitting `Infeasible` there is a
        // FALSE certificate: a feasible problem has no Farkas proof.
        //
        // Recovery: an active-set phase-2 solve started from a feasible
        // point of this geometry converges in a handful of pivots (it is
        // the *phase-1 feasibility hunt* that is degenerate, not the
        // phase-2 optimization). Re-solve the ORIGINAL QP, warm-started
        // (via `solve_general`, which bypasses the `solve` feasibility
        // audit and so cannot re-enter elastic) from the near-feasible
        // points phase-1 produced. If any converges to a genuinely
        // feasible optimum, return it — this turns the #282 family from a
        // false `Infeasible` into the correct `x* = 0` solution.
        //
        // Candidate seeds, cheapest-first: the recovered `x`, the
        // elastic seed `x_orig` (0 projected into the box — feasible
        // whenever the origin is, which is the exact #282 optimum), and
        // — last, because it costs a third solve — the minimum-norm
        // feasible point from a CONVEX feasibility-only phase-1.
        //
        // That third seed is what makes the certificate below sound on
        // a nonconvex QP. The elastic solve above minimizes
        // `½pᵀHp + gᵀp + γ‖v‖₁`; when `H` is indefinite — which is the
        // default for the SQP's step QP, whose `H` is the exact ∇²L —
        // an active-set method returns a *local* KKT point, so its
        // residual slacks are not the global minimal-l1 violation and
        // prove nothing. Worse, γ = 1e6 turns a slack of ~1e-7 into
        // ~0.1 of apparent objective, so the solve settles at a far box
        // vertex carrying a cancelling `(v_l, v_u)` pair rather than at
        // the small feasible step. HS071 warm-started near its own
        // solution hit exactly this: the recovered point missed
        // `feas_tol` by a factor of two (1.95e-9 against 1e-9) on a QP
        // with points feasible to slack 1.66, and the SQP reported
        // `Infeasible_Problem_Detected` at iteration 0 (gh#484 follow-up).
        let mut candidates = vec![Some(x.clone()), Some(x_orig.clone())];
        if seeded {
            candidates.push(Some(x_zero));
        }
        // The convex phase-1's point earns a place in the seed list
        // whether or not it cleared `feas_tol`: it is the closest thing
        // to a feasible point anyone here has, and phase-2 warm-started
        // from it routinely polishes the last few ulps that the proximal
        // term's bias left behind. Only `witness` — its *verified*
        // feasibility — is allowed to speak to the certificate.
        //
        // `None` stands for it: it is a phase-1 of its own, as long as the one
        // above, and is run when its turn comes. Run first, it was two fifths
        // of the work on Maros-Meszaros `QPCBOEI2`, whose recovery then took 14
        // iterations from `x`.
        candidates.push(None);
        let mut p1_verdict = None;
        let mut have_feasible_witness = false;
        for seed in candidates {
            let seed = match seed {
                Some(seed) => seed,
                None => {
                    let (point, verdict) = self.convex_feasibility_seed(qp, opts, &mut spent);
                    if crate::deadline::expired() {
                        return Ok(cut_off_solution(
                            qp,
                            point.as_deref().or(Some(x.as_slice())),
                            spent.n_refactor,
                            spent.n_working_set_changes,
                            spent.n_schur_updates,
                            true,
                        ));
                    }
                    p1_verdict = verdict;
                    have_feasible_witness |= verdict == Some(true);
                    match point {
                        Some(point) => point,
                        None => continue,
                    }
                }
            };
            if !self.recovery_seed_usable(qp, &seed) {
                continue;
            }
            if self.original_qp_feasible(qp, &seed, opts.feas_tol) {
                have_feasible_witness = true;
            }
            // Classify the seed rather than handing the inner solve a
            // cold working set. A cold set marks every row `Inactive`,
            // *including equalities* — and the warm inner loop steps
            // with a zero-RHS active-set system, so an equality left
            // Inactive enters only when a step would leave it, and what
            // the seed violates it by is never made good. That is the same M5 failure the `solve`
            // audit exists to catch, and seeding it here made this
            // recovery useless on any QP with an equality row: phase-2
            // reliably converged to `Optimal` at a point violating the
            // equality (by 7.8 on HS071's step QP, against a seed that
            // satisfied it to 1e-12), failed the feasibility check
            // below, and fell through to the certificate.
            let ws_rec = QpWarmStart {
                x: seed.clone(),
                lambda_g: vec![0.0; m],
                lambda_x: vec![0.0; n],
                working: self.working_set_at(qp, &seed, opts.feas_tol),
            };
            // A recovery re-solve that itself fails (a warm-started active-
            // set solve on this degenerate geometry can hit a non-recoverable
            // factorization) is NON-fatal: this is a best-effort attempt to
            // improve on the phase-1 outcome, so a failure just means "this
            // seed did not pan out" — skip it and fall through to the
            // certificate/honest-status logic. Never let it turn a
            // (correctly) infeasible or honest result into a hard error.
            let rec = if opts.use_schur_updates {
                self.solve_general_schur(qp, Some(&ws_rec), opts)
            } else {
                self.solve_general(qp, Some(&ws_rec), opts)
            };
            let rec = match rec {
                Ok(r) => r,
                // "This seed did not pan out" does not apply to cancellation:
                // `continue` would start the next recovery solve on a budget
                // that is already gone.
                Err(QpError::DeadlineExpired) => return Err(QpError::DeadlineExpired),
                Err(_) => continue,
            };
            spent.add_work(&rec.stats);
            if crate::deadline::cut_off(rec.status) {
                return Ok(cut_off_solution(
                    qp,
                    Some(&rec.x),
                    spent.n_refactor,
                    spent.n_working_set_changes,
                    spent.n_schur_updates,
                    true,
                ));
            }
            // An optimum that misses `feas_tol` only by the seed's own
            // residual: the warm loop steps with a zero right-hand side on
            // the active rows, so whatever a seed violates them by survives
            // the whole pass. Phase 1 leaves ~1e-9 on an equality, and on
            // gh#1344's degenerate collocation QP that missed `feas_tol =
            // 1e-9` by 30% on every seed and turned a solved QP into
            // `MaxIter`. Re-pin the optimum's working set — an exact solve on
            // its active rows, the warm start `solve_with_working_set` uses —
            // and re-solve once from there. Only a recovery that would
            // otherwise be discarded takes this.
            let rec = if rec.status == QpStatus::Optimal
                && !self.original_qp_feasible(qp, &rec.x, opts.feas_tol)
                && self.original_qp_feasible(qp, &rec.x, REPIN_MAX_MISS * opts.feas_tol)
            {
                match self.repinned_recovery(qp, &rec.working, opts) {
                    Ok(Some(again)) => {
                        spent.add_work(&again.stats);
                        // A deadline that expires inside the re-pinned solve
                        // ends the recovery as the one above does, keeping
                        // its point and reporting the cut-off.
                        if crate::deadline::cut_off(again.status) {
                            return Ok(cut_off_solution(
                                qp,
                                Some(&again.x),
                                spent.n_refactor,
                                spent.n_working_set_changes,
                                spent.n_schur_updates,
                                true,
                            ));
                        }
                        again
                    }
                    Ok(None) => rec,
                    Err(QpError::DeadlineExpired) => return Err(QpError::DeadlineExpired),
                    Err(_) => rec,
                }
            } else {
                rec
            };
            // A ray from a feasible point settles the original QP as an
            // optimum does.
            if matches!(rec.status, QpStatus::Optimal | QpStatus::Unbounded)
                && self.original_qp_feasible(qp, &rec.x, opts.feas_tol)
            {
                let mut rec = rec;
                rec.stats.set_work(&spent);
                rec.stats.used_phase1 = true;
                rec.stats.time = started.elapsed();
                return Ok(rec);
            }
        }

        // Recovery found no feasible *optimum*. Only now may we speak to
        // infeasibility, and only when both premises of the certificate
        // hold:
        //
        // 1. Phase-1 actually CONVERGED to its minimal-l1 optimum. If it
        //    stalled (MaxIter / numerical breakdown) we have no
        //    certificate; report that honest, non-committal status
        //    instead of asserting a confident `Infeasible` we cannot
        //    back up.
        // 2. No seed above was itself feasible for the original rows.
        //    Holding a feasible point while announcing infeasibility is
        //    a contradiction in terms — phase-2 failing to *optimize*
        //    from it says nothing about feasibility. Downgrade to the
        //    same non-committal status rather than certify against a
        //    witness we are carrying.
        let obj = quad_objective(qp, &x);
        let (mut lambda_g, mut lambda_x) = (lambda_g, lambda_x);
        let status = match sol_aug.status {
            // `p1_verdict == Some(false)` is the only thing here that can
            // carry an infeasibility claim: a *convex* phase-1 that
            // converged to a minimal infeasibility real on this data's
            // scale. The nonconvex elastic solve above cannot — its
            // residual slacks are a local artefact — and neither can
            // "phase-2 failed to improve", which is ignorance.
            //
            // With an infinite bound it is no proof either: the bias bound
            // then rests on how far the phase-1 went, and it does not go far.
            // A feasible model whose variables have to grow to 1e5 along a chain
            // of rows left a row violated instead, and was `Infeasible`. The
            // certificate below decides those.
            QpStatus::Optimal
                if p1_verdict == Some(false) && !have_feasible_witness && box_is_finite(qp) =>
            {
                QpStatus::Infeasible
            }
            // The convex phase-1 could not decide, but the question still has
            // a direct answer: a Farkas certificate (gh#991). `p1_verdict` is
            // `None` whenever the penalty-bias bound is wider than the
            // residual, and with a free variable in play that bound is
            // ~`(1e3)²/(2γ)` — on the issue's two-row sliver
            // (`x₀ + 2x₁ ≤ 2`, `x₀ + 2x₁ ≥ 2 + 1e-5`, both variables free)
            // it never dropped below 1e-4 against a true minimal violation of
            // 5e-6, so the converged phase-1 was flattened to `MaxIter`
            // after 3 iterations with the budget untouched — AMPL `400`,
            // "raise the limit and retry", on a model that no budget can
            // solve, while the IPM and the NLP arm both said `200`.
            //
            // The bias bound exists because a *proximal* phase-1's residual
            // proves nothing by itself. A certificate needs no such bound: it
            // is checked arithmetic on the data (`farkas_infeasibility_
            // certificate`), so where one exists it is the verdict, and its
            // multipliers replace the objective-carrying ones so the
            // downstream re-derivation (`pounce_convex::active_set::
            // verify_status`) is checking the vectors that prove the claim.
            QpStatus::Optimal if p1_verdict != Some(true) && !have_feasible_witness => {
                match self.farkas_infeasibility_certificate(qp, opts, &mut spent) {
                    Some((y, z)) => {
                        lambda_g = y;
                        lambda_x = z;
                        QpStatus::Infeasible
                    }
                    None => QpStatus::MaxIter,
                }
            }
            QpStatus::Optimal => QpStatus::MaxIter,
            other => other,
        };
        if crate::deadline::expired() {
            return Ok(cut_off_solution(
                qp,
                Some(&x),
                spent.n_refactor,
                spent.n_working_set_changes,
                spent.n_schur_updates,
                true,
            ));
        }

        Ok(QpSolution {
            x,
            lambda_g,
            lambda_x,
            working,
            obj,
            status,
            stats: QpStats {
                n_working_set_changes: spent.n_working_set_changes,
                n_refactor: spent.n_refactor,
                n_schur_updates: spent.n_schur_updates,
                used_phase1: true,
                time: started.elapsed(),
                ..Default::default()
            },
            // Deliberately `None` even when `status` carries an `Unbounded`
            // forwarded from phase-1: that ray lives in the *augmented*
            // (elastic) space, so it is neither dimensioned nor meaningful
            // for the original QP. A caller that needs a witness gets no
            // witness and must not claim unboundedness.
            unbounded_ray: None,
        })
    }

    /// Working set describing which rows and bounds `x` sits on:
    /// equality rows are unconditionally `Equality`, and any inequality
    /// row or variable bound within `feas_tol` of its boundary value is
    /// snapped to the side it touches.
    ///
    /// Mirrors the classification `cold_general_initial` performs on its
    /// own starting point. Marking equalities matters most: the warm
    /// inner loop pulls an `Inactive` equality into the working set only
    /// to stop a step from leaving it, never to bring `x` back onto it.
    fn working_set_at(&self, qp: &QpProblem, x: &[Number], feas_tol: Number) -> WorkingSet {
        let mut working = WorkingSet::cold(qp.n, qp.m);
        let ax = a_times_x(qp.a, x, qp.m);
        for (i, c) in working.constraints.iter_mut().enumerate() {
            if qp.bl[i] == qp.bu[i] {
                *c = ConsStatus::Equality;
            } else if qp.bl[i] > NLP_LOWER_BOUND_INF && (ax[i] - qp.bl[i]).abs() <= feas_tol {
                *c = ConsStatus::AtLower;
            } else if qp.bu[i] < NLP_UPPER_BOUND_INF && (ax[i] - qp.bu[i]).abs() <= feas_tol {
                *c = ConsStatus::AtUpper;
            }
        }
        for (i, status) in working.bounds.iter_mut().enumerate() {
            let l = qp.xl[i];
            let u = qp.xu[i];
            let l_finite = l > NLP_LOWER_BOUND_INF;
            let u_finite = u < NLP_UPPER_BOUND_INF;
            if l_finite && u_finite && (l - u).abs() <= feas_tol {
                *status = BoundStatus::Fixed;
            } else if l_finite && (x[i] - l).abs() <= feas_tol {
                *status = BoundStatus::AtLower;
            } else if u_finite && (x[i] - u).abs() <= feas_tol {
                *status = BoundStatus::AtUpper;
            }
        }
        working
    }

    /// What the convex feasibility phase-1 was able to establish.
    ///
    /// The distinction that matters is between "I found no feasible
    /// point" and "I proved there is none". Only the latter licenses a
    /// Farkas certificate, and it takes two things the first does not:
    /// a *converged* subproblem, and a residual large enough to mean
    /// something on this data.
    fn certify_threshold(qp: &QpProblem, feas_tol: Number) -> Number {
        // Scale-relative. An absolute residual is meaningless without the
        // magnitudes it came from: 8e-8 is enormous on data of order 1
        // and pure rounding on data of order 1e6 — and both occur here.
        let a_inf =
            qp.a.values()
                .iter()
                .map(|v| v.abs())
                .fold(1.0_f64, f64::max);
        let b_inf = qp
            .bl
            .iter()
            .chain(qp.bu.iter())
            .filter(|v| v.abs() < NLP_UPPER_BOUND_INF)
            .map(|v| v.abs())
            .fold(1.0_f64, f64::max);
        let scale = a_inf.max(b_inf);
        // One part per million of the data scale. Below that, "infeasible"
        // and "feasible up to roundoff" are not distinguishable, so the
        // honest verdict is the non-committal one. Genuinely infeasible
        // problems are not close: their minimal infeasibility sits at the
        // scale of the right-hand side that created it.
        (1e-6 * scale).max(feas_tol)
    }

    /// Largest residual a *feasible* instance can leave behind, given the
    /// proximal centre `r` and penalty `γ`.
    ///
    /// If any feasible `x̂` exists then `(x̂, 0)` is admissible for the
    /// phase-1 and costs `½‖x̂ − r‖²` with no penalty, so the optimum's
    /// residual `s*` obeys `γ·s* ≤ ½‖x̂ − r‖²`. Bounding `‖x̂ − r‖` by the
    /// box gives a number that needs no knowledge of `x̂`:
    ///
    /// ```text
    ///     s* ≤ D² / (2γ),    D² = Σ_j max(|xl_j − r_j|, |xu_j − r_j|)²
    /// ```
    ///
    /// A residual *above* this cannot be penalty bias — no feasible point
    /// exists that would have produced it — so it certifies infeasibility.
    /// A residual below it proves nothing either way, which is why the
    /// caller escalates γ (shrinking this bound) rather than concluding.
    ///
    /// A coordinate with an infinite bound has no `D` from the box. Free
    /// variables are ordinary — an SQP step QP inherits them from every
    /// unbounded NLP variable — so returning `INFINITY` there would mean
    /// *never* certifying such a QP infeasible, trading one wrong answer
    /// for a different one. Those coordinates instead take a surrogate
    /// from where the solve actually went, `max(|x_j − r_j|, 1)` with
    /// three orders of headroom. That much is engineering judgment rather
    /// than a theorem, and it is confined to exactly the coordinates
    /// where the theorem has nothing to say.
    fn penalty_bias_bound(qp: &QpProblem, x: &[Number], r: &[Number], gamma: Number) -> Number {
        if gamma <= 0.0 {
            return Number::INFINITY;
        }
        const FREE_HEADROOM: Number = 1e3;
        let mut d_sq = 0.0;
        for j in 0..qp.n {
            let (l, u) = (qp.xl[j], qp.xu[j]);
            let d = if l <= NLP_LOWER_BOUND_INF || u >= NLP_UPPER_BOUND_INF {
                (x[j] - r[j]).abs().max(1.0) * FREE_HEADROOM
            } else {
                (l - r[j]).abs().max((u - r[j]).abs())
            };
            d_sq += d * d;
            if !d_sq.is_finite() {
                return Number::INFINITY;
            }
        }
        d_sq / (2.0 * gamma)
    }

    /// Best point the *feasibility* question alone can produce, and
    /// whether it is actually feasible.
    ///
    /// Solves a convexified elastic phase-1
    ///
    /// ```text
    ///     min  ½‖x − r‖² + γ·Σ(v_l + v_u)
    ///     s.t.  bl ≤ A x + v_l − v_u ≤ bu,   xl ≤ x ≤ xu,   v ≥ 0
    /// ```
    ///
    /// — the same elastic reformulation [`Self::solve_elastic`] uses, with
    /// the caller's objective replaced by a proximal term. That
    /// substitution is the point: it drops `H` and `g`, so the subproblem
    /// is strictly convex however indefinite the caller's `H` is, and an
    /// active-set solve of a strictly convex QP reaches the global
    /// minimum. Feasibility is a property of `A`, `bl`, `bu` and the box
    /// alone, so nothing about the question being asked is lost.
    ///
    /// # Why γ is escalated
    ///
    /// The proximal term is not free: it competes with the penalty. If a
    /// feasible `x̂` exists then `(x̂, 0)` costs `½‖x̂ − r‖²`, so the
    /// optimum's residual `s*` obeys `γ·s* ≤ ½‖x̂ − r‖²`, i.e.
    ///
    /// ```text
    ///     s* ≤ ‖x̂ − r‖² / (2γ)
    /// ```
    ///
    /// With `r = 0`, the default `γ = 1e6` and a box of radius ~6, that
    /// ceiling is ~2e-5 — four orders *above* `feas_tol`. A single solve
    /// can therefore stop several 1e-6 short of feasible while being the
    /// exact optimum of what it was asked. Judging that point against
    /// `feas_tol` and concluding "infeasible" reads a penalty artefact as
    /// a Farkas certificate, which is the defect this function exists to
    /// prevent and, at a fixed γ, quietly reproduced.
    ///
    /// Re-centring `r` alone does not rescue it. The bound is quadratic
    /// in `‖x̂ − r‖`, so it collapses only if the iterate stops moving —
    /// and in the geometry that lands here it does not: successive passes
    /// travel ~1.5 along a near-feasible manifold, holding `‖x̂ − r‖`
    /// roughly constant and the residual with it (measured: 3.2e-6 →
    /// 1.8e-6 → 3.1e-7, linear at best).
    ///
    /// What does work is making γ big enough for the bound to bite, and
    /// the residual itself says how big: a residual `s` at the ceiling
    /// means `γ` is short by about `s / feas_tol`, so scaling γ by that
    /// ratio (with margin) drives the next pass under tolerance. From
    /// `s = 3.2e-6` against `feas_tol = 1e-9` that is a single step.
    ///
    /// γ is escalated rather than the proximal term shrunk, though only
    /// their ratio matters to the bound, because γ is a *linear*
    /// coefficient: it never enters the KKT factorization, only the
    /// right-hand side and the optimality test. Shrinking `H` toward zero
    /// instead would degrade the factorization and hand back the
    /// degenerate-vertex geometry this whole path exists to escape —
    /// which is also why `H = I` and not a pure LP.
    ///
    /// Returns `(x, verdict)`:
    ///
    /// * `Some(true)`  — `x` is feasible for the original rows. A witness;
    ///   it refutes any infeasibility certificate outright.
    /// * `Some(false)` — the phase-1 converged *and* its minimal
    ///   infeasibility is large on this data's scale. That is a real
    ///   certificate: the subproblem is convex, so its optimum is global.
    /// * `None`        — nothing was established. Either the phase-1 did
    ///   not converge, or it did but stopped at a residual too small to
    ///   distinguish from roundoff. Both are ignorance, not proof.
    ///
    /// The point comes back in every case and is worth having even when
    /// the verdict is `None`: it is the closest thing to a feasible point
    /// anyone here has, and it makes a good phase-2 seed.
    fn convex_feasibility_seed(
        &mut self,
        qp: &QpProblem,
        opts: &QpOptions,
        spent: &mut QpStats,
    ) -> (Option<Vec<Number>>, Option<bool>) {
        let n = qp.n;
        let idx: Vec<Index> = (1..=n as Index).collect();
        let h_space = SymTMatrixSpace::new(n as Index, idx.clone(), idx);
        let mut h_id = SymTMatrix::new(h_space);
        h_id.set_values(&vec![1.0; n]);

        // Proximal centre, starting at 0 projected into the box.
        let mut r = vec![0.0; n];
        for (xi, (&l, &u)) in r.iter_mut().zip(qp.xl.iter().zip(qp.xu.iter())) {
            if l > NLP_LOWER_BOUND_INF && *xi < l {
                *xi = l;
            }
            if u < NLP_UPPER_BOUND_INF && *xi > u {
                *xi = u;
            }
        }

        // Bland's rule for the reason the caller uses it: a feasibility
        // hunt is inherently degenerate, and Bland's is the pivot rule
        // that provably terminates.
        let mut opts_p1 = opts.clone();
        opts_p1.anti_cycling = AntiCyclingChoice::Bland;

        // Four passes: one to measure the residual, one to act on it,
        // and two of slack for geometries where the first escalation
        // overshoots into a different active set. The loop exits the
        // moment a point clears `feas_tol`, and bails when a pass stops
        // improving — a residual that will not shrink under a γ two
        // orders larger is not penalty bias, and more passes cannot help.
        const MAX_PASSES: usize = 4;
        // γ enters the objective linearly, so a large value costs the
        // factorization nothing — but it still has to be a subproblem the
        // active-set solve can finish, and past ~1e10 it increasingly is
        // not. The cap is that practical ceiling, not an arithmetic one.
        const GAMMA_MAX: Number = 1e10;
        let mut gamma = opts.elastic_gamma;
        let threshold = Self::certify_threshold(qp, opts.feas_tol);
        // Best pass so far: (point, residual, did-it-converge).
        let mut best: Option<(Vec<Number>, Number, bool)> = None;
        for _ in 0..MAX_PASSES {
            // ½‖x − r‖² = ½xᵀx − rᵀx + const, so g = −r.
            let g_prox: Vec<Number> = r.iter().map(|v| -v).collect();
            let qp_feas = QpProblem {
                n,
                m: qp.m,
                h: &h_id,
                g: &g_prox,
                a: qp.a,
                bl: qp.bl,
                bu: qp.bu,
                xl: qp.xl,
                xu: qp.xu,
                hessian_inertia: HessianInertia::Psd,
            };
            let reform = crate::elastic::ElasticReformulation::build(&qp_feas, gamma);
            let qp_aug = reform.as_qp();
            let (x_aug, working_aug) = reform.initial_seed(&qp_feas, &r, opts.feas_tol);
            let ws = QpWarmStart {
                x: x_aug,
                lambda_g: vec![0.0; reform.m_aug],
                lambda_x: vec![0.0; reform.n_aug],
                working: working_aug,
            };
            // Direct inner call, as elsewhere on this path: bypasses the
            // `solve` feasibility audit so this can never re-enter elastic.
            let sol = match if opts_p1.use_schur_updates {
                self.solve_general_schur(&qp_aug, Some(&ws), &opts_p1)
            } else {
                self.solve_general(&qp_aug, Some(&ws), &opts_p1)
            } {
                Ok(sol) => sol,
                // A phase-1 that errors establishes nothing; keep whatever
                // earlier passes found and stop. Never let a best-effort
                // refutation turn into a hard error.
                Err(_) => break,
            };
            // Each pass is work done whatever this function concludes from
            // it; the caller reports the sum (gh#1042).
            spent.add_work(&sol.stats);

            let x = sol.x[..n].to_vec();
            if crate::deadline::cut_off(sol.status) {
                return (Some(x), None);
            }
            if !x.iter().all(|v| v.is_finite()) {
                break;
            }
            let viol = max_violation(qp, &x);
            // The pass must also be on its own rows, `Ax + v_l − v_u ∈ [bl, bu]`.
            // On ill-conditioned rows one came back `Optimal` with every slack
            // at 1e-16 and a row off by 2, which said nothing about `qp`.
            let converged =
                sol.status == QpStatus::Optimal && max_violation(&qp_aug, &sol.x) <= 1e-3 * viol;
            let improved = best.as_ref().is_none_or(|(_, b, _)| viol < *b);
            if improved {
                best = Some((x.clone(), viol, converged));
            }
            if self.original_qp_feasible(qp, &x, opts.feas_tol) {
                return (Some(x), Some(true));
            }
            // A converged pass can answer the question outright, but only
            // once its residual is too big to be penalty bias — and that
            // is not a guess, it is the bound: with `(x̂, 0)` costing at
            // most `½‖x̂ − r‖²` and the box bounding `‖x̂ − r‖`, no
            // feasible instance can leave a residual above
            // `D²/(2γ)`. Above that (and above the noise floor) the
            // convex subproblem's optimum *is* the global minimal
            // infeasibility, so this is a proof.
            //
            // Stopping here matters: escalating γ past a solved problem
            // only makes it harder, and an escalated pass that then runs
            // out of iterations discards the proof. Without this branch
            // the fuzz certified 108/143 instead of 127/143. Without the
            // bias bound in the test, a feasible instance whose bias
            // (3.2e-6) merely exceeded the noise floor (2.7e-6) was
            // certified infeasible — the exact defect being fixed.
            let bias_bound = Self::penalty_bias_bound(qp, &x, &r, gamma);
            if converged && viol > threshold.max(bias_bound) {
                return (Some(x), Some(false));
            }
            if !improved {
                break;
            }
            // Everything left is the ambiguous band — converged, but at a
            // residual that could still be penalty bias. Raise γ, and aim
            // it rather than just cranking it: a bigger γ buys a smaller
            // bias bound at the cost of a harder subproblem, so overshoot
            // is not free. Two targets, whichever is larger:
            //
            //  * enough to push the *bias bound* an order below this
            //    residual, `γ ≥ 10·D²/(2s)`, which is what lets the next
            //    pass certify;
            //  * enough to push the *residual itself* under `feas_tol`,
            //    `γ ≈ γ·s/feas_tol`, which is what lets it find a witness.
            //
            // Whichever fires, the point is that both are computed from
            // measured quantities. Jumping straight to the cap instead —
            // as scaling by `s/feas_tol` alone does on an infeasible
            // instance, where the residual never drops — leaves γ at 1e14
            // and the subproblem too hard to converge, which then throws
            // away the certificate: 107/143 rather than 118/143.
            //
            // Only when the pass converged: the bound describes an
            // optimum, so a residual it explains is one the solver
            // actually reached. A pass that ran out of iterations has no
            // such story, and a larger γ makes it harder, not easier.
            if converged && viol > 0.0 && gamma < GAMMA_MAX {
                // `bias_bound` scales as 1/γ, so the γ that would put it a
                // factor of 10 under this residual is `γ·10·bias/viol`.
                let for_certificate = gamma * 10.0 * bias_bound / viol;
                let for_witness = gamma * (viol / opts.feas_tol.max(Number::MIN_POSITIVE)) * 10.0;
                let target = if for_certificate.is_finite() {
                    for_certificate.min(for_witness)
                } else {
                    for_witness
                };
                // Written as max-then-min rather than `clamp`: once γ is
                // within a decade of the cap the "at least ×10" floor
                // exceeds the ceiling, and `clamp` panics on an inverted
                // range. (It did — the fuzz caught it on the first run.)
                gamma = target.max(gamma * 10.0).min(GAMMA_MAX);
            }
            r = x;
        }

        match best {
            None => (None, None),
            Some((x, viol, converged)) => {
                let bias_bound = Self::penalty_bias_bound(qp, &x, &r, gamma);
                let verdict = if converged && viol > threshold.max(bias_bound) {
                    // Converged, on a convex subproblem, to a minimal
                    // infeasibility that is real on this data. A proof.
                    Some(false)
                } else {
                    // Either it never converged, or it stopped at a
                    // residual indistinguishable from roundoff. Neither
                    // establishes anything; say so rather than guess.
                    None
                };
                (Some(x), verdict)
            }
        }
    }

    /// Multipliers `(y, z)` (rows, box) of the **objective-free** elastic
    /// phase-1 when they prove the constraint system has no solution, `None`
    /// otherwise (gh#991).
    ///
    /// Dropping `H` and `g` is what makes the multipliers a certificate. The
    /// objective-carrying elastic solve leaves a stationarity residual
    /// `Aᵀy + z = −(Hx + g)`, and the proximal phase-1 of
    /// [`Self::convex_feasibility_seed`] one of `x − r`; on a free coordinate
    /// neither can be bounded, which is exactly why that phase-1 could not
    /// certify the issue's model. Minimising violation alone gives
    /// `Aᵀy + z = 0` to round-off — the same move `pounce-convex`'s
    /// `feasibility_probe` makes one layer up.
    ///
    /// The verdict is the arithmetic in [`farkas_gap`], not the solve: a
    /// phase-1 that stopped anywhere short of its optimum hands back
    /// multipliers that simply fail the check.
    fn farkas_infeasibility_certificate(
        &mut self,
        qp: &QpProblem,
        opts: &QpOptions,
        spent: &mut QpStats,
    ) -> Option<(Vec<Number>, Vec<Number>)> {
        let n = qp.n;
        let m = qp.m;
        if m == 0 {
            // Box-only infeasibility (a crossed box) never reaches elastic.
            return None;
        }
        let h_zero = SymTMatrix::new(SymTMatrixSpace::new(n as Index, vec![], vec![]));
        let g_zero = vec![0.0; n];
        let qp_feas = QpProblem {
            h: &h_zero,
            g: &g_zero,
            hessian_inertia: HessianInertia::Psd,
            ..*qp
        };
        // γ = 1: with no objective to compete against, the penalty weight
        // only scales the multipliers, and a unit weight keeps `|y| ≤ 1`.
        let reform = crate::elastic::ElasticReformulation::build(&qp_feas, 1.0);
        let qp_aug = reform.as_qp();
        let mut x0 = vec![0.0; n];
        for (xi, (&l, &u)) in x0.iter_mut().zip(qp.xl.iter().zip(qp.xu.iter())) {
            if l > NLP_LOWER_BOUND_INF && *xi < l {
                *xi = l;
            }
            if u < NLP_UPPER_BOUND_INF && *xi > u {
                *xi = u;
            }
        }
        let (x_aug, working_aug) = reform.initial_seed(&qp_feas, &x0, opts.feas_tol);
        let ws = QpWarmStart {
            x: x_aug,
            lambda_g: vec![0.0; reform.m_aug],
            lambda_x: vec![0.0; reform.n_aug],
            working: working_aug,
        };
        let mut opts_p1 = opts.clone();
        opts_p1.anti_cycling = AntiCyclingChoice::Bland;
        let outer_pin_repair = std::mem::replace(&mut self.pin_repair, true);
        let sol = if opts_p1.use_schur_updates {
            self.solve_general_schur(&qp_aug, Some(&ws), &opts_p1)
        } else {
            self.solve_general(&qp_aug, Some(&ws), &opts_p1)
        };
        self.pin_repair = outer_pin_repair;
        let sol = sol.ok()?;
        spent.add_work(&sol.stats);
        let y = sol.lambda_g.get(..m)?.to_vec();
        let z = sol.lambda_x.get(..n)?.to_vec();
        let gap = farkas_gap(qp, &y)?;
        // Two floors, and the certificate must clear both.
        //
        // * Round-off, relative to the magnitudes the gap was computed from
        //   (`FARKAS_REL_TOL`, the IPM's default `qp_infeas_tol`): a gap
        //   that small is not distinguishable from cancellation, and
        //   `pounce-convex` re-derives the claim at that tolerance, so a
        //   looser one here would only manufacture claims it then rejects.
        // * The declared feasibility tolerance. `gap / ‖y‖₁` is a lower
        //   bound on the largest row violation of *every* `x` in the box —
        //   `Σ|yᵢ|·violᵢ ≥ gap` — so below `feas_tol` a point feasible to
        //   tolerance may exist and the model is not infeasible in the
        //   sense the solver was asked about.
        let y1: Number = y.iter().map(|v| v.abs()).sum();
        if gap.margin > FARKAS_REL_TOL * gap.magnitude && gap.margin / y1 > opts.feas_tol {
            Some((y, z))
        } else {
            None
        }
    }

    /// True when `seed` is a sane warm-start point for the phase-2
    /// recovery re-solve in [`Self::solve_elastic`]: every entry is
    /// finite and inside the variable box (with a small feas_tol slack).
    /// A seed carrying a NaN/inf or grossly out-of-box coordinate would
    /// just send `solve_general` off into its own failure path, so skip
    /// it rather than burn a recovery solve on it.
    fn recovery_seed_usable(&self, qp: &QpProblem, seed: &[Number]) -> bool {
        for (i, &xi) in seed.iter().enumerate() {
            if !xi.is_finite() {
                return false;
            }
            if qp.xl[i] > NLP_LOWER_BOUND_INF && xi < qp.xl[i] - 1e-6 {
                return false;
            }
            if qp.xu[i] < NLP_UPPER_BOUND_INF && xi > qp.xu[i] + 1e-6 {
                return false;
            }
        }
        true
    }

    /// True when `x` satisfies every original general-constraint row and
    /// variable bound to within `feas_tol`. Used to confirm a phase-2
    /// recovery re-solve landed on a genuinely feasible point before its
    /// `Optimal` status is trusted over a false `Infeasible`.
    /// The re-solve of an elastic recovery pass whose optimum missed
    /// `feas_tol` (gh#1344): from `working` pinned exactly, on the same
    /// path the pass took. `None` when the pin is unusable.
    fn repinned_recovery(
        &mut self,
        qp: &QpProblem,
        working: &crate::working_set::WorkingSet,
        opts: &QpOptions,
    ) -> Result<Option<QpSolution>, QpError> {
        let ws = match self.warm_start_from_working_set(qp, working, opts) {
            Ok(Ok(ws)) => ws,
            Ok(Err(_)) => return Err(QpError::DeadlineExpired),
            Err(e) if e.is_recoverable_factorization_failure() => return Ok(None),
            Err(e) => return Err(e),
        };
        let out = if opts.use_schur_updates {
            self.solve_general_schur(qp, Some(&ws), opts)
        } else {
            self.solve_general(qp, Some(&ws), opts)
        };
        out.map(Some)
    }

    fn original_qp_feasible(&self, qp: &QpProblem, x: &[Number], feas_tol: Number) -> bool {
        let ax = a_times_x(qp.a, x, qp.m);
        for i in 0..qp.m {
            if qp.bl[i] > NLP_LOWER_BOUND_INF && ax[i] < qp.bl[i] - feas_tol {
                return false;
            }
            if qp.bu[i] < NLP_UPPER_BOUND_INF && ax[i] > qp.bu[i] + feas_tol {
                return false;
            }
        }
        for (i, &xi) in x.iter().enumerate() {
            if qp.xl[i] > NLP_LOWER_BOUND_INF && xi < qp.xl[i] - feas_tol {
                return false;
            }
            if qp.xu[i] < NLP_UPPER_BOUND_INF && xi > qp.xu[i] + feas_tol {
                return false;
            }
        }
        true
    }

    /// Schur-based variant of [`Self::solve_general`]. Opt-in via
    /// `QpOptions::use_schur_updates`. Replaces the per-iteration
    /// refactor with a cached factor of the fixed-dim K_max
    /// matrix and Sherman-Morrison-Woodbury rank-2 updates per
    /// working-set change. Resets the cached factor when the
    /// Schur block reaches `max_schur_updates_before_refactor`.
    ///
    /// Behavior matches the refactor-per-iteration path on every
    /// problem with a positive-definite reduced Hessian: same drop /
    /// ratio-test logic, same exit conditions. The difference is the
    /// inner-loop cost: one cached resolve + small dense Schur solve
    /// per iteration, plus two cached resolves per working-set change.
    ///
    /// Inertia: the refactor path runs `factorize_with_inertia_control`
    /// — re-checking inertia and applying a δ-shift — on *every*
    /// iteration, while the rank-2 SMW update in `apply_change` does
    /// not re-check it. An ADD only shrinks the active-set null space
    /// and cannot introduce new negative curvature, so it always takes
    /// the update. A DROP enlarges the null space and can expose
    /// negative curvature, so on a Hessian not known PSD
    /// (`HessianInertia::Indefinite` / `Unknown` — the SQP driver's
    /// exact-Hessian QP) a drop refactors through `SchurState::reset`,
    /// which does run inertia control. On a PSD Hessian the reduced
    /// Hessian is PD on every null space and drops keep the update.
    /// (Code-review item M10 named the gap; gh#1054 closed it.)
    /// Reset the Schur base factor, **repairing a rank-deficient active set**
    /// rather than failing on it.
    ///
    /// At a degenerate vertex more rows can be binding than there are
    /// variables, and those extra rows are linearly dependent — an LICQ
    /// violation. The resulting active-set KKT is singular, and no §4.5 H-block
    /// shift can repair a rank-deficient *constraint* block, so the inertia
    /// loop simply exhausts and reports failure.
    ///
    /// [`Self::solve_general`] has carried this guard for a long time;
    /// `solve_general_schur` never did. That asymmetry was invisible while the
    /// Schur path was opt-in, and became the dominant failure mode the moment
    /// it was switched on for the convex active-set driver: 27 of 138
    /// Maros-Mészáros problems (`QSHARE2B`, `QSCTAP1`, …) turned into a hard
    /// `LinearSolverFailure("KKT matrix is singular (LICQ violation or
    /// rank-deficient Jacobian)")` where the refactor path had merely failed to
    /// converge.
    ///
    /// The repair is the same one the refactor path and
    /// [`Self::cold_general_initial`] use: prune the active set to a maximal
    /// linearly independent subset and deactivate the rest. A dropped row is a
    /// linear combination of the kept ones, so it stays satisfied at the
    /// current `x` and the feasible set is unchanged — only the rank deficiency
    /// is removed. Deactivating a bound does not move `x`, so the iterate stays
    /// feasible throughout.
    ///
    /// A repair runs on either of two signals: the factorization reporting a
    /// recoverable failure, or — before factoring at all — more active slots
    /// than variables, which is rank-deficient by counting whether or not the
    /// backend flags it (FERAL 0.21 does not, on DEGEN2; see the loop).
    ///
    /// Each repair strictly shrinks the active set, so the inner loop
    /// terminates. `budget` additionally caps how many repairs one *solve* may
    /// perform: the ratio test can re-admit a pruned row on a later iteration.
    /// Exhausting the budget surfaces the original error instead of spinning.
    /// `pruned` is set whenever a repair drops anything, so the caller's pin
    /// repair can re-freeze its reference residuals.
    fn schur_reset_rank_repaired(
        &mut self,
        schur: &mut crate::schur::SchurState,
        qp: &QpProblem,
        working: &mut WorkingSet,
        opts: &QpOptions,
        n_changes: &mut u32,
        budget: &mut u32,
        pruned: &mut bool,
    ) -> Result<(), QpError> {
        loop {
            let mut ac = active_slot_count(working);
            // More active slots than variables is rank-deficient by counting,
            // whatever the factorization reports: whether a pivot that small
            // is *flagged* is the backend's call and moves with its version.
            // On Netlib DEGEN2 (`lp_degen2`, `solver_selection=qp-active-set`)
            // FERAL 0.21 factored a 474-slot set on 473 variables without
            // complaint; the next drop's step carried `‖A_W p‖ ≈ 0.4‖p‖`, the
            // dropped row re-entered at `α = 0`, and the drop/re-add two-cycle
            // ran into the gh#974 cycle guard as `MaxIter`, sending a solvable
            // LP to three cold recoveries of 8530 iterations each (8 s under
            // FERAL 0.20 → over 300 s). So prune to a maximal independent
            // subset first, as a reported singularity would have, at the cost
            // of one budget unit like any other repair (gh#1042).
            //
            // The prune is only sound while what it drops stays out. Which row
            // of a dependent set the probe flags is its pivoting's choice, and
            // at a degenerate vertex the row it drops is routinely a genuine
            // blocker for the next direction: the following drop releases one
            // of the rows that implied it, it re-enters at `α = 0` (measured:
            // 507 of 509 re-entries on Maros-Meszaros QGFRDXPN and 1052 of
            // 1058 on QFORPLAN carry a rate far above the `TABU_DRIFT_REL`
            // drift band, most of them the largest component of `p`), the next
            // add makes the set over-full again, and the prune drops it again.
            //
            // Left unguarded, that cycle runs to the iteration limit when it
            // spans objective progress, which the gh#974 cycle guard (it keys
            // on an unchanged objective) cannot see: QFORPLAN and QFFFFF80
            // ended `MaxIter` on a QP the unpruned loop solves. #1047 stood
            // the trigger down the first time a prune removed a slot it had
            // already removed in the pass. That lost QGFRDXPN: its elastic
            // phase-1 repeats a slot at iteration 73 of its first pass, and
            // with the counting prune off the over-full set factors, its
            // multipliers fail stationarity, and the stationarity prune below
            // takes over the same cycle — 992 times, out of sight of the cycle
            // guard because that branch `continue`s, until the rank-repair
            // budget is gone and the pass ends in a hard singular-KKT error
            // (`ErrorInStepComputation`, 11445 iterations). Unguarded, each of
            // that phase-1's passes instead ends `MaxIter` at the cycle guard
            // within 24 prunes and the phase-2 solve from there is optimal.
            //
            // The three defects on that path are fixed separately: the
            // stationarity prune has its own cycle guard, an exhausted repair
            // budget ends the pass as `MaxIter`, and the elastic phase-1 checks
            // the rows before it calls a point feasible. They do not make the
            // stand-down safe. With all three, the stand-down rule still ends
            // QGFRDXPN `MaxIter`: an over-full set left unpruned yields steps
            // that leave the active rows, and passes run that way return
            // "optimal" points violating the original rows by up to 5.2e4,
            // which every recovery then rejects.
            //
            // So the trigger stands down after `COUNT_PRUNE_CAP` prunes in a
            // pass rather than on the first repeat. This is a measured bound,
            // not a derived one, and the outcome is not monotone in it
            // (gh#1076): QGFRDXPN needs at least 24; QFORPLAN solves at 16,
            // 20, 32 and 40 and cycles to `MaxIter` at 24, 28, 48 and 64, with
            // or without the three fixes. Ending the pass at the cap or at the
            // first repeat, instead of standing down, loses QFORPLAN. 32 is
            // the value measured over all 138 Maros-Meszaros problems. The
            // factorization-failure repair below is unaffected.
            if ac > qp.n && *budget > 0 && self.count_prune.prunes < COUNT_PRUNE_CAP {
                if self.prune_dependent_active(qp, working, n_changes) {
                    *budget -= 1;
                    *pruned = true;
                    ac = active_slot_count(working);
                    self.count_prune.prunes += 1;
                }
            }
            let mut reset = schur.reset(&mut self.linsol, qp, working, ac as i32, opts);
            // Past `COUNT_PRUNE_CAP` the counting trigger stands down and the
            // over-full set is deliberately left to the factorization, which
            // climbed its ladder to whatever δ factored (see above: pruning
            // there is what cycled QFORPLAN). The B6 probe (gh#1206) would
            // turn that into a failure the repair below prunes after all, so
            // a stood-down pass keeps the old ladder.
            if ac > qp.n
                && self.count_prune.prunes >= COUNT_PRUNE_CAP
                && matches!(&reset, Err(e) if e.is_rank_deficient_working_set())
            {
                let no_probe = QpOptions {
                    dual_shift_probe: 0.0,
                    ..opts.clone()
                };
                reset = schur.reset(&mut self.linsol, qp, working, ac as i32, &no_probe);
            }
            // The layout is saved whatever the reset returned: a reset that
            // fails can still have refused the stable layout, and a later
            // solve on the same pattern should not pay that failure again
            // (gh#1345 review 7).
            if !self.pin_repair
                && let Some(layout) = schur.layout()
            {
                self.schur_layout = Some(layout);
            }
            match reset {
                Ok(()) => return Ok(()),
                Err(e) if e.is_recoverable_factorization_failure() => {
                    if *budget == 0 {
                        return Err(e);
                    }
                    // Already full rank ⇒ the failure is not a rank deficiency
                    // this guard can repair; do not loop on it. Unless the
                    // deadline has passed: the rank scan behind the prune runs
                    // under it and, past it, reports nothing to drop
                    // (gh#1206 B5), so "nothing pruned" is then a cut-off, not
                    // a verdict on the working set.
                    if !self.prune_dependent_active(qp, working, n_changes)
                        && !self.prune_dependent_rows_pivoted(qp, working, n_changes)
                    {
                        if crate::deadline::expired() {
                            return Err(QpError::DeadlineExpired);
                        }
                        return Err(e);
                    }
                    *budget -= 1;
                    *pruned = true;
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// Drop the active rows and bounds whose normals depend on the others
    /// (see [`independent_active_subset`]). Returns whether anything went.
    fn prune_dependent_active(
        &mut self,
        qp: &QpProblem,
        working: &mut WorkingSet,
        n_changes: &mut u32,
    ) -> bool {
        let active_cons: Vec<usize> = (0..qp.m)
            .filter(|&i| working.constraints[i].is_active())
            .collect();
        let active_bounds: Vec<usize> = (0..qp.n)
            .filter(|&i| working.bounds[i].is_active())
            .collect();
        let (kc, kb) =
            independent_active_subset(&mut self.linsol, qp, &active_cons, &active_bounds);
        if kc.len() == active_cons.len() && kb.len() == active_bounds.len() {
            return false;
        }
        let mut keep_c = vec![false; qp.m];
        for &i in &kc {
            keep_c[i] = true;
        }
        let mut keep_b = vec![false; qp.n];
        for &i in &kb {
            keep_b[i] = true;
        }
        for &i in &active_cons {
            if !keep_c[i] {
                working.constraints[i] = ConsStatus::Inactive;
                *n_changes += 1;
                crate::deadline::charge_working_set_change();
            }
        }
        for &i in &active_bounds {
            if !keep_b[i] {
                working.bounds[i] = BoundStatus::Inactive;
                *n_changes += 1;
                crate::deadline::charge_working_set_change();
            }
        }
        true
    }

    /// Drop the active rows [`independent_active_rows_pivoted`] finds dependent.
    /// Returns whether anything went.
    fn prune_dependent_rows_pivoted(
        &mut self,
        qp: &QpProblem,
        working: &mut WorkingSet,
        n_changes: &mut u32,
    ) -> bool {
        let active_cons: Vec<usize> = (0..qp.m)
            .filter(|&i| working.constraints[i].is_active())
            .collect();
        let active_bounds: Vec<usize> = (0..qp.n)
            .filter(|&i| working.bounds[i].is_active())
            .collect();
        let started = std::time::Instant::now();
        let kept = independent_active_rows_pivoted(qp, &active_cons, &active_bounds);
        self.linsol.note_rank_test_time(started.elapsed());
        let Some(kept) = kept.filter(|k| k.len() < active_cons.len()) else {
            return false;
        };
        for &i in &active_cons {
            if kept.binary_search(&i).is_err() {
                working.constraints[i] = ConsStatus::Inactive;
                *n_changes += 1;
                crate::deadline::charge_working_set_change();
            }
        }
        true
    }

    /// [`Self::solve_general_schur_inner`], never returning worse than the
    /// optimum it reached before its polish (see the `Optimal` exit there).
    ///
    /// The polish moves `x` onto the working set and takes one more
    /// iteration so the multipliers belong to the moved point. On most
    /// problems that iteration is a null step and the residual only falls,
    /// but it is a fresh factorization, and on an ill-conditioned `H` it can
    /// come back worse: gh#958's QP at objective scale 100 (`‖H‖ ≈ 2.4e10`,
    /// rank 2) went from a dual residual certified `Optimal` to 0.11. So the
    /// pre-polish solution is kept aside, and whatever the polished run ends
    /// in — a worse optimum, a limit, an error — it is what comes back.
    fn solve_general_schur(
        &mut self,
        qp: &QpProblem,
        ws: Option<&QpWarmStart>,
        opts: &QpOptions,
    ) -> Result<QpSolution, QpError> {
        let out = self.solve_general_schur_pass(qp, ws, opts);
        #[cfg(test)]
        pass_ledger::record(ws.is_some(), &out);
        out
    }

    /// [`Self::solve_general_schur`]'s body: one Schur-path pass, polish
    /// included.
    fn solve_general_schur_pass(
        &mut self,
        qp: &QpProblem,
        ws: Option<&QpWarmStart>,
        opts: &QpOptions,
    ) -> Result<QpSolution, QpError> {
        let mut pre_polish = None;
        // Passes nest (the elastic phase solves through this path too), so
        // the outer pass's counting-prune memory is set aside, not cleared.
        let outer_prune = std::mem::take(&mut self.count_prune);
        let res = self.solve_general_schur_inner(qp, ws, opts, &mut pre_polish);
        self.count_prune = outer_prune;
        let Some(mut pre) = pre_polish else {
            return res;
        };
        if let Ok(sol) = &res {
            if sol.status == QpStatus::Optimal
                && active_kkt_residual(qp, sol) <= active_kkt_residual(qp, &pre)
            {
                return res;
            }
            pre.stats = sol.stats.clone();
        }
        Ok(pre)
    }

    fn solve_general_schur_inner(
        &mut self,
        qp: &QpProblem,
        ws: Option<&QpWarmStart>,
        opts: &QpOptions,
        pre_polish: &mut Option<QpSolution>,
    ) -> Result<QpSolution, QpError> {
        let started = Instant::now();
        let n = qp.n;
        let m = qp.m;
        let m_total = m + n;
        let mut n_refactor: u32 = 0;
        let mut n_changes: u32 = 0;
        let mut n_schur_updates: u32 = 0;
        // Rank repairs allowed for this solve. Generous relative to the number
        // of genuinely dependent rows a degenerate vertex carries, but finite —
        // see `schur_reset_rank_repaired` on why a cap is needed here and not
        // on the refactor path.
        let mut rank_repair_budget: u32 = (qp.n + qp.m).min(1000) as u32;
        #[cfg(test)]
        if let Some(b) = issue1076_tests::budget_override() {
            rank_repair_budget = b;
        }
        // Set by a rank repair; tells the pin repair to re-freeze its reference
        // residuals (see there).
        let mut pruned = false;
        // The refactor path's rate-aware rank-tabu (see `solve_general`), for
        // slots the stationarity prune below drops. A dropped slot is a
        // combination of the kept ones and has true rate 0 along the next
        // step; without the tabu its drift rate re-added it at once. gh#1347:
        // on an unbounded LP the step after the prune was the recession ray,
        // `‖p‖∞ = 1.6e8`, and the pruned bound `x₂ ≥ 3` read a rate of
        // `3e-8` against `feas_tol` and blocked it — prune, step, re-add,
        // prune, until the repair budget ran out and the dependent working
        // set's `1e16` multipliers were reported `Optimal`.
        let mut tabu_cons = vec![false; m];
        let mut tabu_bounds = vec![false; n];

        let (mut x, mut working) = if let Some(w) = ws {
            (w.x.clone(), w.working.clone())
        } else {
            match self.cold_general_initial(qp, opts, &mut n_refactor)? {
                Some(p) => p,
                None => return self.solve_elastic(qp, opts),
            }
        };

        for (i, &status) in working.bounds.iter().enumerate() {
            match status {
                BoundStatus::AtLower | BoundStatus::Fixed => x[i] = qp.xl[i],
                BoundStatus::AtUpper => x[i] = qp.xu[i],
                BoundStatus::Inactive => {}
            }
        }

        // Initialize Schur and factor the base K_max.
        // Pattern-stable K_max above `SOFT_DROP_MIN_DIM` (gh#1345 P1/P2),
        // laid out around the warm start.
        let prior = if self.pin_repair {
            None
        } else {
            self.schur_layout.as_ref()
        };
        let reports_fill = self.linsol.reports_factor_nnz();
        let mut schur = crate::schur::SchurState::for_problem_at(
            qp,
            &x,
            &working,
            prior,
            reports_fill,
            opts.schur_stable_indefinite,
        )
        .with_lean_backsolves(opts.schur_lean_backsolves);
        // gh#1360: a warm start pinned on this pass's stable K_max left that
        // factor in the linear solver. If nothing was factored or rank-tested
        // since, the first reset reuses it when it would factor the same
        // matrix, bit for bit, against the same inertia.
        if let Some(pf) = self.pinned_factor.as_mut()
            && pf.on_k_max
            && std::ptr::eq(pf.h, qp.h)
            && std::ptr::eq(pf.a, qp.a)
            && pf.n_factor == self.linsol.time_split().n_factor
            && pf.rank_guard_calls == self.linsol.rank_guard_calls()
            && let Some(kkt) = pf.k_max.take()
        {
            schur.offer_factor(kkt, pf.expected_neg, pf.n_factor);
        }
        // A deadline that passes inside the reset ends the pass as the loop's
        // own deadline check does, with the work done so far. Propagated, it
        // reached the entry point, whose cut-off reports zero counts.
        match self.schur_reset_rank_repaired(
            &mut schur,
            qp,
            &mut working,
            opts,
            &mut n_changes,
            &mut rank_repair_budget,
            &mut pruned,
        ) {
            Ok(()) => {}
            Err(QpError::DeadlineExpired) => {
                return Ok(cut_off_solution(
                    qp,
                    Some(&x),
                    n_refactor,
                    n_changes,
                    n_schur_updates,
                    false,
                ));
            }
            Err(e) => return Err(e),
        }
        n_refactor += 1;

        // GMSW EXPAND τ — same semantics as in solve_general.
        let mut expand_tol = opts.expand_tol_initial;

        // ---- Null-iteration guard (numerical floor / SMW drift) ----
        //
        // An iteration that takes the full step (`α = 1`, no blocker added)
        // lands, in exact arithmetic, exactly on the minimizer of the current
        // working set — so the very next `‖p‖∞` is zero and the loop moves on
        // to the drop test. When it is *not* zero, the limit is the linear
        // algebra rather than the algorithm, and the loop repeats a literal
        // no-op until `max_iter`. Both variants were measured on
        // Maros-Mészáros `CVXQP3_S` (3650 of its 3750 iterations were such
        // no-ops):
        //
        //   * SMW drift — after 15 accumulated rank-2 updates the direction
        //     no longer lies in the active rows' null space at all
        //     (`‖A_W p‖∞ ≈ 1e-3`), so the "full Newton step" is not one.
        //     Discarding the update layer and refactoring cures this.
        //   * Noise floor — in the `γ = 1e6` elastic phase-1 the active-set
        //     KKT is solved to `‖r‖∞ ≈ 1e-9`, which is all the conditioning
        //     allows, and that leaves `‖p‖∞ ≈ 1.9e-9` permanently above the
        //     `opt_tol = 1e-9` stationarity test. No refactor helps; the
        //     iterate simply *is* stationary to attainable precision.
        //
        // So: on the first no-op, refactor. If a fresh factor still cannot
        // shrink the step, accept the iterate as stationary for this working
        // set and let the drop test run. Accepting is safe — `QpSolver::solve`
        // re-audits feasibility and the convex driver re-measures the KKT
        // error, so a point that is not really optimal is demoted, not
        // believed — and it is strictly better than spending the whole budget
        // re-deriving the same step.
        // Residual of each active slot when it entered the working set; see
        // the pin repair at the top of the loop.
        let mut frozen_resid: Vec<Option<Number>> = vec![None; m_total];
        let pin_repair = self.pin_repair;
        let mut prev_p_inf = Number::INFINITY;
        let mut prev_was_null_step = false;
        let mut floor_refactored = false;
        /// A genuine Newton step drives `‖p‖∞` to round-off, so anything short
        /// of halving it means the step accomplished nothing.
        const NULL_STEP_GAIN: Number = 0.5;

        // Cycle guard (gh#974). While the objective does not move, record each
        // working set the loop passes through; the loop is deterministic in
        // the working set and `x`, so meeting the same set again at the same
        // point means it is going round a cycle, and the remaining budget
        // cannot change that. In the convex feasibility phase-1 of
        // Maros-Meszaros `QSCFXM1` four pivots at `α = 0` — drop 647, drop
        // 644, add 647, add 644 — repeated 1740 times, twice, spending both
        // passes' full 6960-iteration budgets to end `MaxIter` where they
        // stood. Stopping reports the same `MaxIter` from the same point.
        let mut streak_obj = Number::NAN;
        let mut seen_sets: std::collections::HashMap<u64, u32> = std::collections::HashMap::new();
        let trace = std::env::var("POUNCE_QP_TRACE").is_ok();
        // `QpOptions::max_stall_iters`, by the refactor path's improvement
        // test; this path has no Bland latch to share the count with.
        let mut best_obj = Number::INFINITY;
        let mut stall_iters: u32 = 0;
        // The same guard for the stationarity prune below, which `continue`s
        // before the one above can see it. It keeps its own record, and
        // compares objectives to round-off rather than bit for bit: between
        // two of its prunes the loop takes ordinary iterations whose
        // objective drifts in the last bits, and each such drift clears the
        // main guard's record (gh#1076).
        let mut prune_cycle = PruneCycleGuard::default();
        // The slot dropped on the previous iteration, and those `judge_reblock`
        // put back, which stay active until `x` moves.
        let mut just_dropped: Option<BlockerTarget> = None;
        let mut undroppable = vec![false; m + n];
        // Shifted steps in a row that nothing blocked. One lands short of the
        // working set's minimizer whatever its length, so on a strictly convex
        // Hessian a second says the shift stands in for dependent rows; each
        // is a gradient step, and `max_iter` of them were taken.
        let mut shifted_steps = 0;
        // The objective at the last prune for a bad factor. A second one before
        // it falls only undoes the steps between them: at a degenerate vertex
        // each let some 15 rows go, and as many steps of length 0 took them back.
        let mut pruned_at: Option<Number> = None;
        // Whether this pass has taken its last correction; see
        // `newton_step_is_left`.
        let mut corrected = false;
        // A mid-pass reset that fails after the rank-repair budget is spent
        // ends the pass the way the cycle guard does: `MaxIter` at the
        // current iterate, which every caller treats as "unfinished" and
        // recovers from. It used to propagate as a hard
        // `LinearSolverFailure`, which ends the whole attempt: on QGFRDXPN's
        // elastic phase-1 that discarded a feasible point and reported
        // `ErrorInStepComputation` (gh#1076). The budget is a limit, like
        // `max_iter`, and is reported like one. The reset before the loop
        // keeps `?`: there is no iterate yet to hand back.
        macro_rules! reset_or_stop {
            ($lbl:lifetime) => {
                match self.schur_reset_rank_repaired(
                    &mut schur,
                    qp,
                    &mut working,
                    opts,
                    &mut n_changes,
                    &mut rank_repair_budget,
                    &mut pruned,
                ) {
                    Ok(()) => {}
                    Err(e) if reset_failure_ends_pass(&e, rank_repair_budget) => {
                        break $lbl;
                    }
                    // As for the reset before the loop: a cut-off with the
                    // work done, not a bare error the entry point reports
                    // as zero work.
                    Err(QpError::DeadlineExpired) => {
                        return Ok(cut_off_solution(
                            qp,
                            Some(&x),
                            n_refactor,
                            n_changes,
                            n_schur_updates,
                            false,
                        ));
                    }
                    Err(e) => return Err(e),
                }
            };
        }
        'iters: for _iter in 0..opts.max_iter {
            crate::deadline::charge_iteration();
            if crate::deadline::expired() {
                return Ok(cut_off_solution(
                    qp,
                    Some(&x),
                    n_refactor,
                    n_changes,
                    n_schur_updates,
                    false,
                ));
            }
            let hx = h_times_x(qp.h, &x);
            let mut rhs = vec![0.0; n + m_total];
            for (rhs_i, (hx_i, &g_i)) in rhs[..n].iter_mut().zip(hx.iter().zip(qp.g.iter())) {
                *rhs_i = -(hx_i + g_i);
            }
            // Pin repair, l1-elastic phase-1 only. Each active slot's
            // right-hand side is zero unless its residual has drifted more than
            // `feas_tol` (scaled like the quantity's own round-off) from the
            // value it had when the slot entered the working set; then it is
            // that drift, so the next step undoes it. Outside phase-1, and for
            // every pin within tolerance, the old zero RHS stands bit for bit.
            //
            // gh#971: an elastic slack active at 0 carried the SMW solve's
            // pin-row error (`p = −1.26e-11`) after five rank-2 updates, the
            // model step cap took `α = 5195` along a near-flat δ-shifted
            // direction (gh#416), and the slack landed at `−6.6e-8` — below its
            // own bound, where the zero-RHS loop never moved it back. Phase-1
            // reported `Optimal` at a point the elastic feasibility check
            // rejected, and a full-rank two-row QP came back `MaxIter` that the
            // refactor path solves in nine pivots.
            //
            // Why so narrow, on measurement. The same repair on every Schur
            // solve lost Maros-Meszaros `QSHARE2B` (acceptable → hard error
            // under `qp-active-set`): outside phase-1 some solves move their
            // active constraints far beyond round-off, and pulling those back
            // derails them. Applying it to every slot ungated lost `CVXQP3_S`;
            // refactoring before every amplified step instead (which re-chooses
            // the inertia shift, so it changes the direction and not just its
            // accuracy) took gh#974's hardest seeds from 8 failures to 18;
            // zeroing pinned `p_j`, or correcting bounds only, broke gh#958 at
            // objective scale 100.
            //
            // A rank repair re-freezes every reference (gh#974). The residuals
            // were recorded against a working set that no longer exists, and a
            // nonzero right-hand side on the kept rows gives the rows just
            // pruned — combinations of them — a rate along the next direction
            // that should have been zero, so the ratio test re-adds them at
            // `α = 0` and the repair prunes them again. The Maros-Meszaros
            // `QSCFXM1` phase-1 cycled that way on three rows (966–968 active
            // for its 965 elastic variables) until the repair budget ran out
            // and the solve surfaced a hard singular-KKT error.
            if pruned {
                pruned = false;
                frozen_resid.iter_mut().for_each(|r| *r = None);
            }
            {
                let ax_w = a_times_x(qp.a, &x, m);
                // Size of the terms that cancel in each row — the scale its
                // round-off lives on, and the one the consistency gate in
                // `PrunedEqualities::dropped_rows_hold` already uses.
                let mut row_mag = vec![0.0; m];
                for k in 0..qp.a.irows().len() {
                    let i = (qp.a.irows()[k] - 1) as usize;
                    let j = (qp.a.jcols()[k] - 1) as usize;
                    row_mag[i] += (qp.a.values()[k] * x[j]).abs();
                }
                let gate = |slot: &mut Option<Number>, r: Number, scale: Number| -> Number {
                    let d = r - *slot.get_or_insert(r);
                    if pin_repair && d.abs() > opts.feas_tol * scale {
                        d
                    } else {
                        0.0
                    }
                };
                for i in 0..m {
                    let target = match working.constraints[i] {
                        ConsStatus::AtLower | ConsStatus::Equality => qp.bl[i],
                        ConsStatus::AtUpper => qp.bu[i],
                        ConsStatus::Inactive => {
                            frozen_resid[i] = None;
                            continue;
                        }
                    };
                    let scale = 1.0_f64.max(target.abs()).max(row_mag[i]);
                    rhs[n + i] = gate(&mut frozen_resid[i], target - ax_w[i], scale);
                }
                for j in 0..n {
                    let target = match working.bounds[j] {
                        BoundStatus::AtLower | BoundStatus::Fixed => qp.xl[j],
                        BoundStatus::AtUpper => qp.xu[j],
                        BoundStatus::Inactive => {
                            frozen_resid[m + j] = None;
                            continue;
                        }
                    };
                    let scale = 1.0_f64.max(target.abs());
                    rhs[n + m + j] = gate(&mut frozen_resid[m + j], target - x[j], scale);
                }
            }
            // A singular Schur complement is a normal event in SMW updating,
            // not a solver breakdown: the accumulated rank-2 updates can leave
            // the small dense block `S` singular while the underlying
            // active-set KKT is perfectly well conditioned. Recover the way the
            // count-based path already does — discard the update layer and
            // refactor `K_max` against the current working set — then redo the
            // solve. Nothing but the failed `S⁻¹` is thrown away, so the answer
            // is unchanged; this is what keeps the Schur path a pure
            // *performance* switch.
            //
            // Without this recovery the entire solve aborted with
            // `LinearSolverFailure("Schur block is singular …")` on problems the
            // refactor path solves exactly — the reason the Schur path could not
            // be turned on by default. See `tests/schur_vs_refactor.rs`.
            let rhs_backup = rhs.clone();
            if let Err(e) = schur.solve(&mut self.linsol, &mut rhs) {
                if !e.is_recoverable_factorization_failure() {
                    return Err(e);
                }
                reset_or_stop!('iters);
                n_refactor += 1;
                // `solve` writes through `rhs`, so restore it before retrying.
                rhs.copy_from_slice(&rhs_backup);
                schur.solve(&mut self.linsol, &mut rhs)?;
            }
            if crate::deadline::expired() {
                return Ok(cut_off_solution(
                    qp,
                    Some(&x),
                    n_refactor,
                    n_changes,
                    n_schur_updates,
                    false,
                ));
            }

            let mut p: Vec<Number> = rhs[..n].to_vec();
            let mut p_inf = step_inf_norm(&p);
            if p_inf.is_nan() {
                return Ok(numerical_breakdown(
                    qp,
                    x,
                    working,
                    vec![0.0; m],
                    QpStats {
                        n_working_set_changes: n_changes,
                        n_refactor,
                        n_schur_updates,
                        time: started.elapsed(),
                        ..Default::default()
                    },
                ));
            }

            if trace {
                // Residual of the *active-set* KKT system at (p, λ), as the
                // stationarity guard below measures it (doubled precision,
                // gh#1347; plain sums printed `0` for a residual of 1).
                // Row block 1: (H + δI) p + Σ_active a_i λ_i = -(Hx + g)
                // Row block 2: a_iᵀ p = 0 for every active row / bound.
                let r1n = active_stationarity_residual(
                    qp,
                    &working,
                    &x,
                    &p,
                    &rhs,
                    schur.shift(),
                    self.linsol.stabilized_columns(),
                );
                let ap_dbg = a_times_x(qp.a, &p, m);
                let mut r2 = 0.0_f64;
                for i in 0..m {
                    if working.constraints[i].is_active() {
                        r2 = r2.max(ap_dbg[i].abs());
                    }
                }
                for j in 0..n {
                    if working.bounds[j].is_active() {
                        r2 = r2.max(p[j].abs());
                    }
                }
                eprintln!(
                    "[qp] it={_iter} RES stat={r1n:.3e} actrow={r2:.3e} pinf={p_inf:.3e} sdim={} nact={}",
                    schur.n_schur_updates() * 2,
                    active_slot_count(&working)
                );
            }

            // A pin repair moves the active rows on purpose, so the step is not
            // along their null space and `judge_step` has nothing to say.
            let repairing = rhs_backup[n..].iter().any(|&r| r != 0.0);
            let (kind, slope) = if repairing {
                let raw = p.iter().zip(&rhs_backup[..n]).map(|(p, r)| -p * r).sum();
                (StepKind::Descent, raw)
            } else {
                judge_step(
                    qp,
                    &working,
                    &hx,
                    &p,
                    &rhs[n..],
                    schur.shift(),
                    self.linsol.stabilized_columns(),
                    opts.opt_tol,
                )
            };
            // Except whether it lands them where it was solved to. With one more
            // active row than variables, a repair missed its rows by twice its
            // own length (Maros-Meszaros `QSCAGR25`).
            let missed = repairing
                && !meets_active_rows(
                    qp,
                    &working,
                    &p,
                    &a_times_x(qp.a, &p, m),
                    Some(&rhs_backup[n..]),
                    1e-6,
                );
            // Null-iteration guard — see the note above the loop.
            let hidden = !repairing
                && kind != StepKind::RoundOff
                && p_inf <= opts.opt_tol
                && shift_hides_gradient(p_inf, schur.shift(), &hx, qp.g);
            let mut stationary = !hidden && (p_inf <= opts.opt_tol || kind == StepKind::RoundOff);
            let pruned_here =
                pruned_at.is_some_and(|o| same_to_roundoff(o, quad_objective(qp, &x)));
            if !stationary
                && !pruned_here
                && (hidden || missed || kind == StepKind::BadFactor || shifted_steps == 2)
                && rank_repair_budget > 0
            {
                let before = working.clone();
                if self.prune_dependent_active(qp, &mut working, &mut n_changes) {
                    mark_dropped(&before, &working, &mut tabu_cons, &mut tabu_bounds);
                    just_dropped = None;
                    shifted_steps = 0;
                    pruned_at = Some(quad_objective(qp, &x));
                    if trace {
                        eprintln!(
                            "[qp] it={_iter} PRUNE bad factor nact={}",
                            active_slot_count(&working)
                        );
                    }
                    rank_repair_budget -= 1;
                    pruned = true;
                    reset_or_stop!('iters);
                    n_refactor += 1;
                    prev_was_null_step = false;
                    floor_refactored = false;
                    if prune_cycle.closes(quad_objective(qp, &x), working_set_key(&working)) {
                        break;
                    }
                    continue;
                }
            }
            let short = if hidden {
                free_step(&working, &mut p)
            } else {
                None
            };
            // Nothing left to move.
            stationary |= hidden && short.is_none();
            if !stationary && prev_was_null_step && p_inf > NULL_STEP_GAIN * prev_p_inf {
                if floor_refactored {
                    // A fresh factor already failed to shrink the step: this is
                    // the attainable-accuracy floor, not update drift.
                    stationary = true;
                } else {
                    floor_refactored = true;
                    reset_or_stop!('iters);
                    n_refactor += 1;
                    prev_was_null_step = false;
                    prev_p_inf = Number::INFINITY;
                    continue;
                }
            }
            prev_p_inf = p_inf;

            // Multipliers are only worth reading if they solve the system
            // they came from. A working set whose normals are dependent
            // makes the KKT matrix singular; when the factorization says so,
            // the reset above prunes it, but whether a pivot this small is
            // *reported* is the backend's call and moves with platform and
            // version. On Netlib DEGEN2 a 473-slot set on 473 variables
            // factored without complaint and returned `λ = 3.7e15` with a
            // stationarity residual of 9.5; the drop test read that as the
            // most violated multiplier, dropped the row, re-added it at
            // `α = 0`, and two-cycled until the cycle guard stopped it. The
            // same run solved on x86 with feral 0.18 and failed on arm64 and
            // on feral 0.19 — the pivots, not the vertex, decided it.
            // The pre-prune set, kept only when the guard fires, so the
            // rank-tabu can mark what the prune dropped.
            let before_prune = (stationary
                && rank_repair_budget > 0
                && active_stationarity_residual(
                    qp,
                    &working,
                    &x,
                    &p,
                    &rhs,
                    schur.shift(),
                    self.linsol.stabilized_columns(),
                ) > Number::EPSILON.sqrt()
                    * (1.0 + rhs_backup[..n].iter().fold(0.0_f64, |a, v| a.max(v.abs()))))
            .then(|| working.clone());
            if let Some(before_prune) = before_prune
                && self.prune_dependent_active(qp, &mut working, &mut n_changes)
            {
                mark_dropped(&before_prune, &working, &mut tabu_cons, &mut tabu_bounds);
                just_dropped = None;
                if trace {
                    eprintln!(
                        "[qp] it={_iter} PRUNE multipliers fail stationarity nact={}",
                        active_slot_count(&working)
                    );
                }
                rank_repair_budget -= 1;
                pruned = true;
                reset_or_stop!('iters);
                n_refactor += 1;
                prev_was_null_step = false;
                floor_refactored = false;
                // Cycle guard for this branch (see `PruneCycleGuard`).
                if prune_cycle.closes(quad_objective(qp, &x), working_set_key(&working)) {
                    break;
                }
                continue;
            }

            // Rate below which a row or bound does not block. Lowered with `p`
            // for a step taken only because the point is no optimum: every
            // component is then below `opt_tol`, and its length is the ratio
            // test's to choose.
            let mut rate_tol = opts.feas_tol;
            if let Some(len) = short {
                p_inf = len;
                rate_tol = opts.feas_tol * len.min(1.0);
            }
            if stationary {
                let mut worst: Option<(DropTarget, Number)> = None;
                // The worst multiplier among the slots put back.
                let mut withheld = 0.0_f64;
                for slot in 0..m_total {
                    if !crate::schur::SchurState::slot_active(&working, slot) {
                        continue;
                    }
                    let lam = rhs[n + slot];
                    let (target, viol) = if slot < m {
                        let v = match working.constraints[slot] {
                            ConsStatus::AtLower => lam,
                            ConsStatus::AtUpper => -lam,
                            ConsStatus::Equality => 0.0,
                            ConsStatus::Inactive => unreachable!(),
                        };
                        (DropTarget::Cons(slot), v)
                    } else {
                        let var = slot - m;
                        let v = match working.bounds[var] {
                            BoundStatus::AtLower => lam,
                            BoundStatus::AtUpper => -lam,
                            BoundStatus::Fixed => 0.0,
                            BoundStatus::Inactive => unreachable!(),
                        };
                        (DropTarget::Bound(var), v)
                    };
                    if undroppable[slot] {
                        withheld = withheld.max(viol);
                    } else if viol > worst.map(|(_, w)| w).unwrap_or(opts.opt_tol) {
                        worst = Some((target, viol));
                    }
                }

                if let Some((target, _)) = worst {
                    shifted_steps = 0;
                    let slot = match target {
                        DropTarget::Cons(i) => {
                            just_dropped = Some(BlockerTarget::Cons(i, working.constraints[i]));
                            working.constraints[i] = ConsStatus::Inactive;
                            i
                        }
                        DropTarget::Bound(i) => {
                            just_dropped = Some(BlockerTarget::Bound(i, working.bounds[i]));
                            working.bounds[i] = BoundStatus::Inactive;
                            m + i
                        }
                    };
                    if trace {
                        eprintln!(
                            "[qp] it={_iter} DROP slot={slot} viol={:.3e} obj={:.12e} nact={} pinf={:.2e}",
                            worst.unwrap().1,
                            quad_objective(qp, &x),
                            active_slot_count(&working),
                            p_inf
                        );
                    }
                    // A drop enlarges the null space of the active rows, and on
                    // a Hessian not known PSD that can expose negative
                    // curvature the cached factor was never checked against:
                    // the rank-2 update does not re-run inertia control, so the
                    // next "Newton step" would be a saddle direction. Refactor
                    // instead, which runs §4.5 inertia control on the new set
                    // (gh#1054; this was the documented gap that kept the
                    // Schur path opt-in on the SQP arm, whose exact Hessian is
                    // `Indefinite`). Adds only shrink the null space and keep
                    // the cheap update; on a PSD Hessian, drops do too.
                    //
                    // Unless the update's inertia can be read without the
                    // refactorization (gh#1206 P1): by Haynsworth additivity
                    // `In(K_W)` follows from the base factor's count and the
                    // small Schur block (`SchurState::updated_neg_evals`).
                    // When it is the `|W|` negatives the new working set
                    // needs, the update *is* what inertia control would
                    // accept at δ = 0, so it is kept; otherwise — wrong
                    // count, a block too near singular to count, or a base
                    // factor carrying a shift that a fresh δ = 0 attempt
                    // might no longer need — the drop refactors as before.
                    // On the gh#1206 handover QP every drop refactorized
                    // (4.8 s each at `dim = 448 117`).
                    if qp.hessian_inertia != HessianInertia::Psd {
                        let mut kept = false;
                        if opts.schur_drop_inertia_test
                            && schur.shift() == 0.0
                            && schur.has_room_for_update(opts)
                        {
                            match schur.apply_change(&mut self.linsol, qp, slot, false) {
                                Ok(()) => {
                                    let want = active_slot_count(&working) as i32;
                                    let got = schur.updated_neg_evals();
                                    kept = got == Some(want);
                                    if trace {
                                        eprintln!(
                                            "[qp] it={_iter} DROP inertia via Schur block: \
                                             {got:?} negative, want {want} → {}",
                                            if kept { "update kept" } else { "refactor" }
                                        );
                                    }
                                }
                                Err(e) if e.is_recoverable_factorization_failure() => {}
                                Err(e) => return Err(e),
                            }
                        }
                        if kept {
                            n_changes += 1;
                            crate::deadline::charge_working_set_change();
                            n_schur_updates += 1;
                            prev_was_null_step = false;
                            floor_refactored = false;
                            continue;
                        }
                        reset_or_stop!('iters);
                        n_refactor += 1;
                        n_changes += 1;
                        crate::deadline::charge_working_set_change();
                        prev_was_null_step = false;
                        floor_refactored = false;
                        continue;
                    }
                    // Degenerate rank-2 update ⇒ refactor instead. `working`
                    // already carries this drop, so resetting against it
                    // reaches exactly the state the update was meant to
                    // produce, without the update.
                    if let Err(e) = schur.apply_change(&mut self.linsol, qp, slot, false) {
                        if !e.is_recoverable_factorization_failure() {
                            return Err(e);
                        }
                        reset_or_stop!('iters);
                        n_refactor += 1;
                    }
                    n_changes += 1;
                    crate::deadline::charge_working_set_change();
                    n_schur_updates += 1;
                    if schur.needs_reset(opts) {
                        reset_or_stop!('iters);
                        n_refactor += 1;
                    }
                    // The working set changed, so the next step is a fresh
                    // Newton step, not a repeat: re-arm the null-iteration
                    // guard.
                    prev_was_null_step = false;
                    floor_refactored = false;
                    continue;
                }

                if !withheld_is_round_off(withheld, &rhs[n..]) {
                    break;
                }

                // Optimal.
                let mut lambda_g = vec![0.0; m];
                for s in 0..m {
                    if working.constraints[s].is_active() {
                        lambda_g[s] = rhs[n + s];
                    }
                }
                let mut lambda_x = vec![0.0; n];
                for j in 0..n {
                    if working.bounds[j].is_active() {
                        lambda_x[j] = -rhs[n + m + j];
                    }
                }

                let mut short_step = None;
                if gradient_is_unbalanced(qp, &hx, &lambda_g, &lambda_x, opts.opt_tol) {
                    let before = working.clone();
                    let dependent = rank_repair_budget > 0
                        && self.prune_dependent_active(qp, &mut working, &mut n_changes);
                    if dependent {
                        mark_dropped(&before, &working, &mut tabu_cons, &mut tabu_bounds);
                        just_dropped = None;
                        shifted_steps = 0;
                        rank_repair_budget -= 1;
                        pruned = true;
                        if trace {
                            eprintln!(
                                "[qp] it={_iter} PRUNE no optimum: gradient unbalanced nact={}",
                                active_slot_count(&working)
                            );
                        }
                    }
                    // Without a prune, factor this working set before believing
                    // its `p`. The base factor may carry a shift only its own
                    // working set needed, and updates of a nearly singular one
                    // (steps of 1e14 on the way) can answer `p = 0` anywhere.
                    if dependent || schur.n_schur_updates() > 0 {
                        reset_or_stop!('iters);
                        n_refactor += 1;
                        prev_was_null_step = false;
                        floor_refactored = false;
                        if dependent
                            && prune_cycle.closes(quad_objective(qp, &x), working_set_key(&working))
                        {
                            break;
                        }
                        continue;
                    }
                    // Independent rows: the step is short, but it is a descent
                    // direction, and is taken below.
                    if schur.shift() > 0.0 {
                        short_step = free_step(&working, &mut p);
                    }
                }

                if let Some(len) = short_step {
                    p_inf = len;
                    rate_tol = opts.feas_tol * len.min(1.0);
                } else if !corrected
                    && p_inf > opts.opt_tol
                    && newton_step_is_left(qp, &working, &p, schur.shift())
                {
                    corrected = true;
                } else {
                    let sol = QpSolution {
                        obj: quad_objective(qp, &x),
                        x,
                        lambda_g,
                        lambda_x,
                        working,
                        status: QpStatus::Optimal,
                        stats: QpStats {
                            n_working_set_changes: n_changes,
                            n_refactor,
                            n_schur_updates,
                            used_phase1: false,
                            time: started.elapsed(),
                            ..Default::default()
                        },
                        unbounded_ray: None,
                    };
                    // Once per solve: land the active rows exactly and take one
                    // more iteration there, so the multipliers match the point.
                    // The caller keeps `sol` in case that comes back worse.
                    if pre_polish.is_none() {
                        if let Some(y) =
                            self.polish_onto_working_set(qp, &sol.x, &sol.working, opts)
                        {
                            x = y;
                            working = sol.working.clone();
                            n_changes += release_missed_slots(qp, &x, &mut working, opts.feas_tol);
                            // `x` may have left the slot dropped last, which must not
                            // be put back then.
                            just_dropped = None;
                            *pre_polish = Some(sol);
                            // The residuals these remember are gone. A pin
                            // repair steered back to them and left the rows
                            // again by all the polish had removed.
                            frozen_resid.fill(None);
                            // The projection factored on this solver's backend,
                            // so the Schur state's base factor is gone.
                            reset_or_stop!('iters);
                            n_refactor += 1;
                            prev_was_null_step = false;
                            floor_refactored = false;
                            continue;
                        }
                    }
                    return Ok(sol);
                }
            }

            // Ratio test — identical to solve_general but tracking
            // the slot index of the blocker for apply_change.
            let ap = a_times_x(qp.a, &p, m);
            let ax = a_times_x(qp.a, &x, m);

            let mut tabu = Tabu {
                bounds: &tabu_bounds,
                cons: &tabu_cons,
                p_inf,
                held_out: None,
            };
            rate_tol = rate_tol.max(RATE_PRECISION * p_inf);
            let mut candidates =
                blockers_above(qp, &working, &x, &ax, &p, &ap, Some(tabu), rate_tol);
            // §4.5 companion (gh #416): a δ-shifted direction is not
            // minimized by the unit step — see `model_step_cap`. The shift
            // lives in the cached base factor here rather than in a local,
            // and rank-2 updates never touch the H block, so `schur.shift()`
            // is the δ that produced this `p`.
            //
            // A pin repair is complete at 1, and is no ray: it moves the active
            // rows, whose bounds the ratio test does not look at.
            let model_cap = if repairing {
                1.0
            } else {
                let no_newton_step = schur.shift() > 0.0 || kind == StepKind::BadFactor;
                model_step_cap(
                    qp.h,
                    qp.g,
                    &hx,
                    &p,
                    slope,
                    no_newton_step,
                    kind,
                    &working.bounds,
                )
            };
            let alpha_cap = drift_step_cap(
                qp,
                &working,
                &p,
                &ap,
                Some(&rhs_backup[n..]),
                model_cap,
                opts.feas_tol,
            );

            // The slot dropped last cannot block this step; if it does, see
            // `judge_reblock`.
            let reblock = just_dropped.take().and_then(|t| {
                let slot = blocker_slot(t, m);
                candidates
                    .iter()
                    .find(|c| c.0 == t)
                    .map(|c| (t, slot, judge_reblock(qp, slot, c.2, p_inf, alpha_cap)))
            });
            let mut held_out = None;
            match reblock {
                Some((_, slot, Reblock::HoldOut)) => {
                    candidates.retain(|c| blocker_slot(c.0, m) != slot);
                    held_out = Some(slot);
                }
                Some((target, slot, Reblock::PutBack)) => {
                    match target {
                        BlockerTarget::Cons(i, side) => working.constraints[i] = side,
                        BlockerTarget::Bound(i, side) => working.bounds[i] = side,
                    }
                    undroppable[slot] = true;
                    if trace {
                        eprintln!("[qp] it={_iter} KEEP slot={slot}: its multiplier was round-off");
                    }
                    reset_or_stop!('iters);
                    n_refactor += 1;
                    n_changes += 1;
                    crate::deadline::charge_working_set_change();
                    continue;
                }
                None => {}
            }
            tabu.held_out = held_out;

            let (mut alpha, mut blocker) =
                select_blocker(&candidates, opts, expand_tol, false, alpha_cap);
            alpha = unblocked_unbounded_step(&candidates, model_cap, alpha);
            if let Some(tol) = long_step_rate_tol(alpha, rate_tol, opts.feas_tol) {
                candidates = blockers_above(qp, &working, &x, &ax, &p, &ap, Some(tabu), tol);
                (alpha, blocker) = select_blocker(&candidates, opts, expand_tol, false, alpha_cap);
            }
            // Only where the F2 certificate below would fire, so no other
            // step changes: re-ask "does anything block?" per unit of `p`.
            if candidates.is_empty()
                && !repairing
                && opts.certify_recession_ray
                && (!alpha.is_finite() || ray_is_unbounded_descent(qp.h, qp.g, &x, &p))
            {
                candidates = direction_scaled_blockers(
                    qp,
                    &working,
                    &x,
                    &ax,
                    &p,
                    &ap,
                    Some(tabu),
                    opts.feas_tol,
                );
                if !candidates.is_empty() {
                    (alpha, blocker) =
                        select_blocker(&candidates, opts, expand_tol, false, alpha_cap);
                }
            }

            // F2(a), Schur path. Same certificate as `solve_general`: an
            // empty candidate list means `+p` is feasible for every step
            // length, so a zero-curvature descent `p` is a recession ray.
            // The unconditional (un-gated on δ) check is safe because
            // `ray_is_unbounded_descent` rejects any direction with
            // measurable curvature (`‖Hp‖∞` above the 1e-10·‖H‖
            // structural-zero floor), so a PD-reduced-Hessian Newton step
            // never certifies. F2(b) — the negative-curvature sibling, an
            // infinite `alpha_cap` with nothing to block it — rides along.
            // Both are suppressed by `certify_recession_ray = false` (gh
            // #423); the α clamp below then takes the δ-shifted proximal
            // step instead.
            let certified = candidates.is_empty()
                && !repairing
                && opts.certify_recession_ray
                && (!alpha.is_finite() || ray_is_unbounded_descent(qp.h, qp.g, &x, &p))
                && ray_keeps_active_rows(qp, &working, &p, &ap);
            let ray = if certified {
                Some(p.clone())
            } else if !repairing
                && opts.certify_recession_ray
                && may_contain_a_ray(&p, schur.shift(), &hx, qp.g, &candidates)
            {
                let delta = schur.shift();
                let skip = self.linsol.stabilized_columns();
                let mut r = vec![0.0; n + m_total];
                r[..n].copy_from_slice(&ray_refinement_rhs(&p, delta, skip));
                schur
                    .solve(&mut self.linsol, &mut r)
                    .ok()
                    .map(|()| r)
                    .and_then(|r| {
                        recession_ray(qp, &working, &x, &ax, &r[..n], tabu, opts.feas_tol)
                    })
            } else {
                None
            };
            if let Some(ray) = ray {
                return Ok(QpSolution {
                    obj: Number::NEG_INFINITY,
                    x,
                    lambda_g: vec![0.0; m],
                    lambda_x: vec![0.0; n],
                    working,
                    status: QpStatus::Unbounded,
                    stats: QpStats {
                        n_working_set_changes: n_changes,
                        n_refactor,
                        n_schur_updates,
                        used_phase1: false,
                        time: started.elapsed(),
                        ..Default::default()
                    },
                    unbounded_ray: Some(ray),
                });
            }

            if alpha < 0.0 {
                alpha = 0.0;
            }
            if !alpha.is_finite() {
                // The δ-shifted proximal step — reached when
                // `certify_recession_ray` declined the F2 return above, or
                // (unreachably in principle, since an infinite cap survives
                // `select_blocker` only with an empty candidate list) if a
                // NaN ratio ever gets here. Clamping beats propagating a
                // non-finite iterate.
                alpha = 1.0;
            }
            // As in `solve_general`: a genuine step moves the null space the
            // tabu was built against, so it is lifted.
            if alpha > opts.feas_tol {
                tabu_cons.iter_mut().for_each(|t| *t = false);
                tabu_bounds.iter_mut().for_each(|t| *t = false);
            }
            if let Some(slot) = held_out {
                if slot < m {
                    tabu_cons[slot] = true;
                } else {
                    tabu_bounds[slot - m] = true;
                }
            }
            if alpha * p_inf > opts.feas_tol {
                undroppable.fill(false);
            }
            if trace && blocker.is_none() {
                eprintln!(
                    "[qp] it={_iter} NOBLOCK alpha={alpha:.3e} pinf={p_inf:.3e} obj={:.12e} nact={} ncand={}",
                    quad_objective(qp, &x),
                    active_slot_count(&working),
                    candidates.len()
                );
            }
            for (xi, &pi) in x.iter_mut().zip(p.iter()) {
                *xi += alpha * pi;
            }
            if let Some(blk) = blocker {
                let slot = match blk {
                    BlockerTarget::Bound(i, status) => {
                        match status {
                            BoundStatus::AtLower => x[i] = qp.xl[i],
                            BoundStatus::AtUpper => x[i] = qp.xu[i],
                            _ => unreachable!(),
                        }
                        working.bounds[i] = status;
                        m + i
                    }
                    BlockerTarget::Cons(i, status) => {
                        working.constraints[i] = status;
                        i
                    }
                };
                if trace {
                    eprintln!(
                        "[qp] it={_iter} ADD  slot={slot} alpha={alpha:.3e} obj={:.12e} nact={} pinf={:.2e}",
                        quad_objective(qp, &x),
                        active_slot_count(&working),
                        p_inf
                    );
                }
                // A bound the pattern-stable K_max holds no slot for (gh#1345
                // P1) cannot enter by an update: reset, which admits it. As on
                // the failure path below, `working` already carries the add.
                if !schur.holds_slot(slot) {
                    schur.grow_for_entering_bound(qp, &x, &working);
                    reset_or_stop!('iters);
                    n_refactor += 1;
                } else {
                    if let Err(e) = schur.apply_change(&mut self.linsol, qp, slot, true) {
                        if !e.is_recoverable_factorization_failure() {
                            return Err(e);
                        }
                        reset_or_stop!('iters);
                        n_refactor += 1;
                    }
                    n_schur_updates += 1;
                }
                n_changes += 1;
                crate::deadline::charge_working_set_change();
                if schur.needs_reset(opts) {
                    reset_or_stop!('iters);
                    n_refactor += 1;
                }
            }

            // EXPAND τ growth / hard reset (same semantics as in
            // solve_general; PR #50 C5 fix).
            if matches!(opts.anti_cycling, AntiCyclingChoice::Expand) && blocker.is_some() {
                expand_tol += opts.expand_tol_growth;
            }
            if expand_tol > opts.expand_tol_max {
                for (i, &status) in working.bounds.iter().enumerate() {
                    match status {
                        BoundStatus::AtLower | BoundStatus::Fixed => x[i] = qp.xl[i],
                        BoundStatus::AtUpper => x[i] = qp.xu[i],
                        BoundStatus::Inactive => {}
                    }
                }
                expand_tol = opts.expand_tol_initial;
            }

            let obj_now = quad_objective(qp, &x);
            if obj_now == streak_obj {
                let key = working_set_key(&working);
                let count = seen_sets.entry(key).or_insert(0);
                *count += 1;
                if *count >= CYCLE_REPEAT_LIMIT {
                    break;
                }
            } else {
                streak_obj = obj_now;
                seen_sets.clear();
            }
            if let Some(limit) = opts.max_stall_iters {
                if !best_obj.is_finite() || obj_now < best_obj - 1e-9 * best_obj.abs() - 1e-12 {
                    best_obj = obj_now;
                    stall_iters = 0;
                } else {
                    stall_iters += 1;
                    if stall_iters >= limit {
                        if trace {
                            eprintln!(
                                "[qp] stalled: {stall_iters} iterations without improving on \
                                 obj={best_obj:.12e}; pass ends (max_stall_iters)"
                            );
                        }
                        break;
                    }
                }
            }

            // Null-iteration bookkeeping. A blocker means the working set grew,
            // so the next step solves a *different* system and the guard
            // re-arms; no blocker means a full step was taken and the next
            // `‖p‖∞` must be round-off if the linear algebra is sound.
            if blocker.is_some() {
                prev_was_null_step = false;
                floor_refactored = false;
                shifted_steps = 0;
            } else {
                prev_was_null_step = true;
                shifted_steps = if schur.shift() > 0.0 {
                    shifted_steps + 1
                } else {
                    0
                };
            }
        }

        Ok(QpSolution {
            obj: quad_objective(qp, &x),
            x,
            lambda_g: vec![0.0; m],
            lambda_x: vec![0.0; n],
            working,
            status: QpStatus::MaxIter,
            stats: QpStats {
                n_working_set_changes: n_changes,
                n_refactor,
                n_schur_updates,
                used_phase1: false,
                time: started.elapsed(),
                ..Default::default()
            },
            unbounded_ray: None,
        })
    }
}

/// Whether every variable has two finite bounds.
fn box_is_finite(qp: &QpProblem) -> bool {
    qp.xl.iter().all(|&l| l > NLP_LOWER_BOUND_INF) && qp.xu.iter().all(|&u| u < NLP_UPPER_BOUND_INF)
}

/// Relative floor a Farkas gap must clear in
/// [`ParametricActiveSetSolver::farkas_infeasibility_certificate`] — the
/// default `qp_infeas_tol` of `pounce-convex`'s IPM, which re-derives this
/// engine's `Infeasible` claims at that tolerance.
const FARKAS_REL_TOL: Number = 1e-7;

/// A row combination's separation, from [`farkas_gap`].
struct FarkasGap {
    /// How far apart the two ranges `yᵀAx` must lie in are; positive means no
    /// `x` satisfies the rows and the box at once.
    margin: Number,
    /// Scale the margin was computed at, for a relative round-off floor.
    magnitude: Number,
}

/// Separation certified by the row multipliers `y` (gh#991).
///
/// For any `x` with `bl ≤ Ax ≤ bu`, `yᵀAx` lies in an interval fixed by the
/// row bounds and the signs of `y`; for any `x` in the box, `yᵀAx = qᵀx`
/// (`q = Aᵀy`) lies in an interval fixed by the box and the signs of `q`. A
/// feasible `x` needs both, so disjoint intervals are a proof of
/// infeasibility — Farkas' lemma with the box multipliers absorbed into the
/// box interval. Written sign-agnostically, so it holds whatever sign
/// convention produced `y`.
///
/// A component of `q` on a coordinate with no bound on the side it pushes
/// toward makes the box interval unbounded, and then there is no deduction —
/// unless it is round-off on a true zero, `|qⱼ| ≤ 1e-10·‖y‖∞·‖A‖∞`, the same
/// allowance `pounce-convex`'s `FARKAS_RESID_TOL` makes.
///
/// `None` when `y` is zero or anything is non-finite.
fn farkas_gap(qp: &QpProblem, y: &[Number]) -> Option<FarkasGap> {
    let y_inf = y.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
    if !y_inf.is_finite() || y_inf == 0.0 {
        return None;
    }
    let mut q = vec![0.0; qp.n];
    let (irows, jcols, vals) = (qp.a.irows(), qp.a.jcols(), qp.a.values());
    let mut a_inf: Number = 1.0;
    for k in 0..irows.len() {
        let i = (irows[k] - 1) as usize;
        let j = (jcols[k] - 1) as usize;
        q[j] += vals[k] * y[i];
        a_inf = a_inf.max(vals[k].abs());
    }
    let resid_tol = 1e-10 * y_inf * a_inf;

    // [s_lo, s_hi] ∋ yᵀAx from the rows.
    let (mut s_lo, mut s_hi) = (0.0_f64, 0.0_f64);
    for (i, &yi) in y.iter().enumerate() {
        if yi == 0.0 {
            continue;
        }
        let (lo_b, hi_b) = if yi > 0.0 {
            (qp.bl[i], qp.bu[i])
        } else {
            (qp.bu[i], qp.bl[i])
        };
        let finite = |b: Number| b > NLP_LOWER_BOUND_INF && b < NLP_UPPER_BOUND_INF;
        s_lo = if finite(lo_b) {
            s_lo + yi * lo_b
        } else {
            Number::NEG_INFINITY
        };
        s_hi = if finite(hi_b) {
            s_hi + yi * hi_b
        } else {
            Number::INFINITY
        };
    }
    // [q_lo, q_hi] ∋ qᵀx from the box.
    let (mut q_lo, mut q_hi) = (0.0_f64, 0.0_f64);
    for (j, &qj) in q.iter().enumerate() {
        if qj == 0.0 {
            continue;
        }
        let (lo_b, hi_b) = if qj > 0.0 {
            (qp.xl[j], qp.xu[j])
        } else {
            (qp.xu[j], qp.xl[j])
        };
        let finite = |b: Number| b > NLP_LOWER_BOUND_INF && b < NLP_UPPER_BOUND_INF;
        if finite(lo_b) {
            q_lo += qj * lo_b;
        } else if qj.abs() > resid_tol {
            q_lo = Number::NEG_INFINITY;
        }
        if finite(hi_b) {
            q_hi += qj * hi_b;
        } else if qj.abs() > resid_tol {
            q_hi = Number::INFINITY;
        }
    }
    let side = |lo: Number, hi: Number| {
        if lo.is_finite() && hi.is_finite() {
            Some((lo - hi, lo.abs().max(hi.abs())))
        } else {
            None
        }
    };
    // Either the box range sits above the row range, or below it.
    let best = [side(q_lo, s_hi), side(s_lo, q_hi)]
        .into_iter()
        .flatten()
        .max_by(|a, b| a.0.total_cmp(&b.0))?;
    best.0.is_finite().then_some(FarkasGap {
        margin: best.0,
        magnitude: y_inf.max(best.1),
    })
}

fn active_slot_count(working: &WorkingSet) -> usize {
    working.constraints.iter().filter(|s| s.is_active()).count()
        + working.bounds.iter().filter(|s| s.is_active()).count()
}

/// The singular-value band `pounce_feral::determine_dependent_rows` calls
/// dependent, relative to the largest entry of the rows it is given: it flags a
/// pivot at or below `1e-9·s`, and a pivot of that augmented system scales like
/// `σ²/s`, so `σ ≲ √1e-9·s`. Used to redo a precedence re-selection that
/// disagrees with the probe's rank (see `checked_independent_active_subset`).
const PROBE_SIGMA_FLOOR: Number = 3.162_277_660_168_379_5e-5;

/// Relative tolerance for the modified-Gram-Schmidt rank test in
/// [`independent_active_subset`]. A candidate normal whose component
/// orthogonal to the already-accepted normals falls below this
/// fraction of its original norm is judged linearly dependent
/// (redundant) and dropped.
const RANK_REL_TOL: Number = 1e-9;

/// Times the Schur loop may meet the same working set, with the objective
/// unchanged in between, before it stops as `MaxIter` (see the cycle guard in
/// `solve_general_schur`). More than one because the Schur factor's update
/// layer is part of the state too, and a refactor between visits can break a
/// cycle that the working set alone would call closed.
const CYCLE_REPEAT_LIMIT: u32 = 5;

/// How far past `feas_tol` an elastic recovery optimum may sit and still be
/// re-pinned and re-solved rather than discarded (gh#1344). The re-pin is for
/// a seed's own residual surviving the pass — 1.3–4× `feas_tol` on the
/// issue's QP. A miss larger than this is a different point, not a residual:
/// re-solving those too (no cap) moved seven `algorithm=active-set-sqp`
/// fixture-legs, `jit1_node` (L-BFGS) from `Solve_Succeeded` at 32 iterations
/// to `Search_Direction_Becomes_Too_Small` at a worse objective among them.
const REPIN_MAX_MISS: Number = 100.0;

/// Two objective values equal to round-off: within 64 ulps of the larger
/// magnitude (floored at 1). Used by the stationarity prune's cycle guard,
/// where the objective between visits to the same working set was measured
/// drifting by about 50 ulps (QGFRDXPN, gh#1076).
fn same_to_roundoff(a: Number, b: Number) -> bool {
    (a - b).abs() <= 64.0 * Number::EPSILON * a.abs().max(b.abs()).max(1.0)
}

/// The Schur loop's cycle guard for its stationarity prune (gh#1076).
///
/// That branch `continue`s before the loop's main guard, so its iterations
/// were never recorded. Recording them there would not be enough: on
/// QGFRDXPN's elastic phase-1 under #1047's stand-down rule it pruned 992
/// times in one pass, 990 of them back to the same working set, but the
/// ordinary iterations between two prunes moved the objective by about 50
/// ulps, and the main guard (bit-for-bit) cleared its record each time. So
/// this guard keeps its own record and compares objectives with
/// [`same_to_roundoff`].
#[derive(Default)]
struct PruneCycleGuard {
    obj: Option<Number>,
    seen: std::collections::HashMap<u64, u32>,
}

impl PruneCycleGuard {
    /// Record a prune that left working set `key` at objective `obj`; true
    /// once the same set has been met `CYCLE_REPEAT_LIMIT` times with the
    /// objective unchanged to round-off, which ends the pass as `MaxIter`.
    fn closes(&mut self, obj: Number, key: u64) -> bool {
        if !self.obj.is_some_and(|o| same_to_roundoff(o, obj)) {
            self.obj = Some(obj);
            self.seen.clear();
        }
        let count = self.seen.entry(key).or_insert(0);
        *count += 1;
        *count >= CYCLE_REPEAT_LIMIT
    }
}

/// Whether a reset failure inside the Schur loop ends the pass as `MaxIter`
/// rather than propagating (gh#1076): a recoverable factorization failure
/// once the rank-repair budget is spent. The budget is a limit like
/// `max_iter`, and is reported like one; any other failure still propagates.
fn reset_failure_ends_pass(e: &QpError, budget: u32) -> bool {
    budget == 0 && e.is_recoverable_factorization_failure()
}

/// Whether the elastic phase-1's point is feasible for the original QP
/// (gh#1076). Zero slacks prove it only if the augmented rows hold at the
/// point, and a Schur pass can return a point that has left its own active
/// rows, so the original rows are checked directly as well.
fn elastic_point_is_feasible(
    reform: &crate::elastic::ElasticReformulation,
    qp: &QpProblem,
    x_aug: &[Number],
    feas_tol: Number,
) -> bool {
    reform.is_feasible(x_aug, feas_tol) && point_is_feasible_scaled(qp, &x_aug[..qp.n], feas_tol)
}

/// Mark the rows and bounds active in `before` and not in `after`.
fn mark_dropped(before: &WorkingSet, after: &WorkingSet, cons: &mut [bool], bounds: &mut [bool]) {
    for ((t, b), a) in cons
        .iter_mut()
        .zip(&before.constraints)
        .zip(&after.constraints)
    {
        *t |= b.is_active() && !a.is_active();
    }
    for ((t, b), a) in bounds.iter_mut().zip(&before.bounds).zip(&after.bounds) {
        *t |= b.is_active() && !a.is_active();
    }
}

/// A hash of which rows and bounds `working` holds active, and on which side.
fn working_set_key(working: &WorkingSet) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for c in &working.constraints {
        std::mem::discriminant(c).hash(&mut h);
    }
    for b in &working.bounds {
        std::mem::discriminant(b).hash(&mut h);
    }
    h.finish()
}

/// Rate threshold (relative to the step inf-norm) below which a
/// rank-tabu'd row is treated as genuinely linearly dependent and
/// kept out of the ratio test. A row pruned as a linear combination
/// of the kept active rows has true `a·p = 0`, so numerically
/// `|a·p|` sits at the refined-solve residual scale (≈1e-12·‖p‖);
/// anything above `TABU_DRIFT_REL·‖p‖∞` is an O(1) fraction of the
/// step — a *genuine* blocker that the active set's evolution has
/// re-exposed. Suppressing such a row hides it from the ratio test,
/// lets the step overshoot (observed ‖p‖→1e14 on degenerate NETLIB
/// gen), and voids Bland's lowest-index guarantee (it can only rank
/// the surviving candidates). So the tabu suppresses a row only while
/// its rate stays in this drift band; a genuine rate re-admits it.
const TABU_DRIFT_REL: Number = 1e-7;
/// The same band for a short `p`, whose round-off no longer shrinks with it.
/// Not a multiple of `feas_tol`: the SQP passes up to `1e-3` for that, and a
/// row left at `1e-2` per unit step is violated, not drifting.
const ROUND_OFF_RATE: Number = 1e-8;

/// The rate, per unit of `‖p‖∞`, below which a rate is round-off of the solve
/// that gave `p`. At `‖p‖ = 1e14` such rates pass any absolute threshold, and
/// rows the step runs along entered the working set one after the other. If the
/// step turns out long enough for one to matter, [`long_step_rate_tol`] has the
/// ratio test look again.
const RATE_PRECISION: Number = 1e-14;

/// `‖(H + δI) p + H x + g + A_Wᵀ λ_W + λ_B‖∞` for the solution `(p, λ)`
/// stored in `rhs` as the Schur loop lays it out: how far the multipliers
/// are from solving the stationarity rows they were solved from. `δ` is the
/// inertia shift in the factor; leaving it out reads `δ·p` as error, and on
/// Maros-Meszaros `QSIERRA` (`δ = 1e10`) a `p` of `3e-12` became a residual
/// of `3e-2` that pruned hundreds of independent slots.
///
/// # Accumulated in doubled precision (gh#1347)
///
/// The multiplier terms are summed with error-free transformations
/// ([`CompensatedSum`]), not in plain floating point. A dependent working set
/// that factors without complaint returns multipliers of size `‖g‖/ε`, and
/// those are exactly the ones whose terms cancel each other in working
/// precision: on gh#1347's LP the stationarity row for `x₂` is
/// `−1 − 2·2⁵³ + 2·2⁵³`, whose exact value is `−1`. Accumulated left to right
/// the `−1` is absorbed into `−2⁵⁴` and the row reads `0`, so this residual
/// called the `2⁵³` multipliers a solution, the guard below never fired, and
/// the engine reported `Optimal` on an unbounded LP at iteration 0. Summed
/// with the rounding error carried along, the row reads `−1` and the guard
/// prunes the dependent slot as it was written to.
///
/// This measures the residual of the `(p, λ)` actually returned; it does not
/// tighten the test it feeds. A backward-stable solve of a well-conditioned
/// system has a true residual far below `√ε·(1 + ‖Hx+g‖)` at any multiplier
/// size the test can otherwise see, so what reads differently is the class
/// whose plain-precision sum was hiding a residual that is really there.
fn active_stationarity_residual(
    qp: &QpProblem,
    working: &WorkingSet,
    x: &[Number],
    p: &[Number],
    rhs: &[Number],
    delta: Number,
    stabilized: Option<(usize, usize)>,
) -> Number {
    let (n, m) = (qp.n, qp.m);
    let hp = h_times_x(qp.h, p);
    let hx = h_times_x(qp.h, x);
    // The shift skips a stabilized subproblem's residual columns (gh#1344).
    let shifted = |i: usize| !stabilized.is_some_and(|(s, e)| (s..e).contains(&i));
    let mut r: Vec<CompensatedSum> = (0..n)
        .map(|i| {
            let mut s = CompensatedSum::default();
            s.add(hp[i]);
            if shifted(i) {
                s.add_product(delta, p[i]);
            }
            s.add(hx[i]);
            s.add(qp.g[i]);
            s
        })
        .collect();
    let (ir, jc, av) = (qp.a.irows(), qp.a.jcols(), qp.a.values());
    for k in 0..ir.len() {
        let i = (ir[k] - 1) as usize;
        if working.constraints[i].is_active() {
            r[(jc[k] - 1) as usize].add_product(av[k], rhs[n + i]);
        }
    }
    for j in 0..n {
        if working.bounds[j].is_active() {
            r[j].add(rhs[n + m + j]);
        }
    }
    r.iter().fold(0.0, |a, v| a.max(v.value().abs()))
}

/// Whether the multipliers fail to balance the gradient at `x`:
/// `‖H x + g + Aᵀλ_g − λ_x‖∞` is too large for `x` to be an optimum, however
/// short the step the loop found there.
///
/// A step near zero means stationary only for an unshifted factor. Under an
/// inertia shift `δ` the solve balances the gradient with `δ·p` as well as
/// `Aᵀλ`, so `p` is about `gradient / δ`, small because `δ` is large. Dependent
/// active rows drive `δ` up: no shift of `H` removes their singularity, and
/// near `1e8` the backend stops flagging it. On `min ½‖x‖² − 3x₁`,
/// `−1 ≤ x ≤ 1`, with the rows `−x₀ ≤ 0` and `0.1x₀ ≤ 0`, that left
/// `p = 3e-10` at `x = 0`, returned as `Optimal` with multipliers of 3e5 and a
/// residual of 3.
///
/// Asked only of a point about to be returned as `Optimal`. Asked of every
/// stationary point, it pruned while wrong-sign multipliers were still being
/// dropped, and Maros-Meszaros `QGFRDXPN` took 90 855 iterations instead of
/// 3553. [`ParametricActiveSetSolver::solve_box_constrained`] does not ask:
/// its active rows are bounds on different variables, never dependent.
///
/// The tolerance is relative to the terms that cancel, `H x` and `g`, and no
/// tighter than the step test itself: `‖p‖∞ ≤ opt_tol` unshifted already
/// admits a gradient of `‖H‖·opt_tol`. Tighter, a model scaled by 1e8 never
/// met it and crawled along round-off. The sum is in doubled precision, for
/// the reason [`active_stationarity_residual`] gives.
///
/// Relative per component: the elastic phases put a penalty of `1e6` to `1e10`
/// in the slacks' part of `g`, and measured against the largest component that
/// excused a gradient of 150 in the variables. The feasibility phase then
/// "converged" short of feasible, and a feasible QP was called `Infeasible`.
fn gradient_is_unbalanced(
    qp: &QpProblem,
    hx: &[Number],
    lambda_g: &[Number],
    lambda_x: &[Number],
    opt_tol: Number,
) -> bool {
    let mut r = vec![CompensatedSum::default(); qp.n];
    // The size of the multiplier terms, for their round-off.
    let mut multipliers = vec![0.0; qp.n];
    for (j, s) in r.iter_mut().enumerate() {
        s.add(hx[j]);
        s.add(qp.g[j]);
        s.add(-lambda_x[j]);
        multipliers[j] = lambda_x[j].abs();
    }
    let (ir, jc, av) = (qp.a.irows(), qp.a.jcols(), qp.a.values());
    for k in 0..av.len() {
        let (i, j) = ((ir[k] - 1) as usize, (jc[k] - 1) as usize);
        r[j].add_product(av[k], lambda_g[i]);
        multipliers[j] += (av[k] * lambda_g[i]).abs();
    }
    let inf = |v: &[Number]| v.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
    let relative = |scale: Number| Number::EPSILON.sqrt() * (1.0 + scale);
    // Capped: dependent rows give multipliers of 1e16, whose round-off would
    // excuse anything.
    let cap = relative(inf(hx).max(inf(qp.g)));
    let step_test = opt_tol * inf(qp.h.values());
    r.iter().enumerate().any(|(j, s)| {
        let tol = relative(hx[j].abs().max(qp.g[j].abs()))
            + (64.0 * Number::EPSILON * multipliers[j]).min(cap);
        s.value().abs() > tol.max(step_test)
    })
}

/// `p` with the variables at an active bound held still, and its `‖·‖∞`;
/// `None` when nothing else moves. Such a component is round-off, and on a
/// step this short it can be all there is: read as a direction, it left the
/// box and reported a bounded QP `Unbounded`.
fn free_step(working: &WorkingSet, p: &mut [Number]) -> Option<Number> {
    for (pi, b) in p.iter_mut().zip(&working.bounds) {
        if b.is_active() {
            *pi = 0.0;
        }
    }
    Some(step_inf_norm(p)).filter(|&len| len > 0.0)
}

/// A running sum carried in doubled working precision: the rounded sum and the
/// exact rounding error of every addition and product folded into it
/// (Ogita, Rump and Oishi's `Dot2`, with Neumaier's two-sum). The result is as
/// accurate as if it had been computed in twice the precision and then
/// rounded, which is what lets [`active_stationarity_residual`] see a residual
/// its terms cancel in working precision (gh#1347).
#[derive(Clone, Copy, Default)]
struct CompensatedSum {
    sum: Number,
    err: Number,
}

impl CompensatedSum {
    /// Fold `v` in, keeping the addition's rounding error exactly.
    fn add(&mut self, v: Number) {
        let t = self.sum + v;
        self.err += if self.sum.abs() >= v.abs() {
            (self.sum - t) + v
        } else {
            (v - t) + self.sum
        };
        self.sum = t;
    }

    /// Fold `a·b` in, keeping the product's rounding error exactly (`fma`).
    fn add_product(&mut self, a: Number, b: Number) {
        let prod = a * b;
        let prod_err = a.mul_add(b, -prod);
        self.add(prod);
        self.err += prod_err;
    }

    fn value(&self) -> Number {
        self.sum + self.err
    }
}

/// Equality rows the rank test found linearly dependent on the others, and
/// the row maps that take a solution on the independent subset back to the
/// full row set (gh#971, see `solve_elastic`).
struct PrunedEqualities {
    /// `keep[i]` is false exactly for the dropped equality rows.
    keep: Vec<bool>,
    /// Reduced row index -> original row index.
    old_of: Vec<usize>,
    a_red: GenTMatrix,
    bl_red: Vec<Number>,
    bu_red: Vec<Number>,
}

impl PrunedEqualities {
    /// `None` when there are fewer than two equality rows or the rank test
    /// keeps them all.
    fn build(linsol: &mut LinearSolver, qp: &QpProblem) -> Option<Self> {
        let m = qp.m;
        let eq_rows: Vec<usize> = (0..m)
            .filter(|&i| qp.bl[i] == qp.bu[i] && qp.bl[i].is_finite())
            .collect();
        if eq_rows.len() < 2 {
            return None;
        }
        // This runs on *every* cold solve with two or more equality rows, not
        // just after a factorization has failed, so it must be the sparse
        // probe: `LinearSolver` supplies FERAL's for every KKT backend, MA57
        // included (gh#1061), and the dense fallback behind it is budgeted.
        let (kept, _) = independent_active_subset(linsol, qp, &eq_rows, &[]);
        if kept.len() >= eq_rows.len() {
            return None;
        }
        let mut keep = vec![true; m];
        for &r in &eq_rows {
            keep[r] = false;
        }
        for &r in &kept {
            keep[r] = true;
        }
        let mut new_of: Vec<Option<usize>> = vec![None; m];
        let mut old_of: Vec<usize> = Vec::with_capacity(m);
        for i in 0..m {
            if keep[i] {
                new_of[i] = Some(old_of.len());
                old_of.push(i);
            }
        }
        let (mut irows, mut jcols, mut vals) = (Vec::new(), Vec::new(), Vec::new());
        for k in 0..qp.a.irows().len() {
            let row = (qp.a.irows()[k] - 1) as usize;
            if let Some(r) = new_of[row] {
                irows.push((r + 1) as Index);
                jcols.push(qp.a.jcols()[k]);
                vals.push(qp.a.values()[k]);
            }
        }
        let space = GenTMatrixSpace::new(old_of.len() as Index, qp.n as Index, irows, jcols);
        let mut a_red = GenTMatrix::new(space);
        a_red.set_values(&vals);
        let bl_red = old_of.iter().map(|&i| qp.bl[i]).collect();
        let bu_red = old_of.iter().map(|&i| qp.bu[i]).collect();
        Some(Self {
            keep,
            old_of,
            a_red,
            bl_red,
            bu_red,
        })
    }

    fn problem<'a>(&'a self, qp: &QpProblem<'a>) -> QpProblem<'a> {
        QpProblem {
            n: qp.n,
            m: self.old_of.len(),
            h: qp.h,
            g: qp.g,
            a: &self.a_red,
            bl: &self.bl_red,
            bu: &self.bu_red,
            xl: qp.xl,
            xu: qp.xu,
            hessian_inertia: qp.hessian_inertia,
        }
    }

    /// Every dropped row holds at `x`, to `feas_tol` scaled by the size of
    /// the terms that cancel in it — a row that is a sum of others carries
    /// their round-off.
    fn dropped_rows_hold(&self, qp: &QpProblem, x: &[Number], feas_tol: Number) -> bool {
        let ax = a_times_x(qp.a, x, qp.m);
        let mut row_mag = vec![0.0; qp.m];
        for k in 0..qp.a.irows().len() {
            let row = (qp.a.irows()[k] - 1) as usize;
            let col = (qp.a.jcols()[k] - 1) as usize;
            row_mag[row] += (qp.a.values()[k] * x[col]).abs();
        }
        (0..qp.m).filter(|&i| !self.keep[i]).all(|i| {
            let scale = 1.0_f64.max(qp.bl[i].abs()).max(row_mag[i]);
            (ax[i] - qp.bl[i]).abs() <= feas_tol * scale
        })
    }

    /// Scatter a reduced-row solution back to the full row set: dropped rows
    /// get `λ = 0` and stay `Inactive`.
    fn expand(&self, qp: &QpProblem, red: QpSolution) -> QpSolution {
        let mut lambda_g = vec![0.0; qp.m];
        let mut working = WorkingSet::cold(qp.n, qp.m);
        for (r, &i) in self.old_of.iter().enumerate() {
            if let Some(&l) = red.lambda_g.get(r) {
                lambda_g[i] = l;
            }
            if let Some(&c) = red.working.constraints.get(r) {
                working.constraints[i] = c;
            }
        }
        working.bounds.copy_from_slice(&red.working.bounds[..qp.n]);
        QpSolution {
            lambda_g,
            working,
            ..red
        }
    }
}

/// Select a maximal linearly-independent subset of the given active
/// constraint / bound normals by modified Gram-Schmidt with one
/// reorthogonalization pass.
///
/// Returns `(keep_cons, keep_bounds)` — the entries of `active_cons` /
/// `active_bounds`, in their original order, whose normals are
/// linearly independent of the earlier-kept ones. Dependent
/// (redundant) rows are omitted.
///
/// This is the linear-independence guard that lets the active-set
/// engine pin a degenerate / rank-deficient active set. A redundant
/// row is a linear combination of kept rows, so at any
/// constraint-consistent point it is automatically satisfied: dropping
/// it leaves the feasible vertex unchanged while removing the rank
/// deficiency that makes the active-set KKT singular (no H-block shift
/// can rescue a rank-deficient *constraint* block). General-constraint
/// rows are processed before variable bounds, so equality / general
/// rows are preferred over bounds when a tie must be broken.
///
/// When no rank test could run (see [`checked_independent_active_subset`])
/// every row is kept, which the pruning callers read as "this guard cannot
/// help" and move on to their next recovery. A caller for which "nothing
/// dropped" means "full rank, accept" must use the checked form instead.
pub(crate) fn independent_active_subset(
    linsol: &mut LinearSolver,
    qp: &QpProblem,
    active_cons: &[usize],
    active_bounds: &[usize],
) -> (Vec<usize>, Vec<usize>) {
    checked_independent_active_subset(linsol, qp, active_cons, active_bounds)
        .unwrap_or_else(|| (active_cons.to_vec(), active_bounds.to_vec()))
}

/// [`independent_active_subset`], or `None` when no rank test could run: the
/// sparse probe failed and the dense fallback is over
/// [`DENSE_GUARD_FLOP_BUDGET`] (gh#1061).
pub(crate) fn checked_independent_active_subset(
    linsol: &mut LinearSolver,
    qp: &QpProblem,
    active_cons: &[usize],
    active_bounds: &[usize],
) -> Option<(Vec<usize>, Vec<usize>)> {
    let started = Instant::now();
    let res =
        checked_independent_active_subset_inner(linsol, qp, active_cons, active_bounds, false);
    linsol.note_rank_test_time(started.elapsed());
    res
}

/// [`independent_active_subset`] for a working set whose KKT matrix has just
/// failed to factor at every inertia shift and in which the ordinary test
/// found nothing to prune (gh#1195): a precedence re-selection that keeps more
/// rows than the sparse probe found independent is redone at the probe's own
/// floor (`PROBE_SIGMA_FLOOR`). Elsewhere the ordinary selection stands — a
/// row the probe flags is not always one the factorization rejects, and
/// redoing it there changed solves that were working (`ssebnln`'s fourth step
/// QP).
pub(crate) fn independent_active_subset_at_probe_rank(
    linsol: &mut LinearSolver,
    qp: &QpProblem,
    active_cons: &[usize],
    active_bounds: &[usize],
) -> (Vec<usize>, Vec<usize>) {
    let started = Instant::now();
    let res = checked_independent_active_subset_inner(linsol, qp, active_cons, active_bounds, true);
    linsol.note_rank_test_time(started.elapsed());
    res.unwrap_or_else(|| (active_cons.to_vec(), active_bounds.to_vec()))
}

fn checked_independent_active_subset_inner(
    linsol: &mut LinearSolver,
    qp: &QpProblem,
    active_cons: &[usize],
    active_bounds: &[usize],
    at_probe_rank: bool,
) -> Option<(Vec<usize>, Vec<usize>)> {
    let (kc, kb) = independent_active_subset_any(linsol, qp, active_cons, active_bounds)?;

    // Permanent rows are pruned only for dependence on *each other* (gh#974).
    //
    // An equality row (`bl == bu`) or a fixed bound (`xl == xu`) that a prune
    // drops is gone for good: every caller reverts it to `Inactive`, and the
    // ratio test skips `bl == bu` rows, so nothing ever puts it back. That is
    // only harmless when it is implied by the *other permanent* rows. Implied
    // by the tight inequalities as well is not enough — those leave the
    // working set, and the equality leaves with them. Which member of a
    // dependent set the sparse probe flags is up to its LU pivoting, and at a
    // degenerate vertex it flagged an equality: gh#974 seed 302, where a warm
    // phase-2 started *feasible* dropped equality row 14, released the
    // inequalities that had implied it, and returned `Optimal` with that row
    // violated by 0.12 at an objective below the true optimum.
    let permanent_c = |i: &usize| qp.bl[*i] == qp.bu[*i];
    let permanent_b = |j: &usize| qp.xl[*j] == qp.xu[*j];
    let mut kept_c = vec![false; qp.m];
    kc.iter().for_each(|&i| kept_c[i] = true);
    let mut kept_b = vec![false; qp.n];
    kb.iter().for_each(|&j| kept_b[j] = true);
    let dropped_permanent = active_cons.iter().any(|&i| permanent_c(&i) && !kept_c[i])
        || active_bounds.iter().any(|&j| permanent_b(&j) && !kept_b[j]);
    if !dropped_permanent {
        return Some((kc, kb));
    }
    let perm_c: Vec<usize> = active_cons.iter().copied().filter(permanent_c).collect();
    let perm_b: Vec<usize> = active_bounds.iter().copied().filter(permanent_b).collect();
    // Unchecked, the probe's selection stands, as it does past the
    // re-selection budget below.
    let Some((pc, pb)) = independent_active_subset_any(linsol, qp, &perm_c, &perm_b) else {
        return Some((kc, kb));
    };
    if pc.iter().all(|&i| kept_c[i]) && pb.iter().all(|&j| kept_b[j]) {
        // Every permanent row the probe dropped was dependent on the kept
        // permanent rows alone: the prune is sound as it stands.
        return Some((kc, kb));
    }
    // Re-select with the independent permanent rows taking precedence — when
    // that is affordable. The re-selection is dense in the active constraint
    // rows, `O(k_c²n)`, and runs inside the homotopy's rank repair, which checks
    // the deadline only between steps: on Maros-Meszaros `QSHELL` (`k_c` in the
    // hundreds, `n = 1775`) it ran a 120 s `max_wall_time` past 180 s. Past the
    // budget the probe's selection stands, as it did before this re-selection
    // existed; the attempt ladder above this engine is what catches a solve
    // that goes wrong from there.
    let other_c: Vec<usize> = active_cons
        .iter()
        .copied()
        .filter(|i| !permanent_c(i))
        .collect();
    let k_c = (pc.len() + other_c.len()) as Number;
    let other_b: Vec<usize> = active_bounds
        .iter()
        .copied()
        .filter(|j| !permanent_b(j))
        .collect();
    if k_c * k_c * qp.n as Number > RESELECT_FLOP_BUDGET {
        // Past the dense budget, ask the sparse probe again with the
        // independent permanent rows weighted (gh#1061). Measured on Mészáros
        // `small005` (n = 764): the first pass dropped 6 equality rows, the
        // re-selection was over budget (k_c²n = 1.2e8), and the solve lost
        // feasibility by 0.015 for good. The weighted probe keeps them; if
        // it still drops one, the probe's first selection stands, as before.
        let mut heavy_c = vec![false; qp.m];
        pc.iter().for_each(|&i| heavy_c[i] = true);
        let mut heavy_b = vec![false; qp.n];
        pb.iter().for_each(|&j| heavy_b[j] = true);
        let cons_in: Vec<usize> = pc.iter().chain(&other_c).copied().collect();
        let bnds_in: Vec<usize> = pb.iter().chain(&other_b).copied().collect();
        linsol.note_rank_guard_call();
        let weight = |heavy: bool| if heavy { PRECEDENCE_WEIGHT } else { 1.0 };
        if let Some((mut wc, mut wb)) = independent_active_subset_sparse_weighted(
            linsol,
            qp,
            &cons_in,
            &bnds_in,
            |i| weight(heavy_c[i]),
            |j| weight(heavy_b[j]),
        ) {
            let mut kept_wc = vec![false; qp.m];
            wc.iter().for_each(|&i| kept_wc[i] = true);
            let mut kept_wb = vec![false; qp.n];
            wb.iter().for_each(|&j| kept_wb[j] = true);
            if pc.iter().all(|&i| kept_wc[i]) && pb.iter().all(|&j| kept_wb[j]) {
                wc.sort_unstable();
                wb.sort_unstable();
                return Some((wc, wb));
            }
        }
        return Some((kc, kb));
    }
    let (mut keep_c, mut keep_b) =
        independent_with_precedence(qp, &pc, &pb, &other_c, &other_b, 0.0);
    // The dense re-selection decides rank by its own test — Gram-Schmidt, a
    // residual below `RANK_REL_TOL` of the row's own norm — while the probe
    // that found the dependency calls a row dependent when its singular value
    // is below about `PROBE_SIGMA_FLOOR` of the largest entry, the band the
    // KKT factorization also cannot pivot on. Rows between the two are kept
    // here and are singular there, and when the re-selection keeps more rows
    // than the probe found independent, it hands back a set no inertia shift
    // can factor: the pivot loop has no other recovery and ends the solve on
    // an inertia-ladder error. gh#1195: pooling's balance rows carry bilinear
    // entries that had fallen to ~6e-9 at the iterate, and with their other
    // variables at bounds each was dependent to the probe (the active rows'
    // smallest singular value 6.8e-16) and independent to Gram-Schmidt, three
    // times over its tolerance. Such a selection is redone at the probe's
    // floor, so that the precedence decides which member of the dependency
    // goes and the probe's rank decides how many. Only when the caller asks:
    // see `independent_active_subset_at_probe_rank`.
    if at_probe_rank && keep_c.len() + keep_b.len() > kc.len() + kb.len() {
        let a_max = {
            let mut active = vec![false; qp.m];
            active_cons.iter().for_each(|&i| active[i] = true);
            let (ai, av) = (qp.a.irows(), qp.a.values());
            (0..av.len())
                .filter(|&t| active[(ai[t] - 1) as usize])
                .fold(1.0_f64, |m, t| m.max(av[t].abs()))
        };
        (keep_c, keep_b) = independent_with_precedence(
            qp,
            &pc,
            &pb,
            &other_c,
            &other_b,
            PROBE_SIGMA_FLOOR * a_max,
        );
    }
    keep_c.sort_unstable();
    keep_b.sort_unstable();
    Some((keep_c, keep_b))
}

/// Largest `k_c²·n` for which [`independent_active_subset`] re-selects a
/// prune that dropped a permanent row: about 50 ms of dense Gram-Schmidt. Every
/// gh#974 generator seed (`n < 30`) and `HUES-MOD` (`k_c = 2`) fall inside it.
/// Past it the re-selection is the weighted sparse probe instead.
const RESELECT_FLOP_BUDGET: Number = 5e7;

/// How much heavier the weighted sparse re-selection makes the independent
/// permanent rows (gh#1061). Threshold-Markowitz accepts a pivot within
/// `u = 0.1` of its column's largest entry, so at 100× an unweighted row is
/// shut out of any column where a permanent row's entry is no more than ten
/// times smaller than its own — which is a preference, not a guarantee, and
/// why the caller checks the result. Kept at two orders:
/// the probe's dependency floor is relative to the largest entry, so every
/// order of weight loosens it for the unweighted rows by one more.
const PRECEDENCE_WEIGHT: Number = 100.0;

/// Smallest `1 − ‖Qᵀe_j‖²` for which [`independent_with_precedence`] restores
/// orthonormality with the rank-1 formula rather than afresh: its `(1 − s)^{-½}`
/// amplifies round-off by about `1/(1 − s)`, so this keeps the basis orthogonal
/// to ~1e-12.
const RANK1_UPDATE_MIN: Number = 1e-4;

/// Greedy modified Gram-Schmidt over `first_c`, `first_b`, `then_c`,
/// `then_b`, in that order, keeping each normal independent of those kept
/// before it — with a basis over the constraint rows alone, however many
/// bounds are active.
///
/// Feeding every normal to dense MGS is `O(k²n)` in the *total* row count
/// `k`, and a bound-heavy vertex makes `k ≈ n`: Maros-Meszaros `HUES-MOD`
/// (`n = 10 000`, two dense equality rows, nearly every bound active) sat in
/// it past a 120 s `max_wall_time` it never checks. A bound normal is a unit
/// vector `e_j` and `qᵀe_j = q_j`, which is what makes it avoidable:
///
/// * a kept bound spans coordinate `j`, so every other normal is independent
///   of it exactly when it is with column `j` zeroed — `first_b` is taken by
///   zeroing columns before the constraint rows are orthogonalized, and a kept
///   `then_b` bound zeroes its column in the basis (then re-orthonormalizes
///   it) instead of being added to it;
/// * a bound whose column is already zero in the basis is orthogonal to it,
///   so independent, and keeping it changes nothing — the common case.
///
/// The basis never exceeds the constraint rows' rank `k_c`, so a bound costs
/// `O(k_c n)`. Two drafts measured why both halves matter: re-orthonormalizing
/// afresh for every kept bound is `O(k_c²n)` each and took `QSCFXM1` from 71 s
/// to 270 s; adding each kept bound's residual to the basis instead lets it
/// grow to `n` on `HUES-MOD`, whose dense rows put every column in the span.
fn independent_with_precedence(
    qp: &QpProblem,
    first_c: &[usize],
    first_b: &[usize],
    then_c: &[usize],
    then_b: &[usize],
    abs_floor: Number,
) -> (Vec<usize>, Vec<usize>) {
    let n = qp.n;
    let mut zeroed = vec![false; n];
    let mut keep_b = Vec::new();
    for &j in first_b {
        if !zeroed[j] {
            zeroed[j] = true;
            keep_b.push(j);
        }
    }
    let mut pos_of_row: Vec<Option<usize>> = vec![None; qp.m];
    for (pos, &i) in first_c.iter().chain(then_c).enumerate() {
        pos_of_row[i] = Some(pos);
    }
    let mut normals = vec![vec![0.0; n]; first_c.len() + then_c.len()];
    let (a_irows, a_jcols, a_vals) = (qp.a.irows(), qp.a.jcols(), qp.a.values());
    for k in 0..a_irows.len() {
        let col = (a_jcols[k] - 1) as usize;
        if let Some(pos) = pos_of_row[(a_irows[k] - 1) as usize] {
            if !zeroed[col] {
                normals[pos][col] += a_vals[k];
            }
        }
    }
    let mut basis: Vec<Vec<Number>> = Vec::new();
    let mut keep_c = Vec::new();
    for (v, &i) in normals.iter_mut().zip(first_c.iter().chain(then_c)) {
        if accept_if_independent_above(v, &mut basis, abs_floor) {
            keep_c.push(i);
        }
    }
    for &j in then_b {
        if zeroed[j] {
            continue;
        }
        // Column `j` already zero in the basis: `e_j` is orthogonal to it, so
        // independent, and keeping it changes nothing. The common case.
        if basis.iter().all(|q| q[j] == 0.0) {
            zeroed[j] = true;
            keep_b.push(j);
            continue;
        }
        // The same two-pass residual test `accept_if_independent` applies.
        let mut r = vec![0.0; n];
        r[j] = 1.0;
        let before = basis.len();
        if !accept_if_independent_above(&mut r, &mut basis, abs_floor) {
            continue;
        }
        basis.truncate(before);
        zeroed[j] = true;
        keep_b.push(j);
        // Keep it by zeroing column `j` of the basis instead of adding to it.
        // With `u = Qᵀe_j` the zeroed columns' Gram matrix is `I − uuᵀ`, and
        // `(I − uuᵀ)^{-1/2} = I + c·uuᵀ` restores orthonormality in `O(k_c n)`
        // — when `1 − ‖u‖²` is large enough to take the reciprocal square root
        // of accurately. Below that, orthonormalize afresh.
        let u: Vec<Number> = basis.iter().map(|q| q[j]).collect();
        let s = dot(&u, &u);
        for q in basis.iter_mut() {
            q[j] = 0.0;
        }
        if 1.0 - s >= RANK1_UPDATE_MIN {
            let c = (1.0 / (1.0 - s).sqrt() - 1.0) / s;
            let mut w = vec![0.0; n];
            for (q, &ul) in basis.iter().zip(&u) {
                if ul != 0.0 {
                    for (wi, &qi) in w.iter_mut().zip(q) {
                        *wi += ul * qi;
                    }
                }
            }
            for (q, &ui) in basis.iter_mut().zip(&u) {
                if ui != 0.0 {
                    for (qi, &wi) in q.iter_mut().zip(&w) {
                        *qi += c * ui * wi;
                    }
                }
            }
        } else {
            for mut q in std::mem::take(&mut basis) {
                accept_if_independent_above(&mut q, &mut basis, abs_floor);
            }
        }
    }
    (keep_c, keep_b)
}

/// [`independent_active_subset`] without the permanent-row precedence: which
/// member of a dependent set is dropped is whatever the rank test prefers.
/// `None` when no rank test ran.
fn independent_active_subset_any(
    linsol: &mut LinearSolver,
    qp: &QpProblem,
    active_cons: &[usize],
    active_bounds: &[usize],
) -> Option<(Vec<usize>, Vec<usize>)> {
    linsol.note_rank_guard_call();
    // The sparse rank-reveal (feral's `SparseLu` degeneracy probe, which
    // `LinearSolver` provides whatever the KKT backend — gh#1061) factors a
    // sparse augmented system in O(nnz) instead of the dense O(k²·n)
    // modified-Gram-Schmidt grind, which is the operation that grinds large
    // degenerate LPs (the NETLIB GEN family) to a halt.
    if let Some(kept) = independent_active_subset_sparse(linsol, qp, active_cons, active_bounds) {
        return Some(kept);
    }
    // The probe failed. Dense MGS is the fallback only while it is
    // affordable: past the budget it is gigabytes of dense normals and a
    // pass measured in minutes, run inside loops that check no deadline.
    // Past it no rank test runs, and the caller is told so: "nothing
    // dropped" is "cannot help" to a pruning caller but "full rank" to the
    // masked-deficiency guards, which must not accept on it.
    //
    // A probe stopped by the solve's deadline (gh#1206 B5) gets no dense
    // fallback either: the time is already spent, and the caller is told no
    // rank test ran.
    if crate::deadline::time_passed() {
        return None;
    }
    let k = (active_cons.len() + active_bounds.len()) as Number;
    if k * k * qp.n as Number > DENSE_GUARD_FLOP_BUDGET {
        return None;
    }
    Some(independent_active_subset_dense(
        qp,
        active_cons,
        active_bounds,
    ))
}

/// Largest `k²·n` for which [`independent_active_subset_any`] falls back to
/// dense Gram-Schmidt when the sparse probe fails: seconds rather than minutes
/// (the gh#1061 test fixture, `k²·n = 2.7·10¹⁰`, spent 68 s in the guard), and
/// at the worst `k ≈ n` shape about `n = 2000`, some 30 MB of dense normals. The
/// gh#1061 model (`k ≈ 14 000`, `n ≈ 15 000`) is `3·10¹²`, so it is skipped
/// rather than ground through.
const DENSE_GUARD_FLOP_BUDGET: Number = 1e10;

/// Sparse linear-independence guard via the backend's Ipopt-style
/// degeneracy probe. Builds the active-row Jacobian `J` as a 1-based
/// triplet (`n_cols = qp.n`; general rows `0..active_cons.len()`
/// ordered before bound rows, so general rows win ties — matching the
/// dense path), calls `determine_dependent_rows`, and maps the flagged
/// rows back to `(keep_cons, keep_bounds)`. Returns `None` on a probe
/// failure so the caller can fall back to dense MGS.
fn independent_active_subset_sparse(
    linsol: &mut LinearSolver,
    qp: &QpProblem,
    active_cons: &[usize],
    active_bounds: &[usize],
) -> Option<(Vec<usize>, Vec<usize>)> {
    independent_active_subset_sparse_weighted(
        linsol,
        qp,
        active_cons,
        active_bounds,
        |_| 1.0,
        |_| 1.0,
    )
}

/// [`independent_active_subset_sparse`] with each general row `i` scaled by
/// `w_con(i)` and each bound row `j` by `w_bnd(j)`. Scaling a row changes
/// none of the dependencies, only which member of a dependent set the
/// probe's pivoting flags: a heavily weighted row out-pivots the others in
/// every column it touches, so the singular pivots fall on the light ones.
fn independent_active_subset_sparse_weighted(
    linsol: &mut LinearSolver,
    qp: &QpProblem,
    active_cons: &[usize],
    active_bounds: &[usize],
    w_con: impl Fn(usize) -> Number,
    w_bnd: impl Fn(usize) -> Number,
) -> Option<(Vec<usize>, Vec<usize>)> {
    let n_cols = qp.n;
    let n_c = active_cons.len();
    let n_b = active_bounds.len();
    let n_rows = n_c + n_b;
    if n_rows == 0 {
        return Some((Vec::new(), Vec::new()));
    }

    // Each active general row maps to J-row `pos` (its index in
    // `active_cons`); each active bound maps to J-row `n_c + b`.
    let mut j_row_of_con: Vec<Option<usize>> = vec![None; qp.m];
    for (pos, &row) in active_cons.iter().enumerate() {
        j_row_of_con[row] = Some(pos);
    }

    let mut irn: Vec<Index> = Vec::new();
    let mut jcn: Vec<Index> = Vec::new();
    let mut vals: Vec<Number> = Vec::new();

    // General-constraint rows: scatter the sparse Jacobian `A` in one pass.
    let a_irows = qp.a.irows();
    let a_jcols = qp.a.jcols();
    let a_vals = qp.a.values();
    for k in 0..a_irows.len() {
        let row = (a_irows[k] - 1) as usize;
        if let Some(pos) = j_row_of_con[row] {
            let col = (a_jcols[k] - 1) as usize;
            irn.push((pos + 1) as Index);
            jcn.push((col + 1) as Index);
            vals.push(a_vals[k] * w_con(row));
        }
    }

    // Variable-bound rows: a unit entry `(n_c + b, var, 1)`.
    for (b, &var) in active_bounds.iter().enumerate() {
        irn.push((n_c + b + 1) as Index);
        jcn.push((var + 1) as Index);
        vals.push(w_bnd(var));
    }

    let mut c_deps: Vec<Index> = Vec::new();
    let st = linsol.determine_dependent_rows(
        n_rows as Index,
        n_cols as Index,
        &irn,
        &jcn,
        &vals,
        &mut c_deps,
    );
    if st != ESymSolverStatus::Success {
        return None;
    }

    let mut dropped = vec![false; n_rows];
    for &d in &c_deps {
        let d = d as usize;
        if d < n_rows {
            dropped[d] = true;
        }
    }

    let mut keep_cons = Vec::with_capacity(n_c);
    for (pos, &row) in active_cons.iter().enumerate() {
        if !dropped[pos] {
            keep_cons.push(row);
        }
    }
    let mut keep_bounds = Vec::with_capacity(n_b);
    for (b, &var) in active_bounds.iter().enumerate() {
        if !dropped[n_c + b] {
            keep_bounds.push(var);
        }
    }

    Some((keep_cons, keep_bounds))
}

/// Dense modified-Gram-Schmidt linear-independence guard — the fallback
/// when the sparse probe fails, within [`DENSE_GUARD_FLOP_BUDGET`].
/// Allocates a dense normal per active row and orthogonalizes; O(k²·n).
fn independent_active_subset_dense(
    qp: &QpProblem,
    active_cons: &[usize],
    active_bounds: &[usize],
) -> (Vec<usize>, Vec<usize>) {
    let n = qp.n;

    // Gather dense normals for the active general-constraint rows from
    // the sparse Jacobian in one pass.
    let mut pos_of_row: Vec<Option<usize>> = vec![None; qp.m];
    for (pos, &row) in active_cons.iter().enumerate() {
        pos_of_row[row] = Some(pos);
    }
    let mut cons_normals = vec![vec![0.0; n]; active_cons.len()];
    let a_irows = qp.a.irows();
    let a_jcols = qp.a.jcols();
    let a_vals = qp.a.values();
    for k in 0..a_irows.len() {
        let row = (a_irows[k] - 1) as usize;
        if let Some(pos) = pos_of_row[row] {
            let col = (a_jcols[k] - 1) as usize;
            cons_normals[pos][col] += a_vals[k];
        }
    }

    let mut basis: Vec<Vec<Number>> = Vec::new();
    let mut keep_cons = Vec::new();
    let mut keep_bounds = Vec::new();

    for (pos, &row) in active_cons.iter().enumerate() {
        let mut v = std::mem::take(&mut cons_normals[pos]);
        if accept_if_independent(&mut v, &mut basis) {
            keep_cons.push(row);
        }
    }
    for &var in active_bounds {
        let mut v = vec![0.0; n];
        v[var] = 1.0;
        if accept_if_independent(&mut v, &mut basis) {
            keep_bounds.push(var);
        }
    }

    (keep_cons, keep_bounds)
}

/// The rank test of last resort: for a working set whose KKT matrix failed to
/// factor at every inertia shift and in which [`independent_active_subset`]
/// found nothing to drop.
///
/// The sparse probe and the dense Gram-Schmidt take the rows in an order that
/// their residuals do not decide, so neither is rank-revealing: a dependency
/// spread along a chain of rows with geometrically decaying weights leaves
/// every pivot of order one. Maros-Meszaros MOSARQP2 starts its elastic phase
/// on such a set, 68 rows in 68 free variables with singular values
/// `…, 1.03, 6e-9, 4e-16` and no probe pivot below `1e-4`. Taking the row with
/// the largest residual next puts both dependent rows last, at `5e-9` and
/// `3e-18`.
///
/// All bounds are kept, so the rows are compared on the variables no active
/// bound holds. Permanent rows (`bl == bu`) go first and are dropped only for
/// dependence on each other (gh#974). `None` where that cannot be decided here:
/// a permanent row is short of rank only because of the active bounds, the work
/// is over [`PIVOTED_RANK_FLOP_BUDGET`], or the deadline passed.
fn independent_active_rows_pivoted(
    qp: &QpProblem,
    active_cons: &[usize],
    active_bounds: &[usize],
) -> Option<Vec<usize>> {
    let k = active_cons.len();
    let mut pos_of_row = vec![usize::MAX; qp.m];
    for (pos, &i) in active_cons.iter().enumerate() {
        pos_of_row[i] = pos;
    }
    let mut held = vec![false; qp.n];
    active_bounds.iter().for_each(|&j| held[j] = true);
    // The entries of the active rows, as `(position, variable, value)`, and a
    // column for each free variable among them.
    let (ai, aj, av) = (qp.a.irows(), qp.a.jcols(), qp.a.values());
    let entries = || {
        (0..av.len())
            .map(|t| {
                (
                    pos_of_row[(ai[t] - 1) as usize],
                    (aj[t] - 1) as usize,
                    av[t],
                )
            })
            .filter(|e| e.0 != usize::MAX)
    };
    let mut col_of = vec![usize::MAX; qp.n];
    let mut n_free = 0;
    for (_, j, _) in entries() {
        if !held[j] && col_of[j] == usize::MAX {
            col_of[j] = n_free;
            n_free += 1;
        }
    }
    if (k * k) as Number * n_free as Number > PIVOTED_RANK_FLOP_BUDGET {
        return None;
    }
    // Each row on the free variables, and its norm on all of them.
    let mut rows = vec![vec![0.0; n_free]; k];
    let mut norm = vec![0.0; k];
    for (pos, j, v) in entries() {
        norm[pos] += v * v;
        if !held[j] {
            rows[pos][col_of[j]] += v;
        }
    }
    norm.iter_mut().for_each(|v| *v = v.sqrt());

    let permanent: Vec<bool> = active_cons.iter().map(|&i| qp.bl[i] == qp.bu[i]).collect();
    let mut left: Vec<usize> = (0..k).collect();
    let mut keep = Vec::with_capacity(k);
    for stage in [true, false] {
        loop {
            if crate::deadline::expired() {
                return None;
            }
            // The largest residual relative to its row, among this stage's.
            let mut best: Option<(usize, Number)> = None;
            for (at, &r) in left.iter().enumerate() {
                if permanent[r] == stage && norm[r] > 0.0 {
                    let rel = dot(&rows[r], &rows[r]).sqrt() / norm[r];
                    if rel > PIVOTED_RANK_REL_TOL && best.is_none_or(|(_, b)| rel > b) {
                        best = Some((at, rel));
                    }
                }
            }
            let Some((at, rel)) = best else { break };
            let r = left.swap_remove(at);
            let inv = 1.0 / (rel * norm[r]);
            let mut q = std::mem::take(&mut rows[r]);
            q.iter_mut().for_each(|v| *v *= inv);
            for &o in &left {
                for _pass in 0..2 {
                    let d = dot(&q, &rows[o]);
                    if d != 0.0 {
                        for (v, &qv) in rows[o].iter_mut().zip(&q) {
                            *v -= d * qv;
                        }
                    }
                }
            }
            keep.push(active_cons[r]);
        }
        if stage && left.iter().any(|&r| permanent[r]) {
            // Dependent on the other permanent rows, or only once the bounds
            // hold their variables?
            let perm: Vec<usize> = (0..k)
                .filter(|&r| permanent[r])
                .map(|r| active_cons[r])
                .collect();
            if !active_bounds.is_empty()
                && independent_active_rows_pivoted(qp, &perm, &[])?.len() > keep.len()
            {
                return None;
            }
            left.retain(|&r| !permanent[r]);
        }
    }
    keep.sort_unstable();
    Some(keep)
}

/// Largest `k²·n_free` for which [`independent_active_rows_pivoted`] runs:
/// about a second of dense Gram-Schmidt, where the alternative is a solve that
/// ends with no step.
const PIVOTED_RANK_FLOP_BUDGET: Number = 1e9;

/// The residual, relative to the row, at or below which
/// [`independent_active_rows_pivoted`] calls a row dependent.
const PIVOTED_RANK_REL_TOL: Number = 1e-7;

/// One modified-Gram-Schmidt step: orthogonalize `v` against `basis`
/// (two passes for numerical robustness against loss of orthogonality).
/// If the residual keeps a non-negligible fraction of `v`'s original
/// norm, normalize it, append it to `basis`, and return `true` (the row
/// is linearly independent); otherwise leave `basis` unchanged and
/// return `false` (linearly dependent / redundant).
fn accept_if_independent(v: &mut [Number], basis: &mut Vec<Vec<Number>>) -> bool {
    accept_if_independent_above(v, basis, 0.0)
}

/// [`accept_if_independent`], except that a residual at or below `abs_floor`
/// is dependent too, whatever the normal's own size.
fn accept_if_independent_above(
    v: &mut [Number],
    basis: &mut Vec<Vec<Number>>,
    abs_floor: Number,
) -> bool {
    let orig = dot(v, v).sqrt();
    if orig == 0.0 {
        return false;
    }
    for _pass in 0..2 {
        for q in basis.iter() {
            let d = dot(q, v);
            if d != 0.0 {
                for (vi, &qi) in v.iter_mut().zip(q.iter()) {
                    *vi -= d * qi;
                }
            }
        }
    }
    let r = dot(v, v).sqrt();
    if r > (RANK_REL_TOL * orig).max(abs_floor) {
        let inv = 1.0 / r;
        basis.push(v.iter().map(|&vi| vi * inv).collect());
        true
    } else {
        false
    }
}

fn dot(a: &[Number], b: &[Number]) -> Number {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[derive(Clone, Copy)]
enum DropTarget {
    Cons(usize),
    Bound(usize),
}

/// Total ordering on `DropTarget` used by Bland's tie-break:
/// constraint indices `0..m` come before bound indices `0..n`.
/// Stable across iterations because the index spaces don't change
/// over the lifetime of a single `solve_general` call.
fn drop_target_key(t: DropTarget) -> (u8, usize) {
    match t {
        DropTarget::Cons(i) => (0, i),
        DropTarget::Bound(i) => (1, i),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BlockerTarget {
    Cons(usize, ConsStatus),
    Bound(usize, BoundStatus),
}

fn blocker_index_key(b: BlockerTarget) -> (u8, usize) {
    match b {
        BlockerTarget::Cons(i, _) => (0, i),
        BlockerTarget::Bound(i, _) => (1, i),
    }
}

/// Slot of a row (`0..m`) or bound (`m..m + n`).
fn blocker_slot(b: BlockerTarget, m: usize) -> usize {
    match b {
        BlockerTarget::Cons(i, _) => i,
        BlockerTarget::Bound(i, _) => m + i,
    }
}

/// What to do about a slot that was dropped for its multiplier and blocks the
/// very next step.
///
/// In exact arithmetic it cannot: the step descends, and descent leaves a row
/// whose multiplier has the wrong sign on its feasible side. So one of the two
/// numbers is round-off, and going by both dropped and re-added the row at
/// `α = 0` until `max_iter`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Reblock {
    /// The rate is: the row is a combination of the active ones, or the step
    /// is too short to violate it. It stays out.
    HoldOut,
    /// The multiplier is: the row goes back, and stays until `x` moves.
    PutBack,
}

fn judge_reblock(qp: &QpProblem, slot: usize, rate: Number, p_inf: Number, cap: Number) -> Reblock {
    let at = if slot < qp.m {
        [qp.bl[slot], qp.bu[slot]]
    } else {
        [qp.xl[slot - qp.m], qp.xu[slot - qp.m]]
    };
    let size = at
        .iter()
        .filter(|v| v.abs() < NLP_UPPER_BOUND_INF)
        .fold(1.0_f64, |a, v| a.max(v.abs()));
    if rate <= TABU_DRIFT_REL * p_inf || rate * cap <= ROUND_OFF_RATE * size {
        Reblock::HoldOut
    } else {
        Reblock::PutBack
    }
}

/// Whether the ratio test has to look again with a lower rate threshold, and
/// which: `feas_tol / α` for a step longer than 1.
///
/// The test leaves out rows whose rate is below `rate_tol = feas_tol`, because
/// they move less than `feas_tol`. That holds up to `α = 1`. A δ-shifted step
/// is short and is taken `α` times (see [`model_step_cap`]): at `α = 2e7`, an
/// elastic slack with a rate of `1.1e-11` went `2.4e-4` through its bound, was
/// snapped back when it next blocked, and took `x` off a row nothing then
/// restored. The feasibility phase stopped there and called a feasible QP
/// `Infeasible`.
fn long_step_rate_tol(alpha: Number, rate_tol: Number, feas_tol: Number) -> Option<Number> {
    (alpha.is_finite() && alpha * rate_tol > feas_tol).then(|| feas_tol / alpha)
}

/// Whether the wrong-sign multiplier of a slot [`judge_reblock`] put back is
/// small enough, next to the others, to be what it was judged to be.
fn withheld_is_round_off(withheld: Number, lambda: &[Number]) -> bool {
    withheld <= Number::EPSILON.sqrt() * (1.0 + step_inf_norm(lambda))
}

/// The rows the ratio test holds back: those pruned as dependent, while their
/// rate is round-off, and the one [`judge_reblock`] keeps out of this step.
#[derive(Clone, Copy)]
struct Tabu<'a> {
    bounds: &'a [bool],
    cons: &'a [bool],
    p_inf: Number,
    held_out: Option<usize>,
}

/// The first bound the step `x + αp`, `α ≤ cap`, runs into, for the loops
/// whose only blockers are bounds.
fn first_bound_hit(
    qp: &QpProblem,
    working: &WorkingSet,
    x: &[Number],
    p: &[Number],
    cap: Number,
    feas_tol: Number,
) -> (Number, Option<(usize, BoundStatus)>) {
    let scan = |rate_tol: Number| {
        let mut hit = (cap, None);
        for i in (0..qp.n).filter(|&i| !working.bounds[i].is_active()) {
            let (room, side) = if p[i] < -rate_tol && qp.xl[i] > NLP_LOWER_BOUND_INF {
                (x[i] - qp.xl[i], BoundStatus::AtLower)
            } else if p[i] > rate_tol && qp.xu[i] < NLP_UPPER_BOUND_INF {
                (qp.xu[i] - x[i], BoundStatus::AtUpper)
            } else {
                continue;
            };
            let r = room / p[i].abs();
            if r < hit.0 {
                hit = (r, Some((i, side)));
            }
        }
        hit
    };
    let hit = scan(feas_tol);
    if hit.0 == Number::INFINITY {
        return scan(ray_rate_tol(p, feas_tol));
    }
    long_step_rate_tol(hit.0, feas_tol, feas_tol).map_or(hit, scan)
}

/// The rate above which a row or bound blocks a step without end.
///
/// Per unit of `p`, since a ray has no length, and no looser than `1e-9`,
/// since along a ray no rate is too slow to matter. At the SQP's `feas_tol` of
/// `1e-3`, QPs with every variable in `[−1, 1]` were `Unbounded`.
fn ray_rate_tol(p: &[Number], feas_tol: Number) -> Number {
    feas_tol.min(1e-9) * step_inf_norm(p)
}

/// The ratio-test candidates along `p` at [`ray_rate_tol`] instead of the
/// absolute `feas_tol`. Called only when the absolute test found no blocker and
/// the F2 recession-ray certificate is about to fire (a step that would not
/// certify is left exactly as it was).
///
/// A ray is a direction, so whether anything blocks it cannot depend on how
/// long `p` happens to be. The absolute filter makes it depend on exactly
/// that: gh#1023's LP reached a vertex (67 active rows, `n = 67`) whose step
/// was a `1.9e-8` drift correction in the epigraph variable, every row's
/// `a·p` sat below `1e-9` (the largest `2.1e-11`, i.e. `1.1e-3` per unit of
/// `p`), the candidate list came back empty, and an LP with a finite optimum
/// was certified `Unbounded`.
///
/// `tabu` carries the loop's rank-tabu flags, so the same drift-band
/// suppression applies.
#[allow(clippy::too_many_arguments)]
fn direction_scaled_blockers(
    qp: &QpProblem,
    working: &WorkingSet,
    x: &[Number],
    ax: &[Number],
    p: &[Number],
    ap: &[Number],
    tabu: Option<Tabu>,
    feas_tol: Number,
) -> Vec<(BlockerTarget, Number, Number)> {
    let tol = ray_rate_tol(p, feas_tol);
    blockers_above(qp, working, x, ax, p, ap, tabu, tol)
}

/// Every inactive row and bound that `p` approaches at a rate above `tol`, as
/// `(target, ratio, rate)`, but for those the rank-tabu holds back.
///
/// The tabu is rate-aware: a row pruned as linearly dependent has true
/// `a·p = 0`, so it is suppressed only while its rate stays in the drift band
/// (`|a·p| ≤ TABU_DRIFT_REL·‖p‖`). Once the active set has evolved and the row
/// carries an O(1) rate it is a genuine blocker, and the step has to stop at
/// it (otherwise ‖p‖ overshoots to ~1e14).
///
/// An inactive equality row is one a prune or the start called dependent, so
/// it answers to the same band. Outside it the row was not, and the step must
/// not leave it: skipped, as it used to be, nothing ever brought it back, and
/// a phase-1 ended `Optimal` 2 away from its own row.
#[allow(clippy::too_many_arguments)]
fn blockers_above(
    qp: &QpProblem,
    working: &WorkingSet,
    x: &[Number],
    ax: &[Number],
    p: &[Number],
    ap: &[Number],
    tabu: Option<Tabu>,
    tol: Number,
) -> Vec<(BlockerTarget, Number, Number)> {
    let mut candidates = Vec::new();
    let in_drift_band = |slot: usize, rate: Number| {
        tabu.is_some_and(|t| {
            let flag = if slot < qp.m {
                t.cons[slot]
            } else {
                t.bounds[slot - qp.m]
            };
            t.held_out == Some(slot)
                || (flag && rate.abs() <= (TABU_DRIFT_REL * t.p_inf).max(ROUND_OFF_RATE))
        })
    };
    for i in 0..qp.n {
        if working.bounds[i].is_active() || in_drift_band(qp.m + i, p[i]) {
            continue;
        }
        if p[i] < -tol && qp.xl[i] > NLP_LOWER_BOUND_INF {
            let r = (x[i] - qp.xl[i]) / -p[i];
            candidates.push((BlockerTarget::Bound(i, BoundStatus::AtLower), r, p[i].abs()));
        }
        if p[i] > tol && qp.xu[i] < NLP_UPPER_BOUND_INF {
            let r = (qp.xu[i] - x[i]) / p[i];
            candidates.push((BlockerTarget::Bound(i, BoundStatus::AtUpper), r, p[i].abs()));
        }
    }
    for i in 0..qp.m {
        if working.constraints[i].is_active() || in_drift_band(i, ap[i]) {
            continue;
        }
        if qp.bl[i] == qp.bu[i] {
            let band = tabu.map_or(0.0, |t| TABU_DRIFT_REL * t.p_inf);
            if ap[i].abs() > tol.max(band) {
                let r = ((qp.bl[i] - ax[i]) / ap[i]).max(0.0);
                candidates.push((BlockerTarget::Cons(i, ConsStatus::Equality), r, ap[i].abs()));
            }
            continue;
        }
        if ap[i] < -tol && qp.bl[i] > NLP_LOWER_BOUND_INF {
            let r = (ax[i] - qp.bl[i]) / -ap[i];
            candidates.push((BlockerTarget::Cons(i, ConsStatus::AtLower), r, ap[i].abs()));
        }
        if ap[i] > tol && qp.bu[i] < NLP_UPPER_BOUND_INF {
            let r = (qp.bu[i] - ax[i]) / ap[i];
            candidates.push((BlockerTarget::Cons(i, ConsStatus::AtUpper), r, ap[i].abs()));
        }
    }
    candidates
}

/// Pick a blocking direction from the ratio-test candidate list.
///
/// `AntiCyclingChoice::None` and `AntiCyclingChoice::Bland` both
/// take the strict-minimum ratio. The two differ on the drop
/// path, not on the ratio test — at this point in the loop the
/// difference does not manifest, so both behave identically here.
///
/// `AntiCyclingChoice::Expand` runs the Harris-style two-pass: it
/// finds `α_min`, then among directions whose ratio is within
/// `feas_tol · (1 + |α_min|)` of `α_min`, picks the one with the
/// largest `|a·p|` — the most "expressive" direction. This is
/// the cycling-prevention core of GMSW EXPAND (Gill-Murray-
/// Saunders-Wright 1989); the τ-growth and snap-to-bound
/// machinery is a follow-up commit.
///
/// Returns `(α, blocker)` with `α = alpha_cap` and `blocker = None`
/// when no direction blocks at less than the full step.
///
/// `alpha_cap` is the unconstrained step length the caller wants —
/// the minimizer of the QP model along `p`, which is 1.0 for an
/// unshifted Newton direction and larger (possibly `+∞`) for a
/// δ-shifted one; see [`model_step_cap`]. It is the value returned
/// when nothing blocks, and the ceiling on every value that is.
///
/// `expand_tol` is the current GMSW EXPAND τ (only consumed when
/// `opts.anti_cycling = Expand`; pass 0.0 to disable). Non-zero
/// τ relaxes the Phase-1 minimum ratio by `τ / |a·p|` per
/// candidate, ensuring strictly positive step length even at
/// degenerate vertices where multiple constraints have α = 0
/// under the strict ratio test.
fn select_blocker(
    candidates: &[(BlockerTarget, f64, f64)],
    opts: &QpOptions,
    expand_tol: f64,
    force_bland: bool,
    alpha_cap: f64,
) -> (f64, Option<BlockerTarget>) {
    if candidates.is_empty() {
        return (alpha_cap, None);
    }
    // Pass 1: minimum ratio (strict and τ-relaxed).
    let mut alpha_min = alpha_cap;
    let mut alpha_min_relaxed = alpha_cap;
    for &(_, r, ap_mag) in candidates {
        if r < alpha_min {
            alpha_min = r;
        }
        let r_relaxed = if ap_mag > 0.0 {
            r + expand_tol / ap_mag
        } else {
            r
        };
        if r_relaxed < alpha_min_relaxed {
            alpha_min_relaxed = r_relaxed;
        }
    }
    if alpha_min >= alpha_cap {
        return (alpha_cap, None);
    }

    // The anti-stall latch forces Bland (strict-min, lowest-index)
    // regardless of the configured rule.
    let effective = if force_bland {
        AntiCyclingChoice::Bland
    } else {
        opts.anti_cycling
    };
    match effective {
        AntiCyclingChoice::None | AntiCyclingChoice::Bland => {
            // Strict-min: pick the first candidate achieving
            // `alpha_min` (encounter order ⇒ lowest index for ties).
            let mut best: Option<(BlockerTarget, f64)> = None;
            for &(target, r, _) in candidates {
                if r > alpha_min {
                    continue;
                }
                if best.is_none() {
                    best = Some((target, r));
                }
            }
            let (target, r) = best.expect("non-empty candidates above");
            (r, Some(target))
        }
        AntiCyclingChoice::Expand => {
            // Harris two-pass with τ-relaxation. Phase 1 uses
            // `r_relaxed = r + τ/|a·p|`; Phase 2 picks largest
            // `|a·p|` among candidates within `tol · (1 + |α_min_relaxed|)`
            // of `α_min_relaxed`. The step length used is the
            // SELECTED candidate's *true* ratio, clamped from
            // below by `α_min_relaxed` so that even at a
            // degenerate vertex (true ratio = 0) we take a
            // strictly positive step of magnitude ≈ τ/|a·p|.
            //
            // `tol` is a window in *step length*, but what it has to bound is
            // how far the step overshoots the rows it passes, and that is
            // `tol·|a·p|` — so it is divided by the largest rate on offer
            // (gh#974). The unscaled window assumed O(1) rates and is
            // unchanged there. On the convex `SHARE1B` QP a refactor handed
            // back rates of 4e15; the 1e-9 window then admitted a candidate
            // whose ratio sat 6e-13 past the true minimum, and the step left
            // row 86 violated by 2.4e3 and bound 68 by 4.7e4.
            let rate_max = candidates.iter().fold(1.0_f64, |m, c| m.max(c.2));
            let tol = opts.feas_tol * (1.0 + alpha_min_relaxed.abs()) / rate_max;
            let mut best: Option<(BlockerTarget, f64, f64)> = None;
            for &(target, r, ap_mag) in candidates {
                let r_relaxed = if ap_mag > 0.0 {
                    r + expand_tol / ap_mag
                } else {
                    r
                };
                if r_relaxed > alpha_min_relaxed + tol {
                    continue;
                }
                let take = match best {
                    None => true,
                    Some((prev_target, _, prev_ap)) => {
                        if ap_mag > prev_ap {
                            true
                        } else if ap_mag == prev_ap {
                            blocker_index_key(target) < blocker_index_key(prev_target)
                        } else {
                            false
                        }
                    }
                };
                if take {
                    best = Some((target, r, ap_mag));
                }
            }
            match best {
                Some((target, r, _)) => {
                    // Floor the step length at the τ-relaxed minimum so
                    // we never freeze at α = 0; cap at the model minimizer.
                    let alpha = r.max(alpha_min_relaxed).min(alpha_cap).max(0.0);
                    (alpha, Some(target))
                }
                None => {
                    // Pass 2 admitted nothing. This happens when every
                    // candidate's τ-relaxed ratio exceeds the artificial
                    // `α_min_relaxed = alpha_cap` initialization by more than
                    // `tol` — reachable when |a·p| ≈ feas_tol makes
                    // `τ/|a·p|` inflate `r_relaxed` above `alpha_cap + tol`
                    // for ALL candidates (so the recorded minimum is the cap,
                    // which no real candidate attains). Fall back to the
                    // strict minimum-ratio blocker (guaranteed to exist since
                    // `α_min < alpha_cap`) and step exactly `α_min`: never
                    // freeze, panic, or overstep the first blocking
                    // constraint.
                    let mut fb: Option<BlockerTarget> = None;
                    for &(target, r, _) in candidates {
                        if r <= alpha_min {
                            fb = Some(target);
                            break;
                        }
                    }
                    (alpha_min, fb)
                }
            }
        }
    }
}

impl QpSolver for ParametricActiveSetSolver {
    fn solve(
        &mut self,
        qp: &QpProblem,
        ws: Option<&QpWarmStart>,
        opts: &QpOptions,
    ) -> Result<QpSolution, QpError> {
        let _deadline = crate::deadline::enter(opts);
        self.linsol.set_stabilized_columns(opts.stabilized_columns);
        // The second-order pass sits *here*, outside `solve_scoped`, for two
        // reasons. It is the one place every route through the engine — box,
        // equality-only, equality-plus-bounds, general, Schur, elastic,
        // homotopy — is guaranteed to pass through exactly once, so no inner
        // loop has to remember it. And its own re-solves call `solve_scoped`
        // directly, which is what stops an escape from recursing into another
        // escape (gh #848).
        let out = self
            .solve_on_either_path(qp, ws, opts)
            .and_then(|sol| self.escape_negative_curvature(qp, sol, opts));
        soften_deadline(qp, ws.map(|w| w.x.as_slice()), out)
    }

    fn solve_parametric(
        &mut self,
        qp_prev: &QpProblem,
        sol_prev: &QpSolution,
        qp_new: &QpProblem,
        opts: &QpOptions,
    ) -> Result<QpSolution, QpError> {
        let _deadline = crate::deadline::enter(opts);
        self.linsol.set_stabilized_columns(opts.stabilized_columns);
        let out = self.solve_parametric_scoped(qp_prev, sol_prev, qp_new, opts);
        let mut out = soften_deadline(qp_new, Some(&sol_prev.x), out);
        // Every route through `solve_parametric_scoped` stamps its own source,
        // so the only way to arrive here unstamped is the deadline stub
        // `soften_deadline` just substituted for a cancelled solve. Nothing was
        // reused on that path either, which is what `Cold` says. Stamping it
        // here rather than leaving `None` keeps the field's contract exact:
        // `None` means "not a parametric call", never "a parametric call whose
        // route went unrecorded".
        if let Ok(sol) = &mut out
            && sol.stats.parametric_source.is_none()
        {
            sol.stats.parametric_source = Some(ParametricSource::Cold);
        }
        out
    }

    fn solve_with_working_set(
        &mut self,
        qp: &QpProblem,
        working: &crate::working_set::WorkingSet,
        opts: &QpOptions,
    ) -> Result<QpSolution, QpError> {
        let _deadline = crate::deadline::enter(opts);
        self.linsol.set_stabilized_columns(opts.stabilized_columns);
        let out = self.solve_with_working_set_scoped(qp, working, opts);
        soften_deadline(qp, None, out)
    }

    fn solve_with_working_set_if_feasible(
        &mut self,
        qp: &QpProblem,
        working: &crate::working_set::WorkingSet,
        opts: &QpOptions,
    ) -> Result<Option<QpSolution>, QpError> {
        // The inherent method, which takes precedence over this one.
        ParametricActiveSetSolver::solve_with_working_set_if_feasible(self, qp, working, opts)
    }

    fn forget_matrices(&mut self) {
        self.discard_pinned_factor();
    }

    fn diagnostics(&self) -> QpSolverDiagnostics {
        QpSolverDiagnostics {
            rank_guard_calls: self.rank_guard_calls(),
            linsol_times: self.linsol_time_split(),
        }
    }
}

/// Entry-point boundary for the internal cancellation error.
///
/// [`QpError::DeadlineExpired`] exists so `?` propagation forces every
/// internal caller to handle a timeout instead of consuming a half-finished
/// result. It is not part of the crate's contract with its callers, though:
/// a timeout is a *soft* outcome, reported as `QpStatus::TimeLimit` on an
/// `Ok` solution exactly like `MaxIter` (and as `MaxIter` itself when the
/// working-set change budget is what ran out; see [`cut_off_solution`]).
/// Every public entry point converts it here, so the error can never escape.
/// Record which route a `solve_parametric` call took on the solution it is
/// about to return.
///
/// Applied at each of the three exits rather than inferred by the caller: the
/// guards that choose between them live here, `solve_homotopy` can decline the
/// path after they pass, and a caller re-deriving any of that would be keeping
/// a second copy of this function's control flow (gh #769).
fn stamp(mut sol: QpSolution, source: ParametricSource) -> QpSolution {
    sol.stats.parametric_source = Some(source);
    sol
}

fn soften_deadline(
    qp: &QpProblem,
    hint: Option<&[Number]>,
    out: Result<QpSolution, QpError>,
) -> Result<QpSolution, QpError> {
    match out {
        // Zero work counts: the cancelled inner solve's counters died with the
        // `Err`, and inventing a number here would be worse than reporting
        // none. `stats.time` still reflects the real budget spent.
        Err(QpError::DeadlineExpired) => Ok(cut_off_solution(qp, hint, 0, 0, 0, false)),
        other => other,
    }
}

/// Largest `n + m` for which a failed solve is tried again on the other
/// linear-algebra path. Its passes are counted in milliseconds up to here;
/// far above, the refactor path can take minutes, and a caller told `MaxIter`
/// has a faster engine to turn to.
const OTHER_PATH_MAX_DIM: usize = 1000;

/// Iterations per variable and row that a pass which does not cycle stays
/// under: the budget the convex driver gives one by default.
const AMPLE_ITERS_PER_DIM: usize = 10;

impl ParametricActiveSetSolver {
    /// [`Self::solve_scoped`], and once more on the other linear-algebra path
    /// (`use_schur_updates` flipped) if it gave up.
    ///
    /// What makes a pass cycle at a degenerate vertex is the round-off of its
    /// own factors, and the two paths do not share it: on random QPs with
    /// dependent rows, each failed on about one in a thousand, and hardly ever
    /// on the same one. The second answer passes the same tests as any other.
    ///
    /// Not after a budget the caller set ran out: a deadline, a `max_iter` too
    /// small to tell a cycle by, or `max_stall_iters`, which asks for an early
    /// failure. Nor for a cold QP without inequality rows: the loops for those
    /// know one path only, and the same solve ran twice.
    fn solve_on_either_path(
        &mut self,
        qp: &QpProblem,
        ws: Option<&QpWarmStart>,
        opts: &QpOptions,
    ) -> Result<QpSolution, QpError> {
        let first = self.solve_scoped(qp, ws, opts);
        let gave_up = match &first {
            Ok(sol) => {
                sol.status == QpStatus::MaxIter
                    && opts.max_iter as usize >= AMPLE_ITERS_PER_DIM * (qp.n + qp.m)
            }
            Err(e) => e.is_recoverable_factorization_failure(),
        };
        let one_path = ws.is_none() && is_all_equality_constraints(qp);
        if !gave_up
            || one_path
            || opts.max_stall_iters.is_some()
            || qp.n + qp.m > OTHER_PATH_MAX_DIM
        {
            return first;
        }
        // Out of time between the two: the first pass's point, as cut off.
        let cut_off = |first: Result<QpSolution, QpError>| match first {
            Ok(mut sol) => {
                sol.status = crate::deadline::cut_off_status();
                Ok(sol)
            }
            Err(_) => Err(QpError::DeadlineExpired),
        };
        if crate::deadline::expired() {
            return cut_off(first);
        }
        let other = QpOptions {
            use_schur_updates: !opts.use_schur_updates,
            ..opts.clone()
        };
        match (self.solve_scoped(qp, ws, &other), first) {
            (Ok(mut sol), first) if sol.status != QpStatus::MaxIter => {
                if let Ok(first) = &first {
                    sol.stats.add_work(&first.stats);
                }
                Ok(sol)
            }
            (_, first) if crate::deadline::expired() => cut_off(first),
            (_, first) => first,
        }
    }

    fn solve_scoped(
        &mut self,
        qp: &QpProblem,
        ws: Option<&QpWarmStart>,
        opts: &QpOptions,
    ) -> Result<QpSolution, QpError> {
        qp.validate()?;
        if crate::deadline::expired() {
            return Ok(cut_off_solution(
                qp,
                ws.map(|w| w.x.as_slice()),
                0,
                0,
                0,
                false,
            ));
        }
        if let Some(w) = ws {
            w.working.validate_dims(qp.n, qp.m)?;
            if w.x.len() != qp.n {
                return Err(QpError::WarmStartDimensionMismatch(format!(
                    "ws.x.len() = {} but n = {}",
                    w.x.len(),
                    qp.n
                )));
            }
        }

        // Warm-start feasibility pre-check (companion to the M5
        // post-hoc audit below). A warm start whose primal is already
        // infeasible cannot be repaired by the zero-RHS warm inner
        // loop: its ratio test sees already-violated inactive rows,
        // yields negative step lengths that clamp to zero, and freezes
        // the objective until `MaxIter` (observed on degenerate NETLIB
        // `gen`, where the crossover hint pins a rank-deficient vertex
        // that violates ~hundreds of inactive rows). Route such a start
        // straight to l1-elastic phase-1 — the same recovery the cold
        // path takes when `cold_general_initial` returns infeasible, and
        // the M5 audit takes post-hoc. `solve_elastic` seeds a slack-
        // feasible augmented problem and recurses through `solve_general`
        // /`solve_general_schur` *directly*, bypassing this entry, so the
        // recovery cannot loop. A feasible warm start (the common case —
        // a good crossover/SQP hint) passes untouched.
        //
        // Feasible is judged per row against the terms that meet in it
        // (`point_is_feasible_scaled`), as the drift-repair acceptance below
        // already is. An absolute `feas_tol` sits under one ulp once a row's
        // terms pass ~`1e7`: gh#1023's exact simplex vertex read `4.8e-7` on a
        // row with right-hand side `6.0e8`, went to elastic, and the elastic
        // phase-1 ran to the iteration cap.
        if let Some(w) = ws {
            if !point_is_feasible_scaled(qp, &w.x, opts.feas_tol) {
                return self.solve_elastic(qp, opts);
            }
        }

        // Cold start with linearly dependent equality rows (gh#971). Every
        // cold route below detects a rank-deficient equality block only when
        // the KKT factorization *fails* on it, and an exactly duplicated row
        // need not make it fail: the backend can count a round-off pivot
        // toward the expected inertia and return a "solution" whose
        // multipliers on the duplicate pair are `±4.4e14`. Their sum should be
        // the true `0.404` but carries only the `0.0625` resolution of numbers
        // that size, so the step computed against them is `≈ 0` at a point
        // that is not stationary — and that point came back `Optimal` at
        // `f = 0.739` against a true `0.556`, through the refactor path and
        // the Schur path alike. It reached users as `Solve_Succeeded` from the
        // active-set SQP, whose step QPs take this cold route with the
        // homotopy off. So rank-reveal first rather than wait for a failure
        // that may not come; the recursion is on a strictly smaller row set,
        // and the full-row solve below still runs whenever the reduced answer
        // is not decisive.
        let mut spent = QpStats::default();
        if ws.is_none() {
            if let Some(sol) =
                self.solve_pruned(qp, opts, |s, q, o| s.solve_scoped(q, None, o), &mut spent)?
            {
                return Ok(sol);
            }
        }
        // A reduced solve that was not decisive is still work this call did;
        // the full-row solve's stats carry it (gh#1042).
        let mut sol = self.solve_scoped_full_rows(qp, ws, opts)?;
        sol.stats.add_work(&spent);
        Ok(sol)
    }

    /// [`Self::solve_scoped`] past its dependent-equality pre-solve: the
    /// homotopy, the general and fast paths, and the feasibility audit, on
    /// the problem's own row set.
    fn solve_scoped_full_rows(
        &mut self,
        qp: &QpProblem,
        ws: Option<&QpWarmStart>,
        opts: &QpOptions,
    ) -> Result<QpSolution, QpError> {
        // Cold + general rows: try the parametric homotopy first. It returns
        // `Ok(None)` when the path cannot be started (no rows, or the box
        // relaxation is unbounded), which is a fall-through signal rather than a
        // verdict, so the conventional path below still handles everything it
        // handled before.
        if ws.is_none() && opts.use_homotopy {
            if let Some(sol) = self.solve_homotopy(qp, None, opts)? {
                return Ok(sol);
            }
        }

        let has_general_inequality = !is_all_equality_constraints(qp);

        // Any of: caller provided a warm start, or the problem has at
        // least one one-sided / two-sided general inequality row.
        if ws.is_some() || has_general_inequality {
            let sol = if opts.use_schur_updates {
                self.solve_general_schur(qp, ws, opts)?
            } else {
                self.solve_general(qp, ws, opts)?
            };

            // Feasibility audit (M5): the warm-start inner loop steps
            // with a zero-RHS active-set system, so the residuals of
            // caller-marked-active rows are frozen and an equality row
            // left `Inactive` can never enter the working set — either
            // way the loop can converge to a constraint-violating point
            // and label it `Optimal`. Audit every row + bound; on
            // violation, recover through elastic mode (the same
            // recovery the cold path uses when `cold_general_initial`
            // returns an infeasible point). `solve_elastic` recurses
            // through `solve_general` / `solve_general_schur` *directly*
            // (per `use_schur_updates`), bypassing this entry, and seeds
            // a slack-feasible augmented problem — so the recursive solve
            // is never re-audited and the recovery cannot loop. Feasible
            // warm/cold results pass untouched.
            return self.audit_and_repair(qp, sol, opts);
        }

        // Cold-start fast paths for problems with no general
        // inequalities and no warm-start.
        //
        // Audited too. These return a point without ever consulting the
        // active-set loop, so nothing else checks them — and an
        // inconsistent equality system is exactly what they cannot see:
        // the smallest possible infeasible QP, `aᵀx = c₁` and `aᵀx = c₂`
        // with `c₁ ≠ c₂` and a box, is all-equality with bounds, lands in
        // `solve_equality_plus_bounds`, and came back `Optimal` at a point
        // violating both rows by 2.9. Every tolerance, every version.
        let sol = if is_pure_equality_no_bounds(qp) {
            self.solve_equality_only(qp, opts)?
        } else if is_pure_box(qp) {
            self.solve_box_constrained(qp, opts)?
        } else {
            self.solve_equality_plus_bounds(qp, opts)?
        };
        self.audit_and_repair(qp, sol, opts)
    }

    fn solve_parametric_scoped(
        &mut self,
        qp_prev: &QpProblem,
        sol_prev: &QpSolution,
        qp_new: &QpProblem,
        opts: &QpOptions,
    ) -> Result<QpSolution, QpError> {
        if crate::deadline::expired() {
            return Ok(stamp(
                cut_off_solution(qp_new, Some(&sol_prev.x), 0, 0, 0, false),
                ParametricSource::Cold,
            ));
        }
        // Trace the homotopy from the previous problem to the new one, starting
        // from the previous solution's working set.
        //
        // This is the crate's advertised feature and was a stub that discarded
        // both prior arguments. It is the *easy* direction of the homotopy: the
        // prior solution is already optimal for the prior QP, so the path starts
        // on the solution manifold — there is no `QP_0` to construct and no box
        // relaxation to bound, which is the whole difficulty of the cold case.
        //
        // Guards, in order: the two problems must have the same shape, and the
        // same `H`. `H` is not interpolated along the path (only `g` and the row
        // bounds are), so a changed Hessian would make the traced path solve a
        // different problem than the one requested. Rather than silently
        // mispredict, fall back (see below) — correct, just not warm.
        //
        // `A`, `xl`/`xu` and `hessian_inertia` are **deliberately not** guarded
        // on, though the path does not model them either. gh #602 proposed
        // adding them and the measurement declined it; do not re-add without
        // reading `dev-notes/issue-602-parametric-eligibility.md`.
        //
        // The short version: it is not that tracing an unmodelled change is
        // harmless, it is that declining is not reliably better. Rejecting sends
        // the call to the working-set fallback, and which of the two wins swings
        // with problem size on one synthetic family — at `n = 30` the guard is
        // better or equal in 14 of 14 rows, at `n = 20` it is worse in 9 of 14,
        // by as much as 2 working-set changes against 34. That is #434's
        // situation exactly: a rule that fires on the losses and the gains alike.
        //
        // `hessian_inertia` is the clearest case against, because it has no
        // upside at all: the tracer never reads it and neither does
        // `factorize_with_inertia_control`, so declining on it can only cost —
        // measured at 2 working-set changes becoming 5, for nothing.
        //
        // What would settle it is the discriminator #434 also wanted and did not
        // find: something observable at runtime that says whether the previous
        // active set is a good guess for this problem.
        // Bound *topology* — which rows are equalities, which variables are
        // fixed — is guarded on, and this is a correctness guard rather than a
        // cost one, which is why it stands where the `A` / box guards were
        // declined.
        //
        // `ConsStatus::Equality` and `BoundStatus::Fixed` are claims about the
        // problem, and no drop test can retract either. The tracer starts from
        // `sol_prev.working` and cannot re-type a row mid-path: the row type
        // does not interpolate, so a row that is an equality at `t = 0` and a
        // range at every `t > 0` stays marked `Equality` the whole way and is
        // handed to the corrector still claiming it. That pins it to
        // `qp_new.bl[i]` — the `-1e20` sentinel when the new lower bound is
        // infinite — at a point the feasibility audit accepts, and the solve
        // reports `Optimal`. Measured: `min ½x² s.t. x == 1` re-solved as
        // `min x² s.t. x ≤ 2` returned `Optimal` at `x = -1e19`, and the same
        // through `Fixed` when a pinned variable is freed (gh #602, found in
        // review of #614).
        //
        // Declining sends the pair to the fallback below, which runs the hint
        // through `WorkingSet::reconciled_with` and so cannot make that claim.
        // A genuine parametric family does not trip this: an equality row stays
        // an equality across a sweep, and a fixed variable stays fixed.
        let same_topology = qp_prev.m == qp_new.m
            && qp_prev.n == qp_new.n
            && (0..qp_prev.m)
                .all(|i| (qp_prev.bl[i] == qp_prev.bu[i]) == (qp_new.bl[i] == qp_new.bu[i]))
            && (0..qp_prev.n).all(|j| {
                let fixed = |xl: Number, xu: Number| {
                    xl > NLP_LOWER_BOUND_INF
                        && xu < NLP_UPPER_BOUND_INF
                        && (xl - xu).abs() <= opts.feas_tol
                };
                fixed(qp_prev.xl[j], qp_prev.xu[j]) == fixed(qp_new.xl[j], qp_new.xu[j])
            });

        let same_shape = qp_prev.n == qp_new.n && qp_prev.m == qp_new.m;
        let same_h = qp_prev.h.nonzeros() == qp_new.h.nonzeros()
            && qp_prev.h.values() == qp_new.h.values()
            && qp_prev.h.irows() == qp_new.h.irows()
            && qp_prev.h.jcols() == qp_new.h.jcols();

        if same_shape
            && same_h
            && same_topology
            && sol_prev.status == QpStatus::Optimal
            && sol_prev.x.len() == qp_new.n
            && let Some(sol) = self.solve_homotopy(qp_new, Some((qp_prev, sol_prev)), opts)?
        {
            return Ok(stamp(sol, ParametricSource::Homotopy));
        }

        // The path did not run — the guard declined it, or the tracer returned
        // `Ok(None)`. Neither is a reason to throw away the *working set* the
        // caller just handed us, which is what a cold solve here does.
        //
        // The primal genuinely does not carry over (that is why there is a
        // homotopy at all), but the discrete state does: `solve_with_working_set`
        // pins a fresh primal satisfying the hinted active rows, repairs the pin
        // if some other row is violated (#428), and only then runs the
        // conventional loop. So the hint costs one pinned-KKT factorization and
        // is worth having even when it is stale — which is exactly the SQP
        // driver's standing bet (`sqp_alg.rs` warm-starts this way on every
        // iteration, because each linearization moves `A` and translates the row
        // bounds by `-c(x_k)`).
        //
        // Measured on the synthetic family in
        // `examples/parametric_eligibility_sweep.rs`, over the rejected pairs
        // (`H` perturbed, so `same_h` is false and this branch is the whole
        // behaviour of `solve_parametric`):
        //
        // | H perturbation | cold (was) | working-set hint (now) |
        // |---|---|---|
        // | 1%  | 18 changes | **3** |
        // | 10% | 18 changes | **3** |
        // | 50% | 17 changes | **2** |
        //
        // The hint survives a 50% Hessian perturbation because what it encodes
        // is which constraints bind, and that is far more stable under a change
        // of `H` than the iterate is. See gh #602 and
        // `dev-notes/issue-602-parametric-eligibility.md`.
        //
        // Conditions. The working set must be dimensionally valid for the new
        // problem, or `solve_with_working_set` rejects it with
        // `WarmStartDimensionMismatch` — a hard `Err` out of a call that has a
        // perfectly good cold answer available, which would turn a shape change
        // from "warm start unavailable" into "solve failed". And the previous
        // solve must have reached `Optimal`: a `TimeLimit` result carries
        // `WorkingSet::cold` (all-inactive, i.e. no information) and a `MaxIter`
        // one carries a set that was still moving, neither of which the
        // measurement above covers.
        //
        // `reconciled_with` is not optional. Dimensional validity is not enough
        // to make a working set *meaningful* for another problem: `Equality`
        // and `Fixed` assert `bl == bu` / `xl == xu` about the problem they came
        // from, and the solver never drops either, so carrying one onto a
        // problem where the row is an inequality pins it to a bound that does
        // not exist and reports the result `Optimal`. That is a wrong answer,
        // not a slow one — see `WorkingSet::reconciled_with`, and the two
        // regression tests it names.
        if sol_prev.status == QpStatus::Optimal
            && sol_prev.working.validate_dims(qp_new.n, qp_new.m).is_ok()
        {
            let hint = sol_prev.working.reconciled_with(qp_new, opts);
            return self
                .solve_with_working_set(qp_new, &hint, opts)
                .map(|sol| stamp(sol, ParametricSource::WorkingSet));
        }
        self.solve(qp_new, None, opts)
            .map(|sol| stamp(sol, ParametricSource::Cold))
    }

    fn solve_with_working_set_scoped(
        &mut self,
        qp: &QpProblem,
        working: &crate::working_set::WorkingSet,
        opts: &QpOptions,
    ) -> Result<QpSolution, QpError> {
        let ws = match self.warm_start_from_working_set(qp, working, opts)? {
            Ok(ws) => ws,
            Err(timed_out) => return Ok(timed_out),
        };
        // gh#1206 B7. A pinned point still infeasible after the repair (it
        // gave up: too many violated rows, or `|W| + violated > n`) fails
        // `solve`'s admission pre-check, which sends it to the l1-elastic
        // phase 1 seeded at the *origin* — discarding the hint entirely and
        // paying about one working-set change per row to rebuild it. Seed
        // that phase at the pinned point instead: the hint's rows are active
        // there, and only the violated ones need slacks. Everything else
        // about the route — the phase, its recovery seeds, the second-order
        // pass `solve` would run — is unchanged.
        //
        // Only a point the pin actually determined qualifies: one solved
        // from an *unshifted* pinned KKT (`pinned_factor` is kept only then)
        // over a non-empty working set. A shifted pin leaves the free
        // directions at `−g/δ` — on an LP with an empty hint, a point ~1e8
        // out — and seeding there cost `h_zero_general_inequalities` its
        // 1e-8 answer; such a hint keeps the origin.
        //
        // And only a hint that is *nearly* right. The repair declines for two
        // reasons, and only one is B7's: `|W| + violated > n` (the hint pins
        // a full vertex, so it cannot add rows without a drop). The other —
        // more violated rows than `max(|W|/4, PIN_REPAIR_MIN_ROWS)` — is the
        // badly-wrong hint the pre-check was written for, and seeded there
        // it cost #428's MPC sweep 111 pivots where the origin needs 14.
        let active = ws.working.active_count();
        let nearly_right = || {
            violated_inactive(qp, &ws.x, &ws.working, opts.feas_tol)
                .is_some_and(|(c, b)| c.len() + b.len() <= (active / 4).max(PIN_REPAIR_MIN_ROWS))
        };
        let pin_determined = self.pinned_factor.is_some() && active > 0;
        if opts.elastic_seed_from_hint
            && pin_determined
            && nearly_right()
            && !point_is_feasible_scaled(qp, &ws.x, opts.feas_tol)
        {
            let _deadline = crate::deadline::enter(opts);
            return self
                .solve_elastic_seeded(qp, opts, Some(&ws.x))
                .and_then(|sol| self.escape_negative_curvature(qp, sol, opts));
        }
        self.solve(qp, Some(&ws), opts)
    }

    /// [`QpSolver::solve_with_working_set`], except that a working set whose
    /// pinned point is infeasible for `qp`, even after the pin repair, comes
    /// back `Ok(None)` instead of going to the ℓ1-elastic phase 1 (gh#1061).
    /// So does one whose pinned KKT does not factor, without the rank prune
    /// `solve_with_working_set` would run to rescue it.
    ///
    /// For a caller with a better way to a feasible point than that phase,
    /// which on a large model costs a pivot per row it has to bring in.
    /// gh#1061's second SQP step QP (n = 14 952, 10 818 equalities, feasible:
    /// IPOPT 128.990447) was warm-started from the first QP's working set,
    /// pinned infeasible, and reached the 300 s cap in the elastic phase after
    /// 564 working-set changes.
    pub fn solve_with_working_set_if_feasible(
        &mut self,
        qp: &QpProblem,
        working: &crate::working_set::WorkingSet,
        opts: &QpOptions,
    ) -> Result<Option<QpSolution>, QpError> {
        let _deadline = crate::deadline::enter(opts);
        self.linsol.set_stabilized_columns(opts.stabilized_columns);
        self.pin_prunes = false;
        let pinned = self.warm_start_from_working_set(qp, working, opts);
        self.pin_prunes = true;
        let ws = match pinned {
            Ok(Ok(ws)) => ws,
            Ok(Err(timed_out)) => return Ok(Some(timed_out)),
            // A hint whose pinned KKT does not factor is as unusable here as
            // one that pins infeasible.
            Err(e) if e.is_recoverable_factorization_failure() => return Ok(None),
            Err(e) => return soften_deadline(qp, None, Err(e)).map(Some),
        };
        // The same test `solve` applies before it routes a warm start to
        // the elastic phase.
        if !point_is_feasible_scaled(qp, &ws.x, opts.feas_tol) {
            return Ok(None);
        }
        soften_deadline(qp, None, self.solve(qp, Some(&ws), opts)).map(Some)
    }

    /// The warm start [`QpSolver::solve_with_working_set`] hands to `solve`:
    /// the hint made well-formed for `qp`, pinned, and repaired if its pinned
    /// point violates another row. `Ok(Err(sol))` is a deadline that expired
    /// before any of that ran.
    fn warm_start_from_working_set(
        &mut self,
        qp: &QpProblem,
        working: &crate::working_set::WorkingSet,
        opts: &QpOptions,
    ) -> Result<Result<QpWarmStart, QpSolution>, QpError> {
        qp.validate()?;
        working.validate_dims(qp.n, qp.m)?;
        if crate::deadline::expired() {
            return Ok(Err(cut_off_solution(qp, None, 0, 0, 0, false)));
        }

        // Make the hint well-formed for `qp` before anything trusts it.
        //
        // This entry point is public API and the hint is caller-supplied, so
        // `Equality` / `Fixed` can arrive on a problem where the row is a range
        // or the variable free. Neither status is droppable, so the pin lands on
        // a bound `qp` does not have — the `-1e20` sentinel — and the feasibility
        // audit accepts it, because such a point genuinely is feasible. The
        // result is `Optimal` at a wrong answer, and no check downstream of here
        // can catch it: the point is optimal for the problem the working set
        // describes, and it is the working set that describes the wrong problem
        // (gh #602, raised in review of #614).
        //
        // It is *close* to a no-op for a well-formed hint — it re-derives
        // statuses that already agree with `qp` — but not exactly one, and the
        // measurement is the honest version of that claim rather than the
        // convenient one. On `benchmarks/warmstart` the conventional arms are
        // bit-identical and the homotopy arms improve (`cold-sqp-hom`
        // 28487 -> 27828, `warm-sqp-hom` 2005 -> 1755), solved counts unchanged.
        // On the CLI fixture sweep five lines move, all on fixtures that were
        // already failing; `jit1` on the homotopy arm goes from
        // `MaximumIterationsExceeded` to a converged solve (dual inf 9.3e-9,
        // constraint violation 6.5e-19). The residual difference comes from
        // hints where a variable's bounds sit within `feas_tol` of each other
        // without being equal, which this promotes to `Fixed`.
        let working = &working.reconciled_with(qp, opts);

        // Factor the pinned KKT for a primal that satisfies the hinted active
        // rows (pruning the hint first if it is rank-deficient).
        let (x_init, fwd_working) = self.pin_working_set(qp, working, opts)?;

        // A pinned primal that is infeasible for some *other* row is the
        // signature of an active set that has moved since the hint was
        // recorded. `solve`'s admission pre-check would drop the hint whole
        // and fall back to a cold l1-elastic phase-1, spending about one
        // working-set change per constraint row to rebuild what the hint
        // already had right. Repair it instead — pin the violated rows too —
        // and hand the pre-check a feasible point (#428). A hint the repair
        // cannot rescue keeps the old path untouched.
        let (x_init, fwd_working) = if point_is_feasible_scaled(qp, &x_init, opts.feas_tol) {
            (x_init, fwd_working)
        } else {
            self.repair_pinned_hint(qp, &x_init, &fwd_working, opts, PIN_REPAIR_MAX_ROUNDS)
                .unwrap_or((x_init, fwd_working))
        };

        // The inner loop recomputes multipliers each iteration from a
        // fresh KKT solve, so the warm-start multipliers are unused;
        // pass zeros and let `solve_general` drive from `(x, working)`.
        Ok(Ok(QpWarmStart {
            x: x_init,
            lambda_g: vec![0.0; qp.m],
            lambda_x: vec![0.0; qp.n],
            working: fwd_working,
        }))
    }

    /// Refuse to certify a saddle point as a solution, and get off it when
    /// there is somewhere to go (gh #848).
    ///
    /// Runs after the engine has produced its verdict, at the choke point
    /// every public entry funnels through, so no individual exit in the
    /// engine's five inner loops has to remember to call it. Only
    /// `QpStatus::Optimal` is examined: that is the one status whose meaning
    /// is a *claim about the model* rather than about the solve, and the only
    /// one a second-order finding can falsify.
    ///
    /// The loop is the classical nonconvex active-set move (Nocedal-Wright
    /// §16.4, "if the reduced Hessian is indefinite … a direction of negative
    /// curvature is followed to a new constraint"): at a first-order point
    /// with a witness `d` satisfying `A_W d = 0` and `dᵀHd < 0`,
    ///
    /// * `∇q(x)ᵀd = 0`, because at a first-order point the gradient is a
    ///   combination of the working set's rows and `d` is orthogonal to all of
    ///   them. So `q(x + αd) = q(x) + ½α²·dᵀHd` **decreases in both
    ///   directions**. Neither sign is privileged, and the one taken is
    ///   whichever the feasible set lets travel further — a longer step is
    ///   strictly more objective decrease, since the decrease is quadratic in
    ///   `α` with no linear term to trade against.
    /// * If nothing blocks either sign, `x + αd` is feasible for every `α` and
    ///   the objective falls without bound: a certified recession ray, which
    ///   is the `dᵀPd < 0` branch of `pounce-convex`'s `ray_certifies_unbounded`
    ///   (gh #791) — a branch that had no reachable producer before this.
    ///   That exit alone answers to
    ///   [`QpOptions::certify_recession_ray`](crate::QpOptions::certify_recession_ray):
    ///   a caller that has declined recession verdicts keeps its point and
    ///   its `Optimal`, and reads the refutation off `stats.second_order`.
    /// * Otherwise the step ends on a new row or bound, which joins the
    ///   working set, and the solve resumes from there.
    ///
    /// The resume is a full solve, so it may drop what the escape pinned and
    /// return to where it started; the loop therefore terminates on *measured
    /// objective progress*, not on the working set growing. Without that it
    /// spins the budget on one fixed point — see the guard below, and the
    /// HS071 measurement in it.
    ///
    /// Exhausting the budget, or stalling, with a live witness downgrades to
    /// `QpStatus::MaxIter`. It must not stay `Optimal`: that would be the
    /// original defect with extra steps. `MaxIter` here is the honest reading
    /// — the engine refuted the point and did not reach one it can certify.
    fn escape_negative_curvature(
        &mut self,
        qp: &QpProblem<'_>,
        mut sol: QpSolution,
        opts: &QpOptions,
    ) -> Result<QpSolution, QpError> {
        if !opts.certify_second_order
            || qp.hessian_inertia == HessianInertia::Psd
            || sol.status != QpStatus::Optimal
        {
            return Ok(sol);
        }

        for _ in 0..opts.neg_curv_max_escapes {
            let d = match self.second_order_verdict(qp, &sol.working, opts)? {
                SecondOrder::Certified => {
                    sol.stats.second_order = SecondOrderVerdict::Certified;
                    return Ok(sol);
                }
                SecondOrder::NotChecked => return Ok(sol),
                SecondOrder::NegativeCurvature(d) => d,
            };

            // Both signs descend; take the one with more room. `partial_cmp`
            // is not needed — an infinite α on either side is unboundedness
            // and is caught before the comparison matters.
            let neg: Vec<Number> = d.iter().map(|v| -v).collect();
            let fwd = feasible_step_along(qp, &sol.x, &d, &sol.working, opts.feas_tol);
            let bwd = feasible_step_along(qp, &sol.x, &neg, &sol.working, opts.feas_tol);
            let (dir, alpha, blocker) = if bwd.0 > fwd.0 {
                (neg, bwd.0, bwd.1)
            } else {
                (d, fwd.0, fwd.1)
            };

            if !alpha.is_finite() {
                if !opts.certify_recession_ray {
                    // The caller wants a point, not a verdict (gh #423) —
                    // the same opt-out the box path honours at its own
                    // unblocked-negative-curvature exit, and it has to be
                    // honoured here for the same reason. The SQP's
                    // unbounded-model fallback sets this flag and re-solves
                    // precisely because the *unblocked* case is a statement
                    // about the linearization: the δ-shifted proximal step
                    // is a real step and certifying recession instead leaves
                    // the outer loop with none at all. Without this arm the
                    // fallback re-solve comes straight back `Unbounded`,
                    // `sol` never becomes `Optimal`, and the SQP exits
                    // `QpStepFailed` at iteration 1 — which is gh #419
                    // verbatim, reached through a door gh #423 did not
                    // close. Measured on `eigenb2` (110 free variables, 55
                    // equalities, nothing that can ever block a direction):
                    // 200 iterations at f = 1.6013 became 1 iteration at
                    // f = 24.026.
                    //
                    // The finding is still reported. It is the *action* that
                    // is declined, not the fact, and a caller that reads
                    // `stats.second_order` (`pounce-convex`'s
                    // `verify_status`) still sees the point refuted. Only
                    // the unblocked branch is gated: a blocked escape ends
                    // on a new row with a strictly lower objective and no
                    // certificate is involved, so it runs either way.
                    sol.stats.second_order = SecondOrderVerdict::NegativeCurvature;
                    return Ok(sol);
                }
                // Feasible for every step length along a direction the
                // objective curves *down* along: the QP is unbounded below,
                // and `dir` is the witness. `obj` follows the convention the
                // engine's other unbounded exits use.
                sol.obj = Number::NEG_INFINITY;
                sol.status = QpStatus::Unbounded;
                sol.stats.second_order = SecondOrderVerdict::NegativeCurvature;
                sol.unbounded_ray = Some(dir);
                return Ok(sol);
            }

            // Step to the blocker and pin it. A degenerate `α = 0` still
            // makes progress: the working set grows, so the next probe sees a
            // strictly smaller null space.
            let mut x = sol.x.clone();
            for (xi, di) in x.iter_mut().zip(dir.iter()) {
                *xi += alpha * di;
            }
            let mut working = sol.working.clone();
            match blocker {
                Some(Blocker::Bound(i, status)) => {
                    // Snap to the bound rather than trusting `α·dᵢ`, the same
                    // drift guard the box path applies to its own ratio test.
                    match status {
                        BoundStatus::AtLower => x[i] = qp.xl[i],
                        BoundStatus::AtUpper => x[i] = qp.xu[i],
                        _ => {}
                    }
                    working.bounds[i] = status;
                }
                Some(Blocker::Cons(i, status)) => working.constraints[i] = status,
                // `α` finite with no blocker is not reachable: `α` starts at
                // infinity and only a blocker lowers it.
                None => return Ok(sol),
            }

            if crate::deadline::expired() {
                // Keep the point — it is feasible and its objective is no
                // worse than the one we arrived with — but not the status.
                // Returning `Optimal` here is exactly the claim the witness
                // just refuted.
                sol.x = x;
                sol.obj = quad_objective(qp, &sol.x);
                sol.working = working;
                sol.status = crate::deadline::cut_off_status();
                sol.stats.second_order = SecondOrderVerdict::NegativeCurvature;
                return Ok(sol);
            }

            // Resume from the escaped point. `solve_scoped`, not `solve`:
            // this call must not re-enter the escape, and the deadline scope
            // is already open.
            let escaped_obj = quad_objective(qp, &x);
            let prev_obj = sol.obj;
            let escaped = (x.clone(), working.clone(), escaped_obj);
            let ws = QpWarmStart {
                x,
                lambda_g: vec![0.0; qp.m],
                lambda_x: vec![0.0; qp.n],
                working,
            };
            let stats_so_far = sol.stats.clone();
            let mut next = self.solve_scoped(qp, Some(&ws), opts)?;
            // The escape step itself is one working-set change.
            crate::deadline::charge_working_set_change();
            next.stats.n_working_set_changes += stats_so_far.n_working_set_changes + 1;
            next.stats.n_refactor += stats_so_far.n_refactor;
            next.stats.n_schur_updates += stats_so_far.n_schur_updates;
            next.stats.used_phase1 |= stats_so_far.used_phase1;
            sol = next;

            if sol.status != QpStatus::Optimal {
                // The re-solve reached a conclusion of its own — unbounded,
                // out of iterations, out of time. It is not a first-order
                // point being passed off as an optimum, so there is nothing
                // left for the second-order test to falsify.
                return Ok(sol);
            }

            // The escape must not be undone by the solve that follows it.
            //
            // The loop's termination argument is that the working set grows by
            // one per escape, so a run ends within `n + m` of them. The resume
            // is free to *drop* rows again, and on an indefinite `H` it does
            // more than that: the inner loop's steps come from the δ-shifted
            // KKT of §4.5, whose model has the saddle as its *minimum*, so the
            // re-solve walks back uphill to the very point the escape left.
            // That is the same attraction gh #848 reports from the outside
            // ("the start point is ignored entirely — all three starts land on
            // `[0, 0]`"), met here from the inside, and left alone it spins the
            // whole budget on one fixed point: measured on HS071's first step
            // QP, all 20 escapes reported an identical working set, an
            // identical direction, `alpha = 1.4935` and `obj = -1.4116e-7`,
            // having each stepped to `obj = -4.52e-2` and been walked back.
            //
            // So require strict progress, and when there is none stop at the
            // better of the two points rather than re-deriving it 19 more
            // times. The status is not `Optimal` either way — the witness
            // refuted that, and getting off the saddle is what failed here,
            // not the finding.
            if sol.obj >= prev_obj - opts.opt_tol * (1.0 + prev_obj.abs()) {
                let (x_esc, working_esc, obj_esc) = escaped;
                if obj_esc < sol.obj {
                    sol.x = x_esc;
                    sol.obj = obj_esc;
                    sol.working = working_esc;
                }
                sol.status = QpStatus::MaxIter;
                sol.stats.second_order = SecondOrderVerdict::NegativeCurvature;
                return Ok(sol);
            }
        }

        // Out of escapes with the point still un-certified. Report the budget.
        sol.status = QpStatus::MaxIter;
        sol.stats.second_order = SecondOrderVerdict::NegativeCurvature;
        Ok(sol)
    }
}

/// What stopped a step along a negative-curvature direction.
#[derive(Debug, Clone, Copy)]
enum Blocker {
    Bound(usize, BoundStatus),
    Cons(usize, ConsStatus),
}

/// The largest `α ≥ 0` keeping `x + α d` feasible, and what stops it.
///
/// `INFINITY` with `None` means nothing blocks: `d` is a recession direction
/// of the feasible set. Rows and bounds already in `working` are skipped —
/// the witness satisfies `A_W d = 0`, so they neither block nor move, and
/// including them would let floating-point residual in `A_W d` manufacture a
/// spurious zero step.
fn feasible_step_along(
    qp: &QpProblem<'_>,
    x: &[Number],
    d: &[Number],
    working: &WorkingSet,
    feas_tol: Number,
) -> (Number, Option<Blocker>) {
    let mut alpha = Number::INFINITY;
    let mut blocker = None;
    let take = |r: Number, b: Blocker, alpha: &mut Number, blocker: &mut Option<Blocker>| {
        let r = if r.is_finite() { r.max(0.0) } else { r };
        if r < *alpha {
            *alpha = r;
            *blocker = Some(b);
        }
    };

    for i in 0..qp.n {
        if working.bounds[i].is_active() {
            continue;
        }
        if d[i] < -feas_tol && qp.xl[i] > NLP_LOWER_BOUND_INF {
            let r = (x[i] - qp.xl[i]) / -d[i];
            take(
                r,
                Blocker::Bound(i, BoundStatus::AtLower),
                &mut alpha,
                &mut blocker,
            );
        }
        if d[i] > feas_tol && qp.xu[i] < NLP_UPPER_BOUND_INF {
            let r = (qp.xu[i] - x[i]) / d[i];
            take(
                r,
                Blocker::Bound(i, BoundStatus::AtUpper),
                &mut alpha,
                &mut blocker,
            );
        }
    }

    if qp.m > 0 {
        let ax = a_times_x(qp.a, x, qp.m);
        let ad = a_times_x(qp.a, d, qp.m);
        for i in 0..qp.m {
            if working.constraints[i].is_active() {
                continue;
            }
            if ad[i] < -feas_tol && qp.bl[i] > NLP_LOWER_BOUND_INF {
                let r = (ax[i] - qp.bl[i]) / -ad[i];
                let status = if qp.bl[i] == qp.bu[i] {
                    ConsStatus::Equality
                } else {
                    ConsStatus::AtLower
                };
                take(r, Blocker::Cons(i, status), &mut alpha, &mut blocker);
            }
            if ad[i] > feas_tol && qp.bu[i] < NLP_UPPER_BOUND_INF {
                let r = (qp.bu[i] - ax[i]) / ad[i];
                let status = if qp.bl[i] == qp.bu[i] {
                    ConsStatus::Equality
                } else {
                    ConsStatus::AtUpper
                };
                take(r, Blocker::Cons(i, status), &mut alpha, &mut blocker);
            }
        }
    }

    (alpha, blocker)
}

/// The soft outcome for a solve cut off by its solve-wide budget: the best
/// point we have, clamped into the box so it is at least a usable starting
/// iterate, with the status [`crate::deadline::cut_off_status`] names —
/// `QpStatus::TimeLimit` for the wall clock, `QpStatus::MaxIter` for the
/// working-set change budget.
///
/// `n_refactor`, `n_changes` and `n_schur_updates` are the work done before
/// the budget ran out, `used_phase1` whether elastic mode was running, and
/// `time` comes from the enclosing deadline scope — a solve that spent the
/// whole budget must not be recorded as having taken no time, nor as having
/// taken no iterations. `n_changes` used to be dropped here, so a solve that
/// ran 60 s of active-set iterations reported zero of them (gh#1031). The
/// Schur count and the phase-1 flag were hard-coded the same way, so a cold
/// SQP step QP that spent its whole budget in elastic mode doing Schur updates
/// was logged as "0 Schur updates, phase1=false" (gh#1061) — the one QP the
/// log exists to explain.
fn cut_off_solution(
    qp: &QpProblem,
    hint: Option<&[Number]>,
    n_refactor: u32,
    n_changes: u32,
    n_schur_updates: u32,
    used_phase1: bool,
) -> QpSolution {
    let mut x = hint.map_or_else(|| vec![0.0; qp.n], ToOwned::to_owned);
    x.resize(qp.n, 0.0);
    for (xi, (&l, &u)) in x.iter_mut().zip(qp.xl.iter().zip(qp.xu.iter())) {
        if !xi.is_finite() {
            *xi = 0.0;
        }
        *xi = xi.clamp(l, u);
    }
    QpSolution {
        obj: quad_objective(qp, &x),
        x,
        lambda_g: vec![0.0; qp.m],
        lambda_x: vec![0.0; qp.n],
        working: WorkingSet::cold(qp.n, qp.m),
        status: crate::deadline::cut_off_status(),
        stats: QpStats {
            n_working_set_changes: n_changes,
            n_refactor,
            n_schur_updates,
            used_phase1,
            time: crate::deadline::scope_elapsed(),
            ..Default::default()
        },
        unbounded_ray: None,
    }
}

/// Evaluate `½ xᵀ H x + gᵀ x`, walking the symmetric Hessian once
/// and fanning each off-diagonal entry into both halves.
/// Feasibility audit for a candidate solution `x` (M5). Checks every
/// general-constraint row — **including equality rows** (`bl == bu`) —
/// and every variable bound against `feas_tol`. Returns `true` iff `x`
/// violates none of them.
///
/// The warm-start path of [`ParametricActiveSetSolver::solve_general`]
/// trusts the caller's `(x, working)` and steps with a zero-RHS active-
/// set system, so the residuals of rows the caller marked active are
/// frozen and never re-checked; an equality row the caller left
/// `Inactive` is skipped by the ratio test (`bl == bu` ⇒ `continue`)
/// and can never enter the working set. Either way the inner loop can
/// reach a KKT-stationary point that violates a constraint and report
/// it as `Optimal`. `solve` runs this audit before trusting an
/// `Optimal` and recovers through elastic mode on failure.
/// Largest constraint / bound violation at `x` (0.0 when feasible).
///
/// What [`ParametricActiveSetSolver::hint_pin_quality`] measured about a
/// working-set hint: how big it is, and how many rows and bounds outside it the
/// pinned point violates.
#[cfg(test)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HintPinQuality {
    /// Rows plus bounds the hint marks active.
    pub(crate) active: usize,
    /// Inactive rows plus bounds the pinned point violates beyond `feas_tol`.
    pub(crate) violated: usize,
}

/// `alpha_cap`, shortened so the working set's own rows do not drift past
/// `feas_tol` along the step (gh#974).
///
/// The model cap lengthens a δ-shifted step by `α ≫ 1`, which multiplies the
/// direction's residual on the active rows along with it — measured against
/// `pin_rhs`, the right-hand side those rows were solved with (zero except in
/// the Schur loop's phase-1 pin repair). On the convex `SHARE1B` QP a 5.8e-9 direction
/// with `‖A_W p‖∞ = 4.2e-15` took `α = 6e8` and moved the active rows 2.5e-6
/// off their bounds, leaving the objective unchanged to twelve digits.
///
/// It is a cap, not a refusal, and that is load-bearing: a refusal was tried
/// and measured. Treating such a step as null stopped gh#971's model 1.2e-9 short of optimal (`α = 5195` on a pin
/// carrying 1.26e-11, the drift the pin repair exists to undo), and stopped the
/// active-set SQP on `eigena2` at 117.3 against an optimum of 82.5 with "search
/// direction becoming too small". Capped, the step still makes progress. The
/// unit step is never shortened: at `α ≤ 1` the drift is at most the solve's
/// own accuracy, which every step carries.
fn drift_step_cap(
    qp: &QpProblem,
    working: &WorkingSet,
    p: &[Number],
    ap: &[Number],
    pin_rhs: Option<&[Number]>,
    alpha_cap: Number,
    feas_tol: Number,
) -> Number {
    if !(alpha_cap > 1.0) {
        return alpha_cap;
    }
    let target = |slot: usize| pin_rhs.map_or(0.0, |r| r[slot]);
    let mut drift: Number = 0.0;
    for j in 0..qp.n {
        if working.bounds[j].is_active() {
            drift = drift.max((p[j] - target(qp.m + j)).abs());
        }
    }
    for i in 0..qp.m {
        if working.constraints[i].is_active() {
            drift = drift.max((ap[i] - target(i)).abs());
        }
    }
    if drift > 0.0 {
        alpha_cap.min((feas_tol / drift).max(1.0))
    } else {
        alpha_cap
    }
}

/// `‖p‖∞` of an active-set direction, `NaN` when any entry is not finite.
///
/// The loops compared `fold(0.0, f64::max)` with `opt_tol`, and `f64::max`
/// ignores `NaN`, so a direction that had overflowed read as `‖p‖ = 0`:
/// KKT-stationary, and the loop returned `Optimal` at a non-finite `x`
/// (gh#1295; the gh#876 reduction in this crate). That happened to the
/// active-set SQP's proximal re-solve, whose δ-shifted steps on a QP with
/// `∇²L` negative definite on the working set's null space grow
/// geometrically until they overflow; the SQP then took `p = ∞`.
fn step_inf_norm(p: &[Number]) -> Number {
    let mut m: Number = 0.0;
    for &v in p {
        if !v.is_finite() {
            return Number::NAN;
        }
        m = m.max(v.abs());
    }
    m
}

/// The `NumericalError` outcome of an active-set loop whose direction is no
/// longer finite (see [`step_inf_norm`]). No multipliers are claimed.
fn numerical_breakdown(
    qp: &QpProblem,
    x: Vec<Number>,
    working: WorkingSet,
    lambda_g: Vec<Number>,
    stats: QpStats,
) -> QpSolution {
    QpSolution {
        obj: quad_objective(qp, &x),
        lambda_x: vec![0.0; x.len()],
        x,
        lambda_g,
        working,
        status: QpStatus::NumericalError,
        stats,
        unbounded_ray: None,
    }
}

/// The step length the ratio test settled on, put back to `+∞` when the
/// model is unbounded along `p` and nothing blocks it (gh#1295).
///
/// [`drift_step_cap`] shortens a long step so the working set's rows do not
/// drift along it, and it applies that to an infinite model cap too: a
/// negative-curvature direction carrying round-off residual on its active
/// rows (`‖A_W p‖ ≈ 1e-17·‖p‖`) came back with the finite cap
/// `feas_tol / drift`. The two returns that read an infinite `α` -- the F2(b)
/// recession-ray certificate, and the δ-shifted proximal step that
/// `certify_recession_ray = false` asks for instead -- then saw neither, and
/// the loop took step after step of up to 2.7e8 along a direction the model
/// falls along forever, to `MaxIter` at `‖x‖ ≈ 1e11`. That was a 4-variable,
/// 2-row SQP step QP whose `∇²L` is negative definite, in 12 of 60 instances
/// of the issue's family.
///
/// The drift cap is about how far a *finite* step may run, which is still
/// what it governs whenever a candidate blocks.
fn unblocked_unbounded_step(
    candidates: &[(BlockerTarget, Number, Number)],
    model_cap: Number,
    alpha: Number,
) -> Number {
    if candidates.is_empty() && model_cap == Number::INFINITY {
        Number::INFINITY
    } else {
        alpha
    }
}

/// `H = I` and `g = −x`: the objective of `min ½‖y − x‖²`, for projecting `x`
/// onto a working set through the ordinary pinned-KKT machinery.
fn projection_objective(x: &[Number]) -> (SymTMatrix, Vec<Number>) {
    let n = x.len();
    let idx: Vec<Index> = (1..=n as Index).collect();
    let mut h_id = SymTMatrix::new(SymTMatrixSpace::new(n as Index, idx.clone(), idx));
    h_id.set_values(&vec![1.0; n]);
    (h_id, x.iter().map(|v| -v).collect())
}

/// The KKT residual of `sol` as far as its working set decides it: the
/// stationarity residual `‖Hx + g + Aᵀλ_g − λ_x‖∞`, and the largest `|λ r|`
/// over active rows and bounds off their targets by `r` — the complementarity
/// term `pounce-convex` measures. Only for ranking two optima of one problem
/// (see [`ParametricActiveSetSolver::solve_general_schur`]).
fn active_kkt_residual(qp: &QpProblem, sol: &QpSolution) -> Number {
    let x = &sol.x;
    let mut r = h_times_x(qp.h, x);
    for (ri, (&gi, &lx)) in r.iter_mut().zip(qp.g.iter().zip(&sol.lambda_x)) {
        *ri += gi - lx;
    }
    let irows = qp.a.irows();
    let jcols = qp.a.jcols();
    for (k, &v) in qp.a.values().iter().enumerate() {
        let i = (irows[k] - 1) as usize;
        let j = (jcols[k] - 1) as usize;
        r[j] += v * sol.lambda_g[i];
    }
    let mut worst = r.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let ax = a_times_x(qp.a, x, qp.m);
    for i in 0..qp.m {
        let target = match sol.working.constraints[i] {
            ConsStatus::AtLower | ConsStatus::Equality => qp.bl[i],
            ConsStatus::AtUpper => qp.bu[i],
            ConsStatus::Inactive => continue,
        };
        worst = worst.max((sol.lambda_g[i] * (ax[i] - target)).abs());
    }
    for j in 0..qp.n {
        let target = match sol.working.bounds[j] {
            BoundStatus::AtLower | BoundStatus::Fixed => qp.xl[j],
            BoundStatus::AtUpper => qp.xu[j],
            BoundStatus::Inactive => continue,
        };
        worst = worst.max((sol.lambda_x[j] * (x[j] - target)).abs());
    }
    worst
}

/// [`point_is_feasible`] with each row's tolerance scaled by the size of the
/// terms that meet in it — `feas_tol · max(1, |bound|, Σ|aᵢⱼ xⱼ|)` — and each
/// bound's by `max(1, |bound|)`. The same measure
/// `PrunedEqualities::dropped_rows_hold` applies to the rows it drops, and for
/// the same reason: a row satisfied only through cancellation carries the
/// round-off of its largest term.
fn point_is_feasible_scaled(qp: &QpProblem, x: &[Number], feas_tol: Number) -> bool {
    let ax = a_times_x(qp.a, x, qp.m);
    let mag = row_term_magnitudes(qp, x);
    for i in 0..qp.m {
        if qp.bl[i] > NLP_LOWER_BOUND_INF && qp.bl[i] - ax[i] > row_tol(feas_tol, qp.bl[i], mag[i])
        {
            return false;
        }
        if qp.bu[i] < NLP_UPPER_BOUND_INF && ax[i] - qp.bu[i] > row_tol(feas_tol, qp.bu[i], mag[i])
        {
            return false;
        }
    }
    for (i, &xi) in x.iter().enumerate() {
        if qp.xl[i] > NLP_LOWER_BOUND_INF && qp.xl[i] - xi > bound_tol(feas_tol, qp.xl[i]) {
            return false;
        }
        if qp.xu[i] < NLP_UPPER_BOUND_INF && xi - qp.xu[i] > bound_tol(feas_tol, qp.xu[i]) {
            return false;
        }
    }
    true
}

/// `Σⱼ |aᵢⱼ xⱼ|` for every row: the size of the terms that meet in row `i`,
/// and so the scale of the round-off its residual carries.
fn row_term_magnitudes(qp: &QpProblem, x: &[Number]) -> Vec<Number> {
    let mut mag = vec![0.0; qp.m];
    let (ir, jc, av) = (qp.a.irows(), qp.a.jcols(), qp.a.values());
    for k in 0..ir.len() {
        mag[(ir[k] - 1) as usize] += (av[k] * x[(jc[k] - 1) as usize]).abs();
    }
    mag
}

/// [`point_is_feasible_scaled`]'s tolerance on a row with side `bound` and
/// term magnitude `mag` (see [`row_term_magnitudes`]).
fn row_tol(feas_tol: Number, bound: Number, mag: Number) -> Number {
    feas_tol * 1.0_f64.max(bound.abs()).max(mag)
}

/// [`point_is_feasible_scaled`]'s tolerance on a variable bound.
fn bound_tol(feas_tol: Number, bound: Number) -> Number {
    feas_tol * 1.0_f64.max(bound.abs())
}

/// The magnitude behind [`point_is_feasible`]'s boolean, needed so a recovery
/// path can tell whether the point it is about to substitute is actually an
/// improvement on the one it is discarding.
pub(crate) fn max_violation(qp: &QpProblem, x: &[Number]) -> Number {
    let ax = a_times_x(qp.a, x, qp.m);
    let mut worst: Number = 0.0;
    for i in 0..qp.m {
        if qp.bl[i] > NLP_LOWER_BOUND_INF {
            worst = worst.max(qp.bl[i] - ax[i]);
        }
        if qp.bu[i] < NLP_UPPER_BOUND_INF {
            worst = worst.max(ax[i] - qp.bu[i]);
        }
    }
    for (i, &xi) in x.iter().enumerate() {
        if qp.xl[i] > NLP_LOWER_BOUND_INF {
            worst = worst.max(qp.xl[i] - xi);
        }
        if qp.xu[i] < NLP_UPPER_BOUND_INF {
            worst = worst.max(xi - qp.xu[i]);
        }
    }
    worst.max(0.0)
}

/// Rows and bounds that `x` violates by more than `feas_tol`, each paired with
/// the working-set status that pins it back onto the side it overshot.
/// Companion to [`ParametricActiveSetSolver::repair_pinned_hint`].
///
/// Returns `None` when a row or bound the working set already marks *active*
/// is violated. A pinned row is satisfied by construction, so that means the
/// pin did not take (an inconsistent or numerically hopeless hint) — and since
/// the repair only ever *adds* pins, re-pinning such a row cannot fix it.
#[allow(clippy::type_complexity)]
fn violated_inactive(
    qp: &QpProblem,
    x: &[Number],
    working: &WorkingSet,
    feas_tol: Number,
) -> Option<(Vec<(usize, ConsStatus)>, Vec<(usize, BoundStatus)>)> {
    // Row-scaled, as `point_is_feasible_scaled` — the gate the repair loop
    // calling this ends on — is (gh#1219 §3.3). Against the absolute
    // `feas_tol`, an *active* row whose pinned residual is only the round-off
    // of its large terms read as violated and the repair gave up (`None`), and
    // an inactive one at the same round-off was pinned for nothing.
    let ax = a_times_x(qp.a, x, qp.m);
    let mag = row_term_magnitudes(qp, x);
    let mut cons = Vec::new();
    for i in 0..qp.m {
        let below = qp.bl[i] > NLP_LOWER_BOUND_INF
            && qp.bl[i] - ax[i] > row_tol(feas_tol, qp.bl[i], mag[i]);
        let above = qp.bu[i] < NLP_UPPER_BOUND_INF
            && ax[i] - qp.bu[i] > row_tol(feas_tol, qp.bu[i], mag[i]);
        if !below && !above {
            continue;
        }
        if working.constraints[i].is_active() {
            return None;
        }
        cons.push((
            i,
            if qp.bl[i] == qp.bu[i] {
                ConsStatus::Equality
            } else if below {
                ConsStatus::AtLower
            } else {
                ConsStatus::AtUpper
            },
        ));
    }

    let mut bounds = Vec::new();
    for (i, &xi) in x.iter().enumerate() {
        let below = qp.xl[i] > NLP_LOWER_BOUND_INF && qp.xl[i] - xi > bound_tol(feas_tol, qp.xl[i]);
        let above = qp.xu[i] < NLP_UPPER_BOUND_INF && xi - qp.xu[i] > bound_tol(feas_tol, qp.xu[i]);
        if !below && !above {
            continue;
        }
        if working.bounds[i].is_active() {
            return None;
        }
        bounds.push((
            i,
            if qp.xl[i] == qp.xu[i] {
                BoundStatus::Fixed
            } else if below {
                BoundStatus::AtLower
            } else {
                BoundStatus::AtUpper
            },
        ));
    }

    Some((cons, bounds))
}

#[cfg(test)]
fn point_is_feasible(qp: &QpProblem, x: &[Number], feas_tol: Number) -> bool {
    let ax = a_times_x(qp.a, x, qp.m);
    for i in 0..qp.m {
        if qp.bl[i] > NLP_LOWER_BOUND_INF && ax[i] < qp.bl[i] - feas_tol {
            return false;
        }
        if qp.bu[i] < NLP_UPPER_BOUND_INF && ax[i] > qp.bu[i] + feas_tol {
            return false;
        }
    }
    for (i, &xi) in x.iter().enumerate() {
        if qp.xl[i] > NLP_LOWER_BOUND_INF && xi < qp.xl[i] - feas_tol {
            return false;
        }
        if qp.xu[i] < NLP_UPPER_BOUND_INF && xi > qp.xu[i] + feas_tol {
            return false;
        }
    }
    true
}

/// Two intrinsic clauses of a certified-recession-ray test for QP
/// unboundedness. A QP `min ½xᵀHx + gᵀx s.t. Ax = b` is unbounded
/// below iff there is a direction `d` with `Hd = 0` (zero curvature —
/// for PSD `H` equivalent to `dᵀHd = 0`), `Ad = 0` (stays feasible),
/// and `gᵀd < 0` (descent). This helper checks the two clauses that
/// depend only on `(H, g)` and the current iterate `x_cand`:
///   (i)  zero curvature  `‖Hd‖∞ ≈ 0` relative to `‖H‖`  (H ≡ 0 ⇒ flat),
///   (ii) strict descent of the *local* gradient `(H·x_cand + g)ᵀd < 0`.
///
/// **Feasibility of the ray is the caller's responsibility** — the
/// call sites certify it by different (both locally valid) arguments:
/// the equality-only solve maintains `Ax = b` so `A(x/‖x‖) = b/‖x‖ → 0`
/// as the iterate blows up; the active-set loop reaches its check only
/// when the ratio test finds NO inactive row blocking along `dir` (and
/// `dir` already lies in the active constraints' null space).
///
/// `dir` need not be normalized — the test is scale-invariant.
///
/// The curvature clause is deliberately near-exact (`1e-10·‖H‖`): a
/// false `Unbounded` is the dangerous direction. For PSD `H`, any
/// measurable curvature along `d` means a *finite* minimizer in that
/// direction at `‖∇q‖/λ`, however large — an earlier `dᵀHd ≤ 1e-3·‖H‖`
/// version certified `Unbounded` on bounded QPs whose softest mode sat
/// 3+ orders below the stiffest entry (e.g. `H = diag(1, 1e-4, 0)`,
/// `g = (0, -1, 0)`, true minimum −5000 at `x₂ = 10⁴`). Curvature below
/// `1e-10·‖H‖` is beneath any meaningful precision of the problem data
/// and is treated as structurally zero. Soft-but-real modes therefore
/// fall on the conservative side (reported bounded), never falsely
/// unbounded.
///
/// The descent clause uses the local gradient `H·x_cand + g`, not the
/// origin gradient `g`: with `Hd ≈ 0` enforced only to tolerance, the
/// two can disagree at a large iterate (the earlier `gᵀd` version read
/// "descent" while sitting essentially at the minimizer). For a genuine
/// recession ray they coincide (`xᵀ(Hd) ≈ 0`).
fn ray_is_unbounded_descent(
    h: &pounce_linalg::triplet::SymTMatrix,
    g: &[Number],
    x_cand: &[Number],
    dir: &[Number],
) -> bool {
    let norm = dir.iter().map(|v| v * v).sum::<Number>().sqrt();
    if norm == 0.0 {
        return false;
    }
    let inv = 1.0 / norm;

    // ‖Hd‖∞, H·x_cand, and ‖H‖ (max |stored entry|), using the symmetric
    // triplet convention (off-diagonal pairs stored once ⇒ scatter both
    // (i,j) and (j,i)).
    let n = dir.len();
    let mut hd = vec![0.0; n];
    let mut hx = vec![0.0; n];
    let mut h_scale: Number = 0.0;
    let irows = h.irows();
    let jcols = h.jcols();
    let vals = h.values();
    for k in 0..irows.len() {
        let i = (irows[k] - 1) as usize;
        let j = (jcols[k] - 1) as usize;
        let v = vals[k];
        h_scale = h_scale.max(v.abs());
        hd[i] += v * dir[j] * inv;
        hx[i] += v * x_cand[j];
        if i != j {
            hd[j] += v * dir[i] * inv;
            hx[j] += v * x_cand[i];
        }
    }
    let hd_inf = hd.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
    let zero_curvature = if h_scale > 0.0 {
        hd_inf <= 1e-10 * h_scale
    } else {
        true // H ≡ 0: every direction is a zero-curvature ray.
    };

    // Local directional derivative (H·x_cand + g)ᵀd vs ‖g‖₂ — strict
    // (numerically meaningful) descent.
    let slope: Number = g
        .iter()
        .zip(hx.iter())
        .zip(dir.iter())
        .map(|((&gi, &hxi), &di)| (gi + hxi) * di * inv)
        .sum();
    let g_norm = g.iter().map(|v| v * v).sum::<Number>().sqrt();
    let descent = slope < -1e-6 * g_norm.max(1.0);

    zero_curvature && descent
}

/// Step-length cap for the current search direction `p`: the exact
/// minimizer of the QP model along `p`, floored at the unit step.
///
/// With an **unshifted** active-set KKT the unit step already *is* that
/// minimizer. Writing `r = Hx + g`, the system solved is
/// `H p + A_Wᵀ λ = −r` with `A_W p = 0`, so `pᵀr = −pᵀHp` and
///
/// ```text
///     α* = −pᵀr / pᵀHp = 1.
/// ```
///
/// §4.5 inertia control breaks the identity: on an indefinite reduced
/// Hessian it factors `H + δI` instead, giving `pᵀr = −(pᵀHp + δ‖p‖²)`
/// and
///
/// ```text
///     α* = −pᵀr / pᵀHp = 1 + δ‖p‖² / pᵀHp    (> 1)
///     α* = +∞                                (pᵀHp ≤ 0)
/// ```
///
/// so the model asks for a step `1 + δ‖p‖²/pᵀHp` times longer than the
/// one the loop used to take, and asks for an unbounded one whenever the
/// true curvature along `p` is non-positive.
///
/// Taking the unit step anyway is gh #416: with `W` unchanged the inner
/// loop degenerates into proximal-point iteration with parameter δ —
/// `x ← argmin q(y) + ½δ‖y − x‖²` — whose contraction factor is
/// `δ/(λ + δ)` per eigenvalue λ of `H`. Since δ must exceed `|λ_min|` to
/// make the shifted system PD, and it is reached by multiplying by
/// `inertia_shift_factor` (100 by default), δ typically *dominates* the
/// spectrum: the reported Rosenbrock QP has `λ_min = −1.4` and δ = 100,
/// putting every factor within 3 % of 1. The result is a sequence of
/// ~1e-3-long "full steps" that never reach a bound, so 200 iterations
/// pass with zero working-set changes and the QP exits `MaxIter` — the
/// dimension-independent 200-iteration burn in the issue. With the cap
/// the negative-curvature direction runs to its blocking bound instead,
/// which is what an active-set method is supposed to do with it
/// (Nocedal-Wright §16.5).
///
/// `hx` must be `H·x` at the current iterate, `p` the direction just solved
/// for, and `slope` and `kind` what [`judge_step`] found: `FlatDescent` is
/// descent here too. `no_newton_step` says that a shift or a bad
/// factor produced the step. Any other gets 1.0 without a look at the data.
fn model_step_cap(
    h: &pounce_linalg::triplet::SymTMatrix,
    g: &[Number],
    hx: &[Number],
    p: &[Number],
    slope: Number,
    no_newton_step: bool,
    kind: StepKind,
    bounds: &[BoundStatus],
) -> Number {
    if !no_newton_step {
        return 1.0;
    }

    let mut hp = vec![0.0; p.len()];
    let mut h_scale: Number = 0.0;
    let irows = h.irows();
    let jcols = h.jcols();
    let vals = h.values();
    for k in 0..irows.len() {
        let i = (irows[k] - 1) as usize;
        let j = (jcols[k] - 1) as usize;
        let v = vals[k];
        h_scale = h_scale.max(v.abs());
        hp[i] += v * p[j];
        if i != j {
            hp[j] += v * p[i];
        }
    }

    let curv: Number = p.iter().zip(hp.iter()).map(|(pi, hpi)| pi * hpi).sum();

    // Relative floor on the curvature. `pᵀHp` below the round-off level
    // of its own accumulation is zero, not a tiny positive number —
    // dividing by it would manufacture an α* of 1e16 and hurl the
    // iterate out of the box. Below the floor the model is (at best)
    // linear along `p`, so the step is bounded only by the ratio test.
    let p_sq: Number = p.iter().map(|v| v * v).sum();
    if curv > 1e-12 * h_scale * p_sq {
        (-slope / curv).max(1.0)
    } else if slope < -FLAT_SLOPE * slope_scale(p_sq, hx, g, bounds)
        || (kind == StepKind::FlatDescent && slope < 0.0)
    {
        // A successful shifted factorization has `pᵀ(H + δI)p > 0`, hence
        // `pᵀr = −(pᵀHp + δ‖p‖²) < 0`: descent is structural here, and the
        // test only guards against a direction corrupted by round-off.
        //
        // RELATIVE, not `slope < 0.0` (gh#948). `slope` is an accumulated
        // inner product `pᵀr`, so on a direction along which the model is
        // FLAT — the exact slope is zero — what comes back is round-off of
        // order `eps·‖p‖·‖r‖`, with a sign that is a coin flip. A bare sign
        // test reads half of those as descent and returns `+∞`, and an
        // infinite cap is what the active-set loop's recession-ray branch
        // takes as proof of unboundedness *without* consulting
        // `ray_is_unbounded_descent`, whose own descent clause is
        // scale-relative and would have rejected it. The result was a false
        // `Unbounded`, and since every `Unbounded` return carries zero
        // multipliers by construction, the convex driver then re-derived a
        // KKT error of `‖c‖` and reported `NumericalFailure` on a QP whose
        // primal point was optimal to machine precision.
        //
        // A flat direction is exactly what a NON-UNIQUE optimum looks like:
        // an LP whose cost is parallel to a constraint normal (the optimal
        // set is an edge), or a QP with rank-deficient `P` (flat along
        // `null(P)`). gh#948 measured 51 of 100 such constructions failing,
        // 0 of 100 once a `1e-8` perturbation made the optimum unique, and
        // integer data — where the tie is exact and the round-off is
        // identically zero — never failing at all. That last one is the
        // signature of a round-off sign test and is why this is relative.
        //
        // The floor mirrors the curvature floor directly above it, in
        // constant and in argument: below the round-off level of its own
        // accumulation the quantity is zero, not small. Genuine descent is
        // orders above it, so a real recession ray is unaffected — and the
        // conservative direction is the right one here, since a false
        // `Unbounded` is a wrong verdict about the user's model while a
        // missed one is a budget exit.
        Number::INFINITY
    } else {
        1.0
    }
}

/// What a computed step is, judged from the KKT system it solves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StepKind {
    /// A descent direction.
    Descent,
    /// Descent too, by a gradient the multipliers do not balance, but at a
    /// slope no larger than round-off.
    FlatDescent,
    /// Round-off: the point is stationary for this working set.
    RoundOff,
    /// No solution of the system a correct factor gives: the active rows are
    /// dependent, or the Hessian is singular on their null space and no shift
    /// said so.
    BadFactor,
}

/// Drop the inequality rows and bounds that `x` is not on, and count them.
///
/// Dependent rows can contradict each other, and a projection onto all of them
/// then misses some. Left in the set, a bound at 1 kept its multiplier at
/// `x = 0`, and that was reported as `Optimal`.
fn release_missed_slots(
    qp: &QpProblem,
    x: &[Number],
    working: &mut WorkingSet,
    feas_tol: Number,
) -> u32 {
    let misses = |v: Number, at: Number| {
        (v - at).abs() > feas_tol.max(Number::EPSILON.sqrt() * (1.0 + at.abs()))
    };
    let mut released = 0;
    for j in 0..qp.n {
        let off = match working.bounds[j] {
            BoundStatus::AtLower => misses(x[j], qp.xl[j]),
            BoundStatus::AtUpper => misses(x[j], qp.xu[j]),
            BoundStatus::Fixed | BoundStatus::Inactive => false,
        };
        if off {
            working.bounds[j] = BoundStatus::Inactive;
            released += 1;
        }
    }
    let ax = a_times_x(qp.a, x, qp.m);
    for i in 0..qp.m {
        let off = match working.constraints[i] {
            ConsStatus::AtLower => misses(ax[i], qp.bl[i]),
            ConsStatus::AtUpper => misses(ax[i], qp.bu[i]),
            ConsStatus::Equality | ConsStatus::Inactive => false,
        };
        if off {
            working.constraints[i] = ConsStatus::Inactive;
            released += 1;
        }
    }
    released
}

/// Whether `p` moves along every active row and bound, to well past the
/// accuracy of a solve. With `n` of them active, such a `p ≠ 0` is a proof that
/// they are dependent, and no round-off: that would show in the rows as much
/// as in `p`.
fn is_null_vector(qp: &QpProblem, working: &WorkingSet, p: &[Number], ap: &[Number]) -> bool {
    const REL: Number = 1e-8;
    let p_inf = step_inf_norm(p);
    // `|A||p|`: what each row's rate `a·p` cancels from.
    let mut scales = vec![0.0; qp.m];
    let (ir, jc, av) = (qp.a.irows(), qp.a.jcols(), qp.a.values());
    for k in 0..av.len() {
        scales[(ir[k] - 1) as usize] += (av[k] * p[(jc[k] - 1) as usize]).abs();
    }
    p_inf > 0.0
        && (0..qp.n).all(|j| !working.bounds[j].is_active() || p[j].abs() <= REL * p_inf)
        && (0..qp.m).all(|i| !working.constraints[i].is_active() || ap[i].abs() <= REL * scales[i])
}

/// Whether the shift `delta` may have made of `p` a recession ray and a Newton
/// step in one, as [`recession_ray`] can tell apart: the model is flat along
/// `p`, and nothing blocks it but for round-off.
fn may_contain_a_ray(
    p: &[Number],
    delta: Number,
    hx: &[Number],
    g: &[Number],
    candidates: &[(BlockerTarget, Number, Number)],
) -> bool {
    let p_inf = step_inf_norm(p);
    delta > 0.0
        && shift_hides_gradient(p_inf, delta, hx, g)
        && candidates.iter().all(|c| c.2 <= 1e-6 * p_inf)
}

/// `[δp; 0]`: solved for on the factor that gave `p`, it gives `p` without what
/// has curvature.
///
/// `p` is `gradient / δ` where the model is flat and an ordinary step where it
/// is not. A solve more multiplies the latter by `δ / (curvature + δ)`. Left
/// in, it was `1e-8` of `p` and enough to "leave" a row or a bound, and an
/// unbounded QP took steps of `1e8` until `max_iter`.
fn ray_refinement_rhs(p: &[Number], delta: Number, skip: Option<(usize, usize)>) -> Vec<Number> {
    let shifted = |i: &usize| !skip.is_some_and(|(s, e)| (s..e).contains(i));
    (0..p.len())
        .map(|i| if shifted(&i) { delta * p[i] } else { 0.0 })
        .collect()
}

/// Whether the ray `p` stays on every active row and bound.
///
/// Unlike in [`is_null_vector`], the scale is that of the whole ray: a row whose
/// own variables all stand still but for round-off is kept.
fn ray_keeps_active_rows(
    qp: &QpProblem,
    working: &WorkingSet,
    p: &[Number],
    ap: &[Number],
) -> bool {
    meets_active_rows(qp, working, p, ap, None, 1e-8)
}

/// Whether `p` moves every active row and bound by its `target`, rows then
/// bounds (by nothing without one), to `rel` of the length of `p`.
fn meets_active_rows(
    qp: &QpProblem,
    working: &WorkingSet,
    p: &[Number],
    ap: &[Number],
    target: Option<&[Number]>,
    rel: Number,
) -> bool {
    let tol = rel * step_inf_norm(p);
    let miss = |v: Number, slot: usize| (v - target.map_or(0.0, |t| t[slot])).abs();
    let mut largest = vec![0.0_f64; qp.m];
    for (&i, a) in qp.a.irows().iter().zip(qp.a.values()) {
        let row = &mut largest[(i - 1) as usize];
        *row = row.max(a.abs());
    }
    (0..qp.n).all(|j| !working.bounds[j].is_active() || miss(p[j], qp.m + j) <= tol)
        && (0..qp.m)
            .all(|i| !working.constraints[i].is_active() || miss(ap[i], i) <= tol * largest[i])
}

/// `d` at length 1 if the QP is unbounded along it from `x`.
fn recession_ray(
    qp: &QpProblem,
    working: &WorkingSet,
    x: &[Number],
    ax: &[Number],
    d: &[Number],
    tabu: Tabu,
    feas_tol: Number,
) -> Option<Vec<Number>> {
    let len = step_inf_norm(d);
    let round_off = ray_rate_tol(d, feas_tol);
    let moves = |v: Number| v.abs() > round_off;
    // Descent is judged against the costs of what moves: next to the elastic
    // phases' penalties of 1e6 and more, on slacks that stand still, a slope of
    // 1 passed for flat.
    let g: Vec<Number> = d
        .iter()
        .zip(qp.g)
        .map(|(&v, &g)| if moves(v) { g } else { 0.0 })
        .collect();
    let d: Vec<Number> = d
        .iter()
        .map(|&v| if moves(v) { v / len } else { 0.0 })
        .collect();
    let ad = a_times_x(qp.a, &d, qp.m);
    let tabu = Tabu { p_inf: 1.0, ..tabu };
    (ray_is_unbounded_descent(qp.h, &g, x, &d)
        && ray_keeps_active_rows(qp, working, &d, &ad)
        && direction_scaled_blockers(qp, working, x, ax, &d, &ad, Some(tabu), feas_tol).is_empty())
    .then_some(d)
}

/// Whether a step within `opt_tol` is that short only because of the shift.
///
/// A shifted step is about `(reduced gradient) / δ`. At `δ = 1e12`, which only
/// dependent rows ask for, a reduced gradient of 3 gave `‖p‖ = 3e-12`, and the
/// drop test read multipliers that belonged to no stationary point.
fn shift_hides_gradient(p_inf: Number, delta: Number, hx: &[Number], g: &[Number]) -> bool {
    let r_inf = hx
        .iter()
        .zip(g)
        .fold(0.0_f64, |a, (h, g)| a.max((h + g).abs()));
    p_inf * delta > Number::EPSILON.sqrt() * (1.0 + r_inf)
}

/// Whether a step [`judge_step`] called round-off would still make the optimum
/// more accurate: the Hessian, not the shift, sets its length, and it keeps the
/// active rows.
///
/// Taken once, as the last step of a pass. Left out, a step of `9e-8` at
/// curvature 10 was the dual residual that made the caller of a finished solve
/// start over.
fn newton_step_is_left(qp: &QpProblem, working: &WorkingSet, p: &[Number], delta: Number) -> bool {
    let hp = h_times_x(qp.h, p);
    let curvature: Number = p.iter().zip(&hp).map(|(p, h)| p * h).sum();
    let p_sq: Number = p.iter().map(|v| v * v).sum();
    curvature > delta * p_sq && ray_keeps_active_rows(qp, working, p, &a_times_x(qp.a, p, qp.m))
}

/// The cosine between a shifted step and the gradient below which the model is
/// flat along the step. [`judge_step`] and [`model_step_cap`] have to share it:
/// a step that is descent for the one and flat for the other is taken at unit
/// length, `1e-4` at a time, until `max_iter`. An LP whose cost was parallel to
/// its one row but for `1e-12` did that.
const FLAT_SLOPE: Number = 1e-12;

/// Judge the step `p`, and give the objective's slope along it.
///
/// `‖p‖∞ ≤ opt_tol` alone cannot say that a point is stationary. A shifted
/// step is about `(reduced gradient) / δ`, so at `δ = 1e-8` a reduced gradient
/// of `1e-17` still gives `‖p‖ = 1e-9`, and the loop took that same step until
/// `max_iter`. At a vertex, where the active rows leave nothing free, `p` is
/// zero in exact arithmetic and round-off in fact; with the elastic phase's
/// `1e6` multipliers it was `8e-9`, and "blocked" on rows the vertex already
/// implies, which entered and left the working set for the rest of the budget.
///
/// `lambda` is the multipliers solved for along with `p`, rows then bounds;
/// entries of inactive ones are ignored. They correct the slope: `p` misses
/// the active rows by round-off, which `λ = 1e6` makes larger than the slope
/// itself.
///
/// A flat step is round-off only if the multipliers balance the gradient, which
/// the `Optimal` exit asks too. The elastic phase's costs of `1e6`, on slacks
/// that stand still, made a slope of `6e-6` look flat. The exit then refused the
/// point, a prune let a row go that the next step took back, and a pass ended in
/// `MaxIter` at its optimum (NETLIB AGG with a quadratic cost).
#[allow(clippy::too_many_arguments)]
fn judge_step(
    qp: &QpProblem,
    working: &WorkingSet,
    hx: &[Number],
    p: &[Number],
    lambda: &[Number],
    delta: Number,
    stabilized: Option<(usize, usize)>,
    opt_tol: Number,
) -> (StepKind, Number) {
    let (rows, bounds) = lambda.split_at(qp.m);
    let mut slope = CompensatedSum::default();
    let (mut p_sq, mut shifted) = (0.0, 0.0);
    for j in 0..qp.n {
        let r = hx[j] + qp.g[j];
        slope.add_product(p[j], r);
        if working.bounds[j].is_active() {
            slope.add_product(p[j], bounds[j]);
        }
        p_sq += p[j] * p[j];
        // The shift skips a stabilized subproblem's residual columns (gh#1344).
        if !stabilized.is_some_and(|(s, e)| (s..e).contains(&j)) {
            shifted += delta * p[j] * p[j];
        }
    }
    let ap = a_times_x(qp.a, p, qp.m);
    for i in (0..qp.m).filter(|&i| working.constraints[i].is_active()) {
        slope.add_product(rows[i], ap[i]);
    }
    // `pᵀ(H + δI)p`, positive for any step off a factor of the right inertia.
    let (mut curvature, mut terms) = (CompensatedSum::default(), shifted);
    curvature.add(shifted);
    let (ir, jc, hv) = (qp.h.irows(), qp.h.jcols(), qp.h.values());
    for k in 0..hv.len() {
        let twice = if ir[k] == jc[k] { 1.0 } else { 2.0 };
        let t = twice * hv[k] * p[(ir[k] - 1) as usize] * p[(jc[k] - 1) as usize];
        curvature.add(t);
        terms += t.abs();
    }

    let round_off = 64.0 * Number::EPSILON;
    let slope = slope.value();
    // What round-off in the multipliers leaves of a gradient they balance.
    let multiplier_terms = || {
        let mut terms = vec![0.0_f64; qp.n];
        let (ir, jc, av) = (qp.a.irows(), qp.a.jcols(), qp.a.values());
        for k in 0..av.len() {
            let (i, j) = ((ir[k] - 1) as usize, (jc[k] - 1) as usize);
            if working.constraints[i].is_active() && !working.bounds[j].is_active() {
                terms[j] += (av[k] * rows[i]).abs();
            }
        }
        terms.iter().map(|t| t * t).sum::<Number>()
    };
    let flat = delta > 0.0
        && (slope.abs() <= FLAT_SLOPE * slope_scale(p_sq, hx, qp.g, &working.bounds)
            || slope.abs() <= round_off * (p_sq * multiplier_terms()).sqrt());
    let balanced = || {
        let active = |on: bool, l: Number| if on { l } else { 0.0 };
        let lambda_g: Vec<Number> = (0..qp.m)
            .map(|i| active(working.constraints[i].is_active(), rows[i]))
            .collect();
        let lambda_x: Vec<Number> = (0..qp.n)
            .map(|j| active(working.bounds[j].is_active(), -bounds[j]))
            .collect();
        !gradient_is_unbalanced(qp, hx, &lambda_g, &lambda_x, opt_tol)
    };
    let kind = if flat && balanced() {
        StepKind::RoundOff
    } else if active_slot_count(working) >= qp.n {
        if delta > 0.0 || is_null_vector(qp, working, p, &ap) {
            StepKind::BadFactor
        } else {
            StepKind::RoundOff
        }
    } else if curvature.value() <= round_off * terms
        || (delta == 0.0 && curvature.value() < -0.5 * slope)
    {
        // Along an unshifted step the two are equal and opposite. They are not
        // when a pivot that is zero came out as round-off of the right sign:
        // the "Newton step" was then 1e18 along a ray, and an unbounded QP
        // `Optimal` at its end.
        StepKind::BadFactor
    } else if flat {
        StepKind::FlatDescent
    } else {
        StepKind::Descent
    };
    (kind, slope)
}

/// Round-off scale of the `pᵀ(Hx + g)` accumulation in [`model_step_cap`]:
/// `‖p‖·‖Hx + g‖`, the Cauchy-Schwarz bound on the inner product itself.
///
/// Returning the bound rather than the accumulated `Σ|pᵢrᵢ|` keeps the test a
/// pure cosine threshold, `slope/(‖p‖‖r‖) < -FLAT_SLOPE`, so it is invariant to
/// how `p` is scaled, which the shifted solve does not control.
///
/// `Hx + g` is that of the variables off their bounds. One held at a bound does
/// not move, and next to the elastic phases' costs of 1e6 on such slacks a step
/// of 8 at a slope of 7e-7 passed for flat: the pass ended there, at a dual
/// residual of 8e-8, and its caller started over (Maros-Meszaros `QETAMACR`).
fn slope_scale(p_sq: Number, hx: &[Number], g: &[Number], bounds: &[BoundStatus]) -> Number {
    let r_sq: Number = hx
        .iter()
        .zip(g.iter())
        .zip(bounds)
        .filter(|(_, b)| !b.is_active())
        .map(|((&hxi, &gi), _)| {
            let r = hxi + gi;
            r * r
        })
        .sum();
    (p_sq * r_sq).sqrt()
}

pub(crate) fn quad_objective(qp: &QpProblem, x: &[Number]) -> Number {
    let mut quad = 0.0;
    let irows = qp.h.irows();
    let jcols = qp.h.jcols();
    let vals = qp.h.values();
    for k in 0..irows.len() {
        let i = (irows[k] - 1) as usize;
        let j = (jcols[k] - 1) as usize;
        let v = vals[k];
        if i == j {
            quad += 0.5 * v * x[i] * x[i];
        } else {
            quad += v * x[i] * x[j]; // each off-diag pair contributes once
        }
    }
    let lin: Number = qp.g.iter().zip(x.iter()).map(|(&gi, &xi)| gi * xi).sum();
    quad + lin
}

#[cfg(test)]
mod select_blocker_tests {
    //! Unit tests for the GMSW EXPAND ratio test in `select_blocker`.
    //! These live inside `solver` (not `crate::tests`) so they can reach
    //! the private `select_blocker`/`BlockerTarget` items.
    use super::{BlockerTarget, select_blocker};
    use crate::options::{AntiCyclingChoice, QpOptions};
    use crate::working_set::BoundStatus;

    fn expand_opts(feas_tol: f64) -> QpOptions {
        QpOptions {
            feas_tol,
            anti_cycling: AntiCyclingChoice::Expand,
            ..QpOptions::default()
        }
    }

    /// Regression for H6: the EXPAND branch panicked (`best.expect`)
    /// when every candidate's τ-relaxed ratio `r + τ/|a·p|` exceeded
    /// the artificial `α_min_relaxed = 1.0` initialization cap by more
    /// than `tol`. Reachable with a *single* candidate that has a true
    /// blocking ratio `r < 1` but a tiny `|a·p| ≈ feas_tol`, so
    /// `τ/|a·p|` inflates `r_relaxed` far above `1`. Pre-fix this hits
    /// `best = None → panic`; post-fix it falls back to the strict
    /// minimum-ratio blocker and steps exactly `α_min = r`.
    #[test]
    fn expand_tau_inflation_falls_back_to_strict_min_no_panic() {
        let opts = expand_opts(1e-6);
        // expand_tol (τ) = 1e-3, ap_mag = 1e-9 ⇒ r_relaxed ≈ 0.5 + 1e6.
        let candidates = [(BlockerTarget::Bound(0, BoundStatus::AtLower), 0.5, 1e-9)];
        let (alpha, blocker) = select_blocker(&candidates, &opts, 1e-3, false, 1.0);
        assert!(
            matches!(blocker, Some(BlockerTarget::Bound(0, BoundStatus::AtLower))),
            "expected the sole candidate as blocker, got {:?}",
            blocker.map(|b| match b {
                BlockerTarget::Bound(i, _) => ("bound", i),
                BlockerTarget::Cons(i, _) => ("cons", i),
            })
        );
        // Step the strict ratio, never the bogus 1.0 floor (which would
        // overstep the constraint).
        assert!(
            (alpha - 0.5).abs() < 1e-12,
            "expected α = 0.5 (strict min), got {alpha}"
        );
    }

    /// Multiple inflated candidates: the fallback must still pick the
    /// strict minimum-ratio one (here index 1, r = 0.25) and step its
    /// ratio, not the larger-index r.
    #[test]
    fn expand_fallback_selects_strict_minimum_among_inflated() {
        let opts = expand_opts(1e-6);
        let candidates = [
            (BlockerTarget::Bound(0, BoundStatus::AtLower), 0.75, 1e-9),
            (BlockerTarget::Bound(1, BoundStatus::AtUpper), 0.25, 1e-9),
        ];
        let (alpha, blocker) = select_blocker(&candidates, &opts, 1e-3, false, 1.0);
        assert!(
            matches!(blocker, Some(BlockerTarget::Bound(1, BoundStatus::AtUpper))),
            "expected the strict-min candidate (index 1)"
        );
        assert!(
            (alpha - 0.25).abs() < 1e-12,
            "expected α = 0.25, got {alpha}"
        );
    }

    /// Non-degenerate EXPAND still works: a candidate with a healthy
    /// `|a·p|` keeps its τ-relaxed ratio below the cap, so Pass 2
    /// admits it normally (no fallback).
    #[test]
    fn expand_normal_case_admits_in_pass_two() {
        let opts = expand_opts(1e-6);
        let candidates = [(BlockerTarget::Bound(0, BoundStatus::AtLower), 0.5, 1.0)];
        let (alpha, blocker) = select_blocker(&candidates, &opts, 1e-9, false, 1.0);
        assert!(matches!(
            blocker,
            Some(BlockerTarget::Bound(0, BoundStatus::AtLower))
        ));
        assert!(alpha >= 0.5 && alpha <= 1.0, "α in range, got {alpha}");
    }
}

#[cfg(test)]
mod precedence_tests {
    //! [`independent_with_precedence`] against the dense ordered modified
    //! Gram-Schmidt it replaces (gh#974): the same kept set, from a basis
    //! over the constraint rows alone.
    use super::{accept_if_independent, independent_with_precedence};
    use crate::problem::{HessianInertia, QpProblem};
    use pounce_common::{Index, Number};
    use pounce_linalg::triplet::{GenTMatrix, GenTMatrixSpace, SymTMatrix, SymTMatrixSpace};

    /// Dense ordered MGS over every normal, bounds included.
    fn reference(
        rows: &[Vec<Number>],
        n: usize,
        order_c: &[usize],
        order_b: &[usize],
        then_c: &[usize],
        then_b: &[usize],
    ) -> (Vec<usize>, Vec<usize>) {
        let mut basis = Vec::new();
        let (mut kc, mut kb) = (Vec::new(), Vec::new());
        let unit = |j: usize| {
            let mut v = vec![0.0; n];
            v[j] = 1.0;
            v
        };
        for &i in order_c {
            if accept_if_independent(&mut rows[i].clone(), &mut basis) {
                kc.push(i);
            }
        }
        for &j in order_b {
            if accept_if_independent(&mut unit(j), &mut basis) {
                kb.push(j);
            }
        }
        for &i in then_c {
            if accept_if_independent(&mut rows[i].clone(), &mut basis) {
                kc.push(i);
            }
        }
        for &j in then_b {
            if accept_if_independent(&mut unit(j), &mut basis) {
                kb.push(j);
            }
        }
        (kc, kb)
    }

    #[test]
    fn matches_dense_ordered_gram_schmidt() {
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next = move |k: u64| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) % k
        };
        let mut dependent_cases = 0;
        for _ in 0..300 {
            let n = 3 + next(8) as usize;
            let m = 1 + next(6) as usize;
            let rows: Vec<Vec<Number>> = (0..m)
                .map(|_| (0..n).map(|_| next(4) as Number - 1.0).collect())
                .collect();
            let (mut irows, mut jcols, mut vals) = (Vec::new(), Vec::new(), Vec::new());
            for (i, r) in rows.iter().enumerate() {
                for (j, &v) in r.iter().enumerate() {
                    if v != 0.0 {
                        irows.push((i + 1) as Index);
                        jcols.push((j + 1) as Index);
                        vals.push(v);
                    }
                }
            }
            let mut a = GenTMatrix::new(GenTMatrixSpace::new(m as Index, n as Index, irows, jcols));
            a.set_values(&vals);
            let h = SymTMatrix::new(SymTMatrixSpace::new(n as Index, vec![], vec![]));
            let (g, bl, bu, xl, xu) = (
                vec![0.0; n],
                vec![0.0; m],
                vec![0.0; m],
                vec![0.0; n],
                vec![0.0; n],
            );
            let qp = QpProblem {
                n,
                m,
                h: &h,
                g: &g,
                a: &a,
                bl: &bl,
                bu: &bu,
                xl: &xl,
                xu: &xu,
                hessian_inertia: HessianInertia::Psd,
            };
            // Split rows and a random set of bounds into a "first" and a
            // "then" group; the first group is made independent the way the
            // caller guarantees it, by running it through the reference.
            let (mut c1, mut c2, mut b1, mut b2) = (vec![], vec![], vec![], vec![]);
            for i in 0..m {
                if next(3) == 0 { c1.push(i) } else { c2.push(i) }
            }
            for j in 0..n {
                match next(4) {
                    0 => b1.push(j),
                    1 | 2 => b2.push(j),
                    _ => {}
                }
            }
            let (c1, b1) = reference(&rows, n, &c1, &b1, &[], &[]);
            let want = reference(&rows, n, &c1, &b1, &c2, &b2);
            let got = independent_with_precedence(&qp, &c1, &b1, &c2, &b2, 0.0);
            if want.0.len() + want.1.len() < c1.len() + b1.len() + c2.len() + b2.len() {
                dependent_cases += 1;
            }
            assert_eq!(
                got, want,
                "n={n} m={m} rows={rows:?} c1={c1:?} b1={b1:?} c2={c2:?} b2={b2:?}"
            );
        }
        assert!(
            dependent_cases > 100,
            "only {dependent_cases} cases had a dependence"
        );
    }
}

#[cfg(test)]
mod issue1061_unchecked_rank_tests {
    //! gh#1061: past `DENSE_GUARD_FLOP_BUDGET`, a failed sparse probe leaves
    //! no rank test at all. To a pruning caller that is "nothing to drop";
    //! to the masked-deficiency guard in `factor_pinned_primal` it must not
    //! read as "full rank", or the guard accepts the very shifted factor it
    //! exists to reject. Lives inside `solver` to reach that private method.
    use pounce_common::types::{Index, Number};
    use pounce_feral::FeralSolverInterface;
    use pounce_linalg::triplet::{GenTMatrix, GenTMatrixSpace, SymTMatrix, SymTMatrixSpace};
    use pounce_linsol::{EMatrixFormat, ESymSolverStatus, SparseSymLinearSolverInterface};

    use super::{ParametricActiveSetSolver, checked_independent_active_subset};
    use crate::{HessianInertia, QpOptions, QpProblem};

    /// Claims a rank-reveal and fails it, and masks a singular KKT once it
    /// has been shifted: the first failure is reported, the inertia loop's
    /// shifted retry comes back `Success` with the right-hand side unsolved.
    /// That is the feral-around-`δ ≈ 1e8` behaviour the guard's comment
    /// describes, compressed into one shift.
    struct MaskingNoProbe {
        inner: FeralSolverInterface,
        reported: bool,
    }

    impl SparseSymLinearSolverInterface for MaskingNoProbe {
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
            rhs_vals: &mut [Number],
            check_neg_evals: bool,
            number_of_neg_evals: Index,
        ) -> ESymSolverStatus {
            let st = self.inner.multi_solve(
                new_matrix,
                ia,
                ja,
                nrhs,
                rhs_vals,
                check_neg_evals,
                number_of_neg_evals,
            );
            if st == ESymSolverStatus::Success || self.reported {
                self.reported = false;
                return ESymSolverStatus::Success;
            }
            self.reported = true;
            st
        }
        fn number_of_neg_evals(&self) -> Index {
            self.inner.number_of_neg_evals()
        }
        fn increase_quality(&mut self) -> bool {
            self.inner.increase_quality()
        }
        fn provides_inertia(&self) -> bool {
            self.inner.provides_inertia()
        }
        fn matrix_format(&self) -> EMatrixFormat {
            self.inner.matrix_format()
        }
        fn provides_degeneracy_detection(&self) -> bool {
            true
        }
        fn determine_dependent_rows(
            &mut self,
            _n_rows: Index,
            _n_cols: Index,
            _irn: &[Index],
            _jcn: &[Index],
            _vals: &[Number],
            _c_deps: &mut Vec<Index>,
        ) -> ESymSolverStatus {
            ESymSolverStatus::FatalError
        }
    }

    /// `x_i − x_{i+p} = 0` for `i < p`, each row repeated once scaled by 2:
    /// `2p` equality rows of rank `p`, `n = 2p`, `H = I`. Runs `f` on the QP
    /// and a solver over the masking backend.
    fn with_paired<R>(
        p: usize,
        f: impl FnOnce(&QpProblem, &mut ParametricActiveSetSolver) -> R,
    ) -> R {
        let (n, m) = (2 * p, 2 * p);
        let diag: Vec<Index> = (1..=n as Index).collect();
        let mut h = SymTMatrix::new(SymTMatrixSpace::new(n as Index, diag.clone(), diag));
        h.set_values(&vec![1.0; n]);
        let (mut irn, mut jcn, mut vals) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..p {
            for (row, scale) in [(i, 1.0), (p + i, 2.0)] {
                irn.extend([row as Index + 1, row as Index + 1]);
                jcn.extend([i as Index + 1, (i + p) as Index + 1]);
                vals.extend([scale, -scale]);
            }
        }
        let mut a = GenTMatrix::new(GenTMatrixSpace::new(m as Index, n as Index, irn, jcn));
        a.set_values(&vals);
        let g: Vec<Number> = (0..n).map(|j| 6.0 - ((j * 7) % 13) as Number).collect();
        let (bl, bu) = (vec![0.0; m], vec![0.0; m]);
        let (xl, xu) = (vec![-1e20; n], vec![1e20; n]);
        let qp = QpProblem {
            n,
            m,
            h: &h,
            g: &g,
            a: &a,
            bl: &bl,
            bu: &bu,
            xl: &xl,
            xu: &xu,
            hessian_inertia: HessianInertia::Psd,
        };
        let mut solver = ParametricActiveSetSolver::new(Box::new(MaskingNoProbe {
            inner: FeralSolverInterface::new(),
            reported: false,
        }));
        f(&qp, &mut solver)
    }

    /// Pin every row of the paired QP and return what the pinned factor says.
    fn pin_all(p: usize) -> Result<Vec<Number>, crate::QpError> {
        with_paired(p, |qp, solver| {
            let rows: Vec<usize> = (0..qp.m).collect();
            let targets = vec![0.0; qp.m];
            solver.factor_pinned_primal(qp, &rows, &targets, &[], &[], &QpOptions::default())
        })
    }

    // Two sizes, because the guard branches on the dense budget (`k²·n ≤
    // 1e10`): p = 40 is `k²·n ≈ 5·10⁵`, inside it; p = 1100 is `≈ 1.06·10¹⁰`,
    // past it.

    #[test]
    fn the_rank_test_reports_when_it_could_not_run() {
        let rows = |qp: &QpProblem| (0..qp.m).collect::<Vec<_>>();
        let small = with_paired(40, |qp, s| {
            checked_independent_active_subset(&mut s.linsol, qp, &rows(qp), &[])
        });
        assert_eq!(
            small.map(|(kc, _)| kc.len()),
            Some(40),
            "dense fallback ran"
        );
        let big = with_paired(1100, |qp, s| {
            checked_independent_active_subset(&mut s.linsol, qp, &rows(qp), &[])
        });
        assert!(big.is_none(), "past the budget no rank test runs");
    }

    #[test]
    fn a_masked_shift_within_the_dense_budget_is_caught() {
        let r = pin_all(40);
        assert!(
            r.as_ref()
                .is_err_and(|e| e.is_recoverable_factorization_failure()),
            "{r:?}"
        );
    }

    /// Before the fix the unchecked guard kept every row, read that as full
    /// rank, and returned the masked factor's unsolved right-hand side
    /// (`x = −g`) as the pinned primal.
    #[test]
    fn a_masked_shift_past_the_dense_budget_is_not_accepted() {
        let r = pin_all(1100);
        assert!(
            r.as_ref()
                .is_err_and(|e| e.is_recoverable_factorization_failure()),
            "accepted an unchecked shifted factor: {:?}",
            r.as_ref().map(|x| &x[..4])
        );
    }
}

#[cfg(test)]
mod issue1206_rank_probe_deadline_tests {
    //! gh#1206 B5: the rank guard's sparse probe ran unbounded inside a QP
    //! with a `time_limit` — one call on the IPM→SQP handover's step QP of a
    //! 90 797-variable collocation NLP ran for more than 2 400 s of CPU and
    //! 11.6 GB. The probe now stops at the solve's wall-clock deadline, and the
    //! guard reports that no rank test ran instead of grinding on.
    use std::time::Duration;

    use pounce_common::types::{Index, Number};
    use pounce_feral::{FeralSolverInterface, ProbeBailout};
    use pounce_linalg::triplet::{GenTMatrix, GenTMatrixSpace, SymTMatrix, SymTMatrixSpace};

    use super::{ParametricActiveSetSolver, checked_independent_active_subset};
    use crate::{HessianInertia, QpOptions, QpProblem};

    /// `x_i − x_{i+p} = 0` for `i < p`, each row repeated once scaled by 2
    /// (`2p` equality rows of rank `p`), the rank test run over all of them
    /// on a FERAL-backed solver, inside a solve scope with `time_limit`.
    fn rank_test_in_scope(p: usize, time_limit: Option<Duration>) -> Option<usize> {
        let (n, m) = (2 * p, 2 * p);
        let diag: Vec<Index> = (1..=n as Index).collect();
        let mut h = SymTMatrix::new(SymTMatrixSpace::new(n as Index, diag.clone(), diag));
        h.set_values(&vec![1.0; n]);
        let (mut irn, mut jcn, mut vals) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..p {
            for (row, scale) in [(i, 1.0), (p + i, 2.0)] {
                irn.extend([row as Index + 1, row as Index + 1]);
                jcn.extend([i as Index + 1, (i + p) as Index + 1]);
                vals.extend([scale, -scale]);
            }
        }
        let mut a = GenTMatrix::new(GenTMatrixSpace::new(m as Index, n as Index, irn, jcn));
        a.set_values(&vals);
        let g: Vec<Number> = vec![1.0; n];
        let (bl, bu) = (vec![0.0; m], vec![0.0; m]);
        let (xl, xu) = (vec![-1e20; n], vec![1e20; n]);
        let qp = QpProblem {
            n,
            m,
            h: &h,
            g: &g,
            a: &a,
            bl: &bl,
            bu: &bu,
            xl: &xl,
            xu: &xu,
            hessian_inertia: HessianInertia::Psd,
        };
        let mut solver = ParametricActiveSetSolver::new(Box::new(FeralSolverInterface::new()));
        let opts = QpOptions {
            time_limit,
            ..QpOptions::default()
        };
        let _scope = crate::deadline::enter(&opts);
        let rows: Vec<usize> = (0..m).collect();
        checked_independent_active_subset(&mut solver.linsol, &qp, &rows, &[])
            .map(|(kc, _)| kc.len())
    }

    #[test]
    fn the_rank_test_stops_at_the_solve_deadline() {
        // Control: with time left, the probe finds the `p` independent rows.
        assert_eq!(
            rank_test_in_scope(40, Some(Duration::from_secs(3600))),
            Some(40)
        );
        assert_eq!(pounce_feral::last_probe_bailout(), None);
        // Out of time: the probe stops, and the dense fallback (well inside
        // its flop budget here) is not run in its place. Before gh#1206 the
        // probe ignored the deadline and this read `Some(40)`.
        assert_eq!(rank_test_in_scope(40, Some(Duration::ZERO)), None);
        assert_eq!(
            pounce_feral::last_probe_bailout(),
            Some(ProbeBailout::Deadline)
        );
        // The deadline is the solve's: outside a scope nothing is imposed.
        let _ = rank_test_in_scope(40, None);
        assert_eq!(pounce_feral::last_probe_bailout(), None);
    }
}

#[cfg(test)]
mod issue1061_time_limit_counts_tests {
    //! gh#1061: a step QP that runs out of time is the one the
    //! `pounce::sqp::qp` log exists to explain, and `cut_off_solution`
    //! reported it as "0 Schur updates, phase1=false" whatever it had done.
    //! Measured on `WM_CFy`: a cold step QP that spent 600 s in elastic mode,
    //! a third of it in `SchurState::solve`, logged neither.
    use pounce_common::types::{Index, Number};
    use pounce_feral::FeralSolverInterface;
    use pounce_linalg::triplet::{GenTMatrix, GenTMatrixSpace, SymTMatrix, SymTMatrixSpace};

    use super::ParametricActiveSetSolver;
    use crate::{HessianInertia, QpOptions, QpProblem, QpSolver, QpStatus};

    /// `min ½‖x‖² + gᵀx` over 60 dense-ish `≥` rows in a box, `n = 30`. A cold
    /// solve goes through elastic mode on the Schur path: unlimited it ends
    /// `Optimal` after 13 working-set changes, every one a Schur update.
    #[test]
    fn a_time_limited_elastic_schur_solve_reports_its_work() {
        let (n, m) = (30usize, 60usize);
        let diag: Vec<Index> = (1..=n as Index).collect();
        let mut h = SymTMatrix::new(SymTMatrixSpace::new(n as Index, diag.clone(), diag));
        h.set_values(&vec![1.0; n]);
        let (mut irn, mut jcn, mut vals) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..m {
            for j in 0..n {
                let v = (((i * 31 + j * 17) % 23) as Number - 11.0) / 11.0;
                if v.abs() > 0.3 {
                    irn.push(i as Index + 1);
                    jcn.push(j as Index + 1);
                    vals.push(v);
                }
            }
        }
        let mut a = GenTMatrix::new(GenTMatrixSpace::new(m as Index, n as Index, irn, jcn));
        a.set_values(&vals);
        let g: Vec<Number> = (0..n).map(|j| -(((j * 13) % 7) as Number) - 1.0).collect();
        let bl: Vec<Number> = (0..m).map(|i| -1.0 - (i % 3) as Number).collect();
        let bu = vec![1e20; m];
        let (xl, xu) = (vec![-10.0; n], vec![10.0; n]);
        let qp = QpProblem {
            n,
            m,
            h: &h,
            g: &g,
            a: &a,
            bl: &bl,
            bu: &bu,
            xl: &xl,
            xu: &xu,
            hessian_inertia: HessianInertia::Psd,
        };
        let opts = QpOptions {
            use_schur_updates: true,
            ..QpOptions::default()
        };

        // Cut the solve off partway: after 10 deadline checks it is inside
        // the elastic Schur loop, 4 working-set changes in.
        let mut solver = ParametricActiveSetSolver::new(Box::new(FeralSolverInterface::new()));
        crate::deadline::expire_after_checks(Some(10));
        let sol = solver.solve(&qp, None, &opts);
        crate::deadline::expire_after_checks(None);
        let sol = sol.expect("a cancelled solve is a status, not an error");
        assert_eq!(sol.status, QpStatus::TimeLimit);
        assert!(sol.stats.n_working_set_changes > 0, "{:?}", sol.stats);
        assert!(
            sol.stats.n_schur_updates > 0,
            "the Schur updates it ran were dropped: {:?}",
            sol.stats
        );
        assert!(
            sol.stats.used_phase1,
            "elastic mode ran but phase1 reads false: {:?}",
            sol.stats
        );
    }

    /// The same model with an indefinite Hessian and Schur updates off:
    /// every working-set change is a refactorization through inertia control,
    /// whose shift loop is where the deadline fires. That returned
    /// `Err(DeadlineExpired)` past `solve_general`'s counters, so the timeout
    /// read "0 working-set changes, 0 refactors, phase1=false" — what four
    /// cold SQP step QPs (`WM_CFy`, `robot_1600`, `brainpc2`, `ubh5`) logged
    /// after 300 s of work with `sqp_qp_use_schur_updates no`.
    #[test]
    fn a_deadline_inside_a_refactorization_keeps_the_work_done() {
        let (n, m) = (30usize, 60usize);
        let diag: Vec<Index> = (1..=n as Index).collect();
        let mut h = SymTMatrix::new(SymTMatrixSpace::new(n as Index, diag.clone(), diag));
        h.set_values(
            &(0..n)
                .map(|j| if j % 2 == 0 { 1.0 } else { -0.5 })
                .collect::<Vec<_>>(),
        );
        let (mut irn, mut jcn, mut vals) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..m {
            for j in 0..n {
                let v = (((i * 31 + j * 17) % 23) as Number - 11.0) / 11.0;
                if v.abs() > 0.3 {
                    irn.push(i as Index + 1);
                    jcn.push(j as Index + 1);
                    vals.push(v);
                }
            }
        }
        let mut a = GenTMatrix::new(GenTMatrixSpace::new(m as Index, n as Index, irn, jcn));
        a.set_values(&vals);
        let g: Vec<Number> = (0..n).map(|j| -(((j * 13) % 7) as Number) - 1.0).collect();
        let bl: Vec<Number> = (0..m).map(|i| -1.0 - (i % 3) as Number).collect();
        let bu = vec![1e20; m];
        let (xl, xu) = (vec![-10.0; n], vec![10.0; n]);
        let qp = QpProblem {
            n,
            m,
            h: &h,
            g: &g,
            a: &a,
            bl: &bl,
            bu: &bu,
            xl: &xl,
            xu: &xu,
            hessian_inertia: HessianInertia::Indefinite,
        };
        let opts = QpOptions {
            use_schur_updates: false,
            ..QpOptions::default()
        };

        // 21 checks in, the deadline fires inside an inertia-shift retry, two
        // working-set changes into elastic mode (measured; unlimited the solve
        // is `Optimal` after 62 changes and 82 refactorizations).
        let mut solver = ParametricActiveSetSolver::new(Box::new(FeralSolverInterface::new()));
        crate::deadline::expire_after_checks(Some(21));
        let sol = solver.solve(&qp, None, &opts);
        crate::deadline::expire_after_checks(None);
        let sol = sol.expect("a cancelled solve is a status, not an error");
        assert_eq!(sol.status, QpStatus::TimeLimit);
        assert!(
            sol.stats.n_working_set_changes > 0 && sol.stats.n_refactor > 0,
            "the work done before the deadline was dropped: {:?}",
            sol.stats
        );
        assert!(sol.stats.used_phase1, "{:?}", sol.stats);
    }
}

#[cfg(test)]
mod cut_off_pass_status_tests {
    //! A pass cut off by the solve-wide budget is not a verdict, whatever
    //! status it ended on: a decision point that stops on it reports the
    //! cut-off status for the whole problem, never the pass's own. Each test
    //! moves the expiry one deadline check at a time through a whole solve and
    //! requires `TimeLimit` from every solve the expiry actually reached.
    use pounce_common::types::{Index, Number};
    use pounce_feral::FeralSolverInterface;
    use pounce_linalg::triplet::{GenTMatrix, GenTMatrixSpace, SymTMatrix, SymTMatrixSpace};

    use super::ParametricActiveSetSolver;
    use crate::{HessianInertia, QpOptions, QpProblem, QpSolver, QpStatus};

    /// Solve `qp` once per expiry point, from the first deadline check until
    /// the solve finishes inside its check budget; return how many solves
    /// were cut off. Every one of them must report `TimeLimit`.
    fn every_cut_off_reports_time_limit(qp: &QpProblem, opts: &QpOptions) -> u64 {
        for k in 0.. {
            let mut solver = ParametricActiveSetSolver::new(Box::new(FeralSolverInterface::new()));
            crate::deadline::expire_after_checks(Some(k));
            let sol = solver.solve(qp, None, opts);
            let fired = crate::deadline::expiry_fired();
            crate::deadline::expire_after_checks(None);
            if !fired {
                return k;
            }
            let sol = sol.expect("a cancelled solve is a status, not an error");
            assert_eq!(
                sol.status,
                QpStatus::TimeLimit,
                "cut off at deadline check {k}, the solve reported a pass's own status"
            );
        }
        unreachable!()
    }

    /// `min -x` subject to `x <= 1` with `H = 0` and a free box: the box
    /// relaxation the homotopy starts from (`min -x`, `x` free) is
    /// `Unbounded`, which only says the path cannot start there. With the
    /// deadline expiring right after it, the box-relaxation arm returned that
    /// `Unbounded` as the answer for the whole (bounded) problem.
    #[test]
    fn a_cut_off_after_an_unbounded_box_relaxation_is_not_an_unbounded_verdict() {
        let mut h = SymTMatrix::new(SymTMatrixSpace::new(1, vec![1], vec![1]));
        h.set_values(&[0.0]);
        let mut a = GenTMatrix::new(GenTMatrixSpace::new(1, 1, vec![1], vec![1]));
        a.set_values(&[1.0]);
        let qp = QpProblem {
            n: 1,
            m: 1,
            h: &h,
            g: &[-1.0],
            a: &a,
            bl: &[-1e20],
            bu: &[1.0],
            xl: &[-1e20],
            xu: &[1e20],
            hessian_inertia: HessianInertia::Psd,
        };
        let opts = QpOptions {
            use_homotopy: true,
            ..QpOptions::default()
        };
        let mut solver = ParametricActiveSetSolver::new(Box::new(FeralSolverInterface::new()));
        let sol = solver.solve(&qp, None, &opts).unwrap();
        assert_eq!(sol.status, QpStatus::Optimal);
        assert!((sol.x[0] - 1.0).abs() < 1e-8, "{:?}", sol.x);
        assert!(every_cut_off_reports_time_limit(&qp, &opts) > 0);
    }

    /// Two copies of `x0 + x1 = 1` and a general row, so a cold solve runs the
    /// dependent-equality pre-solve; `max_iter = 1` makes its reduced run end
    /// on the per-pass `MaxIter`. With the deadline expiring at the check that
    /// follows, the reduced run was taken as decisive and its `MaxIter`
    /// returned as the whole solve's status.
    #[test]
    fn a_cut_off_after_a_reduced_run_reports_time_limit() {
        let mut h = SymTMatrix::new(SymTMatrixSpace::new(2, vec![1, 2], vec![1, 2]));
        h.set_values(&[1.0, 1.0]);
        let irn: Vec<Index> = vec![1, 1, 2, 2, 3, 3];
        let jcn: Vec<Index> = vec![1, 2, 1, 2, 1, 2];
        let mut a = GenTMatrix::new(GenTMatrixSpace::new(3, 2, irn, jcn));
        a.set_values(&[1.0, 1.0, 1.0, 1.0, 1.0, -1.0]);
        let g: [Number; 2] = [-1.0, -2.0];
        let qp = QpProblem {
            n: 2,
            m: 3,
            h: &h,
            g: &g,
            a: &a,
            bl: &[1.0, 1.0, -0.25],
            bu: &[1.0, 1.0, 1e20],
            xl: &[0.0, 0.0],
            xu: &[1.0, 1.0],
            hessian_inertia: HessianInertia::Psd,
        };
        let opts = QpOptions {
            max_iter: 1,
            ..QpOptions::default()
        };
        assert!(every_cut_off_reports_time_limit(&qp, &opts) > 0);
    }
}

#[cfg(test)]
mod issue1061_precedence_tests {
    //! gh#1061: past `RESELECT_FLOP_BUDGET` the dense precedence re-selection
    //! is skipped, and the sparse probe's choice of which member of a
    //! dependent set to drop is its pivoting's, so it can drop an equality —
    //! gone for good, since nothing re-adds a `bl == bu` row. The weighted
    //! re-probe makes the permanent rows win.
    use pounce_common::types::{Index, Number};
    use pounce_feral::FeralSolverInterface;
    use pounce_linalg::triplet::{GenTMatrix, GenTMatrixSpace, SymTMatrix, SymTMatrixSpace};

    use super::{RESELECT_FLOP_BUDGET, independent_active_subset};
    use crate::{HessianInertia, LinearSolver, QpProblem};

    /// `n = 400`; 300 sparse equality rows, independent; then 120 inequality
    /// rows, each twice an equality row, all active. Rank 300: the correct
    /// prune drops the 120 inequalities and keeps every equality.
    #[test]
    fn past_the_dense_budget_the_equalities_are_kept() {
        let (n, m_eq, m_dup) = (400usize, 300usize, 120usize);
        let m = m_eq + m_dup;
        assert!(((m * m * n) as Number) > RESELECT_FLOP_BUDGET);
        let mut rows: Vec<Vec<(usize, Number)>> = Vec::new();
        for i in 0..m_eq {
            rows.push(vec![
                (i, 1.0 + (i % 7) as Number),
                ((i * 37 + 11) % n, 0.5),
                ((i * 101 + 3) % n, -0.25),
            ]);
        }
        for k in 0..m_dup {
            let src = (k * 5) % m_eq;
            rows.push(rows[src].iter().map(|&(c, v)| (c, 2.0 * v)).collect());
        }
        let (mut irn, mut jcn, mut vals) = (Vec::new(), Vec::new(), Vec::new());
        for (i, row) in rows.iter().enumerate() {
            for &(c, v) in row {
                irn.push(i as Index + 1);
                jcn.push(c as Index + 1);
                vals.push(v);
            }
        }
        let mut a = GenTMatrix::new(GenTMatrixSpace::new(m as Index, n as Index, irn, jcn));
        a.set_values(&vals);
        let h = SymTMatrix::new(SymTMatrixSpace::new(n as Index, Vec::new(), Vec::new()));
        let g = vec![0.0; n];
        let mut bl = vec![0.0; m];
        let mut bu = vec![0.0; m];
        for k in 0..m_dup {
            bl[m_eq + k] = -1e20;
            bu[m_eq + k] = 0.0;
        }
        let (xl, xu) = (vec![-1e20; n], vec![1e20; n]);
        let qp = QpProblem {
            n,
            m,
            h: &h,
            g: &g,
            a: &a,
            bl: &bl,
            bu: &bu,
            xl: &xl,
            xu: &xu,
            hessian_inertia: HessianInertia::Psd,
        };
        let mut linsol = LinearSolver::new(Box::new(FeralSolverInterface::new()));
        let active: Vec<usize> = (0..m).collect();
        let (kept, _) = independent_active_subset(&mut linsol, &qp, &active, &[]);
        let lost: Vec<usize> = (0..m_eq).filter(|i| !kept.contains(i)).collect();
        assert!(lost.is_empty(), "equality rows dropped: {lost:?}");
        assert_eq!(kept.len(), m_eq, "kept {kept:?}");
    }
}

#[cfg(test)]
mod over_n_rank_repair_tests {
    //! `schur_reset_rank_repaired` on an active set with more slots than
    //! variables (gh#1042, lp_degen2 under FERAL 0.21). Such a set is
    //! rank-deficient by counting, but whether the factorization *flags* the
    //! singular KKT is the backend's call: FERAL 0.21 factors every set below
    //! without complaint except the exactly-representable one, so the
    //! error-driven repair never runs on them. The test pins the invariant the
    //! counting guard adds — the reset never leaves more than `n` slots
    //! active — for both outcomes of the backend's call.
    use super::*;
    use pounce_linalg::triplet::{GenTMatrix, GenTMatrixSpace, SymTMatrix, SymTMatrixSpace};
    use std::rc::Rc;

    /// `rows` all active at their lower bound, plus the listed variable
    /// lower bounds, on an LP (`H = 0`). Returns the active slot count after
    /// the repaired reset, whether it pruned, and the budget it spent.
    fn reset_over_n(n: usize, rows: &[Vec<Number>], bounds_active: &[usize]) -> (usize, bool, u32) {
        let (ac, pruned, spent) = reset_over_n_rounds(n, rows, bounds_active, 1)[0];
        (ac, pruned, spent)
    }

    /// [`reset_over_n`] `rounds` times on one solver and one Schur pass,
    /// re-activating every slot between resets, as the ratio test re-admitting
    /// what the prune removed would. Returns each round's result, the budget
    /// spent counted from the start.
    fn reset_over_n_rounds(
        n: usize,
        rows: &[Vec<Number>],
        bounds_active: &[usize],
        rounds: usize,
    ) -> Vec<(usize, bool, u32)> {
        let m = rows.len();
        let (mut ir, mut jc, mut v) = (Vec::new(), Vec::new(), Vec::new());
        for (i, r) in rows.iter().enumerate() {
            for (j, &x) in r.iter().enumerate() {
                if x != 0.0 {
                    ir.push(i as Index + 1);
                    jc.push(j as Index + 1);
                    v.push(x);
                }
            }
        }
        let mut a = GenTMatrix::new(Rc::clone(&GenTMatrixSpace::new(
            m as Index, n as Index, ir, jc,
        )));
        a.set_values(&v);
        let h = SymTMatrix::new(SymTMatrixSpace::new(n as Index, Vec::new(), Vec::new()));
        let g = vec![1.0; n];
        let (bl, bu) = (vec![0.0; m], vec![1e20; m]);
        let (xl, xu) = (vec![0.0; n], vec![1e20; n]);
        let qp = QpProblem {
            n,
            m,
            h: &h,
            g: &g,
            a: &a,
            bl: &bl,
            bu: &bu,
            xl: &xl,
            xu: &xu,
            hessian_inertia: HessianInertia::Psd,
        };
        let over_full = || {
            let mut working = WorkingSet::cold(n, m);
            for c in working.constraints.iter_mut() {
                *c = ConsStatus::AtLower;
            }
            for &j in bounds_active {
                working.bounds[j] = BoundStatus::AtLower;
            }
            assert!(
                active_slot_count(&working) > n,
                "fixture must start over-full"
            );
            working
        };
        let mut solver =
            ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()));
        let mut schur = crate::schur::SchurState::new(n, m);
        let mut n_changes = 0u32;
        let budget0 = 2 * COUNT_PRUNE_CAP;
        let mut budget = budget0;
        (0..rounds)
            .map(|_| {
                let mut working = over_full();
                let mut pruned = false;
                solver
                    .schur_reset_rank_repaired(
                        &mut schur,
                        &qp,
                        &mut working,
                        &QpOptions::default(),
                        &mut n_changes,
                        &mut budget,
                        &mut pruned,
                    )
                    .expect("a rank-repaired reset of a consistent vertex must factor");
                (active_slot_count(&working), pruned, budget0 - budget)
            })
            .collect()
    }

    /// Three rows on two variables, the third `0.3·r₀ + 0.9·r₁` in floating
    /// point. FERAL 0.21 factors this KKT without flagging it, so only the
    /// counting guard prunes it. Mutation-checked: without the guard the
    /// reset returns `Ok` with all three slots active.
    #[test]
    fn an_unflagged_over_full_set_is_pruned_before_the_reset() {
        let r0 = vec![0.1, 0.3];
        let r1 = vec![0.7, 0.2];
        let r2: Vec<Number> = (0..2).map(|j| 0.3 * r0[j] + 0.9 * r1[j]).collect();
        let (ac, pruned, spent) = reset_over_n(2, &[r0, r1, r2], &[]);
        assert_eq!(ac, 2);
        assert!(pruned);
        assert_eq!(spent, 1, "the counting guard costs one budget unit");
    }

    /// The counting prune runs at most `COUNT_PRUNE_CAP` times in one Schur
    /// pass, repeats included, and then stands down for the rest of the pass,
    /// leaving the unflagged over-full set as the unpruned loop had it
    /// (gh#1076). Repeats are allowed because on QGFRDXPN's elastic phase-1
    /// they are the productive path: the cycle guard ends them as `MaxIter`
    /// within 24 prunes, whereas standing down on the first repeat handed the
    /// cycle to the stationarity prune and ended the solve in a hard error.
    /// Mutation-checked: the #1047 rule (stand down on the first repeat) fails
    /// at round 2, and an uncapped trigger fails at the last round.
    #[test]
    fn the_counting_prune_stands_down_after_its_per_pass_cap() {
        let r0 = vec![0.1, 0.3];
        let r1 = vec![0.7, 0.2];
        let r2: Vec<Number> = (0..2).map(|j| 0.3 * r0[j] + 0.9 * r1[j]).collect();
        let cap = COUNT_PRUNE_CAP as usize;
        let rounds = reset_over_n_rounds(2, &[r0, r1, r2], &[], cap + 1);
        for (k, round) in rounds[..cap].iter().enumerate() {
            assert_eq!(
                *round,
                (2, true, k as u32 + 1),
                "round {k}: every prune up to the cap runs, repeats included"
            );
        }
        assert_eq!(
            rounds[cap],
            (3, false, COUNT_PRUNE_CAP),
            "past the cap the trigger stands down"
        );
    }

    /// Generic dense rows, one more than `n` — the shape of DEGEN2's
    /// 474-slot set on 473 variables, small. Also unflagged by FERAL 0.21.
    #[test]
    fn a_generic_dense_over_full_set_is_pruned_to_n() {
        let mut s: u64 = 12345;
        let mut next = move || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) % 1000) as Number / 997.0 + 0.01
        };
        let n = 8;
        let rows: Vec<Vec<Number>> = (0..n + 1)
            .map(|_| (0..n).map(|_| next()).collect())
            .collect();
        let (ac, pruned, _) = reset_over_n(n, &rows, &[]);
        assert!(ac <= n, "{ac} slots left active on {n} variables");
        assert!(pruned);
    }

    /// Control: the exactly-representable case FERAL 0.21 *does* flag
    /// (`x₀ + x₁ ≥ 0` with both bounds active) ends in the same place through
    /// the error-driven repair, so it passes with or without the guard.
    #[test]
    fn a_flagged_over_full_set_ends_the_same() {
        let (ac, pruned, _) = reset_over_n(2, &[vec![1.0, 1.0]], &[0, 1]);
        assert_eq!(ac, 2);
        assert!(pruned);
    }
}

/// Test-only record of every warm inner pass (`solve_general` /
/// `solve_general_schur` handed a warm start) and the working-set changes it
/// returned. Written at the passes themselves, not where their counts are
/// summed, so a test can hold the reported total to the work actually done
/// without trusting the accounting it checks (gh#1042). Cold calls are left
/// out: the cold entry into elastic wraps the passes below it, and its stats
/// are already theirs.
#[cfg(test)]
pub(crate) mod pass_ledger {
    use super::{QpError, QpSolution};
    use std::cell::RefCell;

    thread_local! {
        static LEDGER: RefCell<Option<Vec<u32>>> = const { RefCell::new(None) };
    }

    pub(crate) fn start() {
        LEDGER.with(|l| *l.borrow_mut() = Some(Vec::new()));
    }

    pub(crate) fn take() -> Vec<u32> {
        LEDGER.with(|l| l.borrow_mut().take().unwrap_or_default())
    }

    pub(crate) fn record(warm: bool, out: &Result<QpSolution, QpError>) {
        if let (true, Ok(sol)) = (warm, out) {
            LEDGER.with(|l| {
                if let Some(v) = l.borrow_mut().as_mut() {
                    v.push(sol.stats.n_working_set_changes);
                }
            });
        }
    }
}

#[cfg(test)]
mod issue1195_rank_test_agreement {
    //! gh#1195: when the sparse probe drops an equality row, the precedence
    //! re-selection keeps the equality and drops a bound instead — but it
    //! decides rank by its own, much tighter test, and keeps rows the probe
    //! calls dependent. When the KKT factorization calls them dependent too,
    //! no inertia shift can factor the set, and the solve used to end on an
    //! inertia-ladder error; the pivot loop now asks again at the probe's
    //! rank.
    //!
    //! The shape is pooling's: an equality row whose variables all sit at
    //! bounds except one, with a coefficient (`c`) between the two tests'
    //! floors, next to a row with a large entry that sets the probe's scale.
    use super::{
        LinearSolver, checked_independent_active_subset, independent_active_subset_any,
        independent_active_subset_at_probe_rank,
    };
    use crate::{HessianInertia, QpProblem};
    use pounce_feral::FeralSolverInterface;
    use pounce_linalg::triplet::{GenTMatrix, GenTMatrixSpace, SymTMatrix, SymTMatrixSpace};

    fn qp_with(c: f64, big: f64, f: impl FnOnce(&QpProblem)) {
        // Row 0: −0.6108 x₀ + c x₁ + x₂ + x₃ − x₄ = 1;  row 1: big·x₅ + x₁ = 1.
        let mut a = GenTMatrix::new(GenTMatrixSpace::new(
            2,
            6,
            vec![1, 1, 1, 1, 1, 2, 2],
            vec![1, 2, 3, 4, 5, 6, 2],
        ));
        a.set_values(&[-0.6108, c, 1.0, 1.0, -1.0, big, 1.0]);
        let h = SymTMatrix::new(SymTMatrixSpace::new(6, vec![], vec![]));
        let g = vec![0.0; 6];
        let (bl, bu) = (vec![1.0; 2], vec![1.0; 2]);
        let (xl, xu) = (vec![0.0; 6], vec![10.0; 6]);
        let qp = QpProblem {
            n: 6,
            m: 2,
            h: &h,
            g: &g,
            a: &a,
            bl: &bl,
            bu: &bu,
            xl: &xl,
            xu: &xu,
            hessian_inertia: HessianInertia::Psd,
        };
        f(&qp);
    }

    fn linsol() -> LinearSolver {
        LinearSolver::new(Box::new(FeralSolverInterface::new()))
    }

    #[test]
    fn the_reselection_keeps_no_more_rows_than_the_probe_found_independent() {
        for big in [10.0, 100.0, 1e3] {
            for c in [3e-9, 6.3e-9, 2e-8] {
                qp_with(c, big, |qp| {
                    let (cons, bounds) = ([0, 1], [0, 2, 3, 4]);
                    let (pc, pb) =
                        independent_active_subset_any(&mut linsol(), qp, &cons, &bounds).unwrap();
                    // Precondition: the probe calls the equality row dependent,
                    // which is what sends the selection to the re-selection.
                    if pc.contains(&0) {
                        return; // this (c, big) is outside the band; nothing to test
                    }
                    let rank = pc.len() + pb.len();
                    // The ordinary selection keeps them all, which is the
                    // set the factorization cannot pivot on.
                    let (oc, ob) =
                        checked_independent_active_subset(&mut linsol(), qp, &cons, &bounds)
                            .unwrap();
                    assert_eq!(oc.len() + ob.len(), 6, "big={big} c={c}: precondition");
                    let (kc, kb) =
                        independent_active_subset_at_probe_rank(&mut linsol(), qp, &cons, &bounds);
                    assert_eq!(kc, vec![0, 1], "big={big} c={c}: both equalities stay");
                    assert!(
                        kc.len() + kb.len() <= rank,
                        "big={big} c={c}: kept {kc:?} {kb:?}, the probe's rank is {rank}"
                    );
                });
            }
        }
    }

    #[test]
    fn the_band_is_reached() {
        // The test above returns early outside the band; it must not do so
        // everywhere, or it tests nothing.
        let mut reached = false;
        qp_with(3e-9, 10.0, |qp| {
            let (pc, _) =
                independent_active_subset_any(&mut linsol(), qp, &[0, 1], &[0, 2, 3, 4]).unwrap();
            reached = !pc.contains(&0);
        });
        assert!(
            reached,
            "the probe no longer calls row 0 dependent at c = 3e-9"
        );
    }
}

#[cfg(test)]
mod pivoted_rank_tests {
    use super::{LinearSolver, independent_active_rows_pivoted, independent_active_subset};
    use crate::{HessianInertia, QpProblem};
    use pounce_feral::FeralSolverInterface;
    use pounce_linalg::triplet::{GenTMatrix, GenTMatrixSpace, SymTMatrix, SymTMatrixSpace};

    /// A feasibility problem with these rows, those in `equality` with `bl == bu`.
    fn with_rows<T>(rows: &[Vec<f64>], equality: &[usize], f: impl FnOnce(&QpProblem) -> T) -> T {
        let (m, n) = (rows.len(), rows[0].len());
        let (mut ir, mut jc, mut v) = (vec![], vec![], vec![]);
        for (i, row) in rows.iter().enumerate() {
            for (j, &a) in row.iter().enumerate().filter(|(_, a)| **a != 0.0) {
                ir.push((i + 1) as i32);
                jc.push((j + 1) as i32);
                v.push(a);
            }
        }
        let mut a = GenTMatrix::new(GenTMatrixSpace::new(m as i32, n as i32, ir, jc));
        a.set_values(&v);
        let h = SymTMatrix::new(SymTMatrixSpace::new(n as i32, vec![], vec![]));
        let g = vec![0.0; n];
        let bl = vec![0.0; m];
        let mut bu = vec![1.0; m];
        equality.iter().for_each(|&i| bu[i] = 0.0);
        let (xl, xu) = (vec![0.0; n], vec![10.0; n]);
        f(&QpProblem {
            n,
            m,
            h: &h,
            g: &g,
            a: &a,
            bl: &bl,
            bu: &bu,
            xl: &xl,
            xu: &xu,
            hessian_inertia: HessianInertia::Psd,
        })
    }

    fn kept(rows: &[Vec<f64>], equality: &[usize], bounds: &[usize]) -> Option<Vec<usize>> {
        let all: Vec<usize> = (0..rows.len()).collect();
        with_rows(rows, equality, |qp| {
            independent_active_rows_pivoted(qp, &all, bounds)
        })
    }

    /// `−x_i + 4x_{i+1} − x_{i+2}`: the smallest singular value is about
    /// `3.7^−n`, and every pivot of an elimination in order is one.
    fn chain(n: usize) -> Vec<Vec<f64>> {
        let entry = |i: usize, j: usize| match j.wrapping_sub(i) {
            0 | 2 => -1.0,
            1 => 4.0,
            _ => 0.0,
        };
        (0..n)
            .map(|i| (0..n).map(|j| entry(i, j)).collect())
            .collect()
    }

    #[test]
    fn a_dependency_spread_along_a_chain_costs_one_row() {
        let rows = chain(30);
        assert_eq!(kept(&rows, &[], &[]).map(|k| k.len()), Some(29));
        // Precondition: what runs before it sees nothing wrong.
        let all: Vec<usize> = (0..30).collect();
        let first = with_rows(&rows, &[], |qp| {
            let mut linsol = LinearSolver::new(Box::new(FeralSolverInterface::new()));
            independent_active_subset(&mut linsol, qp, &all, &[])
        });
        assert_eq!(first.0.len(), 30);
        // A short one is only ill-conditioned: 3.7^-8 is 3e-5.
        assert_eq!(kept(&chain(8), &[], &[]).map(|k| k.len()), Some(8));
    }

    #[test]
    fn an_equality_row_is_dropped_only_for_another_one() {
        let rows = [vec![1.0, 1.0], vec![2.0, 2.0], vec![-3.0, -3.0]];
        assert_eq!(kept(&rows, &[1], &[]), Some(vec![1]));
        let one = kept(&rows, &[1, 2], &[]).unwrap();
        assert!(one == [1] || one == [2], "{one:?}");
    }

    #[test]
    fn rows_are_compared_where_no_bound_holds_the_variables() {
        // With `x₂` held the first two are parallel.
        let rows = [
            vec![1.0, 0.0, 0.0],
            vec![1.0, 0.0, 5.0],
            vec![0.0, 1.0, 0.0],
        ];
        assert_eq!(kept(&rows, &[], &[]), Some(vec![0, 1, 2]));
        assert_eq!(kept(&rows, &[], &[2]).map(|k| k.len()), Some(2));
        // Two equality rows are independent without the bound, so it is the
        // bound that has to go, and this function keeps them all.
        assert_eq!(kept(&rows, &[0, 1], &[2]), None);
        // Dependent without it too: one of them goes.
        let rows = [vec![1.0, 0.0, 5.0], vec![2.0, 0.0, 10.0]];
        assert_eq!(kept(&rows, &[0, 1], &[2]).map(|k| k.len()), Some(1));
    }

    #[test]
    fn a_working_set_too_large_for_it_is_left_alone() {
        // 1001² rows by columns, times 1001, is over the budget.
        let rows: Vec<Vec<f64>> = (0..1001)
            .map(|i| (0..1001).map(|j| f64::from(u8::from(i == j))).collect())
            .collect();
        assert_eq!(kept(&rows, &[], &[]), None);
    }
}

#[cfg(test)]
mod issue1042_elastic_accounting_tests {
    //! gh#1042: a solve that recovers through the l1-elastic phase-1 reports
    //! the work of every pass it ran — phase-1, the convex feasibility passes,
    //! the Farkas probe and every recovery re-solve — not just the pass whose
    //! point it returns. `convex_qp_share1b` under `qp-active-set` reported
    //! 2004 working-set changes for 4125 done.
    //!
    //! The oracle is [`super::pass_ledger`], which records each warm inner
    //! pass where it returns, independently of the sums under test.
    use super::{ParametricActiveSetSolver, pass_ledger};
    use crate::QpSolver;
    use crate::{HessianInertia, QpOptions, QpProblem, QpStatus};
    use pounce_common::types::Number;
    use pounce_feral::FeralSolverInterface;
    use pounce_linalg::triplet::{GenTMatrix, GenTMatrixSpace, SymTMatrix, SymTMatrixSpace};

    const INF: Number = 1e20;

    /// gh#991's sliver: `x₀ + 2x₁ ≤ 2` and `x₀ + 2x₁ ≥ 2 + ε` on free
    /// variables, so elastic phase-1 ends with residual slacks and the whole
    /// infeasible branch runs: feasibility passes, recoveries, Farkas.
    fn solve_sliver(opts: &QpOptions) -> (crate::QpSolution, Vec<u32>) {
        let mut h = SymTMatrix::new(SymTMatrixSpace::new(2, vec![1, 2, 2], vec![1, 1, 2]));
        h.set_values(&[2.0, 1.0, 2.0]);
        let mut a = GenTMatrix::new(GenTMatrixSpace::new(
            2,
            2,
            vec![1, 1, 2, 2],
            vec![1, 2, 1, 2],
        ));
        a.set_values(&[1.0, 2.0, -1.0, -2.0]);
        let g = [-1.0, 2.0];
        let (bl, bu) = ([-INF, -INF], [2.0, -(2.0 + 1e-5)]);
        let (xl, xu) = ([-INF, -INF], [INF, INF]);
        let qp = QpProblem {
            n: 2,
            m: 2,
            h: &h,
            g: &g,
            a: &a,
            bl: &bl,
            bu: &bu,
            xl: &xl,
            xu: &xu,
            hessian_inertia: HessianInertia::Psd,
        };
        let mut solver = ParametricActiveSetSolver::new(Box::new(FeralSolverInterface::new()));
        pass_ledger::start();
        let sol = solver.solve(&qp, None, opts).expect("solve");
        (sol, pass_ledger::take())
    }

    #[test]
    fn an_infeasible_phase1_reports_every_pass_it_ran() {
        for schur in [false, true] {
            let opts = QpOptions {
                use_schur_updates: schur,
                use_homotopy: false,
                ..QpOptions::default()
            };
            let (sol, passes) = solve_sliver(&opts);
            assert_eq!(sol.status, QpStatus::Infeasible, "schur={schur}");
            assert!(sol.stats.used_phase1, "schur={schur}");
            // Phase-1 plus at least one more pass, or this fixture is not
            // reaching the branch the test is about.
            assert!(passes.len() >= 2, "schur={schur}: passes {passes:?}");
            let total: u32 = passes.iter().sum();
            assert!(
                total > passes[0],
                "schur={schur}: only phase-1 did any work ({passes:?}), so the \
                 test cannot tell its count from the sum"
            );
            assert_eq!(
                sol.stats.n_working_set_changes, total,
                "schur={schur}: reported {} for passes {passes:?}",
                sol.stats.n_working_set_changes
            );
        }
    }
}

#[cfg(test)]
mod last_steps_tests {
    //! How a pass ends: which steps are round-off, and that the polish lasts.
    //! Each of these made Maros-Meszaros models take several times the work.
    use super::*;
    use pounce_feral::FeralSolverInterface;
    use pounce_linalg::triplet::{GenTMatrix, GenTMatrixSpace, SymTMatrix, SymTMatrixSpace};

    /// `min ½h‖x‖² + gᵀx` over `x ≥ 0` with the equality rows `a x = b`, a list
    /// of `(row, column, value)`.
    fn with_qp<R>(
        h: Number,
        g: &[Number],
        a: &[(i32, i32, Number)],
        b: &[Number],
        f: impl FnOnce(&QpProblem) -> R,
    ) -> R {
        let (n, m) = (g.len(), b.len());
        let diag: Vec<i32> = (1..=n as i32).collect();
        let mut hess = SymTMatrix::new(SymTMatrixSpace::new(n as i32, diag.clone(), diag));
        hess.set_values(&vec![h; n]);
        let mut rows = GenTMatrix::new(GenTMatrixSpace::new(
            m as i32,
            n as i32,
            a.iter().map(|e| e.0).collect(),
            a.iter().map(|e| e.1).collect(),
        ));
        rows.set_values(&a.iter().map(|e| e.2).collect::<Vec<_>>());
        f(&QpProblem {
            n,
            m,
            h: &hess,
            g,
            a: &rows,
            bl: b,
            bu: b,
            xl: &vec![0.0; n],
            xu: &vec![1e20; n],
            hessian_inertia: HessianInertia::Psd,
        })
    }

    /// A cost of 1e6 on a variable held at its bound says nothing about the
    /// slope along a step that leaves it there.
    #[test]
    fn a_held_penalty_does_not_make_a_step_flat() {
        with_qp(0.0, &[-1e-8, 1e6], &[], &[], |qp| {
            let mut working = WorkingSet::cold(2, 0);
            working.bounds[1] = BoundStatus::AtLower;
            let p = [1.0, 0.0];
            let (kind, slope) =
                judge_step(qp, &working, &[0.0; 2], &p, &[0.0, -1e6], 1e-8, None, 1e-9);
            assert_eq!(kind, StepKind::Descent, "slope {slope:e}");
        });
    }

    /// The other branch: with no cost on what moves, two multipliers of 1e6
    /// that cancel but for their last digit are no gradient.
    #[test]
    fn round_off_in_the_multipliers_is_no_descent() {
        let a = [(1, 1, 1.0), (2, 1, 1.0)];
        with_qp(0.0, &[0.0; 4], &a, &[0.0; 2], |qp| {
            let mut working = WorkingSet::cold(4, 2);
            working.constraints.fill(ConsStatus::Equality);
            let lambda = [1e6, -(1e6_f64.next_up()), 0.0, 0.0, 0.0, 0.0];
            let p = [1e-2, 0.0, 0.0, 0.0];
            let (kind, slope) = judge_step(qp, &working, &[0.0; 4], &p, &lambda, 1e-8, None, 1e-9);
            assert!(slope < 0.0, "no round-off to judge: slope {slope:e}");
            assert_eq!(kind, StepKind::RoundOff, "slope {slope:e}");
        });
    }

    /// A pass of the feasibility phase that starts 1e-3 off its row ends on it.
    /// The polish put it there, and the pin repair then took it back.
    #[test]
    fn a_pin_repair_does_not_undo_the_polish() {
        with_qp(1.0, &[0.0; 2], &[(1, 1, 1.0), (1, 2, 1.0)], &[1.0], |qp| {
            let mut working = WorkingSet::cold(2, 1);
            working.constraints[0] = ConsStatus::Equality;
            let start = QpWarmStart {
                x: vec![0.5005; 2],
                lambda_g: vec![0.0],
                lambda_x: vec![0.0; 2],
                working,
            };
            let mut solver = ParametricActiveSetSolver::new(Box::new(FeralSolverInterface::new()));
            solver.pin_repair = true;
            let opts = QpOptions {
                use_schur_updates: true,
                ..QpOptions::default()
            };
            let sol = solver
                .solve_general_schur(qp, Some(&start), &opts)
                .expect("solve");
            assert_eq!(sol.status, QpStatus::Optimal);
            let off = (sol.x[0] + sol.x[1] - 1.0).abs();
            assert!(off < 1e-12, "{off:e} off the row at {:?}", sol.x);
        });
    }

    /// A step solved to move a row by 2 and a bound by -1 has to do that, and
    /// one along a dependent set's kernel does not.
    #[test]
    fn a_repair_step_is_held_to_its_target() {
        with_qp(1.0, &[0.0; 2], &[(1, 1, 3.0), (1, 2, 1.0)], &[0.0], |qp| {
            let mut working = WorkingSet::cold(2, 1);
            working.constraints[0] = ConsStatus::Equality;
            working.bounds[1] = BoundStatus::AtLower;
            let target = [2.0, 0.0, -1.0];
            let meets = |p: [Number; 2], target| {
                meets_active_rows(qp, &working, &p, &a_times_x(qp.a, &p, 1), target, 1e-6)
            };
            assert!(meets([1.0, -1.0], Some(&target[..])));
            assert!(!meets([1.0, -1.0], None), "the target is not used");
            assert!(!meets([1.1, -1.0], Some(&target[..])), "off the row");
            assert!(
                !meets([1.0 + 0.1 / 3.0, -1.1], Some(&target[..])),
                "off the bound"
            );
        });
    }
}

#[cfg(test)]
pub(crate) mod issue1076_tests {
    //! gh#1076: the three defects on QGFRDXPN's failing path under
    //! `qp-active-set`, each pinned on a constructed problem. None of them is
    //! reached by the Maros-Meszaros corpus under the shipped prune cap, so
    //! these are the only tests that execute them.
    use super::*;
    use pounce_feral::FeralSolverInterface;
    use pounce_linalg::triplet::{GenTMatrix, GenTMatrixSpace, SymTMatrix, SymTMatrixSpace};
    use pounce_linsol::{EMatrixFormat, ESymSolverStatus, SparseSymLinearSolverInterface};
    use std::cell::Cell;
    use std::rc::Rc;

    thread_local! {
        static BUDGET: Cell<Option<u32>> = const { Cell::new(None) };
    }

    /// The rank-repair budget a Schur pass starts with, when a test set one.
    pub(crate) fn budget_override() -> Option<u32> {
        BUDGET.with(Cell::get)
    }

    /// `n = 2`, `H = I`, `g = (−1, −1)`, one row `x₀ + x₁ ≤ 0.5`, `x ≥ 0`.
    /// The unconstrained minimizer `(1, 1)` violates the row, so a pass
    /// started at the origin with nothing active adds the row.
    fn one_row_qp<R>(f: impl FnOnce(&QpProblem) -> R) -> R {
        let mut a = GenTMatrix::new(Rc::clone(&GenTMatrixSpace::new(
            1,
            2,
            vec![1, 1],
            vec![1, 2],
        )));
        a.set_values(&[1.0, 1.0]);
        let mut h = SymTMatrix::new(SymTMatrixSpace::new(2, vec![1, 2], vec![1, 2]));
        h.set_values(&[1.0, 1.0]);
        let g = vec![-1.0, -1.0];
        let (bl, bu) = (vec![-1e20], vec![0.5]);
        let (xl, xu) = (vec![0.0, 0.0], vec![1e20, 1e20]);
        let qp = QpProblem {
            n: 2,
            m: 1,
            h: &h,
            g: &g,
            a: &a,
            bl: &bl,
            bu: &bu,
            xl: &xl,
            xu: &xu,
            hessian_inertia: HessianInertia::Psd,
        };
        f(&qp)
    }

    fn origin_start() -> QpWarmStart {
        QpWarmStart {
            x: vec![0.0, 0.0],
            lambda_g: vec![0.0],
            lambda_x: vec![0.0, 0.0],
            working: WorkingSet::cold(2, 1),
        }
    }

    fn reset_every_change() -> QpOptions {
        QpOptions {
            use_schur_updates: true,
            max_schur_updates_before_refactor: 1,
            ..QpOptions::default()
        }
    }

    // ---- fix 3: phase-1 feasibility checks the rows, not only the slacks ----

    /// A phase-1 point whose elastic slacks are all zero but which violates an
    /// original row must not be called feasible. `ElasticReformulation::
    /// is_feasible` alone (the pre-gh#1076 test) says it is: that is the
    /// QGFRDXPN phase-1 point, with every slack at zero and the rows off by
    /// 5.2e4. Mutation-checked: with the row check removed from
    /// `elastic_point_is_feasible` the second assertion fails.
    #[test]
    fn zero_slacks_with_violated_rows_are_not_feasible() {
        one_row_qp(|qp| {
            let reform = crate::elastic::ElasticReformulation::build(qp, 1e6);
            let mut x_aug = vec![0.0; reform.n_aug];
            // x₀ + x₁ = 2 against the row's upper bound 0.5; slacks stay 0.
            x_aug[0] = 1.0;
            x_aug[1] = 1.0;
            assert!(
                reform.is_feasible(&x_aug, 1e-9),
                "fixture: the slack-only test calls this point feasible"
            );
            assert!(
                !elastic_point_is_feasible(&reform, qp, &x_aug, 1e-9),
                "zero slacks at a point that violates its row are not feasibility"
            );
            // Control: a point that does satisfy the row is still feasible.
            x_aug[0] = 0.25;
            x_aug[1] = 0.25;
            assert!(elastic_point_is_feasible(&reform, qp, &x_aug, 1e-9));
        });
    }

    // ---- fix 1: the stationarity prune's cycle guard ----

    /// The same working set met `CYCLE_REPEAT_LIMIT` times, with the
    /// objective drifting only at round-off between visits, closes the cycle.
    /// That drift is what the main guard's bit-for-bit comparison reset on
    /// QGFRDXPN (about 50 ulps of 1.17e11). Mutation-checked: with
    /// `same_to_roundoff` replaced by `==` this fails.
    #[test]
    fn a_prune_cycle_at_a_roundoff_drifting_objective_closes() {
        let base = 1.169_328_133_459_321_9e11;
        let ulp = base * Number::EPSILON;
        let mut guard = PruneCycleGuard::default();
        let drift = [0.0, 30.0, -12.0, 45.0, 3.0];
        for (k, d) in drift.iter().enumerate() {
            let closed = guard.closes(base + d * ulp, 0xC0FFEE);
            assert_eq!(
                closed,
                k + 1 == CYCLE_REPEAT_LIMIT as usize,
                "visit {k}: closes on the CYCLE_REPEAT_LIMIT-th visit only"
            );
        }
    }

    /// Real progress between visits, or a different working set, is not a
    /// cycle: the guard must not end a pass that is getting somewhere.
    #[test]
    fn a_moving_objective_or_new_sets_do_not_close() {
        let mut guard = PruneCycleGuard::default();
        for k in 0..3 * CYCLE_REPEAT_LIMIT {
            let obj = 100.0 - 1e-6 * Number::from(k);
            assert!(!guard.closes(obj, 7), "objective moved at visit {k}");
        }
        let mut guard = PruneCycleGuard::default();
        for k in 0..3 * CYCLE_REPEAT_LIMIT {
            assert!(!guard.closes(5.0, u64::from(k)), "new set at visit {k}");
        }
    }

    // ---- fix 2: an exhausted rank-repair budget ends the pass ----

    /// Delegates to FERAL, but every *fresh* factorization after the first
    /// `ok` reports the KKT singular: a backend that turns every mid-pass
    /// reset into a recoverable failure.
    struct SingularAfter {
        inner: FeralSolverInterface,
        ok: usize,
        factored: usize,
    }

    impl SparseSymLinearSolverInterface for SingularAfter {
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
            rhs_vals: &mut [Number],
            check_neg_evals: bool,
            number_of_neg_evals: Index,
        ) -> ESymSolverStatus {
            if new_matrix {
                self.factored += 1;
                if self.factored > self.ok {
                    return ESymSolverStatus::Singular;
                }
            }
            self.inner.multi_solve(
                new_matrix,
                ia,
                ja,
                nrhs,
                rhs_vals,
                check_neg_evals,
                number_of_neg_evals,
            )
        }
        fn number_of_neg_evals(&self) -> Index {
            self.inner.number_of_neg_evals()
        }
        fn increase_quality(&mut self) -> bool {
            self.inner.increase_quality()
        }
        fn provides_inertia(&self) -> bool {
            self.inner.provides_inertia()
        }
        fn matrix_format(&self) -> EMatrixFormat {
            self.inner.matrix_format()
        }
    }

    fn singular_after_first() -> ParametricActiveSetSolver {
        ParametricActiveSetSolver::new(Box::new(SingularAfter {
            inner: FeralSolverInterface::new(),
            ok: 1,
            factored: 0,
        }))
    }

    /// A Schur pass whose mid-pass reset fails with the rank-repair budget
    /// already spent ends `MaxIter` at its current, feasible iterate. It used
    /// to propagate the backend's singular-KKT error, which ended the whole
    /// attempt (QGFRDXPN's elastic phase-1, `ErrorInStepComputation`).
    /// Mutation-checked: with `reset_failure_ends_pass` returning `false` the
    /// pass returns `Err(LinearSolverFailure)` and this fails.
    #[test]
    fn an_exhausted_repair_budget_ends_the_pass_as_max_iter() {
        one_row_qp(|qp| {
            let mut solver = singular_after_first();
            BUDGET.with(|b| b.set(Some(0)));
            let out = solver.solve_general_schur(qp, Some(&origin_start()), &reset_every_change());
            BUDGET.with(|b| b.set(None));
            let sol = out.expect("an exhausted budget is a limit, not a hard error");
            assert_eq!(sol.status, QpStatus::MaxIter);
            assert!(point_is_feasible(qp, &sol.x, 1e-9), "x = {:?}", sol.x);
        });
    }

    /// Control for the fixture above: with budget left, the same backend's
    /// failure is not swallowed. The repair finds nothing dependent to drop
    /// (one row on two variables), so the error still propagates.
    #[test]
    fn a_reset_failure_with_budget_left_still_propagates() {
        one_row_qp(|qp| {
            let mut solver = singular_after_first();
            let out = solver.solve_general_schur(qp, Some(&origin_start()), &reset_every_change());
            assert!(
                matches!(&out, Err(e) if e.is_recoverable_factorization_failure()),
                "{out:?}"
            );
        });
    }

    #[test]
    fn only_a_recoverable_failure_with_no_budget_ends_the_pass() {
        let singular = QpError::LinearSolverFailure("KKT matrix is singular".into());
        let other = QpError::LinearSolverFailure("backend fatal".into());
        assert!(reset_failure_ends_pass(&singular, 0));
        assert!(!reset_failure_ends_pass(&singular, 1));
        assert!(!reset_failure_ends_pass(&other, 0));
    }
}

#[cfg(test)]
mod row_scaled_feasibility_tests {
    //! gh#1219 §3.3: the pinned-hint repair (`violated_inactive`) and the
    //! post-solve audit judge a row against its own scale, as
    //! `point_is_feasible_scaled` does, not against an absolute `feas_tol`.
    use super::*;
    use pounce_linalg::triplet::{GenTMatrix, GenTMatrixSpace, SymTMatrix, SymTMatrixSpace};
    use std::rc::Rc;

    /// Two rows, `1e5·x₀ + 1e5·x₁ ≥ 2e8` (terms ~1e8) and `x₀ − x₁ ≥ 0`,
    /// evaluated at `x` with row 0 off by `miss`.
    fn check(miss: Number, row0_active: bool) -> Option<(usize, usize)> {
        let mut a = GenTMatrix::new(Rc::clone(&GenTMatrixSpace::new(
            2,
            2,
            vec![1, 1, 2, 2],
            vec![1, 2, 1, 2],
        )));
        a.set_values(&[1e5, 1e5, 1.0, -1.0]);
        let h = SymTMatrix::new(SymTMatrixSpace::new(2, Vec::new(), Vec::new()));
        let g = [0.0; 2];
        let (bl, bu) = ([2e8, 0.0], [1e20, 1e20]);
        let (xl, xu) = ([-1e20; 2], [1e20; 2]);
        let qp = QpProblem {
            n: 2,
            m: 2,
            h: &h,
            g: &g,
            a: &a,
            bl: &bl,
            bu: &bu,
            xl: &xl,
            xu: &xu,
            hessian_inertia: HessianInertia::Psd,
        };
        // x₀ = x₁ = 1000 − δ puts row 0 at 2e8 − 2e5·δ.
        let d = miss / 2e5;
        let x = [1000.0 - d, 1000.0 - d];
        let mut w = WorkingSet::cold(2, 2);
        if row0_active {
            w.constraints[0] = ConsStatus::AtLower;
        }
        violated_inactive(&qp, &x, &w, 1e-9).map(|(c, b)| (c.len(), b.len()))
    }

    /// Round-off branch: a residual of 3e-8 on a row whose terms are 1e8 is
    /// ~1e-16 relative. Active, it used to make the repair give up (`None`);
    /// inactive, it was pinned for nothing.
    #[test]
    fn round_off_on_a_large_row_is_not_a_violation() {
        assert_eq!(check(3e-8, true), Some((0, 0)));
        assert_eq!(check(3e-8, false), Some((0, 0)));
    }

    /// Violation branch: a miss well above the row's scale (1e-9 · 2e8 =
    /// 0.2) is still reported, and an active row so violated still declines.
    #[test]
    fn a_real_miss_on_a_large_row_is_still_a_violation() {
        assert_eq!(check(10.0, false), Some((1, 0)));
        assert_eq!(check(10.0, true), None);
    }
}

/// The inertia-shift warm start (`deadline::last_inertia_rung`). Every case
/// factors `H = diag(1, −λ)` with no constraints, so `δ > λ` is exactly what
/// the ladder needs and `λ` picks the rung it must reach: λ = 1 needs rung 5
/// (δ = 100; δ = 1 leaves `H + δI` singular), λ = 1e-5 needs rung 2 (δ = 1e-4).
#[cfg(test)]
mod inertia_warm_start_tests {
    use super::ParametricActiveSetSolver;
    use crate::kkt::KktTriplet;
    use crate::options::QpOptions;
    use pounce_feral::FeralSolverInterface;

    fn kkt(lambda: f64) -> KktTriplet {
        KktTriplet {
            dim: 2,
            irn: vec![1, 2],
            jcn: vec![1, 2],
            vals: vec![1.0, -lambda],
        }
    }

    /// One ladder call: the shift it settled on, the factorizations it spent,
    /// and the solution bits it wrote into the right-hand side.
    fn ladder_with(
        s: &mut ParametricActiveSetSolver,
        lambda: f64,
        opts: &QpOptions,
    ) -> (f64, u64, Vec<u64>) {
        let before = s.linsol_time_split();
        let mut rhs = vec![1.0, 1.0];
        let delta = s
            .factorize_with_inertia_control(kkt(lambda), &mut rhs, 0, 2, opts)
            .expect("the ladder reaches a PD shift");
        let spent = s.linsol_time_split().since(&before).n_factor;
        (delta, spent, rhs.iter().map(|v| v.to_bits()).collect())
    }

    /// The SQP's step-QP options, which turn the warm start on.
    fn ladder(s: &mut ParametricActiveSetSolver, lambda: f64) -> (f64, u64, Vec<u64>) {
        ladder_with(s, lambda, &QpOptions::sqp_subproblem())
    }

    /// The ladder's δ is `1e-8 · 100^k` by repeated multiplication, so rung 5
    /// is `99.99999999999999`, not `100`.
    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-12 * b.abs().max(1.0)
    }

    fn solver() -> ParametricActiveSetSolver {
        ParametricActiveSetSolver::new(Box::new(FeralSolverInterface::new()))
    }

    /// The case it exists for: the same indefinite KKT, factored again in the
    /// same solve, costs the unshifted attempt, the rung below and the rung
    /// that works (3) instead of the whole climb (7), and lands on the same
    /// shift with a bit-identical solution, because the skipped rungs' shifts
    /// are replayed rather than jumped over.
    #[test]
    fn a_repeat_starts_one_rung_below_and_matches_the_cold_ladder_bit_for_bit() {
        let opts = QpOptions::default();
        let _scope = crate::deadline::enter(&opts);
        let mut s = solver();
        let (d1, n1, x1) = ladder(&mut s, 1.0);
        assert!(
            close(d1, 100.0) && n1 == 7,
            "cold: unshifted + rungs 0..=5: {d1} {n1}"
        );
        let (d2, n2, x2) = ladder(&mut s, 1.0);
        assert!(
            d2.to_bits() == d1.to_bits() && n2 == 3,
            "warm: unshifted + rungs 4, 5: {d2} {n2}"
        );
        assert_eq!(x1, x2, "the warm factor must be the cold factor");
    }

    /// The other branch: when the needed shift falls, the start comes down one
    /// rung per call. It can therefore return a larger shift than the cold
    /// ladder would for a few calls (here δ = 1 and 0.01 where cold says
    /// 1e-4), and never one that fails: each rung it returns factored with
    /// the right inertia.
    #[test]
    fn a_falling_shift_is_tracked_down_one_rung_per_call() {
        let opts = QpOptions::default();
        let _scope = crate::deadline::enter(&opts);
        let mut s = solver();
        assert!(close(ladder(&mut s, 1.0).0, 100.0));
        let walk: Vec<f64> = (0..4).map(|_| ladder(&mut s, 1e-5).0).collect();
        let want = [1.0, 1e-2, 1e-4, 1e-4];
        assert!(walk.iter().zip(want).all(|(&a, b)| close(a, b)), "{walk:?}");
        let mut cold = solver();
        assert!(close(ladder(&mut cold, 1e-5).0, 1e-4), "cold reference");
    }

    /// A positive-definite matrix is factored unshifted whatever the memory
    /// says: the unshifted attempt always runs first. And doing so clears
    /// the memory, so the next indefinite matrix climbs from the bottom.
    #[test]
    fn memory_never_shifts_a_matrix_that_factors_unshifted() {
        let opts = QpOptions::default();
        let _scope = crate::deadline::enter(&opts);
        let mut s = solver();
        assert!(close(ladder(&mut s, 1.0).0, 100.0));
        assert_eq!(ladder(&mut s, -1.0).0, 0.0, "diag(1, 1) needs no shift");
        let (d, n, _) = ladder(&mut s, 1e-5);
        assert!(close(d, 1e-4) && n == 4, "cold again: {d} {n}");
    }

    /// Outside a top-level solve's scope nothing is remembered, and the
    /// memory dies with the scope: a new solve starts cold.
    #[test]
    fn the_memory_lives_exactly_one_top_level_solve() {
        let mut s = solver();
        assert_eq!(ladder(&mut s, 1.0).1, 7);
        assert_eq!(ladder(&mut s, 1.0).1, 7, "no scope, no memory");
        let opts = QpOptions::default();
        {
            let _scope = crate::deadline::enter(&opts);
            assert_eq!(ladder(&mut s, 1.0).1, 7);
            assert_eq!(ladder(&mut s, 1.0).1, 3);
        }
        let _scope = crate::deadline::enter(&opts);
        assert_eq!(ladder(&mut s, 1.0).1, 7, "a new solve starts cold");
    }

    /// Off by default, and so on the convex `qp-active-set` engine: every call
    /// climbs from the bottom as it always did, in a scope or not.
    #[test]
    fn the_default_options_keep_the_cold_ladder() {
        let opts = QpOptions::default();
        assert!(!opts.inertia_warm_start && QpOptions::sqp_subproblem().inertia_warm_start);
        let _scope = crate::deadline::enter(&opts);
        let mut s = solver();
        assert_eq!(ladder_with(&mut s, 1.0, &opts).1, 7);
        assert_eq!(ladder_with(&mut s, 1.0, &opts).1, 7);
    }
}
