//! Full-space PD system solver — port of
//! `Algorithm/IpPDFullSpaceSolver.{hpp,cpp}`.
//!
//! Iterative refinement on the FULL 8-block primal-dual KKT system,
//! driving the augmented-system solver repeatedly. See
//! `KKT_SYSTEM.md` §5 for the refinement-quit criteria. The outer
//! loop alternates between back-solves and quality escalation
//! (`AugSystemSolver::increase_quality()` and `pretend_singular`).

use crate::ipopt_cq::IpoptCqHandle;
use crate::ipopt_data::IpoptDataHandle;
use crate::ipopt_nlp::IpoptNlp;
use crate::iterates_vector::{IteratesVector, IteratesVectorMut};
use crate::kkt::aug_system_solver::{AugSysCoeffs, AugSysRhs, AugSysSol, AugSystemSolver};
use crate::kkt::pd_system_solver::PdSystemSolver;
use crate::kkt::perturbation_handler::{IpoptDataSink, PdPerturbationHandler};
use pounce_common::tagged::Tag;
use pounce_common::types::{Index, Number};
use pounce_common::utils::{cpu_time, wallclock_time};
use pounce_linalg::dense_vector::DenseVector;
use pounce_linalg::expansion_matrix::ExpansionMatrix;
use pounce_linalg::{Matrix, SymMatrix, Vector};
use pounce_linsol::ESymSolverStatus;
use std::cell::{Cell, RefCell};
use std::rc::Rc;

/// Barrier-diagonal replacements for one
/// [`PdFullSpaceSolver::solve_with_sigma`] call. `None` on a side means
/// "use the calculated quantity", so [`Self::default`] is exactly
/// [`PdFullSpaceSolver::solve`].
///
/// The two blocks travel together because they answer the same question
/// about the same iterate — how stiffly the barrier holds each active
/// bound — and a caller that corrects one and not the other leaves the
/// factor describing a point that is half in one frame and half in the
/// other.
#[derive(Default, Clone)]
pub struct SigmaOverride {
    /// Replacement for `cq.curr_sigma_x()`: the variable-bound
    /// contribution to the `x` diagonal.
    pub x: Option<Rc<dyn Vector>>,
    /// Replacement for `cq.curr_sigma_s()`: the inequality-row-bound
    /// contribution to the `s` diagonal.
    pub s: Option<Rc<dyn Vector>>,
}

pub struct PdFullSpaceSolver {
    aug_solver: Box<dyn AugSystemSolver>,
    perturb: Rc<RefCell<PdPerturbationHandler>>,
    pub min_refinement_steps: Index,
    pub max_refinement_steps: Index,
    pub residual_ratio_max: Number,
    pub residual_ratio_singular: Number,
    pub residual_improvement_factor: Number,
    /// Negative-curvature test tolerance (`neg_curv_test_tol_`, α_n in
    /// Zavala & Chiang 2014). Zero — upstream's `RegisterOptions`
    /// default — keeps the inertia check and disables the heuristic.
    /// Positive turns the inertia check off and instead accepts a
    /// factorization whose inertia is wrong only when the computed
    /// direction passes the curvature test in [`Self::solve_once`]
    /// (`IpPDFullSpaceSolver.cpp:592-634`).
    pub neg_curv_test_tol: Number,
    /// `neg_curv_test_reg_` — include the primal regularization
    /// δ_x‖dx‖² + δ_s‖ds‖² in the curvature test. Upstream's
    /// `RegisterOptions` default is `yes`; `no` reproduces the original
    /// Ipopt form that ignores it. Only read when
    /// `neg_curv_test_tol > 0`.
    pub neg_curv_test_reg: bool,
    /// Mirrors `augsys_improved_`. Set by quality-escalation; cleared
    /// each time the cached aug-system data changes.
    augsys_improved: bool,
    /// Count of *successful* `AugSystemSolver::increase_quality()` calls
    /// — escalations the backend accepted, i.e. exactly the ones that
    /// print a `q` in the info-string column. Shared with the owning
    /// [`crate::application::IpoptApplication`] and with the restoration
    /// sub-solve's own `PdFullSpaceSolver`, so the tally spans one whole
    /// solve rather than one algorithm instance (gh#857): the exact leg
    /// of `square_flowsheet_resto` escalates once in the main loop and
    /// once inside restoration, and a main-loop-only count would report
    /// half of what rerouted the solve.
    ///
    /// Counts *pounce-side decisions*, not backend escalations. The two
    /// differ: `LowRankAugSystemSolver::increase_quality` escalates its
    /// inner and bypass backends per call by design, so a FERAL-side
    /// tally reads about double this one. The decision is the number a
    /// reader — and the second-opinion gate — is here for.
    quality_escalations: Rc<Cell<u64>>,
    /// Mirrors upstream's `dummy_cache_` hit/miss. `false` ⇒ the next
    /// `solve_once` is operating on a *new* augmented matrix and must
    /// run the `ConsiderNewSystem` + perturbation-escalation path;
    /// `true` ⇒ the matrix is identical to the previous successful
    /// `solve_once`, so we can reuse `CurrentPerturbation` and just do
    /// a single back-solve (the iterative-refinement / quality-retry
    /// re-call path). Reset to `false` at the start of every outer
    /// `solve()` invocation since each outer iter delivers a fresh
    /// matrix from the algorithm's perspective.
    matrix_considered: bool,
    /// Tags of the 13 dependencies (W, J_c, J_d, z_L, z_U, v_L, v_U,
    /// slack_x_L, slack_x_U, slack_s_L, slack_s_U, sigma_x, sigma_s)
    /// at the time `matrix_considered` was last set to `true`. Mirrors
    /// upstream's `dummy_cache_` keyed on the same 13 `TaggedObject`s
    /// (`IpPDFullSpaceSolver.cpp:430-448`). Reset to `None` whenever
    /// any tag changes.
    last_dep_tags: Option<[Tag; 13]>,
    last_status: Option<ESymSolverStatus>,
    /// Worst-case wall / CPU seconds observed for a single augmented-
    /// system *factorization* over this solver's lifetime (pounce#254).
    /// `0` until the first factorization completes. Consumed by
    /// [`Self::predict_factor_overshoot`] to refuse starting a
    /// factorization the remaining time budget cannot cover — the
    /// proactive complement to [`deadline_exceeded`]'s reactive abort.
    /// Only the true factorization path (`aug_solver.solve`) updates
    /// these; the cheap cached back-solve / iterative-refinement
    /// re-solves are excluded so a refinement sweep never inflates the
    /// estimate.
    max_factor_wall: Number,
    max_factor_cpu: Number,
}

/// Fraction of the total time budget a single factorization must reach
/// before the predictive guard ([`PdFullSpaceSolver::predict_factor_overshoot`])
/// will refuse to start another (pounce#254). Below this the guard is a
/// no-op, so a solve whose factorizations are a small slice of the budget
/// — and might be one iteration from converging — is never cut short; the
/// guard engages only in the "one factorization is a large chunk of the
/// whole budget" regime the issue is about.
const FACTOR_OVERSHOOT_BUDGET_FRACTION: Number = 0.5;

/// Curvature per unit length, in magnitude, below which a step is refused
/// when the inertia count that should vouch for it is noise (gh#1460). The
/// upper end of the range recommended for `neg_curv_test_tol`.
const NOISE_MATCH_CURV_TOL: Number = 1e-11;

impl PdFullSpaceSolver {
    /// The inertia-correction handler this solver escalates through.
    ///
    /// It carries state from one factorization to the next: the last
    /// accepted `delta_x` seeds the next trial. A caller that factors a
    /// matrix which is not the algorithm's own saves the handler first and
    /// puts it back after, or the excursion seeds every later factorization
    /// (gh#1444).
    pub fn perturbation_handler(&self) -> Rc<RefCell<PdPerturbationHandler>> {
        Rc::clone(&self.perturb)
    }

    pub fn new(
        aug_solver: Box<dyn AugSystemSolver>,
        perturb: Rc<RefCell<PdPerturbationHandler>>,
    ) -> Self {
        Self {
            aug_solver,
            perturb,
            // Defaults from `IpPDFullSpaceSolver.cpp:RegisterOptions`.
            min_refinement_steps: 1,
            max_refinement_steps: 10,
            residual_ratio_max: 1e-10,
            residual_ratio_singular: 1e-5,
            residual_improvement_factor: 0.999_999_999,
            neg_curv_test_tol: 0.0,
            neg_curv_test_reg: true,
            augsys_improved: false,
            quality_escalations: Rc::new(Cell::new(0)),
            matrix_considered: false,
            last_dep_tags: None,
            last_status: None,
            max_factor_wall: 0.0,
            max_factor_cpu: 0.0,
        }
    }

    pub fn aug_solver(&self) -> &dyn AugSystemSolver {
        &*self.aug_solver
    }

    pub fn aug_solver_mut(&mut self) -> &mut dyn AugSystemSolver {
        &mut *self.aug_solver
    }

    /// Ask the backend to escalate, recording the answer.
    ///
    /// The single place `increase_quality()` is called from, so the
    /// tally cannot drift from the `augsys_improved` flag or from the
    /// `q` info-string the two historical call sites both emit.
    /// Returns what the backend returned.
    fn escalate_aug_quality(&mut self) -> bool {
        let improved = self.aug_solver.increase_quality();
        if improved {
            self.quality_escalations
                .set(self.quality_escalations.get().saturating_add(1));
        }
        self.augsys_improved = improved;
        improved
    }

    /// Successful quality escalations recorded so far — see
    /// [`Self::quality_escalations`](#structfield.quality_escalations)
    /// for what is and is not counted.
    pub fn quality_escalations(&self) -> u64 {
        self.quality_escalations.get()
    }

    /// Share this solver's escalation tally with `counter`, so a
    /// restoration sub-solve's escalations land in the same total as the
    /// main loop's. Any count already recorded here is folded in, which
    /// makes the call order-independent; in practice it is made at build
    /// time, before the first solve.
    pub fn set_quality_escalation_counter(&mut self, counter: Rc<Cell<u64>>) {
        counter.set(counter.get().saturating_add(self.quality_escalations.get()));
        self.quality_escalations = counter;
    }

    /// Replace the underlying [`AugSystemSolver`] by passing the
    /// existing one through the supplied wrapper closure. Used by the
    /// restoration phase to decorate the inner `StdAugSystemSolver`
    /// with `AugRestoSystemSolver` (which performs the 8-block →
    /// 4-block Schur reduction before delegating).
    pub fn wrap_aug_solver<F>(&mut self, wrap: F)
    where
        F: FnOnce(Box<dyn AugSystemSolver>) -> Box<dyn AugSystemSolver>,
    {
        // Take the inner aug solver out via a temporary noop, wrap it,
        // and slot the wrapped one back in. The placeholder is never
        // observed externally because we replace it before returning.
        let noop: Box<dyn AugSystemSolver> = Box::new(NoopAugSolver);
        let inner = std::mem::replace(&mut self.aug_solver, noop);
        self.aug_solver = wrap(inner);
    }

    /// Look for a direction of negative curvature in the null space of the
    /// constraint Jacobian at the current iterate (gh #797).
    ///
    /// The filter line-search IPM certifies *first-order* stationarity. On a
    /// nonconvex model that is not the same as a local minimum: a point where
    /// the reduced Hessian on `null(A)` is negative definite is a constrained
    /// *maximum*, and every first-order residual at it is zero, so the
    /// convergence check has nothing to object to and the Newton step is
    /// exactly zero — inertia correction included, since `δ_x I` is symmetric
    /// and cannot break a symmetry the iterates already have. `nonconvex_qp.nl`
    /// (`min x₀x₁ s.t. x₀+x₁ = 2, 0 ≤ x ≤ 4`) is the reported case: from the
    /// symmetric bound-pushed start the first Newton step lands on `(1,1)`,
    /// `f = 1`, the maximum of the concave `x₀(2-x₀)` along the feasible
    /// segment, and the solve reports `Solve_Succeeded` there.
    ///
    /// This is the second-order information the step computation throws away.
    /// It runs only where a stationary point is about to be certified, and it
    /// answers two questions with the machinery already in place:
    ///
    /// 1. **Is the point second-order suspect?** Factor the augmented system
    ///    *unperturbed* with the inertia check on. Correct inertia is exactly
    ///    the statement that `W + Σ` is positive definite on `null(A)`, so a
    ///    `Success` at `δ_x = 0` ends the probe with `None` and costs one
    ///    factorization. Only a `WrongInertia` continues.
    /// 2. **Which way is down?** Escalate `δ_x` on the ladder below until the
    ///    inertia *is* correct. The `δ_x` that first works is within a factor
    ///    of [`NEG_CURV_DELTA_FACTOR`] of `-λ_min` of the reduced Hessian, so
    ///    `(W + Σ + δ_x I)⁻¹` restricted to `null(A)` has its largest
    ///    amplification precisely along the eigenvector of `λ_min`. A few
    ///    inverse-iteration back-solves against that factor therefore converge
    ///    to the most-negative-curvature direction, and each one is a
    ///    back-solve against the cached factor rather than a refactorization.
    ///
    /// The returned direction is never trusted on the strength of that
    /// argument: `dᵀ(W + Σ)d` is *measured* for each candidate and the probe
    /// returns `None` unless the best one is strictly negative. It also
    /// satisfies `J_c d_x = 0` and `J_d d_x - d_s = 0` to the accuracy of the
    /// factorization (both dual perturbations are held at zero), so stepping
    /// along it does not move the linearised constraints.
    ///
    /// Returns `None` — never an error — for every shape it cannot answer for:
    /// a backend that reports no inertia, a non-dense iterate (the restoration
    /// inner IPM's `CompoundVector`), a singular or breaking-down
    /// factorization, or a ladder that reaches [`NEG_CURV_DELTA_MAX`] without
    /// fixing the inertia. Declining is always safe here: the caller's
    /// fallback is the pre-#797 behaviour of reporting the stationary point.
    ///
    /// The augmented-system cache is invalidated on every exit, because the
    /// factor left behind describes a perturbed matrix that no ordinary solve
    /// asked for.
    pub fn negative_curvature_direction(
        &mut self,
        data: &IpoptDataHandle,
        cq: &IpoptCqHandle,
        nlp: &Rc<RefCell<dyn IpoptNlp>>,
        w_at_curr: Option<Rc<dyn SymMatrix>>,
    ) -> Option<NegativeCurvature> {
        if !self.aug_solver.provides_inertia() {
            return None;
        }

        // Same thirteen blocks `solve_with_sigma` assembles, with no sigma
        // substitution — this is the system the *step* was computed from,
        // except that the caller may hand in a Hessian for the *current*
        // iterate. `data.w` is one iterate behind wherever this is called
        // from, and re-running the Hessian updater to catch it up is not
        // free of consequence for the limited-memory updater; see
        // `HessianUpdater::provides_exact_hessian`.
        let w = match w_at_curr {
            Some(w) => w,
            None => data.borrow().w.clone()?,
        };
        let cq_ref = cq.borrow();
        let j_c = cq_ref.curr_jac_c();
        let j_d = cq_ref.curr_jac_d();
        let sigma_x = cq_ref.curr_sigma_x();
        let sigma_s = cq_ref.curr_sigma_s();
        let slack_x_l = cq_ref.curr_slack_x_l();
        let slack_x_u = cq_ref.curr_slack_x_u();
        let slack_s_l = cq_ref.curr_slack_s_l();
        let slack_s_u = cq_ref.curr_slack_s_u();
        drop(cq_ref);

        let nlp_ref = nlp.borrow();
        let px_l = nlp_ref.px_l();
        let px_u = nlp_ref.px_u();
        let pd_l = nlp_ref.pd_l();
        let pd_u = nlp_ref.pd_u();
        drop(nlp_ref);

        let curr = data.borrow().curr.clone()?;

        let b = SolveBlocks {
            w: &*w,
            j_c: &*j_c,
            j_d: &*j_d,
            px_l: &*px_l,
            px_u: &*px_u,
            pd_l: &*pd_l,
            pd_u: &*pd_u,
            z_l: &*curr.z_l,
            z_u: &*curr.z_u,
            v_l: &*curr.v_l,
            v_u: &*curr.v_u,
            slack_x_l: &*slack_x_l,
            slack_x_u: &*slack_x_u,
            slack_s_l: &*slack_s_l,
            slack_s_u: &*slack_s_u,
            sigma_x: &*sigma_x,
            sigma_s: &*sigma_s,
        };

        let num_neg_evals = curr.y_c.dim() + curr.y_d.dim();

        let mut seed = curr.make_new_zeroed();
        let n_x = seed.x.dim() as usize;
        if !fill_probe_seed(&mut *seed.x, 0) || !fill_probe_seed(&mut *seed.s, n_x) {
            return None;
        }
        let seed_scale = seed.x.amax().max(seed.s.amax());
        if !(seed_scale > 0.0) {
            return None;
        }
        seed.x.scal(1.0 / seed_scale);
        seed.s.scal(1.0 / seed_scale);

        // `make_new` leaves a `DenseVector` *uninitialized* — neither
        // materialized nor homogeneous — which reads as a zero-length slice
        // when the backend packs it. That is invisible for a solution slot
        // (only ever written) but not for a right-hand side, so the two
        // constraint blocks are set explicitly.
        let mut zero_c = curr.y_c.make_new();
        zero_c.set(0.0);
        let mut zero_d = curr.y_d.make_new();
        zero_d.set(0.0);
        let mut sol = curr.make_new_zeroed();

        // Step 1 + 2: the smallest ladder rung whose inertia is correct.
        let mut delta_x = 0.0;
        let mut have_factor = false;
        for _ in 0..NEG_CURV_MAX_FACTORIZATIONS {
            if deadline_exceeded(data) {
                break;
            }
            let coeffs = neg_curv_coeffs(&b, delta_x);
            let rhs = AugSysRhs {
                rhs_x: &*seed.x,
                rhs_s: &*seed.s,
                rhs_c: &*zero_c,
                rhs_d: &*zero_d,
            };
            let mut aug_sol = AugSysSol {
                sol_x: &mut *sol.x,
                sol_s: &mut *sol.s,
                sol_c: &mut *sol.y_c,
                sol_d: &mut *sol.y_d,
            };
            let status = self
                .aug_solver
                .solve(&coeffs, &rhs, &mut aug_sol, true, num_neg_evals);
            match status {
                ESymSolverStatus::Success => {
                    if delta_x == 0.0 {
                        // `W + Σ` is positive definite on `null(A)`: the point
                        // satisfies the second-order *sufficient* condition for
                        // the barrier subproblem and there is nothing to escape.
                        tracing::debug!(target: "pounce::kkt",
                            "negative-curvature probe: correct inertia unperturbed, \
                             the reduced Hessian is positive definite here (gh#797)");
                        self.invalidate_aug_cache();
                        return None;
                    }
                    have_factor = true;
                    break;
                }
                ESymSolverStatus::WrongInertia | ESymSolverStatus::Singular => {
                    delta_x = if delta_x == 0.0 {
                        NEG_CURV_DELTA_MIN
                    } else {
                        delta_x * NEG_CURV_DELTA_FACTOR
                    };
                    if delta_x > NEG_CURV_DELTA_MAX {
                        break;
                    }
                }
                _ => break,
            }
        }
        if !have_factor {
            self.invalidate_aug_cache();
            return None;
        }

        // Step 2a: the first rung already fixed the inertia, so `|λ_min|` of
        // the reduced Hessian is at most `NEG_CURV_DELTA_MIN`. Where that is
        // small against `W`'s own scale it is inside the noise of a
        // regularized KKT factorization: it reads as a singular or
        // near-singular reduced Hessian (a mostly linear model whose
        // directions carry zero curvature, or a near-degenerate row), not as
        // an indefinite one. Running the inverse iteration there bought
        // nothing and cost twenty refined back-solves: on gh#1400's
        // 107k-variable model, 2.3–4 s after a 24-iteration solve, converging
        // to curvature exactly 0 every time. Decline for the price of two
        // factorizations.
        //
        // `NEG_CURV_DELTA_MIN` is a shift in `W`'s units, so the verdict is
        // gated on `W`'s scale: on `W` amplifying one of two probe vectors by
        // at least 1 in the infinity norm (computed below). That quantity,
        // `w_scale`, is a lower bound on `‖W‖∞`, the largest absolute row
        // sum — NOT on the largest entry, which it can exceed: a dense row of
        // many same-sign entries each below 1 can pass. Where it passes,
        // `1e-8` is at most a relative `1e-8` of a scale `W` actually has —
        // the same "only downwards" rule as the QP arm's ladder floor
        // (gh#872, `pounce-qp/src/negcurv.rs`). On a model written in small
        // units the whole Hessian can sit below the first rung while being
        // strongly indefinite: `units_qp_k1e5.nl` has `‖W‖∞ ≈ 6e-10` and
        // `|λ_min|/λ_max = 2/3`, and its probe finds a direction at this
        // rung. That falls through to the inverse iteration as before.
        //
        // Known gap: `w_scale` measures the whole Hessian, not the subspace
        // the curvature lives in. A model mixing scales — one
        // block with entries near `1e3`, another near `1e-9` and strongly
        // indefinite — passes the gate on the large block and declines a
        // direction in the small one. No fixture mixes the two; each is
        // all-small or all-large. The escape such a direction could buy is
        // bounded by its own `|λ| ≤ 1e-8`, and on an all-small model the
        // inverse iteration cannot find one at this shift anyway (the
        // `a_saddle_below_the_first_rung_keeps_searching` test of gh#1400),
        // but a per-block scale would be the more precise gate.
        if delta_x <= NEG_CURV_DELTA_MIN {
            // `w_scale` from two products rather than `compute_row_amax`, which
            // the limited-memory `LowRankUpdateSymMatrix` and the scaled and
            // sum wrappers leave unimplemented (they panic, as upstream
            // throws) — the stale `W` an L-BFGS solve hands this probe is
            // one. `‖W v‖∞ / ‖v‖∞` never exceeds `‖W‖∞`, the largest absolute
            // row sum, and the two probes (the all-ones vector and the
            // probe's own seed, both unit infinity norm here) recover a
            // diagonal `W`'s largest entry exactly. Against `‖W‖∞`,
            // cancellation can only make it read low, which skips this
            // decline and keeps searching: the safe side, and the stagnation
            // stop below still bounds that path.
            let mut probe_v = seed.x.make_new();
            let mut w_v = seed.x.make_new();
            probe_v.set(1.0);
            w_v.set(0.0);
            b.w.mult_vector(1.0, &*probe_v, 0.0, &mut *w_v);
            let mut w_scale = w_v.amax();
            w_v.set(0.0);
            b.w.mult_vector(1.0, &*seed.x, 0.0, &mut *w_v);
            w_scale = w_scale.max(w_v.amax() / seed.x.amax().max(Number::MIN_POSITIVE));
            if w_scale >= 1.0 {
                // Matched by `issue_1400_neg_curv_probe_cost.rs`
                // (`FIRST_RUNG_DECLINE`): keep "(the ladder's first rung)
                // fixed the inertia" in the wording.
                tracing::debug!(target: "pounce::kkt",
                    "negative-curvature probe: a shift of {:.3e} (the ladder's \
                     first rung) fixed the inertia at ‖W‖∞ ≥ {:.3e}, so the reduced \
                     Hessian is singular rather than indefinite to the \
                     factorization's resolution; declining the escape and \
                     reporting the stationary point uncertified (gh#1400)",
                    delta_x, w_scale);
                self.invalidate_aug_cache();
                return None;
            }
        }

        // Step 2b: tighten the shift by bisecting the bracket the ladder just
        // produced. `delta_x` factored and `delta_x / NEG_CURV_DELTA_FACTOR`
        // did not, so `|λ_min|` lies between them — but the ladder climbs by
        // a factor of ten, so the rung it lands on can overshoot `|λ_min|` by
        // up to that much, and the shifted spectrum the inverse iteration
        // below runs against is then barely separated.
        //
        // On `min ½(x₀² − 1.05·x₁²)` over `[−2, 2]²` from the origin the ladder
        // rejects `δ = 1` and takes `δ = 10`, giving eigenvalues `(11, 8.95)`;
        // three back-solves amplify the negative direction by `(11/8.95)³ ≈ 1.9`,
        // which does not make the Rayleigh quotient negative from a seed whose
        // component along it is small. The probe then declines and the solve
        // certifies a saddle as `Solve_Succeeded`. That is gh#797's own defect,
        // and it reached 28–45% of diagonal indefinite models — with the answer
        // depending on *which coordinate* carried the negative curvature, since
        // that is what decides the fixed seed's overlap with the eigenvector.
        //
        // `crates/pounce-qp/src/negcurv.rs` (gh#848) already brackets and
        // bisects for exactly this reason; this is the same treatment on the
        // NLP arm's own ladder.
        if delta_x > NEG_CURV_DELTA_MIN {
            let mut lo = delta_x / NEG_CURV_DELTA_FACTOR;
            let mut hi = delta_x;
            for _ in 0..NEG_CURV_SHIFT_REFINEMENTS {
                if deadline_exceeded(data) {
                    break;
                }
                let mid = (lo * hi).sqrt();
                if !(mid > lo && mid < hi) {
                    break;
                }
                let coeffs = neg_curv_coeffs(&b, mid);
                let rhs = AugSysRhs {
                    rhs_x: &*seed.x,
                    rhs_s: &*seed.s,
                    rhs_c: &*zero_c,
                    rhs_d: &*zero_d,
                };
                let mut aug_sol = AugSysSol {
                    sol_x: &mut *sol.x,
                    sol_s: &mut *sol.s,
                    sol_c: &mut *sol.y_c,
                    sol_d: &mut *sol.y_d,
                };
                match self
                    .aug_solver
                    .solve(&coeffs, &rhs, &mut aug_sol, true, num_neg_evals)
                {
                    ESymSolverStatus::Success => hi = mid,
                    ESymSolverStatus::WrongInertia | ESymSolverStatus::Singular => lo = mid,
                    _ => break,
                }
            }
            // A deadline that passed during the bisection declines here
            // rather than paying for the landing factorization and the
            // inverse iteration below (gh#1381).
            if deadline_exceeded(data) {
                tracing::debug!(target: "pounce::kkt",
                    "negative-curvature probe: the deadline passed while \
                     bracketing the shift; declining (gh#1381)");
                self.invalidate_aug_cache();
                return None;
            }
            // Land on the tightest shift known to factor, so the cached factor
            // the inverse iteration re-solves against is that one and `sol`
            // holds its first iterate.
            if hi < delta_x {
                delta_x = hi;
                let coeffs = neg_curv_coeffs(&b, delta_x);
                let rhs = AugSysRhs {
                    rhs_x: &*seed.x,
                    rhs_s: &*seed.s,
                    rhs_c: &*zero_c,
                    rhs_d: &*zero_d,
                };
                let mut aug_sol = AugSysSol {
                    sol_x: &mut *sol.x,
                    sol_s: &mut *sol.s,
                    sol_c: &mut *sol.y_c,
                    sol_d: &mut *sol.y_d,
                };
                if self
                    .aug_solver
                    .solve(&coeffs, &rhs, &mut aug_sol, true, num_neg_evals)
                    != ESymSolverStatus::Success
                {
                    self.invalidate_aug_cache();
                    return None;
                }
            }
        }

        // Step 3: inverse iteration against that factor. Every candidate is
        // measured; the best Rayleigh quotient wins.
        // `make_new_zeroed` allocates but does not initialize (see the note on
        // the zero right-hand sides above), and the caller reads this as an
        // ordinary direction — dual blocks included, which the probe never
        // writes — so every block is zeroed explicitly.
        let mut best = curr.make_new_zeroed();
        best.x.set(0.0);
        best.s.set(0.0);
        best.y_c.set(0.0);
        best.y_d.set(0.0);
        best.z_l.set(0.0);
        best.z_u.set(0.0);
        best.v_l.set(0.0);
        best.v_u.set(0.0);
        let mut best_quotient = 0.0;
        let mut best_curvature = 0.0;
        let mut prev_quotient: Option<Number> = None;
        let mut stagnant_steps = 0usize;
        let mut steps_run = 0usize;
        for step in 0..NEG_CURV_INVERSE_ITERS {
            steps_run = step + 1;
            let scale = sol.x.amax().max(sol.s.amax());
            if !(scale > 0.0) || !scale.is_finite() {
                break;
            }
            sol.x.scal(1.0 / scale);
            sol.s.scal(1.0 / scale);
            let nrmsq = sol.x.nrm2().powi(2) + sol.s.nrm2().powi(2);
            if !(nrmsq > 0.0) || !nrmsq.is_finite() {
                break;
            }
            let curvature = Self::curvature_measure(&b, &sol, false, 0.0, 0.0);
            if !curvature.is_finite() {
                break;
            }
            let quotient = curvature / nrmsq;
            if quotient < best_quotient {
                best_quotient = quotient;
                best_curvature = curvature;
                best.x.copy(&*sol.x);
                best.s.copy(&*sol.s);
            }
            if step + 1 == NEG_CURV_INVERSE_ITERS {
                break;
            }
            // Stop on stagnation (gh#1400). Inverse iteration whose Rayleigh
            // quotient is non-negative and that has stopped moving has
            // converged to an eigenvector of non-negative curvature; the
            // remaining back-solves reproduce it and each costs about a whole
            // interior-point iteration's solve.
            //
            // "Stopped moving" is either signal, for two consecutive steps:
            //
            // * the quotient is unchanged to `NEG_CURV_STAGNATION_RTOL`. This
            //   is gh#1400's own case, where it is exactly `0.0` every step;
            // * the iterate itself is unchanged to that tolerance in the
            //   infinity norm (both are scaled to unit infinity norm, and
            //   `seed` still holds the previous one). The quotient alone
            //   misses the commonest singular shape: with `λ_min = 0` and
            //   `λ₂ > 0` it decays geometrically to zero, by a large relative
            //   amount every step, while the direction converged several
            //   steps earlier.
            //
            // A quotient still falling toward a negative value — the slow
            // approach on a barely separated spectrum that the twenty-step
            // budget exists for — keeps moving the iterate by far more than
            // this per step, and a negative quotient never counts. What this
            // can cut short is a negative eigenvector whose share of the
            // iterate is still below the tolerance: the same seed-orthogonal
            // shape the probe cannot answer for at twenty steps either.
            seed.x.axpy(-1.0, &*sol.x);
            seed.s.axpy(-1.0, &*sol.s);
            let direction_change = seed.x.amax().max(seed.s.amax());
            if quotient >= 0.0 {
                let quotient_moved = prev_quotient.is_none_or(|p| {
                    (quotient - p).abs() > NEG_CURV_STAGNATION_RTOL * quotient.abs().max(p.abs())
                });
                let direction_moved = !(direction_change <= NEG_CURV_STAGNATION_RTOL);
                stagnant_steps = if quotient_moved && direction_moved {
                    0
                } else {
                    stagnant_steps + 1
                };
                if stagnant_steps >= NEG_CURV_STAGNATION_STEPS {
                    break;
                }
            } else {
                stagnant_steps = 0;
            }
            prev_quotient = Some(quotient);
            // Each back-solve against the factor costs about what a whole
            // interior-point iteration's solve does, and the twenty of them
            // ran unguarded: on gh#1381's 217k-row KKT system they were 2 s of
            // post-convergence work past a `max_wall_time` that had already
            // expired. Decline rather than return the best candidate so far:
            // an escape taken after the deadline would only be undone by
            // `honour_neg_curv_floor`, after more evaluations past the cap.
            if deadline_exceeded(data) {
                tracing::debug!(target: "pounce::kkt",
                    "negative-curvature probe: the deadline passed after \
                     {} inverse iterations; declining (gh#1381)", step + 1);
                self.invalidate_aug_cache();
                return None;
            }
            seed.x.copy(&*sol.x);
            seed.s.copy(&*sol.s);
            let coeffs = neg_curv_coeffs(&b, delta_x);
            let rhs = AugSysRhs {
                rhs_x: &*seed.x,
                rhs_s: &*seed.s,
                rhs_c: &*zero_c,
                rhs_d: &*zero_d,
            };
            let mut aug_sol = AugSysSol {
                sol_x: &mut *sol.x,
                sol_s: &mut *sol.s,
                sol_c: &mut *sol.y_c,
                sol_d: &mut *sol.y_d,
            };
            if self.aug_solver.resolve(&coeffs, &rhs, &mut aug_sol) != ESymSolverStatus::Success {
                break;
            }
        }
        self.invalidate_aug_cache();

        if !(best_curvature < 0.0) {
            // Not the same statement as "the reduced Hessian is positive
            // definite here", which is the `delta_x == 0.0` branch above and
            // says so. Reaching this line means a shift WAS needed — the
            // reduced Hessian is indefinite, singular, or the constraint block
            // is rank deficient — and the iteration simply did not produce a
            // witness. The caller cannot tell those apart, and until gh#797's
            // follow-up this declined without a word, so a solve that
            // certified a saddle left no trace of having tried.
            // Matched by `issue_1400_neg_curv_probe_cost.rs`
            // (`INVERSE_ITERATION_DECLINE`, and the step count before it).
            tracing::debug!(target: "pounce::kkt",
                "negative-curvature probe: a shift of {:.3e} was needed, so the \
                 reduced Hessian is NOT positive definite here, but {} inverse \
                 iterations produced no direction of negative curvature \
                 (best Rayleigh quotient {:.3e}); declining the escape and \
                 reporting the stationary point uncertified (gh#797)",
                delta_x, steps_run, best_quotient);
            return None;
        }
        // Rescale to unit inf-norm so the caller's step length is expressed in
        // the iterate's own units, and rescale the curvature with it.
        let scale = best.x.amax().max(best.s.amax());
        if !(scale > 0.0) || !scale.is_finite() {
            return None;
        }
        best.x.scal(1.0 / scale);
        best.s.scal(1.0 / scale);
        tracing::debug!(target: "pounce::kkt",
            "negative-curvature probe: delta_x = {:e}, dᵀ(W+Σ)d = {:e} (gh#797)",
            delta_x, best_curvature / (scale * scale));
        Some(NegativeCurvature {
            curvature: best_curvature / (scale * scale),
            delta: best.freeze(),
        })
    }

    /// Drop the augmented-system factorization cache. The probe leaves a factor
    /// of a matrix nobody asked for behind it, so the next ordinary solve must
    /// miss the `dummy_cache_` lookup and re-consider the system from scratch.
    fn invalidate_aug_cache(&mut self) {
        self.matrix_considered = false;
        self.last_dep_tags = None;
        self.augsys_improved = false;
    }

    /// Solve the full PD system. `res = α · M⁻¹ · rhs + β · res_in`,
    /// matching `IpPDFullSpaceSolver::Solve`. Returns `true` on
    /// success. The iterate fields used to assemble the system are
    /// pulled from `data` (`W`, `curr`) and `cq` (jacobians, slacks,
    /// sigmas).
    #[allow(clippy::too_many_arguments)]
    pub fn solve(
        &mut self,
        data: &IpoptDataHandle,
        cq: &IpoptCqHandle,
        nlp: &Rc<RefCell<dyn IpoptNlp>>,
        alpha: Number,
        beta: Number,
        rhs: &IteratesVector,
        res: &mut IteratesVectorMut,
        allow_inexact: bool,
        improve_solution: bool,
    ) -> bool {
        self.solve_with_sigma(
            data,
            cq,
            nlp,
            alpha,
            beta,
            rhs,
            res,
            allow_inexact,
            improve_solution,
            SigmaOverride::default(),
        )
    }

    /// [`Self::solve`] against the same system with the barrier
    /// diagonals `sigma_x` / `sigma_s` replaced.
    ///
    /// `sigma` is the barrier term the active bounds contribute to the
    /// `x` (variable bounds) and `s` (inequality-row bounds) diagonals,
    /// `z / s` per bound. Two callers want it substituted, for
    /// different reasons:
    ///
    /// * **Release.** Zeroing an entry takes that bound back out of the
    ///   active set, which is what a *released* bound means, so
    ///   factoring the result gives the released system directly. The
    ///   released system cannot be recovered from the converged factor:
    ///   reaching it by a rank-1 downdate through a Schur complement
    ///   asks for the difference of two quantities that agree to about
    ///   `eps * sigma`, and on a tightly converged bound `sigma` is
    ///   large enough that the difference is noise -- measured, the
    ///   released answer degrades in proportion to how well the solve
    ///   converged. Factoring is what buys those digits back, and it is
    ///   still one factorization against the twenty to a hundred a
    ///   re-solve would run.
    /// * **Crossover (gh#654).** A crossed-over iterate sits on the
    ///   *declared* bounds, so its live slacks read `bound_relax_factor`
    ///   rather than the barrier's `mu/z`, and `sigma` comes out of the
    ///   cache describing a looser pin than the point actually has. The
    ///   sensitivity path substitutes the declared-frame diagonal here.
    ///
    /// Only `pounce-sensitivity` calls this; the algorithm's own step
    /// computation goes through [`Self::solve`] and is unaffected, so no
    /// solver trajectory moves. Both sigmas are among the thirteen
    /// dependency tags, so passing a different vector misses the
    /// factorization cache and re-factors, and the next ordinary solve
    /// misses it back -- correctness needs no extra bookkeeping here.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_with_sigma(
        &mut self,
        data: &IpoptDataHandle,
        cq: &IpoptCqHandle,
        nlp: &Rc<RefCell<dyn IpoptNlp>>,
        alpha: Number,
        beta: Number,
        rhs: &IteratesVector,
        res: &mut IteratesVectorMut,
        allow_inexact: bool,
        improve_solution: bool,
        sigma_override: SigmaOverride,
    ) -> bool {
        debug_assert!(!allow_inexact || !improve_solution);
        debug_assert!(!improve_solution || beta == 0.0);

        // Snapshot the incoming `res` if β ≠ 0 (we add it back at the
        // end via `res = α · sol + β · copy_res`).
        let copy_res: Option<IteratesVector> = if beta != 0.0 {
            Some(snapshot_mut(res))
        } else {
            None
        };

        // Pull all blocks once. None of these change during the
        // refinement / escalation loop, so collecting them here
        // matches upstream's structure (lines 168-189).
        let w = data
            .borrow()
            .w
            .clone()
            .unwrap_or_else(|| panic!("PdFullSpaceSolver::solve: IpoptData::w is unset"));
        let cq_ref = cq.borrow();
        let j_c = cq_ref.curr_jac_c();
        let j_d = cq_ref.curr_jac_d();
        let sigma_x = sigma_override.x.unwrap_or_else(|| cq_ref.curr_sigma_x());
        let sigma_s = sigma_override.s.unwrap_or_else(|| cq_ref.curr_sigma_s());
        let slack_x_l = cq_ref.curr_slack_x_l();
        let slack_x_u = cq_ref.curr_slack_x_u();
        let slack_s_l = cq_ref.curr_slack_s_l();
        let slack_s_u = cq_ref.curr_slack_s_u();
        drop(cq_ref);

        let nlp_ref = nlp.borrow();
        let px_l = nlp_ref.px_l();
        let px_u = nlp_ref.px_u();
        let pd_l = nlp_ref.pd_l();
        let pd_u = nlp_ref.pd_u();
        drop(nlp_ref);

        let curr = {
            let d = data.borrow();
            d.curr
                .clone()
                .unwrap_or_else(|| panic!("PdFullSpaceSolver::solve: IpoptData::curr is unset"))
        };

        let blocks = SolveBlocks {
            w: &*w,
            j_c: &*j_c,
            j_d: &*j_d,
            px_l: &*px_l,
            px_u: &*px_u,
            pd_l: &*pd_l,
            pd_u: &*pd_u,
            z_l: &*curr.z_l,
            z_u: &*curr.z_u,
            v_l: &*curr.v_l,
            v_u: &*curr.v_u,
            slack_x_l: &*slack_x_l,
            slack_x_u: &*slack_x_u,
            slack_s_l: &*slack_s_l,
            slack_s_u: &*slack_s_u,
            sigma_x: &*sigma_x,
            sigma_s: &*sigma_s,
        };

        // Mirror upstream's `dummy_cache_` lookup
        // (`IpPDFullSpaceSolver.cpp:430-450`): if all 13 dependency tags
        // are unchanged since the last successful `solve()`, the matrix
        // is "uptodate" — keep `matrix_considered = true` so the
        // perturbation handler is NOT re-entered, and reuse the
        // existing `augsys_improved_` state. On a cache miss, reset
        // both flags.
        let cur_tags: [Tag; 13] = [
            blocks.w.as_tagged().get_tag(),
            blocks.j_c.as_tagged().get_tag(),
            blocks.j_d.as_tagged().get_tag(),
            blocks.z_l.as_tagged().get_tag(),
            blocks.z_u.as_tagged().get_tag(),
            blocks.v_l.as_tagged().get_tag(),
            blocks.v_u.as_tagged().get_tag(),
            blocks.slack_x_l.as_tagged().get_tag(),
            blocks.slack_x_u.as_tagged().get_tag(),
            blocks.slack_s_l.as_tagged().get_tag(),
            blocks.slack_s_u.as_tagged().get_tag(),
            blocks.sigma_x.as_tagged().get_tag(),
            blocks.sigma_s.as_tagged().get_tag(),
        ];
        let uptodate = self.last_dep_tags.map_or(false, |prev| prev == cur_tags);
        if !uptodate {
            if std::env::var_os("POUNCE_DBG_PD_TAGS").is_some() {
                if let Some(prev) = self.last_dep_tags {
                    let names = [
                        "w",
                        "j_c",
                        "j_d",
                        "z_l",
                        "z_u",
                        "v_l",
                        "v_u",
                        "slack_x_l",
                        "slack_x_u",
                        "slack_s_l",
                        "slack_s_u",
                        "sigma_x",
                        "sigma_s",
                    ];
                    let mut diffs = String::new();
                    for i in 0..13 {
                        if prev[i] != cur_tags[i] {
                            diffs.push_str(&format!(
                                " {}({:?}→{:?})",
                                names[i], prev[i], cur_tags[i]
                            ));
                        }
                    }
                    tracing::debug!(target: "pounce::linsol", "[PN_PD_TAGS] cache_miss diffs:{}", diffs);
                } else {
                    tracing::debug!(target: "pounce::linsol", "[PN_PD_TAGS] cache_miss first_solve");
                }
            }
            self.last_dep_tags = Some(cur_tags);
            self.matrix_considered = false;
            self.augsys_improved = false;
        }

        let mut done = false;
        let mut resolve_with_better_quality = false;
        let mut pretend_singular = false;
        let mut pretend_singular_last_time = false;
        let mut improve = improve_solution;
        // A solver that owns its refinement (a KKT oracle) is solved once and
        // trusted: refining its step against the unmodified system would undo
        // the regularization it applied. For the same reason it cannot
        // "improve" a given solution, so that request becomes a fresh solve.
        let owns_refinement = self.aug_solver.owns_refinement();

        while !done {
            // pounce#244: bail between major KKT steps when the shared time
            // budget is crossed (see `deadline_exceeded`). Returning `false`
            // routes through the caller's post-KKT deadline check, which
            // terminates the solve with the time-limit status rather than
            // treating the abort as a step-computation failure.
            //
            // pounce#254: also bail *before* a factorization the remaining
            // budget cannot afford (see `predict_factor_overshoot`), so a
            // large single factorization does not overshoot before the next
            // reactive check catches it.
            if deadline_exceeded(data) || self.predict_factor_overshoot(data) {
                return false;
            }
            let solve_ok = if improve && !owns_refinement {
                true
            } else {
                let ok = self.solve_once(
                    data,
                    &blocks,
                    1.0,
                    0.0,
                    rhs,
                    res,
                    resolve_with_better_quality,
                    pretend_singular,
                );
                resolve_with_better_quality = false;
                pretend_singular = false;
                ok
            };
            improve = false;

            if !solve_ok {
                return false;
            }

            if allow_inexact || owns_refinement {
                break;
            }

            // Initial residual.
            let mut resid = res.fresh_zeroed();
            self.compute_residuals(data, &blocks, rhs, res, &mut resid);
            let mut residual_ratio = self.compute_residual_ratio(rhs, res, &resid);
            let mut residual_ratio_old = residual_ratio;

            let mut num_iter_ref: Index = 0;
            let mut quit_refinement = false;

            while !quit_refinement
                && (num_iter_ref < self.min_refinement_steps
                    || residual_ratio > self.residual_ratio_max)
            {
                // pounce#244: each refinement step drives another back-solve
                // (and may refactor via the escalation path in `solve_once`);
                // check the budget before spending one. pounce#254: the
                // predictive guard additionally refuses a step whose worst-
                // case factorization would not fit the remaining budget.
                if deadline_exceeded(data) || self.predict_factor_overshoot(data) {
                    return false;
                }
                let frozen_resid = resid.freeze();
                let solve_ok = self.solve_once(
                    data,
                    &blocks,
                    -1.0,
                    1.0,
                    &frozen_resid,
                    res,
                    resolve_with_better_quality,
                    false,
                );
                resid = thaw(frozen_resid);
                if !solve_ok {
                    return false;
                }

                self.compute_residuals(data, &blocks, rhs, res, &mut resid);
                residual_ratio = self.compute_residual_ratio(rhs, res, &resid);
                num_iter_ref += 1;

                if residual_ratio > self.residual_ratio_max
                    && num_iter_ref > self.min_refinement_steps
                    && (num_iter_ref > self.max_refinement_steps
                        || residual_ratio > self.residual_improvement_factor * residual_ratio_old)
                {
                    quit_refinement = true;
                    resolve_with_better_quality = false;

                    if !pretend_singular_last_time {
                        if !self.augsys_improved {
                            self.escalate_aug_quality();
                            if self.augsys_improved {
                                data.borrow_mut().append_info_string("q");
                                resolve_with_better_quality = true;
                            } else {
                                pretend_singular = true;
                            }
                        } else {
                            pretend_singular = true;
                        }
                        pretend_singular_last_time = pretend_singular;
                        if pretend_singular {
                            if residual_ratio < self.residual_ratio_singular {
                                pretend_singular = false;
                                data.borrow_mut().append_info_string("S");
                            } else {
                                data.borrow_mut().append_info_string("s");
                            }
                        }
                    } else {
                        pretend_singular = false;
                    }
                }

                residual_ratio_old = residual_ratio;
            }

            done = !resolve_with_better_quality && !pretend_singular;
        }

        // Final assembly: res = α · res + β · copy_res.
        if alpha != 0.0 {
            res.scal(alpha);
        }
        if let Some(copy_res) = copy_res {
            res.axpy(beta, &copy_res);
        }

        self.last_status = Some(ESymSolverStatus::Success);
        true
    }

    /// Predictive time-budget guard for the KKT factorization (pounce#254).
    ///
    /// [`deadline_exceeded`] is *reactive*: it aborts only after the shared
    /// budget has already been crossed. Because a single feral factorization
    /// is uninterruptible (feral 0.14 exposes no in-factor cancel hook — see
    /// `dev-notes/feral-factor-interrupt.md`), that reactive check still lets
    /// one whole factorization overshoot — it passes while still under budget,
    /// the factorization runs, and only the *next* check trips. #245/#246
    /// accepted that "bounded to one factorization" overshoot for the
    /// between-op gaps.
    ///
    /// This guard tightens it *proactively*: once a factorization has been
    /// observed (via [`Self::max_factor_wall`] / [`Self::max_factor_cpu`]) to
    /// cost at least [`FACTOR_OVERSHOOT_BUDGET_FRACTION`] of the whole budget,
    /// refuse to *start* another one whose worst observed cost the remaining
    /// budget cannot cover. On the "large factor, several-factor budget"
    /// regime (e.g. discopt's ~10 s per-node budgets over multi-second
    /// factorizations) this bounds the overshoot before the doomed final
    /// factorization begins, rather than running it to completion first.
    ///
    /// It deliberately does nothing until such a large factorization has been
    /// seen, so an ordinary solve whose factorizations are a small slice of
    /// the budget — and may be one iteration from converging — is never cut
    /// short. Returns `false` when no deadline is installed.
    ///
    /// Residual gap (#254): a *single* factorization already larger than the
    /// entire budget — e.g. the first one on a 5 k-variable NLP — cannot be
    /// bounded here. No estimate exists before it runs, and it cannot be
    /// interrupted mid-flight. Closing that needs the feral-side cooperative
    /// cancellation hook specified in `dev-notes/feral-factor-interrupt.md`.
    fn predict_factor_overshoot(&self, data: &IpoptDataHandle) -> bool {
        let d = data.borrow();
        match d.deadline.as_ref() {
            Some(deadline) => {
                factor_overshoot_predicted(self.max_factor_wall, self.max_factor_cpu, deadline)
            }
            None => false,
        }
    }

    /// Batched back-substitution against the cached KKT factor for
    /// `n_rhs` right-hand sides, sharing one
    /// `pounce_linsol::TSymLinearSolver::multi_solve` call with
    /// `nrhs > 1`. Each column k pulls its RHS through `write_rhs(k,
    /// &mut iv)` and emits its solution through `write_lhs(k, &iv)` —
    /// closures over the caller's flat / strided buffer keep the
    /// rhs/sol `IteratesVectorMut` scratch out of the API surface.
    ///
    /// Returns:
    /// - `Some(true)`  — fast path executed against the cached factor.
    /// - `Some(false)` — fast path was attempted but the linsol
    ///   reported a back-solve failure.
    /// - `None`        — fast path not taken. Either the matrix tags
    ///   differ from the last successful [`Self::solve`] (cache miss),
    ///   the matrix has not been considered yet, or the underlying
    ///   `AugSystemSolver` does not implement
    ///   [`AugSystemSolver::try_resolve_many_flat`]. The caller should
    ///   fall back to looping [`Self::solve`].
    ///
    /// Used by `pounce_sensitivity::PdSensBacksolver::solve_many` for
    /// the JaxProblem `jacrev` backward path, where every cotangent
    /// re-solves against the same converged factor (pounce#77 follow-up).
    pub fn solve_many_cached<F1, F2>(
        &mut self,
        data: &IpoptDataHandle,
        cq: &IpoptCqHandle,
        nlp: &Rc<RefCell<dyn IpoptNlp>>,
        n_rhs: usize,
        mut write_rhs: F1,
        mut write_lhs: F2,
    ) -> Option<bool>
    where
        F1: FnMut(usize, &mut IteratesVectorMut),
        F2: FnMut(usize, &IteratesVectorMut),
    {
        if n_rhs == 0 {
            return Some(true);
        }

        // Pull all blocks (same shape as `solve()`).
        let w = data.borrow().w.clone()?;
        let cq_ref = cq.borrow();
        let j_c = cq_ref.curr_jac_c();
        let j_d = cq_ref.curr_jac_d();
        let sigma_x = cq_ref.curr_sigma_x();
        let sigma_s = cq_ref.curr_sigma_s();
        let slack_x_l = cq_ref.curr_slack_x_l();
        let slack_x_u = cq_ref.curr_slack_x_u();
        let slack_s_l = cq_ref.curr_slack_s_l();
        let slack_s_u = cq_ref.curr_slack_s_u();
        drop(cq_ref);

        let nlp_ref = nlp.borrow();
        let px_l = nlp_ref.px_l();
        let px_u = nlp_ref.px_u();
        let pd_l = nlp_ref.pd_l();
        let pd_u = nlp_ref.pd_u();
        drop(nlp_ref);

        let curr = data.borrow().curr.clone()?;

        let blocks = SolveBlocks {
            w: &*w,
            j_c: &*j_c,
            j_d: &*j_d,
            px_l: &*px_l,
            px_u: &*px_u,
            pd_l: &*pd_l,
            pd_u: &*pd_u,
            z_l: &*curr.z_l,
            z_u: &*curr.z_u,
            v_l: &*curr.v_l,
            v_u: &*curr.v_u,
            slack_x_l: &*slack_x_l,
            slack_x_u: &*slack_x_u,
            slack_s_l: &*slack_s_l,
            slack_s_u: &*slack_s_u,
            sigma_x: &*sigma_x,
            sigma_s: &*sigma_s,
        };

        // Cache-tag check (same 13 tags as `solve()`). If the matrix
        // has changed since the last successful solve, or we never
        // marked it as considered, bail and let the caller take the
        // per-RHS path.
        let cur_tags: [Tag; 13] = [
            blocks.w.as_tagged().get_tag(),
            blocks.j_c.as_tagged().get_tag(),
            blocks.j_d.as_tagged().get_tag(),
            blocks.z_l.as_tagged().get_tag(),
            blocks.z_u.as_tagged().get_tag(),
            blocks.v_l.as_tagged().get_tag(),
            blocks.v_u.as_tagged().get_tag(),
            blocks.slack_x_l.as_tagged().get_tag(),
            blocks.slack_x_u.as_tagged().get_tag(),
            blocks.slack_s_l.as_tagged().get_tag(),
            blocks.slack_s_u.as_tagged().get_tag(),
            blocks.sigma_x.as_tagged().get_tag(),
            blocks.sigma_s.as_tagged().get_tag(),
        ];
        if !self.matrix_considered || !self.last_dep_tags.map_or(false, |prev| prev == cur_tags) {
            return None;
        }

        // Coeffs reuse the perturbation stashed by the most recent
        // `solve_once`. `current_perturbation()` returns the same
        // values that solve_once wrote into `data.perturbations`.
        let d = self.perturb.borrow().current_perturbation();
        let coeffs = AugSysCoeffs {
            w: Some(blocks.w),
            w_factor: 1.0,
            d_x: Some(blocks.sigma_x),
            delta_x: d.delta_x,
            d_s: Some(blocks.sigma_s),
            delta_s: d.delta_s,
            j_c: blocks.j_c,
            d_c: None,
            delta_c: d.delta_c,
            j_d: blocks.j_d,
            d_d: None,
            delta_d: d.delta_d,
        };

        let n_x = curr.x.dim() as usize;
        let n_s = curr.s.dim() as usize;
        let n_y_c = curr.y_c.dim() as usize;
        let n_y_d = curr.y_d.dim() as usize;
        let aug_dim = n_x + n_s + n_y_c + n_y_d;

        // Scratch — one set of Box allocs, reused across every column.
        let mut rhs_iv = curr.make_new_zeroed();
        let mut sol_iv = curr.make_new_zeroed();
        let mut aug_rhs_x_box: Box<dyn Vector> = curr.x.make_new();
        let mut aug_rhs_s_box: Box<dyn Vector> = curr.s.make_new();

        // Column-major `(aug_dim, n_rhs)` packed buffer — single
        // allocation that the linsol's `multi_solve` writes solutions
        // back into in place.
        let mut aug_packed = vec![0.0 as Number; aug_dim * n_rhs];

        // Phase 1: populate aug_packed column-by-column. The aug-system
        // RHS is `[aug_rhs_x | aug_rhs_s | rhs.y_c | rhs.y_d]`, where
        //   aug_rhs_x = rhs.x + Px_L·S_xL⁻¹·z_L − Px_U·S_xU⁻¹·z_U
        //   aug_rhs_s = rhs.s + Pd_L·S_sL⁻¹·v_L − Pd_U·S_sU⁻¹·v_U
        // matching `solve_once`'s aug-RHS build.
        for k in 0..n_rhs {
            write_rhs(k, &mut rhs_iv);

            aug_rhs_x_box.copy(&*rhs_iv.x);
            blocks
                .px_l
                .add_m_sinv_z(1.0, blocks.slack_x_l, &*rhs_iv.z_l, &mut *aug_rhs_x_box);
            blocks
                .px_u
                .add_m_sinv_z(-1.0, blocks.slack_x_u, &*rhs_iv.z_u, &mut *aug_rhs_x_box);

            aug_rhs_s_box.copy(&*rhs_iv.s);
            blocks
                .pd_l
                .add_m_sinv_z(1.0, blocks.slack_s_l, &*rhs_iv.v_l, &mut *aug_rhs_s_box);
            blocks
                .pd_u
                .add_m_sinv_z(-1.0, blocks.slack_s_u, &*rhs_iv.v_u, &mut *aug_rhs_s_box);

            let col = &mut aug_packed[k * aug_dim..(k + 1) * aug_dim];
            copy_vector_to_slice(&*aug_rhs_x_box, &mut col[..n_x]);
            copy_vector_to_slice(&*aug_rhs_s_box, &mut col[n_x..n_x + n_s]);
            copy_vector_to_slice(&*rhs_iv.y_c, &mut col[n_x + n_s..n_x + n_s + n_y_c]);
            copy_vector_to_slice(&*rhs_iv.y_d, &mut col[n_x + n_s + n_y_c..]);
        }

        // Phase 2: single batched back-substitution.
        let status = self
            .aug_solver
            .try_resolve_many_flat(&coeffs, &mut aug_packed, n_rhs)?;
        if status != ESymSolverStatus::Success {
            self.last_status = Some(status);
            return Some(false);
        }
        self.last_status = Some(status);

        // Phase 3: unpack each column into `sol_iv`, run the bound-
        // multiplier expansion, hand the result to the caller. We have
        // to re-invoke `write_rhs` because expand_bound_multipliers
        // reads `rhs.z_l/z_u/v_l/v_u` and we re-used `rhs_iv` across
        // all columns in phase 1.
        for k in 0..n_rhs {
            write_rhs(k, &mut rhs_iv);

            let col = &aug_packed[k * aug_dim..(k + 1) * aug_dim];
            set_vector_from_slice(&mut *sol_iv.x, &col[..n_x]);
            set_vector_from_slice(&mut *sol_iv.s, &col[n_x..n_x + n_s]);
            set_vector_from_slice(&mut *sol_iv.y_c, &col[n_x + n_s..n_x + n_s + n_y_c]);
            set_vector_from_slice(&mut *sol_iv.y_d, &col[n_x + n_s + n_y_c..]);

            // Inline expand_bound_multipliers — that helper takes
            // `&IteratesVector` (Rc-backed) but our `rhs_iv` is
            // `IteratesVectorMut` (Box-backed). The four
            // `sinv_blrm_zmt_dbr` calls work on `&dyn Vector` either
            // way.
            blocks.px_l.sinv_blrm_zmt_dbr(
                -1.0,
                blocks.slack_x_l,
                &*rhs_iv.z_l,
                blocks.z_l,
                &*sol_iv.x,
                &mut *sol_iv.z_l,
            );
            blocks.px_u.sinv_blrm_zmt_dbr(
                1.0,
                blocks.slack_x_u,
                &*rhs_iv.z_u,
                blocks.z_u,
                &*sol_iv.x,
                &mut *sol_iv.z_u,
            );
            blocks.pd_l.sinv_blrm_zmt_dbr(
                -1.0,
                blocks.slack_s_l,
                &*rhs_iv.v_l,
                blocks.v_l,
                &*sol_iv.s,
                &mut *sol_iv.v_l,
            );
            blocks.pd_u.sinv_blrm_zmt_dbr(
                1.0,
                blocks.slack_s_u,
                &*rhs_iv.v_u,
                blocks.v_u,
                &*sol_iv.s,
                &mut *sol_iv.v_u,
            );

            write_lhs(k, &sol_iv);
        }

        Some(true)
    }

    /// Flat-slice cached-factor multi-RHS path. Same cache-check
    /// semantics as [`Self::solve_many_cached`] but operates on
    /// row-major `(n_rhs, total)` flat buffers without going through
    /// `IteratesVectorMut` or any `dyn Vector` / `dyn Matrix` dispatch
    /// in the per-RHS inner loops — the eight source blocks
    /// (`slack_{x,s}_{l,u}`, `z_{l,u}`, `v_{l,u}`) get downcast to
    /// `DenseVector` once at the top, the four bound-expansion matrices
    /// (`px_l`, `px_u`, `pd_l`, `pd_u`) get downcast to
    /// `ExpansionMatrix` once, and Phase 1 / Phase 3 then run as raw
    /// `&[Number]` / `&mut [Number]` arithmetic on the flat buffers.
    ///
    /// `total` is the sum of the eight `block_dims` entries (in the
    /// same `(x, s, y_c, y_d, z_l, z_u, v_l, v_u)` order that
    /// `IteratesVector` uses); `rhs_flat.len() == lhs_flat.len() ==
    /// n_rhs * total`.
    ///
    /// Returns `None` (caller should fall back to
    /// [`Self::solve_many_cached`]) when:
    /// - the cache check fails (matrix tags differ),
    /// - any block source vector is not a `DenseVector` or is
    ///   homogeneous (uniform-scalar) on a non-empty block,
    /// - any bound-expansion matrix is not an `ExpansionMatrix`,
    /// - the underlying `AugSystemSolver` doesn't implement
    ///   [`AugSystemSolver::try_resolve_many_flat`].
    ///
    /// Returns `Some(true)` on success, `Some(false)` on linsol back-
    /// solve failure.
    ///
    /// Used by `pounce_sensitivity::PdSensBacksolver::solve_many` as
    /// the fastest tier of the JaxProblem `jacrev` backward path
    /// (pounce#77 follow-up).
    #[allow(clippy::too_many_arguments)]
    pub fn solve_many_cached_flat(
        &mut self,
        data: &IpoptDataHandle,
        cq: &IpoptCqHandle,
        nlp: &Rc<RefCell<dyn IpoptNlp>>,
        n_rhs: usize,
        rhs_flat: &[Number],
        lhs_flat: &mut [Number],
        block_dims: [usize; 8],
    ) -> Option<bool> {
        if n_rhs == 0 {
            return Some(true);
        }
        let total: usize = block_dims.iter().sum();
        if rhs_flat.len() != n_rhs * total || lhs_flat.len() != n_rhs * total {
            return Some(false);
        }
        let mut off = [0usize; 9];
        for i in 0..8 {
            off[i + 1] = off[i] + block_dims[i];
        }
        let n_x = block_dims[0];
        let n_s = block_dims[1];
        let n_y_c = block_dims[2];
        let n_y_d = block_dims[3];

        // Pull all blocks (same shape as `solve()`).
        let w = data.borrow().w.clone()?;
        let cq_ref = cq.borrow();
        let j_c = cq_ref.curr_jac_c();
        let j_d = cq_ref.curr_jac_d();
        let sigma_x = cq_ref.curr_sigma_x();
        let sigma_s = cq_ref.curr_sigma_s();
        let slack_x_l = cq_ref.curr_slack_x_l();
        let slack_x_u = cq_ref.curr_slack_x_u();
        let slack_s_l = cq_ref.curr_slack_s_l();
        let slack_s_u = cq_ref.curr_slack_s_u();
        drop(cq_ref);

        let nlp_ref = nlp.borrow();
        let px_l = nlp_ref.px_l();
        let px_u = nlp_ref.px_u();
        let pd_l = nlp_ref.pd_l();
        let pd_u = nlp_ref.pd_u();
        drop(nlp_ref);

        let curr = data.borrow().curr.clone()?;

        // Cache-tag check (same 13 tags as `solve()`).
        let cur_tags: [Tag; 13] = [
            w.as_tagged().get_tag(),
            j_c.as_tagged().get_tag(),
            j_d.as_tagged().get_tag(),
            curr.z_l.as_tagged().get_tag(),
            curr.z_u.as_tagged().get_tag(),
            curr.v_l.as_tagged().get_tag(),
            curr.v_u.as_tagged().get_tag(),
            slack_x_l.as_tagged().get_tag(),
            slack_x_u.as_tagged().get_tag(),
            slack_s_l.as_tagged().get_tag(),
            slack_s_u.as_tagged().get_tag(),
            sigma_x.as_tagged().get_tag(),
            sigma_s.as_tagged().get_tag(),
        ];
        if !self.matrix_considered || !self.last_dep_tags.map_or(false, |prev| prev == cur_tags) {
            return None;
        }

        // Concrete downcasts. Bail to closure-based fallback on any
        // type mismatch (homogeneous-on-non-empty included — the math
        // below assumes a real `[Number]` slice for slack / z / v).
        let slack_x_l_d = dense_slice_or_none(&*slack_x_l, block_dims[4])?;
        let slack_x_u_d = dense_slice_or_none(&*slack_x_u, block_dims[5])?;
        let slack_s_l_d = dense_slice_or_none(&*slack_s_l, block_dims[6])?;
        let slack_s_u_d = dense_slice_or_none(&*slack_s_u, block_dims[7])?;
        let blocks_z_l_d = dense_slice_or_none(&*curr.z_l, block_dims[4])?;
        let blocks_z_u_d = dense_slice_or_none(&*curr.z_u, block_dims[5])?;
        let blocks_v_l_d = dense_slice_or_none(&*curr.v_l, block_dims[6])?;
        let blocks_v_u_d = dense_slice_or_none(&*curr.v_u, block_dims[7])?;

        let exp_x_l = exp_pos_or_none(&*px_l)?;
        let exp_x_u = exp_pos_or_none(&*px_u)?;
        let exp_s_l = exp_pos_or_none(&*pd_l)?;
        let exp_s_u = exp_pos_or_none(&*pd_u)?;

        // Coeffs reuse the perturbation stashed by the most recent
        // `solve_once`.
        let d = self.perturb.borrow().current_perturbation();
        let coeffs = AugSysCoeffs {
            w: Some(&*w),
            w_factor: 1.0,
            d_x: Some(&*sigma_x),
            delta_x: d.delta_x,
            d_s: Some(&*sigma_s),
            delta_s: d.delta_s,
            j_c: &*j_c,
            d_c: None,
            delta_c: d.delta_c,
            j_d: &*j_d,
            d_d: None,
            delta_d: d.delta_d,
        };

        let aug_dim = n_x + n_s + n_y_c + n_y_d;
        // Column-major `(aug_dim, n_rhs)` packed buffer, single alloc.
        let mut aug_packed = vec![0.0 as Number; aug_dim * n_rhs];

        // ---------------- Phase 1 ----------------
        // For each k: build the aug-system RHS into column k of
        // aug_packed, all inline against raw slices.
        for k in 0..n_rhs {
            let r_base = k * total;
            let rhs_x = &rhs_flat[r_base + off[0]..r_base + off[1]];
            let rhs_s = &rhs_flat[r_base + off[1]..r_base + off[2]];
            let rhs_y_c = &rhs_flat[r_base + off[2]..r_base + off[3]];
            let rhs_y_d = &rhs_flat[r_base + off[3]..r_base + off[4]];
            let rhs_z_l = &rhs_flat[r_base + off[4]..r_base + off[5]];
            let rhs_z_u = &rhs_flat[r_base + off[5]..r_base + off[6]];
            let rhs_v_l = &rhs_flat[r_base + off[6]..r_base + off[7]];
            let rhs_v_u = &rhs_flat[r_base + off[7]..r_base + off[8]];

            let aug_col = &mut aug_packed[k * aug_dim..(k + 1) * aug_dim];
            let (aug_x, rest) = aug_col.split_at_mut(n_x);
            let (aug_s, rest) = rest.split_at_mut(n_s);
            let (aug_y_c, aug_y_d) = rest.split_at_mut(n_y_c);

            // aug_x = rhs_x + Px_L · S_xL⁻¹ · z_L − Px_U · S_xU⁻¹ · z_U
            aug_x.copy_from_slice(rhs_x);
            scatter_add_div(aug_x, exp_x_l, rhs_z_l, slack_x_l_d, 1.0);
            scatter_add_div(aug_x, exp_x_u, rhs_z_u, slack_x_u_d, -1.0);
            // aug_s = rhs_s + Pd_L · S_sL⁻¹ · v_L − Pd_U · S_sU⁻¹ · v_U
            aug_s.copy_from_slice(rhs_s);
            scatter_add_div(aug_s, exp_s_l, rhs_v_l, slack_s_l_d, 1.0);
            scatter_add_div(aug_s, exp_s_u, rhs_v_u, slack_s_u_d, -1.0);
            aug_y_c.copy_from_slice(rhs_y_c);
            aug_y_d.copy_from_slice(rhs_y_d);
        }

        // ---------------- Phase 2 ----------------
        let status = self
            .aug_solver
            .try_resolve_many_flat(&coeffs, &mut aug_packed, n_rhs)?;
        if status != ESymSolverStatus::Success {
            self.last_status = Some(status);
            return Some(false);
        }
        self.last_status = Some(status);

        // ---------------- Phase 3 ----------------
        // For each k: copy sol_x/s/y_c/y_d into lhs_flat, then build
        // sol_z_l/z_u/v_l/v_u from the bound-multiplier expansion.
        for k in 0..n_rhs {
            let r_base = k * total;
            let rhs_z_l = &rhs_flat[r_base + off[4]..r_base + off[5]];
            let rhs_z_u = &rhs_flat[r_base + off[5]..r_base + off[6]];
            let rhs_v_l = &rhs_flat[r_base + off[6]..r_base + off[7]];
            let rhs_v_u = &rhs_flat[r_base + off[7]..r_base + off[8]];

            let aug_col = &aug_packed[k * aug_dim..(k + 1) * aug_dim];
            let sol_x = &aug_col[..n_x];
            let sol_s = &aug_col[n_x..n_x + n_s];
            let sol_y_c = &aug_col[n_x + n_s..n_x + n_s + n_y_c];
            let sol_y_d = &aug_col[n_x + n_s + n_y_c..];

            let l_base = k * total;
            let (lhs_xs, lhs_zv) = lhs_flat[l_base..l_base + total].split_at_mut(off[4]);
            let (lhs_x, rest) = lhs_xs.split_at_mut(n_x);
            let (lhs_s, rest) = rest.split_at_mut(n_s);
            let (lhs_y_c, lhs_y_d) = rest.split_at_mut(n_y_c);
            lhs_x.copy_from_slice(sol_x);
            lhs_s.copy_from_slice(sol_s);
            lhs_y_c.copy_from_slice(sol_y_c);
            lhs_y_d.copy_from_slice(sol_y_d);

            let (lhs_z_l, rest) = lhs_zv.split_at_mut(block_dims[4]);
            let (lhs_z_u, rest) = rest.split_at_mut(block_dims[5]);
            let (lhs_v_l, lhs_v_u) = rest.split_at_mut(block_dims[6]);

            // sol_z_l[i] = (rhs_z_l[i] − z_l[i] · sol_x[exp_x_l[i]]) / slack_x_l[i]
            expand_bound_mult(
                lhs_z_l,
                rhs_z_l,
                blocks_z_l_d,
                sol_x,
                exp_x_l,
                slack_x_l_d,
                -1.0,
            );
            // sol_z_u[i] = (rhs_z_u[i] + z_u[i] · sol_x[exp_x_u[i]]) / slack_x_u[i]
            expand_bound_mult(
                lhs_z_u,
                rhs_z_u,
                blocks_z_u_d,
                sol_x,
                exp_x_u,
                slack_x_u_d,
                1.0,
            );
            expand_bound_mult(
                lhs_v_l,
                rhs_v_l,
                blocks_v_l_d,
                sol_s,
                exp_s_l,
                slack_s_l_d,
                -1.0,
            );
            expand_bound_mult(
                lhs_v_u,
                rhs_v_u,
                blocks_v_u_d,
                sol_s,
                exp_s_u,
                slack_s_u_d,
                1.0,
            );
        }

        Some(true)
    }

    /// One outer back-solve through the augmented system, including
    /// the `Px_L · S_xL⁻¹ · z_L` lifts on the RHS and the bound-
    /// multiplier expansion on the solution side. Mirrors
    /// `IpPDFullSpaceSolver::SolveOnce`.
    #[allow(clippy::too_many_arguments)]
    fn solve_once(
        &mut self,
        data: &IpoptDataHandle,
        b: &SolveBlocks<'_>,
        alpha: Number,
        beta: Number,
        rhs: &IteratesVector,
        res: &mut IteratesVectorMut,
        _resolve_with_better_quality: bool,
        mut pretend_singular: bool,
    ) -> bool {
        // Build aug-system primal RHS:
        //   augRhs_x = rhs.x + Px_L · S_xL⁻¹ · z_L − Px_U · S_xU⁻¹ · z_U
        let mut aug_rhs_x = rhs.x.make_new_copy();
        b.px_l
            .add_m_sinv_z(1.0, b.slack_x_l, &*rhs.z_l, &mut *aug_rhs_x);
        b.px_u
            .add_m_sinv_z(-1.0, b.slack_x_u, &*rhs.z_u, &mut *aug_rhs_x);

        let mut aug_rhs_s = rhs.s.make_new_copy();
        b.pd_l
            .add_m_sinv_z(1.0, b.slack_s_l, &*rhs.v_l, &mut *aug_rhs_s);
        b.pd_u
            .add_m_sinv_z(-1.0, b.slack_s_u, &*rhs.v_u, &mut *aug_rhs_s);

        // Solution slot for the aug-system (dx, ds, dy_c, dy_d).
        let mut sol = res.fresh_zeroed();

        // Number of negative eigenvalues we expect.
        let num_neg_evals = rhs.y_c.dim() + rhs.y_d.dim();

        let curr_mu = data.borrow().curr_mu;

        // Upstream's `IpPDFullSpaceSolver::SolveOnce` (cpp:457-482)
        // splits on `(uptodate && !pretend_singular)`: if the matrix is
        // unchanged since the last `SolveOnce` and we are not faking a
        // singularity, reuse the existing perturbation, do a single
        // back-solve with `check_inertia=false`, and return. Iterative
        // refinement and the post-`IncreaseQuality` retry both land
        // here. Calling `ConsiderNewSystem` again on a same-matrix
        // re-solve would corrupt the perturbation handler's
        // `delta_x_last` bookkeeping.
        if self.matrix_considered && !pretend_singular {
            let d = self.perturb.borrow().current_perturbation();
            let coeffs = AugSysCoeffs {
                w: Some(b.w),
                w_factor: 1.0,
                d_x: Some(b.sigma_x),
                delta_x: d.delta_x,
                d_s: Some(b.sigma_s),
                delta_s: d.delta_s,
                j_c: b.j_c,
                d_c: None,
                delta_c: d.delta_c,
                j_d: b.j_d,
                d_d: None,
                delta_d: d.delta_d,
            };
            let aug_rhs = AugSysRhs {
                rhs_x: &*aug_rhs_x,
                rhs_s: &*aug_rhs_s,
                rhs_c: &*rhs.y_c,
                rhs_d: &*rhs.y_d,
            };
            let mut aug_sol = AugSysSol {
                sol_x: &mut *sol.x,
                sol_s: &mut *sol.s,
                sol_c: &mut *sol.y_c,
                sol_d: &mut *sol.y_d,
            };
            // Same matrix, same perturbations, inertia already known —
            // use the cached factor and avoid the per-call refactor
            // that otherwise dominates MA57 wall-time on long iter-ref
            // loops (cont5_2_4_l drops 97s → ~30s).
            let retval = self.aug_solver.resolve(&coeffs, &aug_rhs, &mut aug_sol);
            if retval != ESymSolverStatus::Success {
                return false;
            }
            // Stash perturbations on data, expand bound multipliers,
            // assemble final res, and return — skipping the
            // escalation loop entirely (matches upstream's `if(uptodate
            // && !pretend_singular)` branch in IpPDFullSpaceSolver.cpp).
            {
                let mut dm = data.borrow_mut();
                dm.perturbations.delta_x = d.delta_x;
                dm.perturbations.delta_s = d.delta_s;
                dm.perturbations.delta_c = d.delta_c;
                dm.perturbations.delta_d = d.delta_d;
            }
            expand_bound_multipliers(b, rhs, &mut sol);
            let frozen_sol = sol.freeze();
            res.add_one_vector(alpha, &frozen_sol, beta);
            return true;
        }

        // gh#1098: the slack-block perturbation is budgeted by the number
        // of slack rows of this aug-system (`PdPerturbationHandler::
        // delta_s_fact_effective`). Taken from `Σ_s`, whose dimension is
        // `m_d` on the main and the restoration NLP alike.
        self.perturb.borrow_mut().delta_s_rows = b.sigma_s.dim();
        let mut deltas = self
            .perturb
            .borrow_mut()
            .consider_new_system(curr_mu, Some(&IpoptDataSink(data)));
        let Some(mut d) = deltas.take() else {
            return false;
        };

        let mut count = 0_i32;
        let mut retval;
        loop {
            // pounce#244: the body of this loop is a full KKT factorization
            // — the escalation path retries with a larger perturbation until
            // the augmented system has the right inertia, and on a hard,
            // ill-conditioned system that can be many refactorizations under
            // one outer iteration. Abort between factorizations when the
            // shared deadline is crossed so the solve cannot overshoot the
            // budget by that whole sweep. `data`'s deadline is the caller's
            // global budget; `false` unwinds to the outer loop's post-KKT
            // time-limit check. A deadline already crossed on entry returns
            // before the first factorization; otherwise overshoot is bounded
            // to one.
            //
            // pounce#254: `deadline_exceeded` is reactive — it fires only
            // once a factorization has already run the clock past the budget.
            // Because a single feral factorization is uninterruptible (feral
            // 0.14 exposes no in-factor cancel hook; see
            // `dev-notes/feral-factor-interrupt.md`), that still lets one
            // whole factorization overshoot. `predict_factor_overshoot` is the
            // proactive complement: once a factorization has been observed to
            // cost a large fraction of the budget, refuse to start another the
            // remaining budget cannot cover, so the doomed factorization never
            // begins.
            if deadline_exceeded(data) || self.predict_factor_overshoot(data) {
                return false;
            }
            if pretend_singular {
                retval = ESymSolverStatus::Singular;
                pretend_singular = false;
            } else {
                count += 1;
                // Stand the inertia check down only when the curvature
                // test can actually take its place: that test reads the
                // backend's negative-eigenvalue count, so a backend
                // without an inertia keeps the check rather than ending
                // up with neither (`IpPDFullSpaceSolver.cpp:515-518`,
                // whose DBG_ASSERT states the same requirement).
                let check_inertia =
                    self.neg_curv_test_tol <= 0.0 || !self.aug_solver.provides_inertia();
                let coeffs = AugSysCoeffs {
                    w: Some(b.w),
                    w_factor: 1.0,
                    d_x: Some(b.sigma_x),
                    delta_x: d.delta_x,
                    d_s: Some(b.sigma_s),
                    delta_s: d.delta_s,
                    j_c: b.j_c,
                    d_c: None,
                    delta_c: d.delta_c,
                    j_d: b.j_d,
                    d_d: None,
                    delta_d: d.delta_d,
                };
                let aug_rhs = AugSysRhs {
                    rhs_x: &*aug_rhs_x,
                    rhs_s: &*aug_rhs_s,
                    rhs_c: &*rhs.y_c,
                    rhs_d: &*rhs.y_d,
                };
                let mut aug_sol = AugSysSol {
                    sol_x: &mut *sol.x,
                    sol_s: &mut *sol.s,
                    sol_c: &mut *sol.y_c,
                    sol_d: &mut *sol.y_d,
                };
                // pounce#254: time this factorization and remember the worst
                // single-factorization cost seen so far, which feeds the
                // predictive guard above. Only the true factorization path is
                // measured — the cheap cached back-solve / iterative-refinement
                // re-solves never widen the estimate.
                let t_wall = wallclock_time();
                let t_cpu = cpu_time();
                retval = self.aug_solver.solve(
                    &coeffs,
                    &aug_rhs,
                    &mut aug_sol,
                    check_inertia,
                    num_neg_evals,
                );
                let d_wall = wallclock_time() - t_wall;
                let d_cpu = cpu_time() - t_cpu;
                if d_wall > self.max_factor_wall {
                    self.max_factor_wall = d_wall;
                }
                if d_cpu > self.max_factor_cpu {
                    self.max_factor_cpu = d_cpu;
                }
            }

            if retval == ESymSolverStatus::FatalError {
                return false;
            }

            // gh#1460: the negative-eigenvalue count is right, but read from
            // pivots at rounding level, so it can be right by chance. Both
            // outcomes are logged, and `issue_1460_noise_inertia_match.rs`
            // counts them.
            if retval == ESymSolverStatus::Success && self.aug_solver.inertia_match_is_noise() {
                if Self::step_runs_off(b, &sol, d.delta_x, d.delta_s) {
                    tracing::debug!(target: "pounce::kkt",
                        "the inertia match is noise and the step has no curvature: \
                         taking the matrix as singular");
                    retval = ESymSolverStatus::Singular;
                } else {
                    tracing::debug!(target: "pounce::kkt",
                        "the inertia match is noise but the step has curvature: \
                         accepting it");
                }
            }

            if retval == ESymSolverStatus::Singular && (rhs.y_c.dim() + rhs.y_d.dim() > 0) {
                let curr_mu = data.borrow().curr_mu;
                // gh#981: tell the handler whether this `Singular` is a
                // zero pivot the solver found or an inertia count it
                // declined to trust; only the former can refute a gh#592
                // walk-back.
                let certified = self.aug_solver.singularity_certified();
                let next = self.perturb.borrow_mut().perturb_for_singular_with(
                    curr_mu,
                    certified,
                    Some(&IpoptDataSink(data)),
                );
                let Some(nd) = next else { return false };
                d = nd;
            } else if retval == ESymSolverStatus::WrongInertia
                && self.aug_solver.number_of_neg_evals() < num_neg_evals
            {
                let mut assume_singular = true;
                if !self.augsys_improved {
                    self.escalate_aug_quality();
                    if self.augsys_improved {
                        data.borrow_mut().append_info_string("q");
                        assume_singular = false;
                    }
                }
                if assume_singular {
                    let curr_mu = data.borrow().curr_mu;
                    let next = self
                        .perturb
                        .borrow_mut()
                        .perturb_for_singular(curr_mu, Some(&IpoptDataSink(data)));
                    let Some(nd) = next else { return false };
                    d = nd;
                    data.borrow_mut().append_info_string("a");
                }
            } else if retval == ESymSolverStatus::WrongInertia
                || retval == ESymSolverStatus::Singular
            {
                let curr_mu = data.borrow().curr_mu;
                let next = self
                    .perturb
                    .borrow_mut()
                    .perturb_for_wrong_inertia(curr_mu, Some(&IpoptDataSink(data)));
                let Some(nd) = next else { return false };
                d = nd;
            } else if retval == ESymSolverStatus::Success
                && self.neg_curv_test_tol > 0.0
                && self.aug_solver.provides_inertia()
            {
                // Inertia-free curvature test — `IpPDFullSpaceSolver.cpp:592-634`
                // (Zavala & Chiang 2014). Reached only on `Success`: the
                // arms above cover every other status, and the factorization
                // above ran with `check_inertia = false` precisely because
                // this tolerance is positive, so a wrong inertia arrives here
                // as a *successful* solve. Instead of trusting the inertia we
                // ask whether the direction the system produced actually has
                // sufficient positive curvature; if it does not, escalate the
                // primal regularization exactly as a WrongInertia would and
                // refactor.
                let neg_values = self.aug_solver.number_of_neg_evals();
                if neg_values != num_neg_evals {
                    let x_w_x = Self::curvature_measure(
                        b,
                        &sol,
                        self.neg_curv_test_reg,
                        d.delta_x,
                        d.delta_s,
                    );
                    let xs_nrmsq = sol.x.nrm2().powi(2) + sol.s.nrm2().powi(2);
                    tracing::debug!(target: "pounce::kkt",
                        "inertia heuristic: xWx = {:e} xx = {:e}", x_w_x, xs_nrmsq);
                    if x_w_x < self.neg_curv_test_tol * xs_nrmsq {
                        let curr_mu = data.borrow().curr_mu;
                        let next = self
                            .perturb
                            .borrow_mut()
                            .perturb_for_wrong_inertia(curr_mu, Some(&IpoptDataSink(data)));
                        let Some(nd) = next else { return false };
                        d = nd;
                        retval = ESymSolverStatus::WrongInertia;
                    }
                }
            }

            if retval == ESymSolverStatus::Success {
                break;
            }
        }
        let _ = count;

        // Stash the perturbation on data — upstream calls
        // `IpData().setPDPert(...)` here.
        {
            let mut dm = data.borrow_mut();
            dm.perturbations.delta_x = d.delta_x;
            dm.perturbations.delta_s = d.delta_s;
            dm.perturbations.delta_c = d.delta_c;
            dm.perturbations.delta_d = d.delta_d;
        }

        // Mark this matrix as "considered" so subsequent `solve_once`
        // re-calls within the same outer `solve()` (iterative refinement
        // / quality retry) take the single-solve path above.
        self.matrix_considered = true;

        expand_bound_multipliers(b, rhs, &mut sol);

        // res = α · sol + β · res
        let frozen_sol = sol.freeze();
        res.add_one_vector(alpha, &frozen_sol, beta);
        true
    }

    /// Whether a step from a factor whose inertia is noise runs off along a
    /// direction the matrix does not determine (gh#1460). Such a step has
    /// almost no curvature. On eigena2 one had length 14, right after one of
    /// length 2.5e-7.
    ///
    /// Three kinds of step are left alone:
    ///
    /// - One with clearly negative curvature. The right inertia promises
    ///   positive curvature along the constraints, not for a step that also
    ///   moves toward them.
    /// - One whose curvature comes from the barrier (gh#1462). `Σ` is positive
    ///   by construction, so where it outweighs the Hessian the curvature is
    ///   positive whatever the inertia count says, and it determines the length
    ///   of the step. eigena2 has no such term: all of its curvature is the
    ///   Hessian's.
    /// - One the Hessian does not act on, as in any linear program. No
    ///   curvature says nothing there, and a long step does no harm where the
    ///   problem is linear.
    ///
    /// Refusing those, or every noise match, breaks models that solve today;
    /// see `dev-notes/issue-1460-noise-inertia-match.md`.
    fn step_runs_off(
        b: &SolveBlocks<'_>,
        sol: &IteratesVectorMut,
        delta_x: Number,
        delta_s: Number,
    ) -> bool {
        let x_w_x = Self::curvature_measure(b, sol, true, delta_x, delta_s);
        let xs_nrmsq = sol.x.nrm2().powi(2) + sol.s.nrm2().powi(2);
        let flat = x_w_x.abs() < NOISE_MATCH_CURV_TOL * xs_nrmsq;
        if !flat {
            return false;
        }

        let mut tmp = sol.x.make_new_copy();
        tmp.element_wise_multiply(b.sigma_x);
        let mut barrier = tmp.dot(&*sol.x);
        let mut s_tmp = sol.s.make_new_copy();
        s_tmp.element_wise_multiply(b.sigma_s);
        barrier += s_tmp.dot(&*sol.s);

        b.w.mult_vector(1.0, &*sol.x, 0.0, &mut *tmp);
        let hessian = tmp.dot(&*sol.x);
        barrier <= hessian.abs() && tmp.amax() > 0.0
    }

    /// Curvature of the computed direction in the primal block —
    /// `xWx` in `IpPDFullSpaceSolver.cpp:600-621`:
    ///
    /// ```text
    ///   dxᵀ W dx + dxᵀ Σ_x dx + dsᵀ Σ_s ds  [+ δ_x dxᵀdx + δ_s dsᵀds]
    /// ```
    ///
    /// The bracketed primal-regularization term is included only when
    /// `neg_curv_test_reg` is on (upstream's default). The operation
    /// order mirrors upstream's — copy, scale, dot — so the result is
    /// bit-comparable rather than merely algebraically equal.
    fn curvature_measure(
        b: &SolveBlocks<'_>,
        sol: &IteratesVectorMut,
        with_regularization: bool,
        delta_x: Number,
        delta_s: Number,
    ) -> Number {
        let mut x_tmp = sol.x.make_new();
        b.w.mult_vector(1.0, &*sol.x, 0.0, &mut *x_tmp);
        let mut x_w_x = x_tmp.dot(&*sol.x);

        x_tmp.copy(&*sol.x);
        x_tmp.element_wise_multiply(b.sigma_x);
        x_w_x += x_tmp.dot(&*sol.x);

        let mut s_tmp = sol.s.make_new_copy();
        s_tmp.element_wise_multiply(b.sigma_s);
        x_w_x += s_tmp.dot(&*sol.s);

        if with_regularization {
            x_tmp.copy(&*sol.x);
            x_tmp.scal(delta_x);
            x_w_x += x_tmp.dot(&*sol.x);

            s_tmp.copy(&*sol.s);
            s_tmp.scal(delta_s);
            x_w_x += s_tmp.dot(&*sol.s);
        }

        x_w_x
    }

    /// `resid = M · res − rhs` per `ComputeResiduals`. Skips terms
    /// whose perturbation is exactly zero.
    fn compute_residuals(
        &self,
        _data: &IpoptDataHandle,
        b: &SolveBlocks<'_>,
        rhs: &IteratesVector,
        res: &IteratesVectorMut,
        resid: &mut IteratesVectorMut,
    ) {
        let d = self.perturb.borrow().current_perturbation();

        // x: W·res.x + J_c^T·res.y_c + J_d^T·res.y_d
        //    − Px_L·res.z_L + Px_U·res.z_U + δ_x·res.x − rhs.x
        b.w.mult_vector(1.0, &*res.x, 0.0, &mut *resid.x);
        b.j_c.trans_mult_vector(1.0, &*res.y_c, 1.0, &mut *resid.x);
        b.j_d.trans_mult_vector(1.0, &*res.y_d, 1.0, &mut *resid.x);
        b.px_l.mult_vector(-1.0, &*res.z_l, 1.0, &mut *resid.x);
        b.px_u.mult_vector(1.0, &*res.z_u, 1.0, &mut *resid.x);
        // resid.x += δ_x·res.x − rhs.x
        resid
            .x
            .add_two_vectors(d.delta_x, &*res.x, -1.0, &*rhs.x, 1.0);

        // s: Pd_U·res.v_U − Pd_L·res.v_L − res.y_d − rhs.s + δ_s·res.s
        b.pd_u.mult_vector(1.0, &*res.v_u, 0.0, &mut *resid.s);
        b.pd_l.mult_vector(-1.0, &*res.v_l, 1.0, &mut *resid.s);
        resid.s.add_two_vectors(-1.0, &*res.y_d, -1.0, &*rhs.s, 1.0);
        if d.delta_s != 0.0 {
            resid.s.axpy(d.delta_s, &*res.s);
        }

        // c: J_c·res.x − δ_c·res.y_c − rhs.y_c
        b.j_c.mult_vector(1.0, &*res.x, 0.0, &mut *resid.y_c);
        resid
            .y_c
            .add_two_vectors(-d.delta_c, &*res.y_c, -1.0, &*rhs.y_c, 1.0);

        // d: J_d·res.x − res.s − rhs.y_d − δ_d·res.y_d
        b.j_d.mult_vector(1.0, &*res.x, 0.0, &mut *resid.y_d);
        resid
            .y_d
            .add_two_vectors(-1.0, &*res.s, -1.0, &*rhs.y_d, 1.0);
        if d.delta_d != 0.0 {
            resid.y_d.axpy(-d.delta_d, &*res.y_d);
        }

        // zL: res.z_L · slack_x_L + (Px_L^T·res.x) · z_L − rhs.z_L
        resid.z_l.copy(&*res.z_l);
        resid.z_l.element_wise_multiply(b.slack_x_l);
        let mut tmp_zl = b.z_l.make_new();
        b.px_l.trans_mult_vector(1.0, &*res.x, 0.0, &mut *tmp_zl);
        tmp_zl.element_wise_multiply(b.z_l);
        resid
            .z_l
            .add_two_vectors(1.0, &*tmp_zl, -1.0, &*rhs.z_l, 1.0);

        // zU: res.z_U · slack_x_U − (Px_U^T·res.x) · z_U − rhs.z_U
        resid.z_u.copy(&*res.z_u);
        resid.z_u.element_wise_multiply(b.slack_x_u);
        let mut tmp_zu = b.z_u.make_new();
        b.px_u.trans_mult_vector(1.0, &*res.x, 0.0, &mut *tmp_zu);
        tmp_zu.element_wise_multiply(b.z_u);
        resid
            .z_u
            .add_two_vectors(-1.0, &*tmp_zu, -1.0, &*rhs.z_u, 1.0);

        // vL: res.v_L · slack_s_L + (Pd_L^T·res.s) · v_L − rhs.v_L
        resid.v_l.copy(&*res.v_l);
        resid.v_l.element_wise_multiply(b.slack_s_l);
        let mut tmp_vl = b.v_l.make_new();
        b.pd_l.trans_mult_vector(1.0, &*res.s, 0.0, &mut *tmp_vl);
        tmp_vl.element_wise_multiply(b.v_l);
        resid
            .v_l
            .add_two_vectors(1.0, &*tmp_vl, -1.0, &*rhs.v_l, 1.0);

        // vU: res.v_U · slack_s_U − (Pd_U^T·res.s) · v_U − rhs.v_U
        resid.v_u.copy(&*res.v_u);
        resid.v_u.element_wise_multiply(b.slack_s_u);
        let mut tmp_vu = b.v_u.make_new();
        b.pd_u.trans_mult_vector(1.0, &*res.s, 0.0, &mut *tmp_vu);
        tmp_vu.element_wise_multiply(b.v_u);
        resid
            .v_u
            .add_two_vectors(-1.0, &*tmp_vu, -1.0, &*rhs.v_u, 1.0);
    }

    /// `nrm_resid / (min(nrm_res, max_cond·nrm_rhs) + nrm_rhs)`, with
    /// `max_cond = 1e6`. Mirrors `ComputeResidualRatio`.
    fn compute_residual_ratio(
        &self,
        rhs: &IteratesVector,
        res: &IteratesVectorMut,
        resid: &IteratesVectorMut,
    ) -> Number {
        let nrm_rhs = rhs.amax();
        let nrm_res = res.amax();
        let nrm_resid = resid.amax();
        if nrm_rhs + nrm_res == 0.0 {
            nrm_resid
        } else {
            let max_cond = 1e6;
            nrm_resid / (nrm_res.min(max_cond * nrm_rhs) + nrm_rhs)
        }
    }
}

impl PdSystemSolver for PdFullSpaceSolver {
    fn solve_status(&self) -> ESymSolverStatus {
        self.last_status.unwrap_or(ESymSolverStatus::FatalError)
    }
}

/// Cooperative time-budget check for the KKT solve (pounce#244).
///
/// Reads the shared per-solve [`Deadline`](pounce_common::timing::Deadline)
/// off [`IpoptData`](crate::ipopt_data::IpoptData) — the same instance the
/// outer loop, the line search, and the restoration inner IPM consult —
/// and reports whether either the wall or CPU budget has been crossed.
/// [`PdFullSpaceSolver::solve`] / [`PdFullSpaceSolver::solve_once`] call it
/// between their major factorization steps so an over-budget solve aborts
/// promptly instead of running a whole inertia-correction /
/// iterative-refinement sweep to completion.
///
/// A single outer iteration of a large, ill-conditioned NLP is dominated
/// by the KKT factorization, and the inertia-correction loop can refactor
/// several times before the augmented system has the right inertia. #242
/// only checked the deadline *after* the search direction was fully
/// computed, so that whole multi-factorization sweep overshot the requested
/// budget (the reported 2 s → 12.7 s single-NLP probe, "unchanged by #242").
/// Checking here bounds the overshoot to roughly one factorization.
///
/// Returns `false` when no deadline is installed (the direct-driver /
/// unit-test paths), leaving those on the coarse `overall_alg`-timer gate
/// in [`crate::conv_check`]. Aborting with `false` is safe: `solve` only
/// promotes the computed `delta` onto `IpoptData` on a `true` return, so a
/// deadline abort leaves `data.curr` / `data.delta` untouched, and the
/// caller's post-KKT deadline check then terminates with the time-limit
/// status (returning the last accepted iterate) rather than treating the
/// abort as a step-computation failure that would enter restoration.
fn deadline_exceeded(data: &IpoptDataHandle) -> bool {
    data.borrow()
        .deadline
        .as_ref()
        .is_some_and(|d| d.exceeded().is_some())
}

/// Core decision of [`PdFullSpaceSolver::predict_factor_overshoot`], split
/// out as a free function so the guard logic is unit-testable against a
/// hand-built [`Deadline`] and synthetic factorization-cost estimates
/// without standing up a whole solver (pounce#254).
///
/// Fires when the worst single factorization observed so far is both a
/// large-enough fraction of the whole budget (`>= FACTOR_OVERSHOOT_BUDGET_FRACTION`)
/// *and* larger than the budget still remaining on either the wall or the
/// CPU clock — i.e. starting one more factorization of that size would
/// overshoot. The fraction gate keeps the guard dormant on ordinary solves
/// whose factorizations are a small slice of the budget. Zero estimates
/// (no factorization measured yet) never fire.
fn factor_overshoot_predicted(
    max_factor_wall: Number,
    max_factor_cpu: Number,
    deadline: &pounce_common::timing::Deadline,
) -> bool {
    let wall_gate = max_factor_wall > 0.0
        && max_factor_wall >= FACTOR_OVERSHOOT_BUDGET_FRACTION * deadline.max_wall()
        && deadline.remaining_wall() < max_factor_wall;
    let cpu_gate = max_factor_cpu > 0.0
        && max_factor_cpu >= FACTOR_OVERSHOOT_BUDGET_FRACTION * deadline.max_cpu()
        && deadline.remaining_cpu() < max_factor_cpu;
    wall_gate || cpu_gate
}

/// A direction of negative curvature at the current iterate, as returned by
/// [`PdFullSpaceSolver::negative_curvature_direction`] (gh #797).
pub struct NegativeCurvature {
    /// The direction. Only the `x` and `s` blocks are populated — every dual
    /// block is zero — and the primal part has unit infinity-norm, so a step
    /// length multiplying it is in the iterate's own units.
    pub delta: crate::iterates_vector::IteratesVector,
    /// The measured `dᵀ(W + Σ)d` for [`Self::delta`]. Strictly negative
    /// whenever a value is returned: it is what makes the direction one the
    /// barrier objective *decreases* along to second order, and the caller
    /// sizes its sufficient-decrease test from it.
    pub curvature: Number,
}

/// First rung of the probe's `δ_x` ladder (gh #797). Deliberately below the
/// perturbation handler's own first trial (`delta_xs_init`, `1e-4`): the
/// ladder's *first successful* rung is what brackets `-λ_min` of the reduced
/// Hessian, and a coarser start brackets it more loosely and weakens the
/// inverse iteration that follows. It does not go all the way down to
/// `delta_xs_min` (`1e-20`) for the mirror-image reason — twelve more rungs
/// buys a sharper bracket only on a model whose reduced Hessian is barely
/// indefinite, and every rung is a factorization.
const NEG_CURV_DELTA_MIN: Number = 1e-8;
/// Ceiling of that ladder. Matches the perturbation handler's own
/// `delta_xs_max` (`max_hessian_perturbation`, `1e20`): past it the shifted
/// matrix no longer describes the model, and a reduced Hessian that indefinite
/// is not something one escape step is going to fix.
const NEG_CURV_DELTA_MAX: Number = 1e20;
/// Ladder ratio. The rung that first fixes the inertia then brackets `-λ_min`
/// of the reduced Hessian within this factor, which is what makes the
/// subsequent inverse iteration converge quickly.
const NEG_CURV_DELTA_FACTOR: Number = 10.0;
/// Hard cap on factorizations the probe may spend. The ladder from
/// [`NEG_CURV_DELTA_MIN`] to [`NEG_CURV_DELTA_MAX`] is 29 rungs plus the
/// unperturbed one it starts at, so the cap does not truncate it; it is the
/// backstop that bounds the cost if the ladder is ever widened, and it is
/// spent at most `neg_curv_escapes` times per solve. Every converged solve
/// whose reduced Hessian is positive definite — which is all of them but the
/// gh #797 shape — pays exactly one factorization and stops.
const NEG_CURV_MAX_FACTORIZATIONS: usize = 30;
/// Inverse-iteration steps (the first is the factorization's own solve, the
/// rest are back-solves against the cached factor). Every candidate is
/// measured, so an extra step can only improve the answer, never invalidate
/// it.
///
/// This was three, on the reasoning that three "is enough to separate `λ_min`
/// from `λ_2` at the ladder's resolution". That is only true when the shift is
/// close to `|λ_min|`, and the bare ×10 ladder does not deliver that: landing a
/// decade high leaves a spectral ratio near one, where each back-solve buys
/// almost no separation. Measured on `min ½(x₀² − 1.05·x₁²)` over `[−2, 2]²`,
/// three steps amplify the negative direction by 1.9× and the probe declines;
/// the solve then reports `Solve_Succeeded` at the saddle. The bracket
/// bisection in [`PdFullSpaceSolver::negative_curvature_direction`] fixes the
/// shift, and this raises the iteration budget so a merely *awkward* spectrum
/// is not fatal either. `crates/pounce-qp/src/negcurv.rs` uses 20 for the same
/// search, and the cost is one back-solve per step against a factor that has
/// already been computed.
const NEG_CURV_INVERSE_ITERS: usize = 20;
/// Relative change in the Rayleigh quotient, or infinity-norm change in the
/// unit-scaled iterate, below which an inverse-iteration step counts as having
/// moved nothing (gh#1400). Only consulted while the quotient is non-negative.
const NEG_CURV_STAGNATION_RTOL: Number = 1e-6;
/// Consecutive non-moving, non-negative steps after which the inverse
/// iteration stops instead of spending the rest of
/// [`NEG_CURV_INVERSE_ITERS`] (gh#1400).
const NEG_CURV_STAGNATION_STEPS: usize = 2;
/// Geometric bisections of the `[δ/factor, δ]` bracket the ladder leaves, to
/// stop a decade-wide overshoot from starving the inverse iteration above.
/// Mirrors `neg_curv_shift_refinements` on the QP arm (gh#848); each costs one
/// factorization, and eight takes a decade-wide bracket to about 2%.
const NEG_CURV_SHIFT_REFINEMENTS: usize = 8;

/// Write a deterministic, index-dependent seed into `v`, returning `false`
/// when the vector is not dense (the restoration inner IPM's compound
/// iterate, which this probe declines to answer for).
///
/// The values come from SplitMix64 on the *global* index — `offset` is the
/// count of entries already written into earlier blocks — so the `x` and `s`
/// blocks of one seed never repeat each other, and the same model always
/// probes with the same vector on every platform.
///
/// A structured seed is what does not work here. The all-ones vector is the
/// obvious choice and it is orthogonal to the negative-curvature direction of
/// the gh #797 reproducer: `nonconvex_qp`'s reduced Hessian is negative along
/// `(1,-1)`, which is exactly the direction a symmetric seed cannot see. A
/// symmetric model is the case this probe exists for, so the seed has to
/// break symmetry by construction.
fn fill_probe_seed(v: &mut dyn Vector, offset: usize) -> bool {
    let Some(dense) = v.as_any_mut().downcast_mut::<DenseVector>() else {
        return false;
    };
    for (i, slot) in dense.values_mut().iter_mut().enumerate() {
        let mut z = ((offset + i) as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        // Uniform on [-1, 1) from the top 53 bits.
        *slot = ((z >> 11) as Number) / ((1u64 << 53) as Number) * 2.0 - 1.0;
    }
    true
}

/// The augmented system the probe factors: the step computation's own
/// matrix with both primal blocks shifted by `delta` and **both dual
/// perturbations pinned to zero**, so the direction it produces stays in
/// `null(J_c)` and on `J_d d_x = d_s`.
fn neg_curv_coeffs<'a>(b: &SolveBlocks<'a>, delta: Number) -> AugSysCoeffs<'a> {
    AugSysCoeffs {
        w: Some(b.w),
        w_factor: 1.0,
        d_x: Some(b.sigma_x),
        delta_x: delta,
        d_s: Some(b.sigma_s),
        delta_s: delta,
        j_c: b.j_c,
        d_c: None,
        delta_c: 0.0,
        j_d: b.j_d,
        d_d: None,
        delta_d: 0.0,
    }
}

/// Bag of borrowed blocks used by both `solve_once` and
/// `compute_residuals` — keeps argument lists tractable.
struct SolveBlocks<'a> {
    w: &'a dyn SymMatrix,
    j_c: &'a dyn Matrix,
    j_d: &'a dyn Matrix,
    px_l: &'a dyn Matrix,
    px_u: &'a dyn Matrix,
    pd_l: &'a dyn Matrix,
    pd_u: &'a dyn Matrix,
    z_l: &'a dyn Vector,
    z_u: &'a dyn Vector,
    v_l: &'a dyn Vector,
    v_u: &'a dyn Vector,
    slack_x_l: &'a dyn Vector,
    slack_x_u: &'a dyn Vector,
    slack_s_l: &'a dyn Vector,
    slack_s_u: &'a dyn Vector,
    sigma_x: &'a dyn Vector,
    sigma_s: &'a dyn Vector,
}

/// Helper trait extension on `IteratesVectorMut` for fresh zeroed
/// allocations matching the same shape — the shape lives implicitly
/// in the existing components' `dim()`.
trait FreshZeroed {
    fn fresh_zeroed(&self) -> IteratesVectorMut;
}

impl FreshZeroed for IteratesVectorMut {
    fn fresh_zeroed(&self) -> IteratesVectorMut {
        IteratesVectorMut {
            x: self.x.make_new(),
            s: self.s.make_new(),
            y_c: self.y_c.make_new(),
            y_d: self.y_d.make_new(),
            z_l: self.z_l.make_new(),
            z_u: self.z_u.make_new(),
            v_l: self.v_l.make_new(),
            v_u: self.v_u.make_new(),
        }
    }
}

/// Snapshot a mutable iterate into a frozen, shareable copy without
/// consuming it. Used to remember `res_in` when β ≠ 0.
fn snapshot_mut(m: &IteratesVectorMut) -> IteratesVector {
    let mut out = m.fresh_zeroed();
    out.x.copy(&*m.x);
    out.s.copy(&*m.s);
    out.y_c.copy(&*m.y_c);
    out.y_d.copy(&*m.y_d);
    out.z_l.copy(&*m.z_l);
    out.z_u.copy(&*m.z_u);
    out.v_l.copy(&*m.v_l);
    out.v_u.copy(&*m.v_u);
    out.freeze()
}

/// Convert a frozen `IteratesVector` back to a mutable owned form.
/// Allocates fresh storage and copies; the iterative-refinement loop
/// re-freezes/thaws once per iteration, so a single per-component
/// copy is acceptable.
/// Expand the four bound-multiplier blocks of `sol` from the just-
/// computed primal-step blocks (`sol.x`, `sol.s`):
///
/// ```text
/// sol.z_L = S_xL⁻¹ · (rhs.z_L − z_L · (Px_L^T · sol.x))
/// sol.z_U = S_xU⁻¹ · (rhs.z_U + z_U · (Px_U^T · sol.x))
/// sol.v_L = S_sL⁻¹ · (rhs.v_L − v_L · (Pd_L^T · sol.s))
/// sol.v_U = S_sU⁻¹ · (rhs.v_U + v_U · (Pd_U^T · sol.s))
/// ```
///
/// Encoded via `SinvBlrmZMTdBr` with `α = ±1`. Mirrors the bound-
/// multiplier expansion at the bottom of upstream's
/// `IpPDFullSpaceSolver::SolveOnce`.
fn expand_bound_multipliers(
    b: &SolveBlocks<'_>,
    rhs: &IteratesVector,
    sol: &mut IteratesVectorMut,
) {
    b.px_l
        .sinv_blrm_zmt_dbr(-1.0, b.slack_x_l, &*rhs.z_l, b.z_l, &*sol.x, &mut *sol.z_l);
    b.px_u
        .sinv_blrm_zmt_dbr(1.0, b.slack_x_u, &*rhs.z_u, b.z_u, &*sol.x, &mut *sol.z_u);
    b.pd_l
        .sinv_blrm_zmt_dbr(-1.0, b.slack_s_l, &*rhs.v_l, b.v_l, &*sol.s, &mut *sol.v_l);
    b.pd_u
        .sinv_blrm_zmt_dbr(1.0, b.slack_s_u, &*rhs.v_u, b.v_u, &*sol.s, &mut *sol.v_u);
}

/// Copy a `DenseVector`'s materialized values into `dst`. Used by
/// `solve_many_cached` to pack the aug-system RHS into a column of the
/// flat `aug_packed` buffer.
fn copy_vector_to_slice(src: &dyn Vector, dst: &mut [Number]) {
    if dst.is_empty() {
        return;
    }
    let dv = src
        .as_any()
        .downcast_ref::<pounce_linalg::dense_vector::DenseVector>()
        .expect("solve_many_cached requires DenseVector blocks");
    if dv.is_homogeneous() {
        let v = dv.scalar();
        dst.iter_mut().for_each(|x| *x = v);
    } else {
        dst.copy_from_slice(dv.values());
    }
}

/// Inverse of [`copy_vector_to_slice`]: write `src` into a
/// `DenseVector` in place.
fn set_vector_from_slice(dst: &mut dyn Vector, src: &[Number]) {
    if src.is_empty() {
        return;
    }
    let dv = dst
        .as_any_mut()
        .downcast_mut::<pounce_linalg::dense_vector::DenseVector>()
        .expect("solve_many_cached requires DenseVector blocks");
    dv.set_values(src);
}

/// Downcast a `dyn Vector` block to its concrete `DenseVector` slice.
/// Returns `None` if the block is not a `DenseVector`, or if the block
/// is non-empty but stored as a homogeneous scalar (the
/// `solve_many_cached_flat` fast path needs a real slice for its
/// inline scatter loops; the closure-based fallback handles
/// homogeneous-on-non-empty correctly via `add_m_sinv_z` / `sinv_blrm_zmt_dbr`).
fn dense_slice_or_none(v: &dyn Vector, expected_dim: usize) -> Option<&[Number]> {
    if expected_dim == 0 {
        // An empty block doesn't need a slice — the scatter loops below
        // simply don't iterate when exp_pos is empty. Return an empty
        // slice so the caller can pass it through unconditionally.
        return Some(&[]);
    }
    let dv = v.as_any().downcast_ref::<DenseVector>()?;
    if dv.is_homogeneous() {
        return None;
    }
    Some(dv.values())
}

/// Downcast a `dyn Matrix` to its concrete `ExpansionMatrix`'s
/// expanded-position index slice. Returns `None` if the matrix is not
/// an `ExpansionMatrix`.
fn exp_pos_or_none(m: &dyn Matrix) -> Option<&[Index]> {
    let em = m.as_any().downcast_ref::<ExpansionMatrix>()?;
    Some(em.expanded_pos_indices())
}

/// Phase-1 inner kernel: `out[exp_pos[i]] += alpha · src[i] / denom[i]`.
/// Hot loop in `solve_many_cached_flat`. Specialised on `alpha = ±1`
/// to skip the multiply.
#[inline]
fn scatter_add_div(
    out: &mut [Number],
    exp_pos: &[Index],
    src: &[Number],
    denom: &[Number],
    alpha: Number,
) {
    if exp_pos.is_empty() {
        return;
    }
    debug_assert_eq!(src.len(), exp_pos.len());
    debug_assert_eq!(denom.len(), exp_pos.len());
    if alpha == 1.0 {
        for i in 0..exp_pos.len() {
            out[exp_pos[i] as usize] += src[i] / denom[i];
        }
    } else if alpha == -1.0 {
        for i in 0..exp_pos.len() {
            out[exp_pos[i] as usize] -= src[i] / denom[i];
        }
    } else {
        for i in 0..exp_pos.len() {
            out[exp_pos[i] as usize] += alpha * src[i] / denom[i];
        }
    }
}

/// Phase-3 inner kernel: bound-multiplier expansion,
/// `out[i] = (r[i] + alpha · z[i] · sol[exp_pos[i]]) / s[i]`.
/// Mirrors `ExpansionMatrix::sinv_blrm_zmt_dbr_impl` (the non-
/// homogeneous specialisation) inlined against raw slices.
#[inline]
#[allow(clippy::too_many_arguments)]
fn expand_bound_mult(
    out: &mut [Number],
    r: &[Number],
    z: &[Number],
    sol: &[Number],
    exp_pos: &[Index],
    s: &[Number],
    alpha: Number,
) {
    if exp_pos.is_empty() {
        return;
    }
    debug_assert_eq!(out.len(), exp_pos.len());
    debug_assert_eq!(r.len(), exp_pos.len());
    debug_assert_eq!(z.len(), exp_pos.len());
    debug_assert_eq!(s.len(), exp_pos.len());
    if alpha == 1.0 {
        for i in 0..exp_pos.len() {
            out[i] = (r[i] + z[i] * sol[exp_pos[i] as usize]) / s[i];
        }
    } else if alpha == -1.0 {
        for i in 0..exp_pos.len() {
            out[i] = (r[i] - z[i] * sol[exp_pos[i] as usize]) / s[i];
        }
    } else {
        for i in 0..exp_pos.len() {
            out[i] = (r[i] + alpha * z[i] * sol[exp_pos[i] as usize]) / s[i];
        }
    }
}

fn thaw(iv: IteratesVector) -> IteratesVectorMut {
    fn one(v: Rc<dyn Vector>) -> Box<dyn Vector> {
        let mut b = v.make_new();
        b.copy(&*v);
        b
    }
    IteratesVectorMut {
        x: one(iv.x),
        s: one(iv.s),
        y_c: one(iv.y_c),
        y_d: one(iv.y_d),
        z_l: one(iv.z_l),
        z_u: one(iv.z_u),
        v_l: one(iv.v_l),
        v_u: one(iv.v_u),
    }
}

/// Internal placeholder used only inside [`PdFullSpaceSolver::wrap_aug_solver`]
/// to satisfy `std::mem::replace`'s requirement for a value of the same
/// type while the real boxed solver is being moved through the wrapper
/// closure. None of the trait methods are ever invoked.
struct NoopAugSolver;

impl AugSystemSolver for NoopAugSolver {
    fn provides_inertia(&self) -> bool {
        unreachable!("NoopAugSolver is a transient placeholder")
    }
    fn number_of_neg_evals(&self) -> Index {
        unreachable!("NoopAugSolver is a transient placeholder")
    }
    fn increase_quality(&mut self) -> bool {
        unreachable!("NoopAugSolver is a transient placeholder")
    }
    fn last_solve_status(&self) -> ESymSolverStatus {
        unreachable!("NoopAugSolver is a transient placeholder")
    }
    fn solve(
        &mut self,
        _coeffs: &AugSysCoeffs<'_>,
        _rhs: &AugSysRhs<'_>,
        _sol: &mut AugSysSol<'_>,
        _check_neg_evals: bool,
        _num_neg_evals: Index,
    ) -> ESymSolverStatus {
        unreachable!("NoopAugSolver is a transient placeholder")
    }
}

#[cfg(test)]
mod tests {
    use super::{deadline_exceeded, factor_overshoot_predicted};
    use crate::ipopt_data::IpoptData;
    use pounce_common::timing::Deadline;
    use std::cell::RefCell;
    use std::rc::Rc;

    #[test]
    fn deadline_exceeded_is_false_without_a_deadline() {
        // Direct-driver / unit-test path: no deadline installed, so the KKT
        // solve never short-circuits and stays on the coarse timer gate.
        let data = Rc::new(RefCell::new(IpoptData::new()));
        assert!(!deadline_exceeded(&data));
    }

    #[test]
    fn deadline_exceeded_is_false_when_budget_is_unbounded() {
        // The pounce "no budget" defaults (1e6 s each) must never trip inside
        // any realistic solve, so the fine-grained KKT check is a no-op.
        let data = Rc::new(RefCell::new(IpoptData::new()));
        data.borrow_mut().deadline = Some(Deadline::new(1e6, 1e6));
        assert!(!deadline_exceeded(&data));
    }

    #[test]
    fn deadline_exceeded_true_once_the_budget_is_crossed() {
        // Zero wall budget: once any wall time elapses the KKT loops must see
        // the deadline and abort between factorizations (pounce#244). Busy-spin
        // until the monotonic clock advances past the start instant so the
        // assertion is not racing a coarse-clock zero-duration read — matching
        // the `Deadline` unit tests' pattern.
        let data = Rc::new(RefCell::new(IpoptData::new()));
        data.borrow_mut().deadline = Some(Deadline::new(0.0, 1e6));
        for _ in 0..10_000 {
            if deadline_exceeded(&data) {
                break;
            }
            std::hint::black_box(0u64);
        }
        assert!(deadline_exceeded(&data));
    }

    #[test]
    fn predict_no_estimate_never_fires() {
        // Before any factorization has been measured (zero estimates) the
        // predictive guard must be a no-op, even with a fully-spent budget —
        // there is nothing to predict from. The reactive `deadline_exceeded`
        // check owns the already-crossed case.
        let deadline = Deadline::new(0.0, 0.0);
        assert!(!factor_overshoot_predicted(0.0, 0.0, &deadline));
    }

    #[test]
    fn predict_small_factor_relative_to_budget_never_fires() {
        // A factorization that is a small slice of the budget must not trip
        // the guard even when little budget remains: an ordinary solve one
        // iteration from converging is never cut short. Budget 100 s wall,
        // observed factor 1 s (1% << the 50% gate).
        let deadline = Deadline::new(100.0, 100.0);
        assert!(!factor_overshoot_predicted(1.0, 1.0, &deadline));
    }

    #[test]
    fn predict_large_factor_with_insufficient_remaining_fires() {
        // A factorization costing more than the whole (tiny) budget, with a
        // fresh deadline whose full budget still "remains", must fire: the
        // next factorization of that size cannot fit. max_wall budget 0.001 s,
        // observed factor 10 s (>= 50% of budget and > remaining).
        let deadline = Deadline::new(0.001, 1e6);
        // Let a hair of wall time pass so remaining_wall is unambiguously
        // below the 10 s estimate (it already is, but keep parity with the
        // other clock-sensitive tests).
        for _ in 0..1_000 {
            std::hint::black_box(0u64);
        }
        assert!(factor_overshoot_predicted(10.0, 0.0, &deadline));
    }

    #[test]
    fn predict_large_factor_with_ample_remaining_does_not_fire() {
        // Even a factor that is a large fraction of the budget must be allowed
        // to start while the remaining budget can still cover it — the guard
        // bounds overshoot, it does not forbid using the budget. Budget 100 s,
        // observed worst factor 60 s (>= 50% gate) but ~100 s still remains.
        let deadline = Deadline::new(100.0, 100.0);
        assert!(!factor_overshoot_predicted(60.0, 60.0, &deadline));
    }

    #[test]
    fn predict_fires_on_cpu_budget_independently() {
        // The CPU clock gates independently of wall: a spent CPU budget with
        // a large observed CPU factor cost fires even though the wall estimate
        // is zero. Tiny CPU budget, generous wall budget.
        let deadline = Deadline::new(1e6, 0.001);
        for _ in 0..1_000 {
            std::hint::black_box(0u64);
        }
        assert!(factor_overshoot_predicted(0.0, 10.0, &deadline));
    }
}
