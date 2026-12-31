//! l1-merit backtracking line search for SQP. The classic
//! Han-Powell scheme:
//!
//! ```text
//!     φ(x; ν) = f(x) + ν · violation(x)
//!     violation(x) = Σ_i max(bl_i − c_i, 0) + max(c_i − bu_i, 0)
//!                  + Σ_j max(xl_j − x_j, 0) + max(x_j − xu_j, 0)
//! ```
//!
//! Step `p` is a descent direction of `φ(·; ν)` whenever
//! `ν ≥ ‖λ_g‖_∞` (Nocedal-Wright §18.4). We adapt `ν` at every
//! iteration as `ν ← max(ν, ‖λ_g_qp‖_∞ + buffer)` so the QP-
//! derived multipliers are always dominated.
//!
//! Backtracking is plain Armijo:
//!
//! ```text
//!     φ(x + αp) ≤ φ(x) + η · α · D_p φ(x; ν)
//! ```
//!
//! with predicted derivative
//!
//! ```text
//!     D_p φ ≈ ∇f(x)ᵀ p − ν · violation(x)
//! ```
//!
//! (correct under the standard assumption that the QP step
//! reduces the linearized constraint violation to zero).
//!
//! Phase 5b commit 5 deliverable. The filter alternative
//! (Fletcher-Leyffer 2002) is opt-in via
//! `SqpGlobalization::Filter` and lands as a follow-up.

use crate::sqp::options::SqpOptions;
use crate::sqp::problem::SqpProblemSpec;
use crate::sqp::tiny_step::{TinyStepGuard, step_is_tiny, tiny_step};
use pounce_common::types::{NLP_LOWER_BOUND_INF, NLP_UPPER_BOUND_INF, Number};

/// l1 constraint + bound violation `‖max(bl − c, 0) + max(c − bu, 0)‖_1`
/// (plus the same for variable bounds). Infinite bounds are treated
/// as never violated.
pub fn l1_violation(
    x: &[Number],
    c_vals: &[Number],
    bl: &[Number],
    bu: &[Number],
    xl: &[Number],
    xu: &[Number],
) -> Number {
    let mut v = 0.0_f64;
    for (i, &ci) in c_vals.iter().enumerate() {
        if bl[i] > NLP_LOWER_BOUND_INF {
            v += (bl[i] - ci).max(0.0);
        }
        if bu[i] < NLP_UPPER_BOUND_INF {
            v += (ci - bu[i]).max(0.0);
        }
    }
    for (j, &xj) in x.iter().enumerate() {
        if xl[j] > NLP_LOWER_BOUND_INF {
            v += (xl[j] - xj).max(0.0);
        }
        if xu[j] < NLP_UPPER_BOUND_INF {
            v += (xj - xu[j]).max(0.0);
        }
    }
    v
}

pub struct LineSearchResult {
    pub alpha: Number,
    pub nu: Number,
    pub x_new: Vec<Number>,
    pub f_new: Number,
    pub c_new: Vec<Number>,
    pub success: bool,
    /// Present only when the accepted step was a second-order
    /// correction. Carries the SOC subproblem's own multipliers
    /// `(λ_g, λ_x)`, which the driver must adopt **verbatim**
    /// instead of interpolating the original QP's multipliers: the
    /// step actually taken is the SOC step, so a consistent
    /// `(step, multipliers)` pair is required for the quasi-Newton
    /// Hessian update to stay well-conditioned.
    pub soc_duals: Option<(Vec<Number>, Vec<Number>)>,
}

/// A second-order correction returned by a [`SocProvider`]: the
/// corrected full step together with the correction subproblem's
/// own multipliers, so the driver can keep step and duals
/// consistent.
pub struct SocStep {
    pub p: Vec<Number>,
    pub lambda_g: Vec<Number>,
    pub lambda_x: Vec<Number>,
}

/// Second-order-correction (SOC) provider — the Maratos remedy
/// (Nocedal-Wright §18.11; Fletcher-Leyffer 2002). Given the
/// constraint values `c(x + p)` at the rejected **full** step, it
/// returns a corrected full step `p_soc` (recomputed against the
/// constraint curvature at the trial point), or `None` if the
/// correction subproblem could not be solved.
///
/// The line searches call it at most once, on the first (α = 1)
/// trial, and only when that step *increases* the constraint
/// violation — the signature of the Maratos effect, where a good
/// Newton step is rejected because the linearized constraints
/// under-predict the true (curved) violation. The provider itself
/// is built by the SQP driver ([`crate::sqp::sqp_alg`]), which owns
/// the QP solver and the linearization data.
pub type SocProvider<'a> = &'a mut (dyn FnMut(&[Number]) -> Option<SocStep> + 'a);

/// A second-order-correction step is accepted only if it reduces the
/// constraint violation to at most this fraction of the uncorrected
/// full-step violation (Wächter-Biegler 2006 §3.3, `κ_soc`). Keeps
/// the SOC strictly a feasibility-improving correction, so a step
/// that merely lowers the merit/objective without fixing the
/// linearization error is rejected in favor of ordinary
/// backtracking.
pub(crate) const KAPPA_SOC: Number = 0.99;

/// A second-order correction is a *small* perturbation of the QP
/// step — the min-norm correction has `‖p̂‖ = O(‖p‖²)`, so near the
/// solution `‖p_soc‖ ≈ ‖p‖`. We therefore reject any "correction"
/// that grows the step beyond this multiple of `‖p‖_∞`: far from the
/// solution, a quasi-Newton Hessian can make the re-solved SOC
/// subproblem return a much longer step that overshoots and
/// destabilizes the iteration, which is not what a correction should
/// do. Bounding the growth keeps the Maratos remedy local without a
/// separate trust region.
pub(crate) const SOC_MAX_STEP_GROWTH: Number = 2.0;

/// `‖v‖_∞`, **propagating `NaN` rather than swallowing it** (gh #876).
///
/// `f64::max` is defined to *ignore* `NaN`, so the obvious
/// `fold(0.0, f64::max)` reports the ∞-norm of an all-`NaN` vector as a
/// perfect `0.0`. Every convergence and acceptance test in this arm is a
/// comparison of such a norm against a tolerance, and `0.0 <= tol` passes —
/// so the reduction turns a fully diverged iterate into a declaration of
/// optimality. `pounce-convex` learned this as gh #222 and has carried a
/// short-circuiting `inf_norm` since; gh #845 fixed a third instance in
/// `pounce-sensitivity`. This is the SQP arm's copy.
///
/// `NaN` short-circuits, so the norm is genuinely `NaN` and every `<= tol`
/// test against it is false — which is the correct answer.
pub(crate) fn inf_norm(v: &[Number]) -> Number {
    let mut m = 0.0_f64;
    for &x in v {
        if x.is_nan() {
            return Number::NAN;
        }
        m = m.max(x.abs());
    }
    m
}

/// Adapt `ν` against the QP multiplier magnitude and run Armijo
/// backtracking on the l1 merit function. Returns the accepted
/// step length, the updated ν, and the resulting trial state
/// (`x_new`, `f_new`, `c_new`) so the caller doesn't have to
/// re-evaluate.
///
/// `tiny` is the SQP loop's limit on steps below round-off in `x`, which the
/// merit function cannot judge (see [`crate::sqp::tiny_step`]). A caller that
/// takes a single step, such as the crossover's refinement, passes `None`, and
/// every step is judged.
#[allow(clippy::too_many_arguments)]
pub fn l1_merit_line_search<N: SqpProblemSpec>(
    nlp: &mut N,
    x: &[Number],
    p: &[Number],
    qp_lambda_g: &[Number],
    grad_f: &[Number],
    f_curr: Number,
    c_curr: &[Number],
    bl: &[Number],
    bu: &[Number],
    xl: &[Number],
    xu: &[Number],
    current_nu: Number,
    opts: &SqpOptions,
    mut soc: Option<SocProvider<'_>>,
    mut tiny: Option<&mut TinyStepGuard>,
) -> LineSearchResult {
    // On Maros-Meszaros QSCSD6 the merit function refused a full step of
    // `7e-16` that carried the final multipliers, over a rise of `4e-14` in
    // `φ ≈ 51`, and took the same step at `α = 1/2, 1/4, …` when the noise
    // allowed, until none passed.
    if let Some(guard) = tiny.as_deref_mut()
        && let Some(ls) = tiny_step(nlp, guard, x, p, f_curr, c_curr, current_nu)
    {
        return ls;
    }

    // ν adaptation (Han-Powell): dominate the QP multipliers by
    // an additive safety margin, then clamp at l1_penalty_max so
    // a pathological |λ_qp| spike doesn't blow the merit into a
    // regime where Armijo always fails. Nocedal-Wright §18.4
    // recommends `ν ≥ ‖λ‖_∞`; we use `+ l1_penalty_safety` to
    // give the test a comfortable inequality.
    let lambda_inf = qp_lambda_g.iter().map(|l| l.abs()).fold(0.0_f64, f64::max);
    let nu = current_nu
        .max(lambda_inf + opts.l1_penalty_safety)
        .min(opts.l1_penalty_max);

    let viol_curr = l1_violation(x, c_curr, bl, bu, xl, xu);
    let phi_curr = f_curr + nu * viol_curr;

    let grad_p: Number = grad_f.iter().zip(p.iter()).map(|(g, pi)| g * pi).sum();
    // Predicted decrease: linear-objective contribution minus
    // the violation we expect the QP to eliminate.
    let predicted = grad_p - nu * viol_curr;
    let eta = 1e-4_f64;

    let mut alpha = 1.0_f64;
    let mut x_trial = vec![0.0; x.len()];
    let mut last_f = f_curr;
    let mut last_c = c_curr.to_vec();
    let mut first_trial = true;
    while alpha > opts.bt_min_alpha {
        for (xt, (&xi, &pi)) in x_trial.iter_mut().zip(x.iter().zip(p.iter())) {
            *xt = xi + alpha * pi;
        }
        // Backtracking has shrunk the step below round-off in `x`: what is
        // left to compare is noise, so the search has failed.
        if tiny.is_some() && alpha < 1.0 && step_is_tiny(x, p, alpha) {
            break;
        }
        let f_trial = nlp.eval_f(&x_trial);
        let c_trial = nlp.eval_c(&x_trial);
        let viol_trial = l1_violation(&x_trial, &c_trial, bl, bu, xl, xu);
        let phi_trial = f_trial + nu * viol_trial;
        last_f = f_trial;
        last_c.clone_from(&c_trial);

        let target = phi_curr + eta * alpha * predicted;
        // Standard Armijo sufficient-decrease (Nocedal-Wright
        // §3.1). The earlier `|| phi_trial < phi_curr` fallback
        // (PR #50 review C3) accepted *any* descent and
        // effectively bypassed the inequality on nonconvex
        // problems where `predicted ≥ 0` makes the Armijo target
        // monotone-non-decreasing. We now gate the fallback on
        // `predicted >= 0` only — i.e. fall back to "any merit
        // decrease wins" only when the predicted derivative is
        // not a descent direction, which is the case the original
        // fallback was intended to cover (cf. Wächter-Biegler 2006
        // §3.3 backtracking rule).
        let armijo_ok = if predicted < 0.0 {
            phi_trial <= target
        } else {
            phi_trial < phi_curr
        };
        #[cfg(test)]
        if opts.print_level >= 2 {
            tracing::debug!(target: "pounce::sqp",
                "         ls trial α={alpha:.3e} phi_t={phi_trial:.4e} \
                 phi_c={phi_curr:.4e} target={target:.4e} pred={predicted:.3e} \
                 grad_p={grad_p:.3e} viol_c={viol_curr:.3e} viol_t={viol_trial:.3e} \
                 ok={armijo_ok}"
            );
        }
        if armijo_ok {
            if let Some(guard) = tiny.as_deref_mut() {
                guard.reset();
            }
            return LineSearchResult {
                alpha,
                nu,
                x_new: x_trial,
                f_new: f_trial,
                c_new: c_trial,
                success: true,
                soc_duals: None,
            };
        }

        // Second-order correction (Maratos remedy). Attempted once,
        // on the full step (α = 1), and only when that step made the
        // constraint violation worse — otherwise a smaller α already
        // makes ordinary progress and no correction is needed. The
        // corrected full step `x + p_soc` is tested against the same
        // Armijo condition; on rejection we discard it and fall back
        // to plain backtracking on the original direction `p`.
        if first_trial {
            first_trial = false;
            if viol_trial > viol_curr {
                if let Some(soc_fn) = soc.as_deref_mut() {
                    if let Some(step) = soc_fn(&c_trial) {
                        // Reject an overshooting "correction" (see
                        // [`SOC_MAX_STEP_GROWTH`]) before spending an
                        // evaluation on it.
                        if inf_norm(&step.p) <= SOC_MAX_STEP_GROWTH * inf_norm(p) {
                            let mut x_soc = vec![0.0; x.len()];
                            for (xt, (&xi, &pi)) in
                                x_soc.iter_mut().zip(x.iter().zip(step.p.iter()))
                            {
                                *xt = xi + pi;
                            }
                            let f_soc = nlp.eval_f(&x_soc);
                            let c_soc = nlp.eval_c(&x_soc);
                            let viol_soc = l1_violation(&x_soc, &c_soc, bl, bu, xl, xu);
                            let phi_soc = f_soc + nu * viol_soc;
                            // Same Armijo gate as above, at α = 1.
                            let armijo_soc = if predicted < 0.0 {
                                phi_soc <= phi_curr + eta * predicted
                            } else {
                                phi_soc < phi_curr
                            };
                            // Feasibility safeguard (Wächter-Biegler
                            // 2006 §3.3): only take the correction if
                            // it genuinely reduces the constraint
                            // violation relative to the uncorrected
                            // full step — otherwise it is not a
                            // second-order *correction* and we fall
                            // back to ordinary backtracking on `p`.
                            let soc_ok = armijo_soc && viol_soc <= KAPPA_SOC * viol_trial;
                            if soc_ok {
                                if let Some(guard) = tiny.as_deref_mut() {
                                    guard.reset();
                                }
                                return LineSearchResult {
                                    alpha: 1.0,
                                    nu,
                                    x_new: x_soc,
                                    f_new: f_soc,
                                    c_new: c_soc,
                                    success: true,
                                    soc_duals: Some((step.lambda_g, step.lambda_x)),
                                };
                            }
                        }
                    }
                }
            }
        }

        alpha *= opts.bt_reduction;
    }

    LineSearchResult {
        alpha,
        nu,
        x_new: x_trial,
        f_new: last_f,
        c_new: last_c,
        success: false,
        soc_duals: None,
    }
}

#[cfg(test)]
mod tiny_step_tests {
    //! The merit search on steps below round-off in `x`.
    use super::*;
    use crate::sqp::qp_assembly::Triplet;

    /// Unconstrained in one variable; `f` is whatever the test says it is.
    struct F(fn(Number) -> Number);

    impl SqpProblemSpec for F {
        fn n(&self) -> usize {
            1
        }
        fn m(&self) -> usize {
            0
        }
        fn x_init(&self) -> Vec<Number> {
            vec![1.0]
        }
        fn variable_bounds(&self) -> (Vec<Number>, Vec<Number>) {
            (vec![-2e19], vec![2e19])
        }
        fn constraint_bounds(&self) -> (Vec<Number>, Vec<Number>) {
            (vec![], vec![])
        }
        fn eval_f(&mut self, x: &[Number]) -> Number {
            (self.0)(x[0])
        }
        fn eval_grad_f(&mut self, _x: &[Number]) -> Vec<Number> {
            unreachable!("a line search evaluates no gradient")
        }
        fn eval_c(&mut self, _x: &[Number]) -> Vec<Number> {
            vec![]
        }
        fn eval_jac_c(&mut self, _x: &[Number]) -> Triplet {
            unreachable!("a line search evaluates no Jacobian")
        }
        fn eval_hess_lag(&mut self, _x: &[Number], _lambda_g: &[Number]) -> Triplet {
            unreachable!("a line search evaluates no Hessian")
        }
    }

    /// Search along `p` from `x = 1`, where `f = 5` and `∇f = 1`.
    fn search(
        f: fn(Number) -> Number,
        p: Number,
        tiny: Option<&mut TinyStepGuard>,
    ) -> LineSearchResult {
        l1_merit_line_search(
            &mut F(f),
            &[1.0],
            &[p],
            &[],
            &[1.0],
            5.0,
            &[],
            &[],
            &[],
            &[-2e19],
            &[2e19],
            1.0,
            &SqpOptions::default(),
            None,
            tiny,
        )
    }

    /// `f` that evaluates higher than at the iterate, by noise.
    fn noise_up(_: Number) -> Number {
        5.0 + 1e-14
    }

    #[test]
    fn a_tiny_step_is_taken_twice_and_then_reported_as_a_stall() {
        let mut guard = TinyStepGuard::default();
        for _ in 0..2 {
            let ls = search(noise_up, 1e-16, Some(&mut guard));
            assert!(ls.success && ls.alpha == 1.0);
            assert_eq!(ls.f_new, 5.0 + 1e-14, "the point taken is evaluated");
        }
        assert!(!search(noise_up, 1e-16, Some(&mut guard)).success);
        // A judged step that is accepted ends the run.
        assert!(search(|_| 4.0, -1.0, Some(&mut guard)).success);
        assert!(search(noise_up, 1e-16, Some(&mut guard)).success);
    }

    #[test]
    fn a_tiny_step_to_a_point_that_does_not_evaluate_is_refused() {
        let mut guard = TinyStepGuard::default();
        assert!(!search(|_| Number::NAN, 1e-16, Some(&mut guard)).success);
    }

    #[test]
    fn without_a_guard_a_tiny_step_is_judged() {
        assert!(!search(noise_up, 1e-16, None).success);
    }

    #[test]
    fn an_uphill_step_is_not_taken_once_it_has_shrunk_to_noise() {
        // `f` rises along the step and comes out lower only within `4e-15`.
        let f = |x: Number| {
            if (x - 1.0).abs() < 4e-15 {
                5.0 - 1e-14
            } else {
                6.0
            }
        };
        assert!(!search(f, 1e-3, Some(&mut TinyStepGuard::default())).success);
        // Judged at every length, it is taken on that noise.
        let judged = search(f, 1e-3, None);
        assert!(judged.success && judged.alpha < 1e-11, "{}", judged.alpha);
    }
}
