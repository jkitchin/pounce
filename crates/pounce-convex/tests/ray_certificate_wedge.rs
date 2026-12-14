//! A bounded LP whose feasible set is a thin wedge must not be reported
//! unbounded, and a genuinely unbounded thin cone must stay unbounded.
//!
//! `min −x₀` with `x₁ + ε·x₀ ≤ h`, `x ≥ 0` is bounded: `x₀* = h/ε`. Along
//! `d = (1, 0)` the row grows by `ε`, which sits inside the ray certificate's
//! `1e-7·‖d‖` slack for every `ε ≤ 1e-7`, so the IPM reported it
//! `DualInfeasible` at default options (found in review of gh#1034's fix,
//! PR #1361), and the active set did too at `ε = 1e-9` and under small
//! iteration caps. No slack-only rule separates this from a noisy genuine ray;
//! `active_set::ray_survives_cleaning` does, by projecting the ray onto the
//! constraints it leaves and asking whether it survives.
//!
//! The other branch is the mirror image, `x₁ − ε·x₀ ≤ h`: unbounded along
//! `(1, 0)` for every `ε`, and satisfied by that ray strictly (`Gd = −ε`), so
//! cleaning holds nothing and the verdict must stand at every `ε`.

use pounce_convex::{
    ActiveSetOverrides, QpOptions, QpProblem, QpSolution, QpStatus, Triplet, solve_qp_active_set,
    solve_qp_ipm,
};
use pounce_feral::FeralSolverInterface;
use pounce_linsol::SparseSymLinearSolverInterface;

fn backend() -> Box<dyn SparseSymLinearSolverInterface> {
    Box::new(FeralSolverInterface::new())
}

/// `sign = 1`: the bounded wedge; `sign = −1`: the unbounded cone.
fn lp(sign: f64, eps: f64, h: f64) -> QpProblem {
    QpProblem {
        n: 2,
        p_lower: vec![],
        c: vec![-1.0, 0.0],
        a: vec![],
        b: vec![],
        g: vec![Triplet::new(0, 1, 1.0), Triplet::new(0, 0, sign * eps)],
        h: vec![h],
        lb: vec![0.0, 0.0],
        ub: vec![f64::INFINITY, f64::INFINITY],
    }
}

/// Every engine and option set the defect was seen on.
fn solves(p: &QpProblem) -> Vec<(String, QpSolution)> {
    let mut out = vec![
        (
            "ipm".to_string(),
            solve_qp_ipm(p, &QpOptions::default(), backend),
        ),
        (
            "ipm direct".to_string(),
            solve_qp_ipm(
                p,
                &QpOptions {
                    use_hsde: false,
                    ..QpOptions::default()
                },
                backend,
            ),
        ),
    ];
    for max_iter in [2, 3, 5, QpOptions::default().max_iter] {
        let opts = QpOptions {
            max_iter,
            ..QpOptions::default()
        };
        let mut mk = backend;
        out.push((
            format!("active set, max_iter {max_iter}"),
            solve_qp_active_set(p, &opts, &ActiveSetOverrides::default(), &mut mk),
        ));
    }
    out
}

const EPS: [f64; 6] = [1e-7, 1e-8, 1e-9, 1e-10, 1e-12, 1e-14];

#[test]
fn a_thin_bounded_wedge_is_never_reported_unbounded() {
    for eps in EPS {
        for h in [1e-6, 1.0] {
            let opt = -h / eps;
            for (who, s) in solves(&lp(1.0, eps, h)) {
                assert_ne!(
                    s.status,
                    QpStatus::DualInfeasible,
                    "ε = {eps:e}, h = {h:e}, {who}: bounded (x₀* = {:e}) reported unbounded",
                    h / eps
                );
                // The objective is `1/ε`-sensitive to the row's slack: a slack
                // of `5e-10`, inside the feasibility tolerance, moves `x₀` by
                // `0.05` at `ε = 1e-8` (the active set under `max_iter 5`
                // stops at `−99.947`, as it did before this fix). So the check
                // is that a reported optimum is the right one, not its digits.
                if matches!(s.status, QpStatus::Optimal | QpStatus::OptimalInaccurate) {
                    assert!(
                        (s.obj - opt).abs() <= 1e-3 * opt.abs(),
                        "ε = {eps:e}, h = {h:e}, {who}: {:?} at {} vs {opt}",
                        s.status,
                        s.obj
                    );
                }
            }
        }
    }
}

#[test]
fn a_thin_unbounded_cone_stays_unbounded() {
    for eps in EPS.into_iter().chain([1e-6, 1e-3]) {
        for h in [0.0, 1e-6, 1.0] {
            for (who, s) in solves(&lp(-1.0, eps, h)) {
                assert_eq!(
                    s.status,
                    QpStatus::DualInfeasible,
                    "ε = {eps:e}, h = {h:e}, {who}: unbounded along (1, 0)"
                );
            }
        }
    }
}
