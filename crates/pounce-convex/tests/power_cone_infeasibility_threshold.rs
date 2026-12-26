//! Power-cone verdicts on both sides of an exact feasibility threshold.
//!
//! `min y + z` over `(w, y, z) ∈ K_α = {|w| ≤ y^α z^(1−α)}`, `w = t`,
//! `y + z ≤ 1`. The weighted geometric mean is homogeneous of degree 1 and its
//! maximum over `y + z = 1` is `θ = α^α (1−α)^(1−α)`, so the model is feasible
//! iff `t ≤ θ`, with optimum `t/θ`.
//!
//! Every infeasible cell used to end `NumericalFailure`. Near the threshold
//! (`t = θ(1 + 1e-4)`) it ended `OptimalInaccurate`, a success, at a point that
//! violated the cone by `1e-4`. The same geometry written as a second-order
//! cone, and an exponential-cone analogue on the same driver, were certified
//! infeasible. The cause was `PowerCone::in_primal_cone`. It measured its
//! margin on the degree-2 `ψ = y^{2α} z^{2−2α} − x²` against the driver's
//! absolute membership tolerance. On the Farkas ray the slack shrinks like τ,
//! so `ψ` shrinks like τ²: it crossed that floor at `s ~ 1e-6`, and the step
//! length backtracked to zero.
//!
//! Each `α` has a feasible cell and an infeasible one, near the threshold and
//! far from it, because the rule branches on which side the model lies.

use pounce_convex::{ConeSpec, QpOptions, QpProblem, QpStatus, Triplet, solve_socp_ipm};
use pounce_feral::FeralSolverInterface;
use pounce_linsol::SparseSymLinearSolverInterface;

fn backend() -> Box<dyn SparseSymLinearSolverInterface> {
    Box::new(FeralSolverInterface::new())
}

fn theta(alpha: f64) -> f64 {
    alpha.powf(alpha) * (1.0 - alpha).powf(1.0 - alpha)
}

/// The model at `t = θ(1 + delta)`.
fn solve(alpha: f64, delta: f64) -> pounce_convex::QpSolution {
    let prob = QpProblem {
        n: 3,
        p_lower: vec![],
        c: vec![0.0, 1.0, 1.0],
        a: vec![Triplet::new(0, 0, 1.0)],
        b: vec![theta(alpha) * (1.0 + delta)],
        g: vec![
            Triplet::new(0, 0, -1.0),
            Triplet::new(1, 1, -1.0),
            Triplet::new(2, 2, -1.0),
            Triplet::new(3, 1, 1.0),
            Triplet::new(3, 2, 1.0),
        ],
        h: vec![0.0, 0.0, 0.0, 1.0],
        lb: vec![],
        ub: vec![],
    };
    solve_socp_ipm(
        &prob,
        &[ConeSpec::Power(alpha), ConeSpec::Nonneg(1)],
        &QpOptions::default(),
        backend,
    )
}

const ALPHAS: [f64; 4] = [0.1, 0.3, 0.5, 0.9];

#[test]
fn an_infeasible_power_program_is_certified_infeasible() {
    for alpha in ALPHAS {
        for delta in [1e-4, 1e-3, 1e-2, 1e-1, 1.0] {
            let sol = solve(alpha, delta);
            assert_eq!(
                sol.status,
                QpStatus::PrimalInfeasible,
                "alpha = {alpha}, t = theta(1 + {delta}) is infeasible; got {:?} after {} iterations",
                sol.status,
                sol.iters
            );
        }
    }
}

#[test]
fn a_feasible_power_program_still_solves_to_the_closed_form() {
    for alpha in ALPHAS {
        for delta in [-1e-1, -1e-2, -1e-3, -1e-4] {
            let sol = solve(alpha, delta);
            assert_eq!(
                sol.status,
                QpStatus::Optimal,
                "alpha = {alpha}, delta = {delta}: got {:?}",
                sol.status
            );
            let obj = sol.x[1] + sol.x[2];
            let want = 1.0 + delta;
            assert!(
                (obj - want).abs() <= 1e-6 * want,
                "alpha = {alpha}, delta = {delta}: objective {obj}, closed form {want}"
            );
        }
    }
}
