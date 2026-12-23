//! gh#1428: the reduced-accuracy band was `1e3·tol` with no cap, so at a loose
//! `tol` the first iterate of an infeasible problem was `OptimalInaccurate`,
//! which every frontend reports as a success. The band is
//! `min(1e3·tol, √tol)`.
//!
//! One leg per driver that applies it, plus one where it still accepts.

use pounce_convex::{
    ActiveSetOverrides, ConeSpec, QpOptions, QpProblem, QpStatus, Triplet, solve_qp_active_set,
    solve_qp_ipm, solve_socp_ipm,
};
use pounce_feral::FeralSolverInterface;
use pounce_linsol::SparseSymLinearSolverInterface;

fn backend() -> Box<dyn SparseSymLinearSolverInterface> {
    Box::new(FeralSolverInterface::new())
}

fn feasibility(n: usize, g: Vec<Triplet>, h: Vec<f64>) -> QpProblem {
    QpProblem {
        n,
        p_lower: vec![],
        c: vec![0.0; n],
        a: vec![],
        b: vec![],
        g,
        h,
        lb: vec![],
        ub: vec![],
    }
}

/// `x ≥ 2`, `x ≤ 1`.
fn crossed_lp() -> QpProblem {
    let g = vec![Triplet::new(0, 0, -1.0), Triplet::new(1, 0, 1.0)];
    feasibility(1, g, vec![-2.0, 1.0])
}

fn stopped(tol: f64, max_iter: usize, use_hsde: bool) -> QpOptions {
    QpOptions {
        tol,
        max_iter,
        use_hsde,
        ..QpOptions::default()
    }
}

fn solved(s: QpStatus) -> bool {
    matches!(s, QpStatus::Optimal | QpStatus::OptimalInaccurate)
}

#[test]
fn an_infeasible_lp_is_never_solved_at_a_loose_tol() {
    let prob = crossed_lp();
    for use_hsde in [true, false] {
        for tol in [1e-1, 1e-2, 1e-3] {
            for max_iter in 1..6 {
                let sol = solve_qp_ipm(&prob, &stopped(tol, max_iter, use_hsde), backend);
                assert!(
                    !solved(sol.status),
                    "hsde={use_hsde} tol={tol} max_iter={max_iter}: {:?} at x={:?}",
                    sol.status,
                    sol.x
                );
            }
        }
    }
}

#[test]
fn an_infeasible_conic_problem_is_never_solved_at_a_loose_tol() {
    // `x₀ ≥ 2`, `‖x‖ ≤ 1`.
    let g = vec![
        Triplet::new(0, 0, -1.0),
        Triplet::new(2, 0, -1.0),
        Triplet::new(3, 1, -1.0),
    ];
    let soc = feasibility(2, g, vec![-2.0, 1.0, 0.0, 0.0]);
    // `x₀ ≥ 2`, `(x₀, 1, 1) ∈ K_exp`: `e^{x₀} ≤ 1`.
    let g = vec![Triplet::new(0, 0, -1.0), Triplet::new(1, 0, -1.0)];
    let exp = feasibility(1, g, vec![-2.0, 0.0, 1.0, 1.0]);
    let cases = [
        (soc, [ConeSpec::Nonneg(1), ConeSpec::SecondOrder(3)]),
        (exp, [ConeSpec::Nonneg(1), ConeSpec::Exponential]),
    ];
    for (prob, cones) in &cases {
        for tol in [1e-1, 1e-2, 1e-3] {
            for max_iter in 1..6 {
                let opts = stopped(tol, max_iter, true);
                let sol = solve_socp_ipm(prob, cones, &opts, backend);
                assert!(
                    !solved(sol.status),
                    "{cones:?} tol={tol} max_iter={max_iter}: {:?} at x={:?}",
                    sol.status,
                    sol.x
                );
            }
        }
    }
}

#[test]
fn active_set_does_not_report_an_infeasible_lp_solved_at_a_loose_tol() {
    let sol = solve_qp_active_set(
        &crossed_lp(),
        &stopped(1e-1, 1, true),
        &ActiveSetOverrides::default(),
        &mut backend,
    );
    assert!(!solved(sol.status), "{:?}", sol.status);
}

/// The band still accepts below the cap: some stopping point of a feasible QP
/// lies between `tol` and `1e3·tol` at a tight `tol`, and is usable.
#[test]
fn a_nearly_converged_solve_is_still_reduced_accuracy() {
    let n = 3;
    let mut prob = crossed_lp();
    prob.n = n;
    prob.p_lower = (0..n).map(|i| Triplet::new(i, i, 1.0 + i as f64)).collect();
    prob.c = vec![-1.0, 2.0, -3.0];
    prob.g = (0..n).map(|j| Triplet::new(0, j, 1.0)).collect();
    prob.h = vec![0.5];
    prob.lb = vec![0.0; n];
    prob.ub = vec![f64::INFINITY; n];
    for use_hsde in [true, false] {
        let seen: Vec<_> = (1..20)
            .map(|it| solve_qp_ipm(&prob, &stopped(1e-8, it, use_hsde), backend).status)
            .collect();
        assert!(
            seen.contains(&QpStatus::OptimalInaccurate),
            "hsde={use_hsde}: {seen:?}"
        );
        assert_eq!(*seen.last().unwrap(), QpStatus::Optimal);
    }
}
