//! A rank-deficient `P` whose entries were rounded, so that its zero eigenvalue
//! is `1e-17` instead. The problem is unbounded to any reader, and by the letter
//! has an optimum at `x ~ 1e16`. The iterate runs there, and its residual is then
//! all rounding.
//!
//! The ray search of `settle_unbounded` wants `Pd = 0`, which leaves `d = 0`
//! alone here, so a run ended `IterationLimit`, or `Optimal` where rounding
//! covered the residual. Clarabel, OSQP and the active-set engine all say
//! unbounded.

use pounce_convex::{
    QpFactorization, QpOptions, QpProblem, QpStatus, QpWarmStart, Triplet, solve_qp_ipm,
    solve_qp_ipm_warm,
};
use pounce_feral::FeralSolverInterface;
use pounce_linsol::SparseSymLinearSolverInterface;

const INF: f64 = f64::INFINITY;

/// `10·LLᵀ` with `L = (1.288, 0.194)`.
const ITERATION_LIMIT_P: [f64; 3] = [16.589440000000003, 2.49872, 0.37636000000000003];
const ITERATION_LIMIT_C: [f64; 2] = [0.92, 0.58];

fn backend() -> Box<dyn SparseSymLinearSolverInterface> {
    Box::new(FeralSolverInterface::new())
}

fn qp2(p: [f64; 3], c: [f64; 2], ub: [f64; 2]) -> QpProblem {
    QpProblem {
        n: 2,
        p_lower: vec![
            Triplet::new(0, 0, p[0]),
            Triplet::new(1, 0, p[1]),
            Triplet::new(1, 1, p[2]),
        ],
        c: c.to_vec(),
        a: vec![],
        b: vec![],
        g: vec![],
        h: vec![],
        lb: vec![-INF; 2],
        ub: ub.to_vec(),
    }
}

fn unbounded_along_its_ray(name: &str, prob: &QpProblem, opts: &QpOptions) {
    let sol = solve_qp_ipm(prob, opts, backend);
    assert_eq!(sol.status, QpStatus::DualInfeasible, "{name}");
    let size = sol.x.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let slope: f64 = prob.c.iter().zip(&sol.x).map(|(c, x)| c * x / size).sum();
    assert!(slope < -0.1, "{name}: slope {slope}");
}

/// Ended at the iteration limit, at `|x| = 3.3e16`.
#[test]
fn a_run_with_no_verdict_is_read_by_its_own_direction() {
    let prob = qp2(ITERATION_LIMIT_P, ITERATION_LIMIT_C, [INF; 2]);
    unbounded_along_its_ray("no bounds", &prob, &QpOptions::default());
}

/// Ended `Optimal` at `x = (-4.5e15, -2.2e16)`, where the gradient was off by as
/// much as `c` itself.
fn called_optimal() -> QpProblem {
    let mut prob = qp2(
        [2.7889, -0.5678, 0.11560000000000002],
        [0.62, 0.38],
        [-1.014946553488206, 0.23684743707210343],
    );
    // A third variable, fixed and apart from the others.
    prob.n = 3;
    prob.c.push(0.65);
    prob.lb.push(-0.8563644184883473);
    prob.ub.push(-0.8563644184883473);
    prob
}

#[test]
fn an_optimum_that_only_rounding_allows_is_not_one() {
    unbounded_along_its_ray("bounds", &called_optimal(), &QpOptions::default());
}

/// The other entries hold their optimum to the same question.
#[test]
fn a_warm_start_and_the_factor_handle_do_not_bring_it_back() {
    let opts = QpOptions::default();
    for prob in [
        called_optimal(),
        qp2(ITERATION_LIMIT_P, ITERATION_LIMIT_C, [INF; 2]),
    ] {
        let mut handle = QpFactorization::build(&prob, &opts, backend).expect("factor builds");
        assert_eq!(handle.solve(&prob).status, QpStatus::DualInfeasible);
        for x in [0.0, 1e16] {
            let warm = QpWarmStart {
                x: vec![-x; prob.n],
                y: vec![],
                z: vec![],
                z_lb: vec![],
                z_ub: vec![],
            };
            let sol = solve_qp_ipm_warm(&prob, &opts, &warm, backend);
            assert_eq!(sol.status, QpStatus::DualInfeasible, "x = {x:e}");
            let sol = handle.solve_warm(&prob, &warm);
            assert_eq!(sol.status, QpStatus::DualInfeasible, "x = {x:e}");
        }
    }
}

/// Curvature that is there, however small, is an optimum as far out as that.
#[test]
fn small_curvature_is_not_rounding() {
    for (name, p, c, obj) in [
        ("diag 1e-12", [1.0, 0.0, 1e-12], [1.0, 1.0], -5e11),
        ("diag 1e-16", [1.0, 0.0, 1e-16], [1.0, 1.0], -5e15),
        ("near 1e-10", [1.0, -1.0, 1.0 + 1e-10], [0.0, 1.0], -5e9),
        ("near 1e-13", [1.0, -1.0, 1.0 + 1e-13], [0.0, 1.0], -5e12),
    ] {
        let sol = solve_qp_ipm(&qp2(p, c, [INF; 2]), &QpOptions::default(), backend);
        assert_eq!(sol.status, QpStatus::Optimal, "{name}");
        assert!((sol.obj / obj - 1.0).abs() < 1e-2, "{name}: {}", sol.obj);
    }
}
