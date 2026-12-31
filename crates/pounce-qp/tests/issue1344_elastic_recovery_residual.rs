//! gh#1344 — an elastic recovery pass whose optimum misses `feas_tol` only
//! by its seed's residual is re-pinned and re-solved, not discarded.
//!
//! The QP is a linearized collocation model with duplicated bounds on
//! coupled continuity copies (`e_k − a_{k+1} = 0.02`, `e_k, a_{k+1} ≥ 0`), so
//! LICQ fails at the optimum. Cold, it goes through the ℓ1-elastic phase 1;
//! every recovery re-solve then reached `Optimal` at a point violating an
//! equality by 1.3e-9 or 4e-9 — phase 1's residual, which the warm loop's
//! zero right-hand side never removes — against `feas_tol = 1e-9`, and the
//! solve was reported `MaxIter` after 128 working-set changes.
//!
//! The optima are from an active-set solve in 50-digit arithmetic.

#![allow(clippy::unwrap_used)]
use pounce_common::types::NLP_UPPER_BOUND_INF;
use pounce_linalg::triplet::{GenTMatrix, GenTMatrixSpace, SymTMatrix, SymTMatrixSpace};
use pounce_qp::{
    HessianInertia, ParametricActiveSetSolver, QpOptions, QpProblem, QpSolution, QpSolver,
    QpStatus, a_times_x,
};

/// Solve the model on `n_int` intervals cold. An `Optimal` point is checked to
/// be feasible.
fn solve_cold(n_int: usize) -> QpSolution {
    let n = 3 * n_int;
    let m = 2 * n_int - 1;
    let (a, e, u) = (|k: usize| 3 * k, |k: usize| 3 * k + 1, |k: usize| 3 * k + 2);
    let (mut ir, mut jc, mut v) = (vec![], vec![], vec![]);
    let mut put = |r: usize, c: usize, x: f64| {
        ir.push((r + 1) as i32);
        jc.push((c + 1) as i32);
        v.push(x);
    };
    for k in 0..n_int {
        put(k, a(k), -1.0 - 0.05 * k as f64);
        put(k, e(k), 1.0);
        put(k, u(k), -0.1);
    }
    for k in 0..n_int - 1 {
        put(n_int + k, e(k), 1.0);
        put(n_int + k, a(k + 1), -1.0);
    }
    let mut am = GenTMatrix::new(GenTMatrixSpace::new(m as i32, n as i32, ir, jc));
    am.set_values(&v);
    let (mut hi, mut hj, mut hv) = (vec![], vec![], vec![]);
    for i in 0..n {
        hi.push((i + 1) as i32);
        hj.push((i + 1) as i32);
        hv.push(if i % 3 == 2 { 1.0 } else { 0.2 });
    }
    hi.push((a(1) + 1) as i32);
    hj.push((e(0) + 1) as i32);
    hv.push(0.05);
    let mut h = SymTMatrix::new(SymTMatrixSpace::new(n as i32, hi, hj));
    h.set_values(&hv);
    let mut g = vec![0.0; n];
    let (mut xl, mut xu) = (vec![0.0; n], vec![NLP_UPPER_BOUND_INF; n]);
    for k in 0..n_int {
        g[a(k)] = 2.0;
        g[e(k)] = 2.0;
        g[u(k)] = 0.1;
        xl[u(k)] = -1.0;
        xu[u(k)] = 1.0;
    }
    xl[a(0)] = 0.3;
    xu[a(0)] = 0.3;
    let mut b = vec![0.02; m];
    for (k, bk) in b.iter_mut().enumerate().take(n_int) {
        *bk = 0.01 * k as f64;
    }
    let qp = QpProblem {
        n,
        m,
        h: &h,
        g: &g,
        a: &am,
        bl: &b,
        bu: &b,
        xl: &xl,
        xu: &xu,
        hessian_inertia: HessianInertia::Psd,
    };
    let opts = QpOptions {
        max_iter: 1000,
        ..QpOptions::default()
    };
    let mut s = ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()));
    let sol = s.solve(&qp, None, &opts).unwrap();
    if sol.status != QpStatus::Optimal {
        return sol;
    }
    let ax = a_times_x(&am, &sol.x, m);
    for i in 0..m {
        assert!((ax[i] - b[i]).abs() <= 1e-9, "row {i}: {:e}", ax[i] - b[i]);
    }
    for j in 0..n {
        assert!(
            sol.x[j] >= xl[j] - 1e-9 && sol.x[j] <= xu[j] + 1e-9,
            "var {j}"
        );
    }
    sol
}

#[test]
fn degenerate_collocation_qp_solves_cold_on_the_refactor_path() {
    // 27 intervals need the re-pin: without it the point is feasible, and
    // 1.3e-4 off the optimum. 8 needed it when this was written.
    for (n_int, optimum, tol) in [
        (8, 3.142_484_733_099_5, 1e-8),
        (27, 25_685.395_699_796_78, 1e-5),
    ] {
        let sol = solve_cold(n_int);
        assert_eq!(sol.status, QpStatus::Optimal, "{n_int} intervals");
        assert!(
            sol.stats.used_phase1,
            "the fixture must reach the elastic recovery"
        );
        assert!(
            (sol.obj - optimum).abs() < tol,
            "{n_int} intervals: obj {}",
            sol.obj
        );
    }
}

/// The model is feasible at every length: `a` and `e` are only bounded below,
/// and have to grow along the chain, past 9e4 at 33 intervals. The feasibility
/// phase leaves a row violated rather than go that far, and that was taken for
/// a proof of infeasibility.
#[test]
fn a_feasible_model_with_a_far_feasible_set_is_not_infeasible() {
    for n_int in [33, 40, 50] {
        let status = solve_cold(n_int).status;
        assert!(
            matches!(status, QpStatus::Optimal | QpStatus::MaxIter),
            "{n_int} intervals: {status:?}"
        );
    }
}
