//! gh#1344 — an elastic recovery pass whose optimum misses `feas_tol` only
//! by its seed's residual is re-pinned and re-solved, not discarded.
//!
//! The QP is a linearized collocation model with duplicated bounds on
//! coupled continuity copies (`e_k − a_{k+1} = 0.02`, `e_k, a_{k+1} ≥ 0`), so
//! LICQ fails at the optimum. Cold, it goes through the ℓ1-elastic phase 1;
//! every recovery re-solve then reached `Optimal` at a point violating an
//! equality by 1.3e-9 or 4e-9 — phase 1's residual, which the warm loop's
//! zero right-hand side never removes — against `feas_tol = 1e-9`, and the
//! solve was reported `MaxIter` after 128 working-set changes. The optimum
//! is 3.1424847330994847 (the same QP solved through the SQP's
//! `sqp_qp_presolve`, and warm from its working set, agree).

#![allow(clippy::unwrap_used)]
use pounce_common::types::NLP_UPPER_BOUND_INF;
use pounce_linalg::triplet::{GenTMatrix, GenTMatrixSpace, SymTMatrix, SymTMatrixSpace};
use pounce_qp::{
    HessianInertia, ParametricActiveSetSolver, QpOptions, QpProblem, QpSolver, QpStatus, a_times_x,
};

#[test]
fn degenerate_collocation_qp_solves_cold_on_the_refactor_path() {
    let n_int = 8;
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
    assert_eq!(sol.status, QpStatus::Optimal);
    assert!(
        sol.stats.used_phase1,
        "the fixture must reach the elastic recovery"
    );
    assert!(
        (sol.obj - 3.142_484_733_099_484_7).abs() < 1e-9,
        "obj {}",
        sol.obj
    );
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
}
