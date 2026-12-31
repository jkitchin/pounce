//! Scaffolding-level tests for the SQP module. Phase 5b commit 1
//! only verifies that the types compile, the defaults are sane,
//! and `AlgorithmChoice::ActiveSetSqp` is wired into the builder
//! enum. End-to-end optimize tests land in later commits.

use crate::alg_builder::AlgorithmChoice;
use crate::sqp::ipopt_adapter::IpoptNlpAdapter;
use crate::sqp::iterates::SqpIterates;
use crate::sqp::options::{SqpGlobalization, SqpHessianSource, SqpOptions};
use crate::sqp::problem::SqpProblemSpec;
use crate::sqp::qp_assembly::{SqpQpData, Triplet};
use crate::sqp::result::{SqpError, SqpStatus};
use crate::sqp::sqp_alg::SqpAlgorithm;
use crate::sqp::step_qp_solver::StepQpSolver;
use pounce_common::types::{Index, NLP_LOWER_BOUND_INF, NLP_UPPER_BOUND_INF, Number};
use pounce_linalg::dense_vector::{DenseVector, DenseVectorSpace};
use pounce_linalg::expansion_matrix::{ExpansionMatrix, ExpansionMatrixSpace};
use pounce_linalg::triplet::{GenTMatrix, GenTMatrixSpace, SymTMatrix, SymTMatrixSpace};
use pounce_linalg::{Matrix, SymMatrix, Vector};
use pounce_qp::{HessianInertia, ParametricActiveSetSolver, QpOptions, QpSolver, QpStatus};
use std::cell::RefCell;
use std::rc::Rc;

#[test]
fn algorithm_choice_default_is_interior_point() {
    assert_eq!(AlgorithmChoice::default(), AlgorithmChoice::InteriorPoint);
}

#[test]
fn builder_default_returns_none_for_sqp_dispatch() {
    use crate::alg_builder::AlgorithmBuilder;
    use pounce_linsol::SparseSymLinearSolverInterface;

    let builder = AlgorithmBuilder::default();
    let factory: crate::alg_builder::LinearBackendFactory =
        Box::new(|_choice| -> Box<dyn SparseSymLinearSolverInterface> {
            Box::new(pounce_feral::FeralSolverInterface::new())
        });
    // Default algorithm is InteriorPoint ⇒ SQP build returns None.
    assert!(builder.build_sqp_with_backend(factory).is_none());
}

#[test]
fn builder_active_set_sqp_constructs_sqp_algorithm() {
    use crate::alg_builder::{AlgorithmBuilder, AlgorithmChoice as AC};
    use pounce_linsol::SparseSymLinearSolverInterface;

    let mut builder = AlgorithmBuilder::default();
    builder.algorithm = AC::ActiveSetSqp;
    let factory: crate::alg_builder::LinearBackendFactory =
        Box::new(|_choice| -> Box<dyn SparseSymLinearSolverInterface> {
            Box::new(pounce_feral::FeralSolverInterface::new())
        });
    let alg = builder.build_sqp_with_backend(factory);
    assert!(alg.is_some());
    // Spot-check: the constructed SqpAlgorithm uses the builder's
    // SqpOptions (defaults).
    let alg = alg.unwrap();
    assert_eq!(alg.options().max_iter, 200);
}

#[test]
fn sqp_options_default_matches_design_note() {
    let opts = SqpOptions::default();
    assert_eq!(opts.globalization, SqpGlobalization::Filter);
    assert_eq!(opts.hessian, SqpHessianSource::Exact);
    assert_eq!(opts.max_iter, 200);
    assert!((opts.tol - 1e-8).abs() < f64::EPSILON);
    assert!((opts.l1_penalty - 1.0).abs() < f64::EPSILON);
}

#[test]
fn sqp_iterates_cold_has_expected_lengths_and_no_working_set() {
    let it = SqpIterates::cold(5, 3);
    assert_eq!(it.n(), 5);
    assert_eq!(it.m(), 3);
    assert_eq!(it.x, vec![0.0; 5]);
    assert_eq!(it.lambda_g, vec![0.0; 3]);
    assert_eq!(it.lambda_x, vec![0.0; 5]);
    assert!(it.working.is_none());
}

// ─────────────────────────────────────────────────────────────────
// QP-from-linearization end-to-end on a closed-form NLP:
//
//     min f(x) = ½(x₁² + x₂²) − x₁ − 2x₂
//     s.t. c(x) = x₁ + x₂ − 1 = 0,  no bounds.
//
// This is a *convex quadratic* NLP, so its SQP linearization at
// any iterate is also the original problem (∇²L = I, ∇f = x − g,
// J_c = (1, 1), c = x₁+x₂ − 1). One SQP iteration from x_0 =
// (0, 0) should produce a step p that lands at the true optimum.
//
// True optimum: minimize ½(x₁²+x₂²) − x₁ − 2x₂ s.t. x₁+x₂ = 1.
// Lagrangian: x₁ − 1 + λ = 0, x₂ − 2 + λ = 0, x₁+x₂ = 1.
// ⇒ x₁ = 1 − λ, x₂ = 2 − λ, sum: 3 − 2λ = 1 ⇒ λ = 1.
// ⇒ x* = (0, 1), λ_g = 1. From x_0 = (0, 0): p = (0, 1).
// ─────────────────────────────────────────────────────────────────
#[test]
fn qp_assembly_one_sqp_iter_solves_convex_eq_nlp() {
    let n = 2;
    let m = 1;
    let x = vec![0.0; n];

    // ∇f(x) = x − (1, 2)
    let grad_f = vec![x[0] - 1.0, x[1] - 2.0];

    // c(x) = x₁ + x₂ − 1 = −1 at x_0
    let c_vals = vec![x[0] + x[1] - 1.0];
    let bl_c = vec![0.0];
    let bu_c = vec![0.0];

    // No variable bounds.
    let xl_orig = vec![NLP_LOWER_BOUND_INF; n];
    let xu_orig = vec![NLP_UPPER_BOUND_INF; n];

    // J_c = [1, 1] — one row, two columns.
    let jac_c = Triplet {
        n_rows: m,
        n_cols: n,
        irow: vec![1, 1],
        jcol: vec![1, 2],
        vals: vec![1.0, 1.0],
    };

    // ∇²L = diag(1, 1) — Lagrangian Hessian of ½‖x‖² is I.
    let hess_lag = Triplet {
        n_rows: n,
        n_cols: n,
        irow: vec![1, 2],
        jcol: vec![1, 2],
        vals: vec![1.0, 1.0],
    };

    let qp_data = SqpQpData::build(
        &x,
        &grad_f,
        &c_vals,
        &bl_c,
        &bu_c,
        &xl_orig,
        &xu_orig,
        jac_c,
        hess_lag,
        HessianInertia::Psd,
    );

    // Spot-check the constructed QP bounds:
    //   bl_qp = bl_c − c_vals = 0 − (−1) = 1
    //   bu_qp = bu_c − c_vals = 0 − (−1) = 1
    assert!((qp_data.bl[0] - 1.0).abs() < 1e-12);
    assert!((qp_data.bu[0] - 1.0).abs() < 1e-12);

    // Solve the QP for the SQP step.
    let qp = qp_data.as_qp();
    let mut solver =
        ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()));
    let sol = solver.solve(&qp, None, &QpOptions::default()).unwrap();
    assert_eq!(sol.status, QpStatus::Optimal);

    // Step p should land at (0, 1) from x_0 = (0, 0).
    assert!((sol.x[0] - 0.0).abs() < 1e-10, "p[0] = {}", sol.x[0]);
    assert!((sol.x[1] - 1.0).abs() < 1e-10, "p[1] = {}", sol.x[1]);
    // QP multiplier on the equality matches the closed-form
    // Lagrange multiplier (sign per our convention):
    // Hx + Aᵀλ = −g ⇒ at x_0 + p = (0, 1): (0, 1) + (λ, λ) = (1, 2),
    // so λ = 1, hence sol.lambda_g[0] should be 1.0.
    assert!(
        (sol.lambda_g[0] - 1.0).abs() < 1e-10,
        "λ_g[0] = {}",
        sol.lambda_g[0]
    );
}

// ─────────────────────────────────────────────────────────────────
// Hand-coded NLP fixture used by the SqpAlgorithm tests below.
//
//     min ½(x₁² + x₂²) − x₁ − 2x₂  s.t. x₁ + x₂ = 1, no bounds.
//
// Closed form (Lagrangian): x* = (0, 1), λ_g = 1, obj* = −1.5.
// Same problem as `qp_assembly_one_sqp_iter_solves_convex_eq_nlp`
// but driven through the full SqpAlgorithm::optimize loop.
// ─────────────────────────────────────────────────────────────────
struct ConvexEqNlp;

impl SqpProblemSpec for ConvexEqNlp {
    fn n(&self) -> usize {
        2
    }
    fn m(&self) -> usize {
        1
    }
    fn x_init(&self) -> Vec<f64> {
        vec![0.0, 0.0]
    }
    fn variable_bounds(&self) -> (Vec<f64>, Vec<f64>) {
        (vec![NLP_LOWER_BOUND_INF; 2], vec![NLP_UPPER_BOUND_INF; 2])
    }
    fn constraint_bounds(&self) -> (Vec<f64>, Vec<f64>) {
        (vec![0.0], vec![0.0])
    }
    fn eval_f(&mut self, x: &[f64]) -> f64 {
        0.5 * (x[0] * x[0] + x[1] * x[1]) - x[0] - 2.0 * x[1]
    }
    fn eval_grad_f(&mut self, x: &[f64]) -> Vec<f64> {
        vec![x[0] - 1.0, x[1] - 2.0]
    }
    fn eval_c(&mut self, x: &[f64]) -> Vec<f64> {
        vec![x[0] + x[1] - 1.0]
    }
    fn eval_jac_c(&mut self, _x: &[f64]) -> Triplet {
        Triplet {
            n_rows: 1,
            n_cols: 2,
            irow: vec![1, 1],
            jcol: vec![1, 2],
            vals: vec![1.0, 1.0],
        }
    }
    fn eval_hess_lag(&mut self, _x: &[f64], _lambda_g: &[f64]) -> Triplet {
        Triplet {
            n_rows: 2,
            n_cols: 2,
            irow: vec![1, 2],
            jcol: vec![1, 2],
            vals: vec![1.0, 1.0],
        }
    }
}

#[test]
fn sqp_optimize_convex_eq_nlp_one_iter() {
    let qp_solver =
        ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()));
    let mut alg = SqpAlgorithm::new(qp_solver, SqpOptions::default());
    let mut nlp = ConvexEqNlp;

    let res = alg.optimize(&mut nlp).unwrap();
    assert_eq!(res.status, SqpStatus::Optimal);

    // Closed form: x* = (0, 1), λ_g = 1, obj* = −1.5.
    assert!((res.x[0] - 0.0).abs() < 1e-9, "x[0] = {}", res.x[0]);
    assert!((res.x[1] - 1.0).abs() < 1e-9, "x[1] = {}", res.x[1]);
    assert!(
        (res.lambda_g[0] - 1.0).abs() < 1e-9,
        "λ_g[0] = {}",
        res.lambda_g[0]
    );
    assert!((res.obj - (-1.5)).abs() < 1e-9, "obj = {}", res.obj);

    // The QP is exact for this NLP (∇²L is constant; ∇f is
    // linear) — convergence should take exactly one full SQP
    // iteration: solve QP, take step, KKT-check on the new
    // iterate, declare optimal.
    assert_eq!(res.n_iter, 1);
    assert_eq!(res.n_qp_solves, 1);
}

// ─────────────────────────────────────────────────────────────────
// Ill-conditioned equality-constrained QP (gh #361):
//
//     min ½ xᵀPx + cᵀx   s.t.  x₁ + x₂ + x₃ = 3
//     P = diag(1, 100, 1000),  c = (−2, −101, −1001)
//
// Closed form: x* = (1, 1, 1), λ* = 1, f* = −553.5.
//
// Under a quasi-Newton Hessian this used to expose the
// inconsistent-multiplier curvature pair: `y` was differenced across
// *two different* multipliers, so for these (linear) constraints it
// carried a spurious `Aᵀ(λ_k − λ_{k−1})` term. The multiplier then
// oscillated and diverged (−13, 19, −69, 104, −145, 581, −1320, 3176, …)
// while `x` sat on the exact optimum, and the solve exited
// `MaxIter` *at the right answer* because the stationarity residual is
// formed from that multiplier. Hence the assertions below check the
// multiplier and the status, not just `x`.
// ─────────────────────────────────────────────────────────────────
struct IllConditionedEqQp;

impl SqpProblemSpec for IllConditionedEqQp {
    fn n(&self) -> usize {
        3
    }
    fn m(&self) -> usize {
        1
    }
    fn x_init(&self) -> Vec<f64> {
        vec![0.0, 0.0, 0.0]
    }
    fn variable_bounds(&self) -> (Vec<f64>, Vec<f64>) {
        (vec![NLP_LOWER_BOUND_INF; 3], vec![NLP_UPPER_BOUND_INF; 3])
    }
    fn constraint_bounds(&self) -> (Vec<f64>, Vec<f64>) {
        (vec![0.0], vec![0.0])
    }
    fn eval_f(&mut self, x: &[f64]) -> f64 {
        0.5 * (x[0] * x[0] + 100.0 * x[1] * x[1] + 1000.0 * x[2] * x[2])
            - 2.0 * x[0]
            - 101.0 * x[1]
            - 1001.0 * x[2]
    }
    fn eval_grad_f(&mut self, x: &[f64]) -> Vec<f64> {
        vec![x[0] - 2.0, 100.0 * x[1] - 101.0, 1000.0 * x[2] - 1001.0]
    }
    fn eval_c(&mut self, x: &[f64]) -> Vec<f64> {
        vec![x[0] + x[1] + x[2] - 3.0]
    }
    fn eval_jac_c(&mut self, _x: &[f64]) -> Triplet {
        Triplet {
            n_rows: 1,
            n_cols: 3,
            irow: vec![1, 1, 1],
            jcol: vec![1, 2, 3],
            vals: vec![1.0, 1.0, 1.0],
        }
    }
    fn eval_hess_lag(&mut self, _x: &[f64], _lambda_g: &[f64]) -> Triplet {
        Triplet {
            n_rows: 3,
            n_cols: 3,
            irow: vec![1, 2, 3],
            jcol: vec![1, 2, 3],
            vals: vec![1.0, 100.0, 1000.0],
        }
    }
}

#[test]
fn issue_361_ill_conditioned_eq_qp_converges_under_quasi_newton() {
    for hess in [
        SqpHessianSource::DampedBfgs,
        SqpHessianSource::Lbfgs,
        SqpHessianSource::Exact,
    ] {
        let qp_solver =
            ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()));
        let mut opts = SqpOptions::default();
        opts.hessian = hess;
        let mut alg = SqpAlgorithm::new(qp_solver, opts);
        let mut nlp = IllConditionedEqQp;
        let res = alg.optimize(&mut nlp).unwrap();

        assert_eq!(res.status, SqpStatus::Optimal, "hess={hess:?}: {res:?}");
        for (i, xi) in res.x.iter().enumerate() {
            assert!(
                (xi - 1.0).abs() < 1e-6,
                "hess={hess:?}: x[{i}] = {xi}, expected 1"
            );
        }
        // The multiplier is the quantity the old inconsistent-`y` update
        // destroyed, so assert it directly.
        assert!(
            (res.lambda_g[0] - 1.0).abs() < 1e-4,
            "hess={hess:?}: λ_g = {}, expected 1",
            res.lambda_g[0]
        );
        assert!(
            (res.obj - (-553.5)).abs() < 1e-5,
            "hess={hess:?}: obj = {}",
            res.obj
        );
    }
}

// ─────────────────────────────────────────────────────────────────
// Nonlinear NLP:
//
//     min ½(x − 3)² + ½(y − 2)²   s.t.  x² + y² = 4
//
// True optimum on the circle of radius 2 closest to (3, 2). The
// optimum is on the ray from origin to (3, 2), at distance 2:
// scale (3, 2) by 2/√13. x* = 6/√13 ≈ 1.6641, y* = 4/√13 ≈ 1.1094.
// ─────────────────────────────────────────────────────────────────
struct NonlinearEqNlp;

impl SqpProblemSpec for NonlinearEqNlp {
    fn n(&self) -> usize {
        2
    }
    fn m(&self) -> usize {
        1
    }
    fn x_init(&self) -> Vec<f64> {
        vec![1.0, 1.0] // on the feasible disk interior
    }
    fn variable_bounds(&self) -> (Vec<f64>, Vec<f64>) {
        (vec![NLP_LOWER_BOUND_INF; 2], vec![NLP_UPPER_BOUND_INF; 2])
    }
    fn constraint_bounds(&self) -> (Vec<f64>, Vec<f64>) {
        (vec![0.0], vec![0.0])
    }
    fn eval_f(&mut self, x: &[f64]) -> f64 {
        0.5 * ((x[0] - 3.0).powi(2) + (x[1] - 2.0).powi(2))
    }
    fn eval_grad_f(&mut self, x: &[f64]) -> Vec<f64> {
        vec![x[0] - 3.0, x[1] - 2.0]
    }
    fn eval_c(&mut self, x: &[f64]) -> Vec<f64> {
        vec![x[0] * x[0] + x[1] * x[1] - 4.0]
    }
    fn eval_jac_c(&mut self, x: &[f64]) -> Triplet {
        Triplet {
            n_rows: 1,
            n_cols: 2,
            irow: vec![1, 1],
            jcol: vec![1, 2],
            vals: vec![2.0 * x[0], 2.0 * x[1]],
        }
    }
    fn eval_hess_lag(&mut self, _x: &[f64], lambda_g: &[f64]) -> Triplet {
        // ∇²f = I; ∇²c = 2I. So ∇²L = I + λ_g · 2I = (1 + 2λ_g) I.
        let diag = 1.0 + 2.0 * lambda_g[0];
        Triplet {
            n_rows: 2,
            n_cols: 2,
            irow: vec![1, 2],
            jcol: vec![1, 2],
            vals: vec![diag, diag],
        }
    }
}

// ─────────────────────────────────────────────────────────────────
// Minimal `IpoptNlp` impl for the convex equality NLP. Exercises
// the IpoptNlpAdapter end-to-end through SqpAlgorithm::optimize.
//
// Same problem as ConvexEqNlp above (closed-form x* = (0, 1),
// λ_g = 1, obj = -1.5) but presented through the algorithm-side
// IpoptNlp trait so the adapter path is fully exercised.
// ─────────────────────────────────────────────────────────────────
struct ConvexEqIpoptNlp {
    x_l: DenseVector,
    x_u: DenseVector,
    d_l: DenseVector,
    d_u: DenseVector,
    jac_c_space: Rc<GenTMatrixSpace>,
    jac_d_space: Rc<GenTMatrixSpace>,
    hess_space: Rc<SymTMatrixSpace>,
    px_l_space: Rc<ExpansionMatrixSpace>,
    px_u_space: Rc<ExpansionMatrixSpace>,
    pd_l_space: Rc<ExpansionMatrixSpace>,
    pd_u_space: Rc<ExpansionMatrixSpace>,
}

impl ConvexEqIpoptNlp {
    fn new() -> Self {
        let n_var = 2;
        // All variables are unbounded → compressed `x_l`/`x_u` are
        // empty, and px_l/px_u are 2×0 ExpansionMatrices with no
        // small→large map entries (matching the OrigIpoptNlp
        // contract for an all-free-variable NLP).
        let bound_space = DenseVectorSpace::new(0);
        let d_space_inh = DenseVectorSpace::new(0);
        let x_l = bound_space.make_new_dense();
        let x_u = bound_space.make_new_dense();
        let d_l = d_space_inh.make_new_dense();
        let d_u = d_space_inh.make_new_dense();

        // Jacobian of c (1 row × 2 cols, nnz = 2 at columns 1, 2).
        let jac_c_space = GenTMatrixSpace::new(1, 2, vec![1, 1], vec![1, 2]);
        // Empty jac_d (0 rows × 2 cols).
        let jac_d_space = GenTMatrixSpace::new(0, 2, vec![], vec![]);
        // Hessian (2 × 2 diag).
        let hess_space = SymTMatrixSpace::new(2, vec![1, 2], vec![1, 2]);
        // Bound expansion matrices: n_large = n_var (or 0 for d), n_small = 0.
        let px_l_space = ExpansionMatrixSpace::new(n_var, 0, &[], 0);
        let px_u_space = ExpansionMatrixSpace::new(n_var, 0, &[], 0);
        let pd_l_space = ExpansionMatrixSpace::new(0, 0, &[], 0);
        let pd_u_space = ExpansionMatrixSpace::new(0, 0, &[], 0);

        Self {
            x_l,
            x_u,
            d_l,
            d_u,
            jac_c_space,
            jac_d_space,
            hess_space,
            px_l_space,
            px_u_space,
            pd_l_space,
            pd_u_space,
        }
    }
}

impl crate::ipopt_nlp::Nlp for ConvexEqIpoptNlp {
    fn n(&self) -> Index {
        2
    }
    fn m_eq(&self) -> Index {
        1
    }
    fn m_ineq(&self) -> Index {
        0
    }

    fn eval_f(&mut self, x: &dyn Vector) -> Number {
        let dx = x.as_any().downcast_ref::<DenseVector>().unwrap();
        let v = dx.expanded_values();
        0.5 * (v[0] * v[0] + v[1] * v[1]) - v[0] - 2.0 * v[1]
    }
    fn eval_grad_f(&mut self, x: &dyn Vector, g: &mut dyn Vector) {
        let dx = x.as_any().downcast_ref::<DenseVector>().unwrap();
        let v = dx.expanded_values();
        let dg = g.as_any_mut().downcast_mut::<DenseVector>().unwrap();
        dg.set_values(&[v[0] - 1.0, v[1] - 2.0]);
    }
    fn eval_c(&mut self, x: &dyn Vector, c: &mut dyn Vector) {
        let dx = x.as_any().downcast_ref::<DenseVector>().unwrap();
        let v = dx.expanded_values();
        let dc = c.as_any_mut().downcast_mut::<DenseVector>().unwrap();
        dc.set_values(&[v[0] + v[1] - 1.0]);
    }
    fn eval_d(&mut self, _x: &dyn Vector, _d: &mut dyn Vector) {
        // m_ineq = 0; no work.
    }
    fn eval_jac_c(&mut self, _x: &dyn Vector) -> Rc<dyn Matrix> {
        let mut jac = GenTMatrix::new(Rc::clone(&self.jac_c_space));
        jac.set_values(&[1.0, 1.0]);
        Rc::new(jac)
    }
    fn eval_jac_d(&mut self, _x: &dyn Vector) -> Rc<dyn Matrix> {
        Rc::new(GenTMatrix::new(Rc::clone(&self.jac_d_space)))
    }
    fn eval_h(
        &mut self,
        _x: &dyn Vector,
        _obj_factor: Number,
        _y_c: &dyn Vector,
        _y_d: &dyn Vector,
    ) -> Rc<dyn SymMatrix> {
        let mut h = SymTMatrix::new(Rc::clone(&self.hess_space));
        h.set_values(&[1.0, 1.0]);
        Rc::new(h)
    }
}

impl crate::ipopt_nlp::IpoptNlp for ConvexEqIpoptNlp {
    fn x_l(&self) -> &dyn Vector {
        &self.x_l
    }
    fn x_u(&self) -> &dyn Vector {
        &self.x_u
    }
    fn d_l(&self) -> &dyn Vector {
        &self.d_l
    }
    fn d_u(&self) -> &dyn Vector {
        &self.d_u
    }
    fn px_l(&self) -> Rc<dyn Matrix> {
        Rc::new(ExpansionMatrix::new(Rc::clone(&self.px_l_space)))
    }
    fn px_u(&self) -> Rc<dyn Matrix> {
        Rc::new(ExpansionMatrix::new(Rc::clone(&self.px_u_space)))
    }
    fn pd_l(&self) -> Rc<dyn Matrix> {
        Rc::new(ExpansionMatrix::new(Rc::clone(&self.pd_l_space)))
    }
    fn pd_u(&self) -> Rc<dyn Matrix> {
        Rc::new(ExpansionMatrix::new(Rc::clone(&self.pd_u_space)))
    }
    fn get_starting_x(&mut self, x: &mut dyn Vector) -> bool {
        let dx = x.as_any_mut().downcast_mut::<DenseVector>().unwrap();
        dx.set_values(&[0.0, 0.0]);
        true
    }
}

#[test]
fn sqp_via_ipopt_adapter_solves_convex_eq_nlp() {
    let nlp: Rc<RefCell<dyn crate::ipopt_nlp::IpoptNlp>> =
        Rc::new(RefCell::new(ConvexEqIpoptNlp::new()));
    let mut adapter = IpoptNlpAdapter::new(nlp);

    let qp_solver =
        ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()));
    let mut alg = SqpAlgorithm::new(qp_solver, SqpOptions::default());

    let res = alg.optimize(&mut adapter).unwrap();
    assert_eq!(res.status, SqpStatus::Optimal);
    assert!((res.x[0] - 0.0).abs() < 1e-9, "x[0] = {}", res.x[0]);
    assert!((res.x[1] - 1.0).abs() < 1e-9, "x[1] = {}", res.x[1]);
    assert!(
        (res.lambda_g[0] - 1.0).abs() < 1e-9,
        "λ_g[0] = {}",
        res.lambda_g[0]
    );
    assert!((res.obj - (-1.5)).abs() < 1e-9, "obj = {}", res.obj);
    assert_eq!(res.n_iter, 1);
    assert_eq!(res.n_qp_solves, 1);
}

#[test]
fn sqp_lbfgs_converges_on_nonlinear_nlp() {
    // Same circle-projection NLP. With
    // `SqpHessianSource::Lbfgs` the QP Hessian is rebuilt at each
    // step from a circular buffer of (s, y) pairs.  Should
    // converge to the same closed-form optimum.
    let qp_solver =
        ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()));
    let mut opts = SqpOptions::default();
    opts.hessian = SqpHessianSource::Lbfgs;
    opts.lbfgs_max_history = 6;
    opts.max_iter = 100;
    let mut alg = SqpAlgorithm::new(qp_solver, opts);
    let mut nlp = NonlinearEqNlp;

    let res = alg.optimize(&mut nlp).unwrap();
    assert_eq!(
        res.status,
        SqpStatus::Optimal,
        "L-BFGS SQP must converge; got {:?} after {} iters",
        res.status,
        res.n_iter
    );
    let scale = 2.0 / 13.0_f64.sqrt();
    let expected = [3.0 * scale, 2.0 * scale];
    for (i, (a, b)) in res.x.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - b).abs() < 1e-5,
            "L-BFGS SQP x[{i}] = {a}, expected {b} (diff {:.2e})",
            (a - b).abs(),
        );
    }
}

#[test]
fn sqp_damped_bfgs_converges_on_nonlinear_nlp() {
    // Same circle-projection NLP. With
    // `SqpHessianSource::DampedBfgs` the QP Hessian comes from
    // a Powell-damped BFGS iterate rather than `eval_hess_lag`.
    // Should converge to the same closed-form optimum;
    // iteration count may be different (BFGS lags exact ∇²L by
    // a few iterations).
    let qp_solver =
        ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()));
    let mut opts = SqpOptions::default();
    opts.hessian = SqpHessianSource::DampedBfgs;
    opts.max_iter = 50; // generous budget for BFGS convergence
    let mut alg = SqpAlgorithm::new(qp_solver, opts);
    let mut nlp = NonlinearEqNlp;

    let res = alg.optimize(&mut nlp).unwrap();
    assert_eq!(
        res.status,
        SqpStatus::Optimal,
        "BFGS SQP must converge; got {:?} after {} iters",
        res.status,
        res.n_iter
    );
    let scale = 2.0 / 13.0_f64.sqrt();
    let expected = [3.0 * scale, 2.0 * scale];
    for (i, (a, b)) in res.x.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - b).abs() < 1e-5,
            "BFGS SQP x[{i}] = {a}, expected {b} (diff {:.2e})",
            (a - b).abs(),
        );
    }
}

#[test]
fn sqp_filter_globalization_matches_l1_on_nonlinear_nlp() {
    // Same circle-projection NLP. With SqpGlobalization::Filter,
    // the Fletcher-Leyffer acceptance criterion replaces the l1
    // Armijo backtracking. Both should converge to the same
    // closed-form optimum.
    let qp_solver =
        ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()));
    let mut opts = SqpOptions::default();
    opts.globalization = SqpGlobalization::Filter;
    let mut alg = SqpAlgorithm::new(qp_solver, opts);
    let mut nlp = NonlinearEqNlp;

    let res = alg.optimize(&mut nlp).unwrap();
    assert_eq!(
        res.status,
        SqpStatus::Optimal,
        "filter SQP must converge; got {:?} after {} iters",
        res.status,
        res.n_iter
    );
    let scale = 2.0 / 13.0_f64.sqrt();
    let expected = [3.0 * scale, 2.0 * scale];
    for (i, (a, b)) in res.x.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - b).abs() < 1e-6,
            "filter SQP x[{i}] = {a}, expected {b} (diff {:.2e})",
            (a - b).abs(),
        );
    }
}

#[test]
fn sqp_warm_start_skips_qp_solve_when_already_optimal() {
    // Solve the convex equality NLP, then re-run starting from the
    // optimum with the result's `working_set` carried in. The
    // re-run must converge with zero QP solves (the very first
    // KKT check declares optimality before the QP loop body
    // executes).
    let qp_solver_a =
        ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()));
    let mut alg_a = SqpAlgorithm::new(qp_solver_a, SqpOptions::default());

    let mut nlp = ConvexEqNlp;
    let res_a = alg_a.optimize(&mut nlp).unwrap();
    assert_eq!(res_a.status, SqpStatus::Optimal);
    let ws = res_a.working_set.expect("solve must produce a WS");

    // Build a SqpIterates that pins the iterate at the optimum
    // and carries the working set.
    let warm = SqpIterates {
        x: res_a.x.clone(),
        lambda_g: res_a.lambda_g.clone(),
        lambda_x: res_a.lambda_x.clone(),
        working: Some(ws),
    };

    let qp_solver_b =
        ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()));
    let mut alg_b = SqpAlgorithm::new(qp_solver_b, SqpOptions::default());
    let res_b = alg_b
        .optimize_with_warm_start(&mut nlp, Some(warm))
        .unwrap();
    assert_eq!(res_b.status, SqpStatus::Optimal);
    assert_eq!(
        res_b.n_qp_solves, 0,
        "warm-started at optimum should solve no QP"
    );
    assert!(res_b.working_set.is_some());
}

#[test]
fn classify_working_set_reproduces_sqp_solver_output_on_convex_eq() {
    // Run a cold SQP solve, then ask `classify_working_set` to
    // reconstruct the active set from the converged primal/dual
    // and bounds. The classifier output must match the QP
    // solver's working set entry-by-entry — the cross-check that
    // the IPM→SQP-corrector handoff produces the right WS.
    use crate::sqp::classify_working_set;

    let qp_solver =
        ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()));
    let mut alg = SqpAlgorithm::new(qp_solver, SqpOptions::default());
    let mut nlp = ConvexEqNlp;
    let res = alg.optimize(&mut nlp).unwrap();
    assert_eq!(res.status, SqpStatus::Optimal);

    // Use the SqpProblemSpec to fetch bounds + final g(x*).
    let (xl, xu) = nlp.variable_bounds();
    let (bl_c, bu_c) = nlp.constraint_bounds();
    let g_final = nlp.eval_c(&res.x);

    // `lambda_g` is m_eq + m_ineq stacked; for this fixture
    // m_eq = m, m_ineq = 0, so all rows are equalities.
    let ws_classified = classify_working_set(
        &res.lambda_x,
        &res.lambda_g,
        nlp.m(),
        &res.x,
        &xl,
        &xu,
        &g_final,
        &bl_c,
        &bu_c,
        1e-8,
        1e-6,
    );
    let ws_solver = res.working_set.as_ref().unwrap();
    // For this fixture both must classify the single equality
    // row as Equality and both variables as Inactive (no finite
    // bounds).
    assert_eq!(ws_classified.bounds, ws_solver.bounds);
    assert_eq!(ws_classified.constraints, ws_solver.constraints);
}

#[test]
fn sqp_warm_start_rejects_wrong_dimension() {
    let qp_solver =
        ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()));
    let mut alg = SqpAlgorithm::new(qp_solver, SqpOptions::default());
    let mut nlp = ConvexEqNlp;
    // n = 2, m = 1; deliberately wrong-sized iterate.
    let bogus = SqpIterates {
        x: vec![0.0, 0.0, 0.0],
        lambda_g: vec![0.0],
        lambda_x: vec![0.0, 0.0],
        working: None,
    };
    let err = alg.optimize_with_warm_start(&mut nlp, Some(bogus));
    assert!(matches!(err, Err(SqpError::DimensionMismatch(_))));
}

#[test]
fn sqp_optimize_nonlinear_eq_nlp_converges() {
    let qp_solver =
        ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()));
    let mut alg = SqpAlgorithm::new(qp_solver, SqpOptions::default());
    let mut nlp = NonlinearEqNlp;

    let res = alg.optimize(&mut nlp).unwrap();
    assert_eq!(
        res.status,
        SqpStatus::Optimal,
        "status = {:?}, n_iter = {}",
        res.status,
        res.n_iter
    );

    // x* = (6/√13, 4/√13) ≈ (1.6641, 1.1094).
    let scale = 2.0 / 13.0_f64.sqrt();
    let expected = [3.0 * scale, 2.0 * scale];
    for (i, (a, b)) in res.x.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - b).abs() < 1e-6,
            "x[{i}] = {a}, expected {b}, diff = {}",
            (a - b).abs(),
        );
    }
    // Constraint violation should be < tol.
    let cx = res.x[0] * res.x[0] + res.x[1] * res.x[1] - 4.0;
    assert!(cx.abs() < 1e-6, "‖c(x*)‖ = {} but should be near zero", cx);
}

#[test]
fn qp_assembly_preserves_inf_bounds_in_shift() {
    // Variable bounds: xl = -inf, xu = +inf. After shifting by
    // x, they should remain at the sentinel ±inf values.
    let n = 1;
    let m = 0;
    let x = vec![3.7];
    let grad_f = vec![0.0];
    let c_vals: Vec<f64> = vec![];
    let bl_c: Vec<f64> = vec![];
    let bu_c: Vec<f64> = vec![];
    let xl_orig = vec![NLP_LOWER_BOUND_INF];
    let xu_orig = vec![NLP_UPPER_BOUND_INF];

    let jac_c = Triplet {
        n_rows: 0,
        n_cols: n,
        irow: vec![],
        jcol: vec![],
        vals: vec![],
    };
    let hess_lag = Triplet {
        n_rows: n,
        n_cols: n,
        irow: vec![1],
        jcol: vec![1],
        vals: vec![1.0],
    };
    let data = SqpQpData::build(
        &x,
        &grad_f,
        &c_vals,
        &bl_c,
        &bu_c,
        &xl_orig,
        &xu_orig,
        jac_c,
        hess_lag,
        HessianInertia::Psd,
    );

    // After shifting, ±inf is still ±inf — the sentinels survive.
    assert_eq!(data.xl[0], NLP_LOWER_BOUND_INF);
    assert_eq!(data.xu[0], NLP_UPPER_BOUND_INF);

    // Ignore unused-but-clippy-cared-about warning by touching m.
    let _ = m;
}

// ─────────────────────────────────────────────────────────────────
// Maratos-effect fixture (issue #349, FINDING B).
//
//     min 2(x₁² + x₂² − 1) − x₁   s.t.  x₁² + x₂² = 1,   x* = (1, 0).
// ─────────────────────────────────────────────────────────────────
struct MaratosNlp {
    x0: [f64; 2],
}
impl SqpProblemSpec for MaratosNlp {
    fn n(&self) -> usize {
        2
    }
    fn m(&self) -> usize {
        1
    }
    fn x_init(&self) -> Vec<f64> {
        self.x0.to_vec()
    }
    fn variable_bounds(&self) -> (Vec<f64>, Vec<f64>) {
        (vec![NLP_LOWER_BOUND_INF; 2], vec![NLP_UPPER_BOUND_INF; 2])
    }
    fn constraint_bounds(&self) -> (Vec<f64>, Vec<f64>) {
        (vec![0.0], vec![0.0])
    }
    fn eval_f(&mut self, x: &[f64]) -> f64 {
        2.0 * (x[0] * x[0] + x[1] * x[1] - 1.0) - x[0]
    }
    fn eval_grad_f(&mut self, x: &[f64]) -> Vec<f64> {
        vec![4.0 * x[0] - 1.0, 4.0 * x[1]]
    }
    fn eval_c(&mut self, x: &[f64]) -> Vec<f64> {
        vec![x[0] * x[0] + x[1] * x[1] - 1.0]
    }
    fn eval_jac_c(&mut self, x: &[f64]) -> Triplet {
        Triplet {
            n_rows: 1,
            n_cols: 2,
            irow: vec![1, 1],
            jcol: vec![1, 2],
            vals: vec![2.0 * x[0], 2.0 * x[1]],
        }
    }
    fn eval_hess_lag(&mut self, _x: &[f64], lambda_g: &[f64]) -> Triplet {
        // ∇²f = 4I; ∇²c = 2I. ∇²L = (4 + 2λ) I.
        let diag = 4.0 + 2.0 * lambda_g[0];
        Triplet {
            n_rows: 2,
            n_cols: 2,
            irow: vec![1, 2],
            jcol: vec![1, 2],
            vals: vec![diag, diag],
        }
    }
}

// ─────────────────────────────────────────────────────────────────
// HS6 fixture (issue #349, FINDING B).
//
//     min (1 − x₁)²   s.t.  10(x₂ − x₁²) = 0,   x* = (1, 1).
// ─────────────────────────────────────────────────────────────────
struct Hs6Nlp {
    x0: [f64; 2],
}
impl SqpProblemSpec for Hs6Nlp {
    fn n(&self) -> usize {
        2
    }
    fn m(&self) -> usize {
        1
    }
    fn x_init(&self) -> Vec<f64> {
        self.x0.to_vec()
    }
    fn variable_bounds(&self) -> (Vec<f64>, Vec<f64>) {
        (vec![NLP_LOWER_BOUND_INF; 2], vec![NLP_UPPER_BOUND_INF; 2])
    }
    fn constraint_bounds(&self) -> (Vec<f64>, Vec<f64>) {
        (vec![0.0], vec![0.0])
    }
    fn eval_f(&mut self, x: &[f64]) -> f64 {
        (1.0 - x[0]).powi(2)
    }
    fn eval_grad_f(&mut self, x: &[f64]) -> Vec<f64> {
        vec![-2.0 * (1.0 - x[0]), 0.0]
    }
    fn eval_c(&mut self, x: &[f64]) -> Vec<f64> {
        vec![10.0 * (x[1] - x[0] * x[0])]
    }
    fn eval_jac_c(&mut self, x: &[f64]) -> Triplet {
        Triplet {
            n_rows: 1,
            n_cols: 2,
            irow: vec![1, 1],
            jcol: vec![1, 2],
            vals: vec![-20.0 * x[0], 10.0],
        }
    }
    fn eval_hess_lag(&mut self, _x: &[f64], lambda_g: &[f64]) -> Triplet {
        // ∇²f = diag(2, 0); ∇²c = diag(−20, 0).
        Triplet {
            n_rows: 2,
            n_cols: 2,
            irow: vec![1, 2],
            jcol: vec![1, 2],
            vals: vec![2.0 - 20.0 * lambda_g[0], 0.0],
        }
    }
}

// ─────────────────────────────────────────────────────────────────
// Issue #349 regression tests: the second-order correction (SOC)
// added to both globalizations must defeat the Maratos effect.
// Before SOC, the filter/l1 line searches stalled
// (`Search_Direction_Becomes_Too_Small`) or hit the iteration cap on
// these standard curved-constraint NLPs; Ipopt converges from every
// start. See `sqp/filter.rs` / `sqp/line_search.rs`.
// ─────────────────────────────────────────────────────────────────

/// The Maratos problem must converge from every starting angle on the
/// unit circle, under every Hessian source and both globalizations —
/// and quickly, since SOC restores the unit-step (superlinear) rate
/// that the Maratos effect otherwise destroys.
#[test]
fn issue_349_maratos_converges_from_all_starts() {
    for hess in [
        SqpHessianSource::Exact,
        SqpHessianSource::DampedBfgs,
        SqpHessianSource::Lbfgs,
    ] {
        for glob in [SqpGlobalization::Filter, SqpGlobalization::L1Elastic] {
            for &t in &[0.05_f64, 0.10, 0.30, 0.50, 0.80] {
                let qp_solver = ParametricActiveSetSolver::new(Box::new(
                    pounce_feral::FeralSolverInterface::new(),
                ));
                let mut opts = SqpOptions::default();
                opts.hessian = hess;
                opts.globalization = glob;
                let mut alg = SqpAlgorithm::new(qp_solver, opts);
                let mut nlp = MaratosNlp {
                    x0: [t.cos(), t.sin()],
                };
                let res = alg.optimize(&mut nlp).unwrap();
                let xerr = ((res.x[0] - 1.0).powi(2) + res.x[1].powi(2)).sqrt();
                assert_eq!(
                    res.status,
                    SqpStatus::Optimal,
                    "Maratos t={t} hess={hess:?} glob={glob:?}: {:?} after {} iters (xerr={xerr:.2e})",
                    res.status,
                    res.n_iter,
                );
                assert!(
                    xerr < 1e-4,
                    "Maratos t={t} hess={hess:?} glob={glob:?}: xerr={xerr:.2e} too large",
                );
            }
        }
    }
}

/// HS6 (singular objective Hessian, strongly curved equality) must
/// converge from `(0.5, 0.5)` under *every* Hessian source and both
/// globalizations. This bites on the parent commit: pre-SOC, the
/// filter globalization with the L-BFGS Hessian stalled here
/// (`QpStepFailed`, `Search_Direction_Becomes_Too_Small`, xerr≈3e-4);
/// the SOC plus the cold-start QP fallback carry it to x* = (1,1).
/// The canonical `(-1.2, 1)` start is additionally checked under the
/// exact Hessian (Ipopt reaches x* in ~5 iters).
#[test]
fn issue_349_hs6_converges() {
    for hess in [
        SqpHessianSource::Exact,
        SqpHessianSource::DampedBfgs,
        SqpHessianSource::Lbfgs,
    ] {
        for glob in [SqpGlobalization::Filter, SqpGlobalization::L1Elastic] {
            let qp_solver =
                ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()));
            let mut opts = SqpOptions::default();
            opts.hessian = hess;
            opts.globalization = glob;
            let mut alg = SqpAlgorithm::new(qp_solver, opts);
            let mut nlp = Hs6Nlp { x0: [0.5, 0.5] };
            let res = alg.optimize(&mut nlp).unwrap();
            let xerr = ((res.x[0] - 1.0).powi(2) + (res.x[1] - 1.0).powi(2)).sqrt();
            assert_eq!(
                res.status,
                SqpStatus::Optimal,
                "HS6 (0.5,0.5) hess={hess:?} glob={glob:?}: {:?} after {} iters (f={:.4}, xerr={xerr:.2e})",
                res.status,
                res.n_iter,
                res.obj,
            );
            assert!(
                xerr < 1e-4,
                "HS6 (0.5,0.5) hess={hess:?} glob={glob:?}: xerr={xerr:.2e} too large",
            );
        }
    }

    // Canonical HS6 start, exact Hessian, both globalizations.
    for glob in [SqpGlobalization::Filter, SqpGlobalization::L1Elastic] {
        let qp_solver =
            ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()));
        let mut opts = SqpOptions::default();
        opts.hessian = SqpHessianSource::Exact;
        opts.globalization = glob;
        let mut alg = SqpAlgorithm::new(qp_solver, opts);
        let mut nlp = Hs6Nlp { x0: [-1.2, 1.0] };
        let res = alg.optimize(&mut nlp).unwrap();
        let xerr = ((res.x[0] - 1.0).powi(2) + (res.x[1] - 1.0).powi(2)).sqrt();
        assert_eq!(
            res.status,
            SqpStatus::Optimal,
            "HS6 (-1.2,1) exact glob={glob:?}: {:?} after {} iters (xerr={xerr:.2e})",
            res.status,
            res.n_iter,
        );
        assert!(
            xerr < 1e-5,
            "HS6 (-1.2,1) exact glob={glob:?}: xerr={xerr:.2e}"
        );
    }
}

// ─────────────────────────────────────────────────────────────────
// Issue #416 fixture — extended Rosenbrock inside a ball.
//
//     min Σᵢ 100(xᵢ₊₁ − xᵢ²)² + (1 − xᵢ)²
//     s.t. ‖x‖² ≤ 10 (optional),  −5 ≤ x ≤ 5
//
// From the canonical `(−1.2, 1, −1.2, 1, …)` start, with
// `sqp_hessian = exact`, ∇²L turns indefinite a few iterations in. The
// step QP then hits §4.5 inertia control, and before the `model_step_cap`
// fix each of its "full" steps was a δ-sized crawl: the subproblem spent
// its entire 200-iteration budget making ZERO working-set changes and
// exited `MaxIter`, which the outer loop reported as `QpIterationLimit`
// after 4 iterations at f = 9.62 (against 3.99 from the interior-point
// path). The tell was that the smallest budget that converged was 250
// whether n was 10 or 40 — a fixed-count crawl, not active-set work.
// ─────────────────────────────────────────────────────────────────
struct RosenbrockBallNlp {
    n: usize,
    /// Include the `‖x‖² ≤ 10` row. The failure reproduces identically
    /// with and without it (issue #416: "constraints are not involved"),
    /// and the two shapes take different paths through the QP dispatcher
    /// — general-inequality vs. pure-box — so both are exercised.
    ball: bool,
}

impl SqpProblemSpec for RosenbrockBallNlp {
    fn n(&self) -> usize {
        self.n
    }
    fn m(&self) -> usize {
        usize::from(self.ball)
    }
    fn x_init(&self) -> Vec<Number> {
        (0..self.n)
            .map(|i| if i % 2 == 0 { -1.2 } else { 1.0 })
            .collect()
    }
    fn variable_bounds(&self) -> (Vec<Number>, Vec<Number>) {
        (vec![-5.0; self.n], vec![5.0; self.n])
    }
    fn constraint_bounds(&self) -> (Vec<Number>, Vec<Number>) {
        if self.ball {
            (vec![NLP_LOWER_BOUND_INF], vec![10.0])
        } else {
            (Vec::new(), Vec::new())
        }
    }
    fn eval_f(&mut self, x: &[Number]) -> Number {
        (0..self.n - 1)
            .map(|i| {
                let a = x[i + 1] - x[i] * x[i];
                let b = 1.0 - x[i];
                100.0 * a * a + b * b
            })
            .sum()
    }
    fn eval_grad_f(&mut self, x: &[Number]) -> Vec<Number> {
        let mut g = vec![0.0; self.n];
        for i in 0..self.n - 1 {
            let a = x[i + 1] - x[i] * x[i];
            g[i] += -400.0 * x[i] * a - 2.0 * (1.0 - x[i]);
            g[i + 1] += 200.0 * a;
        }
        g
    }
    fn eval_c(&mut self, x: &[Number]) -> Vec<Number> {
        if self.ball {
            vec![x.iter().map(|v| v * v).sum()]
        } else {
            Vec::new()
        }
    }
    fn eval_jac_c(&mut self, x: &[Number]) -> Triplet {
        if self.ball {
            Triplet {
                n_rows: 1,
                n_cols: self.n,
                irow: vec![1; self.n],
                jcol: (1..=self.n as Index).collect(),
                vals: x.iter().map(|v| 2.0 * v).collect(),
            }
        } else {
            Triplet {
                n_rows: 0,
                n_cols: self.n,
                irow: Vec::new(),
                jcol: Vec::new(),
                vals: Vec::new(),
            }
        }
    }
    fn eval_hess_lag(&mut self, x: &[Number], lambda_g: &[Number]) -> Triplet {
        let n = self.n;
        // ∇²f: tridiagonal. ∇²c = 2I when the ball row is present.
        let mut diag = vec![0.0; n];
        let mut sub = vec![0.0; n - 1];
        for i in 0..n - 1 {
            let a = x[i + 1] - x[i] * x[i];
            diag[i] += -400.0 * a + 800.0 * x[i] * x[i] + 2.0;
            diag[i + 1] += 200.0;
            sub[i] = -400.0 * x[i];
        }
        if self.ball {
            for d in diag.iter_mut() {
                *d += 2.0 * lambda_g[0];
            }
        }
        let mut irow: Vec<Index> = (1..=n as Index).collect();
        let mut jcol: Vec<Index> = (1..=n as Index).collect();
        let mut vals = diag;
        for (i, &s) in sub.iter().enumerate() {
            irow.push(i as Index + 2);
            jcol.push(i as Index + 1);
            vals.push(s);
        }
        Triplet {
            n_rows: n,
            n_cols: n,
            irow,
            jcol,
            vals,
        }
    }
}

/// The issue's own repro: `n = 10`, exact Hessian, **default** QP budget.
/// Pre-fix this exits `QpIterationLimit` after 4 outer iterations; the
/// documented workaround was `sqp_qp_max_iter = 250`, which is why the
/// budget is left at its default here — raising it would hide the bug.
/// Both globalizations and both problem shapes are checked, and `n = 20`
/// bounds-only pins the dimension-independence: a budget that genuinely
/// ran out would need more room as `n` grows, and this one did not.
#[test]
fn issue_416_indefinite_rosenbrock_converges_at_the_default_qp_budget() {
    for (n, ball) in [(10, true), (10, false), (20, false)] {
        for glob in [SqpGlobalization::Filter, SqpGlobalization::L1Elastic] {
            let qp_solver =
                ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()));
            let opts = SqpOptions {
                hessian: SqpHessianSource::Exact,
                globalization: glob,
                ..SqpOptions::default()
            };
            let mut alg = SqpAlgorithm::new(qp_solver, opts);
            let mut nlp = RosenbrockBallNlp { n, ball };
            let res = alg.optimize(&mut nlp).unwrap();

            assert_eq!(
                res.status,
                SqpStatus::Optimal,
                "n={n} ball={ball} glob={glob:?}: {:?} after {} iters (f={:.6}, \
                 stationarity={:.2e})",
                res.status,
                res.n_iter,
                res.obj,
                res.final_stationarity,
            );
            // The stall parked at f = 9.62 with a KKT error of 2.6; the
            // interior-point path reaches 3.9866 on the same problem and start.
            assert!(
                res.obj < 4.1,
                "n={n} ball={ball} glob={glob:?}: f={:.6} — the local minimum here is 3.9866",
                res.obj,
            );
            assert!(
                res.final_stationarity <= 1e-4,
                "n={n} ball={ball} glob={glob:?}: stationarity {:.2e}",
                res.final_stationarity,
            );
        }
    }
}

// ─────────────────────────────────────────────────────────────────
// Issue #423 fixture — a chain of coupled double wells.
//
//     min Σᵢ (xᵢ² − cᵢ)² + K Σᵢ (xᵢ₊₁ − xᵢ)²
//
// `m = 0`, every variable bound infinite: the configuration with
// **nothing that can ever block a ratio test**. Started at
// `x = 0.35·1`, where `12xᵢ² − 4cᵢ < 0` for every i, so the very
// first ∇²L is indefinite. The objective is a sum of quartic wells
// and is bounded below, so the NLP is not unbounded.
//
// #419 made an unblocked non-positive-curvature direction a
// recession certificate. Here every indefinite iterate produces one,
// the driver's re-verification correctly says "the NLP is not
// unbounded", and before #423 there was no third branch: the solve
// died at outer iteration 1 with `QpStepFailed`
// (`Search_Direction_Becomes_Too_Small`) at f = 26.03, ~950× the
// f = 0.027424 the interior-point path and the damped-BFGS SQP both
// reach from the same start.
// ─────────────────────────────────────────────────────────────────
struct DoubleWellChainNlp {
    n: usize,
}

impl DoubleWellChainNlp {
    /// Coupling stiffness K.
    const K: Number = 0.5;
    /// Well centres `cᵢ`, spread over `[0.6, 2.4]`.
    fn c(&self, i: usize) -> Number {
        0.6 + 1.8 * (i as Number) / ((self.n - 1) as Number)
    }
}

impl SqpProblemSpec for DoubleWellChainNlp {
    fn n(&self) -> usize {
        self.n
    }
    fn m(&self) -> usize {
        0
    }
    fn x_init(&self) -> Vec<Number> {
        vec![0.35; self.n]
    }
    fn variable_bounds(&self) -> (Vec<Number>, Vec<Number>) {
        (
            vec![NLP_LOWER_BOUND_INF; self.n],
            vec![NLP_UPPER_BOUND_INF; self.n],
        )
    }
    fn constraint_bounds(&self) -> (Vec<Number>, Vec<Number>) {
        (Vec::new(), Vec::new())
    }
    fn eval_f(&mut self, x: &[Number]) -> Number {
        let mut f = 0.0;
        for (i, &xi) in x.iter().enumerate() {
            let w = xi * xi - self.c(i);
            f += w * w;
        }
        for i in 0..self.n - 1 {
            let d = x[i + 1] - x[i];
            f += Self::K * d * d;
        }
        f
    }
    fn eval_grad_f(&mut self, x: &[Number]) -> Vec<Number> {
        let mut g: Vec<Number> = x
            .iter()
            .enumerate()
            .map(|(i, &xi)| 4.0 * xi * (xi * xi - self.c(i)))
            .collect();
        for i in 0..self.n - 1 {
            let d = 2.0 * Self::K * (x[i + 1] - x[i]);
            g[i] -= d;
            g[i + 1] += d;
        }
        g
    }
    fn eval_c(&mut self, _x: &[Number]) -> Vec<Number> {
        Vec::new()
    }
    fn eval_jac_c(&mut self, _x: &[Number]) -> Triplet {
        Triplet {
            n_rows: 0,
            n_cols: self.n,
            irow: Vec::new(),
            jcol: Vec::new(),
            vals: Vec::new(),
        }
    }
    fn eval_hess_lag(&mut self, x: &[Number], _lambda_g: &[Number]) -> Triplet {
        let n = self.n;
        let mut diag: Vec<Number> = x
            .iter()
            .enumerate()
            .map(|(i, &xi)| 12.0 * xi * xi - 4.0 * self.c(i))
            .collect();
        for d in diag.iter_mut().take(n - 1) {
            *d += 2.0 * Self::K;
        }
        for d in diag.iter_mut().skip(1) {
            *d += 2.0 * Self::K;
        }
        let mut irow: Vec<Index> = (1..=n as Index).collect();
        let mut jcol: Vec<Index> = (1..=n as Index).collect();
        let mut vals = diag;
        for i in 0..n - 1 {
            irow.push(i as Index + 2);
            jcol.push(i as Index + 1);
            vals.push(-2.0 * Self::K);
        }
        Triplet {
            n_rows: n,
            n_cols: n,
            irow,
            jcol,
            vals,
        }
    }
}

#[test]
fn issue_423_unconstrained_nonconvex_survives_an_unbounded_model() {
    // (n, local minimum reached from `0.35·1` — the value the
    // interior-point path and the pre-#419 SQP both return).
    for (n, f_opt) in [(12, 0.027424), (20, 0.016089)] {
        for hess in [SqpHessianSource::Exact, SqpHessianSource::DampedBfgs] {
            for glob in [SqpGlobalization::Filter, SqpGlobalization::L1Elastic] {
                let qp_solver = ParametricActiveSetSolver::new(Box::new(
                    pounce_feral::FeralSolverInterface::new(),
                ));
                let opts = SqpOptions {
                    hessian: hess,
                    globalization: glob,
                    ..SqpOptions::default()
                };
                let mut alg = SqpAlgorithm::new(qp_solver, opts);
                let mut nlp = DoubleWellChainNlp { n };
                let res = alg.optimize(&mut nlp).unwrap();

                assert_eq!(
                    res.status,
                    SqpStatus::Optimal,
                    "n={n} hess={hess:?} glob={glob:?}: {:?} after {} iters \
                     (f={:.6}, stationarity={:.2e})",
                    res.status,
                    res.n_iter,
                    res.obj,
                    res.final_stationarity,
                );
                // The regression parked at f = 26.03 for n = 12 — ~950x
                // the optimum — after a single outer iteration.
                assert!(
                    (res.obj - f_opt).abs() < 1e-5,
                    "n={n} hess={hess:?} glob={glob:?}: f={:.6}, expected {f_opt:.6}",
                    res.obj,
                );
                assert!(
                    res.final_stationarity <= 1e-4,
                    "n={n} hess={hess:?} glob={glob:?}: stationarity {:.2e}",
                    res.final_stationarity,
                );
            }
        }
    }
}

// ─────────────────────────────────────────────────────────────────
// Simplex projection with bounds — the fixture the warm-start
// benchmark (`benchmarks/warmstart/`) is built around, shrunk to
// n = 4:
//
//     min ½‖x − p‖²   s.t.  Σx = 1,  x ≥ 0,   p = (0.9, 0.4, −0.2, 0.1)
//
// Two components clamp at zero, so a cold QP has to *find* that
// active set, while a warm-started one is handed it.
// ─────────────────────────────────────────────────────────────────
struct SimplexProjNlp;

const SIMPLEX_P: [f64; 4] = [0.9, 0.4, -0.2, 0.1];

impl SqpProblemSpec for SimplexProjNlp {
    fn n(&self) -> usize {
        4
    }
    fn m(&self) -> usize {
        1
    }
    fn x_init(&self) -> Vec<f64> {
        vec![0.25; 4]
    }
    fn variable_bounds(&self) -> (Vec<f64>, Vec<f64>) {
        (vec![0.0; 4], vec![NLP_UPPER_BOUND_INF; 4])
    }
    fn constraint_bounds(&self) -> (Vec<f64>, Vec<f64>) {
        (vec![1.0], vec![1.0])
    }
    fn eval_f(&mut self, x: &[f64]) -> f64 {
        0.5 * x
            .iter()
            .zip(SIMPLEX_P.iter())
            .map(|(xi, pi)| (xi - pi) * (xi - pi))
            .sum::<f64>()
    }
    fn eval_grad_f(&mut self, x: &[f64]) -> Vec<f64> {
        x.iter()
            .zip(SIMPLEX_P.iter())
            .map(|(xi, pi)| xi - pi)
            .collect()
    }
    fn eval_c(&mut self, x: &[f64]) -> Vec<f64> {
        vec![x.iter().sum::<f64>()]
    }
    fn eval_jac_c(&mut self, _x: &[f64]) -> Triplet {
        Triplet {
            n_rows: 1,
            n_cols: 4,
            irow: vec![1; 4],
            jcol: vec![1, 2, 3, 4],
            vals: vec![1.0; 4],
        }
    }
    fn eval_hess_lag(&mut self, _x: &[f64], _lambda_g: &[f64]) -> Triplet {
        Triplet {
            n_rows: 4,
            n_cols: 4,
            irow: vec![1, 2, 3, 4],
            jcol: vec![1, 2, 3, 4],
            vals: vec![1.0; 4],
        }
    }
}

#[test]
fn sqp_reports_qp_working_set_changes_and_warm_start_removes_them() {
    // `n_qp_working_set_changes` is the measurement a working-set
    // warm start is judged on, and the only one that moves on a
    // QP-shaped NLP: the outer loop terminates in one iteration
    // either way, so an outer-iteration comparison shows nothing.
    // Cold must pay for finding the active set; warm-started at the
    // optimum must pay nothing.
    let mut nlp = SimplexProjNlp;

    let qp_solver_a =
        ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()));
    let mut alg_a = SqpAlgorithm::new(qp_solver_a, SqpOptions::default());
    let cold = alg_a.optimize(&mut nlp).unwrap();
    assert_eq!(cold.status, SqpStatus::Optimal);
    assert!(
        cold.n_qp_working_set_changes > 0,
        "a cold solve has to search for the active set, but reported \
         {} working-set changes over {} QP solves",
        cold.n_qp_working_set_changes,
        cold.n_qp_solves
    );

    let warm = SqpIterates {
        x: cold.x.clone(),
        lambda_g: cold.lambda_g.clone(),
        lambda_x: cold.lambda_x.clone(),
        working: Some(cold.working_set.clone().expect("cold solve produces a WS")),
    };
    let qp_solver_b =
        ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()));
    let mut alg_b = SqpAlgorithm::new(qp_solver_b, SqpOptions::default());
    let hot = alg_b
        .optimize_with_warm_start(&mut nlp, Some(warm))
        .unwrap();
    assert_eq!(hot.status, SqpStatus::Optimal);
    assert_eq!(
        hot.n_qp_working_set_changes, 0,
        "warm-started at the optimum with the right working set, no \
         active-set change should be needed"
    );
    assert!(hot.n_qp_working_set_changes < cold.n_qp_working_set_changes);
}

// ─────────────────────────────────────────────────────────────────
// gh#1054: `max_wall_time` / `max_cpu_time` reach the SQP arm.
// ─────────────────────────────────────────────────────────────────

fn sqp_with_deadline(deadline: pounce_common::timing::Deadline) -> SqpAlgorithm {
    let qp_solver =
        ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()));
    let opts = SqpOptions {
        max_iter: 100,
        deadline: Some(deadline),
        ..SqpOptions::default()
    };
    SqpAlgorithm::new(qp_solver, opts)
}

#[test]
fn issue_1054_spent_wall_budget_stops_the_sqp_before_its_first_qp() {
    let mut alg = sqp_with_deadline(pounce_common::timing::Deadline::new(0.0, 1e20));
    let res = alg.optimize(&mut NonlinearEqNlp).unwrap();
    assert_eq!(res.status, SqpStatus::WallTimeExceeded);
    assert_eq!(res.n_iter, 0);
    assert_eq!(
        res.n_qp_solves, 0,
        "the budget is checked before the step QP"
    );
}

#[test]
fn issue_1054_spent_cpu_budget_is_reported_as_cpu() {
    let mut alg = sqp_with_deadline(pounce_common::timing::Deadline::new(1e20, 0.0));
    let res = alg.optimize(&mut NonlinearEqNlp).unwrap();
    assert_eq!(res.status, SqpStatus::CpuTimeExceeded);
}

#[test]
fn issue_1054_unlimited_default_budget_changes_nothing() {
    // `1e20` is the registered default for both options and lies outside
    // `Duration`'s range: the conversion to a QP `time_limit` must clamp it,
    // not panic, and the solve must reach the same optimum as with no
    // deadline at all.
    let mut alg = sqp_with_deadline(pounce_common::timing::Deadline::new(1e20, 1e20));
    let res = alg.optimize(&mut NonlinearEqNlp).unwrap();
    assert_eq!(res.status, SqpStatus::Optimal);
    let scale = 2.0 / 13.0_f64.sqrt();
    assert!((res.x[0] - 3.0 * scale).abs() < 1e-6);
    assert!((res.x[1] - 2.0 * scale).abs() < 1e-6);
}

#[test]
fn issue_1054_deadline_remaining_picks_the_tighter_budget() {
    use crate::sqp::sqp_alg::deadline_remaining;
    use pounce_common::timing::{Deadline, DeadlineKind};
    let (left, kind) = deadline_remaining(&Deadline::new(0.0, 1e20));
    assert_eq!(
        (left, kind),
        (std::time::Duration::ZERO, DeadlineKind::Wall)
    );
    let (left, kind) = deadline_remaining(&Deadline::new(1e20, 0.0));
    assert_eq!((left, kind), (std::time::Duration::ZERO, DeadlineKind::Cpu));
    let (left, _) = deadline_remaining(&Deadline::new(1e20, 1e20));
    assert!(left.as_secs() > 1_000_000_000, "unlimited stays unlimited");
}

#[test]
fn issue_1054_crossover_declines_on_a_spent_budget_and_keeps_the_interior_point() {
    use crate::crossover::{CrossoverDecline, CrossoverOptions, CrossoverSeed};
    let sqp_opts = SqpOptions {
        deadline: Some(pounce_common::timing::Deadline::new(0.0, 1e20)),
        ..SqpOptions::default()
    };
    let seed = CrossoverSeed {
        x: vec![1.0, 1.0],
        lambda_g: vec![0.0],
        lambda_x: vec![0.0, 0.0],
    };
    let mut nlp = NonlinearEqNlp;
    let (report, accepted) = crate::crossover::run(
        &mut nlp,
        &seed,
        &CrossoverOptions {
            enabled: true,
            ..CrossoverOptions::default()
        },
        &sqp_opts,
        &QpOptions::sqp_subproblem(),
        || Box::new(pounce_feral::FeralSolverInterface::new()),
        |_| panic!("no full active-set run once the budget is gone"),
    );
    assert!(accepted.is_none());
    assert_eq!(report.declined, Some(CrossoverDecline::TimeLimit));
    assert_eq!(report.n_qp_solves, 0);
}

/// A KKT backend whose every factorization is a hard failure, so the step-3
/// QP cannot end `Optimal`.
struct AlwaysFatal;

impl pounce_linsol::SparseSymLinearSolverInterface for AlwaysFatal {
    fn initialize_structure(
        &mut self,
        _dim: Index,
        _nonzeros: Index,
        _ia: &[Index],
        _ja: &[Index],
    ) -> pounce_linsol::ESymSolverStatus {
        pounce_linsol::ESymSolverStatus::FatalError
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
    ) -> pounce_linsol::ESymSolverStatus {
        pounce_linsol::ESymSolverStatus::FatalError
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
    fn matrix_format(&self) -> pounce_linsol::EMatrixFormat {
        pounce_linsol::EMatrixFormat::TripletFormat
    }
}

/// gh#1061: `QpFailed` folds every non-optimal step-3 outcome together, so
/// the report carries the QP's own verdict and what it spent.
#[test]
fn issue_1061_crossover_reports_why_the_step3_qp_failed() {
    use crate::crossover::{CrossoverDecline, CrossoverOptions, CrossoverSeed};
    let seed = CrossoverSeed {
        x: vec![1.0, 1.0],
        lambda_g: vec![0.0],
        lambda_x: vec![0.0, 0.0],
    };
    let mut nlp = NonlinearEqNlp;
    let (report, accepted) = crate::crossover::run(
        &mut nlp,
        &seed,
        &CrossoverOptions {
            enabled: true,
            max_iter: 0,
            ..CrossoverOptions::default()
        },
        &SqpOptions::default(),
        &QpOptions::sqp_subproblem(),
        || Box::new(AlwaysFatal),
        |_| panic!("step 4 is disabled"),
    );
    assert!(accepted.is_none());
    assert_eq!(report.declined, Some(CrossoverDecline::QpFailed));
    let eqp = report.eqp.expect("the step-3 QP ran, so it is reported");
    assert!(
        matches!(eqp.outcome, Err(pounce_qp::QpError::LinearSolverFailure(_))),
        "the hard error must survive, not fold into QpFailed: {:?}",
        eqp.outcome
    );
}

/// The accepted path reports the step-3 QP too, so a slow crossover that
/// succeeded can still be attributed.
#[test]
fn issue_1061_an_accepted_crossover_reports_its_step3_qp() {
    use crate::crossover::{CrossoverOptions, CrossoverSeed};
    let mut nlp = NonlinearEqNlp;
    let solved = sqp_with_deadline(pounce_common::timing::Deadline::new(1e20, 1e20))
        .optimize(&mut nlp)
        .unwrap();
    assert_eq!(solved.status, SqpStatus::Optimal);
    let seed = CrossoverSeed {
        x: solved.x.clone(),
        lambda_g: solved.lambda_g.clone(),
        lambda_x: solved.lambda_x.clone(),
    };
    let (report, accepted) = crate::crossover::run(
        &mut nlp,
        &seed,
        &CrossoverOptions {
            enabled: true,
            ..CrossoverOptions::default()
        },
        &SqpOptions::default(),
        &QpOptions::sqp_subproblem(),
        || Box::new(pounce_feral::FeralSolverInterface::new()),
        |o| {
            Some(SqpAlgorithm::new(
                ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new())),
                o,
            ))
        },
    );
    assert!(accepted.is_some(), "{report:?}");
    let eqp = report.eqp.expect("the step-3 QP ran, so it is reported");
    assert_eq!(eqp.outcome, Ok(QpStatus::Optimal));
}

/// `min Σ ½(xᵢ − 1)² + ¼xᵢ⁴  s.t.  xᵢ ≥ 0` — quartic, with every bound
/// inactive at the solution (`x³ + x − 1 = 0`, `x ≈ 0.6823`). Seeded at the
/// bound with a positive multiplier, the step-2 estimate takes all three
/// bounds active, step 3's QP drops them, and its point (`x = 1`) misses the
/// stopping tolerances because the quadratic model is wrong there.
struct QuarticLowerBoundNlp;

impl SqpProblemSpec for QuarticLowerBoundNlp {
    fn n(&self) -> usize {
        3
    }
    fn m(&self) -> usize {
        0
    }
    fn x_init(&self) -> Vec<f64> {
        vec![0.0; 3]
    }
    fn variable_bounds(&self) -> (Vec<f64>, Vec<f64>) {
        (vec![0.0; 3], vec![NLP_UPPER_BOUND_INF; 3])
    }
    fn constraint_bounds(&self) -> (Vec<f64>, Vec<f64>) {
        (vec![], vec![])
    }
    fn eval_f(&mut self, x: &[f64]) -> f64 {
        x.iter()
            .map(|&v| 0.5 * (v - 1.0).powi(2) + 0.25 * v.powi(4))
            .sum()
    }
    fn eval_grad_f(&mut self, x: &[f64]) -> Vec<f64> {
        x.iter().map(|&v| v - 1.0 + v.powi(3)).collect()
    }
    fn eval_c(&mut self, _x: &[f64]) -> Vec<f64> {
        vec![]
    }
    fn eval_jac_c(&mut self, _x: &[f64]) -> Triplet {
        Triplet {
            n_rows: 0,
            n_cols: 3,
            irow: vec![],
            jcol: vec![],
            vals: vec![],
        }
    }
    fn eval_hess_lag(&mut self, x: &[f64], _lambda_g: &[f64]) -> Triplet {
        Triplet {
            n_rows: 3,
            n_cols: 3,
            irow: vec![1, 2, 3],
            jcol: vec![1, 2, 3],
            vals: x.iter().map(|&v| 1.0 + 3.0 * v * v).collect(),
        }
    }
}

/// gh#1206 B1: when step 3's QP solves but its point misses the stopping
/// tolerances, step 4 starts from step 3's optimal working set, not the
/// step-2 estimate. Step 4's first step QP is step 3's QP again (same point,
/// same multipliers), so seeding it with the estimate redid every pivot.
///
/// Here the estimate has all three bounds active and step 3's QP drops all
/// three. Seeded with the estimate, step 4's first QP drops them again;
/// seeded with step 3's set, it pivots nothing.
#[test]
fn issue_1206_step4_starts_from_the_step3_working_set() {
    use crate::crossover::{CrossoverOptions, CrossoverPhase, CrossoverSeed};
    let seed = CrossoverSeed {
        x: vec![0.0; 3],
        lambda_g: vec![],
        lambda_x: vec![1.0; 3],
    };
    let mut nlp = QuarticLowerBoundNlp;
    let (report, accepted) = crate::crossover::run(
        &mut nlp,
        &seed,
        &CrossoverOptions {
            enabled: true,
            ..CrossoverOptions::default()
        },
        &SqpOptions::default(),
        &QpOptions::sqp_subproblem(),
        || Box::new(pounce_feral::FeralSolverInterface::new()),
        |o| {
            Some(SqpAlgorithm::new(
                ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new())),
                o,
            ))
        },
    );
    assert_eq!(report.estimated_active, 3, "{report:?}");
    let eqp = report.eqp.as_ref().expect("step 3 ran");
    assert_eq!(eqp.outcome, Ok(QpStatus::Optimal));
    assert_eq!(eqp.working_set_changes, 3, "{eqp:?}");
    assert_eq!(report.phase, Some(CrossoverPhase::ActiveSet), "{report:?}");
    let res = accepted.expect("step 4 converges");
    let x_star = 0.682_327_803_828_019_3;
    assert!(
        res.x.iter().all(|&v| (v - x_star).abs() < 1e-6),
        "{:?}",
        res.x
    );
    assert_eq!(
        res.n_qp_working_set_changes, 0,
        "step 4 repeated step 3's pivots: it did not start from step 3's working set ({res:?})"
    );
}

/// `min ½(x₂ − 1)² + ¼x₂⁴  s.t.  2e6 x₁ − x₀ = 0,  x₁ − 4e-6 x₂ = 0`, on which
/// a replayed presolve plan and a fresh one differ at the same point. A fresh
/// one reaches row 0 first, finds its pivots too far apart and skips it, then
/// eliminates `x₁` by row 1: `x₀` and `x₂` survive. A replay of that plan
/// starts with row 1, after which row 0 is `8 x₂ − x₀ = 0` and qualifies:
/// only `x₂` survives. The quartic keeps step 3's point (`x₂ = 1`) from being
/// accepted, so step 4 runs.
struct PlanGrowsOnReplayNlp;

impl SqpProblemSpec for PlanGrowsOnReplayNlp {
    fn n(&self) -> usize {
        3
    }
    fn m(&self) -> usize {
        2
    }
    fn x_init(&self) -> Vec<f64> {
        vec![0.0; 3]
    }
    fn variable_bounds(&self) -> (Vec<f64>, Vec<f64>) {
        (vec![NLP_LOWER_BOUND_INF; 3], vec![NLP_UPPER_BOUND_INF; 3])
    }
    fn constraint_bounds(&self) -> (Vec<f64>, Vec<f64>) {
        (vec![0.0; 2], vec![0.0; 2])
    }
    fn eval_f(&mut self, x: &[f64]) -> f64 {
        0.5 * (x[2] - 1.0).powi(2) + 0.25 * x[2].powi(4)
    }
    fn eval_grad_f(&mut self, x: &[f64]) -> Vec<f64> {
        vec![0.0, 0.0, x[2] - 1.0 + x[2].powi(3)]
    }
    fn eval_c(&mut self, x: &[f64]) -> Vec<f64> {
        vec![2e6 * x[1] - x[0], x[1] - 4e-6 * x[2]]
    }
    fn eval_jac_c(&mut self, _x: &[f64]) -> Triplet {
        Triplet {
            n_rows: 2,
            n_cols: 3,
            irow: vec![1, 1, 2, 2],
            jcol: vec![1, 2, 2, 3],
            vals: vec![-1.0, 2e6, 1.0, -4e-6],
        }
    }
    fn eval_hess_lag(&mut self, x: &[f64], _lambda_g: &[f64]) -> Triplet {
        Triplet {
            n_rows: 3,
            n_cols: 3,
            irow: vec![3],
            jcol: vec![3],
            vals: vec![1.0 + 3.0 * x[2] * x[2]],
        }
    }
}

/// Step 4 replays the presolve plan of step 3's QP only if that QP's reduced
/// solve was kept, which is the SQP's own rule from one step QP to the next.
/// One that fell back to the unreduced QP leaves no plan, and step 4 plans
/// afresh.
#[test]
fn step4_replays_the_step3_plan_only_if_its_solve_was_kept() {
    use crate::crossover::{CrossoverOptions, CrossoverPhase, CrossoverSeed};
    use pounce_qp::{QpError, QpProblem, QpReduction, QpSolution, QpWarmStart, WorkingSet};

    /// POUNCE's solver, logging the survivors of every reduction it is given
    /// and, if asked, failing every solve of the first one.
    struct Logged {
        inner: ParametricActiveSetSolver,
        fail_first: bool,
        reduced: bool,
        survivors: Rc<RefCell<Vec<Vec<usize>>>>,
    }
    impl Logged {
        fn check(&self) -> Result<(), QpError> {
            if self.fail_first && self.reduced && self.survivors.borrow().len() == 1 {
                return Err(QpError::LinearSolverFailure("told to fail".into()));
            }
            Ok(())
        }
    }
    impl QpSolver for Logged {
        fn solve(
            &mut self,
            qp: &QpProblem,
            ws: Option<&QpWarmStart>,
            opts: &QpOptions,
        ) -> Result<QpSolution, QpError> {
            self.check()?;
            self.inner.solve(qp, ws, opts)
        }
        fn solve_parametric(
            &mut self,
            qp_prev: &QpProblem,
            sol_prev: &QpSolution,
            qp_new: &QpProblem,
            opts: &QpOptions,
        ) -> Result<QpSolution, QpError> {
            self.inner.solve_parametric(qp_prev, sol_prev, qp_new, opts)
        }
        fn solve_with_working_set(
            &mut self,
            qp: &QpProblem,
            working: &WorkingSet,
            opts: &QpOptions,
        ) -> Result<QpSolution, QpError> {
            self.check()?;
            self.inner.solve_with_working_set(qp, working, opts)
        }
        fn begin_presolved(&mut self, r: &QpReduction<'_>) -> bool {
            self.survivors.borrow_mut().push(r.survivors.to_vec());
            self.reduced = true;
            true
        }
        fn end_presolved(&mut self) {
            self.reduced = false;
        }
    }

    let feral =
        || ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()));
    for (fail_first, step4) in [(false, vec![2]), (true, vec![0, 2])] {
        let survivors = Rc::new(RefCell::new(Vec::new()));
        let solver: Box<dyn QpSolver> = Box::new(Logged {
            inner: feral(),
            fail_first,
            reduced: false,
            survivors: Rc::clone(&survivors),
        });
        let (report, accepted) = crate::crossover::run_with_qp_solver(
            &mut PlanGrowsOnReplayNlp,
            &CrossoverSeed {
                x: vec![0.0; 3],
                lambda_g: vec![0.0; 2],
                lambda_x: vec![0.0; 3],
            },
            &CrossoverOptions {
                enabled: true,
                ..CrossoverOptions::default()
            },
            &SqpOptions {
                qp_presolve: true,
                ..SqpOptions::default()
            },
            &QpOptions::sqp_subproblem(),
            || solver.into(),
            |o| Some(SqpAlgorithm::new(feral(), o)),
        );
        let eqp = report.eqp.as_ref().expect("step 3 ran");
        assert_eq!(eqp.outcome, Ok(QpStatus::Optimal), "{report:?}");
        assert_eq!(report.phase, Some(CrossoverPhase::ActiveSet), "{report:?}");
        let x2 = accepted.expect("step 4 converges").x[2];
        assert!((x2 - 0.682_327_803_828_019_3).abs() < 1e-6, "{x2}");
        assert_eq!(
            survivors.borrow()[..2],
            [vec![0, 2], step4],
            "step 3's and step 4's first reduction, fail_first = {fail_first}"
        );
    }
}

// ─────────────────────────────────────────────────────────────────
// gh#1206: stabilized SQP subproblem and adaptive proximal term.
// ─────────────────────────────────────────────────────────────────

/// `min Σ ½(xᵢ − 1)²  s.t.  x₀ + x₁ + x₂ + x₀² ≤ 0,  x ≤ 0` (and, with
/// `dup`, the same row twice). At the solution `x = 0` all three upper
/// bounds and the row are active: four (or five) constraint gradients in
/// three variables, so LICQ fails and the multipliers are not unique — the
/// degenerate active set of gh#1206 §1 in miniature.
struct LinkedBoundsNlp {
    dup: bool,
}

impl SqpProblemSpec for LinkedBoundsNlp {
    fn n(&self) -> usize {
        3
    }
    fn m(&self) -> usize {
        if self.dup { 2 } else { 1 }
    }
    fn x_init(&self) -> Vec<f64> {
        vec![-1.0, -0.5, -2.0]
    }
    fn variable_bounds(&self) -> (Vec<f64>, Vec<f64>) {
        (vec![NLP_LOWER_BOUND_INF; 3], vec![0.0; 3])
    }
    fn constraint_bounds(&self) -> (Vec<f64>, Vec<f64>) {
        let m = self.m();
        (vec![NLP_LOWER_BOUND_INF; m], vec![0.0; m])
    }
    fn eval_f(&mut self, x: &[f64]) -> f64 {
        x.iter().map(|&v| 0.5 * (v - 1.0).powi(2)).sum()
    }
    fn eval_grad_f(&mut self, x: &[f64]) -> Vec<f64> {
        x.iter().map(|&v| v - 1.0).collect()
    }
    fn eval_c(&mut self, x: &[f64]) -> Vec<f64> {
        let c = x[0] + x[1] + x[2] + x[0] * x[0];
        vec![c; self.m()]
    }
    fn eval_jac_c(&mut self, x: &[f64]) -> Triplet {
        let m = self.m();
        let mut t = Triplet {
            n_rows: m,
            n_cols: 3,
            irow: vec![],
            jcol: vec![],
            vals: vec![],
        };
        for i in 0..m {
            for (j, v) in [1.0 + 2.0 * x[0], 1.0, 1.0].into_iter().enumerate() {
                t.irow.push(i as Index + 1);
                t.jcol.push(j as Index + 1);
                t.vals.push(v);
            }
        }
        t
    }
    fn eval_hess_lag(&mut self, _x: &[f64], lambda_g: &[f64]) -> Triplet {
        let l: f64 = lambda_g.iter().sum();
        Triplet {
            n_rows: 3,
            n_cols: 3,
            irow: vec![1, 2, 3],
            jcol: vec![1, 2, 3],
            vals: vec![1.0 + 2.0 * l, 1.0, 1.0],
        }
    }
}

fn proximal_sqp(proximal: Number) -> SqpAlgorithm {
    SqpAlgorithm::new(
        ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new())),
        SqpOptions {
            proximal,
            ..SqpOptions::default()
        },
    )
}

/// The stabilized start satisfies every row and bound, and every active one
/// with equality, for an arbitrary working set — including one whose
/// active rows the linearization cannot meet together.
#[test]
fn stabilized_start_is_feasible_and_satisfies_the_working_set() {
    use pounce_qp::{BoundStatus, ConsStatus, WorkingSet};
    let mut nlp = LinkedBoundsNlp { dup: true };
    let x = vec![-0.3, -0.2, -0.1];
    let lam = vec![0.4, 0.6];
    let (xl, xu) = nlp.variable_bounds();
    let (bl, bu) = nlp.constraint_bounds();
    let data = SqpQpData::build(
        &x,
        &nlp.eval_grad_f(&x),
        &nlp.eval_c(&x),
        &bl,
        &bu,
        &xl,
        &xu,
        nlp.eval_jac_c(&x),
        nlp.eval_hess_lag(&x, &lam),
        HessianInertia::Psd,
    )
    .stabilize(1e-3, &lam);
    assert_eq!(data.stabilization(), Some(1e-3));
    let qp = data.as_qp();
    assert_eq!((qp.n, qp.m), (5, 2));
    let w = WorkingSet {
        bounds: vec![
            BoundStatus::AtUpper,
            BoundStatus::Inactive,
            BoundStatus::AtUpper,
        ],
        constraints: vec![ConsStatus::AtUpper, ConsStatus::Inactive],
    };
    let start = data.stabilized_start(&w, qp.bl, qp.bu).unwrap();
    let p = &start.x;
    assert_eq!(p.len(), 5);
    // Bounds on p, active ones exactly.
    for j in 0..3 {
        assert!(p[j] <= qp.xu[j] + 1e-15, "bound {j}: {p:?}");
    }
    assert_eq!(p[0], qp.xu[0]);
    assert_eq!(p[2], qp.xu[2]);
    // Rows `Jp − r`, the active one at its bound.
    let ax = |i: usize| -> Number {
        let (ai, aj, av) = (qp.a.irows(), qp.a.jcols(), qp.a.values());
        (0..av.len())
            .filter(|&k| (ai[k] - 1) as usize == i)
            .map(|k| av[k] * p[(aj[k] - 1) as usize])
            .sum()
    };
    assert!((ax(0) - qp.bu[0]).abs() < 1e-14, "{}", ax(0));
    assert!(ax(1) <= qp.bu[1] + 1e-14);
    assert_eq!(start.working.bounds.len(), 5);
    assert_eq!(start.working.constraints, w.constraints);
    // The QP accepts it and solves without a phase 1.
    let mut solver =
        ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()));
    let sol = solver
        .solve(&qp, Some(&start), &QpOptions::sqp_subproblem())
        .unwrap();
    assert_eq!(sol.status, QpStatus::Optimal);
    assert!(!sol.stats.used_phase1);
    // An unstabilized subproblem has no such start.
    let plain = SqpQpData::build(
        &x,
        &nlp.eval_grad_f(&x),
        &nlp.eval_c(&x),
        &bl,
        &bu,
        &xl,
        &xu,
        nlp.eval_jac_c(&x),
        nlp.eval_hess_lag(&x, &lam),
        HessianInertia::Psd,
    );
    assert!(plain.stabilized_start(&w, &bl, &bu).is_none());
}

/// Stabilized, the solution's multipliers satisfy `r = σ(λ − λ_k)`: the
/// QP's own residual columns carry exactly that, so the unlifted solution's
/// rows hold to `σ|λ − λ_k|`.
#[test]
fn stabilized_qp_residual_is_sigma_times_the_multiplier_change() {
    let mut nlp = LinkedBoundsNlp { dup: false };
    let x = vec![-0.3, -0.2, -0.1];
    let lam = vec![0.25];
    let (xl, xu) = nlp.variable_bounds();
    let (bl, bu) = nlp.constraint_bounds();
    let sigma = 1e-2;
    let data = SqpQpData::build(
        &x,
        &nlp.eval_grad_f(&x),
        &nlp.eval_c(&x),
        &bl,
        &bu,
        &xl,
        &xu,
        nlp.eval_jac_c(&x),
        nlp.eval_hess_lag(&x, &lam),
        HessianInertia::Psd,
    )
    .stabilize(sigma, &lam);
    let qp = data.as_qp();
    let start = data
        .stabilized_start(&pounce_qp::WorkingSet::cold(3, 1), qp.bl, qp.bu)
        .unwrap();
    let mut solver =
        ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()));
    let sol = solver
        .solve(&qp, Some(&start), &QpOptions::sqp_subproblem())
        .unwrap();
    assert_eq!(sol.status, QpStatus::Optimal);
    let r = sol.x[3];
    assert!(
        (r - sigma * (sol.lambda_g[0] - lam[0])).abs() < 1e-10,
        "r = {r}, σ(λ − λ_k) = {}",
        sigma * (sol.lambda_g[0] - lam[0])
    );
    // And the unlifted view drops `r`.
    let un = data.unlift_solution(sol);
    assert_eq!(un.x.len(), 3);
    assert_eq!(un.working.bounds.len(), 3);
}

/// Crossover step 3 on the LICQ-failing solution: stabilized, the QP solves
/// from the estimate with no rank test, and the point is accepted.
#[test]
fn stabilized_crossover_step3_needs_no_rank_test() {
    use crate::crossover::{CrossoverOptions, CrossoverSeed};
    // An interior-like point near the solution, with multipliers that
    // identify all four active constraints.
    let seed = CrossoverSeed {
        x: vec![-1e-7, -1e-7, -1e-7],
        lambda_g: vec![0.5],
        lambda_x: vec![-0.5, -0.5, -0.5],
    };
    let run = |sigma: Number| {
        let mut nlp = LinkedBoundsNlp { dup: true };
        crate::crossover::run(
            &mut nlp,
            &CrossoverSeed {
                lambda_g: vec![0.25, 0.25],
                ..seed.clone()
            },
            &CrossoverOptions {
                enabled: true,
                primal_tol: 1e-6,
                stabilization: sigma,
                ..CrossoverOptions::default()
            },
            &SqpOptions::default(),
            &QpOptions::sqp_subproblem(),
            || Box::new(pounce_feral::FeralSolverInterface::new()),
            |o| {
                Some(SqpAlgorithm::new(
                    ParametricActiveSetSolver::new(Box::new(
                        pounce_feral::FeralSolverInterface::new(),
                    )),
                    o,
                ))
            },
        )
    };
    let (report, accepted) = run(1e-4);
    assert_eq!(report.estimated_active, 5, "{report:?}");
    let eqp = report.eqp.as_ref().expect("step 3 ran");
    assert_eq!(eqp.outcome, Ok(QpStatus::Optimal), "{eqp:?}");
    assert_eq!(eqp.rank_guard_calls, 0, "{eqp:?}");
    let res = accepted.expect("accepted");
    assert!(res.x.iter().all(|v| v.abs() < 1e-8), "{:?}", res.x);
    // Unstabilized, the same QP has to rank-test the pinned set: five
    // constraint gradients in three variables are singular to pin. That rank
    // test is the call that ran past 2 400 s on gh#1206's model (B5).
    let (plain, _) = run(0.0);
    let plain_eqp = plain.eqp.as_ref().expect("step 3 ran");
    assert!(plain_eqp.rank_guard_calls >= 1, "{plain_eqp:?}");
}

/// `QuarticLowerBoundNlp` plus one inactive row `Σ xᵢ ≤ 10`, so a crossover
/// over it has a row to stabilize.
struct QuarticWithRowNlp;

impl SqpProblemSpec for QuarticWithRowNlp {
    fn n(&self) -> usize {
        3
    }
    fn m(&self) -> usize {
        1
    }
    fn x_init(&self) -> Vec<f64> {
        vec![0.0; 3]
    }
    fn variable_bounds(&self) -> (Vec<f64>, Vec<f64>) {
        QuarticLowerBoundNlp.variable_bounds()
    }
    fn constraint_bounds(&self) -> (Vec<f64>, Vec<f64>) {
        (vec![NLP_LOWER_BOUND_INF], vec![10.0])
    }
    fn eval_f(&mut self, x: &[f64]) -> f64 {
        QuarticLowerBoundNlp.eval_f(x)
    }
    fn eval_grad_f(&mut self, x: &[f64]) -> Vec<f64> {
        QuarticLowerBoundNlp.eval_grad_f(x)
    }
    fn eval_c(&mut self, x: &[f64]) -> Vec<f64> {
        vec![x.iter().sum()]
    }
    fn eval_jac_c(&mut self, _x: &[f64]) -> Triplet {
        Triplet {
            n_rows: 1,
            n_cols: 3,
            irow: vec![1, 1, 1],
            jcol: vec![1, 2, 3],
            vals: vec![1.0; 3],
        }
    }
    fn eval_hess_lag(&mut self, x: &[f64], _lambda_g: &[f64]) -> Triplet {
        QuarticLowerBoundNlp.eval_hess_lag(x, &[])
    }
}

/// gh#1206, the reporter's run of PR #1208: step 4 starts from step 3's
/// working set (B1), which after a stabilized step 3 only a stabilized QP
/// can pin, so step 4 is stabilized exactly when step 3 was, and its step
/// QPs carry the stall cap. Here step 3 is stabilized and misses the
/// tolerances (the quartic model is wrong at its point), step 4 runs with
/// both, and the attempt converges to `x³ + x − 1 = 0`.
#[test]
fn crossover_step4_is_stabilized_when_step3_was() {
    use crate::crossover::{CrossoverOptions, CrossoverPhase, CrossoverSeed};
    let run = |sigma: Number| {
        let seen = std::cell::Cell::new(None);
        let mut nlp = QuarticWithRowNlp;
        let (report, accepted) = crate::crossover::run(
            &mut nlp,
            &CrossoverSeed {
                x: vec![0.0; 3],
                lambda_g: vec![0.0],
                lambda_x: vec![1.0; 3],
            },
            &CrossoverOptions {
                enabled: true,
                stabilization: sigma,
                ..CrossoverOptions::default()
            },
            &SqpOptions::default(),
            &QpOptions::sqp_subproblem(),
            || Box::new(pounce_feral::FeralSolverInterface::new()),
            |o| {
                seen.set(Some((o.stabilization, o.step_qp_max_stall_iters)));
                Some(SqpAlgorithm::new(
                    ParametricActiveSetSolver::new(Box::new(
                        pounce_feral::FeralSolverInterface::new(),
                    )),
                    o,
                ))
            },
        );
        (report, accepted, seen.get())
    };
    let x_star = 0.682_327_803_828_019_3;
    let (report, accepted, seen) = run(1e-4);
    assert_eq!(report.phase, Some(CrossoverPhase::ActiveSet), "{report:?}");
    assert_eq!(seen, Some((1e-4, Some(200))), "step 4 must inherit both");
    let res = accepted.expect("step 4 converges stabilized");
    assert!(
        res.x.iter().all(|&v| (v - x_star).abs() < 1e-6),
        "{:?}",
        res.x
    );
    // Step 3 not stabilized: neither is step 4, but the stall cap still is.
    let (_, accepted, seen) = run(0.0);
    assert_eq!(seen, Some((0.0, Some(200))));
    assert!(accepted.is_some());
}

/// The step-4 stabilization reaches a standalone SQP only through the
/// internal option: on the LICQ-failing NLP the stabilized SQP solves it,
/// with the row single and duplicated.
#[test]
fn stabilized_sqp_solves_a_problem_without_licq() {
    for dup in [false, true] {
        let mut nlp = LinkedBoundsNlp { dup };
        let mut sqp = SqpAlgorithm::new(
            ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new())),
            SqpOptions {
                stabilization: 1e-1,
                ..SqpOptions::default()
            },
        );
        let res = sqp.optimize(&mut nlp).unwrap();
        assert_eq!(res.status, SqpStatus::Optimal, "dup={dup}: {res:?}");
        assert!(
            res.x.iter().all(|v| v.abs() < 1e-8),
            "dup={dup}: {:?}",
            res.x
        );
    }
}

/// gh#1206 P6 and the PR #1208 re-review: the step-3 QP gets the size-scaled
/// iteration budget, but a pass that stops improving ends after 200, the old
/// flat budget, so step 4 keeps the attempt's time. Explicit settings win.
#[test]
fn step3_qp_is_size_scaled_but_stops_when_it_stalls() {
    use crate::crossover::step3_iteration_limits;
    let d = QpOptions::default();
    assert_eq!(d.max_iter, 200, "the default this rule is written against");
    assert_eq!(
        step3_iteration_limits(&d, 90_797, 88_800),
        (200_000, Some(200))
    );
    assert_eq!(step3_iteration_limits(&d, 5, 4), (200, Some(200)));
    let explicit = QpOptions {
        max_iter: 2000,
        max_stall_iters: Some(50),
        ..QpOptions::default()
    };
    assert_eq!(
        step3_iteration_limits(&explicit, 90_797, 88_800),
        (2000, Some(50))
    );
}

/// `σ = min(σ_max, ρ)` for the stabilized step-3 QP, and none when it is
/// off or the residual is zero or non-finite; the proximal term's local
/// phase is `ρ ≤ sqp_local_phase_tol`.
#[test]
fn stabilization_sigma_and_the_proximal_local_phase() {
    use crate::crossover::stabilization_sigma;
    use crate::sqp::sqp_alg::in_local_phase;
    assert_eq!(stabilization_sigma(1e-4, 1e-6), Some(1e-6));
    assert_eq!(stabilization_sigma(1e-4, 5e-3), Some(1e-4));
    assert_eq!(stabilization_sigma(1e-4, 0.0), None);
    assert_eq!(stabilization_sigma(1e-4, f64::NAN), None);
    assert_eq!(stabilization_sigma(0.0, 1e-6), None);
    let tol = SqpOptions::default().local_phase_tol;
    assert_eq!(tol, 1e-2);
    assert!(in_local_phase(tol, 1e-3));
    assert!(in_local_phase(tol, 1e-2));
    assert!(!in_local_phase(tol, 2e-2));
    assert!(!in_local_phase(tol, f64::INFINITY));
}

#[test]
fn proximal_model_error_is_zero_for_an_exact_model_and_masks_bound_variables() {
    use crate::sqp::sqp_alg::{free_variable_mask, model_error};
    // B = [[2, 1], [1, 3]] stored lower-triangle; y = B s exactly.
    let b = Triplet {
        n_rows: 2,
        n_cols: 2,
        irow: vec![1, 2, 2],
        jcol: vec![1, 1, 2],
        vals: vec![2.0, 1.0, 3.0],
    };
    let s = [1.0, -2.0];
    let y = [0.0, -5.0];
    let me = model_error(&b, &s, &y, &[true, true]);
    assert_eq!(me.rel_all, 0.0);
    assert_eq!(me.e, 0.0);
    assert!((me.sbs_over_sy - 1.0).abs() < 1e-15);
    // Wrong on variable 0 only: Bs = (0, -5), y' = (4, -5).
    let y_bad = [4.0, -5.0];
    let me = model_error(&b, &s, &y_bad, &[true, true]);
    assert!((me.e - 4.0 / 5.0_f64.sqrt()).abs() < 1e-14, "{me:?}");
    // Variable 0 at a bound: masked out, the model is exact on the rest.
    let w = pounce_qp::WorkingSet {
        bounds: vec![
            pounce_qp::BoundStatus::AtLower,
            pounce_qp::BoundStatus::Inactive,
        ],
        constraints: vec![],
    };
    let free = free_variable_mask(Some(&w), 2);
    assert_eq!(free, vec![false, true]);
    let me = model_error(&b, &s, &y_bad, &free);
    assert_eq!(me.e, 0.0);
    assert!(me.rel_all > 0.0);
}

#[test]
fn proximal_term_follows_the_error_and_decays_by_four() {
    use crate::sqp::sqp_alg::next_proximal;
    assert_eq!(next_proximal(100.0, 0.5, 0.0), 0.5);
    // Capped.
    assert_eq!(next_proximal(1.0, 50.0, 0.0), 1.0);
    // Accurate model: decays by 4 per iteration, never jumps to 0.
    assert_eq!(next_proximal(100.0, 0.0, 8.0), 2.0);
    assert_eq!(next_proximal(100.0, 0.0, 2.0), 0.5);
    // A non-finite error keeps the term.
    assert_eq!(next_proximal(100.0, f64::NAN, 3.0), 3.0);
}

#[test]
fn proximal_add_diagonal_shifts_every_row_once() {
    use crate::sqp::sqp_alg::{add_diagonal, model_error};
    let b = Triplet {
        n_rows: 2,
        n_cols: 2,
        irow: vec![2],
        jcol: vec![1],
        vals: vec![1.0],
    };
    let shifted = add_diagonal(b.clone(), 0.5);
    // (B + ½I) s for s = e₀ is (0.5, 1).
    let me = model_error(&shifted, &[1.0, 0.0], &[0.5, 1.0], &[true, true]);
    assert_eq!(me.rel_all, 0.0);
    assert_eq!(add_diagonal(b.clone(), 0.0).vals, b.vals);
}

/// With an inexact Hessian the proximal term shortens the steps and still
/// converges; with an exact one it stays out of the way (same answer).
#[test]
fn proximal_sqp_converges_and_matches_the_plain_answer() {
    let mut plain = NonlinearEqNlp;
    let a = proximal_sqp(0.0).optimize(&mut plain).unwrap();
    let mut prox = NonlinearEqNlp;
    let b = proximal_sqp(1e2).optimize(&mut prox).unwrap();
    assert_eq!(a.status, SqpStatus::Optimal);
    assert_eq!(b.status, SqpStatus::Optimal);
    for (u, v) in a.x.iter().zip(b.x.iter()) {
        assert!((u - v).abs() < 1e-6, "{:?} vs {:?}", a.x, b.x);
    }
}

// ─────────────────────────────────────────────────────────────────
// gh#1054: L-BFGS in lifted low-rank form.
// ─────────────────────────────────────────────────────────────────

/// `min ½‖x − t‖² + ¼ Σ xᵢ⁴  s.t.  xᵢ − xᵢ₊₁ ≤ 0.5,  Σ xᵢ = n/2,  −1 ≤ xᵢ ≤ 0.8`
/// — sparse, bounded, with a dense-coupling equality and a chain of
/// inequalities, so both bounds and rows enter the working set.
struct ChainNlp {
    n: usize,
}

impl ChainNlp {
    fn target(i: usize) -> f64 {
        ((i * 7919) % 13) as f64 / 6.0 - 0.5
    }
}

impl SqpProblemSpec for ChainNlp {
    fn n(&self) -> usize {
        self.n
    }
    fn m(&self) -> usize {
        self.n
    }
    fn x_init(&self) -> Vec<f64> {
        vec![0.0; self.n]
    }
    fn variable_bounds(&self) -> (Vec<f64>, Vec<f64>) {
        (vec![-1.0; self.n], vec![0.8; self.n])
    }
    fn constraint_bounds(&self) -> (Vec<f64>, Vec<f64>) {
        // Row 0 is the equality; rows 1.. the chain.
        let mut bl = vec![NLP_LOWER_BOUND_INF; self.n];
        let mut bu = vec![0.5; self.n];
        bl[0] = self.n as f64 / 2.0 * 0.3;
        bu[0] = bl[0];
        (bl, bu)
    }
    fn eval_f(&mut self, x: &[f64]) -> f64 {
        x.iter()
            .enumerate()
            .map(|(i, &v)| 0.5 * (v - Self::target(i)).powi(2) + 0.25 * v.powi(4))
            .sum()
    }
    fn eval_grad_f(&mut self, x: &[f64]) -> Vec<f64> {
        x.iter()
            .enumerate()
            .map(|(i, &v)| v - Self::target(i) + v.powi(3))
            .collect()
    }
    fn eval_c(&mut self, x: &[f64]) -> Vec<f64> {
        let mut c = vec![x.iter().sum::<f64>()];
        c.extend((1..self.n).map(|i| x[i - 1] - x[i]));
        c
    }
    fn eval_jac_c(&mut self, _x: &[f64]) -> Triplet {
        let (mut irow, mut jcol, mut vals) = (Vec::new(), Vec::new(), Vec::new());
        for j in 0..self.n {
            irow.push(1);
            jcol.push(j as Index + 1);
            vals.push(1.0);
        }
        for i in 1..self.n {
            irow.extend([i as Index + 1, i as Index + 1]);
            jcol.extend([i as Index, i as Index + 1]);
            vals.extend([1.0, -1.0]);
        }
        Triplet {
            n_rows: self.n,
            n_cols: self.n,
            irow,
            jcol,
            vals,
        }
    }
    fn eval_hess_lag(&mut self, x: &[f64], _lambda_g: &[f64]) -> Triplet {
        Triplet {
            n_rows: self.n,
            n_cols: self.n,
            irow: (1..=self.n as Index).collect(),
            jcol: (1..=self.n as Index).collect(),
            vals: x.iter().map(|v| 1.0 + 3.0 * v * v).collect(),
        }
    }
}

fn solve_chain(n: usize, hessian: SqpHessianSource, dense_max_n: usize) -> crate::sqp::SqpResult {
    let qp_solver =
        ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()));
    let opts = SqpOptions {
        hessian,
        dense_hessian_max_n: dense_max_n,
        max_iter: 200,
        ..SqpOptions::default()
    };
    SqpAlgorithm::new(qp_solver, opts)
        .optimize(&mut ChainNlp { n })
        .unwrap()
}

#[test]
fn issue_1054_lifted_lbfgs_reaches_the_dense_lbfgs_answer() {
    // Same update, same pairs: the lifted QP computes the same step as the
    // dense one, so the two solves must land on the same point.
    let dense = solve_chain(40, SqpHessianSource::Lbfgs, usize::MAX);
    let lifted = solve_chain(40, SqpHessianSource::Lbfgs, 0);
    assert_eq!(dense.status, SqpStatus::Optimal, "dense: {dense:?}");
    assert_eq!(lifted.status, SqpStatus::Optimal, "lifted: {lifted:?}");
    let exact = solve_chain(40, SqpHessianSource::Exact, usize::MAX);
    assert_eq!(exact.status, SqpStatus::Optimal);
    for i in 0..40 {
        assert!(
            (lifted.x[i] - exact.x[i]).abs() < 1e-5,
            "x[{i}]: lifted {} vs exact {}",
            lifted.x[i],
            exact.x[i]
        );
        assert!((lifted.x[i] - dense.x[i]).abs() < 1e-5);
    }
    assert!((lifted.obj - exact.obj).abs() < 1e-8 * exact.obj.abs().max(1.0));
    // The working set comes back in the NLP's dimensions, lift stripped.
    let ws = lifted.working_set.expect("a QP was solved");
    assert_eq!((ws.bounds.len(), ws.constraints.len()), (40, 40));
}

#[test]
fn issue_1054_quasi_newton_auto_resolves_by_size() {
    use SqpHessianSource::*;
    assert_eq!(QuasiNewtonAuto.resolve(1000, 1000), DampedBfgs);
    assert_eq!(QuasiNewtonAuto.resolve(1001, 1000), Lbfgs);
    assert_eq!(
        DampedBfgs.resolve(1_000_000, 1000),
        DampedBfgs,
        "explicit choice stands"
    );
    assert_eq!(Exact.resolve(1_000_000, 1000), Exact);
}

/// `min Σ ½(xᵢ − tᵢ)² + ¼ xᵢ⁴  s.t.  Σ xᵢ = n/10,  −1 ≤ xᵢ ≤ 0.8`, where
/// only every 1000th target lies outside the box, started feasible: a few
/// dozen working-set changes at any `n`, so the cost measured is the QP's
/// size and not the length of a cold active-set walk.
struct FewActiveNlp {
    n: usize,
}

impl FewActiveNlp {
    fn target(i: usize) -> f64 {
        if i % 1000 == 7 {
            1.5
        } else {
            0.1 + 0.05 * ((i % 7) as f64 - 3.0)
        }
    }
}

impl SqpProblemSpec for FewActiveNlp {
    fn n(&self) -> usize {
        self.n
    }
    fn m(&self) -> usize {
        1
    }
    fn x_init(&self) -> Vec<f64> {
        vec![0.1; self.n]
    }
    fn variable_bounds(&self) -> (Vec<f64>, Vec<f64>) {
        (vec![-1.0; self.n], vec![0.8; self.n])
    }
    fn constraint_bounds(&self) -> (Vec<f64>, Vec<f64>) {
        let c = self.n as f64 / 10.0;
        (vec![c], vec![c])
    }
    fn eval_f(&mut self, x: &[f64]) -> f64 {
        x.iter()
            .enumerate()
            .map(|(i, &v)| 0.5 * (v - Self::target(i)).powi(2) + 0.25 * v.powi(4))
            .sum()
    }
    fn eval_grad_f(&mut self, x: &[f64]) -> Vec<f64> {
        x.iter()
            .enumerate()
            .map(|(i, &v)| v - Self::target(i) + v.powi(3))
            .collect()
    }
    fn eval_c(&mut self, x: &[f64]) -> Vec<f64> {
        vec![x.iter().sum()]
    }
    fn eval_jac_c(&mut self, _x: &[f64]) -> Triplet {
        Triplet {
            n_rows: 1,
            n_cols: self.n,
            irow: vec![1; self.n],
            jcol: (1..=self.n as Index).collect(),
            vals: vec![1.0; self.n],
        }
    }
    fn eval_hess_lag(&mut self, x: &[f64], _lambda_g: &[f64]) -> Triplet {
        Triplet {
            n_rows: self.n,
            n_cols: self.n,
            irow: (1..=self.n as Index).collect(),
            jcol: (1..=self.n as Index).collect(),
            vals: x.iter().map(|v| 1.0 + 3.0 * v * v).collect(),
        }
    }
}

#[test]
fn issue_1054_quasi_newton_at_twenty_thousand_variables() {
    // A dense BFGS matrix here is 2·10⁸ stored entries (1.6 GB as a
    // triplet's values alone) and every QP factorization dense — before
    // gh#1054 this is what `hessian_approximation=limited-memory` handed
    // the QP at any size. `QuasiNewtonAuto` must route to the lifted form by
    // itself, and the solve must then cost what a sparse QP costs.
    let n = 20_000;
    let qp_solver =
        ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()));
    let opts = SqpOptions {
        hessian: SqpHessianSource::QuasiNewtonAuto,
        max_iter: 200,
        ..SqpOptions::default()
    };
    let t = std::time::Instant::now();
    let res = SqpAlgorithm::new(qp_solver, opts)
        .optimize(&mut FewActiveNlp { n })
        .unwrap();
    assert_eq!(
        res.status,
        SqpStatus::Optimal,
        "{:?} after {} iters",
        res.status,
        res.n_iter
    );
    assert!(
        t.elapsed() < std::time::Duration::from_secs(120),
        "took {:?}",
        t.elapsed()
    );
    assert!((res.x.iter().sum::<f64>() - n as f64 / 10.0).abs() < 1e-6);
    // The out-of-box targets end on their upper bound.
    for i in (7..n).step_by(1000) {
        assert!((res.x[i] - 0.8).abs() < 1e-6, "x[{i}] = {}", res.x[i]);
    }
}

// ─────────────────────────────────────────────────────────────────
// gh#1061 sweep: an infeasible linearization is not an infeasible NLP.
//
// `min x  s.t.  x² = 4,  0 ≤ x ≤ 3`, started at `x = 0.25`. The only
// feasible point is `x = 2`. At the start the linearized row asks for
// `0.0625 + 0.5 d = 4`, i.e. `x + d = 8.125`, past the bound at 3: the step
// QP is infeasible, and is certified so. The SQP used to stop there with
// `InfeasibleSubproblem` — `Infeasible_Problem_Detected` to every frontend —
// which is what `deb7` (813 variables, feasible, 97.56) got under
// `algorithm=active-set-sqp`. The QP's elastic step goes to the bound,
// cutting the linearized violation from 3.94 to 2.56, and from `x = 3` the
// linearization is consistent.
// ─────────────────────────────────────────────────────────────────

struct InfeasibleLinearizationNlp;

impl SqpProblemSpec for InfeasibleLinearizationNlp {
    fn n(&self) -> usize {
        1
    }
    fn m(&self) -> usize {
        1
    }
    fn x_init(&self) -> Vec<f64> {
        vec![0.25]
    }
    fn variable_bounds(&self) -> (Vec<f64>, Vec<f64>) {
        (vec![0.0], vec![3.0])
    }
    fn constraint_bounds(&self) -> (Vec<f64>, Vec<f64>) {
        (vec![4.0], vec![4.0])
    }
    fn eval_f(&mut self, x: &[f64]) -> f64 {
        x[0]
    }
    fn eval_grad_f(&mut self, _x: &[f64]) -> Vec<f64> {
        vec![1.0]
    }
    fn eval_c(&mut self, x: &[f64]) -> Vec<f64> {
        vec![x[0] * x[0]]
    }
    fn eval_jac_c(&mut self, x: &[f64]) -> Triplet {
        Triplet {
            n_rows: 1,
            n_cols: 1,
            irow: vec![1],
            jcol: vec![1],
            vals: vec![2.0 * x[0]],
        }
    }
    fn eval_hess_lag(&mut self, _x: &[f64], lambda_g: &[f64]) -> Triplet {
        Triplet {
            n_rows: 1,
            n_cols: 1,
            irow: vec![1],
            jcol: vec![1],
            vals: vec![2.0 * lambda_g[0]],
        }
    }
}

#[test]
fn an_infeasible_step_qp_takes_its_elastic_step() {
    for glob in [SqpGlobalization::L1Elastic, SqpGlobalization::Filter] {
        let qp_solver =
            ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()));
        let opts = SqpOptions {
            globalization: glob,
            ..SqpOptions::default()
        };
        let mut alg = SqpAlgorithm::new(qp_solver, opts);
        let res = alg.optimize(&mut InfeasibleLinearizationNlp).unwrap();
        assert_eq!(
            res.status,
            SqpStatus::Optimal,
            "{glob:?}: status {:?} at x = {:?} after {} iterations",
            res.status,
            res.x,
            res.n_iter
        );
        assert!((res.x[0] - 2.0).abs() < 1e-6, "{glob:?}: x = {}", res.x[0]);
    }
}

// ─────────────────────────────────────────────────────────────────
// gh#1061: a large cold step QP is seeded by the convex interior point.
//
// The gate (`qp_ipm_cold_start_min_dim`, default 5000) keeps every model in
// this file on the old path, so these tests lower it to 0. On the reporter's
// first step QP (n = 14 952, 10 818 equalities, H = I) the seeded solve took
// 4.5 s with zero working-set changes, against a cold active-set start that
// had not finished after 30 minutes; that model is not small enough to live
// here, so these pin the contract on small ones instead.
// ─────────────────────────────────────────────────────────────────

/// A convex QP-shaped NLP: the interior point hands the active-set solve the
/// right working set, so the cold solve that `sqp_reports_qp_working_set_
/// changes_and_warm_start_removes_them` shows paying for its search pays
/// nothing, and lands on the same point.
#[test]
fn ipm_seeded_cold_step_qp_finds_the_working_set() {
    let solve = |gate: Option<usize>| {
        let qp_solver =
            ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()));
        let opts = SqpOptions {
            qp_ipm_cold_start_min_dim: gate,
            ..SqpOptions::default()
        };
        SqpAlgorithm::new(qp_solver, opts)
            .optimize(&mut SimplexProjNlp)
            .unwrap()
    };
    let cold = solve(None);
    let seeded = solve(Some(0));
    assert_eq!(seeded.status, SqpStatus::Optimal);
    assert!(cold.n_qp_working_set_changes > 0);
    assert_eq!(
        seeded.n_qp_working_set_changes, 0,
        "the interior point should have supplied the working set"
    );
    for (a, b) in seeded.x.iter().zip(&cold.x) {
        assert!(
            (a - b).abs() < 1e-8,
            "seeded {:?} vs cold {:?}",
            seeded.x,
            cold.x
        );
    }
}

/// gh#1219 §3.6: the interior-point seed factors with the backend the
/// builder was given, not a bare `FeralSolverInterface::new()`. The QP
/// subproblem solver takes one backend from the factory at build time; every
/// call after that is the seed's (its PSD certificate is skipped here because
/// `SimplexProjNlp`'s step QPs are marked PSD, so these are the interior
/// point's own factorizations).
#[test]
fn ipm_seed_uses_the_configured_backend() {
    use crate::alg_builder::{AlgorithmBuilder, AlgorithmChoice as AC};
    use pounce_linsol::SparseSymLinearSolverInterface;
    let calls = Rc::new(std::cell::Cell::new(0usize));
    let counted = Rc::clone(&calls);
    let factory: crate::alg_builder::LinearBackendFactory =
        Box::new(move |_choice| -> Box<dyn SparseSymLinearSolverInterface> {
            counted.set(counted.get() + 1);
            Box::new(pounce_feral::FeralSolverInterface::new())
        });
    let mut builder = AlgorithmBuilder::default();
    builder.algorithm = AC::ActiveSetSqp;
    builder.sqp.qp_ipm_cold_start_min_dim = Some(0);
    let mut alg = builder.build_sqp_with_backend(factory).expect("SQP");
    assert_eq!(calls.get(), 1, "the QP solver's own backend");
    let res = alg.optimize(&mut SimplexProjNlp).unwrap();
    assert_eq!(res.status, SqpStatus::Optimal);
    assert_eq!(
        res.n_qp_working_set_changes, 0,
        "the seed must still have supplied the working set"
    );
    assert!(
        calls.get() > 1,
        "the seed never asked the configured factory for a backend"
    );
}

/// gh#1483: a QP solver that says it handles cold starts gets its first step
/// QP cold, and POUNCE factors nothing for it. One that does not say so gets
/// the interior point's working set instead.
#[test]
fn a_qp_solver_that_handles_cold_starts_gets_no_ipm_seed() {
    use pounce_qp::{QpError, QpOptions, QpProblem, QpSolution, QpSolver, QpWarmStart, WorkingSet};
    use std::cell::Cell;

    /// POUNCE's solver under another answer to `handles_cold_start`, counting
    /// the cold solves it is asked for.
    struct Supplied {
        inner: ParametricActiveSetSolver,
        handles: bool,
        cold: Rc<Cell<usize>>,
    }
    impl QpSolver for Supplied {
        fn solve(
            &mut self,
            qp: &QpProblem,
            ws: Option<&QpWarmStart>,
            opts: &QpOptions,
        ) -> Result<QpSolution, QpError> {
            self.cold.set(self.cold.get() + usize::from(ws.is_none()));
            self.inner.solve(qp, ws, opts)
        }
        fn solve_parametric(
            &mut self,
            qp_prev: &QpProblem,
            sol_prev: &QpSolution,
            qp_new: &QpProblem,
            opts: &QpOptions,
        ) -> Result<QpSolution, QpError> {
            self.inner.solve_parametric(qp_prev, sol_prev, qp_new, opts)
        }
        fn solve_with_working_set(
            &mut self,
            qp: &QpProblem,
            working: &WorkingSet,
            opts: &QpOptions,
        ) -> Result<QpSolution, QpError> {
            self.inner.solve_with_working_set(qp, working, opts)
        }
        fn handles_cold_start(&self) -> bool {
            self.handles
        }
    }

    for handles in [true, false] {
        let cold = Rc::new(Cell::new(0));
        let seed_backends = Rc::new(Cell::new(0));
        let counted = Rc::clone(&seed_backends);
        let solver = Supplied {
            inner: ParametricActiveSetSolver::new(Box::new(
                pounce_feral::FeralSolverInterface::new(),
            )),
            handles,
            cold: Rc::clone(&cold),
        };
        let opts = SqpOptions {
            qp_ipm_cold_start_min_dim: Some(0),
            ..SqpOptions::default()
        };
        let res = SqpAlgorithm::with_qp_solver(Box::new(solver), opts)
            .with_seed_backend(Box::new(move || {
                counted.set(counted.get() + 1);
                Box::new(pounce_feral::FeralSolverInterface::new())
            }))
            .optimize(&mut SimplexProjNlp)
            .unwrap();
        assert_eq!(res.status, SqpStatus::Optimal);
        assert_eq!(cold.get() > 0, handles, "cold solves: {}", cold.get());
        assert_eq!(seed_backends.get() == 0, handles, "handles = {handles}");
        assert_eq!(res.n_qp_working_set_changes > 0, handles);
    }
}

/// A nonconvex NLP under the exact Hessian. Where the Hessian is not PSD the
/// certificate declines and the step QP is solved from cold exactly as
/// before, so the answer cannot change; where an iterate's Hessian happens to
/// be PSD, the seeded solve must reach the same local minimum.
#[test]
fn ipm_seeded_cold_step_qp_leaves_a_nonconvex_solve_alone() {
    for glob in [SqpGlobalization::Filter, SqpGlobalization::L1Elastic] {
        let solve = |gate: Option<usize>| {
            let qp_solver =
                ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()));
            let opts = SqpOptions {
                hessian: SqpHessianSource::Exact,
                globalization: glob,
                qp_ipm_cold_start_min_dim: gate,
                ..SqpOptions::default()
            };
            SqpAlgorithm::new(qp_solver, opts)
                .optimize(&mut DoubleWellChainNlp { n: 12 })
                .unwrap()
        };
        let cold = solve(None);
        let seeded = solve(Some(0));
        assert_eq!(seeded.status, cold.status, "{glob:?}");
        assert!(
            (seeded.obj - cold.obj).abs() < 1e-8,
            "{glob:?}: seeded f = {}, cold f = {}",
            seeded.obj,
            cold.obj
        );
    }
}

/// The other half of `an_infeasible_step_qp_takes_its_elastic_step`: on an
/// NLP that really is infeasible, elastic steps lead to a point where none
/// reduces the linearized violation, and the verdict stands. The CLI fixture
/// `infeasible_equalities` — `min x₀² + x₁²` with `x₀³ + x₁³` asked to be
/// both 1 and 2, started at `(10⁴, 10⁴)`. Taking elastic steps, its step QPs
/// reached a `γ = 1e6` elastic point whose next step stayed at
/// `‖p‖∞ = 1.9e-6` on every iteration, above `opt_tol`, and the refactor path,
/// which lacked the Schur path's null-iteration guard, ran its whole budget
/// on that no-op: the SQP ended `QpIterationLimit` where it had said
/// infeasible.
struct InfeasibleCubicsNlp;

impl SqpProblemSpec for InfeasibleCubicsNlp {
    fn n(&self) -> usize {
        2
    }
    fn m(&self) -> usize {
        2
    }
    fn x_init(&self) -> Vec<f64> {
        vec![1e4, 1e4]
    }
    fn variable_bounds(&self) -> (Vec<f64>, Vec<f64>) {
        (vec![NLP_LOWER_BOUND_INF; 2], vec![NLP_UPPER_BOUND_INF; 2])
    }
    fn constraint_bounds(&self) -> (Vec<f64>, Vec<f64>) {
        (vec![1.0, 2.0], vec![1.0, 2.0])
    }
    fn eval_f(&mut self, x: &[f64]) -> f64 {
        x[0] * x[0] + x[1] * x[1]
    }
    fn eval_grad_f(&mut self, x: &[f64]) -> Vec<f64> {
        vec![2.0 * x[0], 2.0 * x[1]]
    }
    fn eval_c(&mut self, x: &[f64]) -> Vec<f64> {
        let s = x[0].powi(3) + x[1].powi(3);
        vec![s, s]
    }
    fn eval_jac_c(&mut self, x: &[f64]) -> Triplet {
        let (a, b) = (3.0 * x[0] * x[0], 3.0 * x[1] * x[1]);
        Triplet {
            n_rows: 2,
            n_cols: 2,
            irow: vec![1, 1, 2, 2],
            jcol: vec![1, 2, 1, 2],
            vals: vec![a, b, a, b],
        }
    }
    fn eval_hess_lag(&mut self, x: &[f64], lambda_g: &[f64]) -> Triplet {
        let l = lambda_g[0] + lambda_g[1];
        Triplet {
            n_rows: 2,
            n_cols: 2,
            irow: vec![1, 2],
            jcol: vec![1, 2],
            vals: vec![2.0 + 6.0 * l * x[0], 2.0 + 6.0 * l * x[1]],
        }
    }
}

#[test]
fn an_infeasible_nlp_is_still_reported_infeasible() {
    let qp_solver =
        ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()));
    let opts = SqpOptions {
        hessian: SqpHessianSource::Exact,
        ..SqpOptions::default()
    };
    let res = SqpAlgorithm::new(qp_solver, opts)
        .optimize(&mut InfeasibleCubicsNlp)
        .unwrap();
    assert_eq!(
        res.status,
        SqpStatus::InfeasibleSubproblem,
        "status {:?} at x = {:?} after {} iterations",
        res.status,
        res.x,
        res.n_iter
    );
}

/// gh#1061: a warm start that pins feasibly but is far from its answer is
/// given a budget of `WARM_ITERS_PER_SEED_ITER` active-set iterations per
/// iteration the last interior-point seed took, and is seeded once it runs
/// over. On the reporter's model such warm step QPs took 68–350
/// working-set changes and up to 263 s each, where a seed takes ~20 s.
///
/// `min ½‖x‖² − cᵀx  s.t.  Σx ≤ 100,  0 ≤ x ≤ 1`, `0 < c < 1`, warm-started
/// with every lower bound active: `n` drops warm, none seeded.
#[test]
fn a_warm_step_qp_over_its_budget_is_seeded() {
    use crate::sqp::sqp_alg::{IpmSeed, solve_subproblem_qp};
    use pounce_qp::{BoundStatus, WorkingSet};
    let n = 20;
    let c: Vec<Number> = (0..n)
        .map(|i| 0.1 + 0.8 * i as Number / n as Number)
        .collect();
    let grad: Vec<Number> = c.iter().map(|v| -v).collect();
    let idx: Vec<Index> = (1..=n as Index).collect();
    let data = SqpQpData::build(
        &vec![0.0; n],
        &grad,
        &[0.0],
        &[NLP_LOWER_BOUND_INF],
        &[100.0],
        &vec![0.0; n],
        &vec![1.0; n],
        Triplet {
            n_rows: 1,
            n_cols: n,
            irow: vec![1; n],
            jcol: idx.clone(),
            vals: vec![1.0; n],
        },
        Triplet {
            n_rows: n,
            n_cols: n,
            irow: idx.clone(),
            jcol: idx,
            vals: vec![1.0; n],
        },
        HessianInertia::Indefinite,
    );
    let mut warm = WorkingSet::cold(n, 1);
    warm.bounds.fill(BoundStatus::AtLower);
    let opts = QpOptions {
        use_schur_updates: false,
        ..QpOptions::sqp_subproblem()
    };
    let solve = |last_seed: Option<usize>| {
        let mut solver: StepQpSolver =
            ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()))
                .into();
        let seed = IpmSeed::default();
        seed.last_iters.set(last_seed);
        let sol = solve_subproblem_qp(
            &mut solver,
            &data,
            data.as_qp(),
            Some(&warm),
            &opts,
            Some(&seed),
            "step QP",
        )
        .unwrap();
        assert_eq!(sol.status, QpStatus::Optimal);
        for (xi, ci) in sol.x.iter().zip(&c) {
            assert!((xi - ci).abs() < 1e-7, "{:?}", sol.x);
        }
        sol
    };
    // No seed yet, so no budget: the warm solve drops every bound.
    assert_eq!(solve(None).stats.n_working_set_changes, n as u32);
    // A one-iteration seed allows four iterations: two drops, then the seed,
    // whose working set is already right.
    assert_eq!(solve(Some(1)).stats.n_working_set_changes, 0);
}

/// gh#1219 §4.4: a step QP's `time_limit` is the whole subproblem's budget.
/// The seed's backend here takes longer to build than the budget, so the
/// seed spends all of it and declines; the cold solve it falls back to used
/// to be handed the full limit afresh (and, this QP being tiny, finish
/// `Optimal` well past the budget). It must get only what is left.
#[test]
fn a_step_qp_fallback_chain_shares_one_time_budget() {
    use crate::sqp::sqp_alg::{IpmSeed, solve_subproblem_qp};
    use pounce_linsol::SparseSymLinearSolverInterface;
    use std::time::{Duration, Instant};
    let n = 20;
    let grad: Vec<Number> = (0..n).map(|i| -0.1 - 0.04 * i as Number).collect();
    let idx: Vec<Index> = (1..=n as Index).collect();
    let data = SqpQpData::build(
        &vec![0.0; n],
        &grad,
        &[0.0],
        &[NLP_LOWER_BOUND_INF],
        &[100.0],
        &vec![0.0; n],
        &vec![1.0; n],
        Triplet {
            n_rows: 1,
            n_cols: n,
            irow: vec![1; n],
            jcol: idx.clone(),
            vals: vec![1.0; n],
        },
        Triplet {
            n_rows: n,
            n_cols: n,
            irow: idx.clone(),
            jcol: idx,
            vals: vec![1.0; n],
        },
        HessianInertia::Indefinite,
    );
    let budget = Duration::from_millis(150);
    let opts = QpOptions {
        time_limit: Some(budget),
        ..QpOptions::sqp_subproblem()
    };
    let mut solver: StepQpSolver =
        ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new())).into();
    let seed = IpmSeed::default();
    *seed.backend.borrow_mut() = Some(Box::new(|| -> Box<dyn SparseSymLinearSolverInterface> {
        std::thread::sleep(Duration::from_millis(250));
        Box::new(pounce_feral::FeralSolverInterface::new())
    }));
    let started = Instant::now();
    let sol = solve_subproblem_qp(
        &mut solver,
        &data,
        data.as_qp(),
        None,
        &opts,
        Some(&seed),
        "step QP",
    )
    .unwrap();
    assert_eq!(
        sol.status,
        QpStatus::TimeLimit,
        "the fallback was given a fresh budget after the seed spent it"
    );
    // The certificate's one factorization cannot be interrupted, so the
    // overrun is that, not a second budget on top.
    assert!(started.elapsed() < Duration::from_millis(1000));
}

/// gh#1219 §4.3: an interior-point seed that ends `OptimalInaccurate` is
/// still used as the active-set solve's starting working set, rather than
/// thrown away for a cold start.
///
/// `min ½‖x‖² − cᵀx  s.t.  0 ≤ x ≤ 1` with half of `c` above 1: the cold
/// active-set solve has to add every one of those upper bounds, one change
/// each, while a seed close to the optimum names them all. The seed is
/// stopped short of its `tol` by capping its iterations; the test scans caps
/// for one that ends `OptimalInaccurate`, and fails if none does (the fixture
/// would then no longer reach this branch).
#[test]
fn an_inaccurate_ipm_seed_still_seeds_the_step_qp() {
    use crate::sqp::sqp_alg::{IpmSeed, solve_subproblem_qp};
    let n = 20;
    let c: Vec<Number> = (0..n).map(|i| if i % 2 == 0 { 2.0 } else { 0.5 }).collect();
    let grad: Vec<Number> = c.iter().map(|v| -v).collect();
    let idx: Vec<Index> = (1..=n as Index).collect();
    let data = SqpQpData::build(
        &vec![0.0; n],
        &grad,
        &[],
        &[],
        &[],
        &vec![0.0; n],
        &vec![1.0; n],
        Triplet {
            n_rows: 0,
            n_cols: n,
            irow: vec![],
            jcol: vec![],
            vals: vec![],
        },
        Triplet {
            n_rows: n,
            n_cols: n,
            irow: idx.clone(),
            jcol: idx,
            vals: vec![1.0; n],
        },
        HessianInertia::Psd,
    );
    let opts = QpOptions::sqp_subproblem();
    let solve = |cap: Option<usize>| {
        let mut solver: StepQpSolver =
            ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()))
                .into();
        let seed = IpmSeed {
            max_iter: cap,
            ..IpmSeed::default()
        };
        let sol = solve_subproblem_qp(
            &mut solver,
            &data,
            data.as_qp(),
            None,
            &opts,
            Some(&seed),
            "step QP",
        )
        .unwrap();
        assert_eq!(sol.status, QpStatus::Optimal);
        for (xi, ci) in sol.x.iter().zip(&c) {
            assert!((xi - ci.min(1.0)).abs() < 1e-8, "{:?}", sol.x);
        }
        (sol.stats.n_working_set_changes, seed.last_status.get())
    };
    let (cold_changes, _) = {
        let mut solver =
            ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()));
        let sol = solver.solve(&data.as_qp(), None, &opts).unwrap();
        (sol.stats.n_working_set_changes, ())
    };
    assert!(cold_changes >= (n / 2) as u32, "cold: {cold_changes}");
    let (clean, status) = solve(None);
    assert_eq!(status, Some(pounce_convex::QpStatus::Optimal));
    assert!(clean < cold_changes);
    let inaccurate = (1..30)
        .map(|k| solve(Some(k)))
        .find(|(_, s)| *s == Some(pounce_convex::QpStatus::OptimalInaccurate))
        .expect("no iteration cap left the seed OptimalInaccurate");
    assert!(
        inaccurate.0 < cold_changes,
        "an inaccurate seed was discarded: {} changes, as many as cold ({cold_changes})",
        inaccurate.0
    );
}

/// gh#1091: the lifted L-BFGS subproblem reaches the warm Schur rule as
/// `Indefinite` and so leaves updates off at size, as an exact Hessian's
/// does, while a dense PSD one keeps them. Built through `build_low_rank`,
/// the constructor the SQP loop uses, and judged by the driver's own
/// `warm_qp_opts`, so the test fails if either stops carrying the hint the QP
/// solver branches on (#1089 read the Hessian source instead, and kept
/// updates on for the lift).
#[test]
fn issue_1091_a_lifted_lbfgs_warm_step_qp_leaves_schur_updates_off() {
    use crate::sqp::lbfgs::LowRankHessian;
    let (n, m) = (3, 1);
    let x = vec![0.0; n];
    let grad_f = vec![1.0, -1.0, 0.5];
    let c_vals = vec![0.0];
    let (bl_c, bu_c) = (vec![0.0], vec![0.0]);
    let (xl, xu) = (vec![-1.0; n], vec![1.0; n]);
    let jac = || Triplet {
        n_rows: m,
        n_cols: n,
        irow: vec![1, 1, 1],
        jcol: vec![1, 2, 3],
        vals: vec![1.0, 1.0, 1.0],
    };
    // σI + aaᵀ − bbᵀ with σ large enough that B stays PD: the lift is
    // indefinite while the matrix it represents is not.
    let b = LowRankHessian {
        sigma: 2.0,
        vecs: vec![vec![1.0, 0.0, 0.5], vec![0.0, 0.5, 0.0]],
        signs: vec![1.0, -1.0],
    };
    let lifted = SqpQpData::build_low_rank(&x, &grad_f, &c_vals, &bl_c, &bu_c, &xl, &xu, jac(), &b);
    assert_eq!(lifted.hessian_inertia, HessianInertia::Indefinite);
    let dense = SqpQpData::build(
        &x,
        &grad_f,
        &c_vals,
        &bl_c,
        &bu_c,
        &xl,
        &xu,
        jac(),
        Triplet {
            n_rows: n,
            n_cols: n,
            irow: vec![1, 2, 3],
            jcol: vec![1, 2, 3],
            vals: vec![2.0; 3],
        },
        HessianInertia::Psd,
    );

    let qp_solver =
        ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()));
    let alg = SqpAlgorithm::new(
        qp_solver,
        SqpOptions {
            hessian: SqpHessianSource::Lbfgs,
            ..SqpOptions::default()
        },
    );
    let on = QpOptions {
        use_schur_updates: true,
        ..QpOptions::sqp_subproblem()
    };
    let dim = crate::sqp::options::DEFAULT_QP_SCHUR_INDEFINITE_MAX_DIM;
    let warm = alg.warm_qp_opts(&on, dim, lifted.hessian_inertia);
    assert!(
        warm.is_some_and(|o| !o.use_schur_updates),
        "a warm lifted step QP at size refactors"
    );
    assert!(
        alg.warm_qp_opts(&on, dim, dense.hessian_inertia).is_none(),
        "a warm PSD step QP keeps its updates"
    );
    assert!(
        alg.warm_qp_opts(&on, dim - 1, lifted.hessian_inertia)
            .is_none(),
        "below the ceiling the size rule stands"
    );
}

// ─────────────────────────────────────────────────────────────────
// gh#1095: the step-3 QP is hinted by the matrix it holds.
// ─────────────────────────────────────────────────────────────────

/// `min −(x + 1.5)²  s.t.  −1 ≤ x ≤ 2`: concave, with its maximum just
/// outside the box, so `f` falls across the whole box and the minimizer is
/// the upper bound. The exact Hessian is `−2`. With `zero_hessian` the model
/// supplies none, as the Python frontend does under `limited-memory`.
///
/// Started on the lower bound with that bound in the working set, the step
/// QP finds its multiplier negative and drops it. The drop opens a
/// one-dimensional null space carrying the negative curvature: inertia
/// control (a refactor) follows it to the upper bound, while a rank-2 Schur
/// update skips inertia control and takes the Newton step to the stationary
/// maximum, which points back out through the bound it just dropped.
struct ConcaveBoxNlp {
    zero_hessian: bool,
}

impl SqpProblemSpec for ConcaveBoxNlp {
    fn n(&self) -> usize {
        1
    }
    fn m(&self) -> usize {
        0
    }
    fn x_init(&self) -> Vec<f64> {
        vec![-1.0]
    }
    fn variable_bounds(&self) -> (Vec<f64>, Vec<f64>) {
        (vec![-1.0], vec![2.0])
    }
    fn constraint_bounds(&self) -> (Vec<f64>, Vec<f64>) {
        (Vec::new(), Vec::new())
    }
    fn eval_f(&mut self, x: &[f64]) -> f64 {
        -(x[0] + 1.5).powi(2)
    }
    fn eval_grad_f(&mut self, x: &[f64]) -> Vec<f64> {
        vec![-2.0 * (x[0] + 1.5)]
    }
    fn eval_c(&mut self, _x: &[f64]) -> Vec<f64> {
        Vec::new()
    }
    fn eval_jac_c(&mut self, _x: &[f64]) -> Triplet {
        Triplet {
            n_rows: 0,
            n_cols: 1,
            irow: Vec::new(),
            jcol: Vec::new(),
            vals: Vec::new(),
        }
    }
    fn eval_hess_lag(&mut self, _x: &[f64], _lambda_g: &[f64]) -> Triplet {
        let (irow, jcol, vals) = if self.zero_hessian {
            (Vec::new(), Vec::new(), Vec::new())
        } else {
            (vec![1], vec![1], vec![-2.0])
        };
        Triplet {
            n_rows: 1,
            n_cols: 1,
            irow,
            jcol,
            vals,
        }
    }
}

/// Crossover's step-3 QP on [`ConcaveBoxNlp`], seeded on the lower bound with
/// a lower-bound multiplier that puts the bound in the estimated working set.
/// Schur updates are on from size 0, so a drop reaches the branch that reads
/// the hint, unless `exact_max` brings the warm Schur-off rule down to this
/// size (`SqpOptions::qp_schur_indefinite_max_dim`).
fn crossover_step3_on_concave_box(
    hessian: SqpHessianSource,
    zero_hessian: bool,
    exact_max: Option<usize>,
) -> crate::crossover::EqpReport {
    use crate::crossover::{CrossoverOptions, CrossoverSeed};
    let seed = CrossoverSeed {
        x: vec![-1.0],
        lambda_g: Vec::new(),
        lambda_x: vec![1.0],
    };
    let (report, _) = crate::crossover::run(
        &mut ConcaveBoxNlp { zero_hessian },
        &seed,
        &CrossoverOptions {
            enabled: true,
            max_iter: 0,
            ..CrossoverOptions::default()
        },
        &SqpOptions {
            hessian,
            qp_schur_min_dim: Some(0),
            qp_schur_indefinite_max_dim: exact_max,
            ..SqpOptions::default()
        },
        &QpOptions::sqp_subproblem(),
        || Box::new(pounce_feral::FeralSolverInterface::new()),
        |_| None,
    );
    report.eqp.expect("the step-3 QP ran, so it is reported")
}

/// gh#1095: under a quasi-Newton source the step-3 QP still holds the exact
/// Hessian, and was hinted `Psd`, so its drop took the rank-2 update without
/// inertia control. The Newton step then pointed back out through the dropped
/// bound and the QP cycled, dropping and re-adding it, until `MaxIter`
/// (measured: 12 working-set changes, all Schur updates), and crossover
/// declined. The exact source, hinted `Indefinite` all along, is the control:
/// it refactors on the drop, adds the upper bound by update, and is optimal.
/// Every source must now take that same path.
#[test]
fn issue_1095_crossover_step3_runs_inertia_control_under_every_source() {
    let control = crossover_step3_on_concave_box(SqpHessianSource::Exact, false, None);
    assert_eq!(control.outcome, Ok(QpStatus::Optimal), "{control:?}");
    let path =
        |e: &crate::crossover::EqpReport| (e.working_set_changes, e.refactors, e.schur_updates);
    assert_eq!(
        path(&control),
        (2, 2, 1),
        "the control's path moved: {control:?}"
    );
    for hessian in [
        SqpHessianSource::DampedBfgs,
        SqpHessianSource::Lbfgs,
        SqpHessianSource::QuasiNewtonAuto,
    ] {
        let eqp = crossover_step3_on_concave_box(hessian, false, None);
        assert_eq!(eqp.outcome, Ok(QpStatus::Optimal), "{hessian:?}: {eqp:?}");
        assert_eq!(path(&eqp), path(&control), "{hessian:?}: {eqp:?}");
    }
}

/// A model that supplies no Hessian gives the step-3 QP an all-zero one, which
/// is PSD and stays hinted so: its drop keeps the rank-2 update, and it still
/// reaches the upper bound.
#[test]
fn issue_1095_a_missing_hessian_is_hinted_psd() {
    for hessian in [SqpHessianSource::Exact, SqpHessianSource::QuasiNewtonAuto] {
        let eqp = crossover_step3_on_concave_box(hessian, true, None);
        assert_eq!(eqp.outcome, Ok(QpStatus::Optimal), "{hessian:?}: {eqp:?}");
        assert_eq!(
            (eqp.working_set_changes, eqp.schur_updates),
            (2, 2),
            "{hessian:?}: both changes, the drop included, take the update: {eqp:?}"
        );
    }
}

/// The warm Schur-off rule (gh#1083) reads the step-3 QP's hint, so under a
/// quasi-Newton source an exact, indefinite step-3 QP at that size goes to the
/// refactor path as it does under the exact source. While the hint followed
/// the source it read `Psd` there, and updates stayed on. An all-zero Hessian
/// is `Psd` and keeps them.
#[test]
fn issue_1095_the_warm_schur_rule_reads_the_step3_hint() {
    for hessian in [SqpHessianSource::Exact, SqpHessianSource::QuasiNewtonAuto] {
        let eqp = crossover_step3_on_concave_box(hessian, false, Some(1));
        assert_eq!(eqp.outcome, Ok(QpStatus::Optimal), "{hessian:?}: {eqp:?}");
        assert_eq!(eqp.schur_updates, 0, "{hessian:?}: {eqp:?}");
        let zero = crossover_step3_on_concave_box(hessian, true, Some(1));
        assert_eq!(zero.outcome, Ok(QpStatus::Optimal), "{hessian:?}: {zero:?}");
        assert!(zero.schur_updates > 0, "{hessian:?}: {zero:?}");
    }
}

// ─────────────────────────────────────────────────────────────────
// gh#1173: exact-Hessian SQP from a negative-curvature start. Three tiny
// smooth models, bounded below, each started where `∇²L` is indefinite:
//
//   A: min sin(3x) + ½x²                      x0 = 0.05
//   B: min sin(3x)  s.t.  x² ≤ 4              x0 = 0.1
//   C: min sin(3x₀)+sin(3x₁)+exp(0.3x₀x₁)+½‖x‖²   x0 = (0.1, 0.1)
//
// Under the filter, A's first step took `f` from 0.15 to 9.48 and the run
// ended `MaxIter` at f = 1403: a feasible iterate had `θ = 0`, and
// "`θ_t ≤ (1 − γ)·θ_curr`" then held for every trial, so nothing guarded the
// objective. C took the same kind of step to f ≈ 8e19, where `‖∇²L‖ ~ 1e20`
// outran the inertia ladder and the hard QP error surfaced as
// `Internal_Error` with no `x`. B's step QP is unbounded below along a ray
// the NLP refutes, and the proximal re-solve of a QP with rows has nothing
// to converge to: it ran to its cap and the SQP stopped at its
// non-stationary start (`|f'| = 2.87`), under both globalizations.
// ─────────────────────────────────────────────────────────────────
#[derive(Clone, Copy, Debug)]
enum Issue1173 {
    A,
    B,
    C,
}

impl SqpProblemSpec for Issue1173 {
    fn n(&self) -> usize {
        match self {
            Issue1173::C => 2,
            _ => 1,
        }
    }
    fn m(&self) -> usize {
        usize::from(matches!(self, Issue1173::B))
    }
    fn x_init(&self) -> Vec<Number> {
        match self {
            Issue1173::A => vec![0.05],
            Issue1173::B => vec![0.1],
            Issue1173::C => vec![0.1, 0.1],
        }
    }
    fn variable_bounds(&self) -> (Vec<Number>, Vec<Number>) {
        let n = self.n();
        (vec![NLP_LOWER_BOUND_INF; n], vec![NLP_UPPER_BOUND_INF; n])
    }
    fn constraint_bounds(&self) -> (Vec<Number>, Vec<Number>) {
        match self {
            Issue1173::B => (vec![NLP_LOWER_BOUND_INF], vec![4.0]),
            _ => (Vec::new(), Vec::new()),
        }
    }
    fn eval_f(&mut self, x: &[Number]) -> Number {
        match self {
            Issue1173::A => (3.0 * x[0]).sin() + 0.5 * x[0] * x[0],
            Issue1173::B => (3.0 * x[0]).sin(),
            Issue1173::C => {
                (3.0 * x[0]).sin()
                    + (3.0 * x[1]).sin()
                    + (0.3 * x[0] * x[1]).exp()
                    + 0.5 * (x[0] * x[0] + x[1] * x[1])
            }
        }
    }
    fn eval_grad_f(&mut self, x: &[Number]) -> Vec<Number> {
        match self {
            Issue1173::A => vec![3.0 * (3.0 * x[0]).cos() + x[0]],
            Issue1173::B => vec![3.0 * (3.0 * x[0]).cos()],
            Issue1173::C => {
                let e = (0.3 * x[0] * x[1]).exp();
                vec![
                    3.0 * (3.0 * x[0]).cos() + 0.3 * x[1] * e + x[0],
                    3.0 * (3.0 * x[1]).cos() + 0.3 * x[0] * e + x[1],
                ]
            }
        }
    }
    fn eval_c(&mut self, x: &[Number]) -> Vec<Number> {
        match self {
            Issue1173::B => vec![x[0] * x[0]],
            _ => Vec::new(),
        }
    }
    fn eval_jac_c(&mut self, x: &[Number]) -> Triplet {
        match self {
            Issue1173::B => Triplet {
                n_rows: 1,
                n_cols: 1,
                irow: vec![1],
                jcol: vec![1],
                vals: vec![2.0 * x[0]],
            },
            _ => Triplet {
                n_rows: 0,
                n_cols: self.n(),
                irow: Vec::new(),
                jcol: Vec::new(),
                vals: Vec::new(),
            },
        }
    }
    fn eval_hess_lag(&mut self, x: &[Number], lambda_g: &[Number]) -> Triplet {
        let (irow, jcol, vals) = match self {
            Issue1173::A => (vec![1], vec![1], vec![-9.0 * (3.0 * x[0]).sin() + 1.0]),
            Issue1173::B => (
                vec![1],
                vec![1],
                vec![-9.0 * (3.0 * x[0]).sin() + 2.0 * lambda_g[0]],
            ),
            Issue1173::C => {
                let e = (0.3 * x[0] * x[1]).exp();
                (
                    vec![1, 2, 2],
                    vec![1, 1, 2],
                    vec![
                        -9.0 * (3.0 * x[0]).sin() + 0.09 * x[1] * x[1] * e + 1.0,
                        0.3 * e + 0.09 * x[0] * x[1] * e,
                        -9.0 * (3.0 * x[1]).sin() + 0.09 * x[0] * x[0] * e + 1.0,
                    ],
                )
            }
        };
        let n = self.n();
        Triplet {
            n_rows: n,
            n_cols: n,
            irow,
            jcol,
            vals,
        }
    }
}

fn issue_1173_solve(
    case: Issue1173,
    glob: SqpGlobalization,
    max_iter: Option<u32>,
) -> crate::sqp::result::SqpResult {
    let qp_solver =
        ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()));
    let mut opts = SqpOptions {
        hessian: SqpHessianSource::Exact,
        globalization: glob,
        ..SqpOptions::default()
    };
    if let Some(k) = max_iter {
        opts.max_iter = k;
    }
    let mut nlp = case;
    SqpAlgorithm::new(qp_solver, opts)
        .optimize(&mut nlp)
        .unwrap_or_else(|e| panic!("{case:?} {glob:?}: hard error {e:?}"))
}

/// Every case reaches the known local minimizer (scipy BFGS and the
/// interior-point arm agree on each) under both globalizations.
#[test]
fn issue_1173_negative_curvature_start_reaches_the_minimizer() {
    let expected: [(Issue1173, &[Number], Number); 3] = [
        (Issue1173::A, &[-0.471_043_17], -0.876_655_48),
        (Issue1173::B, &[-std::f64::consts::FRAC_PI_6], -1.0),
        (Issue1173::C, &[-0.456_257_67, -0.456_257_67], -0.686_711_50),
    ];
    for (case, x_star, f_star) in expected {
        for glob in [SqpGlobalization::Filter, SqpGlobalization::L1Elastic] {
            let res = issue_1173_solve(case, glob, None);
            assert_eq!(
                res.status,
                SqpStatus::Optimal,
                "{case:?} {glob:?}: {:?} after {} iters at x={:?}, f={}",
                res.status,
                res.n_iter,
                res.x,
                res.obj
            );
            assert!(
                (res.obj - f_star).abs() < 1e-6,
                "{case:?} {glob:?}: f={}, expected {f_star}",
                res.obj
            );
            for (xi, xs) in res.x.iter().zip(x_star) {
                assert!(
                    (xi - xs).abs() < 1e-5,
                    "{case:?} {glob:?}: x={:?}, expected {x_star:?}",
                    res.x
                );
            }
        }
    }
}

/// The filter must not take an uphill step from a feasible iterate. On the
/// unconstrained A and C, `f` is non-increasing along the whole trajectory,
/// checked by capping the outer iterations at each length in turn (the
/// issue's own table: `sqp_max_iter = 1` gave f = 9.48 from f₀ = 0.15).
#[test]
fn issue_1173_filter_never_steps_uphill_on_an_unconstrained_model() {
    for case in [Issue1173::A, Issue1173::C] {
        let mut nlp = case;
        let mut f_prev = nlp.eval_f(&case.x_init());
        for k in 1..=10 {
            let res = issue_1173_solve(case, SqpGlobalization::Filter, Some(k));
            assert!(
                res.obj <= f_prev + 1e-12,
                "{case:?}: f rose from {f_prev} to {} at outer iteration {k}",
                res.obj
            );
            f_prev = res.obj;
        }
    }
}

/// `min 1e20·(x⁴/4 − x²/2)` from `x = 0.1`: bounded below, with
/// `f''(0.1) ≈ −0.97e20`. The §4.5 inertia ladder tops out at `δ = 1e14`, so
/// no shift makes the step QP's Hessian positive definite and its cold solve
/// fails with an unrepairable factorization. This is the state gh#1173's case
/// C reached at `f ≈ 8e19` before the filter fix, and C no longer gets there.
struct Issue1173HugeNegativeCurvature;

impl SqpProblemSpec for Issue1173HugeNegativeCurvature {
    fn n(&self) -> usize {
        1
    }
    fn m(&self) -> usize {
        0
    }
    fn x_init(&self) -> Vec<Number> {
        vec![0.1]
    }
    fn variable_bounds(&self) -> (Vec<Number>, Vec<Number>) {
        (vec![NLP_LOWER_BOUND_INF], vec![NLP_UPPER_BOUND_INF])
    }
    fn constraint_bounds(&self) -> (Vec<Number>, Vec<Number>) {
        (Vec::new(), Vec::new())
    }
    fn eval_f(&mut self, x: &[Number]) -> Number {
        1e20 * (0.25 * x[0].powi(4) - 0.5 * x[0] * x[0])
    }
    fn eval_grad_f(&mut self, x: &[Number]) -> Vec<Number> {
        vec![1e20 * (x[0].powi(3) - x[0])]
    }
    fn eval_c(&mut self, _x: &[Number]) -> Vec<Number> {
        Vec::new()
    }
    fn eval_jac_c(&mut self, _x: &[Number]) -> Triplet {
        Triplet {
            n_rows: 0,
            n_cols: 1,
            irow: Vec::new(),
            jcol: Vec::new(),
            vals: Vec::new(),
        }
    }
    fn eval_hess_lag(&mut self, x: &[Number], _lambda_g: &[Number]) -> Triplet {
        Triplet {
            n_rows: 1,
            n_cols: 1,
            irow: vec![1],
            jcol: vec![1],
            vals: vec![1e20 * (3.0 * x[0] * x[0] - 1.0)],
        }
    }
}

/// An unrepairable step-QP factorization ends `QpStepFailed` with the
/// iterate, not a hard `Err` (which the CLI reported as `Internal_Error` with
/// `x = null`). The step QP's own verdict is asserted first, so the test
/// cannot pass by never reaching the branch it pins.
#[test]
fn issue_1173_unrepairable_step_qp_factorization_is_qp_step_failed() {
    let mut nlp = Issue1173HugeNegativeCurvature;
    let x0 = nlp.x_init();
    let qp_data = SqpQpData::build(
        &x0,
        &nlp.eval_grad_f(&x0),
        &[],
        &[],
        &[],
        &[NLP_LOWER_BOUND_INF],
        &[NLP_UPPER_BOUND_INF],
        nlp.eval_jac_c(&x0),
        nlp.eval_hess_lag(&x0, &[]),
        HessianInertia::Indefinite,
    );
    let mut qp_solver =
        ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()));
    let err = qp_solver
        .solve(&qp_data.as_qp(), None, &QpOptions::default())
        .expect_err("the step QP must fail to factor for this test to reach its branch");
    assert!(
        err.is_recoverable_factorization_failure(),
        "expected an inertia/singular factorization failure, got {err:?}"
    );

    for glob in [SqpGlobalization::Filter, SqpGlobalization::L1Elastic] {
        let qp_solver =
            ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()));
        let opts = SqpOptions {
            hessian: SqpHessianSource::Exact,
            globalization: glob,
            ..SqpOptions::default()
        };
        let mut nlp = Issue1173HugeNegativeCurvature;
        let res = SqpAlgorithm::new(qp_solver, opts)
            .optimize(&mut nlp)
            .unwrap_or_else(|e| panic!("{glob:?}: hard error {e:?}"));
        assert_eq!(res.status, SqpStatus::QpStepFailed, "{glob:?}");
        assert_eq!(res.x, vec![0.1], "{glob:?}: the iterate is reported");
        assert!(res.obj.is_finite(), "{glob:?}: obj {}", res.obj);
    }
}

// ─────────────────────────────────────────────────────────────────
// gh#1173, from the Vanderbei CUTE measurement on PR #1190.
// ─────────────────────────────────────────────────────────────────

/// `stancmin` (CUTE): `min −(3x₁+6x₂+2x₃−11)/(x₁+4x₂+x₃+1)` s.t.
/// `3x₁+4x₂+x₃ ≤ 2`, `x₁+4x₂+x₃ ≤ 1`, `x ≥ 0`, from `x = 50·1`. The first
/// step lands on the optimum `f = 4.25`; the second is a round-off primal step
/// (`‖p‖ ≈ 2e-15`, `∇fᵀp = +3e-15`) whose content is the QP's multipliers.
/// It raised `f` by one ulp, the h-type test refused it, and the limited-memory
/// leg sat at the optimum for 200 iterations with stationarity 1.8.
struct Stancmin;

impl Stancmin {
    const A: [Number; 3] = [3.0, 6.0, 2.0];
    const B: [Number; 3] = [1.0, 4.0, 1.0];
    fn nd(x: &[Number]) -> (Number, Number) {
        let n: Number = Self::A.iter().zip(x).map(|(a, xi)| a * xi).sum::<Number>() - 11.0;
        let d: Number = Self::B.iter().zip(x).map(|(b, xi)| b * xi).sum::<Number>() + 1.0;
        (n, d)
    }
}

impl SqpProblemSpec for Stancmin {
    fn n(&self) -> usize {
        3
    }
    fn m(&self) -> usize {
        2
    }
    fn x_init(&self) -> Vec<Number> {
        vec![50.0; 3]
    }
    fn variable_bounds(&self) -> (Vec<Number>, Vec<Number>) {
        (vec![0.0; 3], vec![NLP_UPPER_BOUND_INF; 3])
    }
    fn constraint_bounds(&self) -> (Vec<Number>, Vec<Number>) {
        (vec![NLP_LOWER_BOUND_INF; 2], vec![2.0, 1.0])
    }
    fn eval_f(&mut self, x: &[Number]) -> Number {
        let (n, d) = Self::nd(x);
        -n / d
    }
    fn eval_grad_f(&mut self, x: &[Number]) -> Vec<Number> {
        let (n, d) = Self::nd(x);
        (0..3)
            .map(|i| -(Self::A[i] * d - n * Self::B[i]) / (d * d))
            .collect()
    }
    fn eval_c(&mut self, x: &[Number]) -> Vec<Number> {
        vec![3.0 * x[0] + 4.0 * x[1] + x[2], x[0] + 4.0 * x[1] + x[2]]
    }
    fn eval_jac_c(&mut self, _x: &[Number]) -> Triplet {
        Triplet {
            n_rows: 2,
            n_cols: 3,
            irow: vec![1, 1, 1, 2, 2, 2],
            jcol: vec![1, 2, 3, 1, 2, 3],
            vals: vec![3.0, 4.0, 1.0, 1.0, 4.0, 1.0],
        }
    }
    fn eval_hess_lag(&mut self, x: &[Number], _lambda_g: &[Number]) -> Triplet {
        // ∇²(−N/D) = (a bᵀ + b aᵀ)/D² − 2N·b bᵀ/D³; the rows are linear.
        let (n, d) = Self::nd(x);
        let (a, b) = (Self::A, Self::B);
        let (mut irow, mut jcol, mut vals) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..3 {
            for j in 0..=i {
                irow.push(i as Index + 1);
                jcol.push(j as Index + 1);
                vals.push(
                    (a[i] * b[j] + b[i] * a[j]) / (d * d) - 2.0 * n * b[i] * b[j] / (d * d * d),
                );
            }
        }
        Triplet {
            n_rows: 3,
            n_cols: 3,
            irow,
            jcol,
            vals,
        }
    }
}

#[test]
fn issue_1173_stancmin_takes_the_round_off_step_that_carries_its_multipliers() {
    for hess in [SqpHessianSource::Lbfgs, SqpHessianSource::Exact] {
        let qp_solver =
            ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()));
        let opts = SqpOptions {
            hessian: hess,
            ..SqpOptions::default()
        };
        let res = SqpAlgorithm::new(qp_solver, opts)
            .optimize(&mut Stancmin)
            .unwrap_or_else(|e| panic!("{hess:?}: hard error {e:?}"));
        assert_eq!(
            res.status,
            SqpStatus::Optimal,
            "{hess:?}: {:?} after {} iters at f={} (stationarity {:.2e})",
            res.status,
            res.n_iter,
            res.obj,
            res.final_stationarity
        );
        assert!((res.obj - 4.25).abs() < 1e-9, "{hess:?}: f={}", res.obj);
        // Base finished in 2; the regression spent the whole budget.
        assert!(res.n_iter <= 5, "{hess:?}: {} iterations", res.n_iter);
    }
}

/// `palmer5e` (CUTE): a Chebyshev-basis least-squares fit with one exponential
/// term and `K ≥ 0`. At iteration 7 of the exact-Hessian SQP, from a feasible
/// iterate, the active-set QP on the indefinite model returned an ascent
/// direction (`∇fᵀp = +6572`); the filter refused it at every step length and
/// the solve stopped at `f = 197.8`. Before the filter fix it reached `2.128`
/// only by accepting a step to `f = 3e6`. The convexified re-solve gives a
/// descent direction there and the solve continues below `f = 0.05` (the
/// interior-point arm reaches 0.0209 at its iteration limit).
struct Palmer5e {
    t: Vec<[Number; 11]>,
}

impl Palmer5e {
    // The model's own 6-digit abscissae (CUTE `palmer5e`), which happen to
    // round π/2, π/3, π/6: the exact constants would be a different model.
    #[allow(clippy::approx_constant)]
    const X: [Number; 12] = [
        0.0, 1.570796, 1.396263, 1.308997, 1.221730, 1.125835, 1.047198, 0.872665, 0.698132,
        0.523599, 0.349066, 0.174533,
    ];
    const Y: [Number; 12] = [
        83.57418, 81.007654, 18.983286, 8.051067, 2.044762, 0.0, 1.170451, 10.479881, 25.785001,
        44.126844, 62.822177, 77.719674,
    ];
    fn new() -> Self {
        let b = Self::X[1];
        let (a, diff) = (-b, 2.0 * b);
        let t = Self::X
            .iter()
            .map(|&xi| {
                let mut t = [0.0; 11];
                let s = (2.0 * xi - a - b) / diff;
                t[0] = 1.0;
                t[1] = s;
                for j in 2..11 {
                    t[j] = 2.0 * t[j - 1] * s - t[j - 2];
                }
                t
            })
            .collect();
        Self { t }
    }
    /// Residuals `r_m` and their Jacobian rows; variables are
    /// `(A0, A2, A4, A6, A8, A10, K, L)`.
    fn residuals(&self, x: &[Number]) -> Vec<(Number, [Number; 8], Number, Number)> {
        (0..12)
            .map(|m| {
                let t = &self.t[m];
                let x2 = Self::X[m] * Self::X[m];
                let e = (-x[6] * x2).exp();
                let model = x[0] * t[0]
                    + x[1] * t[2]
                    + x[2] * t[4]
                    + x[3] * t[6]
                    + x[4] * t[8]
                    + x[5] * t[10]
                    + x[7] * e;
                let r = Self::Y[m] - model;
                let mut j = [0.0; 8];
                for (k, c) in [0, 2, 4, 6, 8, 10].iter().enumerate() {
                    j[k] = -t[*c];
                }
                j[6] = x[7] * x2 * e;
                j[7] = -e;
                (r, j, e, x2)
            })
            .collect()
    }
}

impl SqpProblemSpec for Palmer5e {
    fn n(&self) -> usize {
        8
    }
    fn m(&self) -> usize {
        0
    }
    fn x_init(&self) -> Vec<Number> {
        vec![
            19.264, -1.7302, 40.794, 0.83021, 3.7090, -0.17723, 10.0, 1.0,
        ]
    }
    fn variable_bounds(&self) -> (Vec<Number>, Vec<Number>) {
        let mut xl = vec![NLP_LOWER_BOUND_INF; 8];
        xl[6] = 0.0;
        (xl, vec![NLP_UPPER_BOUND_INF; 8])
    }
    fn constraint_bounds(&self) -> (Vec<Number>, Vec<Number>) {
        (Vec::new(), Vec::new())
    }
    fn eval_f(&mut self, x: &[Number]) -> Number {
        self.residuals(x).iter().map(|(r, ..)| r * r).sum()
    }
    fn eval_grad_f(&mut self, x: &[Number]) -> Vec<Number> {
        let mut g = vec![0.0; 8];
        for (r, j, ..) in self.residuals(x) {
            for k in 0..8 {
                g[k] += 2.0 * r * j[k];
            }
        }
        g
    }
    fn eval_c(&mut self, _x: &[Number]) -> Vec<Number> {
        Vec::new()
    }
    fn eval_jac_c(&mut self, _x: &[Number]) -> Triplet {
        Triplet {
            n_rows: 0,
            n_cols: 8,
            irow: Vec::new(),
            jcol: Vec::new(),
            vals: Vec::new(),
        }
    }
    fn eval_hess_lag(&mut self, x: &[Number], _lambda_g: &[Number]) -> Triplet {
        // 2·Σ (J_mᵀJ_m + r_m ∇²r_m); only (K,K) and (L,K) of ∇²r_m are nonzero:
        // ∂²r/∂K² = −L·x⁴·e, ∂²r/∂K∂L = x²·e.
        let mut h = [[0.0; 8]; 8];
        for (r, j, e, x2) in self.residuals(x) {
            for a in 0..8 {
                for b in 0..=a {
                    h[a][b] += 2.0 * j[a] * j[b];
                }
            }
            h[6][6] += 2.0 * r * (-x[7] * x2 * x2 * e);
            h[7][6] += 2.0 * r * (x2 * e);
        }
        let (mut irow, mut jcol, mut vals) = (Vec::new(), Vec::new(), Vec::new());
        for a in 0..8 {
            for b in 0..=a {
                irow.push(a as Index + 1);
                jcol.push(b as Index + 1);
                vals.push(h[a][b]);
            }
        }
        Triplet {
            n_rows: 8,
            n_cols: 8,
            irow,
            jcol,
            vals,
        }
    }
}

#[test]
fn issue_1173_palmer5e_convexifies_an_uphill_step_at_a_feasible_point() {
    let qp_solver =
        ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()));
    let opts = SqpOptions {
        hessian: SqpHessianSource::Exact,
        ..SqpOptions::default()
    };
    let mut nlp = Palmer5e::new();
    let res = SqpAlgorithm::new(qp_solver, opts)
        .optimize(&mut nlp)
        .unwrap_or_else(|e| panic!("hard error {e:?}"));
    assert!(res.obj.is_finite());
    assert!(
        res.obj < 0.05,
        "stopped at f = {} ({:?} after {} iters); 197.8 is the uphill-step stall",
        res.obj,
        res.status,
        res.n_iter
    );
}

/// gh#1295 review: a trust-region step's box bound is not the NLP's. Bounds
/// the box alone made active leave the working set with a zero multiplier;
/// an NLP bound inside the box keeps both.
#[test]
fn issue_1295_trust_region_box_bounds_are_released() {
    use crate::sqp::sqp_alg::release_box_bounds;
    use pounce_qp::{BoundStatus, ConsStatus, WorkingSet};
    let x = [0.0, 0.0, 0.0, 0.0, 0.0];
    let delta = 1.0;
    // 0: free, box lower active. 1: NLP lower bound inside the box, active.
    // 2: free, box upper active. 3: NLP upper inside the box, active.
    // 4: free, inactive.
    let xl = [-10.0, -0.5, -10.0, -10.0, -10.0];
    let xu = [10.0, 10.0, 10.0, 0.5, 10.0];
    let mut lambda_x = vec![3.0, 4.0, -5.0, -6.0, 0.0];
    let mut w = WorkingSet {
        bounds: vec![
            BoundStatus::AtLower,
            BoundStatus::AtLower,
            BoundStatus::AtUpper,
            BoundStatus::AtUpper,
            BoundStatus::Inactive,
        ],
        constraints: vec![ConsStatus::Inactive],
    };
    release_box_bounds(&x, delta, &xl, &xu, &mut lambda_x, &mut w);
    assert_eq!(
        w.bounds,
        vec![
            BoundStatus::Inactive,
            BoundStatus::AtLower,
            BoundStatus::Inactive,
            BoundStatus::AtUpper,
            BoundStatus::Inactive,
        ]
    );
    assert_eq!(lambda_x, vec![0.0, 4.0, 0.0, -6.0, 0.0]);
}

/// gh#1295 review: the convexifying shift has a floor. A positive
/// semidefinite `H` and a round-off-negative one both get the Gershgorin
/// shift (gh#1173's rule on `main`); real negative curvature gets the
/// reflected one.
#[test]
fn issue_1295_convexifying_shift_is_floored() {
    use crate::sqp::sqp_alg::convexifying_shift;
    // diag(a, b) with a coupling c on (2,1); Gershgorin = max(|a|+|c|, |b|+|c|).
    let h = |a: Number, b: Number, c: Number| Triplet {
        n_rows: 2,
        n_cols: 2,
        irow: vec![1, 2, 2],
        jcol: vec![1, 1, 2],
        vals: vec![a, c, b],
    };
    // Positive definite: reflected shift 0, so Gershgorin (3), not 0.
    assert_eq!(convexifying_shift(&h(2.0, 1.0, 1.0), 2), 3.0);
    // Positive semidefinite (eigenvalues 0 and 2): Gershgorin, not 0.
    assert_eq!(convexifying_shift(&h(1.0, 1.0, 1.0), 2), 2.0);
    // λ_min = −1e-14 from round-off: Gershgorin, not 2e-14.
    let d = convexifying_shift(&h(1.0, -1e-14, 0.0), 2);
    assert_eq!(d, 1.0, "δ = {d:e}");
    // Real negative curvature (λ_min = −0.5): the reflected 2·0.5 = 1, under
    // Gershgorin (2).
    let d = convexifying_shift(&h(2.0, -0.5, 0.0), 2);
    assert!((d - 1.0).abs() < 1e-12, "δ = {d}");
}

// ─────────────────────────────────────────────────────────────────
// gh#1309: a seeded multiplier must be complementary before the
// convergence test certifies.
//
//     min (x₁−2)² + (x₂−2)²   s.t.  bl ≤ x₁ + x₂ ≤ bu,  xl ≤ x ≤ xu
//
// `check_kkt` measured stationarity and feasibility only, so a feasible
// point plus multipliers that cancel `∇f` passed at iteration 0 whatever
// the slack and whatever the sign. One test per branch of the
// complementarity term: a positive row multiplier against a finite upper
// bound with slack, a row multiplier on an infinite side, a bound
// multiplier against a finite bound with slack — and the genuine KKT point,
// which must still certify at iteration 0.
// ─────────────────────────────────────────────────────────────────

struct Issue1309Nlp {
    row: Option<(Number, Number)>,
    xl: Vec<Number>,
    xu: Vec<Number>,
}

impl SqpProblemSpec for Issue1309Nlp {
    fn n(&self) -> usize {
        2
    }
    fn m(&self) -> usize {
        usize::from(self.row.is_some())
    }
    fn x_init(&self) -> Vec<f64> {
        vec![0.0, 0.0]
    }
    fn variable_bounds(&self) -> (Vec<f64>, Vec<f64>) {
        (self.xl.clone(), self.xu.clone())
    }
    fn constraint_bounds(&self) -> (Vec<f64>, Vec<f64>) {
        match self.row {
            Some((l, u)) => (vec![l], vec![u]),
            None => (vec![], vec![]),
        }
    }
    fn eval_f(&mut self, x: &[f64]) -> f64 {
        (x[0] - 2.0).powi(2) + (x[1] - 2.0).powi(2)
    }
    fn eval_grad_f(&mut self, x: &[f64]) -> Vec<f64> {
        vec![2.0 * (x[0] - 2.0), 2.0 * (x[1] - 2.0)]
    }
    fn eval_c(&mut self, x: &[f64]) -> Vec<f64> {
        match self.row {
            Some(_) => vec![x[0] + x[1]],
            None => vec![],
        }
    }
    fn eval_jac_c(&mut self, _x: &[f64]) -> Triplet {
        match self.row {
            Some(_) => Triplet {
                n_rows: 1,
                n_cols: 2,
                irow: vec![1, 1],
                jcol: vec![1, 2],
                vals: vec![1.0, 1.0],
            },
            None => Triplet {
                n_rows: 0,
                n_cols: 2,
                irow: vec![],
                jcol: vec![],
                vals: vec![],
            },
        }
    }
    fn eval_hess_lag(&mut self, _x: &[f64], _lambda_g: &[f64]) -> Triplet {
        Triplet {
            n_rows: 2,
            n_cols: 2,
            irow: vec![1, 2],
            jcol: vec![1, 2],
            vals: vec![2.0, 2.0],
        }
    }
}

fn issue1309_solve(nlp: &mut Issue1309Nlp, warm: SqpIterates) -> crate::sqp::result::SqpResult {
    let qp_solver =
        ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()));
    let mut alg = SqpAlgorithm::new(qp_solver, SqpOptions::default());
    alg.optimize_with_warm_start(nlp, Some(warm)).unwrap()
}

const ISSUE1309_FREE: (Number, Number) = (NLP_LOWER_BOUND_INF, NLP_UPPER_BOUND_INF);

/// The repro from the issue: the u = 1 primal-dual solution, re-solved with
/// the row relaxed to u = 1.5. λ_g = 3 cancels ∇f at (0.5, 0.5), the point
/// is feasible, and the row has slack 0.5.
#[test]
fn issue1309_seeded_row_multiplier_with_slack_does_not_certify() {
    let mut nlp = Issue1309Nlp {
        row: Some((NLP_LOWER_BOUND_INF, 1.5)),
        xl: vec![-10.0; 2],
        xu: vec![10.0; 2],
    };
    let warm = SqpIterates {
        x: vec![0.5, 0.5],
        lambda_g: vec![3.0],
        lambda_x: vec![0.0; 2],
        working: None,
    };
    let res = issue1309_solve(&mut nlp, warm);
    assert_eq!(res.status, SqpStatus::Optimal);
    assert!(res.n_iter >= 1, "certified the stale point at iteration 0");
    for &xi in &res.x {
        assert!(
            (xi - 0.75).abs() < 1e-8,
            "x = {:?}, expected (0.75, 0.75)",
            res.x
        );
    }
    assert!(
        (res.lambda_g[0] - 2.5).abs() < 1e-8,
        "λ_g = {:?}",
        res.lambda_g
    );
}

/// A positive row multiplier selects the upper side, which is infinite here
/// (`x₁ + x₂ ≥ 0`): there is no slack for it to be complementary to. At
/// (0.5, 0.5) it cancels ∇f exactly and the point is feasible.
#[test]
fn issue1309_row_multiplier_on_an_infinite_side_does_not_certify() {
    let mut nlp = Issue1309Nlp {
        row: Some((0.0, NLP_UPPER_BOUND_INF)),
        xl: vec![ISSUE1309_FREE.0; 2],
        xu: vec![ISSUE1309_FREE.1; 2],
    };
    let warm = SqpIterates {
        x: vec![0.5, 0.5],
        lambda_g: vec![3.0],
        lambda_x: vec![0.0; 2],
        working: None,
    };
    let res = issue1309_solve(&mut nlp, warm);
    assert_eq!(res.status, SqpStatus::Optimal);
    assert!(
        res.n_iter >= 1,
        "certified a wrong-signed multiplier at iteration 0"
    );
    for &xi in &res.x {
        assert!((xi - 2.0).abs() < 1e-8, "x = {:?}, expected (2, 2)", res.x);
    }
    assert!(res.lambda_g[0].abs() < 1e-8, "λ_g = {:?}", res.lambda_g);
}

/// The bound side: x₁ ≤ 1 solved gives x₁ = 1 with λ_x = −2 (upper side);
/// relax the bound to 1.5 and seed that solution.
#[test]
fn issue1309_seeded_bound_multiplier_with_slack_does_not_certify() {
    let mut nlp = Issue1309Nlp {
        row: None,
        xl: vec![NLP_LOWER_BOUND_INF; 2],
        xu: vec![1.5, NLP_UPPER_BOUND_INF],
    };
    let warm = SqpIterates {
        x: vec![1.0, 2.0],
        lambda_g: vec![],
        lambda_x: vec![-2.0, 0.0],
        working: None,
    };
    let res = issue1309_solve(&mut nlp, warm);
    assert_eq!(res.status, SqpStatus::Optimal);
    assert!(res.n_iter >= 1, "certified the stale point at iteration 0");
    assert!(
        (res.x[0] - 1.5).abs() < 1e-8,
        "x = {:?}, expected (1.5, 2)",
        res.x
    );
    assert!(
        (res.x[1] - 2.0).abs() < 1e-8,
        "x = {:?}, expected (1.5, 2)",
        res.x
    );
    assert!(
        (res.lambda_x[0] + 1.0).abs() < 1e-8,
        "λ_x = {:?}",
        res.lambda_x
    );
}

/// The other branch of the gate: seeded with the genuine u = 1.5 solution,
/// complementarity is zero and the warm start still certifies at once.
#[test]
fn issue1309_genuine_kkt_point_still_certifies_at_iteration_zero() {
    let mut nlp = Issue1309Nlp {
        row: Some((NLP_LOWER_BOUND_INF, 1.5)),
        xl: vec![-10.0; 2],
        xu: vec![10.0; 2],
    };
    let warm = SqpIterates {
        x: vec![0.75, 0.75],
        lambda_g: vec![2.5],
        lambda_x: vec![0.0; 2],
        working: None,
    };
    let res = issue1309_solve(&mut nlp, warm);
    assert_eq!(res.status, SqpStatus::Optimal);
    assert_eq!(res.n_iter, 0);
    assert_eq!(res.n_qp_solves, 0);
}

/// From the #1310 review: a stale seed whose point is still the optimum. With
/// `x ≤ (0.5, 0.5)` and the row relaxed to `≤ 1.5`, `(0.5, 0.5)` is held by
/// the bounds, but the seeded `λ_g = 3` sits on a row with slack. The step QP
/// returns a zero step, so only the multipliers move: off the row and onto the
/// bounds. Distinct from the tests above, where the point itself is stale.
#[test]
fn issue1309_stale_multipliers_at_a_still_optimal_point_move_to_the_bounds() {
    let mut nlp = Issue1309Nlp {
        row: Some((NLP_LOWER_BOUND_INF, 1.5)),
        xl: vec![-10.0; 2],
        xu: vec![0.5, 0.5],
    };
    let warm = SqpIterates {
        x: vec![0.5, 0.5],
        lambda_g: vec![3.0],
        lambda_x: vec![0.0; 2],
        working: None,
    };
    let res = issue1309_solve(&mut nlp, warm);
    assert_eq!(res.status, SqpStatus::Optimal);
    assert!(
        res.n_iter >= 1,
        "certified the stale multipliers at iteration 0"
    );
    for &xi in &res.x {
        assert!(
            (xi - 0.5).abs() < 1e-10,
            "x = {:?}, expected (0.5, 0.5)",
            res.x
        );
    }
    assert!(res.lambda_g[0].abs() < 1e-10, "λ_g = {:?}", res.lambda_g);
    for &lx in &res.lambda_x {
        assert!(
            (lx + 3.0).abs() < 1e-10,
            "λ_x = {:?}, expected (−3, −3)",
            res.lambda_x
        );
    }

    // Control: the genuine KKT point of `xu = (0.5, 10)`, where the row is
    // active (x = (0.5, 1), λ_g = 2, λ_x = (−1, 0)), certifies at once.
    let mut nlp = Issue1309Nlp {
        row: Some((NLP_LOWER_BOUND_INF, 1.5)),
        xl: vec![-10.0; 2],
        xu: vec![0.5, 10.0],
    };
    let warm = SqpIterates {
        x: vec![0.5, 1.0],
        lambda_g: vec![2.0],
        lambda_x: vec![-1.0, 0.0],
        working: None,
    };
    let res = issue1309_solve(&mut nlp, warm);
    assert_eq!(res.status, SqpStatus::Optimal);
    assert_eq!(res.n_iter, 0);
}

// ─────────────────────────────────────────────────────────────────
// Review of gh#1344: `sqp_qp_presolve` reaches the rescue step QPs too.
// They build their own `SqpQpData`; built without the flag, the
// convexified and trust-region QPs were solved unreduced however the
// option was set. A doubleton `x0 − x1 = 0` beside a three-term row, with
// `∇²L = diag(12x0² − 2, 2, 2)` indefinite at `x0 = 0.1`.
// ─────────────────────────────────────────────────────────────────
struct Issue1344Rescue;

impl SqpProblemSpec for Issue1344Rescue {
    fn n(&self) -> usize {
        3
    }
    fn m(&self) -> usize {
        2
    }
    fn x_init(&self) -> Vec<Number> {
        vec![0.1, 0.1, 0.8]
    }
    fn variable_bounds(&self) -> (Vec<Number>, Vec<Number>) {
        (vec![NLP_LOWER_BOUND_INF; 3], vec![NLP_UPPER_BOUND_INF; 3])
    }
    fn constraint_bounds(&self) -> (Vec<Number>, Vec<Number>) {
        (vec![0.0, 1.0], vec![0.0, 1.0])
    }
    fn eval_f(&mut self, x: &[Number]) -> Number {
        x[0].powi(4) - x[0] * x[0] + x[1] * x[1] + x[2] * x[2]
    }
    fn eval_grad_f(&mut self, x: &[Number]) -> Vec<Number> {
        vec![4.0 * x[0].powi(3) - 2.0 * x[0], 2.0 * x[1], 2.0 * x[2]]
    }
    fn eval_c(&mut self, x: &[Number]) -> Vec<Number> {
        vec![x[0] - x[1], x[0] + x[1] + x[2]]
    }
    fn eval_jac_c(&mut self, _x: &[Number]) -> Triplet {
        Triplet {
            n_rows: 2,
            n_cols: 3,
            irow: vec![1, 1, 2, 2, 2],
            jcol: vec![1, 2, 1, 2, 3],
            vals: vec![1.0, -1.0, 1.0, 1.0, 1.0],
        }
    }
    fn eval_hess_lag(&mut self, x: &[Number], _lambda_g: &[Number]) -> Triplet {
        Triplet {
            n_rows: 3,
            n_cols: 3,
            irow: vec![1, 2, 3],
            jcol: vec![1, 2, 3],
            vals: vec![12.0 * x[0] * x[0] - 2.0, 2.0, 2.0],
        }
    }
}

#[test]
fn issue1344_rescue_step_qps_carry_the_presolve_flag() {
    use crate::sqp::sqp_alg::{convexified_step_qp, trust_region_step_qp};
    let mut nlp = Issue1344Rescue;
    let x = nlp.x_init();
    let (f_x, g, c) = (nlp.eval_f(&x), nlp.eval_grad_f(&x), nlp.eval_c(&x));
    let (xl, xu) = nlp.variable_bounds();
    let (bl, bu) = nlp.constraint_bounds();
    let h = nlp.eval_hess_lag(&x, &[0.0, 0.0]);
    let mut solver: StepQpSolver =
        ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new())).into();
    let opts = QpOptions::sqp_subproblem();
    for presolve in [false, true] {
        let (tried, convex) = convexified_step_qp(
            &mut nlp,
            &mut solver,
            &opts,
            None,
            None,
            presolve,
            &x,
            &g,
            &c,
            (&bl, &bu, &xl, &xu),
            h.clone(),
        );
        assert!(tried);
        let (sol, data, _) = convex.expect("the convexified QP solves");
        assert_eq!(sol.status, QpStatus::Optimal);
        assert_eq!(data.presolve(), presolve, "convexified");

        let (_, tr) = trust_region_step_qp(
            &mut nlp,
            &mut solver,
            &opts,
            None,
            None,
            presolve,
            &x,
            f_x,
            &g,
            &c,
            (&bl, &bu, &xl, &xu),
            &h,
            &h,
            0.5,
        );
        let (sol, data, _) = tr.expect("a trust-region step is accepted");
        assert_eq!(sol.status, QpStatus::Optimal);
        assert_eq!(data.presolve(), presolve, "trust region");
    }
}

// ─────────────────────────────────────────────────────────────────
// gh#1360: crossover step 4's step QPs, measured.
// ─────────────────────────────────────────────────────────────────

/// `min ½‖x − t‖²  s.t.  x₂ᵣ + x₂ᵣ₊₁ + 0.1 x₂ᵣ₊₂ + 0.5 x₂ᵣ² = 0`
/// (`m = n/2`, cyclic), every variable in `[−10, 10]` but every 200th in
/// `[0, 10]` with a target below it, so a few dozen bounds are active at the
/// optimum. Banded and nonlinear, so crossover's step 4 iterates; at
/// `n = 12 000` its step QPs are above `SOFT_DROP_MIN_DIM`.
struct BandedRingNlp {
    n: usize,
}

impl BandedRingNlp {
    fn target(j: usize) -> f64 {
        if j % 200 == 0 {
            -3.0
        } else {
            0.3 * (((j * 7919) % 11) as f64 / 5.0 - 1.0)
        }
    }
    fn cols(&self, r: usize) -> [usize; 3] {
        [2 * r, 2 * r + 1, (2 * r + 2) % self.n]
    }
}

impl SqpProblemSpec for BandedRingNlp {
    fn n(&self) -> usize {
        self.n
    }
    fn m(&self) -> usize {
        self.n / 2
    }
    fn x_init(&self) -> Vec<f64> {
        vec![0.0; self.n]
    }
    fn variable_bounds(&self) -> (Vec<f64>, Vec<f64>) {
        let xl = (0..self.n)
            .map(|j| if j % 200 == 0 { 0.0 } else { -10.0 })
            .collect();
        (xl, vec![10.0; self.n])
    }
    fn constraint_bounds(&self) -> (Vec<f64>, Vec<f64>) {
        (vec![0.0; self.n / 2], vec![0.0; self.n / 2])
    }
    fn eval_f(&mut self, x: &[f64]) -> f64 {
        x.iter()
            .enumerate()
            .map(|(j, &v)| 0.5 * (v - Self::target(j)).powi(2))
            .sum()
    }
    fn eval_grad_f(&mut self, x: &[f64]) -> Vec<f64> {
        x.iter()
            .enumerate()
            .map(|(j, &v)| v - Self::target(j))
            .collect()
    }
    fn eval_c(&mut self, x: &[f64]) -> Vec<f64> {
        (0..self.n / 2)
            .map(|r| {
                let [a, b, c] = self.cols(r);
                x[a] + x[b] + 0.1 * x[c] + 0.5 * x[a] * x[a]
            })
            .collect()
    }
    fn eval_jac_c(&mut self, x: &[f64]) -> Triplet {
        let (mut irow, mut jcol, mut vals) = (Vec::new(), Vec::new(), Vec::new());
        for r in 0..self.n / 2 {
            let [a, b, c] = self.cols(r);
            for (col, v) in [(a, 1.0 + x[a]), (b, 1.0), (c, 0.1)] {
                irow.push(r as Index + 1);
                jcol.push(col as Index + 1);
                vals.push(v);
            }
        }
        Triplet {
            n_rows: self.n / 2,
            n_cols: self.n,
            irow,
            jcol,
            vals,
        }
    }
    fn eval_hess_lag(&mut self, _x: &[f64], lambda_g: &[f64]) -> Triplet {
        let mut d = vec![1.0; self.n];
        for (r, &l) in lambda_g.iter().enumerate() {
            d[2 * r] += l;
        }
        Triplet {
            n_rows: self.n,
            n_cols: self.n,
            irow: (1..=self.n as Index).collect(),
            jcol: (1..=self.n as Index).collect(),
            vals: d,
        }
    }
}

/// Backend wrapper for the gh#1360 measurement: counts symbolic analyses
/// (`initialize_structure`) and numeric factorizations, with their time, in
/// [`Counts`] shared with the test, and delegates everything else unchanged.
struct Counting(
    Box<dyn pounce_linsol::SparseSymLinearSolverInterface>,
    std::sync::Arc<Counts>,
);

/// What a [`Counting`] backend saw: analyses, their time in ns,
/// factorizations, their time in ns.
#[derive(Default)]
struct Counts([std::sync::atomic::AtomicU64; 4]);

impl Counts {
    fn get(&self) -> [u64; 4] {
        self.0
            .each_ref()
            .map(|c| c.load(std::sync::atomic::Ordering::Relaxed))
    }
    fn add(&self, k: usize, v: u64) {
        self.0[k].fetch_add(v, std::sync::atomic::Ordering::Relaxed);
    }
}

impl pounce_linsol::SparseSymLinearSolverInterface for Counting {
    fn initialize_structure(
        &mut self,
        dim: Index,
        nonzeros: Index,
        ia: &[Index],
        ja: &[Index],
    ) -> pounce_linsol::ESymSolverStatus {
        let t = std::time::Instant::now();
        let st = self.0.initialize_structure(dim, nonzeros, ia, ja);
        self.1.add(0, 1);
        if std::env::var("POUNCE_1360_TRACE").is_ok() {
            eprintln!("TRACE analysis dim={dim} nnz={nonzeros}");
        }
        self.1.add(1, t.elapsed().as_nanos() as u64);
        st
    }
    fn values_array_mut(&mut self) -> &mut [Number] {
        self.0.values_array_mut()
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
    ) -> pounce_linsol::ESymSolverStatus {
        let t = std::time::Instant::now();
        let st = self.0.multi_solve(
            new_matrix,
            ia,
            ja,
            nrhs,
            rhs_vals,
            check_neg_evals,
            number_of_neg_evals,
        );
        if new_matrix {
            self.1.add(2, 1);
            self.1.add(3, t.elapsed().as_nanos() as u64);
        }
        st
    }
    fn number_of_neg_evals(&self) -> Index {
        self.0.number_of_neg_evals()
    }
    fn increase_quality(&mut self) -> bool {
        self.0.increase_quality()
    }
    fn provides_inertia(&self) -> bool {
        self.0.provides_inertia()
    }
    fn singularity_certified(&self) -> bool {
        self.0.singularity_certified()
    }
    fn inertia_match_is_noise(&self) -> bool {
        self.0.inertia_match_is_noise()
    }
    fn set_reused_scaling_zero_pivot_recheck(&mut self, on: bool) {
        self.0.set_reused_scaling_zero_pivot_recheck(on)
    }
    fn factor_nnz(&self) -> Option<usize> {
        self.0.factor_nnz()
    }
    fn reports_factor_nnz(&self) -> bool {
        self.0.reports_factor_nnz()
    }
    fn set_static_pivoting(&mut self, on: bool) {
        self.0.set_static_pivoting(on)
    }
    fn multi_solve_matches_single_solve(&self, nrhs: usize) -> bool {
        self.0.multi_solve_matches_single_solve(nrhs)
    }
    fn matrix_format(&self) -> pounce_linsol::EMatrixFormat {
        self.0.matrix_format()
    }
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        self.0.as_any()
    }
    fn provides_degeneracy_detection(&self) -> bool {
        self.0.provides_degeneracy_detection()
    }
    fn determine_dependent_rows(
        &mut self,
        n_rows: Index,
        n_cols: Index,
        irn: &[Index],
        jcn: &[Index],
        vals: &[Number],
        c_deps: &mut Vec<Index>,
    ) -> pounce_linsol::ESymSolverStatus {
        self.0
            .determine_dependent_rows(n_rows, n_cols, irn, jcn, vals, c_deps)
    }
    fn factor_pattern(&self, want_values: bool) -> Option<pounce_linsol::FactorPattern> {
        self.0.factor_pattern(want_values)
    }
}

/// gh#1360 measurement, not a check: crossover on [`BandedRingNlp`] with
/// FERAL under METIS, Schur updates forced on and the pattern-stable
/// layout let through for the indefinite step QPs, as in the report. Run
/// with `--ignored --nocapture`; `POUNCE_1360_N` sets `n`.
#[test]
#[ignore]
fn issue_1360_measure_step4_on_a_banded_ring() {
    use crate::crossover::{CrossoverOptions, CrossoverSeed};
    let n: usize = std::env::var("POUNCE_1360_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(12_000);
    let counts = std::sync::Arc::new(Counts::default());
    let feral = || {
        Box::new(Counting(
            Box::new(pounce_feral::FeralSolverInterface::with_config(
                pounce_feral::FeralConfig {
                    ordering: pounce_feral::OrderingMethod::MetisND,
                    ..pounce_feral::FeralConfig::default()
                },
            )),
            std::sync::Arc::clone(&counts),
        )) as Box<dyn pounce_linsol::SparseSymLinearSolverInterface>
    };
    let qp_opts = QpOptions {
        use_schur_updates: true,
        schur_stable_indefinite: true,
        ..QpOptions::sqp_subproblem()
    };
    let sqp_opts = SqpOptions {
        qp_schur_min_dim: None,
        ..SqpOptions::default()
    };
    let off: f64 = std::env::var("POUNCE_1360_OFF")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(5e-2);
    // The reference optimum, then a seed off it, as an interior point stops.
    let t0 = std::time::Instant::now();
    let reference = SqpAlgorithm::new(ParametricActiveSetSolver::new(feral()), sqp_opts.clone())
        .with_qp_options(qp_opts.clone())
        .optimize(&mut BandedRingNlp { n })
        .expect("reference solve");
    assert_eq!(reference.status, SqpStatus::Optimal);
    println!(
        "reference: {:.2} s, {} iterations",
        t0.elapsed().as_secs_f64(),
        reference.n_iter
    );
    let seed = CrossoverSeed {
        x: reference.x.iter().map(|&v| v + off).collect(),
        lambda_g: reference.lambda_g.clone(),
        lambda_x: reference.lambda_x.clone(),
    };
    let before = counts.get();
    let t0 = std::time::Instant::now();
    let (report, accepted) = crate::crossover::run(
        &mut BandedRingNlp { n },
        &seed,
        &CrossoverOptions {
            enabled: true,
            ..CrossoverOptions::default()
        },
        &sqp_opts,
        &qp_opts,
        feral,
        |o| {
            Some(
                SqpAlgorithm::new(ParametricActiveSetSolver::new(feral()), o)
                    .with_qp_options(qp_opts.clone()),
            )
        },
    );
    let total = t0.elapsed().as_secs_f64();
    let after = counts.get();
    let d: Vec<u64> = after.iter().zip(&before).map(|(a, b)| a - b).collect();
    println!(
        "COUNTS n={n}: crossover {} analyses ({:.3} s), {} factorizations ({:.3} s)",
        d[0],
        d[1] as f64 * 1e-9,
        d[2],
        d[3] as f64 * 1e-9
    );
    let eqp = report.eqp.as_ref().expect("step 3 ran");
    let res = accepted.expect("crossover accepted");
    let dx = res
        .x
        .iter()
        .zip(&reference.x)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    println!(
        "MEASURE n={n}: total {total:.3} s, step 3 {:.3} s ({} factors, {:.3} s), \
         step 4 {:.3} s ({} iterations, {} QP solves), |x - x*|inf {dx:.2e}",
        eqp.time.as_secs_f64(),
        eqp.linsol_times.n_factor,
        eqp.linsol_times.factor.as_secs_f64(),
        total - eqp.time.as_secs_f64(),
        res.n_iter,
        res.n_qp_solves,
    );
}

/// gh#1360: crossover step 4 continues on step 3's QP solver, and each of
/// its warm step QPs factors once. Step 3's solver holds the stable Schur
/// layout, so step 4's first warm start pins on it instead of on a compact
/// KKT of another pattern, and every Schur reset that follows a pin reuses
/// the pin's factor. Before, step 4 built its own QP solver and each step QP
/// factored the pin and then the Schur pass's K_max as well.
#[test]
fn crossover_step4_continues_on_step3s_qp_solver_and_factors_once_per_qp() {
    use crate::crossover::{CrossoverOptions, CrossoverSeed};
    // n + m = 6000, above the stable layout's threshold.
    let n = 4000;
    let counting = |counts: &std::sync::Arc<Counts>| {
        Box::new(Counting(
            Box::new(pounce_feral::FeralSolverInterface::new()),
            std::sync::Arc::clone(counts),
        )) as Box<dyn pounce_linsol::SparseSymLinearSolverInterface>
    };
    let qp_opts = QpOptions {
        use_schur_updates: true,
        schur_stable_indefinite: true,
        ..QpOptions::sqp_subproblem()
    };
    let sqp_opts = SqpOptions {
        qp_schur_min_dim: None,
        ..SqpOptions::default()
    };
    let reference = SqpAlgorithm::new(
        ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new())),
        sqp_opts.clone(),
    )
    .with_qp_options(qp_opts.clone())
    .optimize(&mut BandedRingNlp { n })
    .expect("reference solve");
    assert_eq!(reference.status, SqpStatus::Optimal);
    let seed = CrossoverSeed {
        x: reference.x.iter().map(|&v| v + 5e-2).collect(),
        lambda_g: reference.lambda_g.clone(),
        lambda_x: reference.lambda_x.clone(),
    };
    let step3 = std::sync::Arc::new(Counts::default());
    let driver = std::sync::Arc::new(Counts::default());
    let (report, accepted) = crate::crossover::run(
        &mut BandedRingNlp { n },
        &seed,
        &CrossoverOptions {
            enabled: true,
            ..CrossoverOptions::default()
        },
        &sqp_opts,
        &qp_opts,
        || counting(&step3),
        |o| {
            Some(
                SqpAlgorithm::new(ParametricActiveSetSolver::new(counting(&driver)), o)
                    .with_qp_options(qp_opts.clone()),
            )
        },
    );
    let res = accepted.expect("crossover accepted");
    let dx = res
        .x
        .iter()
        .zip(&reference.x)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(
        dx < 1e-8,
        "crossover moved off the optimum: |x - x*|inf = {dx:e}"
    );
    assert_eq!(
        driver.get()[2],
        0,
        "step 4 factored on the QP solver its driver was built with, not step 3's"
    );
    let step3_factors = report
        .eqp
        .as_ref()
        .expect("step 3 ran")
        .linsol_times
        .n_factor;
    let step4_factors = step3.get()[2] - step3_factors;
    assert!(res.n_qp_solves > 0, "step 4 solved no step QP");
    assert_eq!(
        step4_factors, res.n_qp_solves as u64,
        "step 4 factored {step4_factors} times for {} step QPs: a reset refactored its pin",
        res.n_qp_solves
    );
}

/// `min 50·x₂ − 3e-8·x₀` with `x₁ + x₂ = 1`, `0 ≤ x₀ ≤ 1` and `x₁, x₂ ≥ 0`: the
/// gradient of 50 scales the step QP's `opt_tol` to 5e-8, above both the
/// multiplier of `x₀ ≥ 0` and the 1e-8 that the outer test holds it to.
struct SmallMultiplierLp;

impl SqpProblemSpec for SmallMultiplierLp {
    fn n(&self) -> usize {
        3
    }
    fn m(&self) -> usize {
        1
    }
    fn x_init(&self) -> Vec<f64> {
        vec![0.0, 1.0, 0.0]
    }
    fn variable_bounds(&self) -> (Vec<f64>, Vec<f64>) {
        (vec![0.0; 3], vec![1.0, 2e19, 2e19])
    }
    fn constraint_bounds(&self) -> (Vec<f64>, Vec<f64>) {
        (vec![1.0], vec![1.0])
    }
    fn eval_f(&mut self, x: &[f64]) -> f64 {
        50.0 * x[2] - 3e-8 * x[0]
    }
    fn eval_grad_f(&mut self, _x: &[f64]) -> Vec<f64> {
        vec![-3e-8, 0.0, 50.0]
    }
    fn eval_c(&mut self, x: &[f64]) -> Vec<f64> {
        vec![x[1] + x[2]]
    }
    fn eval_jac_c(&mut self, _x: &[f64]) -> Triplet {
        Triplet {
            n_rows: 1,
            n_cols: 3,
            irow: vec![1, 1],
            jcol: vec![2, 3],
            vals: vec![1.0, 1.0],
        }
    }
    fn eval_hess_lag(&mut self, _x: &[f64], _lambda_g: &[f64]) -> Triplet {
        Triplet {
            n_rows: 3,
            n_cols: 3,
            irow: vec![],
            jcol: vec![],
            vals: vec![],
        }
    }
}

/// Started with `x₀ ≥ 0` in the working set, the step QP answers with no step,
/// and every one after it did the same: here to the iteration limit, and on
/// Maros-Meszaros QSCSD1 and QSCSD6 until the line search gave up. The merit
/// function refused the zero step outright, so `l1-elastic` never got to the
/// second QP.
#[test]
fn a_multiplier_the_scaled_qp_tolerance_excuses_does_not_stall_the_sqp() {
    use pounce_qp::{BoundStatus, ConsStatus, WorkingSet};
    for globalization in [SqpGlobalization::Filter, SqpGlobalization::L1Elastic] {
        let mut nlp = SmallMultiplierLp;
        let warm = SqpIterates {
            x: nlp.x_init(),
            lambda_g: vec![0.0],
            lambda_x: vec![0.0, 0.0, 50.0],
            working: Some(WorkingSet {
                bounds: vec![
                    BoundStatus::AtLower,
                    BoundStatus::Inactive,
                    BoundStatus::AtLower,
                ],
                constraints: vec![ConsStatus::Equality],
            }),
        };
        let qp =
            ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()));
        let opts = SqpOptions {
            globalization,
            ..SqpOptions::default()
        };
        let res = SqpAlgorithm::new(qp, opts)
            .optimize_with_warm_start(&mut nlp, Some(warm))
            .unwrap();
        assert_eq!(res.status, SqpStatus::Optimal, "{globalization:?}");
        assert!((res.x[0] - 1.0).abs() < 1e-9, "{:?}", res.x);
        assert_eq!(res.n_qp_solves, 2, "one QP to see it, one to repair it");
    }
}

/// `min 1 + ½d²` or `1 + ¼d⁴`, `d = x − 1`, with `f` evaluating `noise` higher
/// anywhere but at the starting point, so that the merit function refuses the
/// first step at every length.
struct NoisyBowl {
    start: f64,
    noise: f64,
    quartic: bool,
}

impl SqpProblemSpec for NoisyBowl {
    fn n(&self) -> usize {
        1
    }
    fn m(&self) -> usize {
        0
    }
    fn x_init(&self) -> Vec<f64> {
        vec![self.start]
    }
    fn variable_bounds(&self) -> (Vec<f64>, Vec<f64>) {
        (vec![-2e19], vec![2e19])
    }
    fn constraint_bounds(&self) -> (Vec<f64>, Vec<f64>) {
        (vec![], vec![])
    }
    fn eval_f(&mut self, x: &[f64]) -> f64 {
        let d = x[0] - 1.0;
        let f = 1.0
            + if self.quartic {
                0.25 * d.powi(4)
            } else {
                0.5 * d * d
            };
        if x[0] == self.start {
            f
        } else {
            f + self.noise
        }
    }
    fn eval_grad_f(&mut self, x: &[f64]) -> Vec<f64> {
        let d = x[0] - 1.0;
        vec![if self.quartic { d.powi(3) } else { d }]
    }
    fn eval_c(&mut self, _x: &[f64]) -> Vec<f64> {
        vec![]
    }
    fn eval_jac_c(&mut self, _x: &[f64]) -> Triplet {
        Triplet {
            n_rows: 0,
            n_cols: 1,
            irow: vec![],
            jcol: vec![],
            vals: vec![],
        }
    }
    fn eval_hess_lag(&mut self, x: &[f64], _lambda_g: &[f64]) -> Triplet {
        let d = x[0] - 1.0;
        Triplet {
            n_rows: 1,
            n_cols: 1,
            irow: vec![1],
            jcol: vec![1],
            vals: vec![if self.quartic { 3.0 * d * d } else { 1.0 }],
        }
    }
}

/// A step the merit function refuses at every length is taken when it lands on
/// a point that passes the convergence test, and only then. Maros-Meszaros
/// QSCSD1 and `cute_palmer8e` (limited-memory) ended
/// `Search_Direction_Becomes_Too_Small` one such step from `Optimal`.
#[test]
fn l1_elastic_takes_a_refused_step_only_onto_a_converged_point() {
    let solve = |start, noise, quartic| {
        let qp =
            ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()));
        let opts = SqpOptions {
            globalization: SqpGlobalization::L1Elastic,
            ..SqpOptions::default()
        };
        let mut nlp = NoisyBowl {
            start,
            noise,
            quartic,
        };
        SqpAlgorithm::new(qp, opts).optimize(&mut nlp).unwrap()
    };

    let start = 1.0 + 1e-6;
    let taken = solve(start, 1e-11, false);
    assert_eq!(taken.status, SqpStatus::Optimal);
    assert_eq!(taken.x, [1.0]);

    // The landing point converges, with an objective higher by more than noise.
    let higher = solve(start, 1e-6, false);
    assert_eq!(higher.status, SqpStatus::LineSearchFailed);
    assert_eq!(higher.x, [start]);

    // The rise is noise, but one Newton step on a quartic does not converge.
    let short = solve(1.01, 1e-8, true);
    assert_eq!(short.status, SqpStatus::LineSearchFailed);
    assert_eq!(short.x, [1.01]);
}
