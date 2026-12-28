//! gh#1483: the `QpSolver` trait as another implementation sees it. The
//! methods with default bodies must be right for a solver that treats every
//! QP on its own, and a presolve reduction must name every variable once.

use pounce_common::types::{NLP_LOWER_BOUND_INF, NLP_UPPER_BOUND_INF};
use pounce_linalg::triplet::{GenTMatrix, GenTMatrixSpace, SymTMatrix, SymTMatrixSpace};
use pounce_qp::{
    BoundStatus, ConsStatus, HessianInertia, ParametricActiveSetSolver, QpError, QpOptions,
    QpProblem, QpReduction, QpSolution, QpSolver, QpStatus, QpWarmStart, WorkingSet,
};
use std::rc::Rc;

/// A solver that implements only what the trait requires.
struct Minimal(ParametricActiveSetSolver);

impl QpSolver for Minimal {
    fn solve(
        &mut self,
        qp: &QpProblem,
        ws: Option<&QpWarmStart>,
        opts: &QpOptions,
    ) -> Result<QpSolution, QpError> {
        self.0.solve(qp, ws, opts)
    }
    fn solve_parametric(
        &mut self,
        qp_prev: &QpProblem,
        sol_prev: &QpSolution,
        qp_new: &QpProblem,
        opts: &QpOptions,
    ) -> Result<QpSolution, QpError> {
        self.0.solve_parametric(qp_prev, sol_prev, qp_new, opts)
    }
    fn solve_with_working_set(
        &mut self,
        qp: &QpProblem,
        working: &WorkingSet,
        opts: &QpOptions,
    ) -> Result<QpSolution, QpError> {
        self.0.solve_with_working_set(qp, working, opts)
    }
}

fn own_solver() -> ParametricActiveSetSolver {
    ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()))
}

/// `min ½‖x‖² − x₀ − 3x₁` with `x₀ + x₁ ≤ 2` and `0 ≤ x`; `x* = (0, 2)`.
fn with_qp<R>(f: impl FnOnce(&QpProblem) -> R) -> R {
    let hs = SymTMatrixSpace::new(2, vec![1, 2], vec![1, 2]);
    let mut h = SymTMatrix::new(Rc::clone(&hs));
    h.set_values(&[1.0, 1.0]);
    let js = GenTMatrixSpace::new(1, 2, vec![1, 1], vec![1, 2]);
    let mut a = GenTMatrix::new(Rc::clone(&js));
    a.set_values(&[1.0, 1.0]);
    f(&QpProblem {
        n: 2,
        m: 1,
        h: &h,
        g: &[-1.0, -3.0],
        a: &a,
        bl: &[NLP_LOWER_BOUND_INF],
        bu: &[2.0],
        xl: &[0.0, 0.0],
        xu: &[NLP_UPPER_BOUND_INF; 2],
        hessian_inertia: HessianInertia::Psd,
    })
}

#[test]
fn the_defaults_suit_a_solver_that_treats_every_qp_alone() {
    let mut solver = Minimal(own_solver());
    assert!(!solver.handles_cold_start());
    let reduction = QpReduction {
        var_map: &[Some(0)],
        survivors: &[0],
        kept_rows: &[],
        n_rows: 0,
    };
    assert!(solver.begin_presolved(&reduction));
    solver.end_presolved();
    solver.forget_matrices();
    assert_eq!(solver.diagnostics().rank_guard_calls, 0);

    // The working set of a cold solve warm-starts the next, and the default
    // `..._if_feasible` answers rather than declining.
    let opts = QpOptions::default();
    with_qp(|qp| {
        let cold = solver.solve(qp, None, &opts).unwrap();
        assert_eq!(cold.status, QpStatus::Optimal);
        let warm = solver
            .solve_with_working_set_if_feasible(qp, &cold.working, &opts)
            .unwrap()
            .expect("the default never declines");
        assert_eq!(warm.status, QpStatus::Optimal);
        for x in [&cold.x, &warm.x] {
            assert!(x[0].abs() < 1e-9 && (x[1] - 2.0).abs() < 1e-9, "{x:?}");
        }
    });
}

/// Through `dyn QpSolver`, POUNCE's solver answers with its own counters and
/// its own `..._if_feasible`, not the trait's defaults.
#[test]
fn pounces_solver_keeps_its_own_behavior_behind_the_trait() {
    let mut solver: Box<dyn QpSolver> = Box::new(own_solver());
    let opts = QpOptions::default();
    with_qp(|qp| {
        let cold = solver.solve(qp, None, &opts).unwrap();
        assert_eq!(cold.status, QpStatus::Optimal);
        // Both bounds and the row pin three conditions on two variables, and
        // no point meets them.
        let overdetermined = WorkingSet {
            bounds: vec![BoundStatus::AtLower; 2],
            constraints: vec![ConsStatus::AtUpper],
        };
        let declined = solver
            .solve_with_working_set_if_feasible(qp, &overdetermined, &opts)
            .unwrap();
        assert!(declined.is_none(), "{declined:?}");
        let kept = Minimal(own_solver())
            .solve_with_working_set_if_feasible(qp, &overdetermined, &opts)
            .unwrap()
            .expect("the default never declines");
        assert_eq!(kept.status, QpStatus::Optimal);
    });
    let spent = solver.diagnostics().linsol_times;
    assert!(spent.factor > std::time::Duration::ZERO, "{spent:?}");
}

#[test]
fn a_reduction_groups_every_variable_it_did_not_fix() {
    // x₁ is fixed, x₀ and x₃ are merged into x₃, x₂ stands alone.
    let reduction = QpReduction {
        var_map: &[Some(1), None, Some(0), Some(1)],
        survivors: &[2, 3],
        kept_rows: &[1],
        n_rows: 2,
    };
    assert_eq!(reduction.var_groups(), vec![vec![2], vec![0, 3]]);
}
