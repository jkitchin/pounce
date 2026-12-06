//! A path that releases a bound factors the released matrix once.
//!
//! Releasing a bound takes its `Sigma` off the diagonal, which is a new
//! matrix and costs one factorization. Every solve after that, up to the
//! next release, is against the same matrix: the direction for each
//! stretch and the Schur columns for each variable held at a bound. The
//! factorization cache keys on the diagonal's tag, so those solves reuse
//! the factorization only when they are handed the same diagonal vector.
//!
//! The QP below releases one bound and then holds two variables under
//! that one released set. The tests count the factorizations the linear
//! solver records during the path and check the answer against the
//! exact solution, which for a QP the path reproduces. One test puts the
//! released limit on `x2` itself and the other on a constraint row
//! `x2 <= 1`, whose release takes its term off the `s` diagonal instead
//! of the `x` one.

use std::cell::RefCell;
use std::rc::Rc;

use pounce_algorithm::application::IpoptApplication;
use pounce_common::types::{Index, Number};
use pounce_nlp::TNLP;
use pounce_nlp::return_codes::ApplicationReturnStatus;
use pounce_nlp::tnlp::{
    BoundsInfo, IndexStyle, IpoptCq, IpoptData, NlpInfo, Solution, SparsityRequest, StartingPoint,
};
use pounce_sensitivity::Solver;

/// Offset in `x2`'s linear term, so `x1` and `x2` reach their lower
/// bounds at different values of `p`.
const OFFSET: Number = 0.5;

/// Two independent variables in `[0, 1]`, with the parameter carried as
/// a third variable pinned by an equality.
///
/// ```text
/// min  0.5 x1^2 + 0.5 x2^2 - p x1 - (2 p + OFFSET) x2
/// s.t. g0 = p               (the pin)
///      0 <= x1 <= 1,  0 <= x2 <= 1
/// ```
///
/// With `limit_row` set, `x2`'s upper limit is the constraint row
/// `g1 = x2 <= 1` rather than a bound on the variable.
///
/// The solution is `x1 = clamp(p)` and `x2 = clamp(2 p + OFFSET)`. At
/// `p = 0.8` the upper bound on `x2` is active and the one on `x1` is
/// not. Moving `p` down to `-0.5` releases `x2`'s upper bound at
/// `p = 0.25`, then holds `x1` at zero from `p = 0` and `x2` at zero
/// from `p = -0.25`.
struct ReleaseThenHolds {
    p_nominal: Number,
    limit_row: bool,
}

impl TNLP for ReleaseThenHolds {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        let rows = if self.limit_row { 2 } else { 1 };
        Some(NlpInfo {
            n: 3,
            m: rows,
            nnz_jac_g: rows,
            nnz_h_lag: 4,
            index_style: IndexStyle::C,
        })
    }

    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        b.x_l[0] = 0.0;
        b.x_u[0] = 1.0;
        b.x_l[1] = 0.0;
        b.x_u[1] = if self.limit_row { 1.0e19 } else { 1.0 };
        b.x_l[2] = -1.0e19;
        b.x_u[2] = 1.0e19;
        b.g_l[0] = self.p_nominal;
        b.g_u[0] = self.p_nominal;
        if self.limit_row {
            b.g_l[1] = -1.0e19;
            b.g_u[1] = 1.0;
        }
        true
    }

    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        sp.x[0] = 0.5;
        sp.x[1] = 0.5;
        sp.x[2] = self.p_nominal;
        true
    }

    fn eval_f(&mut self, x: &[Number], _new_x: bool) -> Option<Number> {
        let (x1, x2, p) = (x[0], x[1], x[2]);
        Some(0.5 * x1 * x1 + 0.5 * x2 * x2 - p * x1 - (2.0 * p + OFFSET) * x2)
    }

    fn eval_grad_f(&mut self, x: &[Number], _new_x: bool, g: &mut [Number]) -> bool {
        let (x1, x2, p) = (x[0], x[1], x[2]);
        g[0] = x1 - p;
        g[1] = x2 - 2.0 * p - OFFSET;
        g[2] = -x1 - 2.0 * x2;
        true
    }

    fn eval_g(&mut self, x: &[Number], _new_x: bool, g: &mut [Number]) -> bool {
        g[0] = x[2];
        if self.limit_row {
            g[1] = x[1];
        }
        true
    }

    fn eval_jac_g(&mut self, _x: Option<&[Number]>, _nx: bool, mode: SparsityRequest<'_>) -> bool {
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                irow[0] = 0;
                jcol[0] = 2;
                if self.limit_row {
                    irow[1] = 1;
                    jcol[1] = 1;
                }
            }
            SparsityRequest::Values { values } => values.fill(1.0),
        }
        true
    }

    fn eval_h(
        &mut self,
        _x: Option<&[Number]>,
        _new_x: bool,
        obj_factor: Number,
        _lambda: Option<&[Number]>,
        _new_lambda: bool,
        mode: SparsityRequest<'_>,
    ) -> bool {
        // Lower triangle: (0,0) and (1,1), and (2,0) / (2,1) for the
        // parameter's bilinear terms.
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                let rs: [Index; 4] = [0, 1, 2, 2];
                let cs: [Index; 4] = [0, 1, 0, 1];
                irow.copy_from_slice(&rs);
                jcol.copy_from_slice(&cs);
            }
            SparsityRequest::Values { values } => {
                values[0] = obj_factor;
                values[1] = obj_factor;
                values[2] = -obj_factor;
                values[3] = -2.0 * obj_factor;
            }
        }
        true
    }

    fn finalize_solution(&mut self, _s: Solution<'_>, _d: &IpoptData, _q: &IpoptCq) {}
}

fn configured() -> IpoptApplication {
    let mut app = IpoptApplication::new();
    app.options_mut()
        .set_integer_value("print_level", 0, true, false)
        .unwrap();
    app.options_mut()
        .set_string_value("sb", "yes", true, false)
        .unwrap();
    app.options_mut()
        .set_numeric_value("tol", 1e-10, true, false)
        .unwrap();
    // Exact bounds, so the held variables end on zero rather than on
    // the relaxed bound 1e-8 below it.
    app.options_mut()
        .set_numeric_value("bound_relax_factor", 0.0, true, false)
        .unwrap();
    app.initialize().unwrap();
    app
}

fn factorizations(solver: &Solver) -> u64 {
    solver
        .app()
        .linear_solver_summary()
        .map_or(0, |s| s.n_factors)
}

/// Solves at `p = 0.8`, follows the path to `p = -0.5`, checks the
/// breakpoints and the end point, and returns the factorizations the
/// path took.
fn path_factorizations(limit_row: bool) -> u64 {
    let (p0, dp) = (0.8, -1.3);
    let nlp = ReleaseThenHolds {
        p_nominal: p0,
        limit_row,
    };
    let mut solver = Solver::new(
        configured(),
        Rc::new(RefCell::new(nlp)) as Rc<RefCell<dyn TNLP>>,
    );
    let status = solver.solve();
    assert!(
        matches!(
            status,
            ApplicationReturnStatus::SolveSucceeded
                | ApplicationReturnStatus::SolvedToAcceptableLevel
        ),
        "base solve failed: {status:?}",
    );
    let base = solver.converged().expect("converged state").x.clone();

    let before = factorizations(&solver);
    let (dx, segs) = solver
        .parametric_step_path(&[0], &[dp], 8)
        .expect("parametric_step_path");
    let used = factorizations(&solver) - before;

    // The release, then the two holds, in that order.
    let released_row = if limit_row { RELEASED_LIMIT_ROW } else { 1 };
    let events: Vec<(usize, bool, bool)> = segs
        .iter()
        .map(|s| (s.var_row, s.lower, s.pinned))
        .collect();
    assert_eq!(
        events,
        vec![
            (released_row, false, false),
            (0, true, true),
            (1, true, true)
        ],
        "breakpoints: {segs:?}",
    );
    let at: Vec<Number> = segs.iter().map(|s| s.at).collect();
    for (got, want) in at.iter().zip([0.55 / 1.3, 0.8 / 1.3, 1.05 / 1.3]) {
        assert!((got - want).abs() < 1e-6, "breakpoint fractions {at:?}");
    }

    let x = [base[0] + dx[0], base[1] + dx[1]];
    assert!(
        x[0].abs() < 1e-8 && x[1].abs() < 1e-8,
        "x = {x:?}, want [0, 0]"
    );
    used
}

/// The primal row of `g1`'s slack: past the three variables, and the
/// only inequality row.
const RELEASED_LIMIT_ROW: usize = 3;

// Two factorizations in both tests: the matrix at the base point, which
// the first solve of the path factors, and the released matrix, which
// every solve after the release shares.

#[test]
fn the_released_matrix_is_factored_once_for_every_solve_under_it() {
    assert_eq!(
        path_factorizations(false),
        2,
        "factorizations during the path"
    );
}

#[test]
fn a_released_constraint_limit_is_factored_once_too() {
    assert_eq!(
        path_factorizations(true),
        2,
        "factorizations during the path"
    );
}
