//! The model-order outputs of the sensitivity API with a variable fixed
//! by equal bounds: `SensSolve::run`'s `x` and `dx`, and
//! `Solver::parametric_step_full_x` (what the C and Python session calls
//! return).
//!
//! The model is
//!
//! ```text
//! min (x_f - 1)^2 + x_a^2 + (x_a - x_b)^2   s.t.  x_b = p,   x_f fixed at 1
//! ```
//!
//! so `x* = (x_f, x_a, x_b) = (1, p/2, p)` and the exact step for `Δp` is
//! `dx_a = Δp/2`, `dx_b = Δp`, `dx_f = 0`. The fixed column is placed
//! first, in the middle and last, because the defect is a shift: every
//! entry *after* a removed variable landed on its neighbour's slot and the
//! vector came back one short, so a fixed column in the last position
//! cannot see it.
//!
//! The two fixed-variable branches are both reached on purpose:
//! - `make_parameter` (the default) removes the column, so var-x and the
//!   model's order diverge and the outputs must be scattered back;
//! - `relax_bounds` keeps the column, so nothing is shifted, but its step
//!   slot is the linear solve's near-zero value (measured `-1.11e-10` on
//!   the C test's model) and must be zeroed from the bounds;
//! - `make_constraint` (gh#1326) keeps the column too, unbounded, pinned by
//!   an equality row appended after the user's pin row: the model maps must
//!   accept that row, the user's pin must keep its own c-block position, and
//!   the activity report must read the column `FIXED`, not `UNBOUNDED`.
//!
//! The `user-scaling` cases put a non-unit factor on every column, so
//! `x`'s unscaling has to use the factors in the same (model) order as
//! `x` itself.

// Test code: a panicking unwrap/expect is the test failing, as intended.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::cell::RefCell;
use std::rc::Rc;

use pounce_algorithm::application::IpoptApplication;
use pounce_common::types::{Index, Number};
use pounce_nlp::return_codes::ApplicationReturnStatus;
use pounce_nlp::tnlp::{
    BoundsInfo, IndexStyle, IpoptCq, IpoptData, NlpInfo, ScalingRequest, Solution, SparsityRequest,
    StartingPoint, TNLP,
};
use pounce_sensitivity::activity::{FIXED, UNBOUNDED};
use pounce_sensitivity::{SensSolve, Solver};

const P: Number = 0.5;
const DELTA: Number = 1e-2;
const INF: Number = 1e19;

/// Column of each of `(f, a, b)`.
#[derive(Clone, Copy, Debug)]
struct Layout {
    f: usize,
    a: usize,
    b: usize,
}

const LAYOUTS: [Layout; 3] = [
    Layout { f: 0, a: 1, b: 2 },
    Layout { f: 1, a: 0, b: 2 },
    Layout { f: 2, a: 0, b: 1 },
];

struct FixedNlp {
    l: Layout,
    scaling: Option<[Number; 3]>,
}

impl TNLP for FixedNlp {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        Some(NlpInfo {
            n: 3,
            m: 1,
            nnz_jac_g: 1,
            nnz_h_lag: 4,
            index_style: IndexStyle::C,
        })
    }

    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        b.x_l.fill(-INF);
        b.x_u.fill(INF);
        b.x_l[self.l.f] = 1.0;
        b.x_u[self.l.f] = 1.0;
        b.g_l[0] = P;
        b.g_u[0] = P;
        true
    }

    fn get_scaling_parameters(&mut self, req: ScalingRequest<'_>) -> bool {
        let Some(d) = self.scaling else {
            return false;
        };
        *req.obj_scaling = 1.0;
        *req.use_x_scaling = true;
        req.x_scaling.copy_from_slice(&d);
        *req.use_g_scaling = false;
        true
    }

    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        sp.x.fill(0.0);
        sp.x[self.l.f] = 1.0;
        true
    }

    fn eval_f(&mut self, x: &[Number], _new_x: bool) -> Option<Number> {
        let Layout { f, a, b } = self.l;
        Some((x[f] - 1.0).powi(2) + x[a] * x[a] + (x[a] - x[b]).powi(2))
    }

    fn eval_grad_f(&mut self, x: &[Number], _new_x: bool, g: &mut [Number]) -> bool {
        let Layout { f, a, b } = self.l;
        g[f] = 2.0 * (x[f] - 1.0);
        g[a] = 2.0 * x[a] + 2.0 * (x[a] - x[b]);
        g[b] = -2.0 * (x[a] - x[b]);
        true
    }

    fn eval_g(&mut self, x: &[Number], _new_x: bool, g: &mut [Number]) -> bool {
        g[0] = x[self.l.b];
        true
    }

    fn eval_jac_g(
        &mut self,
        _x: Option<&[Number]>,
        _new_x: bool,
        mode: SparsityRequest<'_>,
    ) -> bool {
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                irow[0] = 0;
                jcol[0] = self.l.b as Index;
            }
            SparsityRequest::Values { values } => values[0] = 1.0,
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
        let Layout { f, a, b } = self.l;
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                let rows = [f, a, b, a.max(b)];
                let cols = [f, a, b, a.min(b)];
                for k in 0..4 {
                    irow[k] = rows[k] as Index;
                    jcol[k] = cols[k] as Index;
                }
            }
            SparsityRequest::Values { values } => {
                values.copy_from_slice(&[2.0, 4.0, 2.0, -2.0].map(|v| v * obj_factor));
            }
        }
        true
    }

    fn finalize_solution(&mut self, _sol: Solution<'_>, _d: &IpoptData, _q: &IpoptCq) {}
}

fn app(treatment: &str, scaled: bool) -> IpoptApplication {
    let mut app = IpoptApplication::new();
    let o = app.options_mut();
    o.set_integer_value("print_level", 0, true, false).unwrap();
    o.set_string_value("sb", "yes", true, false).unwrap();
    o.set_string_value("fixed_variable_treatment", treatment, true, false)
        .unwrap();
    if scaled {
        o.set_string_value("nlp_scaling_method", "user-scaling", true, false)
            .unwrap();
    }
    // relax_bounds leaves the fixed variable a band of order
    // bound_relax_factor to move in, too narrow for a tighter tol.
    let tol = if treatment == "relax_bounds" {
        1e-8
    } else {
        1e-10
    };
    o.set_numeric_value("tol", tol, true, false).unwrap();
    app.initialize().unwrap();
    app
}

fn tnlp(l: Layout, scaled: bool) -> Rc<RefCell<dyn TNLP>> {
    // A distinct factor per column, so a factor read off the wrong
    // column moves the answer.
    let scaling = scaled.then_some([3.0, 0.25, 7.0]);
    Rc::new(RefCell::new(FixedNlp { l, scaling }))
}

fn want_dx(l: Layout) -> [Number; 3] {
    let mut w = [0.0; 3];
    w[l.a] = DELTA / 2.0;
    w[l.b] = DELTA;
    w
}

fn assert_converged(status: ApplicationReturnStatus, what: &str) {
    assert!(
        matches!(
            status,
            ApplicationReturnStatus::SolveSucceeded
                | ApplicationReturnStatus::SolvedToAcceptableLevel
        ),
        "{what}: {status:?}"
    );
}

fn check_sens_solve(treatment: &str, scaled: bool) {
    for l in LAYOUTS {
        let what = format!("{treatment} scaled={scaled} {l:?}");
        let r = SensSolve::new(vec![0])
            .with_deltas(vec![DELTA])
            .run(&mut app(treatment, scaled), tnlp(l, scaled));
        assert_converged(r.status, &what);
        assert!(r.error.is_none(), "{what}: {:?}", r.error);

        let x = r.x.expect("x");
        assert_eq!(x.len(), 3, "{what}: x = {x:?}");
        assert!((x[l.f] - 1.0).abs() < 1e-6, "{what}: x = {x:?}");
        assert!((x[l.a] - P / 2.0).abs() < 1e-6, "{what}: x = {x:?}");
        assert!((x[l.b] - P).abs() < 1e-6, "{what}: x = {x:?}");

        let dx = r.dx.expect("dx");
        assert_eq!(dx.len(), 3, "{what}: dx = {dx:?}");
        assert_eq!(dx[l.f], 0.0, "{what}: the fixed slot, dx = {dx:?}");
        for (k, w) in want_dx(l).iter().enumerate() {
            assert!((dx[k] - w).abs() < 1e-8, "{what}: dx = {dx:?}");
        }
    }
}

fn check_session(treatment: &str, scaled: bool) {
    for l in LAYOUTS {
        let what = format!("{treatment} scaled={scaled} {l:?}");
        let mut s = Solver::new(app(treatment, scaled), tnlp(l, scaled));
        assert_converged(s.solve(), &what);
        let dx = s.parametric_step_full_x(&[0], &[DELTA]).unwrap();
        assert_eq!(dx.len(), 3, "{what}: dx = {dx:?}");
        assert_eq!(dx[l.f], 0.0, "{what}: the fixed slot, dx = {dx:?}");
        for (k, w) in want_dx(l).iter().enumerate() {
            assert!((dx[k] - w).abs() < 1e-8, "{what}: dx = {dx:?}");
        }
    }
}

/// The removed column: `x` and `dx` were var-x, two long and shifted.
#[test]
fn sens_solve_outputs_are_in_model_order_with_a_removed_fixed_variable() {
    check_sens_solve("make_parameter", false);
}

/// The kept column: nothing shifts, but the step slot must read exactly 0.
#[test]
fn sens_solve_step_reads_exactly_zero_for_a_fixed_variable_kept_by_relax_bounds() {
    check_sens_solve("relax_bounds", false);
}

/// `x` is unscaled by the per-column factors, which must be in `x`'s
/// own (model) order once a column is removed.
#[test]
fn sens_solve_outputs_survive_user_scaling_with_a_removed_fixed_variable() {
    check_sens_solve("make_parameter", true);
}

#[test]
fn session_step_is_in_model_order_with_a_removed_fixed_variable() {
    check_session("make_parameter", false);
}

/// Zeroed in `Solver::parametric_step_full_x` itself, so the C and
/// Python session calls agree.
#[test]
fn session_step_reads_exactly_zero_for_a_fixed_variable_kept_by_relax_bounds() {
    check_session("relax_bounds", false);
}

/// gh#1326: the pinned column, in both outputs, unscaled and scaled.
#[test]
fn sens_solve_and_session_with_a_fixed_variable_pinned_by_make_constraint() {
    check_sens_solve("make_constraint", false);
    check_sens_solve("make_constraint", true);
    check_session("make_constraint", false);
    check_session("make_constraint", true);
}

/// gh#1326: a pinned column is an engine variable with no bounds, which
/// the classifier would call `UNBOUNDED`; the model fixed it, so the report
/// and the reduced re-measure read `FIXED`, as for a removed column. The
/// free column `x_a` stays `UNBOUNDED` (it has no bounds) — the control
/// that the override is per pinned column, not blanket.
#[test]
fn activity_reads_fixed_for_a_column_pinned_by_make_constraint() {
    for treatment in ["make_constraint", "make_parameter"] {
        for l in LAYOUTS {
            let what = format!("{treatment} {l:?}");
            // The classifier reads unrelaxed slacks.
            let mut a = app(treatment, false);
            a.options_mut()
                .set_numeric_value("bound_relax_factor", 0.0, true, false)
                .unwrap();
            let mut s = Solver::new(a, tnlp(l, false));
            assert_converged(s.solve(), &what);
            let report = s.classify_activity().unwrap();
            assert_eq!(
                report.var_status[l.f], FIXED,
                "{what}: {:?}",
                report.var_status
            );
            assert_eq!(
                report.var_status[l.a], UNBOUNDED,
                "{what}: {:?}",
                report.var_status
            );
            let reduced = s.reduced_activity(&[l.f, l.a]).unwrap();
            assert_eq!(reduced.status, vec![FIXED, UNBOUNDED], "{what}");
        }
    }
}

/// gh#1326: the bounded step builds a Schur complement over bound pins on
/// top of the factor, which now carries the `make_constraint` row. Nothing
/// in this model crosses a bound, so it must reproduce the plain step; the
/// pinned column (unbounded in the engine, held by its row) reads ~0.
#[test]
fn the_bounded_step_carries_a_make_constraint_row() {
    for l in LAYOUTS {
        let what = format!("make_constraint {l:?}");
        let mut s = Solver::new(app("make_constraint", false), tnlp(l, false));
        assert_converged(s.solve(), &what);
        let (dx, released, _) = s.parametric_step_bounded(&[0], &[DELTA], 10, None).unwrap();
        assert!(released.is_empty(), "{what}: pins added {released:?}");
        assert_eq!(dx.len(), 3, "{what}: dx = {dx:?}");
        for (k, w) in want_dx(l).iter().enumerate() {
            assert!((dx[k] - w).abs() < 1e-8, "{what}: dx = {dx:?}");
        }
    }
}
