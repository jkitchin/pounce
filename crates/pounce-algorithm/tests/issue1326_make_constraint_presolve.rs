//! gh#1326: `presolve_linear_eq_reduction` keeps the variables the box fixes
//! under `fixed_variable_treatment=make_constraint`.
//!
//! The model is the C test's (`pounce-cinterface/tests/issue1326_make_constraint.rs`):
//! `min (x1-1)² + (x2-2)² + x1·x3²` subject to `x1 + x2 + x3 = 4` (declared
//! linear) and `x1·x2 ≥ 1`, with `x3` fixed at 0.5 and started at 2.0.
//! Linearity matters: without the tags the reduction passes every model
//! through untouched, which is why the C API cannot reach this branch.
//!
//! The reduction's first step folds a box-fixed variable into a constant,
//! after which `x1 + x2 + 0.5 = 4` is a two-term row it aggregates away. That
//! is right for `make_parameter`, and wrong for `make_constraint`, whose point
//! is that the solver sees `x3` as a variable pinned by a row: folding it
//! would hand the adapter a problem without `x3`, undoing the treatment
//! without a word.
//!
//! Presolve's other phases (bound tightening) change the path under either
//! treatment, and a folded `make_constraint` problem *is* the `make_parameter`
//! one, so iteration counts against the un-presolved solve cannot tell kept
//! from folded. The tests read the reduced problem's size instead, through
//! the presolve stack built from the application's own options (which is also
//! where `fixed_variable_treatment` is read), and compare each treatment's
//! solve with the linear-equality step on and off.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use pounce_algorithm::application::IpoptApplication;
use pounce_common::types::{Index, Number};
use pounce_nlp::tnlp::{
    BoundsInfo, IndexStyle, IpoptCq, IpoptData, Linearity, NlpInfo, Solution, SparsityRequest,
    StartingPoint, TNLP,
};
use pounce_presolve::{LinearEqElimTnlp, PresolveOptions, PresolveTnlp};
use std::cell::RefCell;
use std::rc::Rc;

#[derive(Default)]
struct Model {
    x: Option<Vec<Number>>,
}

impl TNLP for Model {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        Some(NlpInfo {
            n: 3,
            m: 2,
            nnz_jac_g: 5,
            nnz_h_lag: 5,
            index_style: IndexStyle::C,
        })
    }
    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        b.x_l.copy_from_slice(&[-10.0, 0.0, 0.5]);
        b.x_u.copy_from_slice(&[10.0, 3.0, 0.5]);
        b.g_l.copy_from_slice(&[4.0, 1.0]);
        b.g_u.copy_from_slice(&[4.0, 2e19]);
        true
    }
    fn get_constraints_linearity(&mut self, types: &mut [Linearity]) -> bool {
        types.copy_from_slice(&[Linearity::Linear, Linearity::NonLinear]);
        true
    }
    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        sp.x.copy_from_slice(&[0.0, 0.0, 2.0]);
        true
    }
    fn eval_f(&mut self, x: &[Number], _new_x: bool) -> Option<Number> {
        Some((x[0] - 1.0).powi(2) + (x[1] - 2.0).powi(2) + x[0] * x[2] * x[2])
    }
    fn eval_grad_f(&mut self, x: &[Number], _new_x: bool, g: &mut [Number]) -> bool {
        g[0] = 2.0 * (x[0] - 1.0) + x[2] * x[2];
        g[1] = 2.0 * (x[1] - 2.0);
        g[2] = 2.0 * x[0] * x[2];
        true
    }
    fn eval_g(&mut self, x: &[Number], _new_x: bool, g: &mut [Number]) -> bool {
        g[0] = x[0] + x[1] + x[2];
        g[1] = x[0] * x[1];
        true
    }
    fn eval_jac_g(
        &mut self,
        x: Option<&[Number]>,
        _new_x: bool,
        mode: SparsityRequest<'_>,
    ) -> bool {
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                irow.copy_from_slice(&[0, 0, 0, 1, 1]);
                jcol.copy_from_slice(&[0, 1, 2, 0, 1]);
            }
            SparsityRequest::Values { values } => {
                let x = x.expect("x");
                values.copy_from_slice(&[1.0, 1.0, 1.0, x[1], x[0]]);
            }
        }
        true
    }
    fn eval_h(
        &mut self,
        x: Option<&[Number]>,
        _new_x: bool,
        obj_factor: Number,
        lambda: Option<&[Number]>,
        _new_lambda: bool,
        mode: SparsityRequest<'_>,
    ) -> bool {
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                irow.copy_from_slice(&[0, 1, 1, 2, 2]);
                jcol.copy_from_slice(&[0, 0, 1, 0, 2]);
            }
            SparsityRequest::Values { values } => {
                let (x, l) = (x.expect("x"), lambda.expect("lambda"));
                values.copy_from_slice(&[
                    2.0 * obj_factor,
                    l[1],
                    2.0 * obj_factor,
                    2.0 * obj_factor * x[2],
                    2.0 * obj_factor * x[0],
                ]);
            }
        }
        true
    }
    fn finalize_solution(&mut self, sol: Solution<'_>, _d: &IpoptData, _q: &IpoptCq) {
        self.x = Some(sol.x.to_vec());
    }
}

fn app(treatment: &str, linear_eq: bool) -> IpoptApplication {
    let mut app = IpoptApplication::new();
    {
        let o = app.options_mut();
        o.set_integer_value("print_level", 0, true, false).unwrap();
        o.set_string_value("sb", "yes", true, false).unwrap();
        o.set_string_value("fixed_variable_treatment", treatment, true, false)
            .unwrap();
        o.set_string_value("presolve", "yes", true, false).unwrap();
        let v = if linear_eq { "yes" } else { "no" };
        o.set_string_value("presolve_linear_eq_reduction", v, true, false)
            .unwrap();
    }
    app.initialize().unwrap();
    app
}

/// The number of variables the presolve stack hands on, its options read
/// from the application's, as the application reads them.
fn reduced_n(treatment: &str) -> Index {
    let app = app(treatment, true);
    let opts = PresolveOptions::from_options_list(app.options()).unwrap();
    let model: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(Model::default()));
    let presolve = Rc::new(RefCell::new(PresolveTnlp::new(model, opts)));
    let mut elim = LinearEqElimTnlp::new(presolve as Rc<RefCell<dyn TNLP>>, opts);
    elim.get_nlp_info().expect("dims").n
}

/// `(iterations, x)` of a presolved solve.
fn solve(treatment: &str, linear_eq: bool) -> (Index, Vec<Number>) {
    let mut app = app(treatment, linear_eq);
    let model = Rc::new(RefCell::new(Model::default()));
    let _ = app.optimize_tnlp(Rc::clone(&model) as Rc<RefCell<dyn TNLP>>);
    let iters = app.statistics().iteration_count;
    let x = model.borrow().x.clone().expect("finalized");
    (iters, x)
}

fn assert_ipopt_x(x: &[Number], what: &str) {
    let want = [1.1875, 2.3125, 0.5];
    assert!(
        x.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-7),
        "{what}: x = {x:?}"
    );
}

/// Under `make_constraint` the stack keeps all three variables; under
/// `make_parameter` it folds `x3` and aggregates the row it leaves behind.
/// The second is the control: it shows the fixture reaches the branch the
/// first turns off.
#[test]
fn the_presolve_stack_keeps_the_fixed_variable_under_make_constraint() {
    assert_eq!(
        reduced_n("make_constraint"),
        3,
        "x3 was folded under make_constraint"
    );
    assert!(
        reduced_n("make_parameter") < 3,
        "the reduction did not run on this model"
    );
}

/// End to end, with the linear-equality step on and off: the answer is
/// Ipopt's under either treatment. This does not guard the fold — a folded
/// `make_constraint` problem is the `make_parameter` one and takes the same
/// path — which is why the size test above exists; it guards that keeping
/// `x3` leaves a solve that still reaches the right point.
#[test]
fn presolved_solves_reach_ipopt_s_answer_under_both_treatments() {
    for treatment in ["make_constraint", "make_parameter"] {
        for linear_eq in [false, true] {
            let (_, x) = solve(treatment, linear_eq);
            assert_ipopt_x(&x, &format!("{treatment}, linear-eq {linear_eq}"));
        }
    }
}
