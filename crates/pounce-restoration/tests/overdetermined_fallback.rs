//! `overdetermined_fallback`: a model with more equality rows than free
//! variables is solved another way before it is refused.
//!
//! One model per branch the rule can take. Three are reached by a different
//! step each, and one by none, because a test on a model the first step
//! answers says nothing about the other two.

use pounce_algorithm::application::{
    IpoptApplication, Ma57Config, default_backend_factory_with_sink, feral_config_from_options,
};
use pounce_common::types::{Index, Number};
use pounce_nlp::return_codes::ApplicationReturnStatus as Status;
use pounce_nlp::tnlp::{
    BoundsInfo, IndexStyle, IpoptCq, IpoptData, IterStats, Linearity, NlpInfo, Solution,
    SparsityRequest, StartingPoint, TNLP,
};
use pounce_restoration::resto_alg_builder::RestoAlgorithmBuilder;
use pounce_restoration::resto_inner_solver::{
    InnerBackendFactoryFactory, make_default_restoration_factory_provider,
};
use std::cell::{Cell, RefCell};
use std::rc::Rc;

/// `[x², x·y, y², x, y]`.
type Row = [Number; 5];

fn value(r: &Row, x: &[Number]) -> Number {
    let (x, y) = (x[0], x[1]);
    r[0] * x * x + r[1] * x * y + r[2] * y * y + r[3] * x + r[4] * y
}

/// `min (x - 1)² + (y + 1)²` over `x, y` in `[-10, 10]`, subject to
/// `row(x, y) = rhs` for every row.
#[derive(Clone)]
struct Quadratics {
    rows: Vec<(Row, Number)>,
    start: [Number; 2],
    finalized: Rc<RefCell<Vec<(Vec<Number>, Number, usize)>>>,
    /// Stop the run from the intermediate callback.
    stop: Rc<Cell<bool>>,
}

impl Quadratics {
    fn new(rows: Vec<(Row, Number)>, start: [Number; 2]) -> Self {
        Self {
            rows,
            start,
            finalized: Rc::default(),
            stop: Rc::default(),
        }
    }

    /// Rows that all hold at `at`.
    fn through(at: [Number; 2], rows: &[Row], start: [Number; 2]) -> Self {
        Self::new(rows.iter().map(|r| (*r, value(r, &at))).collect(), start)
    }

    /// `x + y = 2` three times over, at different scales. The answer is
    /// `(2, 0)`.
    fn repeated_rows() -> Self {
        let row = |k: Number| [0.0, 0.0, 0.0, k, k];
        Self::through([1.0, 1.0], &[row(1.0), row(2.0), row(-3.0)], [0.0, 0.0])
    }

    /// Four quadratic rows through one point, which the penalty reaches.
    fn penalty_reaches() -> Self {
        let rows = [
            [0.0, 0.74, -0.41, -1.11, 1.61],
            [0.0, -1.34, 0.61, -1.89, -0.9],
            [0.0, -1.28, -1.62, 0.5, -0.92],
            [-1.35, -0.89, -1.53, 0.34, 0.74],
        ];
        Self::through([1.216, 0.912], &rows, [4.404, -2.289])
    }

    /// Three quadratic rows through one point, where the penalty stops at a
    /// local minimum of the violation and the widened rows do not.
    fn only_widening_reaches() -> Self {
        let rows = [
            [1.02, -0.52, -2.0, -0.06, 1.09],
            [0.0, -1.52, 0.0, -0.24, -0.27],
            [0.14, 0.91, -0.03, 0.35, 1.08],
        ];
        Self::through([-2.132, 1.19], &rows, [-2.622, -4.757])
    }

    /// `x + y = 2`, `x - y = 0` and `x·y = 5`: no point, and none that bound
    /// propagation can disprove either.
    fn contradictory() -> Self {
        let rows = vec![
            ([0.0, 0.0, 0.0, 1.0, 1.0], 2.0),
            ([0.0, 0.0, 0.0, 1.0, -1.0], 0.0),
            ([0.0, 1.0, 0.0, 0.0, 0.0], 5.0),
        ];
        Self::new(rows, [0.5, 0.0])
    }
}

impl TNLP for Quadratics {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        Some(NlpInfo {
            n: 2,
            m: self.rows.len() as Index,
            nnz_jac_g: 2 * self.rows.len() as Index,
            nnz_h_lag: 3,
            index_style: IndexStyle::C,
        })
    }
    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        b.x_l.fill(-10.0);
        b.x_u.fill(10.0);
        for (i, (_, rhs)) in self.rows.iter().enumerate() {
            (b.g_l[i], b.g_u[i]) = (*rhs, *rhs);
        }
        true
    }
    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        sp.x.copy_from_slice(&self.start);
        true
    }
    fn get_constraints_linearity(&mut self, types: &mut [Linearity]) -> bool {
        for (t, (r, _)) in types.iter_mut().zip(&self.rows) {
            *t = match r[..3] == [0.0; 3] {
                true => Linearity::Linear,
                false => Linearity::NonLinear,
            };
        }
        true
    }
    fn eval_f(&mut self, x: &[Number], _: bool) -> Option<Number> {
        Some((x[0] - 1.0).powi(2) + (x[1] + 1.0).powi(2))
    }
    fn eval_grad_f(&mut self, x: &[Number], _: bool, grad: &mut [Number]) -> bool {
        grad.copy_from_slice(&[2.0 * (x[0] - 1.0), 2.0 * (x[1] + 1.0)]);
        true
    }
    fn eval_g(&mut self, x: &[Number], _: bool, g: &mut [Number]) -> bool {
        for (g, (r, _)) in g.iter_mut().zip(&self.rows) {
            *g = value(r, x);
        }
        true
    }
    fn eval_jac_g(&mut self, x: Option<&[Number]>, _: bool, mode: SparsityRequest<'_>) -> bool {
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                for k in 0..irow.len() {
                    (irow[k], jcol[k]) = ((k / 2) as Index, (k % 2) as Index);
                }
            }
            SparsityRequest::Values { values } => {
                let Some(x) = x else { return false };
                for (v, (r, _)) in values.chunks_mut(2).zip(&self.rows) {
                    v[0] = 2.0 * r[0] * x[0] + r[1] * x[1] + r[3];
                    v[1] = r[1] * x[0] + 2.0 * r[2] * x[1] + r[4];
                }
            }
        }
        true
    }
    fn eval_h(
        &mut self,
        _: Option<&[Number]>,
        _: bool,
        obj_factor: Number,
        lambda: Option<&[Number]>,
        _: bool,
        mode: SparsityRequest<'_>,
    ) -> bool {
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                irow.copy_from_slice(&[0, 1, 1]);
                jcol.copy_from_slice(&[0, 0, 1]);
            }
            SparsityRequest::Values { values } => {
                let Some(lambda) = lambda else { return false };
                values.copy_from_slice(&[2.0 * obj_factor, 0.0, 2.0 * obj_factor]);
                for (l, (r, _)) in lambda.iter().zip(&self.rows) {
                    values[0] += 2.0 * l * r[0];
                    values[1] += l * r[1];
                    values[2] += 2.0 * l * r[2];
                }
            }
        }
        true
    }
    fn intermediate_callback(&mut self, _: IterStats, _: &IpoptData, _: &IpoptCq) -> bool {
        !self.stop.get()
    }
    fn finalize_solution(&mut self, sol: Solution<'_>, _: &IpoptData, _: &IpoptCq) {
        self.finalized
            .borrow_mut()
            .push((sol.x.to_vec(), sol.obj_value, sol.lambda.len()));
    }
}

fn app(options: &[(&str, &str)]) -> IpoptApplication {
    let mut app = IpoptApplication::new();
    app.initialize().unwrap();
    for (k, v) in [("print_level", "0")].iter().chain(options) {
        app.options_mut()
            .read_from_str(&format!("{k} {v}\n"), true)
            .unwrap();
    }
    let feral_cfg = feral_config_from_options(app.options());
    let sink = app.restoration_summary_sink();
    let mint = move || -> InnerBackendFactoryFactory {
        let feral_cfg = feral_cfg.clone();
        let sink = std::sync::Arc::clone(&sink);
        Box::new(move || {
            default_backend_factory_with_sink(
                feral_cfg.clone(),
                Ma57Config::default(),
                std::sync::Arc::clone(&sink),
            )
        })
    };
    let provider = make_default_restoration_factory_provider(
        RestoAlgorithmBuilder::new(),
        app.algorithm_builder_from_options(),
        mint,
    );
    app.set_restoration_factory_provider(provider);
    app
}

fn run(app: &mut IpoptApplication, model: &Quadratics) -> Status {
    app.optimize_tnlp(Rc::new(RefCell::new(model.clone())))
}

/// The largest violation of the model's own rows at the finalized point,
/// after checking that there is exactly one and that everything reported
/// beside it describes it.
fn checked_violation(app: &IpoptApplication, model: &Quadratics) -> Number {
    let finalized = model.finalized.borrow();
    let [(x, objective, n_lambda)] = finalized.as_slice() else {
        panic!("expected one finalize_solution, got {finalized:?}");
    };
    assert_eq!(x.len(), 2, "the model's own variables, no slacks");
    assert_eq!(*n_lambda, model.rows.len(), "one multiplier per row");
    let violation = model
        .rows
        .iter()
        .map(|(r, rhs)| (value(r, x) - rhs).abs())
        .fold(0.0, Number::max);
    let stats = app.statistics();
    assert_eq!(stats.final_declared_constr_viol, violation);
    assert_eq!(stats.final_unscaled_constr_viol, violation);
    assert_eq!(stats.final_objective, *objective);
    assert_eq!(
        *objective,
        (x[0] - 1.0).powi(2) + (x[1] + 1.0).powi(2),
        "the model's own objective, no penalty term"
    );
    violation
}

fn step(app: &IpoptApplication) -> String {
    let stats = app.statistics();
    let named: Vec<_> = stats
        .warnings
        .iter()
        .filter_map(|w| w.split("it was solved by ").nth(1))
        .collect();
    assert_eq!(named.len(), 1, "{:?}", stats.warnings);
    named[0].to_string()
}

#[test]
fn repeated_linear_rows_are_dropped() {
    let (mut app, model) = (app(&[]), Quadratics::repeated_rows());
    assert_eq!(run(&mut app, &model), Status::SolveSucceeded);
    assert!(checked_violation(&app, &model) < 1e-7);
    let x = model.finalized.borrow()[0].0.clone();
    assert!((x[0] - 2.0).abs() < 1e-6 && x[1].abs() < 1e-6, "{x:?}");
    assert!(step(&app).contains("redundant linear rows"));
}

#[test]
fn excess_nonlinear_rows_go_to_the_penalty() {
    let (mut app, model) = (app(&[]), Quadratics::penalty_reaches());
    assert_eq!(run(&mut app, &model), Status::SolveSucceeded);
    assert!(checked_violation(&app, &model) < 1e-7);
    assert!(step(&app).contains("l1 exact penalty"));
}

/// The widened answer misses the rows by up to the width, which is more than
/// `tol` and less than `acceptable_tol`, and the status says so.
#[test]
fn where_the_penalty_fails_the_rows_are_widened() {
    let (mut app, model) = (app(&[]), Quadratics::only_widening_reaches());
    assert_eq!(run(&mut app, &model), Status::SolvedToAcceptableLevel);
    let violation = checked_violation(&app, &model);
    assert!(violation > 1e-8 && violation < 1e-6 * 20.0, "{violation:e}");
    assert!(step(&app).contains("widening"));
}

/// Nothing the steps did shows: not their points, not their residuals, not
/// `Infeasible_Problem_Detected`, which is what the penalty ends in here.
#[test]
fn a_model_no_step_solves_is_refused_as_before() {
    let model = Quadratics::contradictory();
    let mut tried = app(&[]);
    assert_eq!(run(&mut tried, &model), Status::NotEnoughDegreesOfFreedom);
    assert!(model.finalized.borrow().is_empty());
    let stats = tried.statistics();
    assert!(stats.final_kkt_error.is_nan(), "never computed, not zero");
    assert!(stats.warnings.is_empty(), "{:?}", stats.warnings);
    assert_eq!(stats.iteration_count, 0);
    assert!(
        stats.retry_total_iterations.is_some_and(|n| n > 0),
        "the work is still counted: {:?}",
        stats.retry_total_iterations
    );
    assert_eq!(tried.reported_on_converged_id(), None);
}

#[test]
fn the_switches_turn_it_off_and_a_named_one_wins() {
    for (options, expected) in [
        (&[("overdetermined_fallback", "no")][..], None),
        (&[("second_opinion", "off")][..], None),
        (
            &[
                ("second_opinion", "off"),
                ("overdetermined_fallback", "yes"),
            ][..],
            Some(Status::SolveSucceeded),
        ),
        // The older switch's penalty retry is one of the steps.
        (
            &[("l1_fallback_on_restoration_failure", "yes")][..],
            Some(Status::SolveSucceeded),
        ),
    ] {
        let (mut app, model) = (app(options), Quadratics::repeated_rows());
        let status = run(&mut app, &model);
        assert_eq!(
            status,
            expected.unwrap_or(Status::NotEnoughDegreesOfFreedom),
            "{options:?}"
        );
        let n = model.finalized.borrow().len();
        assert_eq!(n, usize::from(expected.is_some()), "{options:?}");
    }
}

/// A hook that factors the converged KKT matrix needs the model's own rows in
/// it, which no step has, so the refusal stands. One that only reads the
/// point does not block the fallback, and is not handed another problem's
/// state either: the point comes from `finalize_solution`.
#[test]
fn a_sensitivity_hook_keeps_the_refusal() {
    for factors in [true, false] {
        let (mut app, model) = (app(&[]), Quadratics::penalty_reaches());
        let fired = Rc::new(Cell::new(0));
        let count = Rc::clone(&fired);
        app.set_on_converged(Box::new(move |_, _, _, _| count.set(count.get() + 1)));
        app.set_on_converged_refreshes_hessian(factors);
        let expected = match factors {
            true => Status::NotEnoughDegreesOfFreedom,
            false => Status::SolveSucceeded,
        };
        assert_eq!(run(&mut app, &model), expected);
        assert_eq!(fired.get(), 0);
        assert_eq!(model.finalized.borrow().len(), usize::from(!factors));
        // The next solve on this application is an ordinary one.
        let square = Quadratics::through(
            [1.0, 1.0],
            &[[0.0, 0.0, 0.0, 1.0, 1.0], [0.0, 1.0, 0.0, 1.0, 0.0]],
            [0.5, 0.7],
        );
        assert_eq!(run(&mut app, &square), Status::SolveSucceeded);
        assert_eq!(fired.get(), 1, "the hook is live again");
    }
}

#[test]
fn a_stop_from_the_callers_callback_is_the_verdict() {
    let (mut app, model) = (app(&[]), Quadratics::penalty_reaches());
    model.stop.set(true);
    assert_eq!(run(&mut app, &model), Status::UserRequestedStop);
    assert_eq!(model.finalized.borrow().len(), 1);
}

/// `presolve_licq_action=auto_l1` was registered, documented and never read.
/// Two rows and two variables, so nothing here is over-determined; both rows
/// are in `x` alone, so no matching covers them.
#[test]
fn auto_l1_engages_the_penalty_on_rank_deficient_rows() {
    let rows = [[1.0, 0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 1.0, 0.0]];
    for (action, engaged) in [("warn", false), ("auto_l1", true)] {
        let model = Quadratics::through([2.0, 0.0], &rows, [1.0, 1.0]);
        let mut app = app(&[("presolve", "yes"), ("presolve_licq_action", action)]);
        let status = run(&mut app, &model);
        let penalized = app.statistics().passes.iter().any(|p| p.rho.is_some());
        assert_eq!(penalized, engaged, "{action}: {status:?}");
        if engaged {
            assert_eq!(status, Status::SolveSucceeded);
            let x = &model.finalized.borrow()[0].0;
            assert!((x[0] - 2.0).abs() < 1e-6 && (x[1] + 1.0).abs() < 1e-5);
        }
    }
}
