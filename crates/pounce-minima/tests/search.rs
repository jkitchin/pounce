//! `find_minima` driven directly, through the real IPM and through scripted
//! `LocalSolve`s (gh#966).
//!
//! Each test names the branch its fixture reaches, because a green test is
//! only evidence about the branch it executes:
//!
//! | test | branch |
//! |---|---|
//! | `every_method_returns_only_genuine_camel_minima` | acceptance, all six strategy loops |
//! | `multistart_reaches_the_target` | `Stop::TargetReached` |
//! | `a_single_minimum_converges` | `Stop::Converged` via patience after accepts |
//! | `the_solve_budget_stops_the_search` | `Stop::BudgetExhausted` |
//! | `mlsl_sample_cap_stops_the_search` | `Stop::SampleCapReached` |
//! | `cancellation_after_the_first_minimum_keeps_it_and_skips_extra_solves` | `Stop::Cancelled`, preserving the archive and skipping dual recovery |
//! | `cancellation_takes_precedence_over_patience_after_rejection` | cancellation versus `patience = 1`, all six strategy loops |
//! | `cancellation_stops_a_large_mlsl_sample_batch` | cancellation during MLSL sampling |
//! | `ipopt_local_solve_time_limit_resets_for_each_search` | a fresh time budget when reusing the solver across searches |
//! | `ipopt_local_solve_zero_time_limit_cancels_before_any_solve` | zero time budget cancels before any solve |
//! | `already_cancelled_search_skips_the_initial_gradient` | cancellation before the initial objective and gradient evaluations |
//! | `reaching_the_target_takes_precedence_over_cancellation` | target success and bound dual recovery despite cancellation |
//! | `cancellation_keeps_known_zero_duals_for_an_interior_bound_only_minimum` | cancellation preserves known zero bound multipliers |
//! | `kkt_tol_vetoes_a_converged_non_stationary_point` | the gh#983 veto, and `kkt_tol: None` |
//! | `failed_solves_exhaust_patience` | a non-converged solve → reject → patience |
//! | `ipopt_local_solve_puts_the_callers_hook_back` | `IpoptLocalSolve`'s `Drop` |
//! | `honor_original_bounds_is_honoured` | the answer read from `finalize_solution`, projected |
//! | `converged_penalty_solves_are_exact_only_when_unconstrained` | the penalty Hessian of a first solve that converges: unconstrained, constrained, no Hessian |
//! | `a_failed_constrained_penalty_solve_is_retried_exactly` | gh#1423: the exact retry, and its result used |
//! | `a_failed_penalty_solve_is_not_retried_without_an_exact_alternative` | no retry: unconstrained, no Hessian, over 256 variables |
//! | `the_penalty_retry_stays_within_the_solve_budget` | no retry with the budget spent |
//! | `camel_deflation_finds_all_six_on_every_seed` | the exact penalty Hessian, through the IPM |
//! | `on_accept_sees_every_minimum_and_can_abort` | `Hooks::on_accept`, both `ControlFlow` arms |
//! | `a_custom_distance_decides_dedup` | `Hooks::distance` |
//! | `the_trace_records_every_candidate` | `Hooks::trace`, on and off |
//! | `ipopt_local_solve_leaves_the_callers_options_alone` | the adapter's `hessian_approximation` / `mu_strategy` writes, unset and caller-set |
//! | `a_bounded_search_above_256_variables_samples` | box sampling past `sobol_burley`'s 256 dimensions |
//! | `mlsl_repeat_infeasible_landings_do_not_exhaust_patience` | gh#1042 R4c: a repeat infeasible landing under MLSL is not a strike; multistart keeps the strike |
//! | `mlsl_distinct_infeasible_landings_still_exhaust_patience` | R4c's first-hit clause |
//! | `mlsl_repeat_feasible_failures_still_exhaust_patience` | R4c's feasibility test: a feasible failure keeps its strike |
//! | `mlsl_with_nothing_found_counts_every_infeasible_landing` | R4c's empty-archive guard |
//! | `flooding_auto_amplitude_ignores_a_fixed_variable` | gh#1421: a fixed column left out of the curvature |
//! | `flooding_auto_amplitude_skips_a_flat_free_variable` | a free zero-curvature direction skipped |
//! | `flooding_auto_amplitude_reads_constraint_curvature` | gh#1422: linear objective → Lagrangian Hessian, at two scales |
//! | `minima_held_by_a_bound_are_found` | gh#1426: a strongly active bound closes its direction, all six strategies |
//! | `minima_on_a_curved_equality_are_found` | gh#1426: the Lagrangian Hessian on an equality's tangent |
//! | `a_minimum_held_by_an_inequality_is_found` | gh#1426: a strongly active inequality row |
//! | `a_saddle_along_the_constraint_is_rejected` | gh#1426: objective Hessian PSD, Lagrangian indefinite on the tangent |
//! | `a_weakly_active_bound_does_not_hide_a_saddle` | gh#1426: a bound with no multiplier leaves its direction in the test |
//! | `the_minima_do_not_depend_on_the_units` | a problem far from size 1, all six strategies: searched in its own units |
//! | `what_the_caller_gives_and_gets_is_in_the_callers_units` | the same: `psd_tol`, `sigma`, the hooks, the trace, the multipliers |
//! | `an_ordinary_problem_is_searched_as_it_is` | a problem near size 1: the caller's units kept |
//! | `a_well_in_a_plain_keeps_its_units` | slopes near zero almost everywhere, which are no size |

use pounce_algorithm::application::IpoptApplication;
use pounce_common::types::Number;
use pounce_minima::{
    HessianMode, IpoptLocalSolve, LocalOutcome, LocalSolve, Method, MinimaOptions, SolveQuality,
    Stop, find_minima,
};
use pounce_nlp::tnlp::{
    BoundsInfo, IndexStyle, IpoptCq, IpoptData, NlpInfo, Solution, SparsityRequest, StartingPoint,
    TNLP,
};
use pounce_nlp::units_tnlp::{Units, UnitsTnlp};
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::Duration;

/// An unconstrained two-variable model on a box, from plain functions.
struct Box2 {
    f: fn(&[Number]) -> Number,
    g: fn(&[Number]) -> [Number; 2],
    /// Lower triangle `[h00, h10, h11]`.
    h: fn(&[Number]) -> [Number; 3],
    lo: [Number; 2],
    hi: [Number; 2],
    x0: [Number; 2],
}

impl TNLP for Box2 {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        Some(NlpInfo {
            n: 2,
            m: 0,
            nnz_jac_g: 0,
            nnz_h_lag: 3,
            index_style: IndexStyle::C,
        })
    }
    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        b.x_l.copy_from_slice(&self.lo);
        b.x_u.copy_from_slice(&self.hi);
        true
    }
    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        sp.x.copy_from_slice(&self.x0);
        true
    }
    fn eval_f(&mut self, x: &[Number], _new_x: bool) -> Option<Number> {
        Some((self.f)(x))
    }
    fn eval_grad_f(&mut self, x: &[Number], _new_x: bool, g: &mut [Number]) -> bool {
        g.copy_from_slice(&(self.g)(x));
        true
    }
    fn eval_g(&mut self, _x: &[Number], _new_x: bool, _g: &mut [Number]) -> bool {
        true
    }
    fn eval_jac_g(&mut self, _x: Option<&[Number]>, _new_x: bool, _m: SparsityRequest<'_>) -> bool {
        true
    }
    fn eval_h(
        &mut self,
        x: Option<&[Number]>,
        _new_x: bool,
        obj_factor: Number,
        _lambda: Option<&[Number]>,
        _new_lambda: bool,
        mode: SparsityRequest<'_>,
    ) -> bool {
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                irow.copy_from_slice(&[0, 1, 1]);
                jcol.copy_from_slice(&[0, 0, 1]);
            }
            SparsityRequest::Values { values } => {
                let h = (self.h)(x.unwrap());
                for (v, hk) in values.iter_mut().zip(h) {
                    *v = obj_factor * hk;
                }
            }
        }
        true
    }
    fn finalize_solution(&mut self, _sol: Solution<'_>, _d: &IpoptData, _q: &IpoptCq) {}
}

/// Six-hump camel on [-3,3]x[-2,2]: six minima in three symmetric pairs.
fn camel() -> Rc<RefCell<dyn TNLP>> {
    Rc::new(RefCell::new(Box2 {
        f: |z| {
            let (x, y) = (z[0], z[1]);
            4.0 * x * x - 2.1 * x.powi(4) + x.powi(6) / 3.0 + x * y - 4.0 * y * y + 4.0 * y.powi(4)
        },
        g: |z| {
            let (x, y) = (z[0], z[1]);
            [
                8.0 * x - 8.4 * x.powi(3) + 2.0 * x.powi(5) + y,
                x - 8.0 * y + 16.0 * y.powi(3),
            ]
        },
        h: |z| {
            let (x, y) = (z[0], z[1]);
            [
                8.0 - 25.2 * x * x + 10.0 * x.powi(4),
                1.0,
                -8.0 + 48.0 * y * y,
            ]
        },
        lo: [-3.0, -2.0],
        hi: [3.0, 2.0],
        x0: [0.5, 0.5],
    }))
}

const CAMEL_MINIMA: [Number; 3] = [-1.031_628_453_5, -0.215_463_824_4, 2.104_250_310_3];

/// (x-1)^2 + (y+0.5)^2 on [-2,2]^2: one minimum.
fn bowl() -> Rc<RefCell<dyn TNLP>> {
    Rc::new(RefCell::new(Box2 {
        f: |z| (z[0] - 1.0).powi(2) + (z[1] + 0.5).powi(2),
        g: |z| [2.0 * (z[0] - 1.0), 2.0 * (z[1] + 0.5)],
        h: |_| [2.0, 0.0, 2.0],
        lo: [-2.0, -2.0],
        hi: [2.0, 2.0],
        x0: [0.0, 0.0],
    }))
}

fn quiet_app() -> IpoptApplication {
    let mut app = IpoptApplication::new();
    app.options_mut()
        .read_from_str("print_level 0\nsb yes\n", true)
        .unwrap();
    app.initialize().unwrap();
    app
}

fn opts(method: Method, n_minima: usize, max_solves: usize) -> MinimaOptions {
    MinimaOptions {
        method,
        n_minima,
        max_solves: Some(max_solves),
        seed: 0,
        ..MinimaOptions::default()
    }
}

fn run(base: Rc<RefCell<dyn TNLP>>, cfg: &MinimaOptions) -> pounce_minima::MinimaResult {
    let mut app = quiet_app();
    let mut solver = IpoptLocalSolve::new(&mut app);
    find_minima(&base, &mut solver, cfg).expect("search starts")
}

#[test]
fn every_method_returns_only_genuine_camel_minima() {
    for method in [
        Method::Multistart,
        Method::Mlsl,
        Method::Basinhopping,
        Method::Flooding,
        Method::Deflation,
        Method::Tunneling,
    ] {
        let base = camel();
        let r = run(Rc::clone(&base), &opts(method, 6, 30));
        assert!(!r.minima.is_empty(), "{method:?}: nothing found");
        for mn in &r.minima {
            assert!(
                CAMEL_MINIMA.iter().any(|v| (mn.objective - v).abs() < 1e-6),
                "{method:?}: {} is not a camel minimum value",
                mn.objective
            );
            let mut g = [0.0; 2];
            base.borrow_mut().eval_grad_f(&mn.x, true, &mut g);
            assert!(g.iter().all(|v| v.abs() < 1e-5), "{method:?}: grad {g:?}");
        }
        for w in r.minima.windows(2) {
            assert!(w[0].objective <= w[1].objective, "{method:?}: not ranked");
        }
        assert_eq!(r.n_kkt_rejected, 0, "{method:?}");
    }
}

#[test]
fn multistart_reaches_the_target() {
    let r = run(camel(), &opts(Method::Multistart, 6, 30));
    assert_eq!(r.stop, Stop::TargetReached);
    assert_eq!(r.minima.len(), 6);
    assert_eq!(r.scale, vec![6.0, 4.0]);
}

#[test]
fn a_single_minimum_converges() {
    let r = run(bowl(), &opts(Method::Multistart, 3, 30));
    assert_eq!(r.stop, Stop::Converged);
    assert_eq!(r.minima.len(), 1);
    assert!((r.minima[0].x[0] - 1.0).abs() < 1e-6);
    assert!((r.minima[0].x[1] + 0.5).abs() < 1e-6);
    // One accept, then `patience` (default 8) empty solves.
    assert_eq!(r.n_solves, 1 + MinimaOptions::default().patience);
}

#[test]
fn the_solve_budget_stops_the_search() {
    let r = run(camel(), &opts(Method::Multistart, 6, 3));
    assert_eq!(r.stop, Stop::BudgetExhausted);
    assert_eq!(r.n_solves, 3);
}

#[test]
fn mlsl_sample_cap_stops_the_search() {
    // A huge critical radius rejects every sample, so no solve after the
    // first is spent and only the sample cap can stop the run.
    let cfg = MinimaOptions {
        gamma: Some(100.0),
        samples_per_round: Some(4),
        ..opts(Method::Mlsl, 6, 5)
    };
    let r = run(camel(), &cfg);
    assert_eq!(r.stop, Stop::SampleCapReached);
    assert_eq!(r.n_solves, 1);
}

/// A `LocalSolve` that returns each problem's own start as its answer, with
/// scripted convergence and residual.
struct Scripted {
    converged: bool,
    dual_inf: Number,
    calls: usize,
}

impl LocalSolve for Scripted {
    fn solve(&mut self, problem: Rc<RefCell<dyn TNLP>>, _mode: HessianMode) -> LocalOutcome {
        self.calls += 1;
        let n = problem.borrow_mut().get_nlp_info().unwrap().n as usize;
        let mut x = vec![0.0; n];
        let (mut zl, mut zu, mut lam) = (vec![0.0; n], vec![0.0; n], vec![]);
        problem.borrow_mut().get_starting_point(StartingPoint {
            init_x: true,
            x: &mut x,
            init_z: false,
            z_l: &mut zl,
            z_u: &mut zu,
            init_lambda: false,
            lambda: &mut lam,
        });
        LocalOutcome {
            converged: self.converged,
            x: if self.converged { x } else { Vec::new() },
            lambda: Vec::new(),
            z_l: Vec::new(),
            z_u: Vec::new(),
            quality: SolveQuality {
                unscaled_dual_inf: self.dual_inf,
                unscaled_dual_scale: 1.0,
                start_obj_grad_max: Number::NAN,
            },
        }
    }
}

/// A solver that converges at a fixed point (or the problem's start) and asks
/// the search to cancel after a scripted number of solves or `should_stop`
/// polls.
struct Cancelling {
    x: Option<Vec<Number>>,
    solves: Cell<usize>,
    polls: Cell<usize>,
    stop_after_solves: Option<usize>,
    stop_after_polls: Option<usize>,
    external_cancel: Option<Rc<Cell<bool>>>,
}

impl Cancelling {
    fn new(x: Option<Vec<Number>>) -> Self {
        Self {
            x,
            solves: Cell::new(0),
            polls: Cell::new(0),
            stop_after_solves: None,
            stop_after_polls: None,
            external_cancel: None,
        }
    }

    fn cancelled(&self) -> bool {
        self.external_cancel.as_ref().is_some_and(|flag| flag.get())
            || self
                .stop_after_solves
                .is_some_and(|n| self.solves.get() >= n)
            || self.stop_after_polls.is_some_and(|n| self.polls.get() >= n)
    }
}

impl LocalSolve for Cancelling {
    fn solve(&mut self, problem: Rc<RefCell<dyn TNLP>>, _mode: HessianMode) -> LocalOutcome {
        self.solves.set(self.solves.get() + 1);
        let x = match &self.x {
            Some(x) => x.clone(),
            None => {
                let mut x = vec![0.0; 2];
                let (mut zl, mut zu, mut lam) = (vec![0.0; 2], vec![0.0; 2], vec![]);
                problem.borrow_mut().get_starting_point(StartingPoint {
                    init_x: true,
                    x: &mut x,
                    init_z: false,
                    z_l: &mut zl,
                    z_u: &mut zu,
                    init_lambda: false,
                    lambda: &mut lam,
                });
                x
            }
        };
        LocalOutcome {
            converged: true,
            x,
            lambda: Vec::new(),
            z_l: Vec::new(),
            z_u: Vec::new(),
            quality: SolveQuality::default(),
        }
    }

    fn should_stop(&self) -> bool {
        self.cancelled()
    }
}

/// `IpoptLocalSolve` with a cancellation flag that trips after a scripted
/// number of solves.
struct CancelAfter<'a> {
    inner: IpoptLocalSolve<'a>,
    stop_after: usize,
    solves: usize,
}

impl LocalSolve for CancelAfter<'_> {
    fn solve(&mut self, problem: Rc<RefCell<dyn TNLP>>, mode: HessianMode) -> LocalOutcome {
        self.solves += 1;
        self.inner.solve(problem, mode)
    }

    fn should_stop(&self) -> bool {
        self.solves >= self.stop_after
    }
}

/// Forwards to `inner` and counts objective / gradient evaluations.
struct CountingTnlp {
    inner: Rc<RefCell<dyn TNLP>>,
    evals: Rc<Cell<usize>>,
    grad_evals: Rc<Cell<usize>>,
    cancel_at: usize,
    cancelled: Rc<Cell<bool>>,
}

impl TNLP for CountingTnlp {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        self.inner.borrow_mut().get_nlp_info()
    }

    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        self.inner.borrow_mut().get_bounds_info(b)
    }

    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        self.inner.borrow_mut().get_starting_point(sp)
    }

    fn eval_f(&mut self, x: &[Number], new_x: bool) -> Option<Number> {
        let f = self.inner.borrow_mut().eval_f(x, new_x);
        let n = self.evals.get() + 1;
        self.evals.set(n);
        if n >= self.cancel_at {
            self.cancelled.set(true);
        }
        f
    }

    fn eval_grad_f(&mut self, x: &[Number], new_x: bool, g: &mut [Number]) -> bool {
        self.grad_evals.set(self.grad_evals.get() + 1);
        self.inner.borrow_mut().eval_grad_f(x, new_x, g)
    }

    fn eval_g(&mut self, x: &[Number], new_x: bool, g: &mut [Number]) -> bool {
        self.inner.borrow_mut().eval_g(x, new_x, g)
    }

    fn eval_jac_g(&mut self, x: Option<&[Number]>, new_x: bool, m: SparsityRequest<'_>) -> bool {
        self.inner.borrow_mut().eval_jac_g(x, new_x, m)
    }

    fn eval_h(
        &mut self,
        x: Option<&[Number]>,
        new_x: bool,
        obj_factor: Number,
        lambda: Option<&[Number]>,
        new_lambda: bool,
        mode: SparsityRequest<'_>,
    ) -> bool {
        self.inner
            .borrow_mut()
            .eval_h(x, new_x, obj_factor, lambda, new_lambda, mode)
    }

    fn finalize_solution(&mut self, sol: Solution<'_>, d: &IpoptData, q: &IpoptCq) {
        self.inner.borrow_mut().finalize_solution(sol, d, q)
    }
}

fn mlsl_cancellation_cfg() -> MinimaOptions {
    MinimaOptions {
        method: Method::Mlsl,
        n_minima: 6,
        max_solves: Some(10_000),
        samples_per_round: Some(10_000),
        gamma: Some(1e10),
        kkt_tol: None,
        ..MinimaOptions::default()
    }
}

#[test]
fn cancellation_after_the_first_minimum_keeps_it_and_skips_extra_solves() {
    let mut solver = Cancelling::new(Some(vec![0.0, 0.3]));
    solver.stop_after_solves = Some(1);
    let r = find_minima(&bound_active(), &mut solver, &mlsl_cancellation_cfg()).unwrap();
    assert_eq!(r.stop, Stop::Cancelled);
    assert_eq!(r.stop.as_str(), "cancelled");
    assert_eq!(r.n_solves, 1);
    assert_eq!(r.minima.len(), 1);
    assert_eq!(r.minima[0].x, vec![0.0, 0.3]);
    assert_eq!(solver.solves.get(), 1);
    assert!(r.minima[0].z_l.is_empty());
}

#[test]
fn cancellation_takes_precedence_over_patience_after_rejection() {
    for method in [
        Method::Multistart,
        Method::Mlsl,
        Method::Basinhopping,
        Method::Flooding,
        Method::Deflation,
        Method::Tunneling,
    ] {
        for cancelled in [false, true] {
            let mut solver = Cancelling::new(Some(vec![3.0, 3.0]));
            solver.stop_after_solves = cancelled.then_some(1);
            let cfg = MinimaOptions {
                patience: 1,
                ..opts(method, 1, 4)
            };
            let r = find_minima(&bowl(), &mut solver, &cfg).unwrap();
            let expected = if cancelled {
                Stop::Cancelled
            } else {
                Stop::Converged
            };
            assert_eq!(r.stop, expected, "{method:?}, cancelled={cancelled}");
            assert_eq!(r.n_solves, 1);
            assert!(r.minima.is_empty());
            assert_eq!(solver.solves.get(), 1);
        }
    }
}

#[test]
fn cancellation_stops_a_large_mlsl_sample_batch() {
    let cancelled = Rc::new(Cell::new(false));
    let evals = Rc::new(Cell::new(0));
    let grad_evals = Rc::new(Cell::new(0));
    let base: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(CountingTnlp {
        inner: bowl(),
        evals: Rc::clone(&evals),
        grad_evals,
        cancel_at: 3,
        cancelled: Rc::clone(&cancelled),
    }));

    let mut solver = Cancelling::new(None);
    solver.external_cancel = Some(cancelled);
    let r = find_minima(&base, &mut solver, &mlsl_cancellation_cfg()).unwrap();
    assert_eq!(r.stop, Stop::Cancelled);
    assert_eq!(r.n_solves, 1);
    assert_eq!(r.minima.len(), 1);
    assert_eq!(solver.solves.get(), 1);
    assert_eq!(evals.get(), 3);
}

#[test]
fn ipopt_local_solve_time_limit_resets_for_each_search() {
    let mut app = quiet_app();
    let mut solver = IpoptLocalSolve::new(&mut app).with_time_limit(Duration::from_millis(200));
    let base = bowl();
    let mut cfg = opts(Method::Multistart, 1, 4);

    let first = find_minima(&base, &mut solver, &cfg).unwrap();
    assert_eq!(first.stop, Stop::TargetReached);
    assert_eq!(first.minima.len(), 1);
    assert_eq!(first.n_solves, 1);

    std::thread::sleep(Duration::from_millis(300));
    assert!(
        solver.should_stop(),
        "the first search's budget has expired"
    );

    cfg.seed = 1;
    let second = find_minima(&base, &mut solver, &cfg).unwrap();
    assert_eq!(second.stop, Stop::TargetReached);
    assert_eq!(second.minima.len(), 1);
    assert_eq!(second.n_solves, 1);
}

#[test]
fn ipopt_local_solve_zero_time_limit_cancels_before_any_solve() {
    let mut app = quiet_app();
    let mut solver = IpoptLocalSolve::new(&mut app).with_time_limit(Duration::ZERO);
    let r = find_minima(&bowl(), &mut solver, &opts(Method::Multistart, 1, 4)).unwrap();
    assert_eq!(r.stop, Stop::Cancelled);
    assert_eq!(r.n_solves, 0);
    assert!(r.minima.is_empty());
}

#[test]
fn already_cancelled_search_skips_the_initial_gradient() {
    let cancelled = Rc::new(Cell::new(true));
    let evals = Rc::new(Cell::new(0));
    let grad_evals = Rc::new(Cell::new(0));
    let base: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(CountingTnlp {
        inner: bowl(),
        evals: Rc::clone(&evals),
        grad_evals: Rc::clone(&grad_evals),
        cancel_at: usize::MAX,
        cancelled: Rc::clone(&cancelled),
    }));

    let mut solver = Cancelling::new(None);
    solver.external_cancel = Some(cancelled);
    let r = find_minima(&base, &mut solver, &opts(Method::Multistart, 1, 4)).unwrap();
    assert_eq!(r.stop, Stop::Cancelled);
    assert_eq!(r.n_solves, 0);
    assert!(r.minima.is_empty());
    assert_eq!(solver.solves.get(), 0);
    assert_eq!(evals.get(), 0);
    assert_eq!(grad_evals.get(), 0);
}

#[test]
fn reaching_the_target_takes_precedence_over_cancellation() {
    let mut app = quiet_app();
    let mut solver = CancelAfter {
        inner: IpoptLocalSolve::new(&mut app),
        stop_after: 1,
        solves: 0,
    };
    let r = find_minima(
        &bound_active(),
        &mut solver,
        &opts(Method::Multistart, 1, 4),
    )
    .unwrap();
    assert_eq!(r.stop, Stop::TargetReached);
    assert_eq!(r.n_solves, 1);
    assert_eq!(r.minima.len(), 1);
    assert_eq!(solver.solves, 2);
    let z_l = &r.minima[0].z_l;
    assert_eq!(z_l.len(), 2);
    assert!((z_l[0] - 2.0).abs() < 1e-6, "{z_l:?}");
    assert!(z_l[1].abs() < 1e-6, "{z_l:?}");
}

#[test]
fn cancellation_keeps_known_zero_duals_for_an_interior_bound_only_minimum() {
    let mut solver = Cancelling::new(Some(vec![1.0, -0.5]));
    solver.stop_after_solves = Some(1);
    let r = find_minima(&bowl(), &mut solver, &mlsl_cancellation_cfg()).unwrap();
    assert_eq!(r.stop, Stop::Cancelled);
    assert_eq!(r.n_solves, 1);
    assert_eq!(r.minima.len(), 1);
    assert_eq!(solver.solves.get(), 1);
    assert_eq!(r.minima[0].z_l, vec![0.0, 0.0]);
    assert_eq!(r.minima[0].z_u, vec![0.0, 0.0]);
}

#[test]
fn kkt_tol_vetoes_a_converged_non_stationary_point() {
    // Every "solution" is the start, with residual 0.5 against a bound of
    // 1e-4 * max(1, |grad f(x0)| = 2, 1) = 2e-4.
    let cfg = opts(Method::Multistart, 3, 6);
    let mut solver = Scripted {
        converged: true,
        dual_inf: 0.5,
        calls: 0,
    };
    let r = find_minima(&bowl(), &mut solver, &cfg).unwrap();
    assert!(r.minima.is_empty());
    assert_eq!(r.n_kkt_rejected, r.n_solves);
    assert_eq!(r.n_solves, 6);

    // The same answers with the veto off are archived (the bowl is convex,
    // so the saddle check passes them).
    let cfg = MinimaOptions {
        kkt_tol: None,
        ..cfg
    };
    let mut solver = Scripted {
        converged: true,
        dual_inf: 0.5,
        calls: 0,
    };
    let r = find_minima(&bowl(), &mut solver, &cfg).unwrap();
    assert_eq!(r.n_kkt_rejected, 0);
    assert!(!r.minima.is_empty());
}

#[test]
fn failed_solves_exhaust_patience() {
    let cfg = opts(Method::Multistart, 3, 100);
    let mut solver = Scripted {
        converged: false,
        dual_inf: Number::NAN,
        calls: 0,
    };
    let r = find_minima(&bowl(), &mut solver, &cfg).unwrap();
    assert_eq!(r.stop, Stop::Converged);
    assert!(r.minima.is_empty());
    assert_eq!(r.n_solves, cfg.patience);
    // No dual-recovery solves: nothing was accepted.
    assert_eq!(solver.calls, cfg.patience);
}

#[test]
fn ipopt_local_solve_puts_the_callers_hook_back() {
    let fired = Rc::new(Cell::new(0usize));
    let mut app = quiet_app();
    let f = Rc::clone(&fired);
    app.set_on_converged(Box::new(move |_, _, _, _| f.set(f.get() + 1)));
    {
        let mut solver = IpoptLocalSolve::new(&mut app);
        let _ = find_minima(&bowl(), &mut solver, &opts(Method::Multistart, 1, 2)).unwrap();
    }
    // The caller's hook did not see the search's solves...
    assert_eq!(fired.get(), 0);
    // ...and is back in place for the caller's own.
    let _ = app.optimize_tnlp(bowl());
    assert_eq!(fired.get(), 1);
}

/// (x+1)^2 + (y-0.3)^2 on [0,2]x[-1,1]: the minimum binds x >= 0.
fn bound_active() -> Rc<RefCell<dyn TNLP>> {
    Rc::new(RefCell::new(Box2 {
        f: |z| (z[0] + 1.0).powi(2) + (z[1] - 0.3).powi(2),
        g: |z| [2.0 * (z[0] + 1.0), 2.0 * (z[1] - 0.3)],
        h: |_| [2.0, 0.0, 2.0],
        lo: [0.0, -1.0],
        hi: [2.0, 1.0],
        x0: [1.0, 0.0],
    }))
}

fn bound_active_x(extra_options: &str) -> Number {
    let mut app = IpoptApplication::new();
    app.options_mut()
        .read_from_str(&format!("print_level 0\nsb yes\n{extra_options}"), true)
        .unwrap();
    app.initialize().unwrap();
    let mut solver = IpoptLocalSolve::new(&mut app);
    let r = find_minima(
        &bound_active(),
        &mut solver,
        &opts(Method::Multistart, 1, 4),
    )
    .unwrap();
    assert_eq!(r.minima.len(), 1);
    r.minima[0].x[0]
}

/// The answer is the `finalize_solution` payload, so `honor_original_bounds`
/// is honoured. Reading the algorithm's iterate (the on-converged hook this
/// replaced) returned the relaxed point either way.
#[test]
fn honor_original_bounds_is_honoured() {
    // The premise: without the option the reported point sits past the bound
    // by the bound relaxation, so this fixture reaches the projection branch.
    let relaxed = bound_active_x("");
    assert!(relaxed < 0.0 && relaxed > -1e-6, "relaxed x = {relaxed:e}");
    let projected = bound_active_x("honor_original_bounds yes\n");
    assert_eq!(projected, 0.0);
}

/// Records the Hessian mode of every *penalty* solve — one whose objective
/// differs from the base problem's at a probe point — and converges at the
/// start, except for penalty solves in the mode `fails`.
struct ModeRecorder {
    base: Rc<RefCell<dyn TNLP>>,
    modes: Vec<HessianMode>,
    fails: Option<HessianMode>,
}

impl LocalSolve for ModeRecorder {
    fn solve(&mut self, problem: Rc<RefCell<dyn TNLP>>, mode: HessianMode) -> LocalOutcome {
        let n = self.base.borrow_mut().get_nlp_info().unwrap().n as usize;
        let mut probe = vec![0.0; n];
        probe[..2].copy_from_slice(&[0.37, -0.21]);
        let f = problem.borrow_mut().eval_f(&probe, true);
        let penalty = f != self.base.borrow_mut().eval_f(&probe, true);
        if penalty {
            self.modes.push(mode);
        }
        let mut inner = Scripted {
            converged: !(penalty && self.fails == Some(mode)),
            dual_inf: 0.0,
            calls: 0,
        };
        inner.solve(problem, mode)
    }
}

/// `inner` with one extra, slack linear row `-100 <= x0 + x1 <= 100`, or
/// with its Hessian hidden (`nnz_h_lag = 0`).
struct Variant {
    inner: Box2,
    with_row: bool,
    hide_hessian: bool,
}

impl TNLP for Variant {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        let mut i = self.inner.get_nlp_info()?;
        if self.with_row {
            i.m = 1;
            i.nnz_jac_g = 2;
        }
        if self.hide_hessian {
            i.nnz_h_lag = 0;
        }
        Some(i)
    }
    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        b.x_l.copy_from_slice(&self.inner.lo);
        b.x_u.copy_from_slice(&self.inner.hi);
        if self.with_row {
            b.g_l[0] = -100.0;
            b.g_u[0] = 100.0;
        }
        true
    }
    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        self.inner.get_starting_point(sp)
    }
    fn eval_f(&mut self, x: &[Number], new_x: bool) -> Option<Number> {
        self.inner.eval_f(x, new_x)
    }
    fn eval_grad_f(&mut self, x: &[Number], new_x: bool, g: &mut [Number]) -> bool {
        self.inner.eval_grad_f(x, new_x, g)
    }
    fn eval_g(&mut self, x: &[Number], _new_x: bool, g: &mut [Number]) -> bool {
        if self.with_row {
            g[0] = x[0] + x[1];
        }
        true
    }
    fn eval_jac_g(&mut self, _x: Option<&[Number]>, _new_x: bool, m: SparsityRequest<'_>) -> bool {
        match m {
            SparsityRequest::Structure { irow, jcol } => {
                irow.copy_from_slice(&[0, 0][..irow.len()]);
                jcol.copy_from_slice(&[0, 1][..jcol.len()]);
            }
            SparsityRequest::Values { values } => values.fill(1.0),
        }
        true
    }
    fn eval_h(
        &mut self,
        x: Option<&[Number]>,
        new_x: bool,
        of: Number,
        l: Option<&[Number]>,
        nl: bool,
        mode: SparsityRequest<'_>,
    ) -> bool {
        self.inner.eval_h(x, new_x, of, l, nl, mode)
    }
    fn finalize_solution(&mut self, _sol: Solution<'_>, _d: &IpoptData, _q: &IpoptCq) {}
}

fn bowl_box2() -> Box2 {
    Box2 {
        f: |z| (z[0] - 1.0).powi(2) + (z[1] + 0.5).powi(2),
        g: |z| [2.0 * (z[0] - 1.0), 2.0 * (z[1] + 0.5)],
        h: |_| [2.0, 0.0, 2.0],
        lo: [-2.0, -2.0],
        hi: [2.0, 2.0],
        x0: [0.0, 0.0],
    }
}

/// `n` variables, `Σ x²` under one slack row on `x0`: a constrained problem
/// with a Hessian, of any size.
struct WideBowl(usize);

impl TNLP for WideBowl {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        Some(NlpInfo {
            n: self.0 as i32,
            m: 1,
            nnz_jac_g: 1,
            nnz_h_lag: self.0 as i32,
            index_style: IndexStyle::C,
        })
    }
    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        b.x_l.fill(-2.0);
        b.x_u.fill(2.0);
        b.g_l[0] = -100.0;
        b.g_u[0] = 100.0;
        true
    }
    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        sp.x.fill(0.0);
        true
    }
    fn eval_f(&mut self, x: &[Number], _new_x: bool) -> Option<Number> {
        Some(x.iter().map(|v| v * v).sum())
    }
    fn eval_grad_f(&mut self, x: &[Number], _new_x: bool, g: &mut [Number]) -> bool {
        for (g, x) in g.iter_mut().zip(x) {
            *g = 2.0 * x;
        }
        true
    }
    fn eval_g(&mut self, x: &[Number], _new_x: bool, g: &mut [Number]) -> bool {
        g[0] = x[0];
        true
    }
    fn eval_jac_g(&mut self, _x: Option<&[Number]>, _new_x: bool, m: SparsityRequest<'_>) -> bool {
        match m {
            SparsityRequest::Structure { irow, jcol } => {
                irow[0] = 0;
                jcol[0] = 0;
            }
            SparsityRequest::Values { values } => values[0] = 1.0,
        }
        true
    }
    fn eval_h(
        &mut self,
        _x: Option<&[Number]>,
        _new_x: bool,
        of: Number,
        _l: Option<&[Number]>,
        _nl: bool,
        mode: SparsityRequest<'_>,
    ) -> bool {
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                for i in 0..self.0 {
                    irow[i] = i as i32;
                    jcol[i] = i as i32;
                }
            }
            SparsityRequest::Values { values } => values.fill(2.0 * of),
        }
        true
    }
    fn finalize_solution(&mut self, _sol: Solution<'_>, _d: &IpoptData, _q: &IpoptCq) {}
}

fn variant(with_row: bool, hide_hessian: bool) -> Rc<RefCell<dyn TNLP>> {
    Rc::new(RefCell::new(Variant {
        inner: bowl_box2(),
        with_row,
        hide_hessian,
    }))
}

/// The modes the penalty solves of `method` asked for, with those in the mode
/// `fails` not converging, and the number of solves counted.
fn penalty_modes(
    base: Rc<RefCell<dyn TNLP>>,
    method: Method,
    fails: Option<HessianMode>,
    max_solves: usize,
) -> (Vec<HessianMode>, usize) {
    let cfg = MinimaOptions {
        kkt_tol: None,
        ..opts(method, 3, max_solves)
    };
    let mut rec = ModeRecorder {
        base: Rc::clone(&base),
        modes: Vec::new(),
        fails,
    };
    let r = find_minima(&base, &mut rec, &cfg).unwrap();
    assert!(!rec.modes.is_empty(), "no penalty solve was reached");
    (rec.modes, r.n_solves)
}

/// A penalty solve that converges the first time is exact when the problem is
/// unconstrained (or bound-only) and has a Hessian, else quasi-Newton.
#[test]
fn converged_penalty_solves_are_exact_only_when_unconstrained() {
    for method in [Method::Flooding, Method::Deflation] {
        let all = |base, want| {
            let (modes, _) = penalty_modes(base, method, None, 5);
            assert!(modes.iter().all(|&m| m == want), "{method:?}: {modes:?}");
        };
        all(variant(false, false), HessianMode::Exact);
        all(variant(true, false), HessianMode::QuasiNewton);
        all(variant(false, true), HessianMode::QuasiNewton);
    }
}

/// gh#1423: on a constrained problem a penalty solve that fails under L-BFGS
/// is run again with the exact Hessian, and that outcome is the one used: it
/// converges, so it is polished, and the solve after a retry is never another
/// retry.
#[test]
fn a_failed_constrained_penalty_solve_is_retried_exactly() {
    use HessianMode::{Exact, QuasiNewton};
    for method in [Method::Flooding, Method::Deflation] {
        let fails = Some(QuasiNewton);
        // Solve 1 is the clean start; 2 and 3 the escape and its retry; 4 the
        // polish of the retry's point, which only a converged escape gets.
        let (modes, n) = penalty_modes(variant(true, false), method, fails, 4);
        assert_eq!((modes, n), (vec![QuasiNewton, Exact], 4), "{method:?}");
    }
}

/// No retry where the exact Hessian was already used, does not exist, or is
/// too large to form densely.
#[test]
fn a_failed_penalty_solve_is_not_retried_without_an_exact_alternative() {
    use HessianMode::{Exact, QuasiNewton};
    let wide = |n| -> Rc<RefCell<dyn TNLP>> { Rc::new(RefCell::new(WideBowl(n))) };
    for (base, mode, retried) in [
        (variant(false, false), Exact, false),
        (variant(true, true), QuasiNewton, false),
        (wide(257), QuasiNewton, false),
        (wide(256), QuasiNewton, true),
    ] {
        let (modes, _) = penalty_modes(base, Method::Deflation, Some(mode), 5);
        assert_eq!(modes.iter().any(|&m| m != mode), retried, "{modes:?}");
    }
}

/// The retry is a counted solve: with the budget spent on the first attempt
/// there is none.
#[test]
fn the_penalty_retry_stays_within_the_solve_budget() {
    let fails = Some(HessianMode::QuasiNewton);
    let (modes, n) = penalty_modes(variant(true, false), Method::Deflation, fails, 2);
    assert_eq!((modes, n), (vec![HessianMode::QuasiNewton], 2));
}

/// The measurement behind the unconstrained choice, pinned: camel deflation finds all six
/// minima on every seed 0-9 with the exact penalty Hessian (1 of 10 under
/// L-BFGS).
#[test]
fn camel_deflation_finds_all_six_on_every_seed() {
    for seed in 0..10 {
        let cfg = MinimaOptions {
            seed,
            ..opts(Method::Deflation, 6, 30)
        };
        let r = run(camel(), &cfg);
        assert_eq!(r.minima.len(), 6, "seed {seed}: {:?}", r.stop);
    }
}

#[test]
fn on_accept_sees_every_minimum_and_can_abort() {
    use pounce_minima::{Hooks, find_minima_with};
    use std::ops::ControlFlow;
    // Sees every accept, in order, with the archived (x, f).
    let mut seen: Vec<(Vec<Number>, Number)> = Vec::new();
    let mut cb = |x: &[Number], f: Number| {
        seen.push((x.to_vec(), f));
        ControlFlow::Continue(())
    };
    let mut app = quiet_app();
    let mut solver = IpoptLocalSolve::new(&mut app);
    let cfg = opts(Method::Multistart, 6, 30);
    let hooks = Hooks {
        on_accept: Some(&mut cb),
        ..Hooks::default()
    };
    let r = find_minima_with(&camel(), &mut solver, &cfg, hooks).unwrap();
    assert_eq!(seen.len(), r.minima.len());
    for (x, f) in &seen {
        assert!(r.minima.iter().any(|m| &m.x == x && m.objective == *f));
    }

    // Break on the second accept ends the search there.
    let mut n = 0;
    let mut stop_at_two = |_: &[Number], _: Number| {
        n += 1;
        if n == 2 {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    };
    let hooks = Hooks {
        on_accept: Some(&mut stop_at_two),
        ..Hooks::default()
    };
    let r = find_minima_with(&camel(), &mut solver, &cfg, hooks).unwrap();
    assert_eq!(r.stop, Stop::Aborted);
    assert_eq!(r.minima.len(), 2);
}

#[test]
fn a_custom_distance_decides_dedup() {
    use pounce_minima::{Hooks, find_minima_with};
    // Everything is "the same point": only the first minimum is new.
    let mut same = |_: &[Number], _: &[Number]| 0.0;
    let mut app = quiet_app();
    let mut solver = IpoptLocalSolve::new(&mut app);
    let cfg = opts(Method::Multistart, 6, 30);
    let hooks = Hooks {
        distance: Some(&mut same),
        ..Hooks::default()
    };
    let r = find_minima_with(&camel(), &mut solver, &cfg, hooks).unwrap();
    assert_eq!(r.minima.len(), 1);
    assert_eq!(r.stop, Stop::Converged);
}

#[test]
fn the_trace_records_every_candidate() {
    use pounce_minima::{Hooks, find_minima_with};
    let mut app = quiet_app();
    let mut solver = IpoptLocalSolve::new(&mut app);
    let cfg = opts(Method::Multistart, 6, 30);
    let r = find_minima(&camel(), &mut solver, &cfg).unwrap();
    assert!(r.trace.is_empty(), "off by default");
    let hooks = Hooks {
        trace: true,
        ..Hooks::default()
    };
    let r = find_minima_with(&camel(), &mut solver, &cfg, hooks).unwrap();
    // Multistart: one candidate per solve, no polish solves.
    assert_eq!(r.trace.len(), r.n_solves);
    assert_eq!(
        r.trace.iter().filter(|t| t.accepted).count(),
        r.minima.len()
    );
    for (k, t) in r.trace.iter().enumerate() {
        assert!(!t.accepted || t.success, "entry {k}");
        assert!(t.f.is_finite() || t.x.is_empty(), "entry {k}");
    }
    // n_found counts the archive before each entry.
    let mut found = 0;
    for t in &r.trace {
        assert_eq!(t.n_found, found);
        found += usize::from(t.accepted);
    }
}

/// The adapter's per-solve option writes are its own: the caller's option
/// table reads the same afterwards — `hessian_approximation`, which every
/// solve sets, and `mu_strategy`, which quasi-Newton solves pin — whether the
/// caller had left each unset or set it.
#[test]
fn ipopt_local_solve_leaves_the_callers_options_alone() {
    for preset in [None, Some(("adaptive", "limited-memory"))] {
        let mut app = quiet_app();
        if let Some((mu, hess)) = preset {
            let o = app.options_mut();
            o.set_string_value("mu_strategy", mu, true, true).unwrap();
            o.set_string_value("hessian_approximation", hess, true, true)
                .unwrap();
        }
        {
            let mut solver = IpoptLocalSolve::new(&mut app);
            // Tunneling reaches both modes: clean solves and L-BFGS tunnels.
            let cfg = opts(Method::Tunneling, 3, 8);
            let _ = find_minima(&camel(), &mut solver, &cfg).unwrap();
        }
        for (key, want) in [
            ("mu_strategy", preset.map(|p| p.0)),
            ("hessian_approximation", preset.map(|p| p.1)),
        ] {
            let (v, set) = app.options().get_string_value(key, "").unwrap();
            match want {
                None => assert!(!set, "{key} left set to {v}"),
                Some(w) => assert!(set && v == w, "caller's {key} {w} became {v}"),
            }
        }
    }
}

/// A box of more than 256 variables — `sobol_burley`'s dimension count —
/// samples without panicking (it panicked on the first sampled start).
#[test]
fn a_bounded_search_above_256_variables_samples() {
    let n = 300;
    let base: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(Wide { n }));
    let cfg = MinimaOptions {
        kkt_tol: None,
        ..opts(Method::Multistart, 3, 3)
    };
    let mut solver = ScriptedN { n };
    let r = find_minima(&base, &mut solver, &cfg).unwrap();
    assert_eq!(r.n_solves, 3);
    // Every start the sampler drew is inside the box.
    assert!(
        r.minima
            .iter()
            .all(|m| m.x.iter().all(|v| (-1.0..=1.0).contains(v)))
    );
}

/// sum (x_i - 0.1)^2 on [-1, 1]^n.
struct Wide {
    n: usize,
}

impl TNLP for Wide {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        Some(NlpInfo {
            n: self.n as i32,
            m: 0,
            nnz_jac_g: 0,
            nnz_h_lag: self.n as i32,
            index_style: IndexStyle::C,
        })
    }
    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        b.x_l.fill(-1.0);
        b.x_u.fill(1.0);
        true
    }
    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        sp.x.fill(0.0);
        true
    }
    fn eval_f(&mut self, x: &[Number], _new_x: bool) -> Option<Number> {
        Some(x.iter().map(|v| (v - 0.1).powi(2)).sum())
    }
    fn eval_grad_f(&mut self, x: &[Number], _new_x: bool, g: &mut [Number]) -> bool {
        for (gi, xi) in g.iter_mut().zip(x) {
            *gi = 2.0 * (xi - 0.1);
        }
        true
    }
    fn eval_g(&mut self, _x: &[Number], _new_x: bool, _g: &mut [Number]) -> bool {
        true
    }
    fn eval_jac_g(&mut self, _x: Option<&[Number]>, _new_x: bool, _m: SparsityRequest<'_>) -> bool {
        true
    }
    fn eval_h(
        &mut self,
        _x: Option<&[Number]>,
        _new_x: bool,
        of: Number,
        _l: Option<&[Number]>,
        _nl: bool,
        mode: SparsityRequest<'_>,
    ) -> bool {
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                for i in 0..self.n {
                    irow[i] = i as i32;
                    jcol[i] = i as i32;
                }
            }
            SparsityRequest::Values { values } => values.fill(2.0 * of),
        }
        true
    }
    fn finalize_solution(&mut self, _sol: Solution<'_>, _d: &IpoptData, _q: &IpoptCq) {}
}

/// `Scripted` for any `n`: converges at the start it is handed.
struct ScriptedN {
    n: usize,
}

impl LocalSolve for ScriptedN {
    fn solve(&mut self, problem: Rc<RefCell<dyn TNLP>>, _mode: HessianMode) -> LocalOutcome {
        let mut x = vec![0.0; self.n];
        let (mut zl, mut zu, mut lam) = (vec![0.0; self.n], vec![0.0; self.n], vec![]);
        problem.borrow_mut().get_starting_point(StartingPoint {
            init_x: true,
            x: &mut x,
            init_z: false,
            z_l: &mut zl,
            z_u: &mut zu,
            init_lambda: false,
            lambda: &mut lam,
        });
        LocalOutcome {
            converged: true,
            x,
            lambda: Vec::new(),
            z_l: Vec::new(),
            z_u: Vec::new(),
            quality: SolveQuality::default(),
        }
    }
}

/// gh#1042 R4c fixture: `f ≡ 0` on `[-1,1]²` with one row
/// `-1.5 <= x0 + x1 <= 1.5` and no Hessian. A constant objective gives no
/// sample a strictly better neighbour, so MLSL launches every pooled sample
/// that is not near an archived minimum — the launches are the sampler's
/// draws, and the scripted solver decides where each one lands.
struct Pinned;

impl TNLP for Pinned {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        Some(NlpInfo {
            n: 2,
            m: 1,
            nnz_jac_g: 2,
            nnz_h_lag: 0,
            index_style: IndexStyle::C,
        })
    }
    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        b.x_l.copy_from_slice(&[-1.0, -1.0]);
        b.x_u.copy_from_slice(&[1.0, 1.0]);
        b.g_l[0] = -1.5;
        b.g_u[0] = 1.5;
        true
    }
    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        sp.x.copy_from_slice(&PINNED_X0);
        true
    }
    fn eval_f(&mut self, _x: &[Number], _new_x: bool) -> Option<Number> {
        Some(0.0)
    }
    fn eval_grad_f(&mut self, _x: &[Number], _new_x: bool, g: &mut [Number]) -> bool {
        g.fill(0.0);
        true
    }
    fn eval_g(&mut self, x: &[Number], _new_x: bool, g: &mut [Number]) -> bool {
        g[0] = x[0] + x[1];
        true
    }
    fn eval_jac_g(&mut self, _x: Option<&[Number]>, _new_x: bool, m: SparsityRequest<'_>) -> bool {
        match m {
            SparsityRequest::Structure { irow, jcol } => {
                irow.copy_from_slice(&[0, 0]);
                jcol.copy_from_slice(&[0, 1]);
            }
            SparsityRequest::Values { values } => values.fill(1.0),
        }
        true
    }
    fn eval_h(
        &mut self,
        _x: Option<&[Number]>,
        _new_x: bool,
        _of: Number,
        _l: Option<&[Number]>,
        _nl: bool,
        _mode: SparsityRequest<'_>,
    ) -> bool {
        false
    }
    fn finalize_solution(&mut self, _sol: Solution<'_>, _d: &IpoptData, _q: &IpoptCq) {}
}

const PINNED_X0: [Number; 2] = [-0.5, -0.5];

/// Where a scripted launch that does not reach a minimum lands.
#[derive(Clone, Copy)]
enum Landing {
    /// Always (1, 1): `x0 + x1 = 2`, infeasible by 0.5.
    OneInfeasible,
    /// A new infeasible point every time: (1, 1 − 0.01·k).
    DistinctInfeasible,
    /// Always (0.2, 0.2): feasible, the solve just failed (a `MaxIter`).
    OneFeasible,
}

/// Scripted solver over [`Pinned`]: the start `PINNED_X0` converges there
/// (minimum 1) unless `x0_fails`; a start with `s0 > second_min_above` and
/// `s1 > 0` converges to (0.95, 0.5) (minimum 2); every other start fails at its
/// [`Landing`].
struct TwoBasins {
    landing: Landing,
    second_min_above: Number,
    x0_fails: bool,
    failed: usize,
}

impl LocalSolve for TwoBasins {
    fn solve(&mut self, problem: Rc<RefCell<dyn TNLP>>, _mode: HessianMode) -> LocalOutcome {
        let mut s = vec![0.0; 2];
        let (mut zl, mut zu, mut lam) = (vec![0.0; 2], vec![0.0; 2], vec![0.0; 1]);
        problem.borrow_mut().get_starting_point(StartingPoint {
            init_x: true,
            x: &mut s,
            init_z: false,
            z_l: &mut zl,
            z_u: &mut zu,
            init_lambda: false,
            lambda: &mut lam,
        });
        let at = |x: Vec<Number>, converged: bool| LocalOutcome {
            converged,
            x,
            lambda: vec![0.0],
            z_l: vec![0.0; 2],
            z_u: vec![0.0; 2],
            quality: SolveQuality::default(),
        };
        if s == PINNED_X0 && !self.x0_fails {
            return at(PINNED_X0.to_vec(), true);
        }
        if s[0] > self.second_min_above && s[1] > 0.0 {
            return at(vec![0.95, 0.5], true);
        }
        let k = self.failed as Number;
        self.failed += 1;
        let x = match self.landing {
            Landing::OneInfeasible => vec![1.0, 1.0],
            Landing::DistinctInfeasible => vec![1.0, 1.0 - 0.01 * k],
            Landing::OneFeasible => vec![0.2, 0.2],
        };
        at(x, false)
    }
}

fn two_basins(landing: Landing, second_min_above: Number, x0_fails: bool) -> TwoBasins {
    TwoBasins {
        landing,
        second_min_above,
        x0_fails,
        failed: 0,
    }
}

fn pinned_run(method: Method, solver: &mut TwoBasins) -> pounce_minima::MinimaResult {
    let base: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(Pinned));
    let cfg = MinimaOptions {
        patience: 8,
        ..opts(method, 2, 60)
    };
    find_minima(&base, solver, &cfg).unwrap()
}

/// gh#1042 R4c, the rule's own branch: most of the box drains into one
/// infeasible point, and only the corner `s0 > 0.9, s1 > 0` reaches the
/// second minimum — first drawn at launch 40 of seed 0's MLSL pool. Under
/// MLSL a repeat landing on the known infeasible point is not a `patience`
/// strike, so the search keeps drawing until it finds minimum 2; without
/// the rule eight landings stop it at one. Multistart does not take the
/// rule (measured: it bought multistart nothing), so the same script stops
/// it at `patience`.
#[test]
fn mlsl_repeat_infeasible_landings_do_not_exhaust_patience() {
    let mut solver = two_basins(Landing::OneInfeasible, 0.9, false);
    let r = pinned_run(Method::Mlsl, &mut solver);
    assert_eq!(
        r.minima.len(),
        2,
        "stop {:?} after {} solves",
        r.stop,
        r.n_solves
    );
    assert_eq!(r.stop, Stop::TargetReached);
    assert!(
        r.n_solves > 1 + 8,
        "the second minimum must lie past the patience horizon, or this \
         test does not reach the rule: {} solves",
        r.n_solves
    );

    let mut solver = two_basins(Landing::OneInfeasible, 0.9, false);
    let r = pinned_run(Method::Multistart, &mut solver);
    assert_eq!(r.stop, Stop::Converged);
    assert_eq!(r.minima.len(), 1);
}

/// The first-hit clause: every failed launch lands on a *different*
/// infeasible point, so each is a full strike and the search still stops at
/// `patience` (minimum 2 is unreachable).
#[test]
fn mlsl_distinct_infeasible_landings_still_exhaust_patience() {
    let mut solver = two_basins(Landing::DistinctInfeasible, 2.0, false);
    let r = pinned_run(Method::Mlsl, &mut solver);
    assert_eq!(r.stop, Stop::Converged);
    assert_eq!(r.minima.len(), 1);
    assert_eq!(r.n_solves, 1 + 8);
}

/// A failed launch that ends *feasible* keeps its full strike, however often
/// it repeats: the rule reads infeasibility from the point.
#[test]
fn mlsl_repeat_feasible_failures_still_exhaust_patience() {
    let mut solver = two_basins(Landing::OneFeasible, 2.0, false);
    let r = pinned_run(Method::Mlsl, &mut solver);
    assert_eq!(r.stop, Stop::Converged);
    assert_eq!(r.minima.len(), 1);
    assert_eq!(r.n_solves, 1 + 8);
}

/// Until a minimum is archived every infeasible landing is a strike, so a
/// model infeasible from everywhere the sampler reaches stops at `patience`
/// instead of spending the whole budget.
#[test]
fn mlsl_with_nothing_found_counts_every_infeasible_landing() {
    let mut solver = two_basins(Landing::OneInfeasible, 2.0, true);
    let r = pinned_run(Method::Mlsl, &mut solver);
    assert_eq!(r.stop, Stop::Converged);
    assert!(r.minima.is_empty());
    assert_eq!(r.n_solves, 8);
}

/// `scale · Σ 4(xᵢ² − 1)² + 0.7xᵢ` over two variables (four minima), plus a
/// third variable `z` that carries no objective curvature.
#[derive(Clone, Copy, PartialEq)]
enum Third {
    /// `z` fixed at 1 and absent from the objective.
    Fixed,
    /// `z` free in [0, 2] with a linear cost steep enough that no bump lifts
    /// it off its bound (a cheap `z` is an escape route at any amplitude).
    Linear,
    /// The epigraph form: `min z  s.t.  f(x) − z <= 0`.
    Epigraph,
}

struct Wells {
    third: Third,
    scale: Number,
}

impl Wells {
    fn wells(&self, x: &[Number]) -> Number {
        let one = |v: Number| 4.0 * (v * v - 1.0).powi(2) + 0.7 * v;
        self.scale * (one(x[0]) + one(x[1]))
    }
    fn dwells(&self, v: Number) -> Number {
        self.scale * (16.0 * v * (v * v - 1.0) + 0.7)
    }
}

impl TNLP for Wells {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        let row = self.third == Third::Epigraph;
        Some(NlpInfo {
            n: 3,
            m: row as i32,
            nnz_jac_g: if row { 3 } else { 0 },
            nnz_h_lag: 2,
            index_style: IndexStyle::C,
        })
    }
    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        let (lo, hi) = match self.third {
            Third::Fixed => (1.0, 1.0),
            Third::Linear => (0.0, 2.0),
            Third::Epigraph => (-10.0 * self.scale, 600.0 * self.scale),
        };
        b.x_l.copy_from_slice(&[-3.0, -3.0, lo]);
        b.x_u.copy_from_slice(&[3.0, 3.0, hi]);
        b.g_l.fill(-1e20);
        b.g_u.fill(0.0);
        true
    }
    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        sp.x.copy_from_slice(&[0.95, 0.95, 1.0]);
        true
    }
    fn eval_f(&mut self, x: &[Number], _new_x: bool) -> Option<Number> {
        Some(match self.third {
            Third::Fixed => self.wells(x),
            Third::Linear => self.wells(x) + 1e3 * x[2],
            Third::Epigraph => x[2],
        })
    }
    fn eval_grad_f(&mut self, x: &[Number], _new_x: bool, g: &mut [Number]) -> bool {
        g.copy_from_slice(&match self.third {
            Third::Fixed => [self.dwells(x[0]), self.dwells(x[1]), 0.0],
            Third::Linear => [self.dwells(x[0]), self.dwells(x[1]), 1e3],
            Third::Epigraph => [0.0, 0.0, 1.0],
        });
        true
    }
    fn eval_g(&mut self, x: &[Number], _new_x: bool, g: &mut [Number]) -> bool {
        if self.third == Third::Epigraph {
            g[0] = self.wells(x) - x[2];
        }
        true
    }
    fn eval_jac_g(&mut self, x: Option<&[Number]>, _new_x: bool, m: SparsityRequest<'_>) -> bool {
        if self.third != Third::Epigraph {
            return true;
        }
        match m {
            SparsityRequest::Structure { irow, jcol } => {
                irow.copy_from_slice(&[0, 0, 0]);
                jcol.copy_from_slice(&[0, 1, 2]);
            }
            SparsityRequest::Values { values } => {
                let x = x.unwrap();
                values.copy_from_slice(&[self.dwells(x[0]), self.dwells(x[1]), -1.0]);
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
                irow.copy_from_slice(&[0, 1]);
                jcol.copy_from_slice(&[0, 1]);
            }
            SparsityRequest::Values { values } => {
                let x = x.unwrap();
                let w = match self.third {
                    Third::Epigraph => lambda.unwrap()[0],
                    _ => obj_factor,
                };
                for (v, xi) in values.iter_mut().zip(x) {
                    *v = w * self.scale * (48.0 * xi * xi - 16.0);
                }
            }
        }
        true
    }
    fn finalize_solution(&mut self, _sol: Solution<'_>, _d: &IpoptData, _q: &IpoptCq) {}
}

/// Minima flooding finds in 16 solves on each of seeds 0-4, automatic
/// amplitude.
fn flooded(third: Third, scale: Number) -> Vec<usize> {
    (0..5)
        .map(|seed| {
            let cfg = MinimaOptions {
                patience: 16,
                seed,
                ..opts(Method::Flooding, 4, 16)
            };
            let r = run(Rc::new(RefCell::new(Wells { third, scale })), &cfg);
            r.minima.len()
        })
        .collect()
}

/// gh#1421: the fixed column's zero curvature made the bump ~1e-12, and every
/// seed found 1 of 4.
#[test]
fn flooding_auto_amplitude_ignores_a_fixed_variable() {
    let found = flooded(Third::Fixed, 1.0);
    assert!(found.iter().all(|&k| k >= 3), "{found:?}");
}

/// The same floor through a free variable the objective is linear in.
#[test]
fn flooding_auto_amplitude_skips_a_flat_free_variable() {
    let found = flooded(Third::Linear, 1.0);
    assert!(found.iter().all(|&k| k >= 3), "{found:?}");
}

/// gh#1422: all the curvature is in the constraint. At `scale = 100` the
/// generic `amp_fallback` height is too low (1-3 of 4 found on seeds 0-9), so
/// that leg passes only if the height comes from the Lagrangian Hessian.
#[test]
fn flooding_auto_amplitude_reads_constraint_curvature() {
    let found = flooded(Third::Epigraph, 1.0);
    assert!(found.iter().all(|&k| k >= 3), "{found:?}");
    let found = flooded(Third::Epigraph, 100.0);
    assert!(found.iter().all(|&k| k == 4), "{found:?}");
}

/// [`Box2`] plus one row `g_l <= r(x) <= g_u`.
struct Row2 {
    base: Box2,
    r: fn(&[Number]) -> Number,
    dr: fn(&[Number]) -> [Number; 2],
    /// Lower triangle `[h00, h10, h11]` of the row's Hessian.
    hr: fn(&[Number]) -> [Number; 3],
    limits: (Number, Number),
}

impl TNLP for Row2 {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        Some(NlpInfo {
            m: 1,
            nnz_jac_g: 2,
            ..self.base.get_nlp_info()?
        })
    }
    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        b.g_l[0] = self.limits.0;
        b.g_u[0] = self.limits.1;
        self.base.get_bounds_info(b)
    }
    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        self.base.get_starting_point(sp)
    }
    fn eval_f(&mut self, x: &[Number], new_x: bool) -> Option<Number> {
        self.base.eval_f(x, new_x)
    }
    fn eval_grad_f(&mut self, x: &[Number], new_x: bool, g: &mut [Number]) -> bool {
        self.base.eval_grad_f(x, new_x, g)
    }
    fn eval_g(&mut self, x: &[Number], _new_x: bool, g: &mut [Number]) -> bool {
        g[0] = (self.r)(x);
        true
    }
    fn eval_jac_g(&mut self, x: Option<&[Number]>, _new_x: bool, m: SparsityRequest<'_>) -> bool {
        match m {
            SparsityRequest::Structure { irow, jcol } => {
                irow.copy_from_slice(&[0, 0]);
                jcol.copy_from_slice(&[0, 1]);
            }
            SparsityRequest::Values { values } => {
                values.copy_from_slice(&(self.dr)(x.unwrap()));
            }
        }
        true
    }
    fn eval_h(
        &mut self,
        x: Option<&[Number]>,
        new_x: bool,
        obj_factor: Number,
        lambda: Option<&[Number]>,
        new_lambda: bool,
        mode: SparsityRequest<'_>,
    ) -> bool {
        match mode {
            SparsityRequest::Values { values } => {
                let h = (self.base.h)(x.unwrap());
                let hr = (self.hr)(x.unwrap());
                let l = lambda.unwrap()[0];
                for (k, v) in values.iter_mut().enumerate() {
                    *v = obj_factor * h[k] + l * hr[k];
                }
                true
            }
            structure => self
                .base
                .eval_h(x, new_x, obj_factor, lambda, new_lambda, structure),
        }
    }
    fn finalize_solution(&mut self, _sol: Solution<'_>, _d: &IpoptData, _q: &IpoptCq) {}
}

fn objectives(r: &pounce_minima::MinimaResult) -> Vec<Number> {
    r.minima.iter().map(|m| m.objective).collect()
}

fn assert_near(got: &[Number], want: &[Number], what: &str) {
    assert!(
        got.len() == want.len() && got.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-5),
        "{what}: {got:?}, expected {want:?}"
    );
}

/// `-(x - 0.3)² + (y - 0.2)²` on `[0, 1]²`: concave in `x`, so its minima are
/// at the two bounds, and `x = 0.3` is a saddle.
fn concave_in_x() -> Box2 {
    Box2 {
        f: |z| -(z[0] - 0.3).powi(2) + (z[1] - 0.2).powi(2),
        g: |z| [-2.0 * (z[0] - 0.3), 2.0 * (z[1] - 0.2)],
        h: |_| [-2.0, 0.0, 2.0],
        lo: [0.0, 0.0],
        hi: [1.0, 1.0],
        x0: [0.5, 0.5],
    }
}

/// gh#1426: these were all rejected as saddles, and the search reported
/// convergence with nothing found.
#[test]
fn minima_held_by_a_bound_are_found() {
    let r = run(
        Rc::new(RefCell::new(concave_in_x())),
        &opts(Method::Multistart, 2, 30),
    );
    assert_near(&objectives(&r), &[-0.49, -0.09], "multistart");
    for method in [
        Method::Mlsl,
        Method::Basinhopping,
        Method::Flooding,
        Method::Deflation,
        Method::Tunneling,
    ] {
        let r = run(Rc::new(RefCell::new(concave_in_x())), &opts(method, 2, 30));
        let found = objectives(&r);
        assert!(!found.is_empty(), "{method:?}: nothing found");
        for f in found {
            assert!(
                (f + 0.49).abs() < 1e-5 || (f + 0.09).abs() < 1e-5,
                "{method:?}: {f} is not a minimum value"
            );
        }
    }
}

/// gh#1426: `x³ - 3xy² = cos 3θ` on the unit circle, three minima at `-1`.
/// The objective's Hessian is indefinite everywhere on it.
#[test]
fn minima_on_a_curved_equality_are_found() {
    let circle = Row2 {
        base: Box2 {
            f: |z| z[0].powi(3) - 3.0 * z[0] * z[1] * z[1],
            g: |z| [3.0 * (z[0] * z[0] - z[1] * z[1]), -6.0 * z[0] * z[1]],
            h: |z| [6.0 * z[0], -6.0 * z[1], -6.0 * z[0]],
            lo: [-2.0, -2.0],
            hi: [2.0, 2.0],
            x0: [0.5, 0.3],
        },
        r: |z| z[0] * z[0] + z[1] * z[1],
        dr: |z| [2.0 * z[0], 2.0 * z[1]],
        hr: |_| [2.0, 0.0, 2.0],
        limits: (1.0, 1.0),
    };
    let r = run(
        Rc::new(RefCell::new(circle)),
        &opts(Method::Multistart, 3, 40),
    );
    assert_near(&objectives(&r), &[-1.0, -1.0, -1.0], "circle");
}

/// `min y - x²` over `y >= 2x²`: the row holds `y`, and along it the
/// Lagrangian curves up (`-2 + 4`) where the objective curves down.
#[test]
fn a_minimum_held_by_an_inequality_is_found() {
    let model = Row2 {
        base: Box2 {
            f: |z| z[1] - z[0] * z[0],
            g: |z| [-2.0 * z[0], 1.0],
            h: |_| [-2.0, 0.0, 0.0],
            lo: [-2.0, -5.0],
            hi: [2.0, 5.0],
            x0: [0.7, 3.0],
        },
        r: |z| 2.0 * z[0] * z[0] - z[1],
        dr: |z| [4.0 * z[0], -1.0],
        hr: |_| [4.0, 0.0, 0.0],
        limits: (-1e20, 0.0),
    };
    let r = run(
        Rc::new(RefCell::new(model)),
        &opts(Method::Multistart, 1, 10),
    );
    assert_near(&objectives(&r), &[0.0], "parabola");
}

/// `min y` over `y = -x²`, started on the axis of symmetry: `(0, 0)` is a
/// maximum along the row though the objective has no curvature at all, so the
/// objective's Hessian used to pass it.
#[test]
fn a_saddle_along_the_constraint_is_rejected() {
    let model = Row2 {
        base: Box2 {
            f: |z| z[1],
            g: |_| [0.0, 1.0],
            h: |_| [0.0, 0.0, 0.0],
            lo: [-1.0, -5.0],
            hi: [1.0, 5.0],
            x0: [0.0, 1.0],
        },
        r: |z| z[1] + z[0] * z[0],
        dr: |z| [2.0 * z[0], 1.0],
        hr: |_| [2.0, 0.0, 0.0],
        limits: (0.0, 0.0),
    };
    // One solve, so the only candidate is the start's own landing.
    let r = run(
        Rc::new(RefCell::new(model)),
        &opts(Method::Multistart, 2, 1),
    );
    assert_eq!(r.n_solves, 1);
    assert_near(&objectives(&r), &[], "ridge");
}

/// A point on the bound `x = 0` with a zero multiplier: `f` falls as `x`
/// leaves the bound, so the bound must not take `x` out of the test. The same
/// bound with a multiplier does.
#[test]
fn a_weakly_active_bound_does_not_hide_a_saddle() {
    let accepted = |model: Box2| {
        let base: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(model));
        let mut solver = Cancelling::new(Some(vec![0.0, 0.2]));
        find_minima(&base, &mut solver, &opts(Method::Multistart, 1, 1))
            .expect("search starts")
            .minima
            .len()
    };
    assert_eq!(accepted(concave_in_x()), 1, "strongly active");
    let weak = Box2 {
        f: |z| -z[0] * z[0] + (z[1] - 0.2).powi(2),
        g: |z| [-2.0 * z[0], 2.0 * (z[1] - 0.2)],
        ..concave_in_x()
    };
    assert_eq!(accepted(weak), 0, "weakly active");
}

/// `inner` with its variables in units `ux`, its objective in `uf` and its rows
/// in `ug`: a length of 1 is written `ux`, a value of 1 `uf`.
fn restated(
    inner: Rc<RefCell<dyn TNLP>>,
    ux: [Number; 2],
    uf: Number,
    ug: Number,
) -> Rc<RefCell<dyn TNLP>> {
    let info = inner.borrow_mut().get_nlp_info().unwrap();
    let units = Units {
        x: ux.iter().map(|u| 1.0 / u).collect(),
        f: uf,
        g: vec![ug; info.m as usize],
    };
    Rc::new(RefCell::new(UnitsTnlp::new(inner, units, &info)))
}

/// Lengths in metres on the scale of an atom, energies in joules, and the
/// other way round. Every point of the first box has a gradient below `tol`.
/// The last is searched as it is: its box could be a loose one.
const FAR_UNITS: [([Number; 2], Number); 5] = [
    ([1e-10, 1e-10], 1e-19),
    ([1e-10, 1e6], 1e-3),
    ([1.0, 1.0], 1e-19),
    ([1e8, 1e8], 1e9),
    ([1e5, 1e5], 1.0),
];

#[test]
fn the_minima_do_not_depend_on_the_units() {
    for method in [
        Method::Multistart,
        Method::Mlsl,
        Method::Basinhopping,
        Method::Flooding,
        Method::Deflation,
        Method::Tunneling,
    ] {
        for (ux, uf) in FAR_UNITS {
            let r = run(restated(camel(), ux, uf, 1.0), &opts(method, 6, 30));
            let name = format!("{method:?}, ux = {ux:?}, uf = {uf:e}");
            assert!(!r.minima.is_empty(), "{name}: nothing found");
            assert!(
                (r.minima[0].objective / uf - CAMEL_MINIMA[0]).abs() < 1e-6,
                "{name}: best is {}",
                r.minima[0].objective / uf
            );
            for mn in &r.minima {
                let x = [mn.x[0] / ux[0], mn.x[1] / ux[1]];
                let mut g = [0.0; 2];
                camel().borrow_mut().eval_grad_f(&x, true, &mut g);
                assert!(g.iter().all(|v| v.abs() < 1e-5), "{name}: grad {g:?}");
                let f = mn.objective / uf;
                assert!(
                    CAMEL_MINIMA.iter().any(|v| (f - v).abs() < 1e-6),
                    "{name}: {f} is not a camel minimum value"
                );
            }
        }
    }
}

#[test]
fn what_the_caller_gives_and_gets_is_in_the_callers_units() {
    let (ux, uf) = ([1e-10, 1e-10], 1e-19);
    let (natural, si) = (camel(), || restated(camel(), ux, uf, 1.0));
    let mut app = quiet_app();
    let mut solver = IpoptLocalSolve::new(&mut app);
    let mut accepted: Vec<(Vec<Number>, Number)> = Vec::new();
    let mut hook = |x: &[Number], f: Number| {
        accepted.push((x.to_vec(), f));
        std::ops::ControlFlow::Continue(())
    };
    let mut seen: Number = 0.0;
    let mut distance = |a: &[Number], b: &[Number]| {
        let d = (a.iter().zip(b)).fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        seen = seen.max(d);
        d / 1e-10
    };
    let hooks = pounce_minima::Hooks {
        on_accept: Some(&mut hook),
        distance: Some(&mut distance),
        trace: true,
    };
    let cfg = opts(Method::Multistart, 6, 30);
    let r = pounce_minima::find_minima_with(&si(), &mut solver, &cfg, hooks).unwrap();
    assert_eq!(r.minima.len(), 6);
    assert_eq!(r.scale, [6e-10, 4e-10], "the box, in the caller's units");
    assert!(seen > 1e-11 && seen < 1e-9, "distances of {seen:e}");
    let value = |x: &[Number]| {
        let x = [x[0] / ux[0], x[1] / ux[1]];
        uf * natural.borrow_mut().eval_f(&x, true).unwrap()
    };
    assert_eq!(accepted.len(), 6);
    for (x, f) in &accepted {
        assert!((value(x) / f - 1.0).abs() < 1e-6, "accepted {x:?} at {f:e}");
    }
    assert!(r.trace.len() >= 6);
    for t in r.trace.iter().filter(|t| t.f.is_finite()) {
        assert!((value(&t.x) - t.f).abs() < 1e-6 * uf, "traced {t:?}");
    }

    // `psd_tol` is a curvature in the caller's units. The minimum at the origin
    // is one of a model whose Hessian says -8 there along `y`.
    let origin = |psd_tol: Number| {
        let cfg = MinimaOptions {
            psd_tol: Some(psd_tol),
            ..opts(Method::Multistart, 1, 1)
        };
        let wrong: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(Box2 {
            f: |z| 4.0 * z[0] * z[0] + 4.0 * z[1] * z[1],
            g: |z| [8.0 * z[0], 8.0 * z[1]],
            h: |_| [8.0, 0.0, -8.0],
            lo: [-3.0, -2.0],
            hi: [3.0, 2.0],
            x0: [0.3, 0.2],
        }));
        run(restated(wrong, ux, uf, 1.0), &cfg).minima.len()
    };
    let unit = uf / (ux[0] * ux[0]);
    assert_eq!(
        origin(7.0 * unit),
        0,
        "a curvature of -8 beyond a tolerance of 7"
    );
    assert_eq!(origin(9.0 * unit), 1, "and within one of 9");
}

/// The bound multiplier of a minimum on a bound, and the row's of one on a row.
#[test]
fn multipliers_are_in_the_callers_units() {
    let (ux, uf) = ([1e-10, 1e-7], 1e-19);
    // (x − 3)² + y² on x ≤ 2: z_U = 2.
    let held: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(Box2 {
        f: |z| (z[0] - 3.0).powi(2) + z[1] * z[1],
        g: |z| [2.0 * (z[0] - 3.0), 2.0 * z[1]],
        h: |_| [2.0, 0.0, 2.0],
        lo: [-2.0, -2.0],
        hi: [2.0, 2.0],
        x0: [0.0, 0.0],
    }));
    let r = run(restated(held, ux, uf, 1.0), &opts(Method::Multistart, 1, 5));
    let mn = &r.minima[0];
    assert!((mn.x[0] / ux[0] - 2.0).abs() < 1e-6, "{mn:?}");
    assert!((mn.z_u[0] * ux[0] / uf - 2.0).abs() < 1e-5, "{mn:?}");
    assert!((mn.z_u[1] * ux[1] / uf).abs() < 1e-5, "{mn:?}");
}

/// Neither branch of the rule fires: no factor, bit for bit the same search.
#[test]
fn an_ordinary_problem_is_searched_as_it_is() {
    let base = camel();
    let r = run(Rc::clone(&base), &opts(Method::Multistart, 6, 30));
    assert_eq!(r.scale, [6.0, 4.0]);
    for (ux, uf) in [([1.0, 1.0], 1.0), ([1.0, 1.0], 0.5), ([4.0, 0.5], 8.0)] {
        // Powers of two: the wrapped model rounds as the plain one does.
        let s = run(
            restated(camel(), ux, uf, 1.0),
            &opts(Method::Multistart, 6, 30),
        );
        assert_eq!(s.minima.len(), r.minima.len());
        assert_eq!(s.n_solves, r.n_solves, "ux = {ux:?}, uf = {uf}");
    }
}

/// `−exp(−100 |x|²)`: flat to `1e-20` at almost every point sampled, and of
/// height 1. Read as a problem in tiny units it would be scaled up by `1e20`.
#[test]
fn a_well_in_a_plain_keeps_its_units() {
    let well: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(Box2 {
        f: |z| -(-100.0 * (z[0] * z[0] + z[1] * z[1])).exp(),
        g: |z| {
            let e = (-100.0 * (z[0] * z[0] + z[1] * z[1])).exp();
            [200.0 * z[0] * e, 200.0 * z[1] * e]
        },
        h: |z| {
            let e = (-100.0 * (z[0] * z[0] + z[1] * z[1])).exp();
            [
                (200.0 - 4e4 * z[0] * z[0]) * e,
                -4e4 * z[0] * z[1] * e,
                (200.0 - 4e4 * z[1] * z[1]) * e,
            ]
        },
        lo: [-2.0, -2.0],
        hi: [2.0, 2.0],
        x0: [0.05, 0.02],
    }));
    let r = run(well, &opts(Method::Multistart, 1, 20));
    assert!((r.minima[0].objective + 1.0).abs() < 1e-8, "{:?}", r.minima);
}
