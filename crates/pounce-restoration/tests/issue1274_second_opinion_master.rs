//! gh#1274: `second_opinion=off` switches every re-solve off with one
//! option, and `second_opinion_budget_factor` bounds what the ladder may
//! spend relative to the base solve.
//!
//! Both rules branch, so each branch has its own test: `auto` against `off`,
//! an explicit switch against the master, a bound that stops the ladder
//! before any rung against one that stops it part-way, and the iteration
//! half of the bound against the wall-time half.

// Test code: a panicking unwrap/expect is the test failing, as intended.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::cell::RefCell;
use std::rc::Rc;
use std::time::{Duration, Instant};

use pounce_algorithm::application::{
    IpoptApplication, default_backend_factory, feral_config_from_options, ma57_config_from_options,
};
use pounce_common::types::{Index, Number};
use pounce_nlp::return_codes::ApplicationReturnStatus;
use pounce_nlp::tnlp::{
    BoundsInfo, IndexStyle, IpoptCq, IpoptData, NlpInfo, Solution, SparsityRequest, StartingPoint,
    TNLP,
};
use pounce_restoration::resto_alg_builder::RestoAlgorithmBuilder;
use pounce_restoration::resto_inner_solver::{
    InnerBackendFactoryFactory, make_default_restoration_factory_provider,
};
use pounce_restoration::second_opinion_driver::{SecondOpinionOutcome, run_second_opinion_ladder};

/// `min x²  s.t.  x² + 1 = 0,  x ∈ [-10, 10]`, from `x = 0.5`: genuinely
/// infeasible, and the base solve says so (`Infeasible_Problem_Detected`) --
/// the shape gh#1274 reports, where the ladder spends several solves
/// confirming a verdict that was right. The same model the C report test
/// uses (`pounce-cinterface/tests/second_opinion_report.rs`). `delay` makes
/// every constraint evaluation sleep, so a solve costs measurable wall time.
struct Infeasible {
    delay: Duration,
}

impl TNLP for Infeasible {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        Some(NlpInfo {
            n: 1,
            m: 1,
            nnz_jac_g: 1,
            nnz_h_lag: 1,
            index_style: IndexStyle::C,
        })
    }
    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        b.x_l[0] = -10.0;
        b.x_u[0] = 10.0;
        b.g_l[0] = 0.0;
        b.g_u[0] = 0.0;
        true
    }
    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        sp.x[0] = 0.5;
        true
    }
    fn eval_f(&mut self, x: &[Number], _n: bool) -> Option<Number> {
        Some(x[0] * x[0])
    }
    fn eval_grad_f(&mut self, x: &[Number], _n: bool, g: &mut [Number]) -> bool {
        g[0] = 2.0 * x[0];
        true
    }
    fn eval_g(&mut self, x: &[Number], _n: bool, g: &mut [Number]) -> bool {
        std::thread::sleep(self.delay);
        g[0] = x[0] * x[0] + 1.0;
        true
    }
    fn eval_jac_g(&mut self, x: Option<&[Number]>, _n: bool, mode: SparsityRequest<'_>) -> bool {
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                irow[0] = 0;
                jcol[0] = 0;
            }
            SparsityRequest::Values { values } => {
                values[0] = 2.0 * x.expect("values need x")[0];
            }
        }
        true
    }
    fn eval_h(
        &mut self,
        _x: Option<&[Number]>,
        _n: bool,
        obj: Number,
        lambda: Option<&[Number]>,
        _nl: bool,
        mode: SparsityRequest<'_>,
    ) -> bool {
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                irow[0] = 0;
                jcol[0] = 0;
            }
            SparsityRequest::Values { values } => {
                values[0] = 2.0 * obj + 2.0 * lambda.map_or(0.0, |l| l[0]);
            }
        }
        true
    }
    fn finalize_solution(&mut self, _s: Solution<'_>, _d: &IpoptData, _c: &IpoptCq) {}
}

fn app_with(strings: &[(&str, &str)], numbers: &[(&str, Number)]) -> IpoptApplication {
    let mut app = IpoptApplication::new();
    app.options_mut()
        .set_integer_value("print_level", 0, true, false)
        .unwrap();
    app.options_mut()
        .set_string_value("sb", "yes", true, false)
        .unwrap();
    for (k, v) in strings {
        app.options_mut()
            .set_string_value(k, v, true, false)
            .unwrap();
    }
    for (k, v) in numbers {
        app.options_mut()
            .set_numeric_value(k, *v, true, false)
            .unwrap();
    }
    app.initialize().unwrap();
    // Wire the restoration sub-IPM as every frontend does: without it a
    // line-search failure surfaces as `Restoration_Failed`, and the base
    // solve never reaches the `Infeasible_Problem_Detected` the issue is about.
    let feral_cfg = feral_config_from_options(app.options());
    let ma57_cfg = ma57_config_from_options(app.options(), "resto.");
    let bff_mint = move || -> InnerBackendFactoryFactory {
        let feral_cfg = feral_cfg.clone();
        let ma57_cfg = ma57_cfg.clone();
        Box::new(move || default_backend_factory(feral_cfg.clone(), ma57_cfg.clone()))
    };
    let provider = make_default_restoration_factory_provider(
        RestoAlgorithmBuilder::new(),
        app.algorithm_builder_from_options(),
        bff_mint,
    );
    app.set_restoration_factory_provider(provider);
    app
}

/// Base solve, then the ladder. Returns the outcome, the ladder's console
/// lines and the base solve's own wall time.
fn run(app: &mut IpoptApplication, delay: Duration) -> (SecondOpinionOutcome, Vec<String>, f64) {
    let tnlp: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(Infeasible { delay }));
    let t0 = Instant::now();
    let status = app.optimize_tnlp(Rc::clone(&tnlp));
    let base = t0.elapsed().as_secs_f64();
    assert!(
        status == ApplicationReturnStatus::InfeasibleProblemDetected,
        "the fixture no longer fails the way that opens the ladder: {status:?}"
    );
    let stats = app.statistics();
    let mut lines = Vec::new();
    let outcome =
        run_second_opinion_ladder(app, tnlp, status, stats, &mut |l| lines.push(l.to_string()));
    (outcome, lines, base)
}

fn is_set(app: &IpoptApplication, name: &str) -> bool {
    app.options()
        .get_string_value(name, "")
        .is_ok_and(|(_, found)| found)
}

fn rung_iterations(o: &SecondOpinionOutcome) -> usize {
    o.rung_iteration_counts.iter().sum()
}

/// The branch every other test here is measured against: by default the
/// ladder opens on this model and spends more than the base solve did.
#[test]
fn by_default_the_ladder_runs_and_outspends_the_base_solve() {
    let mut app = app_with(&[], &[]);
    let (o, lines, _) = run(&mut app, Duration::ZERO);
    assert!(o.tried.len() >= 2, "{:?}", o.tried);
    assert!(
        rung_iterations(&o) > o.base_iteration_count,
        "rungs {:?} against a base of {}: the budget tests below would \
         not bind",
        o.rung_iteration_counts,
        o.base_iteration_count,
    );
    assert!(o.budget.is_none() && o.skipped_for_budget.is_empty());
    assert!(!lines.is_empty());
}

#[test]
fn second_opinion_off_ships_the_base_verdict_with_no_re_solve() {
    let mut app = app_with(&[("second_opinion", "off")], &[]);
    let (o, lines, _) = run(&mut app, Duration::ZERO);
    assert!(o.tried.is_empty(), "ran {:?}", o.tried);
    assert!(o.skipped_for_time.is_empty() && o.skipped_for_budget.is_empty());
    assert!(!o.reportable(), "nothing ran and nothing was skipped");
    assert_eq!(o.status, o.base_status);
    assert_eq!(o.total_iteration_count(), o.base_iteration_count);
    // Silent, as upstream Ipopt is: the ladder did not open.
    assert!(lines.is_empty(), "{lines:#?}");
}

/// The base solve's own `mu_strategy_fallback` re-solve is covered too, and
/// an explicit setting of it still wins.
#[test]
fn second_opinion_off_covers_the_mu_strategy_fallback_unless_it_is_set() {
    assert!(app_with(&[], &[]).is_mu_strategy_fallback_enabled());
    assert!(!app_with(&[("second_opinion", "off")], &[]).is_mu_strategy_fallback_enabled());
    assert!(
        app_with(
            &[("second_opinion", "off"), ("mu_strategy_fallback", "yes")],
            &[]
        )
        .is_mu_strategy_fallback_enabled()
    );
}

#[test]
fn an_explicit_rung_runs_alone_under_second_opinion_off() {
    let mut app = app_with(
        &[
            ("second_opinion", "off"),
            ("infeasibility_perturbed_start_retry", "yes"),
        ],
        &[],
    );
    let (o, _, _) = run(&mut app, Duration::ZERO);
    assert_eq!(o.tried, ["start_point_perturbation=1e-2"]);
}

/// A bound of 0 runs nothing, and the report says what it skipped -- the
/// `second_opinion` block exists although no rung ran.
#[test]
fn a_zero_budget_skips_every_rung_and_reports_them() {
    let mut auto = app_with(&[], &[]);
    let (unbounded, _, _) = run(&mut auto, Duration::ZERO);

    let mut app = app_with(&[], &[("second_opinion_budget_factor", 0.0)]);
    let (o, lines, _) = run(&mut app, Duration::ZERO);
    assert!(o.tried.is_empty(), "ran {:?}", o.tried);
    assert_eq!(o.skipped_for_budget, unbounded.tried);
    assert_eq!(o.status, o.base_status);
    assert!(o.reportable());
    let info = o.report_info();
    assert_eq!(info.skipped_for_budget, unbounded.tried);
    assert_eq!(info.budget_iterations, Some(0));
    assert!(
        lines
            .iter()
            .any(|l| l.contains("second-opinion budget is spent")),
        "{lines:#?}"
    );
}

/// The iteration half: the rungs together stay inside the bound, the ladder
/// stops part-way, and every option it wrote to get there is put back.
#[test]
fn the_iteration_budget_caps_the_rungs_and_restores_the_options() {
    let mut app = app_with(&[], &[("second_opinion_budget_factor", 1.0)]);
    let (o, _, _) = run(&mut app, Duration::ZERO);
    let (budget, _) = o.budget.expect("a finite factor is a bound");
    assert_eq!(budget, o.base_iteration_count);
    assert!(
        !o.tried.is_empty(),
        "a budget of the base solve's size ran nothing"
    );
    assert!(
        rung_iterations(&o) <= budget,
        "rungs {:?} spent {} against a budget of {budget}",
        o.rung_iteration_counts,
        rung_iterations(&o),
    );
    assert!(
        !o.skipped_for_budget.is_empty(),
        "the unbounded ladder outspends the base solve, so this one must stop early: \
         ran {:?}",
        o.tried
    );
    // Lowered for the rungs, put back unset for the caller.
    assert!(!is_set(&app, "max_iter"));
    assert!(!is_set(&app, "mu_strategy_fallback"));
    assert!(!is_set(&app, "max_wall_time"));
}

/// A caller's own `max_iter` is never raised by the budget, and stays theirs.
/// The cap is set after the base solve, so only the rungs run under it; a
/// generous factor leaves the budget far above it, so the cap is the
/// caller's alone and the rungs' mu fallback (theirs too) is untouched.
#[test]
fn the_budget_never_raises_the_callers_max_iter() {
    const CAP: Index = 10;
    let mut app = app_with(&[], &[("second_opinion_budget_factor", 1e6)]);
    let tnlp: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(Infeasible {
        delay: Duration::ZERO,
    }));
    let status = app.optimize_tnlp(Rc::clone(&tnlp));
    assert_eq!(status, ApplicationReturnStatus::InfeasibleProblemDetected);
    let stats = app.statistics();
    app.options_mut()
        .set_integer_value("max_iter", CAP, true, false)
        .unwrap();
    let o = run_second_opinion_ladder(&mut app, tnlp, status, stats, &mut |_| {});
    let (budget, _) = o.budget.unwrap();
    assert!(budget > 100 * CAP as usize);
    assert!(!o.tried.is_empty());
    for (rung, &it) in o.tried.iter().zip(&o.rung_iteration_counts) {
        // A rung's own mu fallback may spend a second `max_iter`.
        assert!(
            it <= 2 * CAP as usize,
            "{rung} spent {it} under max_iter={CAP}"
        );
    }
    assert_eq!(
        app.options().get_integer_value("max_iter", "").unwrap(),
        (CAP, true)
    );
}

/// The wall-time half: each evaluation sleeps, so the base solve takes long
/// enough to measure, and the ladder is held to a fraction of it.
#[test]
fn the_time_budget_bounds_the_ladder_relative_to_the_base_solve() {
    const FACTOR: f64 = 0.5;
    let delay = Duration::from_millis(2);
    // Iterations are left unbounded in effect, so only time can stop it.
    let mut app = app_with(&[], &[("second_opinion_budget_factor", FACTOR)]);
    let tnlp: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(Infeasible { delay }));
    let status = app.optimize_tnlp(Rc::clone(&tnlp));
    let mut stats = app.statistics();
    // Make the iteration half generous: the base solve's count is what the
    // budget scales, so inflating it here leaves time as the binding limit.
    stats.iteration_count *= 1000;
    let base = if stats.run_wallclock_time_secs > 0.0 {
        stats.run_wallclock_time_secs
    } else {
        stats.total_wallclock_time_secs
    };
    assert!(base > 0.2, "the fixture is too fast to time: {base:.3} s");
    let t0 = Instant::now();
    let o = run_second_opinion_ladder(&mut app, tnlp, status, stats, &mut |_| {});
    let ladder = t0.elapsed().as_secs_f64();
    let (_, wall) = o.budget.unwrap();
    assert!((wall - FACTOR * base).abs() < 1e-9, "{wall} vs {base}");
    // A rung checks its deadline between steps, so it overshoots by a step;
    // an unbounded ladder spends several base solves.
    assert!(
        ladder < wall + 0.5 * base,
        "the ladder took {ladder:.3} s against a {wall:.3} s budget \
         (rungs {:?} took {:?} s)",
        o.tried,
        o.rung_wallclock_secs,
    );
    assert!(!is_set(&app, "max_wall_time"));
}
