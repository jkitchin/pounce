//! The second-opinion ladder's follow-up to its own adaptive rung: when the
//! `mu_strategy=adaptive` re-solve of a local-infeasibility verdict ends
//! `Restoration_Failed`, the driver runs one more rung with the displaced
//! start added. On real models which branch is taken is rounding-dependent
//! (`cresc4` under L-BFGS reaches it on arm64 and not on x86_64), so these
//! tests pin the driver with a model that takes each branch on every platform.

// Test code: a panicking unwrap/expect is the test failing, as intended.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::cell::RefCell;
use std::rc::Rc;

use pounce_algorithm::application::{
    IpoptApplication, default_backend_factory, feral_config_from_options, ma57_config_from_options,
};
use pounce_common::types::Number;
use pounce_nlp::return_codes::ApplicationReturnStatus;
use pounce_nlp::tnlp::{
    BoundsInfo, IndexStyle, IpoptCq, IpoptData, NlpInfo, Solution, SparsityRequest, StartingPoint,
    TNLP,
};
use pounce_restoration::resto_alg_builder::RestoAlgorithmBuilder;
use pounce_restoration::resto_inner_solver::{
    InnerBackendFactoryFactory, make_default_restoration_factory_provider,
};
use pounce_restoration::second_opinion_driver::run_second_opinion_ladder;

const ADAPTIVE: &str = "mu_strategy=adaptive";
const COMBINED: &str = "mu_strategy=adaptive start_point_perturbation=1e-2";

/// `min x²  s.t.  x² + 1 = 0,  x ∈ [-10, 10]`, from `x = 0.5`.
struct Infeasible;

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

/// Run the ladder on a local-infeasibility verdict. `resto_cut_off` allows the
/// restoration phase no iterations, so a re-solve that needs it ends
/// `Restoration_Failed`; otherwise the re-solves agree that the model is
/// infeasible. Returns the rungs tried and the console lines.
fn ladder(resto_cut_off: bool, extra: &[(&str, &str)]) -> (Vec<String>, Vec<String>) {
    let mut app = IpoptApplication::new();
    let opts = app.options_mut();
    opts.set_integer_value("print_level", 0, true, false)
        .unwrap();
    opts.set_string_value("sb", "yes", true, false).unwrap();
    for (k, v) in extra {
        opts.set_string_value(k, v, true, false).unwrap();
    }
    if resto_cut_off {
        opts.set_integer_value("max_resto_iter", 0, true, false)
            .unwrap();
    }
    app.initialize().unwrap();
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
    let tnlp: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(Infeasible));
    app.optimize_tnlp(Rc::clone(&tnlp));
    let stats = app.statistics();
    let mut lines = Vec::new();
    let o = run_second_opinion_ladder(
        &mut app,
        tnlp,
        ApplicationReturnStatus::InfeasibleProblemDetected,
        stats,
        &mut |l| lines.push(l.to_string()),
    );
    (o.tried.iter().map(|t| t.to_string()).collect(), lines)
}

fn adaptive_ended(lines: &[String], status: &str) -> bool {
    lines
        .iter()
        .any(|l| l.contains(&format!("{ADAPTIVE} re-solve")) && l.contains(status))
}

#[test]
fn a_restoration_failed_adaptive_rung_adds_the_combined_rung_last() {
    let (tried, lines) = ladder(true, &[]);
    assert!(adaptive_ended(&lines, "RestorationFailed"), "{lines:?}");
    assert_eq!(tried.last().map(String::as_str), Some(COMBINED));
    assert_eq!(tried.iter().filter(|t| *t == COMBINED).count(), 1);
}

#[test]
fn an_adaptive_rung_that_agrees_adds_nothing() {
    let (tried, lines) = ladder(false, &[]);
    assert!(
        adaptive_ended(&lines, "InfeasibleProblemDetected"),
        "{lines:?}"
    );
    assert!(!tried.iter().any(|t| t == COMBINED), "{tried:?}");
}

#[test]
fn either_switch_turns_the_combined_rung_off() {
    for switch in [
        "infeasibility_mu_strategy_retry",
        "infeasibility_perturbed_start_retry",
    ] {
        let (tried, _) = ladder(true, &[(switch, "no")]);
        assert!(!tried.iter().any(|t| t == COMBINED), "{switch}: {tried:?}");
    }
}
