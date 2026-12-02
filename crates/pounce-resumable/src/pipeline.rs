//! The solve sequence a [`ResumableSolve`](crate::ResumableSolve) runs on its
//! stack by default: the same one the Python `Problem.solve` runs around its
//! callback bridge (`crates/pounce-py/src/problem.rs`, `prepare` and `solve`),
//! minus the declared-structure (MPCC) and warm-start arms.
//!
//! Built eagerly by [`StandardPipeline::new`] so a bad option fails before
//! the solve starts, then moved onto the solve stack by [`StandardPipeline::run`].
//!
//! The pipeline is independent of how evaluations are answered: `run` takes
//! any `TNLP`, which is what lets `tests/parity.rs` run the identical
//! sequence against a TNLP that answers directly and compare.

use pounce_algorithm::alg_builder::{LinearBackendFactory, LinearSolverChoice};
use pounce_algorithm::application::{IpoptApplication, feral_config_from_options};
use pounce_linsol::sparse_sym_iface::SparseSymLinearSolverInterface;
use pounce_nlp::return_codes::ApplicationReturnStatus;
use pounce_nlp::solve_statistics::SolveStatistics;
use pounce_nlp::tnlp::TNLP;
use pounce_restoration::resto_alg_builder::RestoAlgorithmBuilder;
use pounce_restoration::resto_inner_solver::{
    InnerBackendFactoryFactory, make_default_restoration_factory_provider,
};
use pounce_restoration::second_opinion_driver::run_second_opinion_ladder;
use std::cell::RefCell;
use std::rc::Rc;

/// One user option, typed the way `OptionsList` stores it.
#[derive(Debug, Clone, PartialEq)]
pub enum OptionValue {
    Str(String),
    Num(f64),
    Int(i32),
}

/// What the pipeline reports once the solve has finished.
#[derive(Debug, Clone)]
pub struct PipelineOutcome {
    /// The status that ships: the second-opinion ladder's, when it ran.
    pub status: ApplicationReturnStatus,
    pub statistics: SolveStatistics,
    pub second_opinion_tried: Vec<&'static str>,
    pub second_opinion_promoted_by: Option<&'static str>,
}

pub struct StandardPipeline {
    app: IpoptApplication,
}

impl StandardPipeline {
    /// Configure an application.
    ///
    /// `has_hessian = false` selects `hessian_approximation=limited-memory`
    /// and pins `mu_strategy=monotone` as POUNCE's choice (so
    /// `mu_strategy_fallback` stays on), exactly as the Python frontend does
    /// for a problem without a `hessian` method. Options in `options` are
    /// applied after those defaults and win over them.
    pub fn new(options: &[(String, OptionValue)], has_hessian: bool) -> Result<Self, String> {
        let mut app = IpoptApplication::new();
        if !has_hessian {
            let _ = app.options_mut().set_string_value(
                "hessian_approximation",
                "limited-memory",
                true,
                false,
            );
            let _ = app
                .options_mut()
                .set_string_value("mu_strategy", "monotone", true, false);
        }
        for (k, v) in options {
            if !has_hessian
                && k == "hessian_approximation"
                && let OptionValue::Str(s) = v
                && s.eq_ignore_ascii_case("exact")
            {
                return Err("hessian_approximation=exact needs a Hessian structure".to_string());
            }
            let r = match v {
                OptionValue::Str(s) => app.options_mut().set_string_value(k, s, true, false),
                OptionValue::Num(x) => app.options_mut().set_numeric_value(k, *x, true, false),
                OptionValue::Int(i) => app.options_mut().set_integer_value(k, *i, true, false),
            };
            r.map_err(|e| format!("option {k}: {}", e.message))?;
        }
        if !has_hessian && !options.iter().any(|(k, _)| k == "mu_strategy") {
            app.mark_mu_strategy_pounce_chosen();
        }
        // Only the NLP arm suspends at evaluations the way this crate
        // expects; the convex / active-set engines read the model through
        // their own paths. Pin it unless the caller chose explicitly, and
        // refuse an explicit choice of anything else.
        match options.iter().find(|(k, _)| k == "solver_selection") {
            None => {
                let _ = app
                    .options_mut()
                    .set_string_value("solver_selection", "nlp", true, false);
            }
            Some((_, OptionValue::Str(s))) if s.eq_ignore_ascii_case("nlp") => {}
            Some((_, v)) => {
                return Err(format!(
                    "a resumable solve runs on the NLP arm only; solver_selection={v:?} is not supported"
                ));
            }
        }
        app.initialize()
            .map_err(|e| format!("initialize: {}", e.message))?;

        let feral_cfg = feral_config_from_options(app.options());
        let resto_sink = app.restoration_summary_sink();
        let bff_mint = move || -> InnerBackendFactoryFactory {
            let feral_cfg = feral_cfg.clone();
            let sink = std::sync::Arc::clone(&resto_sink);
            Box::new(move || feral_backend_factory(feral_cfg.clone(), std::sync::Arc::clone(&sink)))
        };
        let resto_provider = make_default_restoration_factory_provider(
            RestoAlgorithmBuilder::new(),
            app.algorithm_builder_from_options(),
            bff_mint,
        );
        app.set_restoration_factory_provider(resto_provider);
        Ok(Self { app })
    }

    /// Run the solve and the second-opinion ladder against `tnlp`.
    pub fn run(mut self, tnlp: Rc<RefCell<dyn TNLP>>) -> PipelineOutcome {
        let app = &mut self.app;
        app.defer_end_verdict();
        let status = app.optimize_tnlp(Rc::clone(&tnlp));
        let stats = app.statistics();
        let outcome = run_second_opinion_ladder(app, tnlp, status, stats, &mut |_line| {});
        PipelineOutcome {
            status: outcome.status,
            statistics: outcome.statistics,
            second_opinion_tried: outcome.tried,
            second_opinion_promoted_by: outcome.promoted_by,
        }
    }
}

/// FERAL with the caller's `feral_*` overrides, as `pounce-py` builds it.
fn feral_backend_factory(
    feral_cfg: pounce_feral::FeralConfig,
    sink: std::sync::Arc<std::sync::Mutex<pounce_linsol::summary::LinearSolverSummary>>,
) -> LinearBackendFactory {
    Box::new(
        move |_choice: LinearSolverChoice| -> Box<dyn SparseSymLinearSolverInterface> {
            Box::new(
                pounce_feral::FeralSolverInterface::with_config(feral_cfg.clone())
                    .with_summary_sink(std::sync::Arc::clone(&sink)),
            )
        },
    )
}
