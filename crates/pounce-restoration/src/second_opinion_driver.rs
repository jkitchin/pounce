//! Driver for the second-opinion ladder: applies each rung, re-solves, and
//! resolves what the caller is told.
//!
//! The *policy* — which rungs a failure opens, what each changes, and how the
//! outcome resolves — lives in `pounce_algorithm::second_opinion` and is
//! shared. This module is the half that has to run solves, and it lives here
//! rather than beside the policy because every rung must rebuild the
//! restoration sub-IPM's factory provider (the main IPM rereads its options
//! each solve; the sub-IPM uses the provider snapshotted at the *original*
//! options, so without the rebuild the restoration leg would stay on the
//! settings that just failed) and that provider is defined in this crate.
//!
//! Why this is not inlined in the CLI, where it used to live: a caller driving
//! POUNCE from a modelling layer is the one most likely to hand over an
//! uninitialized starting point — `.nl` leaves any variable without a declared
//! guess at zero, and an origin start is where a squared slack, a homogeneous
//! quadratic or an Ackley gradient loses rank or goes non-finite. The embedder
//! surfaces needed this more than the CLI did, and had it least.
//!
//! Two things the CLI's inlined version did not have to get right, and a
//! library one does:
//!
//! * **Options are restored.** The rungs write `feral_scaling`, `mu_strategy`,
//!   `start_point_perturbation` and others into the live options list. The CLI could
//!   leave them there because the process was about to exit; a `Problem` that
//!   gets solved twice cannot, or the second solve silently inherits rung 3's
//!   displaced start. Restored to *set-ness*, not to a value: writing back a
//!   resolved `feral_scaling=auto` an env-configured run never set would
//!   override `POUNCE_FERAL_SCALING` on every later solve.
//! * **A rejected rung never reaches the caller's TNLP.** See
//!   [`SecondOpinionTnlp`].

use crate::resto_alg_builder::RestoAlgorithmBuilder;
use crate::resto_inner_solver::{
    InnerBackendFactoryFactory, make_default_restoration_factory_provider,
};
use pounce_algorithm::application::{
    IpoptApplication, default_backend_factory_with_sink, feral_config_from_options,
    ma57_config_from_options,
};
use pounce_algorithm::infeasibility_saddle::SADDLE_ESCAPE_RUNG_LABEL;
use pounce_algorithm::second_opinion::{
    PRESOLVE_RUNG_LABEL, SecondOpinionAvailability, SecondOpinionTrigger, adaptive_restart_rung,
    resolve_scaling_retry_outcome, scaling_retry_promoted, second_opinion_budget_factor,
    second_opinion_rungs,
};
use pounce_algorithm::square_system;
use pounce_common::types::{Index, Number};
use pounce_nlp::SolveStatistics;
use pounce_nlp::alg_types::SolverReturn;
use pounce_nlp::return_codes::ApplicationReturnStatus;
use pounce_nlp::tnlp::{
    BoundsInfo, InfeasibilityProof, IpoptCq, IpoptData, IterStats, Linearity, MetaData, NlpInfo,
    ScalingRequest, Solution, SparsityRequest, StartingPoint, TNLP,
};
use std::cell::{Cell, RefCell};
use std::rc::Rc;

/// What a ladder run reports back.
#[derive(Debug, Clone)]
pub struct SecondOpinionOutcome {
    /// The verdict that ships: the promoted rung's, or the original, or
    /// `Infeasible_Problem_Detected` when presolve proved the model
    /// infeasible ([`Self::proved_infeasible`], gh#1277), whatever the base
    /// solve said ([`Self::base_status`] keeps that).
    pub status: ApplicationReturnStatus,
    /// Statistics kept in lockstep with `status` — the promoted rung's on
    /// promotion, otherwise the *original* solve's. Pairing the original
    /// verdict with a failed retry's iteration count is how gh #508's report
    /// disagreed with its own `.sol`.
    pub statistics: SolveStatistics,
    /// Rung labels actually run, in order.
    pub tried: Vec<&'static str>,
    /// The rung whose re-solve was promoted, if any.
    pub promoted_by: Option<&'static str>,
    /// The verdict the ladder was opened on — the *base* solve's, before any
    /// rung ran. Equal to [`Self::status`] whenever nothing was promoted.
    ///
    /// Kept because on a promotion it is the only trace left that the base
    /// solver did not converge, and its absence is gh #850: the reported
    /// status and iteration count both become the promoted rung's, so a
    /// fixture that **lost** its baseline solve and is now only rescued by a
    /// retry reads in `scripts/sweep-fixtures.sh` as a large *improvement*.
    /// `square_flowsheet_resto` went `SolveSucceeded`/116 at `v0.10.0` to
    /// `RestorationFailed`/131 at the base solver plus a promoted 54, and the
    /// sweep showed `116 -> 54`, a 2× win.
    pub base_status: ApplicationReturnStatus,
    /// Iterations the base solve spent before the ladder opened.
    ///
    /// [`Self::statistics`] carries the **promoted rung's** count alone, so
    /// this is what the reported number is missing: on the fixture above the
    /// true cost is `131 + 54`, 3.4× what the report says.
    pub base_iteration_count: usize,
    /// Iterations spent by every rung the ladder ran, in the order of
    /// [`Self::tried`], each including its own `mu_strategy_fallback`
    /// re-solve ([`SolveStatistics::spent_iteration_count`]). With
    /// [`Self::base_iteration_count`] this is the whole cost of the solve.
    pub rung_iteration_counts: Vec<usize>,
    /// Wall-clock seconds of the base solve: the caller's `optimize_tnlp`
    /// from start to return, its own internal re-solves (mu fallback, gh#884
    /// retry, gh#983 audit) included (gh#1176). Read from
    /// [`SolveStatistics::run_wallclock_time_secs`], so it means the same on
    /// a run that never reached the ladder.
    pub base_wallclock_secs: f64,
    /// Wall-clock seconds between the base solve's return and the first
    /// rung: the ladder's probes (the saddle-escape and square-system
    /// checks). `0` when the ladder did not open.
    pub probe_wallclock_secs: f64,
    /// Wall-clock seconds each entry of [`Self::tried`] took, same order.
    /// Each solve's own "Total seconds in POUNCE" covers that solve alone,
    /// so without these the console ended on the last rung's time and read
    /// as a fraction of what the run cost (gh#1176: `24.9 s` printed on a
    /// 174 s run).
    pub rung_wallclock_secs: Vec<f64>,
    /// The rungs that were not run because the caller's `max_wall_time` /
    /// `max_cpu_time` was spent (gh#1176), in ladder order.
    pub skipped_for_time: Vec<&'static str>,
    /// The rungs that were not run because `second_opinion_budget_factor`'s
    /// bound was spent (gh#1274), in ladder order.
    pub skipped_for_budget: Vec<&'static str>,
    /// The ladder's bound under `second_opinion_budget_factor`, as
    /// `(iterations, wall-clock seconds)`; `None` when unbounded (gh#1274).
    pub budget: Option<(usize, f64)>,
    /// Presolve's proof that the model has no feasible point, when it has one
    /// (gh#1277). Set only when the proof is why no rung ran: a re-solve can
    /// promote only by converging to a feasible point, and there is none.
    pub proved_infeasible: Option<InfeasibilityProof>,
}

impl SecondOpinionOutcome {
    /// The solve report's `second_opinion` block (gh #850). One conversion,
    /// shared by the CLI's `--json-output` and Python's `report_path`.
    pub fn report_info(&self) -> pounce_solve_report::SecondOpinionInfo {
        pounce_solve_report::SecondOpinionInfo {
            tried: self.tried.iter().map(|s| s.to_string()).collect(),
            promoted_by: self.promoted_by.map(|s| s.to_string()),
            base_status: self.base_status.upstream_name().to_string(),
            base_iteration_count: self.base_iteration_count,
            rung_iteration_counts: self.rung_iteration_counts.clone(),
            total_iteration_count: self.total_iteration_count(),
            base_wallclock_secs: Some(self.base_wallclock_secs),
            probe_wallclock_secs: Some(self.probe_wallclock_secs),
            rung_wallclock_secs: self.rung_wallclock_secs.clone(),
            total_wallclock_secs: Some(self.total_wallclock_secs()),
            skipped_for_time: self
                .skipped_for_time
                .iter()
                .map(|s| s.to_string())
                .collect(),
            skipped_for_budget: self
                .skipped_for_budget
                .iter()
                .map(|s| s.to_string())
                .collect(),
            budget_iterations: self.budget.map(|(it, _)| it),
            budget_wallclock_secs: self.budget.map(|(_, w)| w),
            proved_infeasible: self.proved_infeasible.map(|p| p.summary()),
        }
    }

    /// Wall-clock seconds of the whole run: the base solve, the ladder's
    /// probes and every rung.
    pub fn total_wallclock_secs(&self) -> f64 {
        self.base_wallclock_secs
            + self.probe_wallclock_secs
            + self.rung_wallclock_secs.iter().sum::<f64>()
    }

    /// Every iteration the solve actually spent: the base solve's plus each
    /// rung's. [`Self::statistics`]'s count is one rung's.
    pub fn total_iteration_count(&self) -> usize {
        self.base_iteration_count + self.rung_iteration_counts.iter().sum::<usize>()
    }
}

impl SecondOpinionOutcome {
    /// The no-op outcome: no rung applied, nothing changed. For a caller that
    /// skips the ladder on its own grounds and still wants one type back.
    pub fn unchanged(status: ApplicationReturnStatus, statistics: SolveStatistics) -> Self {
        let base_iteration_count = statistics.spent_iteration_count().max(0) as usize;
        let base_wallclock_secs = base_run_wallclock_secs(&statistics);
        Self {
            status,
            statistics,
            tried: Vec::new(),
            promoted_by: None,
            base_status: status,
            base_iteration_count,
            rung_iteration_counts: Vec::new(),
            base_wallclock_secs,
            probe_wallclock_secs: 0.0,
            rung_wallclock_secs: Vec::new(),
            skipped_for_time: Vec::new(),
            skipped_for_budget: Vec::new(),
            budget: None,
            proved_infeasible: None,
        }
    }

    /// Did the ladder actually run anything?
    pub fn ran(&self) -> bool {
        !self.tried.is_empty()
    }

    /// Is there anything for the solve report's `second_opinion` block?
    /// True when a rung ran, and also when the ladder opened and every rung
    /// was skipped for time or budget: a skipped ladder is a fact about the
    /// run the caller needs to see, and with `ran()` alone it left no trace
    /// in the report. Also true when presolve proved the model infeasible and
    /// that proof is why no rung ran (gh#1277): otherwise a report could not
    /// tell a ladder skipped by a proof from one that never opened.
    pub fn reportable(&self) -> bool {
        self.ran()
            || !self.skipped_for_time.is_empty()
            || !self.skipped_for_budget.is_empty()
            || self.proved_infeasible.is_some()
    }
}

/// Re-solve a failed solve along several different trajectories, one at a
/// time, and promote one only if it converges.
///
/// The rungs are known before the first runs, with one exception: a
/// `mu_strategy=adaptive` rung that ends `Restoration_Failed` can add
/// [`adaptive_restart_rung`] to the end.
///
/// On a square, equality-only, constant-objective model a fifth stage
/// follows the option rungs when all of them fail:
/// [`square_system::run`] solves `c(x) = 0` directly by bounded
/// Levenberg–Marquardt and promotes only on a feasibility certificate checked
/// at the returned point (`pounce_algorithm::square_system` has the gate,
/// the method and the checks). It is recorded like a rung, as
/// [`square_system::SQUARE_SYSTEM_RUNG_LABEL`], with LM iterations in
/// [`SecondOpinionOutcome::rung_iteration_counts`].
///
/// Call this *after* a solve that returned a failing status, passing that
/// status and `app.statistics()`. Returns the original status and statistics
/// untouched when the verdict opens no ladder, when every rung is disabled or
/// already the baseline, or when no rung promotes.
///
/// `tnlp` must be the same TNLP the original solve ran on. `report` receives
/// one human-readable progress line per event; pass a no-op closure to run
/// silently.
///
/// **Not for multi-start drivers.** A failed start is routine in a multi-start
/// search, and paying several extra solves per failed start multiplies
/// cost for no benefit — `solve_nlp_batch` and the CLI's `minima` search
/// deliberately do not call this.
pub fn run_second_opinion_ladder(
    app: &mut IpoptApplication,
    tnlp: Rc<RefCell<dyn TNLP>>,
    status: ApplicationReturnStatus,
    statistics: SolveStatistics,
    report: &mut dyn FnMut(&str),
) -> SecondOpinionOutcome {
    // The run-ending verdict is released here, on every path out, because
    // every frontend calls this function unconditionally after its base solve
    // and defers the verdict before it. Releasing on the early returns too is
    // what makes that deferral safe: a run with no ladder still gets its one
    // `EXIT:` line, printed with the base status, from here.
    //
    // gh#1373: every exit also reports the run's evaluation counts, which
    // include whatever the probes and rungs below spent; the statistics a
    // rung or the base solve left carry only what had been spent by then.
    macro_rules! finish {
        ($st:expr, $outcome:expr) => {{
            if app.release_end_verdict() {
                app.print_end_verdict($st);
            }
            let mut outcome = $outcome;
            app.write_run_eval_counts(&mut outcome.statistics);
            return outcome;
        }};
    }
    // gh#1373: the probes and the square-system stage evaluate the model
    // directly, outside any `optimize_tnlp`; count them into the run too.
    let tnlp = app.count_run_evals(tnlp);

    let Some(trigger) = SecondOpinionTrigger::for_solve(status, &statistics) else {
        finish!(status, SecondOpinionOutcome::unchanged(status, statistics));
    };
    let mut avail = SecondOpinionAvailability::from_options(
        app.options(),
        trigger,
        statistics.quality_escalations.max(0) as u64,
    );
    // Rung 5's gate is a measurement of the verdict's point, so it is taken
    // here, after the solve, and only where the rung could open. It costs at
    // most 48 constraint evaluations.
    let saddle_escape = if trigger == SecondOpinionTrigger::LocalInfeasibility
        && avail.saddle_escape_retry_enabled
    {
        app.local_infeasibility_saddle_escape(&tnlp)
    } else {
        None
    };
    avail.baseline_saddle_escape_found = saddle_escape.is_some();
    // So is rung 7's: whether the scaling would change anything.
    avail.curvature_scaling_applies = avail.curvature_scaling_applies
        && avail.curvature_scaling_retry_enabled
        && trigger == SecondOpinionTrigger::StepComputationError
        && app.curvature_scaling_acts(&tnlp);
    // The presolve probe below is gated on rung 6's own switch.
    let presolve_probe_enabled = avail.presolve_retry_enabled;
    let mut rungs = second_opinion_rungs(avail);
    // The last stage, for a square constant-objective model only: solve
    // `c(x) = 0` directly once every option rung has failed. Probed before
    // anything runs, because a budget exit with no option rung reaches the
    // ladder only through it; the probe reads dimensions and bounds on every model and evaluates `∇f` only on
    // one that is already square and equality-only. It opens on every
    // trigger `for_status` admits — including a budget exit that never
    // escalated, which opens no option rung — because the hypothesis it
    // tests is not about the trajectory: it replaces the method.
    let square = square_system::probe(&tnlp, app.options()).ok();
    if rungs.is_empty() && square.is_none() {
        finish!(status, SecondOpinionOutcome::unchanged(status, statistics));
    }
    // gh#1277: a model presolve can prove infeasible runs no rung. Every
    // rung promotes only a re-solve that converged, so on a model with no
    // feasible point none can, and each would spend a whole solve finding
    // that out: 5,035 iterations over five rungs on the issue's two
    // contradictory parallel rows, after a 249-iteration base solve.
    //
    // Asked only here, once the ladder has something to run: with no rung
    // and no square stage (`second_opinion=off` among the ways to get there,
    // gh#1274) there is nothing for a proof to save, and the probe would
    // only cost a presolve initialization and change what the run reports.
    // And only while rung 6 is enabled: the probe *is* that rung's presolve,
    // so `infeasibility_presolve_retry=no` (a model presolve misbehaves on,
    // or one that must not be evaluated anywhere but its own start) keeps
    // presolve off the run entirely, probe included.
    //
    // The probe is rung 6's own first step moved ahead of the rungs: presolve
    // is wrapped and initialized exactly as that rung would, and a proof there
    // is what makes that rung's solve return `Infeasible_Problem_Detected`
    // without running. Initialization is bound tightening and the pairwise
    // linear-row check over the Jacobian's linear rows; no solve runs. A
    // proof is only certified past what the solver accepts (a bound crossing
    // above `tol`; a parallel-row gap above `max(constr_viol_tol,
    // acceptable_constr_viol_tol)` on each row),
    // so a model a rung could solve is not one presolve calls proved
    // infeasible (#380), and the witness gate withdraws it besides if any of
    // its sample points (the start, the box's midpoint, its lower and upper
    // corners) is feasible.
    //
    // A proof also settles the verdict: whatever the base solve ended on
    // (`Restoration_Failed` and `Maximum_Iterations_Exceeded` open the ladder
    // too), the model has no feasible point, so the run ships
    // `Infeasible_Problem_Detected`, as `presolve=yes` would have from the
    // start. `base_status` keeps what the base solve said.
    let probe_wall0 = pounce_common::utils::wallclock_time();
    if presolve_probe_enabled && let Some(proof) = presolve_proof(app, &tnlp) {
        report(&format!(
            "pounce: {} — presolve proves the model infeasible ({}); no re-solve can \
             converge, so the second-opinion ladder is not run.",
            trigger.describe(),
            proof.explanation(),
        ));
        let mut outcome = SecondOpinionOutcome::unchanged(status, statistics);
        outcome.proved_infeasible = Some(proof);
        outcome.status = ApplicationReturnStatus::InfeasibleProblemDetected;
        // The probe is the whole of what the ladder spent here; report it
        // where the other probes' time goes.
        outcome.probe_wallclock_secs = pounce_common::utils::wallclock_time() - probe_wall0;
        finish!(outcome.status, outcome);
    }
    let restore = OptionSnapshot::take(app);
    // gh#1176: every rung -- and the square stage -- spends what the caller's
    // `max_wall_time` / `max_cpu_time` leave of the run, not a fresh
    // allowance each. The run clock started at the base solve's
    // `optimize_tnlp`; holding it stops each rung's `optimize_tnlp` from
    // restarting it, and `charge_next_solve_to_run` writes the remainder as
    // that rung's limit. Measured on the issue's model with
    // `max_wall_time=40`: 26 + 21 + 40 + 0 + 25 s = 112 s before this.
    //
    // `app` is shadowed by the guard from here on (it derefs to the
    // application), so a panic in any rung still puts the limits, the run
    // clock and its hold back: `ffi_guard` and the Python frontend keep the
    // application after catching one.
    let base_wallclock_secs = base_run_wallclock_secs(&statistics);
    let base_iteration_count = statistics.spent_iteration_count().max(0) as usize;
    // gh#1274: the ladder's own bound, relative to the base solve. Measured
    // from the base solve's end, so the probes above are charged to it.
    let ladder_budget = second_opinion_budget_factor(app.options()).map(|k| LadderBudget {
        iterations: (k * base_iteration_count as f64).ceil().min(1e15) as usize,
        wall_secs: k * base_wallclock_secs,
        origin: app.run_clock().0 + base_wallclock_secs,
    });
    let mut app = RunBudget::take(app, ladder_budget);
    let probe_wallclock_secs =
        (pounce_common::utils::wallclock_time() - app.run_origin.0 - base_wallclock_secs).max(0.0);
    let mut rung_wallclock_secs: Vec<f64> = Vec::new();
    let mut skipped_for_time: Vec<&'static str> = Vec::new();
    let mut skipped_for_budget: Vec<&'static str> = Vec::new();
    // Set when the run's time limit or the ladder's budget ran out: no
    // further rung, and no square-system stage, runs.
    let mut stopped = false;
    // The linear-solver summary follows the same rule as the statistics:
    // every rung's `optimize_tnlp` resets and refills it, so without this the
    // caller kept the original verdict beside the last *rejected* rung's
    // factorization counts.
    let base_linsol = app.linear_solver_summary_state();
    // The announcement names the option rungs only. The square-system stage
    // is not a re-solve along another trajectory, and it narrates itself
    // when — and only when — it runs, so a ladder that a rung settles reads
    // exactly as it did before the stage existed.
    if !rungs.is_empty() {
        report(&format!(
            "pounce: {} — re-solving along {} different trajector{} before \
             believing it (second-opinion ladder: {}).",
            trigger.describe(),
            rungs.len(),
            if rungs.len() == 1 { "y" } else { "ies" },
            rungs.iter().map(|r| r.label).collect::<Vec<_>>().join(", "),
        ));
    }

    // Every rung solves through this gate, so a rung that is not promoted
    // never reaches the caller's `finalize_solution`.
    let gate = Rc::new(RefCell::new(SecondOpinionTnlp::new(Rc::clone(&tnlp))));
    let gated: Rc<RefCell<dyn TNLP>> = gate.clone();

    let mut retry_status = status;
    let mut retry_stats = statistics.clone();
    let mut tried: Vec<&'static str> = Vec::new();
    let mut rung_iteration_counts: Vec<usize> = Vec::new();
    let mut promoted_by = None;
    let base_status = status;
    // Every rung below is a fresh `optimize_tnlp` on the SAME problem, so the
    // application must not treat each one as a new run and reprint the
    // Ipopt-style problem-statistics header: a four-rung ladder emitted five
    // identical copies of it. Cleared unconditionally after the loop — there
    // is one exit path, the promoting rung `break`s to it.
    app.set_in_retry_sequence(true);
    // By index, because a rung's result can add one to the end
    // (`adaptive_restart_rung`).
    let mut next = 0;
    while let Some(rung) = rungs.get(next).cloned() {
        next += 1;
        // Undo the previous rung before applying this one. The ladder tests
        // one difference from the *baseline* at a time (gh #524), and the
        // baseline includes which knobs the caller left **unset** — writing
        // an unset knob back as its resolved value is a semantic no-op only
        // if nothing branches on set-ness, and things do:
        // `is_mu_strategy_fallback_enabled` is default-on exactly while
        // `mu_strategy` is unset. The snapshot restores set-ness, so this is
        // the true baseline; the rung then sets only its own knob.
        restore.apply(&mut app);
        let spent: usize = rung_iteration_counts.iter().sum();
        match app.charge_rung(spent) {
            Charge::Run => {}
            Charge::OutOfTime => {
                stopped = true;
                skipped_for_time.extend(rungs[tried.len()..].iter().map(|r| r.label));
                if square.is_some() {
                    skipped_for_time.push(square_system::SQUARE_SYSTEM_RUNG_LABEL);
                }
                report(&format!(
                    "pounce: the run's time limit is spent; not running {} \
                     (max_wall_time / max_cpu_time cover the whole run, ladder \
                     included).",
                    skipped_for_time.join(", "),
                ));
                break;
            }
            Charge::OutOfBudget => {
                stopped = true;
                skipped_for_budget.extend(rungs[tried.len()..].iter().map(|r| r.label));
                if square.is_some() {
                    skipped_for_budget.push(square_system::SQUARE_SYSTEM_RUNG_LABEL);
                }
                report(&describe_budget_spent(
                    app.ladder,
                    spent,
                    &skipped_for_budget,
                ));
                break;
            }
        }
        report(&format!(
            "pounce: second opinion — re-solving with {}…",
            rung.label
        ));
        for assignment in &rung.assignments {
            let _ = app.options_mut().read_from_str(assignment, true);
        }
        // Rung 5 changes no option: it starts from the probe's point. Set for
        // this rung only, and cleared by the next rung's line.
        let escape_start = (rung.label == SADDLE_ESCAPE_RUNG_LABEL)
            .then(|| saddle_escape.as_ref())
            .flatten();
        if let Some(e) = escape_start {
            report(&format!(
                "pounce: the infeasibility verdict's point is not a local minimizer of the \
                 constraint violation — a relative step of {:.0e} lowers the max violation \
                 from {:.6e}, and {} times that step reaches {:.6e}; restarting from there.",
                e.step, e.theta_at_verdict, e.multiple, e.theta_escaped,
            ));
        }
        gate.borrow()
            .set_start_override(escape_start.map(|e| e.x.clone()));
        // Rebuild the restoration provider at this rung's options — see the
        // module docs.
        let feral_cfg = feral_config_from_options(app.options());
        // Re-read at this rung's options, same as the feral config above: a
        // rung may set `linear_solver` or an `ma57_*` knob, and the provider is
        // rebuilt precisely so the sub-IPM sees the rung and not the baseline.
        let ma57_cfg = ma57_config_from_options(app.options(), "resto.");
        let resto_sink = app.restoration_summary_sink();
        let bff_mint = move || -> InnerBackendFactoryFactory {
            let feral_cfg = feral_cfg.clone();
            let ma57_cfg = ma57_cfg.clone();
            let sink = std::sync::Arc::clone(&resto_sink);
            Box::new(move || {
                default_backend_factory_with_sink(
                    feral_cfg.clone(),
                    ma57_cfg.clone(),
                    std::sync::Arc::clone(&sink),
                )
            })
        };
        let alg_builder = app.algorithm_builder_from_options();
        app.set_restoration_factory_provider(make_default_restoration_factory_provider(
            RestoAlgorithmBuilder::new(),
            alg_builder,
            bff_mint,
        ));

        // Rung 6 solves the model through the presolve layer (gh#1176). It is
        // wrapped here rather than switched on by option, because the CLI,
        // `pounce-rs` and WASM materialize presolve outside the application
        // and mark it applied, so `presolve yes` would change nothing for
        // them. Outside the gate, so the gate sees presolve's postsolved
        // answer in the original problem's space, and a frontend that reads
        // `finalize_solution` gets the original model's duals. The
        // application does not wrap a second time: the `presolve` option is
        // still the baseline's `no`, which is what opened the rung.
        let solve_tnlp: Rc<RefCell<dyn TNLP>> = if rung.label == PRESOLVE_RUNG_LABEL {
            // `charge_rung` has written the run's remainder into the options.
            let limit = |name: &str| {
                app.options()
                    .get_numeric_value(name, "")
                    .map_or(1e6, |(v, _)| v)
            };
            let limits = (limit("max_wall_time"), limit("max_cpu_time"));
            match presolve_wrapper(&app, Rc::clone(&gated), limits) {
                Some(w) => w,
                None => {
                    report(&format!(
                        "pounce: {} could not read the presolve options; skipping it.",
                        rung.label
                    ));
                    continue;
                }
            }
        } else {
            Rc::clone(&gated)
        };
        let rung_wall0 = pounce_common::utils::wallclock_time();
        retry_status = app.optimize_tnlp(solve_tnlp);
        rung_wallclock_secs.push(pounce_common::utils::wallclock_time() - rung_wall0);
        retry_stats = app.statistics();
        if let Some(line) = app
            .start_conditioner_report()
            .and_then(|r| describe_jitter_halvings(&r))
        {
            report(&line);
        }
        tried.push(rung.label);
        rung_iteration_counts.push(retry_stats.spent_iteration_count().max(0) as usize);
        if scaling_retry_promoted(retry_status) {
            report(&format!(
                "pounce: {} re-solve recovered the problem — promoting ({retry_status:?}).",
                rung.label
            ));
            promoted_by = Some(rung.label);
            break;
        }
        report(&format!(
            "pounce: {} re-solve did not recover ({retry_status:?}).",
            rung.label
        ));
        rungs.extend(adaptive_restart_rung(&avail, &rung, retry_status));
    }
    app.set_in_retry_sequence(false);
    gate.borrow().set_start_override(None);
    // The option rungs above each write one knob; the square-system stage
    // reads `tol`, `constr_viol_tol`, the scaling options and the `feral_*`
    // configuration, and must read the caller's, not the last rung's.
    restore.apply(&mut app);
    let mut square_promoted = false;
    // Charged like a rung. Already listed as skipped if the option rungs ran
    // the budget out.
    let square_runs = square.is_some() && promoted_by.is_none() && !stopped && {
        let spent: usize = rung_iteration_counts.iter().sum();
        match app.charge_rung(spent) {
            Charge::Run => true,
            Charge::OutOfTime => {
                skipped_for_time.push(square_system::SQUARE_SYSTEM_RUNG_LABEL);
                report(&format!(
                    "pounce: the run's time limit is spent; not running {}.",
                    square_system::SQUARE_SYSTEM_RUNG_LABEL
                ));
                false
            }
            Charge::OutOfBudget => {
                skipped_for_budget.push(square_system::SQUARE_SYSTEM_RUNG_LABEL);
                report(&describe_budget_spent(
                    app.ladder,
                    spent,
                    &skipped_for_budget,
                ));
                false
            }
        }
    };
    if let (None, Some(plan), true) = (promoted_by, square.as_ref(), square_runs) {
        let label = square_system::SQUARE_SYSTEM_RUNG_LABEL;
        // Says only what the probe established: the shape, and `∇f = 0` at
        // the start. "Constant objective" is not known here — it is
        // re-checked at the returned point, and the line says so. The
        // verdict is named without `describe()`'s escalation clause, which
        // is false on a budget exit that never escalated.
        let escalations = statistics.quality_escalations.max(0);
        let how = match (trigger, escalations) {
            (SecondOpinionTrigger::IterationLimit, 0) => String::new(),
            (SecondOpinionTrigger::IterationLimit, k) => {
                format!(" after {k} factorization escalation(s)")
            }
            _ => String::new(),
        };
        let after_rungs = if tried.is_empty() {
            String::new()
        } else {
            format!(" and {} option rung(s) failed", tried.len())
        };
        report(&format!(
            "pounce: {}{how}{after_rungs} — the model is square and equality-only, \
             with ∇f exactly zero at the starting point; solving c(x) = 0 directly \
             ({label}: bounded Levenberg–Marquardt on the constraint Jacobian; \
             promoted only if the returned point is feasible and ∇f is exactly \
             zero there too)…",
            trigger.verdict(),
        ));
        let backend = square_system::default_backend(app.options());
        let square_wall0 = pounce_common::utils::wallclock_time();
        let out = square_system::run(
            plan,
            &tnlp,
            app.options(),
            backend,
            square_system::RunOptions {
                capture_iterations: app.iter_history_enabled(),
            },
        );
        rung_wallclock_secs.push(pounce_common::utils::wallclock_time() - square_wall0);
        tried.push(label);
        rung_iteration_counts.push(out.lm.iterations);
        if out.accepted {
            report(&format!(
                "pounce: {label} recovered the problem in {} iteration(s), max|c| = {:.3e} \
                 (scaled {:.3e}) — promoting (SolveSucceeded; multipliers reported as zero).",
                out.lm.iterations, out.violation.1, out.violation.0,
            ));
            promoted_by = Some(label);
            retry_status = ApplicationReturnStatus::SolveSucceeded;
            retry_stats = out.statistics;
            square_promoted = true;
        } else {
            report(&format!(
                "pounce: {label} did not recover ({}).",
                out.reason
            ));
        }
    }
    app.put_back(false);
    if promoted_by.is_none() {
        report(&format!(
            "pounce: keeping the original {} verdict; it survived {} \
             independent re-solve(s) ({}).",
            status.upstream_name(),
            tried.len(),
            tried.join(", "),
        ));
    }
    let rungs_wall: f64 = rung_wallclock_secs.iter().sum();
    let total_wall = base_wallclock_secs + probe_wallclock_secs + rungs_wall;
    report(&format!(
        "pounce: total wall time {total_wall:.3} s ({base_wallclock_secs:.3} s base solve + \
         {probe_wallclock_secs:.3} s ladder setup + {rungs_wall:.3} s over {} re-solve(s)); \
         each \"Total seconds in POUNCE\" above covers one solve.",
        rung_wallclock_secs.len(),
    ));
    // A square-system promotion factored with its own backend and no
    // summary sink, so the summary still describes an interior-point solve;
    // it should be the base solve's, as on a non-promoting ladder, not the
    // last rejected rung's.
    if !scaling_retry_promoted(retry_status) || square_promoted {
        app.restore_linear_solver_summary_state(base_linsol);
    }

    let (status, statistics) =
        resolve_scaling_retry_outcome(status, retry_status, statistics, retry_stats);
    // After `resolve_scaling_retry_outcome`, so the verdict is the one that
    // actually ships — the promoted rung's when a rung promoted, the base
    // one when none did. Printing it before this line is how the console
    // used to end on a verdict the `.sol` never held (gh#508).
    if app.release_end_verdict() {
        app.print_end_verdict(status);
    }
    let mut statistics = statistics;
    app.write_run_eval_counts(&mut statistics);
    SecondOpinionOutcome {
        status,
        statistics,
        tried,
        promoted_by,
        base_status,
        base_iteration_count,
        rung_iteration_counts,
        base_wallclock_secs,
        probe_wallclock_secs,
        rung_wallclock_secs,
        skipped_for_time,
        skipped_for_budget,
        budget: ladder_budget.map(|b| (b.iterations, b.wall_secs)),
        proved_infeasible: None,
    }
}

/// Presolve's infeasibility proof for `tnlp`, if it has one: the model's own
/// when it already sits behind presolve, otherwise from a presolve layer
/// built and initialized as rung 6 builds it (gh#1277). Initialization runs
/// no solve and never calls `finalize_solution`.
fn presolve_proof(
    app: &IpoptApplication,
    tnlp: &Rc<RefCell<dyn TNLP>>,
) -> Option<InfeasibilityProof> {
    if let Some(proof) = tnlp.borrow().presolve_infeasibility_proof() {
        return Some(proof);
    }
    if tnlp.borrow().is_presolve_wrapper() {
        // Already presolved and nothing proved: a second layer would see the
        // same rows.
        return None;
    }
    // What the run has left, not the caller's whole limit: the probe runs
    // after the base solve and before `RunBudget` writes the remainder into
    // the options, so reading `max_wall_time` here would let a run whose base
    // solve spent 9.9 s of `max_wall_time=10` overrun. A spent limit means no
    // probe at all.
    let (wall_left, cpu_left) = app.run_time_left();
    if wall_left.is_some_and(|t| t <= 0.0) || cpu_left.is_some_and(|t| t <= 0.0) {
        return None;
    }
    let probe = presolve_wrapper(
        app,
        Rc::clone(tnlp),
        (wall_left.unwrap_or(1e6), cpu_left.unwrap_or(1e6)),
    )?;
    probe.borrow_mut().get_nlp_info()?;
    // `return` drops the `borrow()` guard at the end of this statement, before
    // `probe` itself; as a block tail it would outlive it.
    return probe.borrow().presolve_infeasibility_proof();
}

/// The console line for a ladder whose `second_opinion_budget_factor` bound
/// is spent (gh#1274).
fn describe_budget_spent(
    budget: Option<LadderBudget>,
    spent: usize,
    skipped: &[&'static str],
) -> String {
    let bound = budget.map_or_else(String::new, |b| {
        format!(
            " ({spent} of {} iteration(s), {:.3} s of wall time allowed)",
            b.iterations, b.wall_secs
        )
    });
    format!(
        "pounce: the second-opinion budget is spent{bound}; not running {} \
         (second_opinion_budget_factor bounds the ladder relative to the base solve).",
        skipped.join(", "),
    )
}

/// Rung 6's model: `tnlp` behind the presolve layer, configured from the
/// rung's options with presolve switched on, and with presolve and
/// postsolve's dual recovery bounded by `(wall, cpu)` seconds, what is left
/// of the run, as the CLI bounds its own presolve (gh#1196). The rung passes
/// the remainder `charge_rung` wrote into the options; the gh#1277 probe,
/// which runs before that, passes `run_time_left` directly. `None` when the
/// presolve options do not parse.
fn presolve_wrapper(
    app: &IpoptApplication,
    tnlp: Rc<RefCell<dyn TNLP>>,
    (wall_limit, cpu_limit): (Number, Number),
) -> Option<Rc<RefCell<dyn TNLP>>> {
    let mut opts = pounce_presolve::PresolveOptions::from_options_list(app.options()).ok()?;
    opts.enabled = true;
    let mut p = pounce_presolve::PresolveTnlp::new(tnlp, opts);
    p.set_deadline(Some(pounce_common::timing::Deadline::new(
        wall_limit, cpu_limit,
    )));
    Some(Rc::new(RefCell::new(p)))
}

/// The base solve's wall time: the whole `optimize_tnlp` when the
/// application recorded it, else (statistics built by hand, or by a solve
/// predating the field) the returned attempt's own.
fn base_run_wallclock_secs(statistics: &SolveStatistics) -> f64 {
    if statistics.run_wallclock_time_secs > 0.0 {
        statistics.run_wallclock_time_secs
    } else {
        statistics.total_wallclock_time_secs
    }
}

/// The console line for a displaced start that had to be pulled back toward
/// the original point before the model would evaluate (gh#1176), or that
/// never evaluated at all; `None` when the first draw evaluated.
fn describe_jitter_halvings(
    r: &pounce_nlp::start_conditioner::ConditionerReport,
) -> Option<String> {
    if r.unevaluable {
        Some(format!(
            "pounce: the perturbed start did not evaluate to finite values, nor did any \
             displacement down to 2^-{} of it; the full draw was used.",
            pounce_nlp::start_conditioner::MAX_JITTER_HALVINGS
        ))
    } else if r.halvings > 0 {
        Some(format!(
            "pounce: the perturbed start did not evaluate to finite values; the \
             displacement was halved {} time(s) until it did (max shift {:.3e}).",
            r.halvings, r.max_shift
        ))
    } else {
        None
    }
}

/// The caller's time limits and run clock as the ladder found them, so each
/// rung can be charged to the run and everything put back afterwards
/// (gh#1176). A guard: it holds the application and derefs to it, and
/// `Drop` puts everything back, so an unwinding rung cannot leave the clock
/// held or a rung's remainder standing as the caller's limit.
struct RunBudget<'a> {
    app: &'a mut IpoptApplication,
    wall: pounce_common::options_list::OptionEntrySnapshot,
    cpu: pounce_common::options_list::OptionEntrySnapshot,
    /// `max_iter` and `mu_strategy_fallback` as the caller left them: a rung
    /// the ladder budget caps runs with both rewritten (gh#1274).
    max_iter: pounce_common::options_list::OptionEntrySnapshot,
    mu_strategy_fallback: pounce_common::options_list::OptionEntrySnapshot,
    run_origin: (f64, f64),
    /// `second_opinion_budget_factor`'s bound, if one is set.
    ladder: Option<LadderBudget>,
    /// gh#1291: the rungs are trajectories `1, 2, ...` of the base solve's
    /// run, whose own scope ended when its `optimize_tnlp` returned. `None`
    /// under an outer driver that already holds the run (and its count).
    _trajectory: Option<pounce_nlp::trajectory::RunScope>,
}

/// The ladder's own spending bound (gh#1274): what the rungs together may
/// spend, and when the ladder's clock started (the base solve's end).
#[derive(Debug, Clone, Copy)]
struct LadderBudget {
    iterations: usize,
    wall_secs: f64,
    origin: f64,
}

/// Whether the next rung may run, and if not, which limit stopped it.
enum Charge {
    Run,
    /// The caller's `max_wall_time` / `max_cpu_time` is spent (gh#1176).
    OutOfTime,
    /// `second_opinion_budget_factor`'s bound is spent (gh#1274).
    OutOfBudget,
}

impl<'a> RunBudget<'a> {
    fn take(app: &'a mut IpoptApplication, ladder: Option<LadderBudget>) -> Self {
        let _trajectory = (!app.run_clock_held()).then(pounce_nlp::trajectory::resume_last_run);
        app.hold_run_clock(true);
        Self {
            _trajectory,
            wall: app.options().snapshot_entry("max_wall_time"),
            cpu: app.options().snapshot_entry("max_cpu_time"),
            max_iter: app.options().snapshot_entry("max_iter"),
            mu_strategy_fallback: app.options().snapshot_entry("mu_strategy_fallback"),
            run_origin: app.run_clock(),
            ladder,
            app,
        }
    }

    /// Set the next solve's limits to what is left of the run. `false` when
    /// a limit the caller set is already spent: the next solve must not run.
    ///
    /// The interior point measures its deadline from the run clock and would
    /// need none of this; the convex arms and the square-system stage measure
    /// `max_wall_time` from their own start, so the remainder is written as
    /// the limit and the clock restarted with it, which reads the same to
    /// both.
    ///
    /// Under a ladder budget (gh#1274) the next solve also gets at most what
    /// is left of it: `max_wall_time` lowered to the ladder's remaining time
    /// (written even when the caller set no limit, and put back unset), and
    /// `max_iter` lowered to the remaining iterations, never raised above the
    /// caller's. A solve whose `max_iter` was lowered also runs without
    /// `mu_strategy_fallback` -- unless the caller set it, when it is theirs
    /// -- because the fallback would read the budget's cap as a stall and
    /// spend the budget a second time. `pounce_restoration::mpcc_driver`
    /// budgets its solves by the same rule. `spent` is what the rungs have
    /// spent so far.
    fn charge_rung(&mut self, spent: usize) -> Charge {
        self.put_back(true);
        let (wall_left, cpu_left) = self.app.run_time_left();
        if wall_left.is_some_and(|t| t <= 0.0) || cpu_left.is_some_and(|t| t <= 0.0) {
            return Charge::OutOfTime;
        }
        let mut wall = wall_left;
        if let Some(b) = self.ladder {
            let iters_left = b.iterations.saturating_sub(spent);
            let ladder_wall_left =
                b.wall_secs - (pounce_common::utils::wallclock_time() - b.origin);
            if iters_left == 0 || ladder_wall_left <= 0.0 {
                return Charge::OutOfBudget;
            }
            wall = Some(wall.map_or(ladder_wall_left, |w| w.min(ladder_wall_left)));
            let caller_max_iter = self
                .app
                .options()
                .get_integer_value("max_iter", "")
                .map_or(3000, |(v, _)| v.max(0) as usize);
            if iters_left < caller_max_iter {
                let caller_set_fallback = matches!(
                    self.app
                        .options()
                        .get_bool_value("mu_strategy_fallback", ""),
                    Ok((_, true))
                );
                let opts = self.app.options_mut();
                let _ = opts.read_from_str(&format!("max_iter {iters_left}\n"), true);
                if !caller_set_fallback {
                    let _ = opts.read_from_str("mu_strategy_fallback no\n", true);
                }
            }
        }
        self.app.charge_next_solve_to_run(wall, cpu_left);
        Charge::Run
    }

    /// The caller's limits and run origin back; the hold kept only while
    /// more rungs are to be charged. Idempotent, so `Drop` may repeat it.
    fn put_back(&mut self, keep_hold: bool) {
        let opts = self.app.options_mut();
        opts.restore_entry("max_wall_time", self.wall.clone());
        opts.restore_entry("max_cpu_time", self.cpu.clone());
        opts.restore_entry("max_iter", self.max_iter.clone());
        opts.restore_entry("mu_strategy_fallback", self.mu_strategy_fallback.clone());
        self.app.set_run_clock(self.run_origin);
        self.app.hold_run_clock(keep_hold);
    }
}

impl std::ops::Deref for RunBudget<'_> {
    type Target = IpoptApplication;
    fn deref(&self) -> &IpoptApplication {
        self.app
    }
}

impl std::ops::DerefMut for RunBudget<'_> {
    fn deref_mut(&mut self) -> &mut IpoptApplication {
        self.app
    }
}

impl Drop for RunBudget<'_> {
    fn drop(&mut self) {
        self.put_back(false);
    }
}

/// The four options the rungs write, captured well enough to put back.
///
/// `Option<String>` / `Option<f64>` is "was it set", not "what does it read
/// as": an unset `feral_scaling` still *reads* as a resolved strategy, and
/// writing that back would pin a value the caller never chose — overriding
/// `POUNCE_FERAL_SCALING` on every subsequent solve of the same application.
struct OptionSnapshot {
    feral_scaling: Option<String>,
    mu_strategy: Option<String>,
    start_point_perturbation: Option<Number>,
    /// gh#857's rung. A `bool` and not a `String`: it is registered as a
    /// bool option, and `Option<bool>` here is still "was it set" — the
    /// default is `yes`, so writing back a resolved `yes` on a knob the
    /// caller never touched would pin it against a future default change,
    /// which is the same class of bug the `mu_strategy` note above records.
    feral_increase_quality: Option<bool>,
    hessian_diagonal_scaling: Option<String>,
}

impl OptionSnapshot {
    fn take(app: &IpoptApplication) -> Self {
        let opts = app.options();
        let string_if_set = |tag: &str| {
            opts.get_string_value(tag, "")
                .ok()
                .and_then(|(v, found)| found.then_some(v))
        };
        Self {
            feral_scaling: string_if_set("feral_scaling"),
            mu_strategy: string_if_set("mu_strategy"),
            start_point_perturbation: opts
                .get_numeric_value("start_point_perturbation", "")
                .ok()
                .and_then(|(v, found)| found.then_some(v)),
            feral_increase_quality: opts
                .get_bool_value("feral_increase_quality", "")
                .ok()
                .and_then(|(v, found)| found.then_some(v)),
            hessian_diagonal_scaling: string_if_set("hessian_diagonal_scaling"),
        }
    }

    /// Restore the five knobs to the baseline's **set-ness**, not merely
    /// its values: a knob the caller left unset is `unset_value`d, never
    /// written back as whatever it resolved to. Called before every rung
    /// as well as once at the end, so `&self`.
    fn apply(&self, app: &mut IpoptApplication) {
        let opts = app.options_mut();
        match &self.feral_scaling {
            Some(v) => {
                let _ = opts.set_string_value("feral_scaling", v, true, true);
            }
            None => {
                opts.unset_value("feral_scaling");
            }
        }
        match &self.mu_strategy {
            Some(v) => {
                let _ = opts.set_string_value("mu_strategy", v, true, true);
            }
            None => {
                opts.unset_value("mu_strategy");
            }
        }
        match self.start_point_perturbation {
            Some(v) => {
                let _ = opts.set_numeric_value("start_point_perturbation", v, true, true);
            }
            None => {
                opts.unset_value("start_point_perturbation");
            }
        }
        match self.feral_increase_quality {
            Some(v) => {
                let _ = opts.set_bool_value("feral_increase_quality", v, true, true);
            }
            None => {
                opts.unset_value("feral_increase_quality");
            }
        }
        match &self.hessian_diagonal_scaling {
            Some(v) => {
                let _ = opts.set_string_value("hessian_diagonal_scaling", v, true, true);
            }
            None => {
                opts.unset_value("hessian_diagonal_scaling");
            }
        }
    }
}

/// Transparent TNLP decorator that forwards `finalize_solution` **only for a
/// solve that converged**.
///
/// Each rung is a full `optimize_tnlp` through the same TNLP, so each rung's
/// `finalize_solution` overwrites whatever the previous solve recorded — the
/// IPM's `on_converged` capture, `CountingTnlp`'s, and `PyTnlp`'s
/// `state.final_*` alike. Resolving `status` and the statistics afterwards
/// cannot undo that: it never has a handle on the solution vectors. The result
/// was a caller holding the *original verdict* over the **last rejected
/// rung's iterate** — a point the solver had just decided not to believe —
/// with a status line identical either way, so nothing downstream that checks
/// status could see it. Measured on `cresc100`, `discs`, `launch` (rungs 1–2)
/// and `himmelbj` (rung 3).
///
/// Gating here rather than snapshotting in each caller is what makes the fix
/// hold for every embedder, including ones whose solution state this crate
/// cannot reach. It works because the ladder stops at the first promotion, so
/// at most one rung ever converges and it is by construction the winner; every
/// other rung is silently dropped and the caller keeps the answer the original
/// solve gave it.
///
/// The gate reads `Solution::status`, which is the same convergence fact
/// `scaling_retry_promoted` tests one level up —
/// `Success`/`StopAtAcceptablePoint` there are `Solve_Succeeded`/
/// `Solved_To_Acceptable_Level` here. `promoting_solver_return` and
/// `scaling_retry_promoted` are pinned against each other by test.
pub struct SecondOpinionTnlp {
    inner: Rc<RefCell<dyn TNLP>>,
    /// Number of `finalize_solution` calls suppressed, for tests.
    suppressed: Cell<u32>,
    /// The primal starting point for the current rung in place of the
    /// model's, when the rung sets one (rung 5). Multipliers still come from
    /// the model.
    start_override: RefCell<Option<Vec<Number>>>,
}

/// Does a solve that ended in this `SolverReturn` get to speak to the caller?
///
/// The `SolverReturn` mirror of `scaling_retry_promoted`. Kept as a named
/// function rather than an inline `matches!` so the pairing is testable.
pub fn promoting_solver_return(status: SolverReturn) -> bool {
    matches!(
        status,
        SolverReturn::Success | SolverReturn::StopAtAcceptablePoint
    )
}

impl SecondOpinionTnlp {
    fn new(inner: Rc<RefCell<dyn TNLP>>) -> Self {
        Self {
            inner,
            suppressed: Cell::new(0),
            start_override: RefCell::new(None),
        }
    }

    /// How many rejected rungs were kept away from the caller.
    pub fn suppressed_finalizations(&self) -> u32 {
        self.suppressed.get()
    }

    /// Start the next solve from `x` instead of the model's starting point,
    /// or from the model's again with `None`.
    pub fn set_start_override(&self, x: Option<Vec<Number>>) {
        *self.start_override.borrow_mut() = x;
    }
}

impl TNLP for SecondOpinionTnlp {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        self.inner.borrow_mut().get_nlp_info()
    }

    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        self.inner.borrow_mut().get_bounds_info(b)
    }

    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        let StartingPoint {
            init_x,
            x,
            init_z,
            z_l,
            z_u,
            init_lambda,
            lambda,
        } = sp;
        let ok = self.inner.borrow_mut().get_starting_point(StartingPoint {
            init_x,
            x: &mut *x,
            init_z,
            z_l,
            z_u,
            init_lambda,
            lambda,
        });
        if init_x
            && let Some(start) = self.start_override.borrow().as_ref()
            && start.len() == x.len()
        {
            x.copy_from_slice(start);
            return true;
        }
        ok
    }

    fn eval_f(&mut self, x: &[Number], new_x: bool) -> Option<Number> {
        self.inner.borrow_mut().eval_f(x, new_x)
    }

    fn eval_grad_f(&mut self, x: &[Number], new_x: bool, grad_f: &mut [Number]) -> bool {
        self.inner.borrow_mut().eval_grad_f(x, new_x, grad_f)
    }

    fn eval_g(&mut self, x: &[Number], new_x: bool, g: &mut [Number]) -> bool {
        self.inner.borrow_mut().eval_g(x, new_x, g)
    }

    fn eval_jac_g(&mut self, x: Option<&[Number]>, new_x: bool, mode: SparsityRequest<'_>) -> bool {
        self.inner.borrow_mut().eval_jac_g(x, new_x, mode)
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

    fn finalize_solution(&mut self, sol: Solution<'_>, ip_data: &IpoptData, ip_cq: &IpoptCq) {
        if !promoting_solver_return(sol.status) {
            self.suppressed.set(self.suppressed.get() + 1);
            return;
        }
        self.inner
            .borrow_mut()
            .finalize_solution(sol, ip_data, ip_cq);
    }

    fn get_var_con_metadata(&mut self, var: &mut MetaData, con: &mut MetaData) -> bool {
        self.inner.borrow_mut().get_var_con_metadata(var, con)
    }

    fn get_scaling_parameters(&mut self, req: ScalingRequest<'_>) -> bool {
        self.inner.borrow_mut().get_scaling_parameters(req)
    }

    fn get_variables_linearity(&mut self, types: &mut [Linearity]) -> bool {
        self.inner.borrow_mut().get_variables_linearity(types)
    }

    fn get_objective_variables_linearity(&mut self, types: &mut [Linearity]) -> bool {
        self.inner
            .borrow_mut()
            .get_objective_variables_linearity(types)
    }

    fn get_constraints_linearity(&mut self, types: &mut [Linearity]) -> bool {
        self.inner.borrow_mut().get_constraints_linearity(types)
    }

    fn get_number_of_nonlinear_variables(&mut self) -> Index {
        self.inner.borrow_mut().get_number_of_nonlinear_variables()
    }

    fn derivative_proofs(&mut self) -> pounce_nlp::constant_derivatives::DerivativeProofs {
        self.inner.borrow_mut().derivative_proofs()
    }

    fn get_list_of_nonlinear_variables(&mut self, pos: &mut [Index]) -> bool {
        self.inner.borrow_mut().get_list_of_nonlinear_variables(pos)
    }

    fn hessian_from_algebra(&self) -> bool {
        self.inner.borrow().hessian_from_algebra()
    }

    fn wants_intermediate_callback(&self) -> bool {
        self.inner.borrow().wants_intermediate_callback()
    }

    // A decorator that forwards `intermediate_callback` must forward this too
    // (the trait's own rule): without it a retry solve never materialises the
    // user-space iterate, and `GetIpoptCurrentViolations(scaled=FALSE)` read
    // FALSE inside every retry `IpoptSolve` runs by default.
    fn wants_current_iterate(&self) -> bool {
        self.inner.borrow().wants_current_iterate()
    }

    fn update_with_barrier(&mut self, mu: Number) -> bool {
        self.inner.borrow_mut().update_with_barrier(mu)
    }

    fn intermediate_callback(
        &mut self,
        stats: IterStats,
        ip_data: &IpoptData,
        ip_cq: &IpoptCq,
    ) -> bool {
        self.inner
            .borrow_mut()
            .intermediate_callback(stats, ip_data, ip_cq)
    }

    fn finalize_metadata(&mut self, var: &MetaData, con: &MetaData) {
        self.inner.borrow_mut().finalize_metadata(var, con)
    }

    fn presolve_infeasibility_proof(&self) -> Option<InfeasibilityProof> {
        self.inner.borrow().presolve_infeasibility_proof()
    }

    fn presolve_requests_l1_penalty(&self) -> bool {
        self.inner.borrow().presolve_requests_l1_penalty()
    }

    // The two below are what makes a decorator *transparent* rather than
    // merely forwarding: they are what a caller above uses to see what is
    // underneath. Falling through to the trait defaults reports `false` /
    // `None`, i.e. "there is no presolve wrapper and no scaling under me",
    // which is a lie this type is in no position to tell -- it does not know
    // what it wraps.
    //
    // No live path reaches the failure today: `optimize_tnlp` only calls
    // `wrap_from_options` when `presolve_already_applied` is unset, the CLI
    // sets it, and no other entry point pre-wraps. It bites a caller who
    // calls `wrap_with_presolve` themselves *and* leaves `presolve=yes` --
    // the original solve gets one wrapper and every rung gets two, so the
    // rung stops being "baseline plus one knob", which is the whole contract
    // (gh #524). Forwarding costs two lines and removes the need to re-derive
    // that reachability argument every time something upstream moves.
    fn is_presolve_wrapper(&self) -> bool {
        self.inner.borrow().is_presolve_wrapper()
    }

    fn scaling_factors(&self) -> Option<Vec<Number>> {
        self.inner.borrow().scaling_factors()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pounce_algorithm::second_opinion::scaling_retry_promoted;
    use pounce_common::options_list::OptionsList;

    /// A model that *is* a presolve wrapper and *does* carry scaling factors,
    /// so the decorator has something real to hide.
    struct Underneath;

    impl TNLP for Underneath {
        fn get_nlp_info(&mut self) -> Option<NlpInfo> {
            None
        }
        fn get_bounds_info(&mut self, _b: BoundsInfo<'_>) -> bool {
            false
        }
        fn get_starting_point(&mut self, _sp: StartingPoint<'_>) -> bool {
            false
        }
        fn eval_f(&mut self, _x: &[Number], _n: bool) -> Option<Number> {
            None
        }
        fn eval_grad_f(&mut self, _x: &[Number], _n: bool, _g: &mut [Number]) -> bool {
            false
        }
        fn eval_g(&mut self, _x: &[Number], _n: bool, _g: &mut [Number]) -> bool {
            false
        }
        fn eval_jac_g(
            &mut self,
            _x: Option<&[Number]>,
            _n: bool,
            _mode: SparsityRequest<'_>,
        ) -> bool {
            false
        }
        fn eval_h(
            &mut self,
            _x: Option<&[Number]>,
            _n: bool,
            _o: Number,
            _l: Option<&[Number]>,
            _nl: bool,
            _mode: SparsityRequest<'_>,
        ) -> bool {
            false
        }
        fn finalize_solution(&mut self, _s: Solution<'_>, _d: &IpoptData, _c: &IpoptCq) {}
        fn is_presolve_wrapper(&self) -> bool {
            true
        }
        fn scaling_factors(&self) -> Option<Vec<Number>> {
            Some(vec![2.0, 4.0])
        }
    }

    /// The decorator has to answer these two for the model *underneath* it.
    /// Both have trait defaults that are plausible-looking lies (`false` /
    /// `None`) for a decorator, so forgetting to forward one is silent: the
    /// caller above concludes there is no presolve wrapper and no scaling
    /// below, and a caller who pre-wrapped gets a second presolve on every
    /// rung — which is exactly the "one difference from baseline" contract
    /// (gh #524) broken.
    #[test]
    fn the_decorator_is_transparent_about_what_is_underneath_it() {
        let inner: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(Underneath));
        let deco = SecondOpinionTnlp::new(inner);
        assert!(
            deco.is_presolve_wrapper(),
            "the decorator hid a presolve wrapper below it",
        );
        assert_eq!(
            deco.scaling_factors(),
            Some(vec![2.0, 4.0]),
            "the decorator hid the scaling factors below it",
        );
    }

    /// The two promotion predicates sit at different levels — one reads the
    /// `SolverReturn` the TNLP is handed, the other the
    /// `ApplicationReturnStatus` the ladder loop sees — and they have to agree
    /// about which solves count, or the gate suppresses the winner's
    /// `finalize_solution` (caller keeps a stale iterate under a promoted
    /// verdict) or lets a loser's through (the leak this gate exists to close).
    /// Pinned by hand-written pairs because the mapping between the two enums
    /// is private to `pounce-algorithm`.
    #[test]
    fn the_two_promotion_predicates_agree_variant_for_variant() {
        let pairs = [
            (
                SolverReturn::Success,
                ApplicationReturnStatus::SolveSucceeded,
            ),
            (
                SolverReturn::StopAtAcceptablePoint,
                ApplicationReturnStatus::SolvedToAcceptableLevel,
            ),
            (
                SolverReturn::LocalInfeasibility,
                ApplicationReturnStatus::InfeasibleProblemDetected,
            ),
            (
                SolverReturn::InvalidNumberDetected,
                ApplicationReturnStatus::InvalidNumberDetected,
            ),
            (
                SolverReturn::MaxiterExceeded,
                ApplicationReturnStatus::MaximumIterationsExceeded,
            ),
            (
                SolverReturn::RestorationFailure,
                ApplicationReturnStatus::RestorationFailed,
            ),
            (
                SolverReturn::ErrorInStepComputation,
                ApplicationReturnStatus::ErrorInStepComputation,
            ),
            (
                SolverReturn::DivergingIterates,
                ApplicationReturnStatus::DivergingIterates,
            ),
            (
                SolverReturn::UserRequestedStop,
                ApplicationReturnStatus::UserRequestedStop,
            ),
            (
                SolverReturn::FeasiblePointFound,
                ApplicationReturnStatus::FeasiblePointFound,
            ),
        ];
        for (solver, app) in pairs {
            assert_eq!(
                promoting_solver_return(solver),
                scaling_retry_promoted(app),
                "{solver:?} / {app:?} disagree about promotion",
            );
        }
    }

    /// Minimal TNLP that records how many times it was finalized and with what.
    struct Recorder {
        finalized: Vec<(SolverReturn, Vec<Number>)>,
    }

    impl TNLP for Recorder {
        fn get_nlp_info(&mut self) -> Option<NlpInfo> {
            None
        }
        fn get_bounds_info(&mut self, _b: BoundsInfo<'_>) -> bool {
            false
        }
        fn get_starting_point(&mut self, _sp: StartingPoint<'_>) -> bool {
            false
        }
        fn eval_f(&mut self, _x: &[Number], _new_x: bool) -> Option<Number> {
            None
        }
        fn eval_grad_f(&mut self, _x: &[Number], _new_x: bool, _g: &mut [Number]) -> bool {
            false
        }
        fn eval_g(&mut self, _x: &[Number], _new_x: bool, _g: &mut [Number]) -> bool {
            false
        }
        fn eval_jac_g(
            &mut self,
            _x: Option<&[Number]>,
            _new_x: bool,
            _mode: SparsityRequest<'_>,
        ) -> bool {
            false
        }
        fn finalize_solution(&mut self, sol: Solution<'_>, _d: &IpoptData, _q: &IpoptCq) {
            self.finalized.push((sol.status, sol.x.to_vec()));
        }
    }

    fn finalize_through(gate: &mut SecondOpinionTnlp, status: SolverReturn, x: &[Number]) {
        let empty: &[Number] = &[];
        gate.finalize_solution(
            Solution {
                status,
                x,
                z_l: empty,
                z_u: empty,
                g: empty,
                lambda: empty,
                obj_value: 0.0,
            },
            &IpoptData::default(),
            &IpoptCq::default(),
        );
    }

    /// The gate's whole job: a rung the ladder is about to reject must not
    /// leave its iterate in the caller's solution state. Three rejected rungs
    /// followed by nothing means the caller still holds what it had.
    #[test]
    fn a_rejected_rung_never_reaches_the_callers_tnlp() {
        let inner = Rc::new(RefCell::new(Recorder {
            finalized: Vec::new(),
        }));
        let mut gate = SecondOpinionTnlp::new(inner.clone() as Rc<RefCell<dyn TNLP>>);
        finalize_through(&mut gate, SolverReturn::LocalInfeasibility, &[1.0]);
        finalize_through(&mut gate, SolverReturn::InvalidNumberDetected, &[2.0]);
        finalize_through(&mut gate, SolverReturn::MaxiterExceeded, &[3.0]);
        assert!(inner.borrow().finalized.is_empty());
        assert_eq!(gate.suppressed_finalizations(), 3);
    }

    /// …and the winner does reach it. The ladder stops at the first promotion,
    /// so at most one rung ever gets here, and it is by construction the one
    /// whose verdict ships.
    #[test]
    fn a_promoted_rung_reaches_the_callers_tnlp() {
        for promoting in [SolverReturn::Success, SolverReturn::StopAtAcceptablePoint] {
            let inner = Rc::new(RefCell::new(Recorder {
                finalized: Vec::new(),
            }));
            let mut gate = SecondOpinionTnlp::new(inner.clone() as Rc<RefCell<dyn TNLP>>);
            finalize_through(&mut gate, SolverReturn::LocalInfeasibility, &[1.0]);
            finalize_through(&mut gate, promoting, &[7.0]);
            let seen = inner.borrow().finalized.clone();
            assert_eq!(seen.len(), 1, "{promoting:?}");
            assert_eq!(seen[0].0, promoting);
            assert_eq!(seen[0].1, vec![7.0]);
            assert_eq!(gate.suppressed_finalizations(), 1);
        }
    }

    fn opts_with(pairs: &[(&str, &str)]) -> OptionsList {
        let mut o = OptionsList::new();
        for (k, v) in pairs {
            o.set_string_value(k, v, true, true).unwrap();
        }
        o
    }

    /// The loop's core invariant, and the regression that motivated it.
    ///
    /// Rung N must see the *baseline*, not rung N-1's leftovers, and
    /// "baseline" includes which knobs the caller left **unset**. The rungs
    /// used to undo each other by writing the baseline's resolved value back,
    /// which is a no-op by value and a change by set-ness — and set-ness is
    /// read: `is_mu_strategy_fallback_enabled` is default-on only while
    /// `mu_strategy` is unset, so rung 3 re-asserting a resolved `monotone`
    /// switched pounce's own μ-strategy stall retry off for that rung. On
    /// KRONOS `a18_ackley1` that is `Solve_Succeeded` in 237 iterations
    /// versus `Maximum_Iterations_Exceeded` at 3000.
    ///
    /// So: after the driver's restore-then-assign, exactly the rung's own
    /// knob is set and the other two read as unset.
    #[test]
    fn each_rung_starts_from_the_baseline() {
        let mut app = IpoptApplication::new();
        // A baseline that sets none of the four knobs — the common case, and
        // the only one in which the old write-back was observable.
        let baseline = OptionSnapshot::take(&app);
        let rungs = second_opinion_rungs(SecondOpinionAvailability {
            trigger: SecondOpinionTrigger::LocalInfeasibility,
            scaling_retry_enabled: true,
            mu_retry_enabled: true,
            perturbed_start_retry_enabled: true,
            already_mc64: false,
            already_adaptive: false,
            already_perturbed: false,
            increase_quality_retry_enabled: true,
            already_no_increase_quality: false,
            // A local-infeasibility ladder never reaches rung 4 whatever this
            // reads, but it is set to 0 to keep this test about the three
            // rungs it names; `each_restoration_rung_starts_from_the_baseline`
            // is where the fourth knob's set-ness is checked.
            baseline_quality_escalations: 0,
            saddle_escape_retry_enabled: true,
            baseline_saddle_escape_found: false,
            presolve_retry_enabled: false,
            already_presolved: false,
            curvature_scaling_retry_enabled: false,
            curvature_scaling_applies: true,
            baseline_scaling: Some("auto"),
        });
        assert_eq!(rungs.len(), 3, "{:?}", rung_labels(&rungs));

        let expected = [
            ("feral_scaling=mc64", [true, false, false]),
            ("mu_strategy=adaptive", [false, true, false]),
            ("start_point_perturbation=1e-2", [false, false, true]),
        ];
        for (rung, (label, want)) in rungs.iter().zip(expected) {
            assert_eq!(rung.label, label);
            // Exactly what the driver does per rung.
            baseline.apply(&mut app);
            for a in &rung.assignments {
                app.options_mut().read_from_str(a, true).unwrap();
            }
            let opts = app.options();
            let got = [
                matches!(opts.get_string_value("feral_scaling", ""), Ok((_, true))),
                matches!(opts.get_string_value("mu_strategy", ""), Ok((_, true))),
                matches!(
                    opts.get_numeric_value("start_point_perturbation", ""),
                    Ok((_, true))
                ),
            ];
            assert_eq!(
                got, want,
                "rung `{label}`: set-ness of [feral_scaling, mu_strategy, \
                 start_point_perturbation] is wrong",
            );
        }
    }

    /// The same set-ness contract for the ladder gh#857 opens, which is the
    /// only one that reaches the fourth knob.
    ///
    /// Worth its own test rather than a row in the one above because no
    /// single trigger produces all four rungs: rungs 1 and 2 are gated on
    /// `LocalInfeasibility` and rung 4 on a restoration failure or a budget
    /// exit. A four-row table would have had to assert a ladder the code
    /// cannot build.
    #[test]
    fn each_restoration_rung_starts_from_the_baseline() {
        let mut app = IpoptApplication::new();
        let baseline = OptionSnapshot::take(&app);
        let rungs = second_opinion_rungs(SecondOpinionAvailability {
            trigger: SecondOpinionTrigger::RestorationFailure,
            scaling_retry_enabled: true,
            mu_retry_enabled: true,
            perturbed_start_retry_enabled: true,
            already_mc64: false,
            already_adaptive: false,
            already_perturbed: false,
            increase_quality_retry_enabled: true,
            already_no_increase_quality: false,
            baseline_quality_escalations: 2,
            saddle_escape_retry_enabled: true,
            baseline_saddle_escape_found: false,
            presolve_retry_enabled: false,
            already_presolved: false,
            curvature_scaling_retry_enabled: false,
            curvature_scaling_applies: true,
            baseline_scaling: Some("auto"),
        });
        assert_eq!(rungs.len(), 2, "{:?}", rung_labels(&rungs));

        let expected = [
            ("start_point_perturbation=1e-2", [true, false]),
            ("feral_increase_quality=no", [false, true]),
        ];
        for (rung, (label, want)) in rungs.iter().zip(expected) {
            assert_eq!(rung.label, label);
            baseline.apply(&mut app);
            for a in &rung.assignments {
                app.options_mut().read_from_str(a, true).unwrap();
            }
            let opts = app.options();
            let got = [
                matches!(
                    opts.get_numeric_value("start_point_perturbation", ""),
                    Ok((_, true))
                ),
                matches!(
                    opts.get_bool_value("feral_increase_quality", ""),
                    Ok((_, true))
                ),
            ];
            assert_eq!(
                got, want,
                "rung `{label}`: set-ness of [start_point_perturbation, \
                 feral_increase_quality] is wrong — the snapshot must undo \
                 the previous rung, and must undo it to *unset*",
            );
        }

        // And the restore at the end puts the fourth knob back to unset,
        // which is what stops a ladder from leaving `feral_increase_quality`
        // pinned to `no` for every later solve of the same application.
        baseline.apply(&mut app);
        assert!(
            matches!(
                app.options().get_bool_value("feral_increase_quality", ""),
                Ok((_, false))
            ),
            "the ladder left feral_increase_quality set"
        );
    }

    /// Rung 7's knob is undone to what the caller had: unset, or their value.
    #[test]
    fn the_curvature_scaling_knob_is_restored() {
        for set in [None, Some("no")] {
            let mut app = IpoptApplication::new();
            if let Some(v) = set {
                app.options_mut()
                    .set_string_value("hessian_diagonal_scaling", v, true, true)
                    .unwrap();
            }
            let baseline = OptionSnapshot::take(&app);
            app.options_mut()
                .read_from_str("hessian_diagonal_scaling yes\n", true)
                .unwrap();
            baseline.apply(&mut app);
            let (value, found) = app
                .options()
                .get_string_value("hessian_diagonal_scaling", "")
                .unwrap();
            assert_eq!(found, set.is_some());
            assert_eq!(value, set.unwrap_or("auto"));
        }
    }

    fn rung_labels(
        rungs: &[pounce_algorithm::second_opinion::SecondOpinionRung],
    ) -> Vec<&'static str> {
        rungs.iter().map(|r| r.label).collect()
    }

    /// An option the caller never set must come back *unset*, not set to
    /// whatever it read as. `feral_scaling` is the case that matters: unset it
    /// resolves through `FeralConfig::from_env()`, so writing the resolved tag
    /// back would pin `POUNCE_FERAL_SCALING`'s value into the options list and
    /// silently override the environment on every later solve of the same
    /// application.
    #[test]
    fn restoring_an_unset_option_leaves_it_unset() {
        let mut opts = opts_with(&[]);
        // Stand in for what a rung does to the live options list.
        opts.set_string_value("feral_scaling", "mc64", true, true)
            .unwrap();
        opts.set_numeric_value("start_point_perturbation", 1e-2, true, true)
            .unwrap();
        assert!(opts.get_string_value("feral_scaling", "").unwrap().1);
        // …and what the snapshot taken *before* it must put back.
        assert!(opts.unset_value("feral_scaling"));
        assert!(opts.unset_value("start_point_perturbation"));
        assert!(!opts.get_string_value("feral_scaling", "").unwrap().1);
        assert!(
            !opts
                .get_numeric_value("start_point_perturbation", "")
                .unwrap()
                .1
        );
    }

    /// A caller's explicit setting survives the ladder unchanged — the other
    /// half of the round trip.
    #[test]
    fn restoring_a_set_option_puts_the_callers_value_back() {
        let mut opts = opts_with(&[("mu_strategy", "adaptive")]);
        let before = opts
            .get_string_value("mu_strategy", "")
            .ok()
            .and_then(|(v, found)| found.then_some(v));
        assert_eq!(before.as_deref(), Some("adaptive"));
        opts.set_string_value("mu_strategy", "monotone", true, true)
            .unwrap();
        opts.set_string_value("mu_strategy", before.as_ref().unwrap(), true, true)
            .unwrap();
        assert_eq!(
            opts.get_string_value("mu_strategy", "").unwrap().0,
            "adaptive"
        );
    }
}
