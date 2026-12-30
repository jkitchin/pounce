//! `pounce` — command-line driver for the POUNCE solver.
//!
//! Output is structured to mirror upstream `ipopt`'s console layout:
//! a banner, a problem-statistics block, the per-iteration table, and
//! a final residual / eval-count summary. The intent is that anyone
//! used to reading `ipopt` output can drop in `pounce` without
//! relearning where the numbers live.
//!
//! Exit status: 0 on a successful solve — `Solve_Succeeded` or
//! `Solved_To_Acceptable_Level` (the reduced-accuracy convergence Ipopt
//! likewise treats as success) — and non-zero otherwise. In AMPL solver
//! mode (`-AMPL`) the exit code instead follows the AMPL contract — 0 for
//! any solve that ran and produced a `.sol`, since the termination is
//! carried by the file's `solve_result_num`.

use pounce_algorithm::alg_builder::{LinearBackendFactory, LinearSolverChoice};
use pounce_algorithm::application::{IpoptApplication, Ma57Config};
use pounce_cli::builtin;
use pounce_cli::cli::{Args, ProblemSource};
use pounce_cli::counting_tnlp::CountingTnlp;
use pounce_cli::nl_reader;
use pounce_cli::nl_writer;
use pounce_cli::print;
use pounce_cli::sens;
use pounce_cli::solve_report::{
    InputDescriptor, ReportBuilder, ReportDetail, SolutionSuffix, status_to_solve_result_num,
    write_report_file,
};
use pounce_common::diagnostics::{
    DiagCategory, DiagnosticsConfig, DiagnosticsState, DumpFormat, IterSpec,
};
// The convex status → `ApplicationReturnStatus` mapping, shared with the C
// API's `PounceQp*` handle (gh#1147 PR review): one definition.
use pounce_convex::qp_status_to_ars;
use pounce_linsol::sparse_sym_iface::SparseSymLinearSolverInterface;
use pounce_nlp::return_codes::ApplicationReturnStatus;
use pounce_nlp::solve_statistics::IterRecord;
use pounce_nlp::tnlp::{InfeasibilityProof, TNLP};
use pounce_restoration::resto_alg_builder::RestoAlgorithmBuilder;
use pounce_restoration::resto_inner_solver::{
    InnerBackendFactoryFactory, make_default_restoration_factory_provider,
};
use pounce_restoration::second_opinion_driver::{SecondOpinionOutcome, run_second_opinion_ladder};
use std::cell::RefCell;
use std::path::PathBuf;
use std::process::ExitCode;
use std::rc::Rc;

/// The reported `(message, solve_result_num)` for a finished solve.
///
/// Single source of truth shared by the JSON report and the `.sol` writer — a
/// run reporting `201` in one and `200` in the other is a bug a caller has no
/// way to reconcile.
///
/// A presolve-certified infeasibility reports `201`; everything else uses the
/// standard status mapping. Both sit in AMPL's `200..299` infeasible band, so
/// band-reading consumers (Pyomo included) are unaffected either way.
fn presolve_verdict(
    certified: Option<InfeasibilityProof>,
    status: ApplicationReturnStatus,
) -> (String, i32) {
    // The certificate only *relabels* an infeasibility verdict — it never
    // manufactures one. The application short-circuits on a proof before
    // dispatch, so the two normally agree; but the SQP engine is dispatched
    // ahead of that check and reports its own status, and the CLI computes
    // `certified` from its own presolve handle. Without this guard a
    // disagreement would write "proved infeasible" with `201` on top of a
    // successful solve's `x` — a self-contradictory `.sol` that no caller
    // could reconcile. If they ever disagree, trust the engine that ran.
    match certified.filter(|_| status == ApplicationReturnStatus::InfeasibleProblemDetected) {
        Some(proof) => {
            let detail = proof.summary();
            (
                format!(
                    "POUNCE {}: InfeasibleProblemDetected (detected by presolve: {detail})",
                    env!("CARGO_PKG_VERSION")
                ),
                201,
            )
        }
        None => (
            format!("POUNCE {}: {status:?}", env!("CARGO_PKG_VERSION")),
            status_to_solve_result_num(status),
        ),
    }
}

/// Whether the resolved options select `nlp_scaling_method=curvature-based`
/// (gh #703). Read off the `OptionsList` rather than the raw argv so the
/// option file, the `pounce_options` environment variable and the
/// command line are all honoured in the order they are applied.
fn curvature_scaling_requested(app: &pounce_algorithm::application::IpoptApplication) -> bool {
    app.options()
        .get_string_value("nlp_scaling_method", "")
        .ok()
        .and_then(|(v, f)| f.then_some(v))
        .is_some_and(|v| v == "curvature-based")
}

/// Whether `mu_target > 0` asks for the solution of a barrier problem rather
/// than of the original one (gh#1461).
fn barrier_solution_requested(app: &pounce_algorithm::application::IpoptApplication) -> bool {
    app.options()
        .get_numeric_value("mu_target", "")
        .is_ok_and(|(v, _)| v > 0.0)
}

/// Warn when an option hands the answer to an active-set method, which has no
/// barrier parameter, while `mu_target > 0` asks for a barrier solution
/// (gh#1461). `dims` is `(n, m)` when the general NLP route runs: there a
/// large SQP request starts from the interior point, whose barrier solution
/// stands if no handover is accepted. The same goes for `crossover` and
/// `ipm_sqp_handover`.
fn warn_active_set_overrides_mu_target(
    app: &pounce_algorithm::application::IpoptApplication,
    dims: Option<(usize, usize)>,
) {
    let on =
        |key: &str| matches!(app.options().get_string_value(key, ""), Ok((v, _)) if v == "yes");
    let sqp = matches!(
        app.options().get_string_value("algorithm", ""),
        Ok((v, true)) if v.eq_ignore_ascii_case("active-set-sqp")
    );
    let (why, may_decline) = if app.is_sqp_algorithm_selected() {
        let why = if sqp {
            "algorithm=active-set-sqp"
        } else {
            "solver_selection=qp-active-set"
        };
        (why, dims.is_some_and(|(n, m)| app.sqp_auto_handover(n, m)))
    } else if on("crossover") {
        ("crossover=yes", true)
    } else if on("ipm_sqp_handover") {
        ("ipm_sqp_handover=yes", true)
    } else {
        return;
    };
    let unless = if may_decline {
        ", unless the active-set step is declined"
    } else {
        ""
    };
    eprintln!(
        "pounce: warning: mu_target is positive, which asks for the solution of \
         the barrier problem at that value, but {why} asks for the optimum of \
         the original problem, so that is what will be reported{unless}. \
         Remove {why} to get the barrier solution."
    );
}

/// The constant `obj_scaling_factor` the solve will apply, `1` when unset.
fn obj_scaling_factor(app: &pounce_algorithm::application::IpoptApplication) -> f64 {
    app.options()
        .get_numeric_value("obj_scaling_factor", "")
        .ok()
        .and_then(|(v, f)| f.then_some(v))
        .unwrap_or(1.0)
}

pub fn main() -> ExitCode {
    // gh#986: the `.nl` reader, tape builder and drop glue recurse once per
    // level of expression nesting, and an overflow is an abort. Run on a
    // thread with a large reserved (not committed) stack, falling back to
    // smaller reservations when the OS refuses, and tell the reader how much
    // it got so its own depth guard fires first at any build profile. (A
    // left-deep `o0` sum — the shape AMPL and discopt write for a long sum —
    // is read flat and needs none of this.)
    for stack in [1usize << 30, 256 << 20, 64 << 20] {
        let spawned = std::thread::Builder::new()
            .name("pounce-main".into())
            .stack_size(stack)
            .spawn(move || {
                pounce_nl::nl_reader::set_parse_stack_budget(Some(stack));
                real_main()
            });
        if let Ok(h) = spawned {
            return match h.join() {
                Ok(code) => code,
                Err(p) => std::panic::resume_unwind(p),
            };
        }
    }
    // Could not reserve any big stack: run in place (the platform's main
    // thread stack, conservatively assumed small) rather than not at all.
    pounce_nl::nl_reader::set_parse_stack_budget(Some(1 << 20));
    real_main()
}

/// Set once when the `.nl` declares discrete variables (gh#987 item 1); the
/// report builders append it to `statistics.warnings`.
static INTEGER_RELAXATION_WARNING: std::sync::OnceLock<String> = std::sync::OnceLock::new();

/// Push the integer-relaxation warning, if any, into a report's statistics.
fn note_integer_relaxation(stats: &mut pounce_solve_report::StatisticsInfo) {
    if let Some(w) = INTEGER_RELAXATION_WARNING.get() {
        stats.warnings.push(w.clone());
    }
}

/// gh#990: the derivative checker's verdict on the convex route, where the
/// report is hand-built and never sees the application's statistics drain.
static CONVEX_DERIVATIVE_CHECK: std::sync::OnceLock<pounce_solve_report::DerivativeCheckInfo> =
    std::sync::OnceLock::new();

/// Copy the convex route's derivative-check verdict, if any, into a report.
fn note_derivative_check(stats: &mut pounce_solve_report::StatisticsInfo) {
    if let Some(d) = CONVEX_DERIVATIVE_CHECK.get() {
        stats.derivative_check = Some(d.clone());
    }
}

fn real_main() -> ExitCode {
    // Install the tracing subscriber first so even argument-parse
    // diagnostics and the iteration collector are active (pounce#71).
    // Honors RUST_LOG, NO_COLOR, and POUNCE_LOG_FORMAT.
    pounce_observability::init_subscriber();

    // `pounce verify <problem.nl> <claim.sol>` — an independent solution
    // checker that re-derives feasibility from the canonical problem. It is
    // a distinct subcommand (not a solve), so dispatch it before the normal
    // argv parser and solve path. See `pounce_cli::verify`.
    let raw_argv: Vec<String> = std::env::args().collect();
    if raw_argv.get(1).map(|s| s == "verify").unwrap_or(false) {
        return pounce_cli::verify::run_from_argv(&raw_argv[2..]);
    }

    // `pounce check-x0 <problem.nl>` — starting-point preflight: evaluate
    // the model once at x0 and report NaN/inf, bound/constraint violations,
    // interior-clamp displacement, and derivative scale spread before any
    // solve. See `pounce_cli::check_x0` and docs/src/initialization.md.
    if raw_argv.get(1).map(|s| s == "check-x0").unwrap_or(false) {
        return pounce_cli::check_x0::run_from_argv(&raw_argv[2..]);
    }

    // `pounce diagnose <problem.nl>` — check a model without solving it
    // (gh#1160). See `pounce_cli::diagnose` and docs/src/diagnose.md.
    if raw_argv.get(1).map(|s| s == "diagnose").unwrap_or(false) {
        return pounce_cli::diagnose::run_from_argv(&raw_argv[2..]);
    }

    let mut args = match Args::parse_argv(std::env::args().collect()) {
        Ok(a) => a,
        Err(msg) => {
            eprintln!("pounce: {msg}");
            eprintln!("{}", Args::usage());
            return ExitCode::from(2);
        }
    };

    // AMPL drivers pass solver directives via the `<solver>_options` env
    // var (`pounce_options`): a whitespace-separated list of `key=value`
    // pairs. Merge them ahead of the command-line `key=value` options so
    // an explicit CLI flag overrides the env var (set_options is applied
    // last-wins). Pyomo, which writes options as CLI args, is unaffected.
    if let Ok(env_opts) = std::env::var("pounce_options") {
        let (mut merged, skipped) = pounce_cli::cli::options_from_env(&env_opts);
        if !skipped.is_empty() {
            eprintln!(
                "pounce: warning: ignored in $pounce_options (expected KEY=VALUE): {}",
                skipped.join(" ")
            );
        }
        if !merged.is_empty() {
            merged.append(&mut args.set_options);
            args.set_options = merged;
        }
    }

    if args.help {
        println!("{}", Args::usage());
        return ExitCode::SUCCESS;
    }
    if args.version {
        println!("pounce {}", env!("CARGO_PKG_VERSION"));
        return ExitCode::SUCCESS;
    }
    if args.about {
        print_about();
        return ExitCode::SUCCESS;
    }
    if args.cite {
        return run_cite(&args);
    }

    let mut app = IpoptApplication::new();

    // This binary is the one entry point that can route a model to the
    // convex LP/QP/SOCP engines (`solver_selection` + the structure
    // extraction that classifies the `.nl`), so the `qp_*` knobs those
    // engines read configure something here. Declaring that is what keeps
    // `IpoptApplication`'s guard from refusing them on the NLP fallback
    // path — a convex attempt that hands off to `optimize_tnlp` used them
    // for real (gh#604).
    app.set_convex_routing_available(true);

    // NOTE: the convex LP/QP knobs (`qp_tau`, `qp_tau_max`, `qp_reg`,
    // `qp_gondzio_corr`,
    // `qp_infeas_tol`, `qp_hsde`, `qp_equilibrate`, `qp_crossover`) and the
    // active-set SQP QP-subproblem knobs (`sqp_qp_feas_tol`, `sqp_qp_opt_tol`,
    // `sqp_qp_max_iter`, `sqp_qp_elastic_gamma`, `sqp_qp_anti_cycling`) used to
    // be registered here. They now live in the core registry
    // (`pounce_algorithm::upstream_options`) so the library and Python paths
    // see them too — registering them here as well would raise
    // OPTION_ALREADY_REGISTERED and abort the binary at startup (gh #360 for
    // the SQP block, gh #604 for the convex one).

    // Opt into iter-history capture when the user asked for a JSON
    // report at Full detail — saves the per-iter alloc when they
    // didn't.
    if args.json_output.is_some() && matches!(args.json_detail, ReportDetail::Full) {
        app.enable_iter_history();
    }

    // Load the options file before the `key=value` overrides below, so a
    // command-line option beats a file option and not the other way round
    // — which is also why `option_file_name` has to be read off argv here
    // rather than out of the option store (upstream reads it from the
    // store at this same point, before the store has the CLI's values).
    //
    // Until gh#518 the only way in was `--options-file`: `option_file_name`
    // was refused, and the implicit `pounce.opt` / `ipopt.opt` lookup did
    // not exist, so a run configured entirely through an option file ran
    // at stock defaults and still reported success.
    let option_file_choice = match args.option_file_choice() {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("pounce: {msg}");
            return ExitCode::from(2);
        }
    };
    let mut option_file_read: Option<PathBuf> = None;
    match &option_file_choice {
        pounce_cli::cli::OptionFileChoice::Suppressed => {
            if let Err(e) = app.initialize() {
                eprintln!("pounce: initialize failed: {e}");
                return ExitCode::from(2);
            }
        }
        choice => {
            let explicit = match choice {
                pounce_cli::cli::OptionFileChoice::Named(p) => Some(p.as_path()),
                _ => None,
            };
            match app.initialize_with_option_file(explicit) {
                Ok(load) => {
                    for warning in &load.warnings {
                        eprintln!("pounce: warning: {warning}");
                    }
                    option_file_read = load.path;
                }
                Err(e) => {
                    // `e.message` rather than the full `Display`: this one
                    // is read by whoever wrote the options file, and the
                    // C++-style "in file … at line …" prefix names a
                    // pounce source location, not theirs.
                    eprintln!("pounce: failed to load options file: {}", e.message);
                    return ExitCode::from(2);
                }
            }
        }
    }

    // Apply CLI `key=value` overrides after initialization, mirroring
    // how upstream's ipopt CLI lets command-line options override the
    // ipopt.opt file. Routed through `read_from_str` so the type
    // coercion (string / number / integer) matches the options-file
    // parser exactly.
    for (k, v) in &args.set_options {
        let line = format!("{k} {v}\n");
        if let Err(e) = app.options_mut().read_from_str(&line, true) {
            eprintln!("pounce: failed to set {k}={v}: {e}");
            return ExitCode::from(2);
        }
    }

    // Interactive solver debugger (`--debug` / `--debug-json`). Installs
    // a hook that pauses at each iteration. In JSON mode stdout becomes a
    // pure protocol channel: the per-iteration table, banner, problem
    // stats, and final summary are all silenced (the debugger and the
    // post-solve `terminated` event carry that information instead).
    let json_dbg = matches!(args.debug, Some(pounce_cli::cli::DebugMode::Json));
    // Shared slot the debugger's `resolve` command writes to; the
    // post-solve loop below reads it to re-run with new options.
    let restart_cell: pounce_cli::debug_repl::RestartCell = Rc::new(RefCell::new(None));
    // Held across `resolve` re-solves so the SAME debugger is reused rather
    // than rebuilt — keeps its single stdin-reader thread (no leak/contention),
    // its already-sent `hello`, and its breakpoints. The `--debug-script` is
    // consumed at the first pause, so reuse won't re-run it.
    let mut debug_hook: Option<Rc<RefCell<pounce_cli::debug_repl::SolverDebugger>>> = None;
    if let Some(mode) = args.debug {
        if json_dbg {
            let _ = app.options_mut().read_from_str("print_level 0\n", true);
        }
        let reg = Some(std::rc::Rc::clone(app.registered_options()));
        let hook = Rc::new(RefCell::new(build_debugger(
            mode,
            args.debug_on_error,
            args.debug_on_interrupt,
            args.debug_script.as_deref(),
            reg,
            restart_cell.clone(),
        )));
        app.set_debug_hook(hook.clone());
        debug_hook = Some(hook);
        // Install the Ctrl-C → break-into-debugger handler. All debug
        // modes are interruptible; this only changes Ctrl-C behavior
        // when a debugger is active.
        pounce_cli::debug_repl::interrupt::install();
        // Branded open banner (human REPL only).
        pounce_cli::debug_repl::print_open_banner(mode);
        let extra = if args.debug_on_error {
            ", on-error"
        } else if args.debug_on_interrupt {
            ", on-interrupt"
        } else {
            ""
        };
        eprintln!(
            "pounce: interactive debugger enabled ({}{}). Type `help` at the prompt; Ctrl-C breaks in.",
            match mode {
                pounce_cli::cli::DebugMode::Repl => "repl",
                pounce_cli::cli::DebugMode::Json => "json",
            },
            extra
        );
    }

    // Wire the restoration phase. Without this, any line-search failure
    // surfaces as `RestorationFailure` instead of falling back into the
    // ℓ1-feasibility sub-IPM. Mirrors what upstream's `IpAlgBuilder`
    // does unconditionally for every solve.
    //
    // Capture the feral config off the now-fully-loaded options so the
    // restoration sub-IPM honors the same `feral_*` overrides (e.g.
    // `feral_cascade_break yes` from an `--options-file`) as the main
    // IPM. Snapshot, not borrow: the BFF outlives the option-mutation
    // window we cleanly own here.
    let feral_cfg = pounce_algorithm::application::feral_config_from_options(app.options());
    // Same snapshot discipline for MA57, except that the restoration sub-IPM reads the `ma57_*` options again
    // under the `"resto."` prefix, which is upstream's
    // `Ma57TSolverInterface::InitializeImpl(options, prefix)` facility and was
    // dead code until gh#825 — nothing called it.
    let ma57_cfg = pounce_algorithm::application::ma57_config_from_options(app.options(), "resto.");
    // Use the multi-pass provider so the ℓ₁ wrapper (`l1_exact_penalty_barrier`)
    // and the auto-fallback (`l1_fallback_on_restoration_failure`) don't
    // panic with "restoration factory invoked more than once" on their
    // second inner solve — see pounce#10 Phase 3 / pounce#24.
    // Restoration factorizations record into their own sink, reported as
    // `linear_solver.restoration`.
    let resto_sink = app.restoration_summary_sink();
    let bff_mint = move || -> InnerBackendFactoryFactory {
        let feral_cfg = feral_cfg.clone();
        let ma57_cfg = ma57_cfg.clone();
        let sink = std::sync::Arc::clone(&resto_sink);
        Box::new(move || {
            default_backend_factory(
                feral_cfg.clone(),
                ma57_cfg.clone(),
                std::sync::Arc::clone(&sink),
            )
        })
    };
    // Hand the inner IPM a builder mirroring the outer options so its
    // `mu_strategy` (adaptive vs. monotone) inherits the user's choice —
    // matches upstream `IpAlgBuilder::BuildRestoIpoptAlgorithm`.
    let resto_provider = make_default_restoration_factory_provider(
        RestoAlgorithmBuilder::new(),
        app.algorithm_builder_from_options(),
        bff_mint,
    );
    app.set_restoration_factory_provider(resto_provider);

    // A block-structure declaration for the block-parallel KKT path
    // (`block_structure_file`): the .nl route to what a modelling layer would
    // pass through `set_block_structure`. Read here because the CLI owns file
    // I/O; a malformed file is a warning and a monolithic solve, never a
    // failed run.
    if let Ok((path, true)) = app.options().get_string_value("block_structure_file", "") {
        match read_block_structure(&path) {
            Ok((vars, cons)) => app.set_block_structure(vars, cons),
            Err(e) => eprintln!("pounce: ignoring block_structure_file {path}: {e}"),
        }
    }

    // gh#483 follow-up: refuse a `linear_solver` pounce does not
    // implement. Checked here — before the banner, and before the routing
    // that would send an LP/QP to `pounce-convex` without ever reaching
    // `optimize_tnlp`'s copy of this guard — so the verdict does not
    // depend on which engine the problem happens to classify into.
    if let Some(value) = app.unimplemented_linear_solver() {
        eprintln!(
            "{}",
            IpoptApplication::unimplemented_linear_solver_message(&value)
        );
        return ExitCode::from(2);
    }
    // Same treatment for every other option naming a feature pounce does
    // not implement, and the same reason for checking here: a model that
    // routes to `pounce-convex` never reaches `optimize_tnlp`, where the
    // library-side copy of this guard lives.
    if let Some(msg) = app
        .unimplemented_option_refusal()
        .or_else(|| app.unimplemented_option_value_refusal())
        // `wasm_iterate_callback*` asks for a call only the WebAssembly
        // module makes. `optimize_tnlp` refuses it too, but a model routed
        // to `pounce-convex` never gets there and solved with the option
        // silently doing nothing (PR #1215 review).
        .or_else(|| app.unhonored_wasm_option())
    {
        eprintln!("{msg}");
        return ExitCode::from(2);
    }
    // Knobs for a linear-solver backend pounce does not ship warn here
    // rather than refusing: an `ipopt.opt` that configures several
    // backends so one file runs everywhere is the compatibility the
    // registry exists to provide, and failing it over knobs this run
    // never touches would cost more than the silence did (gh#551).
    // `take_*`, not the plain getter: `optimize_tnlp` emits the same
    // warnings for every frontend that never passes through here, and a
    // CLI run reaches both sites. Printing the paragraph twice is how a
    // warning teaches its reader to skip warnings.
    let backend_warnings = app.take_unimplemented_backend_warnings();
    for warning in app
        .unexploited_hint_warnings()
        .into_iter()
        .chain(backend_warnings)
    {
        eprintln!("{warning}");
    }

    // gh#551 / gh#677: the sIPOPT keys (`run_sens`, `compute_red_hessian`,
    // `rh_eigendecomp`, `sens_boundcheck`, `sens_bound_eps`,
    // `sens_max_pdpert`) are registered so an sIPOPT `ipopt.opt` parses,
    // and until this read site existed setting one did nothing at all —
    // the same post-optimal work was reachable only through the `--*`
    // flags below. Read once, here, so the option and the flag agree
    // everywhere the request is consulted. Each option only ADDS to what
    // the flags asked for, except `run_sens=no` (upstream's spelling of
    // "do not take the step") — see `SensOptionOverrides` for why the
    // reader reports "explicitly set" rather than resolved defaults.
    let sens_options = pounce_sensitivity::SensOptionOverrides::from_options_list(app.options());

    // Branded logo + copyright banner, printed up-front — before the
    // problem is even read — so they head the output. `sb yes` suppresses
    // both (mirrors upstream `IpoptApplication::Initialize`).
    //
    // The registered default is `feral`, so the option's resolved value is
    // the whole story and the "was it explicitly set?" flag this used to
    // consult is no longer needed: `ma57` here always means someone asked
    // for it. (Under upstream's `ma57` default it did not, and the banner
    // would otherwise have claimed "ma57 requested" on every run.)
    let backend_tag = {
        let (v, _) = app
            .options()
            .get_string_value("linear_solver", "")
            .unwrap_or_else(|_| ("feral".to_string(), false));
        if v.eq_ignore_ascii_case("ma57") {
            #[cfg(feature = "ma57")]
            {
                "MA57 (HSL)"
            }
            #[cfg(not(feature = "ma57"))]
            {
                "FERAL (ma57 requested but not compiled)"
            }
        } else {
            "FERAL"
        }
    };
    let suppress_banner = app
        .options()
        .get_bool_value("sb", "")
        .ok()
        .and_then(|(v, f)| f.then_some(v))
        .unwrap_or(false);
    if !suppress_banner && !json_dbg {
        print::print_logo();
        print::print_banner(backend_tag);
    }
    // Which options file configured this run, on the same `sb` gate as the
    // banner (upstream prints its "Using option file" line here too). A
    // discovered file especially has to announce itself: nothing on the
    // command line hints that a `pounce.opt` sitting in the working
    // directory is steering the solve.
    if let Some(path) = &option_file_read {
        if !suppress_banner && !json_dbg {
            println!("Using option file \"{}\".\n", path.display());
        }
    }

    // Snapshot the problem source as a string — needed downstream by
    // the diagnostics manifest.
    let problem_desc: String = match &args.problem {
        ProblemSource::Builtin(s) => format!("builtin:{s}"),
        ProblemSource::NlFile(p) => format!("nl:{}", p.display()),
    };

    // Resolve where (if anywhere) to write an AMPL `.sol` solution
    // file. AMPL solver convention: a `.nl` input gets a sibling
    // `<stub>.sol` unless suppressed. Builtins have no stub on disk,
    // so they only produce a `.sol` when `--sol-output` is explicit.
    let sol_path: Option<PathBuf> = if args.no_sol {
        None
    } else if let Some(p) = &args.sol_output {
        Some(p.clone())
    } else {
        match &args.problem {
            ProblemSource::NlFile(p) => {
                let mut s = p.clone();
                s.set_extension("sol");
                Some(s)
            }
            ProblemSource::Builtin(_) => None,
        }
    };

    // Load the problem. For `.nl` inputs, keep the parsed suffixes and
    // dimensions around: the sIPOPT-style suffixes (`sens_state_1` …)
    // drive the post-optimal sensitivity step below, and they must be
    // read off `NlProblem` before `NlTnlp` consumes it.
    let mut nl_suffixes: Option<nl_reader::NlSuffixes> = None;
    let mut nl_dims: Option<(usize, usize)> = None;
    // Sign that converts a dual of the *internal minimize* problem into the
    // user's objective sense: `+1` to minimize, `-1` to maximize. The `.nl`
    // evaluator negates a maximize objective (`NlTnlp`'s `eval_f`/`eval_grad_f`
    // read `prob.minimize`), so everything downstream of it — the NLP arm
    // included — solves `min -f` and produces duals of THAT Lagrangian. Upstream
    // Ipopt's `AmplTNLP::finalize_solution` carries `obj_sign` back out onto
    // every dual it writes; pounce's convex arms do the same through
    // `qp_extract::recover_duals`'s own `sign`, and the NLP arm did not — which
    // is gh#959: on one maximize `.nl`, `solver_selection=auto` wrote
    // `(0, 1.5, 1)` and `solver_selection=nlp` wrote `(-0, -1.5, -1)`.
    // Builtins are always minimize, so this stays `1.0` for them.
    let mut nl_dual_sign: f64 = 1.0;
    // Does the `.nl` carry anything a warm start would read — a nonzero `x`
    // or `d` entry, or a nonzero `ipopt_zL_in` / `ipopt_zU_in` value? Gates the
    // convex-arm decline below: an all-zero or absent start is what the
    // convex engines' cold start already uses.
    let mut nl_supplies_start = false;
    // The model's own AMPL option words, echoed back in the `.sol`
    // `Options` block the way an ASL solver does. Empty for problems
    // that did not come from a `.nl` header.
    let mut nl_ampl_options: Vec<i64> = Vec::new();
    // Problem class captured from the *first* `.nl` parse below, so the
    // LP/QP dispatch never has to re-read the file just to classify it
    // (re-parsing doubled parse time / peak memory on large models — code
    // review L24). `None` for builtins (treated as general NLP).
    let mut nl_class: Option<pounce_cli::dispatch::ProblemClass> = None;
    // Complementarity pairs declared in the `.nl` (`r`-segment kind 5, AMPL
    // `complements`). Non-empty routes the solve through
    // `pounce_restoration::mpcc_driver::solve_mpcc`, which chooses the
    // formulation and certifies the answer; see workstream B in
    // `dev-notes/research/calipso-contact-plan.md`.
    let mut nl_pairs: Vec<pounce_nlp::mpcc::ComplementarityPair> = Vec::new();
    // gh #703: set alongside `nl_class` when curvature-based scaling is
    // switched on below, and only then. Records whether the model handed the
    // scheme any second-order coefficient to work with — see
    // `decline_convex_for_curvature_scaling` for why the answer decides
    // whether the request is worth the convex fast path.
    let mut nl_curvature_read_curvature = false;
    // `nl_expr_provider` shadows `inner_tnlp` for the `.nl`-file path:
    // both point at the same `NlTnlp`, but the second handle is typed
    // as `dyn ExpressionProvider` so the presolve wrapper can use it
    // for FBBT (issue #62). For built-in problems we leave it `None`.
    let mut nl_expr_provider: Option<
        Rc<RefCell<dyn pounce_nlp::expression_provider::ExpressionProvider>>,
    > = None;
    // gh#1255: the concrete `NlTnlp` behind `inner_tnlp`, kept so the convex
    // dispatch and the gh#1183 replay can borrow the parsed `NlProblem` it
    // owns (`NlTnlp::problem`) rather than parse the `.nl` a second time
    // while this copy and its tapes are still alive.
    let mut nl_tnlp_handle: Option<Rc<RefCell<nl_reader::NlTnlp>>> = None;
    let inner_tnlp: Rc<RefCell<dyn TNLP>> = match &args.problem {
        ProblemSource::Builtin(name) => match builtin::lookup(name) {
            Some(t) => t,
            None => {
                eprintln!("pounce: unknown builtin problem '{name}'");
                eprintln!("available: {}", builtin::list().join(", "));
                return ExitCode::from(2);
            }
        },
        ProblemSource::NlFile(path) => {
            if !json_dbg {
                println!("Reading {}...", path.display());
            }
            let t0 = std::time::Instant::now();
            match pounce_cli::problem_file::read_problem_file(path) {
                Ok(prob) => {
                    nl_suffixes = Some(prob.suffixes.clone());
                    nl_dims = Some((prob.n, prob.m));
                    nl_dual_sign = if prob.minimize { 1.0 } else { -1.0 };
                    nl_supplies_start = prob.x0.iter().any(|v| *v != 0.0)
                        || prob.lambda0.iter().any(|v| *v != 0.0)
                        || ["ipopt_zL_in", "ipopt_zU_in"].iter().any(|k| {
                            prob.suffixes
                                .var_real
                                .get(*k)
                                .is_some_and(|v| v.iter().any(|x| *x != 0.0))
                                || prob
                                    .suffixes
                                    .var_int
                                    .get(*k)
                                    .is_some_and(|v| v.iter().any(|x| *x != 0))
                        });
                    nl_ampl_options = prob.ampl_options.clone();
                    // gh#987: pounce is a continuous solver. A `.nl` that
                    // declares binary / integer variables is solved as its
                    // relaxation; say so rather than let `Optimal` read as a
                    // MIP verdict.
                    if let Some(w) = pounce_cli::verify::integrality_notice(prob.n_discrete) {
                        eprintln!("pounce: warning: {w}");
                        // Also machine-readable: the solve report's
                        // `statistics.warnings` carries it, so a consumer that
                        // reads the JSON and not stderr still sees that the
                        // `optimal` is a relaxation bound (gh#987 item 1).
                        let _ = INTEGER_RELAXATION_WARNING.set(format!("integer_relaxation: {w}"));
                    }
                    let elapsed = t0.elapsed().as_secs_f64();
                    // Render the source constraint equations and hand them to
                    // the debugger so `print equation <name|row>` can show a
                    // culprit constraint's algebra — the named-equation
                    // diagnostic of Lee et al. (2024,
                    // https://doi.org/10.69997/sct.147875). Built before
                    // `NlTnlp::try_new` moves `prob`.
                    if let Some(hook) = debug_hook.as_ref() {
                        let book = pounce_cli::debug_repl::EquationBook::new(
                            prob.con_names.clone(),
                            nl_reader::render_all_constraint_equations(&prob),
                        );
                        // Structural rank analysis of the equality Jacobian
                        // (Dulmage–Mendelsohn) so `diagnose` can name the
                        // dependent equations behind a singular system —
                        // Lee et al. (2024,
                        // https://doi.org/10.69997/sct.147875).
                        let (jac_irow, jac_jcol) = nl_reader::constraint_jacobian_sparsity(&prob);
                        let probe = pounce_presolve::incidence::ProbeView {
                            n_vars: prob.n,
                            m_rows: prob.m,
                            jac_irow: &jac_irow,
                            jac_jcol: &jac_jcol,
                            jac_values: None,
                            g_l: &prob.g_l,
                            g_u: &prob.g_u,
                            linearity: None,
                            one_based: false,
                            eq_tol: 1e-12,
                            excluded_vars: None,
                            excluded_rows: None,
                        };
                        let inc = pounce_presolve::incidence::EqualityIncidence::from_probe(&probe);
                        let structure = pounce_cli::debug_repl::StructureBook::new(
                            inc,
                            prob.con_names.clone(),
                            prob.var_names.clone(),
                        );
                        let mut h = hook.borrow_mut();
                        h.set_equation_book(book);
                        h.set_structure_book(structure);
                    }
                    // Classify now, while we still own `prob` (it's about to
                    // be moved into `NlTnlp`). Saves a second full parse in the
                    // LP/QP dispatch block below.
                    nl_class = Some(pounce_cli::dispatch::classify_problem_with_threads(
                        &prob,
                        pounce_algorithm::application::feral_num_threads_option(app.options()),
                    ));
                    if !prob.complementarity.is_empty() {
                        nl_pairs = prob
                            .complementarity
                            .iter()
                            .map(|c| pounce_nlp::mpcc::ComplementarityPair {
                                row: c.row,
                                var: c.var,
                            })
                            .collect();
                        // The structure classifier sees the rows without the
                        // pairing (a QPEC reads as a QP), so a convex engine
                        // would solve a different problem. Complementarity is
                        // solved on the NLP arm, through the driver.
                        nl_class = Some(pounce_cli::dispatch::ProblemClass::Nlp);
                    }
                    // `try_new`, not `new`: a model naming AMPL external
                    // functions that `$AMPLFUNC` cannot resolve is a load
                    // error like any other, not a panic (gh#1069).
                    let t_build = std::time::Instant::now();
                    let mut nl_tnlp = match nl_reader::NlTnlp::try_new(prob) {
                        Ok(t) => t,
                        Err(e) => {
                            eprintln!("pounce: failed to load {}: {e}", path.display());
                            return ExitCode::from(2);
                        }
                    };
                    // gh#1440: the trees are taped now, and only FBBT still
                    // reads them. On a 78k-bus AC OPF they are a quarter of
                    // the live heap, so free them before the solve allocates
                    // its own. Bad presolve options are reported below, where
                    // the wrapper is built; keep the trees here. This thread
                    // has the stack that deep trees need to drop (`main`).
                    let fbbt_reads_trees =
                        pounce_presolve::PresolveOptions::from_options_list(app.options())
                            .map_or(true, |o| o.reads_expression_trees());
                    if !fbbt_reads_trees {
                        let trees = nl_tnlp.drop_expression_trees();
                        tracing::debug!(target: "pounce::nl", count = trees.len(),
                            "freed the model's expression trees");
                    }
                    // Reported apart from the parse (gh#1255): on a large
                    // model the tape build is a comparable cost of its own.
                    let build_elapsed = t_build.elapsed().as_secs_f64();
                    let nl_rc = Rc::new(RefCell::new(nl_tnlp));
                    nl_tnlp_handle = Some(Rc::clone(&nl_rc));
                    // gh #703: `nlp_scaling_method=curvature-based` derives
                    // its factors from the model's coefficients, so it has
                    // to be switched on here — while the handle is still
                    // the concrete `NlTnlp` that owns them, and before any
                    // wrapper (presolve, penalty, the variable-scaling
                    // substitution itself) sits in front of it. The
                    // wrappers forward `get_scaling_parameters` and project
                    // the indices, so the factors reach the engine through
                    // the channel user factors already use.
                    // The active-set SQP needs no objective factor: its step QP
                    // measures against the model's own scale (gh#1405).
                    let limits = if app.is_sqp_algorithm_selected() {
                        None
                    } else {
                        app.hessian_diagonal_scaling_limits()
                    };
                    if curvature_scaling_requested(&app)
                        && !nl_rc
                            .borrow_mut()
                            .enable_curvature_scaling(obj_scaling_factor(&app), limits)
                    {
                        eprintln!(
                            "pounce: nlp_scaling_method=curvature-based needs \
                             every row and the objective to be degree <= 2 (it \
                             scales a model by its quadratic coefficients, and \
                             a genuine nonlinearity has none). This model has \
                             at least one row it cannot read that way. Use \
                             gradient-based, or user-scaling with your own \
                             scaling_factor suffixes."
                        );
                        return ExitCode::from(2);
                    }
                    nl_curvature_read_curvature = nl_rc.borrow().curvature_scaling_read_curvature();
                    let lift = nl_rc.borrow().curvature_scaling_obj_factor();
                    if lift != 1.0 {
                        eprintln!(
                            "pounce: note: the objective has a block whose curvature \
                             is below the solver's resolution, so \
                             nlp_scaling_method=curvature-based also scales the \
                             objective by {lift:.2e}. hessian_diagonal_scaling=no \
                             turns this off."
                        );
                    }
                    nl_expr_provider = Some(Rc::clone(&nl_rc)
                        as Rc<RefCell<dyn pounce_nlp::expression_provider::ExpressionProvider>>);
                    let t: Rc<RefCell<dyn TNLP>> = nl_rc;
                    if let Some(info) = t.borrow_mut().get_nlp_info() {
                        if !json_dbg {
                            println!(
                                "Parsed {} vars, {} cons, jac_nnz={}, h_nnz={} in {:.2}s \
                                 (read) + {:.2}s (model build)",
                                info.n,
                                info.m,
                                info.nnz_jac_g,
                                info.nnz_h_lag,
                                elapsed,
                                build_elapsed
                            );
                        }
                    }
                    t
                }
                Err(e) => {
                    eprintln!("pounce: failed to read {}: {e}", path.display());
                    return ExitCode::from(2);
                }
            }
        }
    };

    // issue #196 (and related): does the .nl / CLI request post-optimal work
    // that only the general NLP filter-IPM path provides — the sIPOPT
    // parametric sensitivity step (sens_* suffixes) or a reduced-Hessian
    // computation (--compute-red-hessian)? Neither the --minima multistart
    // driver nor the specialized convex solvers run it, so detect it up front
    // and make sure no path silently drops the request.
    let declares_sens_suffixes = nl_suffixes
        .as_ref()
        .map(sens::is_sensitivity_input)
        .unwrap_or(false);
    // `run_sens=no` is the one option that takes work away: it is how
    // upstream says "solve, but do not take the sensitivity step", and
    // without it a `.nl` carrying the suffixes has no off switch.
    let wants_sens = declares_sens_suffixes && !sens_options.suppresses_sens_step();
    // `compute_red_hessian=yes` reaches the same computation as
    // `--compute-red-hessian`; `rh_eigendecomp=yes` implies it, exactly
    // as `--rh-eigendecomp` does.
    let wants_red_hessian = args.compute_red_hessian || sens_options.wants_reduced_hessian();
    let wants_nlp_postopt = wants_sens || wants_red_hessian;
    // gh#483: does the run ask for user NLP scaling — `nlp_scaling_method=
    // user-scaling` together with at least one `scaling_factor` suffix in the
    // `.nl` for the solver to read? Only the general NLP path implements the
    // scaling callback, so this gates the same "reroute or warn" treatment
    // the post-optimal request gets, rather than the option quietly meaning
    // "no scaling" on a specialized path.
    let wants_user_scaling = app
        .options()
        .get_string_value("nlp_scaling_method", "")
        .ok()
        .and_then(|(v, set)| set.then_some(v))
        .is_some_and(|v| v == "user-scaling")
        && nl_suffixes.as_ref().is_some_and(|s| {
            s.obj_real.contains_key("scaling_factor")
                || s.con_real.contains_key("scaling_factor")
                || s.var_real.contains_key("scaling_factor")
        });
    // gh #703, gh#483 again: `nlp_scaling_method=curvature-based` reaches the
    // engine through exactly the same channel as `user-scaling` — the TNLP's
    // `get_scaling_parameters` callback — and the convex solvers do not call
    // it. They equilibrate internally, so routing a curvature-scaling request
    // there accepts the option and means "not this scaling".
    //
    // That is not a corner case for *this* option: the models it is defined
    // for are the models with quadratic rows, which is precisely the
    // population `classify_problem` sends to the convex path. Both fixtures
    // gh #703 added are convex QCQPs, and of the 47 corpus models the option
    // accepts, 38 classify convex. Without this gate the headline feature is
    // inert by default on the majority of the models it exists for, which is
    // the gh#483 failure verbatim.
    let wants_curvature_scaling = curvature_scaling_requested(&app);
    // gh#483 follow-up: `obj_scaling_factor` is an NLP-path knob — the convex
    // solvers run their own equilibration and never read it. A *negative*
    // factor is upstream's documented spelling for "maximize", so dropping it
    // does not merely leave the conditioning alone: the convex path minimizes
    // an objective the user asked to maximize and reports the wrong optimum
    // with no complaint. (`min (x−3)²` over `x ∈ [0,1]` with
    // `obj_scaling_factor=-1` returned `x = 1`, the minimizer, instead of
    // `x = 0`.) A *positive* factor is genuinely inert on that path — it
    // reports natural units already, so both paths give the same answer — and
    // is deliberately not treated as a conflict.
    //
    // There are *two* channels into the same sign flip, and the guard has to
    // watch both. The option is one. The other is the `.nl`'s objective
    // `scaling_factor` suffix under `nlp_scaling_method=user-scaling`:
    // `scale_user_supplied` installs it as `df` with no sign guard, so a
    // negative entry maximizes exactly as the option does. Watching only the
    // option left `scaling_factor[obj] = -1` plus a forced convex solver
    // returning the minimizer with an "the requested scaling will be skipped"
    // warning — which understates it, since what is skipped is the objective
    // sense, not conditioning. Found by adversarial testing of this guard.
    let negative_obj_scaling_option = app
        .options()
        .get_numeric_value("obj_scaling_factor", "")
        .ok()
        .and_then(|(v, set)| set.then_some(v))
        .is_some_and(|v| v < 0.0);
    let negative_obj_scaling_suffix = wants_user_scaling
        && nl_suffixes.as_ref().is_some_and(|s| {
            s.obj_real
                .get("scaling_factor")
                .and_then(|v| v.first())
                .is_some_and(|&f| f < 0.0)
        });
    let maximize_via_obj_scaling = negative_obj_scaling_option || negative_obj_scaling_suffix;
    let wants_mu_target = barrier_solution_requested(&app);
    // Human-readable description of the requested post-optimal work, reused in
    // the "not available on this path" messages below.
    let postopt_what = match (wants_sens, wants_red_hessian) {
        (true, true) => {
            "a parametric sensitivity step (sIPOPT sens_* suffixes) and a \
             reduced-Hessian computation"
        }
        (true, false) => "a parametric sensitivity step (sIPOPT sens_* suffixes)",
        _ => "a reduced-Hessian computation",
    };

    // Multistart / find-minima: when a `--minima` method is set, drive the
    // local solver in a loop over the *raw* problem TNLP (presolve / counting
    // wrappers are intentionally bypassed so coordinates match the original
    // problem and the clean objective is evaluated directly) and return.
    if args.minima.is_some() && !nl_pairs.is_empty() {
        eprintln!(
            "pounce: --minima does not yet support complementarity constraints \
             (this model declares {}); solve it without --minima.",
            nl_pairs.len()
        );
        return ExitCode::from(2);
    }
    // The sensitivity step would read the lowered model's KKT system (its
    // product rows and the last stage's relaxation), not the declared one.
    if wants_nlp_postopt && !nl_pairs.is_empty() {
        eprintln!(
            "pounce: {postopt_what} is not supported for a model with \
             complementarity constraints (this model declares {}).",
            nl_pairs.len()
        );
        return ExitCode::from(2);
    }
    if let Some(mcfg) = &args.minima {
        // Related to #196: --minima is a multistart search, not a single
        // post-optimal solve, so it does not run the sIPOPT sensitivity /
        // reduced-Hessian step. Warn rather than silently drop the request
        // (sensitivity at a multistart optimum is ill-defined).
        if wants_nlp_postopt {
            eprintln!(
                "pounce: warning: the .nl requests {postopt_what}, but --minima \
                 runs a multistart search that does not compute it; the request \
                 will be skipped. Run without --minima to obtain it."
            );
        }
        if wants_mu_target {
            warn_active_set_overrides_mu_target(&app, nl_dims);
        }
        app.set_presolve_already_applied(true);
        return pounce_cli::minima::run(
            &mut app,
            &inner_tnlp,
            mcfg,
            &args,
            sol_path.as_deref(),
            nl_dual_sign,
        );
    }

    // LP/QP routing (Phase 1). Resolve the `solver_selection` option
    // against the detected problem class. For `.nl` inputs we classify
    // the parsed problem; for builtins we conservatively treat the class
    // as NLP (they are general nonlinear test problems). `auto`/`nlp`
    // both route to the existing solver — the only observable effect in
    // Phase 1 is that an explicit forcing value (e.g. `--solver=lp`)
    // that does not match the detected class is rejected with a clear
    // message, instead of being silently ignored.
    //
    // gh #1183: a convex LP / QP candidate the gh #535 fallback declined, held
    // until the NLP arm has answered so the two can be compared.
    let mut convex_challenger: Option<ConvexChallenger> = None;
    {
        use pounce_cli::dispatch::{ProblemClass, SolverChoice, SolverSelection, resolve_solver};
        let sel_str = app
            .options()
            .get_string_value("solver_selection", "")
            .map(|(v, _)| v)
            .unwrap_or_else(|_| "auto".to_string());
        let selection = match SolverSelection::parse(&sel_str) {
            Some(s) => s,
            None => {
                eprintln!(
                    "pounce: invalid solver_selection '{sel_str}'; valid values: {}",
                    SolverSelection::VALUES.join(", ")
                );
                return ExitCode::from(2);
            }
        };

        // Problem class. The `.nl` path was already classified during the
        // initial parse above (`nl_class`) — we do NOT re-read the file here
        // (re-parsing doubled parse time / peak memory on large models, and
        // its error arm silently fell back to NLP; code review L24). Builtins
        // are treated as general NLP.
        let class = match &args.problem {
            ProblemSource::NlFile(_) => nl_class.unwrap_or(ProblemClass::Nlp),
            ProblemSource::Builtin(_) => ProblemClass::Nlp,
        };

        let choice = match resolve_solver(class, selection) {
            Ok(c) => c,
            Err(msg) if !nl_pairs.is_empty() => {
                eprintln!(
                    "pounce: {msg}; this model declares {} complementarity \
                     constraints, which only the NLP solver handles.",
                    nl_pairs.len()
                );
                return ExitCode::from(2);
            }
            Err(msg) => {
                eprintln!("pounce: {msg}");
                return ExitCode::from(2);
            }
        };

        // issue #196: `wants_sens` / `wants_nlp_postopt` / `postopt_what` were
        // computed above (they also gate the --minima warning). Under `auto`,
        // decline the convex fast-path and fall through to the NLP filter-IPM
        // (which honors the request — correctness over the specialized path's
        // speed); under an explicit convex solver_selection, respect the forced
        // choice but warn (below) instead of silently skipping.
        //
        // The convex arm has a parametric step of its own now
        // (`pounce_convex::QpSensitivity`, reached through
        // `pounce_cli::convex_sens`), so this decline is narrowed to the
        // capability it still lacks rather than to "any post-optimal request".
        // What it can serve is a **parametric step on an LP or convex QP whose
        // pins are equality rows** — see `convex_sens::resolve_pins`, which is
        // where the request stops being expressible and the run falls back.
        //
        // What still reroutes, and why each is a capability rather than an
        // oversight:
        //
        // * **A reduced-Hessian request.** `QpSensitivity::reduced_hessian`
        //   exists, but it is a *different computation* behind the same word —
        //   a null-space projection where the CLI's `sens::try_compute_red_hessian`
        //   takes sIPOPT's Schur route. Serving it here would silently change
        //   which number `--compute-red-hessian` returns. CLAUDE.md names this
        //   as a deliberate non-goal; honoring it means routing.
        // * **The conic path** (`SolverChoice::SocpIpm`). `build_conic` can
        //   answer for every cone family, but the CLI's conic route extracts
        //   through `extract_socp_with_map` into a different provenance map,
        //   and mapping pins through *that* is its own index space. Not
        //   started, so not claimed.
        // * **The active-set engine** (`SolverChoice::QpActiveSet`). It returns
        //   a vertex solution the orthant guard accepts, but its degenerate
        //   bases are exactly the case `QpSensitivity` flags as
        //   `lp_without_crossover`, and that interaction is unmeasured here.
        let convex_can_serve_sens = wants_sens
            && !wants_red_hessian
            && matches!(choice, SolverChoice::LpIpm | SolverChoice::QpIpm);
        let decline_convex_for_postopt = wants_nlp_postopt
            && matches!(selection, SolverSelection::Auto)
            && !convex_can_serve_sens;

        // gh#483: same bargain for user NLP scaling. `nlp_scaling_method=
        // user-scaling` plus the `.nl`'s `scaling_factor` suffixes is honored
        // by the general NLP interior-point path only — the convex solvers run
        // their own internal equilibration and never see the TNLP's scaling
        // callback, so routing there would accept the option and mean "none".
        let decline_convex_for_user_scaling =
            wants_user_scaling && matches!(selection, SolverSelection::Auto);

        // gh #703: and again for curvature-based scaling, for the same reason
        // and through the same callback — but only when the model handed the
        // scheme some curvature to read.
        //
        // The `user-scaling` gate above already has this shape: it requires
        // the option *and* a `scaling_factor` suffix in the `.nl` for the
        // solver to read, because rerouting a model that carries no suffixes
        // buys a different engine and nothing else. The same test applies
        // here, and it is not cosmetic. Leaving it out was measured on the
        // corpus: `nlp_scaling_method=curvature-based` on `lp_israel`, a pure
        // LP, went from 29 iterations on the convex path to 296 on the
        // general one — 29 → 135 for the engine and 135 → 296 for a scaling
        // scheme whose defining input, `Qᵢ`, is empty in every row. On an LP
        // §8 degenerates to Ruiz equilibration of `[A b]`, which is what
        // `pounce-convex` already does internally, so the fast path is not
        // "quietly meaning none" here — it is doing the same kind of work by
        // its own route. That is a claim worth making out loud rather than
        // silently, so the no-curvature case still prints (below); what it
        // does not do is pay for an engine switch that cannot help.
        let decline_convex_for_curvature_scaling = wants_curvature_scaling
            && nl_curvature_read_curvature
            && matches!(selection, SolverSelection::Auto);

        // gh#483 follow-up: a negative `obj_scaling_factor` means maximize,
        // which the convex path cannot express. Unlike the two requests above
        // — where the fast path merely skips *extra* work — taking it here
        // returns the wrong optimum, so under an explicit `solver_selection`
        // this is refused outright below rather than warned about.
        let decline_convex_for_obj_scaling =
            maximize_via_obj_scaling && matches!(selection, SolverSelection::Auto);
        // And for a requested warm start. `warm_start_init_point=yes` asks the
        // solve to begin from the `.nl`'s primal and dual starting values
        // (`x0`, the `d` segment, the `ipopt_zL_in`/`ipopt_zU_in` suffixes),
        // and the convex dispatch below reads none of them: it re-parses the
        // model into a `QpProblem` and runs a cold self-dual start, so with
        // `max_iter=0` it reported `x = 0` and zero duals instead of the
        // supplied point. `pounce_convex::solve_qp_ipm_warm` exists, but it is
        // not that contract either: it recenters the slacks and multipliers
        // into the interior by design (`QpWarmStart`), needs the direct KKT
        // driver, and the conic and active-set engines take no dual seed at
        // all. So under `auto` the general path, which honors every part of
        // the request, takes the model.
        //
        // Only when the `.nl` supplies something to start from, though — the
        // same test the curvature-scaling gate above applies, for the same
        // reason. Pyomo users often set `warm_start_init_point=yes` globally;
        // on a model with no `x`/`d` entries and no `_in` suffixes the reroute
        // buys a different engine and nothing else. Measured on `lp_israel`
        // before this test: 29 iterations on the convex arm, 210 on the NLP
        // one.
        let wants_warm_start = nl_supplies_start
            && app
                .options()
                .get_string_value("warm_start_init_point", "")
                .map(|(v, _)| v == "yes")
                .unwrap_or(false);
        let decline_convex_for_warm_start =
            wants_warm_start && matches!(selection, SolverSelection::Auto);
        // gh#1461: `mu_target > 0` asks for the solution of the barrier problem
        // at that mu, which is a different point from the optimum the convex
        // engines return (`f = 0.886` against `0.5` on a six-variable LP). So
        // it is treated as a negative `obj_scaling_factor` is, not as a
        // skipped extra: `auto` declines, a forced engine is refused below.
        //
        // Not under `algorithm=active-set-sqp`: the general route would then
        // run the SQP, which has no barrier parameter either, so the reroute
        // would change the engine and still return the optimum. That case
        // keeps its route; the warning below covers it.
        let decline_convex_for_mu_target = wants_mu_target
            && matches!(selection, SolverSelection::Auto)
            && !app.is_sqp_algorithm_selected();
        // Any of these declines the fast path; the messages below say which.
        let decline_convex = decline_convex_for_postopt
            || decline_convex_for_user_scaling
            || decline_convex_for_curvature_scaling
            || decline_convex_for_obj_scaling
            || decline_convex_for_warm_start
            || decline_convex_for_mu_target;
        let reaches_nlp_route = decline_convex || matches!(choice, SolverChoice::Nlp);

        // Same bargain for a conic solve that finishes without a verified KKT
        // point: under `auto` the class was our inference, not the user's
        // instruction, so fall through to the NLP filter-IPM (a convex QCQP is
        // also a valid NLP) rather than reporting a failure the general path
        // can solve. Under an explicit `solver_selection` the forced choice is
        // respected and the conic verdict stands — the user asked for that
        // engine and silently answering from a different one would hide it.
        let socp_nlp_fallback = matches!(selection, SolverSelection::Auto);

        // gh #535: and the same bargain again for an LP the convex IPM cannot
        // certify. `auto` for the same reason as above — the LP classification
        // was our inference, so a failure to certify it is ours to fix, while a
        // named engine keeps its verdict. Additionally suppressed when the user
        // set `max_iter` (their budget is the question being answered, and
        // `max_iter=0` must stop without a solve, pounce#186) and when the
        // interactive debugger is attached (the user is stepping *this* engine;
        // silently continuing into a different one would strand the session).
        // See `lp_declines_to_nlp` for the rest of the gating.
        let lp_nlp_fallback = matches!(selection, SolverSelection::Auto)
            && debug_hook.is_none()
            && !max_iter_explicitly_set(&app);

        // Banner-level routing line: report the detected problem class and
        // which of pounce's solvers was selected for it. Gated like the
        // banner (suppressed by `sb yes` and in JSON-debug protocol mode) so
        // stdout stays clean for machine consumers. When we decline the convex
        // fast-path for a post-optimal request (#196), report the NLP path that
        // actually runs, not the convex one `resolve_solver` picked.
        if !suppress_banner && !json_dbg {
            // `algorithm=active-set-sqp` is invisible to `resolve_solver`,
            // which routes on `solver_selection` alone — and that is `auto`
            // on a general NLP no matter how `algorithm` is set. So until
            // this check existed the line read "NLP filter line-search
            // interior-point (pounce-nlp)" on every active-set SQP run: not
            // merely uninformative but the opposite of what happened, on the
            // one line a user reads to confirm which engine they got. The
            // banner above it is worse still (it is a fixed string naming the
            // interior point), so this line is the whole budget.
            //
            // Asked of the application rather than re-derived here, so the
            // announcement and the dispatch cannot disagree; a convex decline
            // still wins, because those routes never reach the SQP driver.
            // Gated on actually reaching the general NLP route, because
            // `is_sqp_algorithm_selected` is also true for
            // `solver_selection=qp-active-set` — and that value routes an LP
            // or convex QP to `pounce_convex::active_set`, a different engine
            // that `choice.describe()` already names correctly. Likewise
            // `algorithm=active-set-sqp` on an LP under `auto` is routed to
            // the convex IPM and never reaches the SQP driver at all, so the
            // `algorithm` option alone does not license this branch.
            let described = if reaches_nlp_route {
                if nl_dims.is_some_and(|(n, m)| app.sqp_auto_handover(n, m)) {
                    // gh#1061: a cold active-set SQP at this size is not a
                    // solve that finishes; see `sqp_auto_handover`.
                    "NLP filter line-search interior point, handing over to active-set SQP"
                } else if app.is_sqp_algorithm_selected() {
                    "active-set SQP (pounce-qp subproblems)"
                } else {
                    SolverChoice::Nlp.describe()
                }
            } else {
                choice.describe()
            };
            println!(
                "Problem class: {}. Selected solver: {} [solver_selection={}].",
                class.name(),
                described,
                sel_str
            );
            println!();
        }

        // gh#1461: every route an active-set method can answer on, not only the
        // convex one. A convex engine forced by name is refused below instead.
        if wants_mu_target && matches!(selection, SolverSelection::Auto | SolverSelection::Nlp) {
            let dims = if reaches_nlp_route { nl_dims } else { None };
            warn_active_set_overrides_mu_target(&app, dims);
        }

        // Dispatch to the specialized convex solvers when resolved.
        // `LpIpm`/`QpIpm` use the convex QP IPM (LP is P = 0); `SocpIpm`
        // reformulates a convex QCQP to second-order cones and uses the
        // conic IPM. Both live in `pounce-convex`.
        //
        // `QpActiveSet` joins them here rather than routing through the SQP
        // outer loop as it used to. The engine is different, but everything
        // wrapped around it — QP extraction, presolve, postsolve, `.sol`
        // writing, status vocabulary, timing — is shared with the IPM, and
        // that shared wrapper is the entire point: the active-set engine had
        // been running with no presolve and no scaling, which costs an
        // active-set method far more than it costs an IPM (its pivot count
        // grows with the problem, an IPM's essentially does not). See
        // `pounce_convex::active_set` for the full rationale.
        if matches!(
            choice,
            SolverChoice::LpIpm
                | SolverChoice::QpIpm
                | SolverChoice::SocpIpm
                | SolverChoice::QpActiveSet
        ) {
            // gh#483 follow-up: `derivative_test` is about the *model*,
            // not the engine, so on the convex route it is run here rather
            // than declined — this dispatch never reaches `optimize_tnlp`,
            // where the NLP path's copy lives. Checking the raw
            // `inner_tnlp` keeps the report in the user's own indices, and
            // running it here (not there) means it cannot fire twice.
            app.run_derivative_test(&inner_tnlp);
            if let Some(d) = app.derivative_check() {
                let _ =
                    CONVEX_DERIVATIVE_CHECK.set(pounce_solve_report::DerivativeCheckInfo::from(&d));
            }
            // Same reason, same place: `install_constant_derivative_hints`
            // lives behind `optimize_tnlp`, so on this route the four
            // constant-derivative hints are read by nothing. gh #588 Q6
            // emptied the NLP path's unexploited-hint table — correctly,
            // it exploits them now — and that silenced the convex route's
            // warning too. Say it here, where the route is known.
            for warning in app.convex_unexploited_hint_warnings() {
                eprintln!("{warning}");
            }
            // gh#483 follow-up: a forced convex solver plus a negative
            // `obj_scaling_factor` has no honest outcome — the engine cannot
            // maximize, and running it anyway hands back the minimizer of the
            // problem the user asked to maximize. Refuse, the way a
            // class/solver mismatch is refused, instead of warning and
            // returning a wrong answer.
            if maximize_via_obj_scaling && !decline_convex_for_obj_scaling {
                eprintln!(
                    "pounce: the objective scaling is negative (maximize) — via \
                     obj_scaling_factor or the .nl's `scaling_factor` suffix — \
                     but solver_selection={sel_str} forces the convex solver \
                     (pounce-convex), which minimizes and does not read that \
                     option — it would report the minimizer of the objective \
                     you asked to maximize. Use solver_selection=nlp or auto \
                     (which routes here automatically), or negate the \
                     objective in the model and drop obj_scaling_factor."
                );
                return ExitCode::from(2);
            }
            // gh#1461: the same refusal for `mu_target`.
            if wants_mu_target && !matches!(selection, SolverSelection::Auto) {
                eprintln!(
                    "pounce: mu_target is positive, which asks for the solution \
                     of the barrier problem at that value, but \
                     solver_selection={sel_str} forces the convex solver \
                     (pounce-convex), which does not read that option - it \
                     would report the optimum of the original problem instead. \
                     Use solver_selection=nlp or auto (which routes there \
                     automatically), or drop mu_target."
                );
                return ExitCode::from(2);
            }
            // issue #196: if the .nl requested a sensitivity / reduced-Hessian
            // step, either reroute (auto) or warn (explicit convex force) so
            // the fast path never silently drops it.
            if wants_nlp_postopt {
                if decline_convex_for_postopt {
                    eprintln!(
                        "pounce: note: this problem classifies as {} but the .nl \
                         requests {postopt_what}, which the convex solver \
                         (pounce-convex) does not provide; routing to the general \
                         NLP interior-point path so the request is honored.",
                        class.name()
                    );
                } else if convex_can_serve_sens {
                    // Served where it was solved. Said out loud because it is a
                    // routing change: the same input used to run on a different
                    // engine, and a user comparing two versions deserves to see
                    // which one answered.
                    eprintln!(
                        "pounce: note: the .nl requests {postopt_what}; the convex \
                         solver (pounce-convex) computes it directly on this {} — \
                         no reroute to the general NLP path is needed.",
                        class.name()
                    );
                } else {
                    eprintln!(
                        "pounce: warning: the .nl requests {postopt_what}, but \
                         solver_selection={sel_str} forces the convex solver \
                         (pounce-convex), which does not compute it; the request \
                         will be skipped. Use solver_selection=nlp or auto to \
                         obtain it."
                    );
                }
            }
            // gh#483: same treatment for `nlp_scaling_method=user-scaling`.
            if wants_user_scaling {
                if decline_convex_for_user_scaling {
                    eprintln!(
                        "pounce: note: this problem classifies as {} but \
                         nlp_scaling_method=user-scaling asks for the .nl's \
                         `scaling_factor` suffixes to be applied, which the \
                         convex solver (pounce-convex) does not do; routing to \
                         the general NLP interior-point path so the scaling is \
                         honored.",
                        class.name()
                    );
                } else {
                    eprintln!(
                        "pounce: warning: nlp_scaling_method=user-scaling asks \
                         for the .nl's `scaling_factor` suffixes to be applied, \
                         but solver_selection={sel_str} forces the convex solver \
                         (pounce-convex), which equilibrates internally and does \
                         not read them; the requested scaling will be skipped. \
                         Use solver_selection=nlp or auto to apply it."
                    );
                }
            }
            // gh #703: same treatment for `nlp_scaling_method=curvature-based`,
            // with a third case the other requests do not have — a model that
            // is degree <= 2 (so the option was accepted) but carries no
            // second-order coefficient at all.
            if wants_curvature_scaling {
                if decline_convex_for_curvature_scaling {
                    eprintln!(
                        "pounce: note: this problem classifies as {} but \
                         nlp_scaling_method=curvature-based asks for factors \
                         derived from the model's quadratic coefficients, which \
                         the convex solver (pounce-convex) does not read; \
                         routing to the general NLP interior-point path so the \
                         scaling is honored.",
                        class.name()
                    );
                } else if !nl_curvature_read_curvature {
                    eprintln!(
                        "pounce: note: nlp_scaling_method=curvature-based was \
                         accepted, but every quadratic coefficient in this \
                         model is zero, so the scheme reduces to Ruiz \
                         equilibration of the linear rows; the convex solver \
                         (pounce-convex) equilibrates internally and keeps the \
                         fast path. Use solver_selection=nlp to run the scheme \
                         on the general path anyway."
                    );
                } else {
                    eprintln!(
                        "pounce: warning: nlp_scaling_method=curvature-based \
                         asks for factors derived from the model's quadratic \
                         coefficients, but solver_selection={sel_str} forces \
                         the convex solver (pounce-convex), which equilibrates \
                         internally and does not read them; the requested \
                         scaling will be skipped. Use solver_selection=nlp or \
                         auto to apply it."
                    );
                }
            }
            // The warm-start decline, or, under a forced convex engine, a
            // warning that the starting point will not be read.
            if wants_warm_start {
                if decline_convex_for_warm_start {
                    eprintln!(
                        "pounce: note: this problem classifies as {} but \
                         warm_start_init_point=yes asks to start from the .nl's \
                         primal and dual values, which the convex solver \
                         (pounce-convex) does not read; routing to the general \
                         NLP interior-point path so the warm start is honored.",
                        class.name()
                    );
                } else {
                    eprintln!(
                        "pounce: warning: warm_start_init_point=yes asks to start \
                         from the .nl's primal and dual values, but \
                         solver_selection={sel_str} forces the convex solver \
                         (pounce-convex), which starts cold and does not read \
                         them; the warm start will be ignored. Use \
                         solver_selection=nlp or auto to honor it."
                    );
                }
            }
            // gh#483 follow-up: the auto-reroute half of the negative
            // `obj_scaling_factor` case (the forced half exited above).
            if decline_convex_for_obj_scaling {
                eprintln!(
                    "pounce: note: this problem classifies as {} but \
                     obj_scaling_factor is negative (maximize), which the \
                     convex solver (pounce-convex) cannot express; routing to \
                     the general NLP interior-point path so the objective \
                     sense is honored.",
                    class.name()
                );
            }
            // gh#1461: the auto-reroute half of the `mu_target` case.
            if decline_convex_for_mu_target {
                eprintln!(
                    "pounce: note: this problem classifies as {} but mu_target \
                     is positive, which asks for the solution of the barrier \
                     problem at that value, and the convex solver \
                     (pounce-convex) does not compute it; routing to the \
                     general NLP interior-point path, which does.",
                    class.name()
                );
            }
            // The convex solvers need the parsed `NlProblem`. The initial
            // parse moved it into `NlTnlp`, which keeps it unmodified and
            // lends it out through `NlTnlp::problem`, so borrow it there.
            // This used to re-parse the file, holding a second full copy next
            // to the first one and its tapes (gh#1255: 14.7 → 15.9 GB and
            // ~8 s of extra parse on `Dual2_5000`). The `NlTnlp` cannot be
            // dropped instead: a declined convex attempt falls through to the
            // NLP solve below, which evaluates it. Only `.nl` inputs ever
            // classify as convex, so the builtin arm falls through to NLP.
            if decline_convex {
                // Declined for #196 / gh#483: fall through to the NLP solve
                // below, which runs the sensitivity / reduced-Hessian step in
                // `on_converged` (writing `sens_sol_state_1` to the `.sol`) and
                // reads the `scaling_factor` suffixes through the TNLP scaling
                // callback.
            } else if let (ProblemSource::NlFile(path), Some(nl_handle)) =
                (&args.problem, nl_tnlp_handle.as_ref())
            {
                // Released at the end of this block, before the NLP fallback
                // below needs the TNLP mutably.
                let nl_guard = nl_handle.borrow();
                let prob = nl_guard.problem();
                // JSON solve report, when requested — same schema as the NLP
                // path, so the benchmark harness can compare convex and NLP
                // solves.
                let json_cfg = args.json_output.as_deref().map(|p| {
                    let input = InputDescriptor::NlFile {
                        path: path.clone(),
                        size_bytes: std::fs::metadata(path).ok().map(|m| m.len()),
                    };
                    (p, args.json_detail, input)
                });
                // Materialize the convex controls in pounce-convex, which owns
                // their typed representation and precedence rules. In
                // particular, unset shared NLP options must not replace the
                // convex driver's independently tuned defaults.
                let convex_opts =
                    match pounce_convex::QpOptions::try_from_options_list(app.options()) {
                        Ok(options) => options,
                        Err(error) => {
                            eprintln!("pounce: convex option setup failed: {error}");
                            return ExitCode::from(2);
                        }
                    };
                // gh #744/#745: the same `bound_relax_factor` widening the NLP
                // path applies, so both arms solve one model.
                let bound_relax = convex_bound_relax(&app);
                // When the convex attempt declines (gh #535 / `socp_nlp_fallback`)
                // the NLP solve below opens its own `Deadline` from the *option
                // value*, which still names the full budget — so a run that spent
                // most of `max_wall_time` here would be granted it again there,
                // and the user's cap would buy up to twice the wall clock they
                // asked for. Charge the declined attempt against the budget; see
                // the deduction below the block.
                let convex_t0 = std::time::Instant::now();
                // Resolve the convex-path presolve switch (#139) once, above
                // the driver split: both convex drivers honour it.
                let presolve_on = match pounce_convex::ConvexPresolveOptions::try_from_options_list(
                    app.options(),
                ) {
                    Ok(options) => options.enabled,
                    Err(error) => {
                        eprintln!("pounce: convex presolve setup failed: {error}");
                        return ExitCode::from(2);
                    }
                };
                if matches!(choice, SolverChoice::SocpIpm) {
                    // `None` means the conic solve came back without a verified
                    // KKT point and declined the problem (only possible under
                    // `auto` — see `socp_nlp_fallback`). It printed and wrote
                    // nothing, so control falls out of this whole block to the
                    // NLP solve below, which produces the one and only verdict.
                    if let Some(code) = run_convex_socp(
                        prob,
                        class,
                        sol_path.as_deref(),
                        json_cfg,
                        debug_hook.as_ref(),
                        args.ampl,
                        convex_opts,
                        bound_relax,
                        presolve_on,
                        socp_nlp_fallback,
                        convex_console(&app, json_dbg),
                    ) {
                        return code;
                    }
                } else {
                    // The interactive debugger is a pdb-for-the-IPM: it pauses on
                    // barrier-IPM iterations (mu, search direction, fraction-to-
                    // the-boundary). The active-set engine is a different
                    // algorithm with no such hook, so a `--debug*` request would
                    // otherwise silently no-op. Say so explicitly.
                    // Forward the `sqp_qp_*` family to the inner engine. Only
                    // explicit settings materialize as overrides, leaving the
                    // direct driver's tuned defaults intact otherwise.
                    let engine_overrides =
                        match pounce_convex::ActiveSetOverrides::try_from_options_list(
                            app.options(),
                        ) {
                            Ok(options) => options,
                            Err(error) => {
                                eprintln!("pounce: active-set option setup failed: {error}");
                                return ExitCode::from(2);
                            }
                        };
                    if matches!(choice, SolverChoice::QpActiveSet) && debug_hook.is_some() {
                        eprintln!(
                            "pounce: note: the interactive debugger is IPM-only and does \
                             not engage on the active-set QP engine (solver_selection=\
                             qp-active-set); the solve runs without pausing. Use \
                             solver_selection=qp-ipm to debug a convex QP interactively."
                        );
                    }
                    // `None` means the convex solve finished an LP without a
                    // certificate and declined it (gh #535, `auto` only — see
                    // `lp_nlp_fallback`). It printed no verdict and wrote no
                    // `.sol`/JSON, so control falls out of this whole block to
                    // the NLP solve below. gh #1183: the declined candidate
                    // lands in `stash`, and the NLP arm's answer is weighed
                    // against it before either verdict is printed.
                    let use_active_set = matches!(choice, SolverChoice::QpActiveSet);
                    let presolve_qp = presolve_on && !convex_can_serve_sens;
                    let console = convex_console(&app, json_dbg);
                    let sens_may_decline = matches!(selection, SolverSelection::Auto);
                    let mut stash: Option<Box<DeclinedQp>> = None;
                    if let Some(code) = run_convex_qp(
                        prob,
                        class,
                        sol_path.as_deref(),
                        // A run that serves a sensitivity request presolves
                        // nothing, and the reason is narrower than it first
                        // looks — worth writing down, because the obvious
                        // reason is wrong.
                        //
                        // It is NOT that presolve's row space would break the
                        // pins. This driver postsolves back to the
                        // extracted-QP space before anything downstream runs
                        // (the same property `con_map`'s dual recovery needs),
                        // so `QpSensitivity` is built on the unpresolved `qp`
                        // and the pin indices stay valid. Measured, not
                        // reasoned: with presolve left on, the step on
                        // `convex_qp_sens.nl` still lands within `1e-6` of the
                        // NLP path's.
                        //
                        // What it *is*: on that fixture presolve fixes the
                        // parameter the pin parametrizes and drops its row
                        // ("3 → 2 vars, 1 → 0 rows, fixed 1"), so the KKT the
                        // sensitivity reads is a postsolve reconstruction
                        // rather than the one the solve converged. The step
                        // costs four orders of accuracy for it — `5.0e-11`
                        // against `6.2e-15` — and that is on the one fixture
                        // that exercises this at all. Whether a reconstructed
                        // bound multiplier can also move the *active set* the
                        // sensitivity infers is unmeasured, and a wrong active
                        // set is a wrong derivative rather than a less
                        // accurate one.
                        //
                        // The NLP path makes the same trade (see
                        // `presolve_opts.enabled = false` below). Presolving a
                        // sensitivity run is a real option and a separate
                        // change, and it needs a fixture that reaches the
                        // active-set question.
                        presolve_qp,
                        json_cfg,
                        debug_hook.as_ref(),
                        args.ampl,
                        convex_opts,
                        bound_relax,
                        use_active_set,
                        engine_overrides,
                        lp_nlp_fallback,
                        console,
                        convex_can_serve_sens
                            .then(|| nl_suffixes.as_ref())
                            .flatten(),
                        // Under `auto` the class was our inference, so an
                        // inexpressible pin is ours to hand back. Under an
                        // explicit convex `solver_selection` the user named the
                        // engine, and silently answering from a different one
                        // would hide that — so there the step is skipped with a
                        // warning, exactly as it was before this path existed.
                        sens_may_decline,
                        None,
                        &mut stash,
                    ) {
                        return code;
                    }
                    if let Some(declined) = stash {
                        convex_challenger = Some(ConvexChallenger {
                            declined,
                            minimize: prob.minimize,
                            nlp_started: std::time::Instant::now(),
                            class,
                            presolve: presolve_qp,
                            convex_opts,
                            bound_relax,
                            use_active_set,
                            engine_overrides,
                            console,
                            serve_sens: convex_can_serve_sens,
                            sens_may_decline,
                        });
                    }
                }
                // Reaching here means the convex attempt declined and the NLP
                // path below owns the verdict; charge it for the time it spent.
                charge_wall_budget(app.options_mut(), convex_t0.elapsed());
                // ...and make that path solve the model the caller DECLARED,
                // which is the whole point of the reroute.
                //
                // Without this the fallback hands the model to the one arm
                // that still applies `bound_relax_factor`, so a route
                // introduced to rescue a declined solve answers a different
                // question than the one asked. Measured on
                // `scaled_feasible_a`: the rerouted point sits **2679.85**
                // outside the declared model — its rows reach `|b| = 2.65e13`
                // and the row width is relative (gh #385) — while reporting
                // `Solve_Succeeded` at `Constraint violation 7.45e-09`. That
                // is the exact failure this branch exists to remove, reached
                // through the mechanism added to repair its one regression.
                //
                // Unset-means-declared is the same rule the convex arm now
                // follows, so `pounce foo.nl` solves one model whichever arm
                // answers. An explicit `bound_relax_factor` is still honoured
                // and still buys Ipopt's model, exactly as
                // `solver_selection=nlp` does — neither is a default.
                if !matches!(
                    app.options().get_numeric_value("bound_relax_factor", ""),
                    Ok((_, true))
                ) {
                    // The discarded `Result<bool, _>` is dead, and provably so
                    // rather than incidentally: `Ok(false)` means "clobber
                    // refused, nothing written", which here would silently
                    // leave the widening on — the very defect this restores.
                    // It cannot happen, because the guard above is exactly
                    // complementary to the refusal. `get_numeric_value`
                    // reports `set == true` iff the tag is in the user's map
                    // (`options_list.rs`, `find_tag`), and `will_allow_clobber`
                    // returns true iff it is ABSENT from that same map. Guard
                    // false ⟹ absent ⟹ clobber allowed ⟹ the write lands.
                    let _ =
                        app.options_mut()
                            .set_numeric_value("bound_relax_factor", 0.0, true, true);
                }
                // The convex arm this solve stands in for stops on the
                // relative duality gap. The NLP test bounds the max-norm
                // complementarity, which leaves a gap of ≈ N·μ: MIPLIB
                // `neos-4763324-toguru` (160k products) certified at 3.1e-6
                // against tol = 1e-8. So hold the NLP arm to the convex arm's
                // gap, unless the caller set `relative_gap_tol` themselves.
                if !matches!(
                    app.options().get_numeric_value("relative_gap_tol", ""),
                    Ok((_, true))
                ) {
                    if let Ok((tol, _)) = app.options().get_numeric_value("tol", "") {
                        let _ = app.options_mut().set_numeric_value(
                            "relative_gap_tol",
                            tol,
                            true,
                            true,
                        );
                    }
                }
            } else if let ProblemSource::NlFile(path) = &args.problem {
                // Every `NlFile` load sets `nl_tnlp_handle`, so this is
                // unreachable today. It is here so a future load path that
                // forgets to set it fails loudly, as the old re-read did on
                // a parse failure, rather than silently rerouting a convex
                // model to the NLP arm.
                eprintln!(
                    "pounce: internal error: {} classified as {} but its parsed \
                     problem is not available to the convex solver",
                    path.display(),
                    class.name()
                );
                return ExitCode::from(2);
            }
            // Builtins never classify as convex; fall through to NLP.
        }
        // `qp-active-set` no longer lands here: it is dispatched with the
        // other convex engines above, straight into `pounce-qp` via
        // `pounce_convex::active_set`, rather than being rewritten to
        // `algorithm=active-set-sqp` and run through the SQP outer loop.
        // Wrapping a QP in an SQP was never wrong — with an exact Hessian and
        // already-linear constraints the first subproblem *is* the original QP
        // — but it forfeited the convex path's presolve, scaling, timing, and
        // status vocabulary in exchange for machinery a QP has no use for.
        // The SQP route remains for genuine NLPs via `algorithm=active-set-sqp`,
        // where the outer loop is doing real work.
        //
        // `nlp` and any unmatched case fall through to the existing NLP
        // solve below unchanged.
        let _ = choice;
    }

    // Does the `.nl` ask for a parametric sensitivity step? When it
    // does, the post-optimal step runs inside `on_converged` below and
    // its result is written back as the `sens_sol_state_1` suffix.
    // `run_sens=no` turns that off (gh#551); `run_sens=yes` cannot turn
    // it *on* — the perturbation itself is declared by the suffixes and
    // there is nothing to step without them, so say so rather than
    // solve and silently report nothing.
    let sens_active = wants_sens;
    if sens_options.run_sens == Some(true) && !declares_sens_suffixes {
        eprintln!(
            "pounce: warning: `run_sens=yes` asks for a parametric sensitivity \
             step, but the input declares none of the sIPOPT suffixes \
             (sens_state_1, sens_state_value_1, sens_init_constr) that say \
             which parameter to perturb; no step will be computed."
        );
    }
    if sens_options.suppresses_sens_step() && declares_sens_suffixes {
        eprintln!(
            "pounce: `run_sens=no` — solving without the parametric \
             sensitivity step the input's sIPOPT suffixes ask for."
        );
    }

    // Capture the converged primal / dual into `nominal_capture` so the
    // JSON report and `.sol` below can ship `solution.x` /
    // `solution.lambda`. The same callback runs the suffix-driven
    // post-processing: the parametric sensitivity step
    // (`sens_sol_state_1`) and the reduced-Hessian computation.
    let nominal_capture: Rc<
        RefCell<
            Option<(
                Vec<pounce_common::types::Number>,
                Vec<pounce_common::types::Number>,
            )>,
        >,
    > = Rc::new(RefCell::new(None));
    let sens_capture: Rc<RefCell<Option<Vec<pounce_common::types::Number>>>> =
        Rc::new(RefCell::new(None));
    // Converged bound multipliers, lifted to full-x order and the user's
    // unscaled-Lagrangian convention (Ipopt `ipopt_zL_out`/`ipopt_zU_out`).
    // Both are `≥ 0` at an active bound; zero elsewhere. Written as `.sol`
    // suffix blocks so Pyomo's `model.ipopt_zL_out` / AMPL `.rc` are
    // populated for reduced-cost / sensitivity work (gh #296).
    let bound_mult_capture: Rc<
        RefCell<
            Option<(
                Vec<pounce_common::types::Number>,
                Vec<pounce_common::types::Number>,
            )>,
        >,
    > = Rc::new(RefCell::new(None));
    let red_hessian_capture: Rc<RefCell<Option<sens::RedHessianResult>>> =
        Rc::new(RefCell::new(None));
    // `on_converged` fires once per converged *attempt*, and when a later
    // attempt loses (the mu fallback, the gh#884 retry, the gh#983 scale
    // audit) the reported answer is replayed from an earlier one. The four
    // captures above hold the firing in progress; each earlier firing's are
    // filed here under its id and the reported firing's are put back once the
    // solve -- ladder included -- is over. Overwriting them in place shipped
    // the discarded attempt's sensitivity step and reduced Hessian beside the
    // winner's point.
    let filed_captures: Rc<RefCell<Vec<(u64, ConvergedCaptures)>>> =
        Rc::new(RefCell::new(Vec::new()));
    let current_firing: Rc<std::cell::Cell<Option<u64>>> = Rc::new(std::cell::Cell::new(None));
    let take_captures = {
        let (cap, sens_cap, bmult_cap, rh_cap) = (
            Rc::clone(&nominal_capture),
            Rc::clone(&sens_capture),
            Rc::clone(&bound_mult_capture),
            Rc::clone(&red_hessian_capture),
        );
        move || ConvergedCaptures {
            nominal: cap.borrow_mut().take(),
            sens: sens_cap.borrow_mut().take(),
            bound_mults: bmult_cap.borrow_mut().take(),
            red_hessian: rh_cap.borrow_mut().take(),
        }
    };
    if args.json_output.is_some() || sol_path.is_some() || sens_active || wants_red_hessian {
        let filed_cb = Rc::clone(&filed_captures);
        let current_cb = Rc::clone(&current_firing);
        let take_cb = take_captures.clone();
        let cap = Rc::clone(&nominal_capture);
        let sens_cap = Rc::clone(&sens_capture);
        let bmult_cap = Rc::clone(&bound_mult_capture);
        let rh_cap = Rc::clone(&red_hessian_capture);
        let suffixes_cb = nl_suffixes.clone();
        let dims_cb = nl_dims;
        let compute_rh = wants_red_hessian;
        let rh_eigen = args.rh_eigendecomp || sens_options.wants_eigendecomp();
        // `--sens-boundcheck` and `sens_boundcheck=yes` both switch the
        // refinement on. The margin: a `--sens-bound-eps` that was
        // actually typed (it carries its own value and implies the
        // flag) wins; otherwise `sens_bound_eps` from the options;
        // otherwise the registered default, which is the same 1e-3 the
        // flag defaults to — so reading the option changes nothing for
        // anyone who does not set it. `sens_bound_eps_explicit`, not a
        // comparison against the default: `--sens-bound-eps 1e-3` is a
        // real request and must still beat the options file.
        let boundcheck_eps = {
            let on = args.sens_boundcheck || sens_options.sens_boundcheck == Some(true);
            let eps = if args.sens_bound_eps_explicit {
                args.sens_bound_eps
            } else {
                sens_options
                    .sens_bound_eps
                    .unwrap_or(pounce_sensitivity::DEFAULT_SENS_BOUND_EPS)
            };
            on.then_some(eps)
        };
        // The refinement releases a bound whose multiplier the step
        // drives negative past the solve's own margin, not past
        // `sens_bound_eps`, which is a primal margin.
        let release_eps = pounce_sensitivity::release_floor_from_options(app.options());
        let sens_opts_cb = sens_options;
        let fixed_var_duals = app.reports_fixed_var_duals();
        // Only the sensitivity and reduced-Hessian paths factor the KKT
        // matrix in this hook; a `.sol` / JSON capture only reads the iterate,
        // and should not cost (or report) an extra Hessian evaluation.
        app.set_on_converged_refreshes_hessian(sens_active || wants_red_hessian);
        app.set_on_converged(Box::new(move |data, cq, nlp, pd| {
            if let Some(prev) = current_cb.replace(data.borrow().on_converged_id) {
                filed_cb.borrow_mut().push((prev, take_cb()));
            }
            let curr = match data.borrow().curr.clone() {
                Some(c) => c,
                None => return,
            };
            // Lift to full length so a fixed / eliminated variable
            // still occupies its slot — AMPL's `.sol` reader matches
            // the x block against the originating `.nl`'s var count.
            let x_iterate = nlp.borrow().lift_x_to_full(&*curr.x);
            // The `.sol` / JSON `solution.x` is the point the user is
            // *told* is the solution, so it goes through
            // `finalize_solution_x` — which adds the
            // `honor_original_bounds` projection undoing the
            // `bound_relax_factor` widening. Without it a bound-pinned
            // solution is reported just outside its own declared bounds
            // even with the option on, because this hook reads the raw
            // iterate rather than the `finalize_solution` payload.
            // `x_iterate` stays unprojected for the sensitivity /
            // reduced-Hessian steps below: those expand around the point
            // the KKT factorization was built at, and must not be handed
            // a base shifted out from under it.
            let x = nlp.borrow().finalize_solution_x(&*curr.x);
            // Reassemble the user-facing `lambda` (length `n_full_g`, in
            // original `.nl` g-row order) via `finalize_solution_lambda`, which
            // inverts the c/d split through `c_map`/`d_map`, unwinds the
            // `c_scale`/`d_scale` scaling, AND divides out `obj_scale_factor`
            // so the dual is in the user's unscaled-Lagrangian convention.
            // (`pack_lambda_for_user` omits the obj_scale division — it feeds
            // the scaled `eval_h` — so using it here left the duals scaled
            // whenever gradient-based scaling triggered: pounce#11 F1.)
            // Concatenating the raw `y_c` then `y_d` blocks here instead would
            // permute the duals on any `.nl` with interleaved eq/ineq rows and
            // leave them scaled — AMPL / Pyomo read the dual block positionally.
            let mut lambda = nlp
                .borrow()
                .finalize_solution_lambda(&*curr.y_c, &*curr.y_d);
            if lambda.is_empty() {
                // Fallback for a non-`OrigIpoptNlp` whose `pack_lambda_for_user`
                // is the empty-vec default: emit the raw `y_c`-then-`y_d`
                // concatenation (no map/scale information available).
                let n_c = curr.y_c.dim() as usize;
                let n_d = curr.y_d.dim() as usize;
                lambda = Vec::with_capacity(n_c + n_d);
                if let Some(dv) = curr
                    .y_c
                    .as_any()
                    .downcast_ref::<pounce_linalg::dense_vector::DenseVector>()
                {
                    lambda.extend_from_slice(&dv.expanded_values());
                } else {
                    lambda.extend(std::iter::repeat(0.0).take(n_c));
                }
                if let Some(dv) = curr
                    .y_d
                    .as_any()
                    .downcast_ref::<pounce_linalg::dense_vector::DenseVector>()
                {
                    lambda.extend_from_slice(&dv.expanded_values());
                } else {
                    lambda.extend(std::iter::repeat(0.0).take(n_d));
                }
            }
            // The lifts below report a fixed variable's multiplier as 0.0
            // because the algorithm never held one; recover it from the
            // reported point before `lambda` moves into the capture.
            let mut z_l_full = nlp.borrow().finalize_solution_z_l(&*curr.z_l);
            let mut z_u_full = nlp.borrow().finalize_solution_z_u(&*curr.z_u);
            if fixed_var_duals {
                nlp.borrow().complete_fixed_var_bound_multipliers(
                    &x,
                    &lambda,
                    &mut z_l_full,
                    &mut z_u_full,
                );
            }
            *cap.borrow_mut() = Some((x.clone(), lambda));

            // Lift the algorithm-side compressed bound multipliers to
            // full-x order in the user's convention. `finalize_solution_z_l`
            // /`_z_u` unwind the fixed-var/scaling maps and divide out
            // `obj_scale_factor`, yielding Ipopt-convention duals
            // (`z_l ≥ 0` at an active lower bound, `z_u ≥ 0` at an active
            // upper bound) — exactly Ipopt's `ipopt_zL_out`/`ipopt_zU_out`
            // (gh #296). A non-`OrigIpoptNlp` returns empty here and no
            // bound-multiplier suffixes are written.
            if !z_l_full.is_empty() || !z_u_full.is_empty() {
                *bmult_cap.borrow_mut() = Some((z_l_full, z_u_full));
            }

            // Suffix-driven post-processing on the converged KKT
            // system: the parametric sensitivity step and (on request)
            // the reduced Hessian.
            if let Some(suffixes) = &suffixes_cb {
                let (n_full, m_full) = dims_cb.unwrap_or((x.len(), 0));
                if sens_active {
                    if let Some(xp) = sens::compute_sens_perturbed_x(
                        data,
                        cq,
                        nlp,
                        Rc::clone(&pd),
                        suffixes,
                        n_full,
                        m_full,
                        &x_iterate,
                        boundcheck_eps,
                        release_eps,
                        &sens_opts_cb,
                    ) {
                        *sens_cap.borrow_mut() = Some(xp);
                    }
                }
                if compute_rh {
                    match sens::try_compute_red_hessian(
                        data,
                        cq,
                        nlp,
                        Rc::clone(&pd),
                        suffixes,
                        rh_eigen,
                        &sens_opts_cb,
                    ) {
                        Some(r) => *rh_cap.borrow_mut() = Some(r),
                        None => eprintln!(
                            "pounce: --compute-red-hessian requested but the `red_hessian` \
                             suffix is missing or empty in the input .nl"
                        ),
                    }
                }
            }
        }));
    }

    // Optionally wrap with presolve before counting so eval-call
    // counts reflect what the solver actually issues.
    let mut presolve_opts = match pounce_presolve::PresolveOptions::from_options_list(app.options())
    {
        Ok(o) => o,
        Err(e) => {
            eprintln!("pounce: presolve setup failed: {e}");
            return ExitCode::from(2);
        }
    };
    // Sensitivity / reduced-Hessian post-processing reads the converged
    // KKT system and indexes it with suffixes defined against the
    // original `.nl`. Presolve tightens bounds and drops rows, which
    // would shift that indexing — so disable it when either is active.
    if (sens_active || wants_red_hessian) && presolve_opts.enabled {
        eprintln!(
            "pounce: disabling presolve — sensitivity / reduced-Hessian post-processing \
             operates on the original (un-presolved) KKT system"
        );
        presolve_opts.enabled = false;
    }
    // Complementarity pairs index the model's own rows and variables, and
    // presolve drops rows and (with linear-equality elimination) columns.
    if !nl_pairs.is_empty() && presolve_opts.enabled {
        eprintln!(
            "pounce: disabling presolve — the model's complementarity pairs index its \
             original rows and variables"
        );
        presolve_opts.enabled = false;
    }
    let presolve_handle = if presolve_opts.enabled {
        let p = Rc::new(RefCell::new(match &nl_expr_provider {
            Some(ep) => pounce_presolve::PresolveTnlp::with_expression_provider(
                Rc::clone(&inner_tnlp),
                Rc::clone(ep),
                presolve_opts,
            ),
            None => pounce_presolve::PresolveTnlp::new(Rc::clone(&inner_tnlp), presolve_opts),
        }));
        // gh#1196: postsolve's dual recovery runs after the solve's own
        // deadline checks have stopped. Hand it the same budget, measured
        // from here — before the solve's clock starts, so it can only trip
        // earlier, never later, than the solve's.
        {
            let limit = |name: &str| {
                app.options()
                    .get_numeric_value(name, "")
                    .map_or(1e6, |(v, _)| v)
            };
            p.borrow_mut()
                .set_deadline(Some(pounce_common::timing::Deadline::new(
                    limit("max_wall_time"),
                    limit("max_cpu_time"),
                )));
        }
        // Force the lazy init now so we can print a one-line summary.
        let _ = p.borrow_mut().get_nlp_info();
        {
            let h = p.borrow();
            let tr = h.tighten_report();
            let dropped = h.n_dropped_rows();
            let licq = h
                .licq_verdict()
                .map(|v| format!("{v:?}"))
                .unwrap_or_else(|| "off".into());
            if !json_dbg {
                println!(
                    "Presolve: tightened {} bounds ({} newly-finite), dropped {} redundant rows, LICQ={}",
                    tr.n_tightened, tr.n_new_finite, dropped, licq
                );
            }
            if let Some(fr) = h.fbbt_report() {
                if !json_dbg {
                    println!(
                        "Presolve FBBT: {} sweeps, {} variable tightenings (Σ|Δ|={:.3e})",
                        fr.iterations, fr.bound_updates, fr.total_tightening
                    );
                }
                if let Some(witness) = fr.infeasibility_witness {
                    eprintln!("pounce: FBBT detected infeasibility (witness constraint {witness})");
                }
            }
        }
        Some(p)
    } else {
        None
    };
    // Phase 6 (#487) stacks on top: it is the one pass that removes
    // *columns*, so it must be the outermost layer, and it is the layer the
    // `.sol` / JSON writers below read the full-space solution back out of.
    let elim_handle = match (&presolve_handle, presolve_opts.linear_eq_reduction) {
        (Some(p), true) => {
            let e = Rc::new(RefCell::new(pounce_presolve::LinearEqElimTnlp::new(
                Rc::clone(p) as Rc<RefCell<dyn TNLP>>,
                presolve_opts,
            )));
            // Force the lazy init so the summary below reports real numbers.
            let _ = e.borrow_mut().get_nlp_info();
            if !json_dbg {
                let h = e.borrow();
                let r = h.report();
                println!(
                    "Presolve linear-equality reduction: eliminated {} columns \
                     ({} pinned, {} aggregated), dropped {} rows ({} redundant)",
                    h.n_eliminated_vars(),
                    r.n_constant_vars,
                    r.n_aggregated_vars,
                    h.n_eliminated_rows(),
                    r.n_redundant_rows,
                );
            }
            Some(e)
        }
        _ => None,
    };
    let post_presolve: Rc<RefCell<dyn TNLP>> = match (&elim_handle, &presolve_handle) {
        (Some(e), _) => Rc::clone(e) as Rc<RefCell<dyn TNLP>>,
        (None, Some(p)) => Rc::clone(p) as Rc<RefCell<dyn TNLP>>,
        (None, None) => Rc::clone(&inner_tnlp),
    };

    // The CLI owns its explicit wrapper so `.nl` input can supply an
    // ExpressionProvider for FBBT and so it can report presolve diagnostics
    // before solving. This also keeps the sensitivity branch above un-presolved
    // when it disabled the local wrapper, without mutating the user's `presolve`
    // option.
    app.set_presolve_already_applied(true);

    // `POUNCE_DROP_HESSIAN=1` hides the model's second derivatives, so a
    // `.nl` — which always carries an exact Hessian through AMPL's AD —
    // can be benchmarked as the Hessian-less model the quasi-Newton and
    // finite-difference paths actually target. See `no_hessian_tnlp`.
    let post_presolve: Rc<RefCell<dyn TNLP>> =
        if pounce_cli::no_hessian_tnlp::NoHessianTnlp::requested() {
            Rc::new(RefCell::new(
                pounce_cli::no_hessian_tnlp::NoHessianTnlp::new(Rc::clone(&post_presolve)),
            ))
        } else {
            Rc::clone(&post_presolve)
        };

    // Wrap so we can pull eval-call counts out for the final summary.
    let counting = Rc::new(RefCell::new(CountingTnlp::new(Rc::clone(&post_presolve))));
    let tnlp: Rc<RefCell<dyn TNLP>> = Rc::clone(&counting) as Rc<RefCell<dyn TNLP>>;

    // Problem statistics are emitted by the engine now (application.rs),
    // gated on print_level, so every frontend gets them identically (#206).
    // The branded logo + copyright banner still print up-front, before the
    // problem is read — see near the top of `run`.

    // Build diagnostics state from `--dump …` flags. None of these
    // flags is required, but `--dump-dir` / `--dump-format` on their
    // own (no `--dump <cat>`) yields an empty config and we skip
    // installation entirely — there's nothing to write.
    let diagnostics_handle = match build_diagnostics(
        &args.dump_specs,
        args.dump_dir.as_ref(),
        args.dump_format.as_deref(),
    ) {
        Ok(d) => d,
        Err(msg) => {
            eprintln!("pounce: {msg}");
            return ExitCode::from(2);
        }
    };
    if let Some(diag) = diagnostics_handle.as_ref() {
        if !json_dbg {
            println!(
                "Diagnostics: dumping to {} ({} categor{} configured)",
                diag.dump_dir().display(),
                diag.config.categories.len(),
                if diag.config.categories.len() == 1 {
                    "y"
                } else {
                    "ies"
                },
            );
        }
        app.set_diagnostics(Rc::clone(diag));
    }

    // Snapshot NLP dimensions before the solve so we can use them in
    // both the console summary and the JSON report. Borrowing here is
    // safe because we hold no outstanding borrow on the counting
    // wrapper yet.
    let nlp_info_snapshot = tnlp.borrow_mut().get_nlp_info();

    // Solve, with a re-solve loop: the debugger's `resolve` command stops
    // the current solve and leaves a `RestartRequest` in `restart_cell`.
    // We then apply the staged option overrides, seed the next solve from
    // the captured `x` (via `SeededTnlp`), re-install a fresh debugger,
    // and run again. Without `resolve`, this runs exactly once.
    let mut solve_tnlp: Rc<RefCell<dyn TNLP>> = Rc::clone(&tnlp);
    // The run-ending `EXIT:` / `POUNCE <version>:` verdict belongs to the
    // whole run, not to each attempt. Deferred from here through the
    // second-opinion ladder below, which releases it and prints it once
    // with the status that actually ships. Without this, every retry
    // driver's attempt printed its own verdict and a run that recovered
    // reported a mid-run one that read as the final answer.
    //
    // Once, OUTSIDE the loop: a debugger `resolve` goes round it again, and
    // there is exactly one release below. Deferring per pass left the
    // counter at 1 after a resolve, so the run printed no verdict at all.
    app.defer_end_verdict();
    // gh #1183: with a declined convex candidate pending, not even the ladder
    // may print the verdict -- which candidate reports is decided only once
    // the NLP point is final, below. This second deferral is released there.
    if convex_challenger.is_some() {
        app.defer_end_verdict();
    }
    // gh#1009: the active-set SQP outer loop (`optimize_sqp_tnlp`) never
    // installs the debug hook — only the filter-IPM consumes it — so
    // `--debug*` here would print the "debugger enabled" banner and then run
    // to completion without a pause, and `--debug-on-error` would never break
    // in. Say so, as the active-set QP engine's dispatch does. That note and
    // this one cannot both fire: with a debugger attached the convex route
    // never falls through to here (`lp_nlp_fallback` requires no hook).
    // `is_sqp_algorithm_selected` is the predicate `optimize_tnlp` dispatches
    // on, so it is also true for `solver_selection=qp-active-set` on a QP
    // whose convex route was declined (a post-optimal request, #196); the
    // note names both selectors.
    if debug_hook.is_some() && app.is_sqp_algorithm_selected() {
        eprintln!(
            "pounce: note: the interactive debugger is IPM-only and does not \
             engage on the active-set SQP solver (algorithm=active-set-sqp or \
             solver_selection=qp-active-set); the solve runs without pausing. \
             Drop that option to debug this model on the interior-point \
             solver."
        );
    }
    // A model with complementarity pairs is solved by the driver, which runs
    // its own sequence of lowered solves and certifies the answer; the
    // debugger's re-solve loop and the second-opinion ladder below both
    // assume one solve of one model and stand down.
    let mut mpcc_outcome: Option<pounce_restoration::mpcc_driver::MpccOutcome> = None;
    if !nl_pairs.is_empty() {
        if debug_hook.is_some() {
            eprintln!(
                "pounce: the interactive debugger does not yet support complementarity \
                 constraints (this model declares {}); run without --debug.",
                nl_pairs.len()
            );
            return ExitCode::from(2);
        }
        let narrate = pounce_algorithm::second_opinion::narration_is_wanted(app.options());
        match pounce_restoration::mpcc_driver::solve_mpcc(
            &mut app,
            Rc::clone(&tnlp),
            nl_pairs.clone(),
            &mut |line| {
                if narrate {
                    eprintln!("{line}");
                }
            },
        ) {
            Ok(out) => {
                if narrate {
                    eprintln!(
                        "{}",
                        pounce_algorithm::mpcc::describe_outcome(
                            out.reported,
                            out.solves.len(),
                            out.total_iterations,
                            out.max_abs_product,
                            out.certificate.as_ref(),
                        )
                    );
                }
                mpcc_outcome = Some(out);
            }
            Err(e) => {
                eprintln!("pounce: cannot solve this model's complementarity constraints: {e}");
                return ExitCode::from(2);
            }
        }
    }
    let mut status = if let Some(out) = &mpcc_outcome {
        out.status
    } else {
        loop {
            let st = app.optimize_tnlp(Rc::clone(&solve_tnlp));
            let req = restart_cell.borrow_mut().take();
            let Some(req) = req else { break st };
            for (k, v) in &req.options {
                if let Err(e) = app.options_mut().read_from_str(&format!("{k} {v}\n"), true) {
                    eprintln!("pounce: re-solve could not set {k}={v}: {e}");
                }
            }
            // Full primal-dual warm restart (`resolve`): install the captured
            // 8-vector iterate and turn on the warm-start initializer so the
            // duals carry over and the barrier resumes at the captured μ
            // instead of cold-restarting at `mu_init`. The primal-only path
            // (sweep / multistart, `warm == None`) leaves these off and just
            // seeds `x` through `SeededTnlp` below.
            if let Some(snap) = req.warm {
                let mu = snap.mu();
                app.set_warm_start_iterate(snap);
                let _ = app
                    .options_mut()
                    .read_from_str("warm_start_init_point yes\n", true);
                if mu.is_finite() && mu > 0.0 {
                    let _ = app
                        .options_mut()
                        .read_from_str(&format!("warm_start_target_mu {mu}\n"), true);
                }
            }
            solve_tnlp = Rc::new(RefCell::new(pounce_cli::seeded_tnlp::SeededTnlp::new(
                Rc::clone(&tnlp),
                req.seed_x,
            )));
            if let Some(hook) = debug_hook.as_ref() {
                // Re-arm the SAME debugger for the next solve (the hook is consumed
                // per `optimize_tnlp`). Reusing it — rather than building a fresh
                // one — preserves the stdin pump, the `hello` handshake, and any
                // breakpoints, and avoids leaking a second stdin-reader thread.
                app.set_debug_hook(hook.clone());
            }
            eprintln!(
                "pounce: re-solving from saved point with {} option override(s)…",
                req.options.len()
            );
        }
    };

    // Snapshot the statistics from the solve whose verdict `status` currently
    // reflects. The MC64 scaling retry below runs a *second* solve into the
    // same `app`, which overwrites `app.statistics()`. On a non-promoting
    // retry we keep the original local-infeasibility verdict, so we must keep
    // the original stats too — otherwise the summary/JSON report would pair the
    // original verdict with the failed retry's iteration count / objective. We
    // adopt the retry's stats only when the retry is actually promoted (below).
    let mut solve_stats = match &mpcc_outcome {
        Some(out) => out.statistics.clone(),
        None => app.statistics(),
    };

    // Second-opinion ladder: a failing verdict gets re-solved along up to
    // three deliberately different trajectories before it ships. Policy in
    // `pounce_algorithm::second_opinion`, driver in
    // `pounce_restoration::second_opinion_driver` — the CLI is one of four
    // surfaces that run it, and the rationale for every rung lives with the
    // policy rather than here.
    //
    // Two CLI-only exemptions gate it:
    //
    //  * A presolve-*certified* infeasibility. The ladder exists to
    //    second-guess a *numerical* local-infeasibility verdict that a bad
    //    scaling or an unlucky barrier trajectory may have manufactured;
    //    re-solving to double-check an exact proof would burn whole solves to
    //    re-derive something no knob can affect.
    //  * An attached debugger. Each rung is a fresh `optimize_tnlp`, and the
    //    debug hook is consumed per solve — an interactive session would find
    //    its breakpoints gone and the iterate replaced under it.
    let presolve_certified = presolve_handle
        .as_ref()
        .and_then(|p| p.borrow().certified_infeasible());
    let second_opinion =
        if debug_hook.is_none() && presolve_certified.is_none() && mpcc_outcome.is_none() {
            // Gated like every other banner the CLI prints: `print_level 0` is a
            // request for silence, and the ladder's narration is no more exempt
            // than the `EXIT:` block or the degeneracy diagnosis. The ladder still
            // *runs* -- silence is about the console, not about the answer. The
            // gate itself is shared with the C interface so the two cannot drift.
            let narrate = pounce_algorithm::second_opinion::narration_is_wanted(app.options());
            let outcome = run_second_opinion_ladder(
                &mut app,
                Rc::clone(&tnlp),
                status,
                solve_stats.clone(),
                &mut |line| {
                    if narrate {
                        eprintln!("{line}");
                    }
                },
            );
            status = outcome.status;
            solve_stats = outcome.statistics.clone();
            outcome
        } else {
            // The ladder is exempted here, so it cannot be the one to release the
            // deferred verdict — release it on this path too, or a debugger
            // session and a presolve-certified infeasibility each lose their
            // `EXIT:` line entirely.
            if app.release_end_verdict() {
                app.print_end_verdict(status);
            }
            SecondOpinionOutcome::unchanged(status, solve_stats.clone())
        };
    // gh#1277: the ladder probes presolve before running any rung, so on a
    // run without `presolve` it can be the one that proves the model
    // infeasible. Report that proof exactly as a `presolve=yes` run would
    // (`201`, "detected by presolve"): it is the same proof.
    let presolve_certified = presolve_certified.or(second_opinion.proved_infeasible);
    // Put back the captures of the firing whose attempt is being reported
    // (see `filed_captures`). The ladder only runs on statuses no converged
    // attempt reports, and a converged rung promotes, so the application's
    // last solve names the right firing either way; `None` means the reported
    // attempt never fired and nothing it captured stands.
    if let Some(last) = current_firing.take() {
        filed_captures.borrow_mut().push((last, take_captures()));
    }
    let reported_firing = app.reported_on_converged_id();
    if let Some((_, c)) = filed_captures
        .borrow_mut()
        .drain(..)
        .find(|(id, _)| Some(*id) == reported_firing)
    {
        *nominal_capture.borrow_mut() = c.nominal;
        *sens_capture.borrow_mut() = c.sens;
        *bound_mult_capture.borrow_mut() = c.bound_mults;
        *red_hessian_capture.borrow_mut() = c.red_hessian;
    }
    // gh #508's arbiter used to live here: every rung printed its own
    // `EXIT:` banner, so when nothing was promoted the terminal's last word
    // was the last REJECTED rung's, while the `.sol`, the summary and the JSON
    // report all carried the original verdict. `validation/p3_control.py`
    // keeps the last `EXIT:` line it sees and pairs it with the `.sol`, so it
    // recorded a status the `.sol` never held. Measured on
    // `min (x-5)² s.t. x²+δ = 0` at `tol=1e-4`: the console ended
    // `Error in step computation.` (δ=1e-9) and `Maximum Number of Iterations
    // Exceeded.` (δ=1e-1) over a `.sol` that said locally infeasible in both.
    //
    // There is nothing left to arbitrate. The verdict is deferred across the
    // whole run and printed exactly once, by whoever releases the last
    // deferral, with the status that ships — so the terminal's final word is
    // the true one by construction rather than by a correcting re-emission
    // after the fact. Re-emitting here now would print it twice.

    // Failure diagnosis, printed once, after the ladder has finished moving
    // `status` and before the machine-readable verdict below.
    //
    // Two statuses get a diagnosis because two statuses are routinely correct
    // and useless. `Invalid_Number_Detected` says a non-finite value reached
    // the algorithm and says nothing about which one: on the KRONOS corpus all
    // four such losses had the culprit sitting in the starting vector the model
    // itself supplied — `hong`'s x0 is literally `[NaN, NaN, NaN, NaN, 0, …]` —
    // and the user was told none of that. `Infeasible_Problem_Detected` is a
    // *local* statement about a nonconvex problem, and when the constraint
    // Jacobian is rank-deficient at the point the solve started from, LICQ
    // fails there and the verdict is a statement about the point at least as
    // much as about the problem: ten of the fifteen corpus losses carry that
    // verdict on models an independent solver proves feasible to 2.4e-7.
    //
    // The audit runs on `inner_tnlp` — the user's own TNLP, before presolve,
    // elimination, scaling or the counting wrapper — for the same reason
    // `run_derivative_test` does: a wrapper renumbers variables, so naming
    // `x[3]` of a presolved model points at a *neighbouring* variable's
    // answer. That is the gh#450 failure mode, and a diagnosis that names the
    // wrong variable is worse than none. Going around `counting` also keeps
    // the reported eval counts honest — this costs one call of each callback,
    // and they are the diagnosis's, not the solver's.
    //
    // It is spent only on a run that has already failed, and it changes
    // nothing — not the status, not the trajectory, not an option.
    if matches!(
        status,
        ApplicationReturnStatus::InvalidNumberDetected
            | ApplicationReturnStatus::InfeasibleProblemDetected
    ) && app
        .options()
        .get_integer_value("print_level", "")
        .map(|(v, _found)| v >= 1)
        .unwrap_or(true)
        && let Some(diagnosis) = pounce_nlp::degeneracy::diagnose_start_point(&inner_tnlp, 6)
    {
        if let Some(what) = diagnosis.audit.describe() {
            eprintln!("pounce: the model is not finite at its own starting point: {what}.");
        }
        // Not when presolve *proved* the infeasibility. The ladder is exempt
        // there for the reason given at its own guard — re-solving to
        // second-guess a proof is a waste — and the advice below is the same
        // mistake in words: on a certified-infeasible model with any
        // structurally-zero Jacobian row, this told the user to doubt a
        // verdict the `.sol` had just stamped `solve_result_num` 201,
        // "proved". Rank-deficiency is a statement about the starting point,
        // and a bound-propagation refutation is not.
        //
        // The non-finite audit above keeps running: "your model is NaN at its
        // own start" is true and worth saying whoever proved what.
        if presolve_certified.is_none()
            && status == ApplicationReturnStatus::InfeasibleProblemDetected
            && let Some(jac) = diagnosis.jacobian.as_ref()
            && let Some(what) = jac.describe(6)
        {
            eprintln!("pounce: the constraint Jacobian is rank-deficient there: {what}.");
            eprintln!(
                "pounce: LICQ fails at a point like that, so a local-infeasibility verdict \
                 reached from it is as much a statement about the starting point as about the \
                 problem. Try a different starting point, or `start_point_perturbation 1e-2`."
            );
        }
    }

    // ---- Objective sense: the report carries the model's own, not the
    // ---- internal minimization's (gh#959 follow-up)
    //
    // Same root as the dual-sign block further down, one field over. A
    // `maximize` `.nl` is solved as `min -f`, so every objective the algorithm
    // recorded is the negated one, and the JSON report carried it: on the
    // Wyndor LP written as a maximize, `solver_selection=auto` reported
    // `objective: 36` and `solver_selection=nlp` reported `-36` for the same
    // file. Both convex arms report `sign * sol.obj + obj_const` — the model's
    // own sense, said so in their own comments — and this arm did not, so the
    // field a benchmark harness or `scripts/sweep-fixtures.sh` reads was
    // engine-dependent.
    //
    // Applied to `final_objective` AND `final_scaled_objective` together, so
    // their ratio — which is the objective scaling factor, and which
    // `issue_266_mu_min_scaled_floor.rs` reads as exactly that — is unmoved.
    // `nl_dual_sign` is `+1` for a minimize `.nl` and for every builtin.
    //
    // What is deliberately NOT touched is the console residual table printed
    // by `Application::emit_end_summary`. That block is diffed against
    // `ipopt`'s own output (see the note on `print_declared_violation` in
    // `pounce-solve-report/src/console.rs`), and upstream prints the internal
    // value there too: `AmplTNLP::eval_f` returns `obj_sign * objval`, and the
    // summary prints what the TNLP returned. Flipping that row would trade one
    // divergence for another, against a surface whose whole job is to match.
    // The line below is how a reader of the console is told instead — additive,
    // maximize-only, and outside the diffed table, exactly as
    // `print_declared_violation` is.
    if nl_dual_sign < 0.0 {
        solve_stats.final_objective = -solve_stats.final_objective;
        solve_stats.final_scaled_objective = -solve_stats.final_scaled_objective;
    }

    // The machine-readable verdict, printed exactly once per run, after every
    // path above has finished moving `status`.
    //
    // Free-form banners are not a usable status channel and the ladder is what
    // proved it. `Application::emit_end_summary` prints one `EXIT:` banner per
    // *solve*, so a laddered run prints one per rung — and a consumer that
    // scans the whole log for known phrases picks up whichever phrase it ranks
    // first, not whichever solve shipped. `benchmarks/scripts/run_nl_bench.sh`
    // ranks "Maximum Number of Iterations Exceeded" above "Converged to a point
    // of local infeasibility", so on `cresc100` — where the barrier rung hits
    // `max_iter` and the original infeasibility verdict then stands — it
    // recorded `Maximum_Iterations_Exceeded` for a run that shipped
    // `Infeasible_Problem_Detected`. Wrong status, no error, straight into
    // `BENCHMARK_REPORT.md`.
    //
    // That driver already prefers a `Status:` line and only falls back to
    // phrase-ranking because nothing ever emitted one. This is that line. It
    // carries the upstream enumerator spelling (`Infeasible_Problem_Detected`),
    // which is what CUTEst tables and the reference JSONs use, and being last
    // and unique it cannot be confused with a rung's banner.
    //
    // Gated like the banners it disambiguates: `print_level >= 1` (at 0 the
    // console is silent by request), and never under `--json-debug`, whose
    // stdout is a pure protocol channel.
    //
    // The maximize note above and this line both live in `print_nlp_trailer`,
    // which a pending gh #1183 convex candidate holds back until the NLP
    // answer is known to be the one that reports.
    if convex_challenger.is_none() {
        print_nlp_trailer(
            &app,
            json_dbg,
            nl_dual_sign,
            solve_stats.final_objective,
            status,
        );
    }

    // `solve_stats` was snapshotted right after the solve loop and updated
    // above iff the MC64 retry was promoted, so it always matches `status`.
    let counters = counting.borrow();
    if json_dbg {
        // Pure protocol channel: emit a `terminated` lifecycle event in
        // place of the human summary, so a visual debugger gets a clean
        // end-of-session signal with the final status and stats.
        let ev = serde_json::json!({
            "event": "terminated",
            "status": format!("{status:?}"),
            "status_message": print::status_message(status),
            "iterations": solve_stats.iteration_count,
            "objective": solve_stats.final_objective,
            "evals": {
                "obj": counters.n_obj.get(),
                "obj_grad": counters.n_grad_f.get(),
                "constr": counters.n_g.get(),
                "constr_jac": counters.n_jac_g.get(),
                "hess": counters.n_h.get(),
            },
        });
        println!("{ev}");
    }
    // The console end-of-run summary is emitted by the engine now
    // (application.rs), gated on print_level; the CLI only prints the JSON
    // event variant above (#206).
    drop(counters); // release before JSON block (which re-borrows the wrapped TNLP).

    // Active-set SQP fallback: that solve path bypasses the IPM-only
    // `on_converged` hook the `.sol` / JSON writers read, so
    // `nominal_capture` is still empty even on a clean solve. Backfill it
    // from the solution `CountingTnlp` captured at `finalize_solution`
    // (original-problem space, the same `x` / `lambda` the IPM hook would
    // have recorded). Only fills when empty, so the IPM path is untouched.
    //
    // The two flags record that a cell now holds that payload rather than
    // `on_converged`'s, because the frames differ: `CountingTnlp` sits
    // inside the gh#486 scaling wrapper (see **Frame** below), so this
    // payload is already in the model's units and the variable-scaling undo
    // further down must skip it. Before they existed an SQP solve under
    // `nlp_scaling_method=user-scaling` with `scaling_factor[x1] = 10`
    // wrote `x1 = 0.1` (correct 1) and `ipopt_zU_out = -10` (correct -1)
    // to the `.sol`: the factor applied twice. The row duals are not
    // touched by that undo, so `lambda` was right throughout.
    let mut x_capture_from_finalize = false;
    let mut z_capture_from_finalize = false;
    if nominal_capture.borrow().is_none() {
        if let Some(xl) = counting.borrow().captured_solution() {
            *nominal_capture.borrow_mut() = Some(xl);
            x_capture_from_finalize = true;
        }
    }
    // The bound multipliers too, from the same `finalize_solution` lift:
    // without them an SQP `.sol` carried no `ipopt_zL_out` / `ipopt_zU_out`
    // at all while every other engine's did. Empty blocks (a non-
    // `OrigIpoptNlp` model) are left alone, as below.
    if bound_mult_capture.borrow().is_none() {
        if let Some((z_l, z_u)) = counting.borrow().captured_bound_mults() {
            if !z_l.is_empty() || !z_u.is_empty() {
                *bound_mult_capture.borrow_mut() = Some((z_l, z_u));
                z_capture_from_finalize = true;
            }
        }
    }

    // ...and OVERWRITE it, not merely backfill it, when a losing retry's
    // answer was thrown away and an earlier attempt's replayed.
    //
    // `on_converged` fires once per *attempt*. A retry that converged and
    // was then refused on the answer (gh#884's promotion gate, or the μ
    // fallback's, pounce#870) has already run it, so `nominal_capture`
    // holds the **discarded** point while `status`, `objective` and every
    // statistic beside them were floored back to the attempt that won.
    // The `.sol` `x`, the JSON's `solution.x` and the dual block all come
    // from this cell, so without the overwrite one run reports two
    // different answers: measured on a declined retry, the `.sol` held
    // `f = -6.3274` and the JSON report beside it said `-6.1768`, with
    // `pounce verify` on the `.sol` confirming the file carried the loser.
    //
    // `captured_solution()` is refreshed by `FinalizeSnapshot::replay`,
    // which restores the winning attempt by *calling* `finalize_solution`
    // — so the last capture is always the answer being reported, on this
    // path and on the ordinary one. Gated on the flag rather than taken
    // unconditionally because the two agree everywhere else, and
    // `on_converged`'s capture is the one that has had the gh#486
    // variable-scaling substitution undone against the algorithm's own
    // iterate; this swap is for the case where that capture describes a
    // point nobody is reporting.
    //
    // **Frame**: `CountingTnlp` sits INSIDE the gh#486 scaling wrapper
    // (`main.rs` hands `counting` to `optimize_tnlp`, which wraps what it is
    // handed) and OUTSIDE the presolve one (`counting.inner` is
    // `post_presolve`, and it captures before forwarding). So this payload
    // has ALREADY had `x /= d`, `z *= d` applied by
    // `scaling_tnlp::finalize_solution`, and has NOT been lifted out of the
    // reduced presolve space. The lift below must therefore still run on it;
    // the gh#486 correction must not, or it lands twice. Measured before
    // this flag existed, on `mpcc_scholtes4_biactive` under
    // `nlp_scaling_method=curvature-based`: a declined retry reported
    // `x = [7.28e-14, 7.28e-14, -3.63e-09]` against the correct
    // `[1.46e-13, 1.46e-13, -1.82e-09]` — every component off by exactly the
    // factor, with the objective beside it unchanged and right. Silent,
    // plausible, wrong: the shape this whole block exists to remove, one
    // wrapper over.
    //
    // The square-system stage of the ladder is the same case by another
    // route: it finalizes `counting` directly, outside every
    // `optimize_tnlp`, so `on_converged` never sees its point. Today the cell
    // is empty whenever it runs — `on_converged` fires only on a converged
    // attempt, and a converged rung would have promoted first — so this is
    // the backfill above made unconditional, for the one promotion whose
    // answer by construction never passes through that hook.
    let square_system_promoted = second_opinion.promoted_by
        == Some(pounce_algorithm::square_system::SQUARE_SYSTEM_RUNG_LABEL);
    // The presolve rung (gh#1176) is the same case once more: the ladder
    // wraps the model in the presolve layer for that rung only, so the
    // `on_converged` capture holds the *reduced* problem's iterate -- row
    // multipliers short by every dropped row, and bound multipliers on bounds
    // presolve derived -- while `counting` received postsolve's answer,
    // lifted to the original problem with the derived-bound duals recovered.
    // The CLI's own presolve swaps that lifted answer in further down; this
    // rung's wrapper is not the one it knows about.
    let presolve_rung_promoted =
        second_opinion.promoted_by == Some(pounce_algorithm::second_opinion::PRESOLVE_RUNG_LABEL);
    // A declared-complementarity run is the same case again: every lowered
    // solve that converged ran `on_converged`, so the cell holds the *last*
    // one's point — and the driver runs the continuation and the exact
    // product both and may report the first. The driver forwards only the
    // answer it reports, through `finalize_solution`, outside every
    // `optimize_tnlp`. Measured on `qpec_small.nl`: the JSON carried the
    // exact stage's `(1.000019, 1.0000095, 0)` at objective 4.5e-10 while the
    // continuation's answer, the one reported, sat at 0.
    if app.answer_restored_from_floor()
        || square_system_promoted
        || presolve_rung_promoted
        || mpcc_outcome.is_some()
    {
        if let Some(xl) = counting.borrow().captured_solution() {
            *nominal_capture.borrow_mut() = Some(xl);
            x_capture_from_finalize = true;
        }
        // The bound multipliers are the same story one field over: they
        // also come from `on_converged`, they are also the loser's, and
        // they are what `ipopt_zL_out` / `ipopt_zU_out` ship to Pyomo and
        // AMPL for reduced-cost work (gh #296). Both sources apply the
        // same `finalize_solution_z_l` / `_z_u` lift, so this is the same
        // number rather than a compatible one. Empty blocks are left
        // alone: a non-`OrigIpoptNlp` model writes no such suffixes, and
        // overwriting a populated capture with an empty pair would drop
        // them rather than correct them.
        if let Some((z_l, z_u)) = counting.borrow().captured_bound_mults() {
            if !z_l.is_empty() || !z_u.is_empty() {
                *bound_mult_capture.borrow_mut() = Some((z_l, z_u));
                z_capture_from_finalize = true;
            }
        }
    }

    // Under the l1 penalty the converged iterate has the penalty's slacks
    // after the variables of the model it was given, so every per-variable
    // capture is too long. AMPL and Pyomo read a `.sol` by position and count:
    // a 4-variable model came back with 14 values. Before the lifts below,
    // which assume the length of that model. Nothing else lengthens a capture.
    if let Some(n) = counting
        .borrow_mut()
        .get_nlp_info()
        .map(|i| i.n.max(0) as usize)
    {
        if let Some((x, _)) = nominal_capture.borrow_mut().as_mut() {
            x.truncate(n);
        }
        if let Some((z_l, z_u)) = bound_mult_capture.borrow_mut().as_mut() {
            z_l.truncate(n);
            z_u.truncate(n);
        }
        if let Some(x) = sens_capture.borrow_mut().as_mut() {
            x.truncate(n);
        }
    }

    // Presolve row-dropping: both lambda sources above (`on_converged`
    // and the `CountingTnlp` fallback) sit *outside* presolve, so their
    // `lambda` is in the reduced kept-row space — length `m_out`, not the
    // original `.nl`'s `m`. AMPL / Pyomo read the `.sol` dual block
    // positionally against the originating `.nl`, so a short block
    // mis-aligns or is rejected. `PresolveTnlp::finalize_solution` already
    // lifted the duals back to the original row order *and* recovered
    // multipliers for the dropped rows; swap that full-length vector in.
    // Phase 6 (#487) removes columns too, so with it active every capture
    // taken outside the wrappers — `on_converged`, the `CountingTnlp`
    // fallback, the bound-multiplier suffixes — is in the reduced variable
    // space as well, and short in both directions.
    let elim_reduced = elim_handle
        .as_ref()
        .map(|e| {
            let h = e.borrow();
            h.n_eliminated_vars() > 0 || h.n_eliminated_rows() > 0
        })
        .unwrap_or(false);
    if let Some(p) = &presolve_handle {
        // `postsolve_rewrote_duals`: M24's derived-bound recovery can move a
        // multiplier onto a kept row even when no row was dropped.
        let lifted = if p.borrow().n_dropped_rows() > 0
            || elim_reduced
            || p.borrow().postsolve_rewrote_duals()
        {
            p.borrow().finalized_full_solution()
        } else {
            None
        };
        if let Some((x_full, lam_full)) = lifted {
            if let Some((x, lambda)) = nominal_capture.borrow_mut().as_mut() {
                *lambda = lam_full;
                if elim_reduced {
                    *x = x_full;
                }
            }
        }
    }
    // Variable scaling (gh#486) is the same shape of problem as the
    // reductions above, one level further out: the `on_converged` hook
    // reads the algorithm's own iterate, and under a change of
    // variables that iterate is in scaled coordinates. `.sol` and the
    // JSON report must carry the model's own units, so undo the
    // substitution here. `finalize_solution` already did it for every
    // consumer that reads THAT payload; this fixes the ones that do not.
    //
    // The lengths are asserted rather than zipped: a `zip` against a
    // shorter factor vector would leave the tail in scaled coordinates
    // and report it as though it were in the model's units, which no
    // reader could detect. Both captures come from the same iterate the
    // factors were built against, so a mismatch is a wiring bug.
    // Skipped, per cell, when the capture came from the `finalize_solution`
    // payload (the SQP backfill or the floor-restore overwrite above): that
    // payload is the output of this very substitution, so correcting it
    // again squares the factor. Per cell rather than one flag because the
    // two backfills are independent — a non-`OrigIpoptNlp` model yields an
    // `x` capture and no bound multipliers.
    if let Some(d) = app.variable_scaling() {
        if let Some((x, _lambda)) = nominal_capture
            .borrow_mut()
            .as_mut()
            .filter(|_| !x_capture_from_finalize)
        {
            assert_eq!(
                x.len(),
                d.len(),
                "scaling: captured {} variables but {} factors",
                x.len(),
                d.len()
            );
            for (xi, s) in x.iter_mut().zip(d.iter()) {
                *xi /= s;
            }
        }
        if let Some((z_l, z_u)) = bound_mult_capture
            .borrow_mut()
            .as_mut()
            .filter(|_| !z_capture_from_finalize)
        {
            assert_eq!(
                z_l.len(),
                d.len(),
                "scaling: captured {} bound multipliers but {} factors",
                z_l.len(),
                d.len()
            );
            assert_eq!(z_l.len(), z_u.len(), "z_L and z_U must be the same length");
            for ((l, u), s) in z_l.iter_mut().zip(z_u.iter_mut()).zip(d.iter()) {
                *l *= s;
                *u *= s;
            }
        }
    }

    // Bound multipliers are per *variable*, so only the column reduction can
    // shorten them. Swap in the wrapper's full-space pair when — and only
    // when — the captured one is the wrong length; leaving a correctly-sized
    // capture alone keeps the scaling path that produced it untouched.
    if elim_reduced {
        if let Some(full) = elim_handle
            .as_ref()
            .and_then(|e| e.borrow().finalized_full_solution().cloned())
        {
            if let Some((z_l, z_u)) = bound_mult_capture.borrow_mut().as_mut() {
                if z_l.len() != full.z_l.len() {
                    *z_l = full.z_l;
                    *z_u = full.z_u;
                }
            }
        }
    }

    // M24: `PresolveTnlp::finalize_solution` rewrites bound multipliers that
    // belong to the original problem's rows — a dropped singleton row's bound
    // handed back to the row, and a multiplier on a bound presolve *derived*
    // from rows recovered onto the active rows and declared bounds it came
    // from — and the full-length `lambda` swapped in above carries the other
    // half. The bound capture was taken outside presolve, so it still holds
    // the solver's numbers; overwrite the entries presolve changed so the
    // `.sol` agrees with that `lambda`. `PresolveTnlp` sits inside the gh#486
    // scaling wrapper, so its values are in the model's units, as this capture
    // is after the scaling undo above; the objective-sense flip below applies
    // to both alike.
    if let Some(p) = &presolve_handle {
        let overrides = p.borrow().bound_multiplier_overrides().to_vec();
        if !overrides.is_empty() {
            if let Some((z_l, z_u)) = bound_mult_capture.borrow_mut().as_mut() {
                for (j, zl, zu) in overrides {
                    if let (Some(a), Some(b)) = (z_l.get_mut(j), z_u.get_mut(j)) {
                        *a = zl;
                        *b = zu;
                    }
                }
            }
        }
    }

    // ---- Objective sense: carry the duals back into the user's frame ----
    //
    // gh#959. Every capture above is a dual of the problem the ENGINE solved,
    // and for a `maximize` `.nl` that problem is `min -f`: the evaluator
    // negates the objective (`NlTnlp::eval_f` / `eval_grad_f` read
    // `prob.minimize`) and nothing between there and here puts the sign back.
    // So the multipliers, the reduced costs and the `.sol` marginals built from
    // them all came out negated against Ipopt, against the analytic shadow
    // prices, and — the part that makes it an internal contradiction rather
    // than a convention disagreement — against POUNCE's own convex arms on the
    // *same file*, which apply exactly this `sign` in
    // `qp_extract::recover_duals` / the `ipopt_zL_out` block of
    // `run_convex_qp`.
    //
    // Upstream is the reference for which direction is right, and it does this
    // in one place too — `AmplTNLP::finalize_solution`, where `obj_sign == -1`
    // selects `lambda_sol = +lambda`, `z_L_sol = -z_L`, `z_U_sol = +z_U`
    // against the minimize branch's `-lambda`, `+z_L`, `-z_U`. The `.sol`
    // writer negates `mult_g` on the way out (a marginal is `d obj / d b`, not
    // a multiplier), so writing `sign * lambda` here is what makes the file
    // carry `+lambda` for a maximize model. The bound blocks are emitted below
    // as `+z_l` / `-z_u`, so scaling the captures by `sign` turns them into
    // `-z_l` / `+z_u` — upstream's maximize branch, term for term.
    //
    // Applied here, after presolve lifting and the gh#486 scaling undo, so it
    // lands once on the numbers BOTH the `.sol` and the JSON report read: those
    // two must never disagree about a sign (issue #294's whole subject).
    // `nl_dual_sign` is `1.0` for a minimize `.nl` and for every builtin, so
    // this block is a no-op on the path the existing corpus covers.
    if nl_dual_sign < 0.0 {
        if let Some((_x, lambda)) = nominal_capture.borrow_mut().as_mut() {
            for v in lambda.iter_mut() {
                *v = nl_dual_sign * *v;
            }
        }
        if let Some((z_l, z_u)) = bound_mult_capture.borrow_mut().as_mut() {
            for v in z_l.iter_mut().chain(z_u.iter_mut()) {
                *v = nl_dual_sign * *v;
            }
        }
    }

    // ---- gh #1183: the LP / convex-QP → NLP fallback picks the more ----
    // ---- accurate of its two candidates                              ----
    //
    // gh #535 re-solves an LP (or convex QP) the convex arm could not certify
    // on the NLP arm, and used to report the NLP answer whatever it was. On
    // NETLIB WOOD1P / WOODW and MIPLIB leo2 the discarded convex point was the
    // more accurate one — the NLP arm's `Solve_Succeeded` is judged on Ipopt's
    // scaled criteria and certified a point that fails an unscaled check the
    // convex candidate passes. So both are measured here by one ruler — the
    // five relative KKT residuals of `RelativeKktResiduals`, on the declared
    // model — and the smaller error reports, subject to the status guards in
    // `convex_candidate_wins`. (Not the convex stopping rule's
    // `kkt_residuals_above_floor`: it ranks WOOD1P / WOODW the wrong way.)
    //
    // This sits after every lift above — presolve, elimination, variable
    // scaling, the maximize sign — so the NLP point measured is exactly the
    // one the `.sol` and JSON would carry, and before anything below writes
    // either. The NLP arm's `EXIT:` / `Status:` lines were held back for it
    // (the extra `defer_end_verdict` at the solve, `print_nlp_trailer`).
    let mut convex_fallback_info: Option<pounce_cli::solve_report::ConvexFallbackInfo> = None;
    if let Some(mut ch) = convex_challenger.take() {
        let nlp_engine = if square_system_promoted {
            "square-lm"
        } else if app.answer_from_active_set_sqp() {
            "sqp-active-set"
        } else {
            "nlp"
        };
        // gh #1183: both points on one ruler — the five relative residuals
        // an independent verifier judges a point by (`RelativeKktResiduals`),
        // on the declared model. Not the convex stopping rule's
        // `kkt_residuals_above_floor`: that one reads rows absolutely and
        // complementarity per product, and on NETLIB WOOD1P / WOODW it ranks
        // the pair the opposite way to the verifier (see the type's docs).
        //
        // One ruler in the literal sense, too: both points are read against
        // one `RelativeKktScale`, the larger of their two. Each point's own
        // scale grows with its own iterates and multipliers, so read that way
        // an NLP point whose duals drifted to `1e8` would score a stationarity
        // error of `1` as `1e-8` and win for it (gh #1184 review).
        let declared = &ch.declined.declared;
        let nlp_point = {
            let point = nominal_capture.borrow();
            let mults = bound_mult_capture.borrow();
            point.as_ref().and_then(|(x, lambda)| {
                let (z_l, z_u) = match mults.as_ref() {
                    Some((l, u)) => (Some(l.as_slice()), Some(u.as_slice())),
                    None => (None, None),
                };
                pounce_cli::qp_extract::qp_point_from_nl(
                    ch.minimize,
                    &ch.declined.con_map,
                    declared,
                    x,
                    lambda,
                    z_l,
                    z_u,
                    pounce_convex::QpStatus::OptimalInaccurate,
                )
            })
        };
        // The point each arm would report: the NLP one was captured after its
        // `honor_original_bounds` projection.
        let convex_honored =
            ch.console
                .honored(&ch.declined.sol, declared, &declared.lb, &declared.ub);
        let convex_point = convex_honored.as_ref().unwrap_or(&ch.declined.sol);
        let convex_scale = convex_point.relative_kkt_scale(declared);
        let scale = match &nlp_point {
            Some(p) => convex_scale.shared_with(&p.relative_kkt_scale(declared)),
            None => convex_scale,
        };
        let nlp_rel = nlp_point
            .as_ref()
            .map(|p| p.relative_kkt_residuals_at(declared, &scale));
        let convex_rel = convex_point.relative_kkt_residuals_at(declared, &scale);
        let nlp_kkt_error = nlp_rel.map(|r| r.max());
        let convex_kkt_error = convex_rel.max();
        // gh#1351: an NLP `Diverging_Iterates` whose point's direction is a
        // verified recession ray of the declared model proves there is no
        // optimum, so no convex "optimum" may outrank it on residuals: the
        // diverged point's relative error reads `1` by construction.
        let nlp_unbounded = nlp_unboundedness_certified(status, declared, nlp_point.as_ref());
        let convex_wins = !nlp_unbounded
            && convex_candidate_wins(
                convex_kkt_error,
                ch.declined.sol.status,
                nlp_kkt_error,
                nlp_solve_succeeded(status),
            );
        // The replay needs the parsed problem, which the challenger does not
        // keep (see its memory note). The `NlTnlp` the NLP arm just solved
        // owns it, unmodified, so borrow it there (gh#1255) rather than
        // re-read the `.nl`.
        let replay_guard = match (&args.problem, convex_wins) {
            (ProblemSource::NlFile(_), true) => nl_tnlp_handle.as_ref().map(|h| h.borrow()),
            _ => None,
        };
        let replay_prob = replay_guard.as_deref().map(nl_reader::NlTnlp::problem);
        let convex_wins = replay_prob.is_some();
        let convex_engine = ch.engine();
        let convex_status = qp_status_to_ars(ch.declined.sol.status);
        let (winner, loser) = if convex_wins {
            (convex_engine, nlp_engine)
        } else {
            (nlp_engine, convex_engine)
        };
        let nlp_err_text =
            nlp_kkt_error.map_or_else(|| "no point to measure".to_string(), |e| format!("{e:.2e}"));
        eprintln!(
            "pounce: note: LP/QP fallback (gh #1183): convex ({convex_engine}) answer \
             relative KKT error {convex_kkt_error:.2e} ({}, {} iterations), NLP ({nlp_engine}) \
             answer {nlp_err_text} ({}, {} iterations); reporting the {} answer.",
            convex_status.upstream_name(),
            ch.declined.sol.iters,
            status.upstream_name(),
            solve_stats.iteration_count,
            if convex_wins { "convex" } else { "NLP" },
        );
        let info = pounce_cli::solve_report::ConvexFallbackInfo {
            winner: winner.to_string(),
            loser: loser.to_string(),
            convex_kkt_error,
            convex_status: convex_status.upstream_name().to_string(),
            convex_iterations: ch.declined.sol.iters as _,
            nlp_kkt_error,
            nlp_status: status.upstream_name().to_string(),
            nlp_iterations: solve_stats.iteration_count,
            convex_wallclock_time_secs: ch.declined.elapsed,
            nlp_wallclock_time_secs: ch.nlp_started.elapsed().as_secs_f64(),
        };
        if convex_wins {
            // The NLP verdict is not printed at all: release the deferral the
            // solve took for this decision without printing what it held.
            let _ = app.release_end_verdict();
            ch.declined.arbitration = Some(info);
            let json_cfg = match (&args.json_output, &args.problem) {
                (Some(p), ProblemSource::NlFile(path)) => Some((
                    p.as_path(),
                    args.json_detail,
                    InputDescriptor::NlFile {
                        path: path.clone(),
                        size_bytes: std::fs::metadata(path).ok().map(|m| m.len()),
                    },
                )),
                _ => None,
            };
            let mut no_stash = None;
            let replay_prob = replay_prob.expect("convex_wins implies the parsed problem");
            let code = run_convex_qp(
                replay_prob,
                ch.class,
                sol_path.as_deref(),
                ch.presolve,
                json_cfg,
                None,
                args.ampl,
                ch.convex_opts,
                ch.bound_relax,
                ch.use_active_set,
                ch.engine_overrides,
                false,
                ch.console,
                ch.serve_sens.then_some(nl_suffixes.as_ref()).flatten(),
                ch.sens_may_decline,
                Some(ch.declined),
                &mut no_stash,
            );
            if let Some(diag) = diagnostics_handle.as_ref() {
                write_diagnostics_manifest(diag, &problem_desc, convex_status);
            }
            // A replay cannot decline (the gate is skipped), and its
            // extraction succeeded once already on this very model.
            return code.unwrap_or_else(|| ExitCode::from(2));
        }
        if app.release_end_verdict() {
            app.print_end_verdict(status);
        }
        print_nlp_trailer(
            &app,
            json_dbg,
            nl_dual_sign,
            solve_stats.final_objective,
            status,
        );
        convex_fallback_info = Some(info);
    }

    // Reduced Hessian: print to stderr (informational), mirroring
    // upstream sIPOPT's RedHessian / Eigenvalues prints in
    // `SensReducedHessianCalculator.cpp`.
    //
    // A square-system promotion produces neither post-solve output, and says
    // so here rather than leaving a `Solve_Succeeded` run silently without
    // the `sens_sol_state_1` block or the reduced Hessian it asked for. Both
    // are computed inside `on_converged` from the interior-point solver's
    // converged KKT factorization, and the square-system stage answered from
    // Levenberg–Marquardt on `c(x) = 0` instead: there is no IPM factor at
    // its point, and its multipliers are the zero ones `∇f = 0` admits, not
    // the ones a parametric step would be taken from. Nothing is
    // substituted for either; the warning is also recorded in the report.
    let postopt_withheld = square_system_promoted && (sens_active || wants_red_hessian);
    if postopt_withheld {
        let what = match (sens_active, wants_red_hessian) {
            (true, true) => {
                "the sIPOPT sensitivity step (sens_sol_state_1) and the reduced Hessian were"
            }
            (true, false) => "the sIPOPT sensitivity step (sens_sol_state_1) was",
            _ => "the reduced Hessian was",
        };
        let text = format!(
            "{what} not produced: the reported point came from the second-opinion \
             ladder's square-system stage ({}), bounded Levenberg–Marquardt on c(x) = 0, \
             not from the interior-point solve, so there is no converged IPM KKT \
             factorization to compute it from and the multipliers are the zero ones \
             a zero objective gradient admits",
            pounce_algorithm::square_system::SQUARE_SYSTEM_RUNG_LABEL,
        );
        eprintln!("pounce: warning: {text}.");
        solve_stats
            .warnings
            .push(format!("square_system_no_postopt: {text}"));
    }
    if let Some(rh) = red_hessian_capture.borrow().as_ref() {
        sens::print_red_hessian_to_stderr(rh);
    } else if wants_red_hessian && !postopt_withheld {
        eprintln!(
            "pounce: --compute-red-hessian requested but the reduced Hessian \
             was not produced (see warnings above)."
        );
    }

    // Assemble the AMPL `.sol` suffix blocks. The parametric
    // sensitivity step contributes `sens_sol_state_1` (the perturbed
    // primal) when the `.nl` declared the sIPOPT suffixes.
    let mut sol_suffixes: Vec<nl_writer::SolSuffix> = Vec::new();
    if let Some(xp) = sens_capture.borrow().clone() {
        sol_suffixes.push(nl_writer::SolSuffix {
            name: "sens_sol_state_1".to_string(),
            target: nl_writer::SolSuffixTarget::Var,
            values: nl_writer::SolSuffixValues::Real(xp),
        });
    }
    // Bound-multiplier suffixes (`ipopt_zL_out` / `ipopt_zU_out`): the
    // reduced costs / bound sensitivities. Pyomo maps these `.sol` suffix
    // blocks straight onto `model.ipopt_zL_out` / `model.ipopt_zU_out` and
    // AMPL onto variable `.rc` (gh #296).
    //
    // Sign convention — verified numerically against Ipopt 3.14 on
    // bound-active models (gh #296): Ipopt's AMPL `.sol` writes
    //   `ipopt_zL_out = +z_l`  (≥ 0 at an active lower bound), and
    //   `ipopt_zU_out = −z_u`  (≤ 0 at an active upper bound),
    // i.e. both equal the objective-gradient component at the bound
    // (`∂f/∂x_i`). `finalize_solution_z_l`/`_z_u` return the internal
    // multipliers with `z_l, z_u ≥ 0` (Ipopt's internal convention), so
    // the lower block is emitted as-is and the upper block is negated to
    // match Ipopt's output. (`min (x−3)² s.t. x≤1`: x*=1, ∂f/∂x=−4, so
    // Ipopt writes `ipopt_zU_out = −4`; pounce now matches.)
    if let Some((z_l_full, z_u_full)) = bound_mult_capture.borrow().clone() {
        let z_u_neg: Vec<pounce_common::types::Number> = z_u_full.iter().map(|&z| -z).collect();
        sol_suffixes.push(nl_writer::SolSuffix {
            name: "ipopt_zL_out".to_string(),
            target: nl_writer::SolSuffixTarget::Var,
            values: nl_writer::SolSuffixValues::Real(z_l_full),
        });
        sol_suffixes.push(nl_writer::SolSuffix {
            name: "ipopt_zU_out".to_string(),
            target: nl_writer::SolSuffixTarget::Var,
            values: nl_writer::SolSuffixValues::Real(z_u_neg),
        });
    }

    // Emit the JSON solve report, when requested. Written AFTER the
    // console summary so a piped `pounce ... --json-output -` reader
    // could be wired up later without disturbing stdout (today we
    // write to a path; stdout-mode is a follow-up).
    if let Some(json_path) = &args.json_output {
        let input = match &args.problem {
            ProblemSource::Builtin(name) => InputDescriptor::Builtin { name: name.clone() },
            ProblemSource::NlFile(p) => InputDescriptor::NlFile {
                path: p.clone(),
                size_bytes: std::fs::metadata(p).ok().map(|m| m.len()),
            },
        };
        let mut builder = ReportBuilder::new(args.json_detail, input);
        if let Some(info) = nlp_info_snapshot {
            builder.problem.n_variables = info.n;
            // `info.m` is the reduced kept-row count under presolve, but
            // the lifted `lambda` (and the `.sol`) carry the original
            // `.nl` constraint count — and `SolutionInfo::lambda` is
            // documented to have length `problem.n_constraints`. Report
            // the original `m` so that invariant holds.
            let n_dropped = presolve_handle
                .as_ref()
                .map(|p| p.borrow().n_dropped_rows())
                .unwrap_or(0);
            builder.problem.n_constraints = info.m + n_dropped;
            builder.problem.n_objectives = 1; // pounce IPM uses obj 0; multi-obj is read but ignored
            builder.problem.nnz_jac_g = Some(info.nnz_jac_g);
            builder.problem.nnz_h_lag = Some(info.nnz_h_lag);
        }
        // The model's declared sense. Both convex arms set this from
        // `NlProblem::minimize`; this one never did, so a `maximize` `.nl`
        // came out of the NLP arm described as a minimization — and now that
        // `solution.lambda` beside it is in the user's sense (gh#959), the
        // field a consumer would read to interpret that sign was the one that
        // was wrong. `true` for every builtin, which is what it already said.
        builder.problem.minimize = nl_dual_sign > 0.0;
        // The arm that produced this verdict, not the one routing
        // picked: a convex solve that declines its own result lands
        // here (gh #535) after the `Selected solver:` banner has
        // already said `pounce-convex`.
        //
        // "the arm" is two arms, and this used to be a constant. Everything
        // that reaches this block went through `IpoptApplication::optimize_*`,
        // which dispatches on `is_sqp_algorithm_selected` — so a general NLP
        // under `algorithm=active-set-sqp` was reported as `nlp` by exactly
        // the field whose doc comment says it exists so that a reroute leaves
        // a trace. `scripts/sweep-fixtures.sh` reads this field for its engine
        // column, so the blind spot CLAUDE.md describes there covered the SQP
        // arm too: a change that moved a model between the interior-point and
        // active-set arms could not show up in a sweep diff.
        //
        // Read after the solve, so it is also right for the late convex
        // declines above: those call back into `optimize_tnlp` and get
        // whichever arm the option selects, long after the banner printed.
        //
        // A square-system promotion answered from Levenberg–Marquardt on
        // `c(x) = 0`, not from the interior-point iterate, so it gets its own
        // name: reported as `nlp`, a model moving onto that stage would move
        // only `2nd=` in the sweep and hide which algorithm produced `x`.
        builder.solution.engine = if square_system_promoted {
            "square-lm"
        } else if app.answer_from_active_set_sqp() {
            // On the auto-handover route (gh#1061) the active-set SQP answered
            // only if the handover or crossover was accepted; otherwise the
            // interior point did, and the column says so.
            "sqp-active-set"
        } else {
            "nlp"
        }
        .to_string();
        builder.solution.status = status;
        // Same source of truth as the `.sol` writer below — a run must not
        // report 201 in one output and 200 in the other.
        builder.solution.solve_result_num = presolve_verdict(presolve_certified, status).1;
        builder.solution.objective = solve_stats.final_objective;
        if let Some((x, lambda)) = nominal_capture.borrow().clone() {
            builder.solution.x = x;
            builder.solution.lambda = lambda;
        }
        builder.ingest_stats(&solve_stats);
        note_integer_relaxation(&mut builder.stats);
        note_derivative_check(&mut builder.stats);
        if let Some(linsol) = app.linear_solver_summary() {
            builder.set_linear_solver_summary(linsol);
        }
        // gh #850: what the ladder did, and in particular what the *base*
        // solve did before it. `ingest_stats` above has just written the
        // promoted rung's iteration count as though it were the solve's, and
        // without this nothing in the report says the base solver failed --
        // which turns a lost solve into a recorded speed-up.
        if second_opinion.reportable() {
            builder.set_second_opinion(second_opinion.report_info());
        }
        // Declared complementarity: `ingest_stats` wrote the reported lowered
        // solve's statistics, one of several the driver ran. The block records
        // which formulation answered, every lowered solve, the true total
        // iteration count, and the stationarity certificate.
        if let Some(out) = &mpcc_outcome {
            let mut info = out.report_info();
            // The driver solves the internal minimization; `solution.objective`
            // is in the model's own sense, so these are too.
            for s in &mut info.solves {
                s.objective = s.objective.map(|f| nl_dual_sign * f);
            }
            builder.set_complementarity(info);
        }
        if let Some(info) = &convex_fallback_info {
            // gh #1183 review: the run also paid for the convex attempt the
            // NLP answer beat; report the whole run's wall time.
            builder.stats.total_wallclock_time_secs += info.convex_wallclock_time_secs;
        }
        builder.convex_fallback = convex_fallback_info.clone();

        // `Full` detail carries the suffix blocks: the sensitivity
        // result and, when computed, the reduced Hessian (packed as
        // problem-level suffixes — see `pounce-cli`'s sens module).
        if matches!(args.json_detail, ReportDetail::Full) {
            for s in &sol_suffixes {
                builder
                    .solution
                    .suffixes
                    .push(sens::sol_suffix_to_report(s));
            }
            if let Some(rh) = red_hessian_capture.borrow().as_ref() {
                builder.solution.suffixes.push(SolutionSuffix {
                    name: "_red_hessian".to_string(),
                    target: "problem".to_string(),
                    kind: "real".to_string(),
                    values: rh.hr.clone(),
                    int_values: Vec::new(),
                });
                builder.solution.suffixes.push(SolutionSuffix {
                    name: "_red_hessian_vars".to_string(),
                    target: "problem".to_string(),
                    kind: "int".to_string(),
                    values: Vec::new(),
                    int_values: rh.var_indices.iter().map(|&v| v as i32).collect(),
                });
                if let Some(w) = &rh.eigenvalues {
                    builder.solution.suffixes.push(SolutionSuffix {
                        name: "_red_hessian_eigenvalues".to_string(),
                        target: "problem".to_string(),
                        kind: "real".to_string(),
                        values: w.clone(),
                        int_values: Vec::new(),
                    });
                }
                if let Some(v) = &rh.eigenvectors {
                    builder.solution.suffixes.push(SolutionSuffix {
                        name: "_red_hessian_eigenvectors".to_string(),
                        target: "problem".to_string(),
                        kind: "real".to_string(),
                        values: v.clone(),
                        int_values: Vec::new(),
                    });
                }
            }
        }

        let report = builder.finish();
        if let Err(e) = write_report_file(json_path, &report) {
            eprintln!(
                "pounce: failed to write JSON report to {}: {e}",
                json_path.display()
            );
        } else {
            eprintln!("pounce: wrote {}", json_path.display());
        }
    }

    // Emit the AMPL `.sol` file. Written unconditionally once a target
    // path is resolved — even on a failed solve — so AMPL's reader
    // always sees a `solve_result_num`, matching `pounce_sens` and
    // upstream AMPL solver behaviour. When the solve never converged
    // the capture is empty; fall back to zero blocks sized from the
    // pre-solve NLP dimensions so the file still round-trips.
    if let Some(sol_path) = &sol_path {
        let (n, m_out) = nlp_info_snapshot
            .as_ref()
            .map(|i| (i.n as usize, i.m as usize))
            .unwrap_or((0, 0));
        // `nlp_info_snapshot.m` is the reduced kept-row count when
        // presolve dropped rows; the zero-fallback block must be sized to
        // the original `.nl`'s `m` so a failed-solve `.sol` still aligns.
        let m = m_out
            + presolve_handle
                .as_ref()
                .map(|p| p.borrow().n_dropped_rows() as usize)
                .unwrap_or(0);
        let (x, lambda) = nominal_capture
            .borrow()
            .clone()
            .unwrap_or_else(|| (vec![0.0; n], vec![0.0; m]));
        // A presolve-certified infeasibility is reported as `201` rather than
        // the generic `200`. Both sit in AMPL's 200..299 "infeasible" band, so
        // every consumer that reads the band — Pyomo maps the whole range to
        // `TerminationCondition.infeasible` in both its readers — is unaffected,
        // while a caller reading `solve_result_num` directly can tell a *proof*
        // (bound propagation / interval arithmetic established the feasible
        // region is empty) from the numerical verdict `200` (converged to a
        // stationary point of the constraint violation, which on a nonconvex
        // problem does not preclude a feasible point elsewhere). Sub-coding
        // inside a band is the AMPL-native idiom — it is what Ipopt itself does
        // with 500/501/502 in the failure band.
        let (message, srn) = presolve_verdict(presolve_certified, status);
        let payload = nl_writer::SolutionFile {
            message: &message,
            x: &x,
            mult_g: &lambda,
            solve_result_num: srn,
            suffixes: &sol_suffixes,
        };
        match nl_writer::write_sol_file_with_options(sol_path, &payload, &nl_ampl_options) {
            Ok(_) => eprintln!("pounce: wrote {}", sol_path.display()),
            Err(e) => eprintln!("pounce: failed to write {}: {e}", sol_path.display()),
        }
    }

    // After the solve, drop a manifest + timing summary at the dump
    // root so consumers (and humans) can tell which run produced
    // which artifacts without reading the iter_NNN/ tree.
    if let Some(diag) = diagnostics_handle.as_ref() {
        write_diagnostics_manifest(diag, &problem_desc, status);
        write_diagnostics_timing(diag, &app);
    }

    nlp_exit_code(status, args.ampl)
}

/// Process exit code for the general NLP solve path.
///
/// A *successful* solve — `SolveSucceeded` **or** `SolvedToAcceptableLevel`
/// (the reduced-accuracy convergence Ipopt also treats as a success; see
/// `minimize()` parity, #119) — exits 0. Everything else exits 1, **except**
/// in AMPL solver mode.
///
/// In `-AMPL` mode the process exit code is not the status channel: AMPL and
/// Pyomo's ASL interface read the termination from the `.sol` file's
/// `solve_result_num`, and conventionally an AMPL solver exits 0 whenever it
/// ran and produced a `.sol` — limit reached, infeasible, even a failed solve.
/// A non-zero exit makes Pyomo raise `ApplicationError` and never parse the
/// `.sol`. Genuine startup failures (bad `.nl`, bad option) already returned
/// non-zero earlier, before the solve, so reaching here in `-AMPL` mode means a
/// `.sol` was written and carries the verdict. Mirrors [`convex_exit_code`].
fn nlp_exit_code(status: ApplicationReturnStatus, ampl: bool) -> ExitCode {
    if nlp_solve_succeeded(status) || ampl {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

/// Whether an NLP solve outcome counts as a "success" for the (non-AMPL) exit
/// code: `SolveSucceeded`, the reduced-accuracy `SolvedToAcceptableLevel`
/// (#119), or `FeasiblePointFound`.
///
/// The third member is not a widening of what counts as solved — it is the
/// same solve this process just wrote a solved-band `.sol` for.
/// `FeasiblePointFound` is emitted only for square problems
/// (`pounce_restoration`'s `square_feasible_point_found`, gated on
/// `is_square_problem`), where the objective is constant and a feasible
/// point is the solution, and `status_to_solve_result_num` writes Ipopt's
/// own AMPL code `2` for it. Leaving this set at two members would have
/// this binary exit 1 while the `.sol` beside it reads solved — a
/// disagreement between two channels of the same process, which is the
/// shape of the defect gh #815 was.
///
/// Three Python surfaces still exclude the status from their success sets:
/// `_minimize._NLP_SUCCESS_STATUS` (shared by `_curve_fit`),
/// `jax._path._OK_STATUS` and `torch._path._OK_STATUS`. They are a separate
/// contract — a scipy-style `success` flag on a library call that never
/// produces a `.sol` — and are tracked on their own rather than changed
/// here.
fn nlp_solve_succeeded(status: ApplicationReturnStatus) -> bool {
    matches!(
        status,
        ApplicationReturnStatus::SolveSucceeded
            | ApplicationReturnStatus::SolvedToAcceptableLevel
            | ApplicationReturnStatus::FeasiblePointFound
    )
}

/// Build a `SolverDebugger` for the requested mode/flags, wired to the
/// shared restart cell. Used for the first install and each re-solve.
fn build_debugger(
    mode: pounce_cli::cli::DebugMode,
    on_error: bool,
    on_interrupt: bool,
    script: Option<&std::path::Path>,
    reg: Option<Rc<pounce_common::reg_options::RegisteredOptions>>,
    cell: pounce_cli::debug_repl::RestartCell,
) -> pounce_cli::debug_repl::SolverDebugger {
    use pounce_cli::debug_repl::SolverDebugger;
    let dbg = if on_error {
        SolverDebugger::on_error(mode, reg)
    } else if on_interrupt {
        SolverDebugger::on_interrupt(mode, reg)
    } else {
        SolverDebugger::new(mode, reg)
    }
    .with_restart(cell);
    match script {
        Some(p) => dbg.with_script(p.to_string_lossy().into_owned()),
        None => dbg,
    }
}

/// Should an LP whose convex solve came back without a certificate be handed
/// to the general NLP interior-point path instead (gh #535)?
///
/// The NETLIB `gen`/`gen1` models are the case this exists for: `auto` routes
/// them to the convex IPM, which exhausts its 200-iteration budget in 191 s and
/// exits `OptimalInaccurate` with a primal residual of 1.4e-7 against
/// `tol = 1e-8`, while the general NLP filter-IPM — the same binary, the
/// default for every other class — solves the same model in 19 iterations and
/// 1.0 s to a strict certificate. The models are highly degenerate and
/// rank-deficient, strict complementarity fails, and a pure IPM cannot certify
/// the vertex (gh #133); crossover was built to close that gap and does not.
/// So the routing is the cheap lever: an LP is also a valid NLP, and the NLP
/// path is already in the binary.
///
/// The three gates, all necessary:
///
/// * **`allow_nlp_fallback`** — set by the caller only under `auto` (the class
///   was our inference, not the user's instruction), with no interactive
///   debugger attached, and only when the user did **not** set `max_iter`. A
///   user-set budget is a budget: `IterationLimit` is then the answer to the
///   question that was asked, and `max_iter=0` in particular must stop without
///   a solve (pounce#186), not launch a second one. An explicitly tightened
///   `tol` is deliberately *not* a suppressor — that is an accuracy request,
///   and trying the engine that can meet it is exactly the right response.
/// * **`ProblemClass::Lp` or `ProblemClass::ConvexQp`** — gh #535 gated this
///   on `Lp`; a convex QP that fails to certify is the same situation (see
///   the comment in the body: `scaled_feasible_a`).
/// * **the status** — the three that mean "no certificate": a reduced-accuracy
///   exit, an exhausted budget, and a numerical failure. `Optimal` needs no
///   help, and `PrimalInfeasible` / `DualInfeasible` are verdicts the convex
///   solver *verified*, which a second solve must not be allowed to overwrite.
///   `NumericalFailure` was excluded until gh #724 on the grounds that it is
///   the post-solve verification refusing a point and no LP in the corpus
///   reached it. Both halves of that are the wrong test. It is the *strongest*
///   of the three "did not certify" signals — the point on offer missed even
///   the acceptable band — and it is the one status `run_convex_socp` reroutes
///   on for the conic path, so omitting it here made the LP and SOCP paths
///   disagree about what an unverified convex result means. An LP that reached
///   it was reported `InternalError` on a model the NLP path in the same
///   binary solves (gh #724 reproduces this on `lp_afiro` with `qp_tau=0.99`).
///   `TimeLimit` still does not reroute: it is a spent budget rather than a
///   stall, and rerouting it would answer "stop after `max_wall_time`" with a
///   second solve.
///
/// The decision is taken *before* any status line, `.sol` or JSON report is
/// emitted, so the run still prints one verdict. Which answer that verdict
/// carries is decided afterwards by [`convex_candidate_wins`] (gh #1183): both
/// answers are measured on one relative-KKT ruler and the more accurate one is
/// reported, with the loser recorded in the report's `convex_fallback` block.
/// `run_convex_socp` reroutes on `NumericalFailure` alone and does no such
/// arbitration. The gates above are what bound the downside: this only ever
/// runs on a model that already failed to certify under a default budget.
fn lp_declines_to_nlp(
    class: pounce_cli::dispatch::ProblemClass,
    status: pounce_convex::QpStatus,
    allow_nlp_fallback: bool,
) -> bool {
    use pounce_convex::QpStatus;
    allow_nlp_fallback
        // gh #535 gated this on `Lp`. A convex QP that fails to certify is
        // the same situation and has the same answer -- it is also a valid
        // NLP, and the general path routinely certifies the badly-scaled and
        // degenerate models the interior path stalls on. `scaled_feasible_a`
        // is the case: 20 orders of Jacobian spread, and the convex arm needs
        // 3596 iterations where the NLP arm takes 22. The convex arm already
        // says so itself -- it emits the gh #293 scaling warning on that model
        // before returning IterationLimit -- so declining is a verdict it has
        // already reasoned its way to.
        && matches!(
            class,
            pounce_cli::dispatch::ProblemClass::Lp
                | pounce_cli::dispatch::ProblemClass::ConvexQp
        )
        && matches!(
            status,
            QpStatus::OptimalInaccurate | QpStatus::IterationLimit | QpStatus::NumericalFailure
        )
}

/// Has the convex attempt spent the whole `max_wall_time` it was handed?
/// (gh#1182)
///
/// `limit` is the convex driver's `time_limit` — `Some` only when the user set
/// `max_wall_time` — and `elapsed` is measured from the same instant the
/// driver charges its sub-budgets against (`convex_opts_with_remaining`).
///
/// When it is spent, the LP→NLP fallback (gh #535) and the conic path's
/// `NumericalFailure` reroute both stand down. The NLP arm would be handed the
/// `charge_wall_budget` floor — measured on MIPLIB `rmatr200-p5` at
/// `max_wall_time=30`: the convex arm returned after 42.75 s with a KKT error
/// of `6.42e-10` against `tol = 1e-8`, the NLP arm stopped at iteration 0 with
/// `Maximum_WallTime_Exceeded`, and the report carried no `x` and no `λ`. The
/// reroute's whole premise is that a second engine gets a chance to certify;
/// with no time left it cannot, so the only effect of firing is to throw away
/// the convex iterate. Report that iterate instead, under the time-limit status
/// [`timed_out_unless_verdict`] assigns.
///
/// Spent means *spent*, not "nearly spent": a convex solve that stalls with
/// budget to spare (NETLIB `gen`/`gen1`, the population gh #535 exists for)
/// still reroutes, and the NLP arm gets whatever is left.
fn convex_budget_spent(limit: Option<std::time::Duration>, elapsed: std::time::Duration) -> bool {
    limit.is_some_and(|limit| elapsed >= limit)
}

/// What the LP / convex-QP driver does with a finished convex solve (gh#1182).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConvexNext {
    /// Hand the model to the NLP arm (gh #535); the convex result is not
    /// reported.
    Reroute,
    /// Report the convex result under this status.
    Report(pounce_convex::QpStatus),
}

/// `qp_status_to_ars`, except that a `NumericalFailure` caused by a FERAL
/// budget refusal (`POUNCE_FERAL_MAX_FACTOR_BYTES`, gh#1249) reports Ipopt's
/// `Insufficient_Memory`: the solve stopped because the factorization was
/// predicted not to fit, not because the linear algebra broke down.
fn convex_ars(status: pounce_convex::QpStatus) -> ApplicationReturnStatus {
    if status == pounce_convex::QpStatus::NumericalFailure
        && pounce_feral::budget_refusal().is_some()
    {
        ApplicationReturnStatus::InsufficientMemory
    } else {
        qp_status_to_ars(status)
    }
}

/// Whether a latched FERAL budget refusal (gh#1249) holds back the convex
/// path's reroute to the NLP arm. Prints why when it does.
fn budget_refusal_stops_reroute() -> bool {
    let Some(r) = pounce_feral::budget_refusal() else {
        return false;
    };
    eprintln!(
        "pounce: note: the factorization was refused before it started: FERAL \
         predicted a peak of {} against POUNCE_FERAL_MAX_FACTOR_BYTES = {} \
         (gh#1249). Not re-solving on the NLP path, whose KKT is larger. Try \
         another POUNCE_FERAL_ORDERING (POUNCE_FERAL_REPORT_SYMBOLIC=1 prints \
         each ordering's prediction), or raise the budget.",
        pounce_feral::preanalysis::human_bytes(r.peak_bytes),
        pounce_feral::preanalysis::human_bytes(r.budget.min(usize::MAX as u64) as usize),
    );
    true
}

/// The convex driver's whole post-solve decision, as one pure function, so
/// every branch of it is unit-testable without having to land a real solve on
/// a deadline (gh#1182 review).
///
/// * Budget left: [`lp_declines_to_nlp`] decides, and a solve it keeps reports
///   its own status.
/// * Budget spent: never reroute — the NLP arm would get no time — and report
///   the status [`timed_out_unless_verdict`] assigns. The issue's own case is
///   the first row of the second group: an `OptimalInaccurate` returned past
///   the deadline used to reroute and now reports.
///
/// `limit` is the driver's `time_limit` and `elapsed` is measured from the
/// instant that limit is charged against; see [`convex_budget_spent`].
fn convex_qp_next_step(
    class: pounce_cli::dispatch::ProblemClass,
    status: pounce_convex::QpStatus,
    allow_nlp_fallback: bool,
    limit: Option<std::time::Duration>,
    elapsed: std::time::Duration,
) -> ConvexNext {
    if convex_budget_spent(limit, elapsed) {
        ConvexNext::Report(timed_out_unless_verdict(status))
    } else if lp_declines_to_nlp(class, status, allow_nlp_fallback) {
        ConvexNext::Reroute
    } else {
        ConvexNext::Report(status)
    }
}

/// Does a convex answer the LP / convex-QP → NLP fallback (gh #535) would
/// otherwise hand over already meet `tol` on the measure the fallback compares
/// the two answers by (gh #1183)? `relative_kkt_error` is
/// `RelativeKktResiduals::max` of the convex point on the declared model, read
/// against its own scale -- never smaller than its reading against the shared
/// scale the comparison uses, so a point that passes here would pass there.
///
/// When it does, the re-solve cannot buy a more useful answer: the fallback
/// reports whichever point is more accurate, and this one is already within
/// `tol`. It can only cost time -- 270 s on Maros-Meszaros BOYD2, where it
/// ended `Maximum_WallTime_Exceeded` and the convex answer reported anyway.
///
/// Only `OptimalInaccurate` qualifies, the convex arm's own reduced-accuracy
/// *success*. `IterationLimit` and `NumericalFailure` are failures: the
/// fallback exists to replace them with an NLP success, and `NumericalFailure`
/// is the convex arm refusing its own point.
///
/// And only with `abs_kkt_error` -- the stopping rule's
/// `kkt_residuals_above_floor` -- inside the convex arm's own reduced-accuracy
/// band, `1e3·tol` (`hsde`'s `near_opt`). A relative reading is read against
/// the point's own scale, which grows with its multipliers, so on its own it
/// could be bought by duals that drifted (the gh #1184 review's concern);
/// `OptimalInaccurate` alone does not bound the absolute error, since
/// `demote_optimum_above_tol` relabels a relative-arm stop at any error.
/// A non-finite error never qualifies.
///
/// And never when `sigma_demoted`: the `OptimalInaccurate` is the `σ`
/// cascade's (gh #880; the gh #414 cost-normalization path,
/// `normalized_optimum_is_genuine` / `hsde_cost_scale`), which declined to
/// certify a point on its *forward* error. The KKT residuals this rule reads
/// cannot see that; `issue880_sigma_uncertified` passes both of them at
/// `1.6e-15` relative and `0` absolute. Such an answer keeps the fallback,
/// where the NLP arm certifies it (`Solve_Succeeded` at `1.5e-16`).
///
/// What this gives up: on a model where the convex arm ends
/// `OptimalInaccurate` in tol for any other reason and the NLP arm would
/// have *certified* it, the answer reports `Solved_To_Acceptable_Level` from
/// the convex arm rather than `Solve_Succeeded` from the NLP arm.
fn convex_answer_meets_tol(
    status: pounce_convex::QpStatus,
    sigma_demoted: bool,
    relative_kkt_error: f64,
    abs_kkt_error: f64,
    tol: f64,
) -> bool {
    status == pounce_convex::QpStatus::OptimalInaccurate
        && !sigma_demoted
        && relative_kkt_error <= tol
        && abs_kkt_error <= CONVEX_REDUCED_ACCURACY_BAND * tol
}

/// The log line of a [`pounce_convex::recheck_presolved`] that solved again.
const RESOLVED_IN_OWN_UNITS: &str = "Presolve: the postsolved answer failed the check in the \
     model's own units; re-solved without presolve";

/// The convex arm's reduced-accuracy band, in units of `tol`: the `near_opt`
/// threshold of `pounce_convex`'s HSDE drivers (`res < 1e3 * opts.tol`).
const CONVEX_REDUCED_ACCURACY_BAND: f64 = 1e3;

/// The CLI-side twin of `pounce_convex`'s `mark_timed_out` (gh#1182): relabel
/// a status that concluded nothing (`IterationLimit`, `NumericalFailure`) as
/// `TimeLimit` once the budget is spent, and leave a verdict (`Optimal`,
/// `OptimalInaccurate`, the two certificates) standing.
///
/// The solver already applies that rule to a deadline it sees cross. This one
/// covers the time charged *after* the solver returned — the presolve
/// postsolve lift and the driver's own verdict work — which the solver's
/// deadline scope never sees.
fn timed_out_unless_verdict(status: pounce_convex::QpStatus) -> pounce_convex::QpStatus {
    use pounce_convex::QpStatus;
    match status {
        QpStatus::IterationLimit | QpStatus::NumericalFailure => QpStatus::TimeLimit,
        other => other,
    }
}

/// Did the user set `max_iter` explicitly? A user-set iteration budget
/// suppresses the gh #535 LP→NLP fallback — see [`lp_declines_to_nlp`].
fn max_iter_explicitly_set(app: &IpoptApplication) -> bool {
    matches!(
        app.options().get_integer_value("max_iter", ""),
        Ok((_, true))
    )
}

/// The NLP arm's last console lines: the maximize note (the objective in the
/// model's declared sense) and the machine-readable `Status:` line. Gated on
/// `print_level >= 1` and never under `--json-debug`; see the call site for why
/// each exists. Factored out so a pending gh #1183 convex candidate can hold
/// them back until the NLP answer is known to be the one that reports.
fn print_nlp_trailer(
    app: &IpoptApplication,
    json_dbg: bool,
    nl_dual_sign: f64,
    final_objective: f64,
    status: ApplicationReturnStatus,
) {
    if json_dbg
        || !app
            .options()
            .get_integer_value("print_level", "")
            .map(|(v, _found)| v >= 1)
            .unwrap_or(true)
    {
        return;
    }
    if nl_dual_sign < 0.0 {
        println!();
        println!(
            "Objective in the model's declared sense (maximize): {}",
            pounce_solve_report::console::fmt_ipopt(final_objective),
        );
        println!("  (the table above is the internal minimization's value, as Ipopt reports it;");
        println!("   the .sol duals and the JSON report use the declared sense)");
    }
    println!("Status: {}", status.upstream_name());
}

/// Map a convex-solver status onto the AMPL `.sol` terminal line: the message,
/// whether the solve is treated as a success (drives the exit code), and the
/// `solve_result_num`. AMPL convention: 0 solved, 100–199 solved with a
/// warning, 200–299 infeasible, 300–399 unbounded, 400–499 limit, 500–599
/// failure. Shared by the QP/LP and SOCP report paths so the two cannot drift.
///
/// `OptimalInaccurate` reports `1` — Ipopt's code for the same
/// reduced-accuracy convergence, and the same code the NLP path's
/// `SolvedToAcceptableLevel` reports (`status_to_solve_result_num`), which
/// this status maps onto in `qp_status_to_ars`. One status, one code: a model
/// must not change its `.sol` verdict band depending on which engine took it.
fn convex_status_report(s: pounce_convex::QpStatus) -> (&'static str, bool, i32) {
    use pounce_convex::QpStatus;
    match s {
        QpStatus::Optimal => ("Optimal Solution Found.", true, 0),
        QpStatus::OptimalInaccurate => ("Solved to acceptable level (reduced accuracy).", true, 1),
        QpStatus::PrimalInfeasible => ("Problem is primal infeasible.", false, 200),
        QpStatus::DualInfeasible => ("Problem is unbounded (dual infeasible).", false, 300),
        QpStatus::IterationLimit => ("Maximum iterations exceeded.", false, 400),
        // 402, Ipopt's `WALLTIME_EXCEEDED`: `qp_status_to_ars` reports this as
        // `MaximumWallTimeExceeded`, and the `.sol` code must agree with the
        // JSON report's (gh #1337).
        QpStatus::TimeLimit => ("Maximum wallclock time exceeded.", false, 402),
        // Deliberately not "failure in KKT factorization": both convex engines
        // reach this status by failing the *post-solve* verification — the
        // returned point's true KKT error exceeded the acceptable band — which
        // a factorization breakdown is only one cause of. On the active-set
        // engine it is also where an uncertified infeasibility claim lands.
        // 502, Ipopt's `ERROR_IN_STEP_COMPUTATION` code, for the same reason:
        // `qp_status_to_ars` reports `ErrorInStepComputation` (gh #1337).
        QpStatus::NumericalFailure => ("Numerical failure (no verified KKT point).", false, 502),
    }
}

/// The `bound_relax_factor` widening the convex path applies — **none by
/// default**. Setting the option explicitly still buys Ipopt's behaviour.
///
/// gh #744/#745 made this arm widen bounds like the NLP arm, so one binary
/// would not solve two models depending on `solver_selection`. The goal was
/// right and the direction was backwards: it converged the arms on the NLP
/// arm's *internal perturbation* rather than on the model the user declared.
///
/// A widening of `δ` moves the optimum by `δ` times the bound's multiplier,
/// and nothing bounds that product. On `LISWET1` — every one of 10 000
/// monotonicity rows active, multipliers summing to `1.6e9` — a `1e-8`
/// widening buys `9.0` of objective:
///
/// | | objective |
/// |---|---|
/// | widened (gh #744 default) | `27.1220506` |
/// | as declared (this default) | **`36.1224021`** |
/// | HiGHS, independently | **`36.1224020850`** |
/// | Maros–Mészáros DOC 97/6 ground truth | **`36.1224`** |
///
/// The error is also **one-signed** — widening only ever enlarges the
/// feasible set — so it is a systematic optimistic bias, not noise, and it
/// does not close as `tol` tightens because it is a change to the model
/// rather than a convergence slop.
///
/// `benchmarks/qp_four_way.md`, generated before gh #744, is the record: it
/// scores every engine against DOC 97/6 and put the unrelaxed convex arm at
/// **137/138 correct, 0 solved-but-wrong**, listing `LISWET1(re=2.5e-01)`
/// among Ipopt-MA57's wrong objectives. gh #744 moved this arm into that
/// column. Measured against HiGHS over the 91-instance netlib LP corpus,
/// going back to the declared model takes the median objective error from
/// `1.2e-08` to `3.8e-11` and instances within `1e-8` from 37 to 84.
///
/// The NLP arm keeps its widening and must: it is a feasible-iterate
/// log-barrier that needs `x` strictly inside its bounds, and matching Ipopt
/// is that arm's contract. Disabling it there is not a near miss but a
/// failure — the fixture sweep at `bound_relax_factor=0` turns
/// `square_flowsheet_resto` into `InfeasibleProblemDetected` and takes
/// `cresc4` from 105 iterations to 3000. This arm needs none of it: the IPM
/// is infeasible-start, strict interiority lives in the `(s, z)` slack/dual
/// pair that `init_iterate`/`recenter_warm` place, not in the geometry of the
/// declared box — which is why fixed variables (`lb == ub`, zero width) have
/// always shipped through here un-widened without incident.
///
/// So the arms now differ on constraint-degenerate models, by construction
/// and on purpose. That difference is reported rather than hidden:
/// `final_declared_constr_viol` measures the returned point against the model
/// as declared on either arm.
fn convex_bound_relax(app: &IpoptApplication) -> pounce_cli::qp_extract::BoundRelax {
    let opt = app.options();
    let set_value = |name: &str| {
        opt.get_numeric_value(name, "")
            .ok()
            .and_then(|(v, set)| set.then_some(v))
    };
    match set_value("bound_relax_factor") {
        // Unset: solve the model as declared.
        None => pounce_cli::qp_extract::BoundRelax::NONE,
        // Set: the caller asked for the widening by name, so give them
        // exactly the NLP arm's model -- `constr_viol_tol` caps it there too.
        Some(factor) => pounce_cli::qp_extract::BoundRelax {
            factor,
            cap: set_value("constr_viol_tol").unwrap_or(1e-4),
        },
    }
}

/// The console-contract knobs the convex drivers need from the options list.
///
/// Resolved once at the dispatch site because neither driver carries the
/// [`IpoptApplication`] the options live on, and both must answer the same
/// questions: may they print the end-of-run verdict, and were they asked for
/// timing statistics (gh #767).
#[derive(Debug, Clone, Copy, Default)]
struct ConvexConsole {
    /// `print_level >= 1` — gates the `EXIT:` / `POUNCE:` / `Status:` block,
    /// exactly as `Application::emit_end_summary` gates the NLP path's. At
    /// print_level 0 the console is silent by request.
    verdict: bool,
    /// `--json-debug`: stdout is a pure protocol channel there, so the
    /// machine-readable `Status:` line stays off it — the same carve-out the
    /// NLP path makes.
    json_debug: bool,
    /// `timing_statistics` or `print_timing_statistics` (which implies it) —
    /// run the detailed per-phase timers.
    collect_timing: bool,
    /// `print_timing_statistics` — emit the timing block after the verdict.
    print_timing: bool,
    /// `qp_certificate` (gh#1181).
    certificate: CertificateMode,
    /// `feral_static_pivoting`, when set explicitly: it then decides the IPM
    /// backend's pivoting outright (`FeralSolverInterface::for_convex_ipm_with`).
    /// Unset, the `POUNCE_FERAL_STATIC_PIVOTING` environment variable and
    /// then the convex rule decide, as before.
    static_pivoting: Option<bool>,
    /// `feral_num_threads`, when set explicitly (gh#965).
    num_threads: Option<usize>,
    /// `honor_original_bounds`: report `x` projected back into the declared
    /// variable bounds (`qp_extract::project_into_box`).
    honor_original_bounds: bool,
}

/// What `qp_certificate` asks for on an infeasible or unbounded verdict.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum CertificateMode {
    /// Report it, re-solving the unreduced model when no ray checks.
    #[default]
    Resolve,
    /// Report and check the verdict's own ray only.
    Check,
    /// Report none.
    Off,
}

/// Read [`ConvexConsole`] off the application's options list.
///
/// gh #767: `print_timing_statistics` was registered, accepted, and reported
/// `(used)` by `print_user_options` on this path while emitting nothing —
/// so a tool attributing solve cost by phase read 0% for every phase of a
/// convex-routed instance, which is indistinguishable from "already fast".
fn convex_console(app: &IpoptApplication, json_dbg: bool) -> ConvexConsole {
    let opt = app.options();
    let yes = |name: &str| {
        opt.get_bool_value(name, "")
            .ok()
            .and_then(|(v, found)| found.then_some(v))
            .unwrap_or(false)
    };
    let print_timing = yes("print_timing_statistics");
    ConvexConsole {
        verdict: opt
            .get_integer_value("print_level", "")
            .map(|(v, _found)| v >= 1)
            .unwrap_or(true),
        json_debug: json_dbg,
        // `print_timing_statistics=yes` implies `timing_statistics=yes` per
        // its own option help, so either one arms the detailed timers.
        collect_timing: print_timing || yes("timing_statistics"),
        print_timing,
        certificate: match opt
            .get_string_value("qp_certificate", "")
            .map(|(v, _)| v)
            .as_deref()
        {
            Ok("no") => CertificateMode::Off,
            Ok("check") => CertificateMode::Check,
            _ => CertificateMode::Resolve,
        },
        static_pivoting: opt
            .get_bool_value("feral_static_pivoting", "")
            .ok()
            .and_then(|(v, found)| found.then_some(v)),
        num_threads: pounce_algorithm::application::feral_num_threads_option(opt),
        honor_original_bounds: yes("honor_original_bounds"),
    }
}

impl ConvexConsole {
    /// The point this run reports for `sol`, when `honor_original_bounds`
    /// makes it another one. `lb` / `ub` are the declared variable bounds.
    fn honored(
        self,
        sol: &pounce_convex::QpSolution,
        qp: &pounce_convex::QpProblem,
        lb: &[f64],
        ub: &[f64],
    ) -> Option<pounce_convex::QpSolution> {
        self.honor_original_bounds
            .then(|| pounce_cli::qp_extract::project_into_box(sol, qp, lb, ub))
            .flatten()
    }
}

/// Emit the convex path's end-of-run verdict: the `EXIT:` banner block and
/// the machine-readable `Status:` line, under the same gates the NLP path
/// applies to its own (see [`ConvexConsole`]). Shared by both convex drivers
/// so the two cannot drift.
fn print_convex_verdict(
    console: ConvexConsole,
    status: pounce_convex::QpStatus,
    timing: &pounce_common::timing::ConvexTimingStatistics,
) {
    if !console.verdict {
        return;
    }
    if console.print_timing {
        print!("{}", timing.report());
    }
    // One status vocabulary across both engines: the convex verdict mapped
    // onto the NLP-side enumerator, which is what `status_message` phrases
    // and what `upstream_name` spells the way CUTEst tables and the
    // reference JSONs do.
    let ars = convex_ars(status);
    // The same quantity the NLP path prints on this line: the driver's own
    // `OverallAlgorithm` total, not the solve-only figure the one-line result
    // above already carries.
    print::print_convex_end(ars, timing.overall_alg.total_wallclock_time());
    if !console.json_debug {
        println!("Status: {}", ars.upstream_name());
    }
}

fn convex_opts_with_remaining(
    mut opts: pounce_convex::QpOptions,
    started: std::time::Instant,
) -> pounce_convex::QpOptions {
    if let Some(limit) = opts.time_limit {
        opts.time_limit = Some(limit.saturating_sub(started.elapsed()));
    }
    opts
}

/// Charge `spent` against `max_wall_time`, so a solve that gets handed from one
/// engine to another spends **one** budget rather than one per engine.
///
/// The convex driver already deducts its own extraction and presolve from the
/// budget it passes down (`convex_opts_with_remaining`). The gap this closes is
/// one level up: when a convex attempt declines the problem (gh #535's LP→NLP
/// reroute, or the conic path's `socp_nlp_fallback`) the NLP solve that takes
/// over builds its `Deadline` from the *option value*, which still names the
/// whole budget. A run that spent 55 of its 60 seconds convex-side would then be
/// granted 60 more, and `max_wall_time` would buy nearly twice the wall clock it
/// promises.
///
/// Applies only when the user actually set the option. Unset it is `1e6` — the
/// effectively-unbounded default — and rewriting that as `1e6 - 3.2` states
/// nothing the default did not, while making the option read as explicitly
/// chosen to everything downstream that tests the `explicitly_set` flag.
///
/// A budget that is entirely gone floors at [`WALL_BUDGET_FLOOR`] rather than
/// zero: the option is registered with a *strict* lower bound of 0, so `0.0` is
/// rejected as invalid and the write would silently do nothing — leaving the
/// full budget in place, which is the failure this exists to prevent. The floor
/// is small enough that the NLP path's first deadline check trips on it.
fn charge_wall_budget(
    opts: &mut pounce_common::options_list::OptionsList,
    spent: std::time::Duration,
) {
    /// Smallest budget that can be *stored* — see [`charge_wall_budget`].
    const WALL_BUDGET_FLOOR: f64 = 1e-9;

    if let Ok((limit, true)) = opts.get_numeric_value("max_wall_time", "") {
        let left = (limit - spent.as_secs_f64()).max(WALL_BUDGET_FLOOR);
        let _ = opts.set_numeric_value("max_wall_time", left, true, false);
    }
}

/// A convex LP / QP candidate the gh #535 fallback declined, kept so the
/// caller can weigh it against the NLP arm's answer (gh #1183).
///
/// Before gh #1183 the decline threw the candidate away and the NLP answer
/// was reported whatever it was. On NETLIB WOOD1P / WOODW and MIPLIB leo2 the
/// discarded convex point was the more accurate of the two (`9.1e-8` against
/// the NLP arm's `1.2e-6` on WOOD1P, measured independently on the MPS data),
/// and took a fifth of the iterations — pounce held a verifiable answer and
/// swapped it for one that failed verification. So the decline now keeps
/// everything [`run_convex_qp`] needs to report the candidate later as if it
/// had never declined it: the postsolved point, the extracted model and row
/// map (for measuring the NLP point on the same ruler), and the parts of the
/// console record the decline held back.
struct DeclinedQp {
    sol: pounce_convex::QpSolution,
    /// The extracted model **as declared** — without the `bound_relax_factor`
    /// widening the convex solve was handed. Both candidates are measured on
    /// it: it is the caller's model, it is the one the NLP fallback solves
    /// (it pins `bound_relax_factor=0` when unset), and it is what an
    /// independent verifier checks against. Same rows and columns as the
    /// solved model, so `con_map` indexes it too.
    declared: pounce_convex::QpProblem,
    con_map: Vec<pounce_cli::qp_extract::ConRowMap>,
    presolve_log: Vec<String>,
    elapsed: f64,
    timing: Rc<pounce_common::timing::ConvexTimingStatistics>,
    crossover: Option<pounce_convex::crossover::CrossoverReport>,
    second_order_refused: bool,
    /// The verdict that `sol` replaced; see the certificate step.
    replaced_verdict: Option<pounce_convex::QpStatus>,
    /// Filled in by the caller before a replay, for the JSON report.
    arbitration: Option<pounce_cli::solve_report::ConvexFallbackInfo>,
}

/// Everything the caller needs to call [`run_convex_qp`] again in replay
/// mode once the NLP arm has answered (gh #1183): the declined candidate and
/// the arguments of the first call that the replay must repeat.
///
/// **Memory.** This is alive for the whole NLP solve, so it holds only what
/// the comparison needs: the declared QP, its row map and the convex point
/// (in `declined`). The parsed `NlProblem` is not copied here — it carries
/// the expression trees and is the largest of the three — and a convex win's
/// replay borrows it from the `NlTnlp` the NLP arm solves, which owns it
/// anyway (gh#1255). The QP the convex solve was handed (with the `bound_relax_factor`
/// widening) is dropped at the decline. What remains is roughly one copy of
/// the LP's matrix next to the NLP arm's own model.
struct ConvexChallenger {
    declined: Box<DeclinedQp>,
    /// The `.nl`'s objective sense, the one thing the comparison reads from
    /// the parsed problem (`qp_extract::qp_point_from_nl`).
    minimize: bool,
    /// When the NLP arm took over, for its wall time in the report.
    nlp_started: std::time::Instant,
    class: pounce_cli::dispatch::ProblemClass,
    presolve: bool,
    convex_opts: pounce_convex::QpOptions,
    bound_relax: pounce_cli::qp_extract::BoundRelax,
    use_active_set: bool,
    engine_overrides: pounce_convex::ActiveSetOverrides,
    console: ConvexConsole,
    serve_sens: bool,
    sens_may_decline: bool,
}

impl ConvexChallenger {
    fn engine(&self) -> &'static str {
        if self.use_active_set {
            "qp-active-set"
        } else {
            "cvx-qp"
        }
    }
}

/// gh #1183: which of the two candidates of an LP / convex-QP → NLP fallback
/// to report. Both errors are `RelativeKktResiduals::max` on the declared
/// model; `nlp_kkt_error` is `None` when the NLP arm produced no point that
/// maps onto it.
///
/// The convex candidate wins only when it is *strictly* more accurate: a tie,
/// or a convex error that is not a finite number, keeps the gh #535 behaviour
/// of reporting the NLP answer. A missing NLP point loses to any finite convex
/// error — there is nothing to report in its place.
///
/// One guard on top of accuracy: a convex candidate whose own status is a
/// failure (`IterationLimit`, `NumericalFailure`) never displaces an NLP
/// answer the CLI counts as a success. The swap would turn a successful exit
/// into a failed one — the `.sol`'s `solve_result_num` and the exit code a
/// caller gates on — to buy accuracy the NLP answer already certified to its
/// own criteria. Every case gh #1183 measured has the convex candidate at
/// `OptimalInaccurate`, which competes on accuracy alone.
///
/// And a convex `NumericalFailure` never wins at all. That status *is* the
/// convex arm's post-solve verification refusing its own point, so ranking
/// the point as the better answer would overrule the check that rejected it —
/// and report an error-shaped status (`Error_In_Step_Computation`, `.sol`
/// code 500) on a model the NLP arm solved, the gh#724 / gh#986 complaint.
/// Measured on `lp_afiro` at `tol=1e-20 qp_tau=0.99`: the refused point reads
/// `5.7e-17` against the NLP arm's `5.5e-13`, and the NLP answer reports.
fn convex_candidate_wins(
    convex_kkt_error: f64,
    convex_status: pounce_convex::QpStatus,
    nlp_kkt_error: Option<f64>,
    nlp_succeeded: bool,
) -> bool {
    let convex_succeeded = convex_status_report(convex_status).1;
    if !convex_kkt_error.is_finite()
        || convex_status == pounce_convex::QpStatus::NumericalFailure
        || (nlp_succeeded && !convex_succeeded)
    {
        return false;
    }
    match nlp_kkt_error {
        Some(e) if !e.is_nan() => convex_kkt_error < e,
        _ => true,
    }
}

/// gh#1351: does the NLP arm's `Diverging_Iterates` carry a proof?
///
/// The gh #1183 fallback ranks its two candidates by relative KKT error, and
/// a diverged NLP point reads `1` on that ruler whatever the model, so an
/// unbounded QP the convex arm misreported as `OptimalInaccurate` kept the
/// wrong answer and dropped the right one. The NLP point's direction is
/// checked as a recession ray of the declared model, with the same
/// certificate every `DualInfeasible` frontend reports
/// ([`pounce_convex::certificate`]); only a verified one counts. A divergence
/// on a bounded model (a soft mode the NLP arm ran off along, say) fails the
/// curvature or descent test and leaves the comparison as it was.
fn nlp_unboundedness_certified(
    status: ApplicationReturnStatus,
    declared: &pounce_convex::QpProblem,
    nlp_point: Option<&pounce_convex::QpSolution>,
) -> bool {
    if status != ApplicationReturnStatus::DivergingIterates {
        return false;
    }
    let Some(point) = nlp_point else {
        return false;
    };
    let ray = pounce_convex::QpSolution {
        status: pounce_convex::QpStatus::DualInfeasible,
        ..point.clone()
    };
    matches!(
        pounce_convex::certificate(declared, &[], &ray),
        Some(pounce_convex::Certificate::DualInfeasible(c)) if c.verified
    )
}

/// The `Presolve:` line for a model with a free improving column (gh#1410).
/// The verdict can arrive with no iteration behind it, so this line is the
/// record of *why* (gh #523, gh #892).
fn unbounded_check_line(check: &pounce_convex::presolve::UnboundedCheck) -> String {
    match (&check.infeasible, check.sol.status) {
        (Some(why), _) => format!("Presolve: proved primal infeasible — {why}"),
        (None, pounce_convex::QpStatus::TimeLimit) => {
            "Presolve: found a free column with a nonzero objective coefficient, but \
             max_wall_time ran out before the rows were shown feasible"
                .to_string()
        }
        (None, _) => "Presolve: proved unbounded below — a free column with a \
                      nonzero objective coefficient"
            .to_string(),
    }
}

/// Solve a classified LP / convex-QP `.nl` problem through the
/// specialized `pounce-convex` interior-point method, write a `.sol`,
/// and return the process exit code. This is the LP/QP dispatch target
/// (see `dev-notes/lp-qp-routing.md`).
///
/// Writes the primal solution `x` and the constraint duals recovered
/// from the QP multipliers (`pounce_cli::qp_extract::recover_duals`).
/// The objective is reported in the user's original sense, including the
/// `.nl`'s constant term, which the standard-form QP drops.
///
/// Returns `None` when the LP→NLP fallback fires (gh #535): the problem is an
/// LP, the caller allowed the fallback, and the convex solve finished without a
/// certificate, so the caller falls through to the general NLP interior-point
/// path. No status line, `.sol` or JSON report has been emitted in that case —
/// the decision is taken above all three, so a rerouted solve produces exactly
/// one verdict. (A `Presolve:` reduction line may already have been printed;
/// it reports what presolve did, not what the solve concluded.) See
/// [`lp_declines_to_nlp`] for the gating.
fn run_convex_qp(
    prob: &nl_reader::NlProblem,
    class: pounce_cli::dispatch::ProblemClass,
    sol_path: Option<&std::path::Path>,
    presolve_on: bool,
    json_cfg: Option<(&std::path::Path, ReportDetail, InputDescriptor)>,
    debug_hook: Option<&Rc<RefCell<pounce_cli::debug_repl::SolverDebugger>>>,
    ampl: bool,
    convex_opts: pounce_convex::QpOptions,
    // gh #744/#745: the `bound_relax_factor` widening applied to the extracted
    // model, so this path solves what the NLP path solves.
    bound_relax: pounce_cli::qp_extract::BoundRelax,
    // Use the `pounce-qp` parametric active-set engine instead of the IPM
    // (`solver_selection=qp-active-set`). Everything else about this driver —
    // extraction, presolve, postsolve, reporting, `.sol` writing — is shared.
    use_active_set: bool,
    // Inner-engine overrides from the `sqp_qp_*` family; empty for the IPM.
    engine_overrides: pounce_convex::ActiveSetOverrides,
    // gh #535: may an uncertified LP solve be handed back to the NLP path?
    allow_nlp_fallback: bool,
    // Verdict / timing-statistics switches read off the options list.
    console: ConvexConsole,
    // The `.nl`'s suffixes, when this run is to serve a parametric sensitivity
    // step here rather than reroute it. `None` for every other run.
    sens_suffixes: Option<&nl_reader::NlSuffixes>,
    // May an inexpressible pin hand the whole model back to the NLP path?
    // True under `auto`, false under an explicit convex `solver_selection`.
    sens_may_decline: bool,
    // gh #1183: a candidate this driver declined earlier in the run and the
    // caller has now chosen to report. The solve is skipped and the stashed
    // one reported exactly as it would have been.
    replay: Option<Box<DeclinedQp>>,
    // gh #1183: where a declined candidate is kept for the caller to weigh
    // against the NLP arm's answer. Written only when the LP→NLP fallback
    // fires (not on a sensitivity-pin decline, which solved nothing).
    stash: &mut Option<Box<DeclinedQp>>,
) -> Option<ExitCode> {
    let replay = replay.map(|r| *r);
    if replay.is_none() {
        pounce_convex::crossover::clear_report();
        let _ = pounce_convex::active_set::take_second_order_refusal();
    }
    let t0 = std::time::Instant::now();
    use pounce_convex::HessianInertia;
    use pounce_convex::active_set::solve_qp_active_set_inertia;
    use pounce_convex::pipeline::{certificate_solve_options, feasibility_options};
    use pounce_convex::presolve::{
        FixpointExit, ImpliedBounds, PresolveOutcome, confirm_unbounded, presolve_for,
    };
    use pounce_convex::{QpOptions, QpStatus, solve_qp_ipm, solve_qp_ipm_debug};

    // What the classifier found out about `P`, handed to the engine rather than
    // assumed by it. `NonconvexQp` reaches this driver only through an explicit
    // `solver_selection=qp-active-set` (gh #786); every other class here was
    // certified convex by `hessian_is_psd`, and claiming PSD for them is what
    // keeps their solve bit-identical to what it was.
    let inertia = if class == pounce_cli::dispatch::ProblemClass::NonconvexQp {
        HessianInertia::Indefinite
    } else {
        HessianInertia::Psd
    };

    // gh #767: per-phase wall clock for the convex path. The struct is always
    // built (it costs nothing when the detailed timers are off) and the sink
    // is always installed, so `pounce-linsol` can charge the factorization and
    // back-solve rows from several crates below this driver.
    // A replay reuses the declined attempt's timers, so the rows report the
    // solve that is being reported; `overall_alg` accumulates, and was ended
    // at the decline, so the NLP arm's time between is not charged to it.
    let timing = match &replay {
        Some(r) => Rc::clone(&r.timing),
        None => {
            let t = Rc::new(pounce_common::timing::ConvexTimingStatistics::new());
            t.set_detailed_enabled(console.collect_timing);
            t
        }
    };
    timing.overall_alg.start();
    let _timing_scope = pounce_common::timing::ConvexTimingScope::open(&timing);

    let (qp, con_map, obj_nl_const) = {
        let _t = timing.extraction.guard();
        match pounce_cli::qp_extract::extract_qp_with_map(prob, bound_relax) {
            Some(q) => q,
            None => {
                eprintln!(
                    "pounce: internal error: {} not extractable as QP",
                    class.name()
                );
                return Some(ExitCode::from(2));
            }
        }
    };

    // Resolve the sensitivity pins from the `.nl`'s constraint indices into
    // the extracted QP's equality rows, BEFORE any solve. A refusal here has to
    // cost nothing: under `auto` it hands the whole model to the NLP path, and
    // that path owns the one verdict — so nothing may have been printed and no
    // `.sol` written by the time we find out.
    let sens_pins = match sens_suffixes {
        Some(suffixes) => {
            match pounce_cli::convex_sens::resolve_pins(suffixes, &con_map, &qp, prob.n) {
                Ok(pins) => Some(pins),
                Err(why) if sens_may_decline => {
                    eprintln!(
                        "pounce: note: the .nl requests a parametric sensitivity step, but \
                         {} on the extracted convex model; routing to the general NLP \
                         interior-point path, which expresses it.",
                        why.describe()
                    );
                    return None;
                }
                Err(why) => {
                    eprintln!(
                        "pounce: warning: the .nl requests a parametric sensitivity step, \
                         but {} on the extracted convex model, and solver_selection forces \
                         the convex solver; the request will be skipped. Use \
                         solver_selection=nlp or auto to obtain it.",
                        why.describe()
                    );
                    None
                }
            }
        }
        None => None,
    };

    // The reported objective must include *both* constant sources: the
    // `.nl` linear-section constant (`obj_constant`) and any degree-0 term
    // AMPL/Pyomo folded into the nonlinear objective tree (`obj_nl_const`,
    // recovered by `extract_qp_with_map`). Dropping the latter makes the
    // convex solve report an objective off by that constant versus the NLP
    // path (e.g. HS21 by −100, HS35 by +9). Both are in user sense.
    let obj_const = prob.obj_constant + obj_nl_const;
    let sign = if prob.minimize { 1.0 } else { -1.0 };

    // The IPM's backend is built per problem: whether static pivoting is on
    // depends on the solve's `tol` and on the free-column fraction of the
    // (presolved) problem actually factored. See `for_convex_ipm`.
    // An explicit `feral_static_pivoting` reaches it too (it used to be read
    // only by the NLP path, so `feral_static_pivoting=no` changed nothing
    // here).
    let static_pivoting = console.static_pivoting;
    let num_threads = console.num_threads;
    let ipm_backend = |p: &pounce_convex::QpProblem, tol: f64| {
        let free = p.free_column_fraction();
        move || -> Box<dyn SparseSymLinearSolverInterface> {
            Box::new(
                pounce_feral::FeralSolverInterface::for_convex_ipm_with(static_pivoting, tol, free)
                    .with_num_threads(num_threads),
            )
        }
    };
    // The active-set QP takes an indefinite `P` and reads inertia off the
    // factorization, so it keeps feral's default (delayed) pivoting: the
    // quasi-definite argument behind `for_convex_ipm` is the IPM's alone. The
    // Farkas polish below uses it too.
    let active_set_backend = || -> Box<dyn SparseSymLinearSolverInterface> {
        Box::new(pounce_feral::FeralSolverInterface::new().with_num_threads(num_threads))
    };
    // With presolve on, reduce the problem (logging what was removed),
    // solve the reduced problem, then postsolve back to the extracted-QP
    // space — so the `con_map`-based dual recovery below still applies.
    // Trivial infeasibility / unboundedness is reported without solving.
    let trivial = |status| pounce_convex::QpSolution {
        status,
        x: vec![0.0; qp.n],
        y: vec![0.0; qp.m_eq()],
        z: vec![0.0; qp.m_ineq()],
        z_lb: vec![0.0; qp.n],
        z_ub: vec![0.0; qp.n],
        obj: 0.0,
        iters: 0,
        iterates: Vec::new(),
    };
    // Collect the per-iteration convergence trace only when a Full-detail
    // JSON report was requested (it carries the `iterations` array); the
    // default solve stays trace-free.
    let want_trace = matches!(&json_cfg, Some((_, ReportDetail::Full, _)));
    let qp_opts = QpOptions {
        collect_iterates: want_trace,
        // Tell the solver the objective constant it is *not* carrying (gh
        // #689). `QpProblem` holds the quadratic form only, so on a
        // least-squares-shaped objective the solver's `obj` is the reported one
        // displaced by `obj_const` — unbounded displacement, `5e11` on the
        // `scaled_feasible` pair — and the scale-relative stopping test then
        // normalizes the duality gap by a magnitude that belongs to the
        // constant rather than to the solution. In the solver's own (minimize)
        // sense the constant is `sign · obj_const`, the inverse of the
        // `reported_obj` line below. Convergence-test normalizer only: it
        // changes no residual, no dual, and not `sol.obj`.
        obj_constant: sign * obj_const,
        ..convex_opts
    };
    // The reduced problem presolve hands the solver differs from `qp` by
    // `ps.obj_offset()`, so the constant that makes *it* commensurate with the
    // user's objective carries that offset too.
    let solve_opts_offset = |offset: f64| {
        convex_opts_with_remaining(
            QpOptions {
                obj_constant: qp_opts.obj_constant + offset,
                ..qp_opts
            },
            t0,
        )
    };
    let solve_opts = || solve_opts_offset(0.0);
    // The interior-point solve, with the interactive debugger attached when
    // there is one (gh #892).
    //
    // Routing the hook through here rather than through an arm of its own is
    // what keeps presolve on under the debugger. It used to be skipped, so
    // that the inspected `x`/`s`/`y`/`z` blocks were the user's rows rather
    // than a reduced set — but the price was that the debugged run solved a
    // *different, smaller* problem than the plain one, which is the same
    // "attaching the debugger changes the solve" defect gh #892 is about, one
    // level up from the driver substitution. A user who wants the unreduced
    // blocks asks for them with `qp_presolve=no`, and then both runs agree
    // again because both skip it.
    //
    // Guarded on `!use_active_set`: the debugger hooks barrier-IPM iterations
    // and has no active-set analogue, so under that engine it must not engage
    // — the caller has already printed the note saying so.
    let ipm_solve = |p: &pounce_convex::QpProblem, o: &QpOptions| -> pounce_convex::QpSolution {
        match debug_hook.filter(|_| !use_active_set) {
            Some(hook) => {
                let mut h = hook.borrow_mut();
                solve_qp_ipm_debug(p, o, &mut *h, ipm_backend(p, o.tol))
            }
            None => solve_qp_ipm(p, o, ipm_backend(p, o.tol)),
        }
    };
    // What presolve did, held back until we know this solve is the one that
    // reports (gh #535). These lines describe the reduction, not the verdict,
    // but they are the *only* stdout a declined convex attempt would otherwise
    // leave behind — and "the rerouted run prints nothing from the attempt it
    // discarded" is a cleaner contract than "nothing except one line". Flushed
    // below, immediately after the fallback check.
    let mut presolve_log: Vec<String> = Vec::new();
    // What a replay carries over besides the point itself: the declined
    // attempt's wall clock, its crossover report and its second-order flag.
    type Replayed = (f64, Option<pounce_convex::crossover::CrossoverReport>, bool);
    let mut replayed: Option<Replayed> = None;
    let mut arbitration: Option<pounce_cli::solve_report::ConvexFallbackInfo> = None;
    let mut replaced_verdict: Option<QpStatus> = None;
    // gh#1181: a reduced solve's Farkas ray, lifted to the extracted rows by
    // the objective-free postsolve, for the certificate below.
    let mut farkas_lift: Option<(Vec<f64>, Vec<f64>)> = None;
    // Did a presolved IPM solve reach `Optimal` on the reduced problem? Read by
    // the gh#1180 retry below: if postsolve then breaks the point, the full
    // model is worth one solve before the whole convex attempt is discarded.
    // Never set on a gh #1183 replay, which solves nothing, so the retry
    // cannot fire there either.
    let mut reduced_was_optimal = false;
    let mut presolved = false;
    // Did the active set solve a presolved problem in this call? Read by the
    // gh#1034 retry below; a replay leaves it unset for the same reason.
    let mut active_set_reduced = false;
    // Whether the primary IPM solve's `OptimalInaccurate` is the `σ`
    // cascade's (gh #880), read right after that solve: the gh #1180 retry
    // below replaces its answer only with a clean `Optimal`, so the bit
    // describes the point the reroute gate judges. See
    // `convex_answer_meets_tol`.
    let mut sigma_demoted = false;
    let sol = if let Some(r) = replay {
        presolve_log = r.presolve_log;
        replayed = Some((r.elapsed, r.crossover, r.second_order_refused));
        arbitration = r.arbitration;
        replaced_verdict = r.replaced_verdict;
        r.sol
    } else if qp_opts.max_iter == 0 {
        // AMPL/Ipopt semantics: `max_iter=0` takes no iterations and so
        // cannot reach optimality. Presolve can otherwise solve a trivial
        // problem (e.g. an unconstrained quadratic) directly — or the IPM's
        // reduced/empty solve can report Optimal — regardless of the cap, so
        // enforce the zero-iteration stop here before any solve runs
        // (pounce#186). Mirrors the NLP path's MaximumIterationsExceeded.
        trivial(QpStatus::IterationLimit)
    } else if presolve_on {
        // gh#1182: the fixpoint stops between layers once the budget is
        // spent, rather than running every layer before the solver's own
        // deadline scope even opens.
        // gh#1246: a model the caller widened with `bound_relax_factor`,
        // or one going to the active-set engine, keeps every bound side
        // and its rows as written; see `ImpliedBounds::Keep`.
        // gh#1395: `qp_opts` says whether crossover follows, in which case
        // presolve does not fold the LP.
        let run_presolve = |p: &pounce_convex::QpProblem| {
            let _t = timing.presolve.guard();
            let implied = if bound_relax.active() || use_active_set {
                ImpliedBounds::Keep
            } else {
                ImpliedBounds::Drop
            };
            presolve_for(
                p,
                convex_opts.time_limit.and_then(|l| t0.checked_add(l)),
                implied,
                &qp_opts,
            )
        };
        let outcome = run_presolve(&qp);
        match outcome {
            PresolveOutcome::Reduced(ps) => {
                // A screen claimed infeasibility and the re-derivation without
                // the speculative fixings would not reproduce it, so presolve
                // solved on instead (gh #523). Say so: the guard turns a false
                // `Infeasible_Problem_Detected` into a normal solve, and this
                // line is the only trace of the reduction that misfired.
                //
                // gh#1182 review: unless the re-derivation itself was stopped
                // by `max_wall_time`. Then the claim was not refuted, only
                // left unchecked, and the line must not read as a misfire.
                if let Some(trigger) = ps.discarded_infeasibility() {
                    presolve_log.push(if ps.stats().exit == FixpointExit::Deadline {
                        format!(
                            "Presolve: could not confirm an infeasibility claim before \
                             max_wall_time — {trigger}; solving the partial reduction"
                        )
                    } else {
                        format!(
                            "Presolve: discarded an unconfirmed infeasibility claim — \
                             {trigger}; solving normally"
                        )
                    });
                }
                let st = ps.stats();
                // A model presolve only dropped implied bounds from (gh#1246)
                // still hands the solver a different problem; say so.
                if st.reduced_anything() || st.relaxed_bounds > 0 {
                    // Whether the fixpoint converged or the layer cap stopped
                    // it (gh #527), as a suffix rather than a line of its own.
                    // The corpus sweep on #530 measured the cap binding on 46%
                    // of LP and 25% of QP models — it is the common case, not
                    // an alarm, and it never changed the structural reduction
                    // on any of the 394 models that presolve at all. A second
                    // stdout line on half of all solves would read as a
                    // warning about something that is working as designed;
                    // what the reduction needs to carry is which of the two it
                    // came out of, and that fits here.
                    let exit = match st.exit {
                        FixpointExit::Fixpoint => String::new(),
                        FixpointExit::RoundCap => {
                            format!(", cap-truncated after {} layers", st.rounds)
                        }
                        FixpointExit::Deadline => {
                            format!(", stopped by max_wall_time after {} layers", st.rounds)
                        }
                        // gh#1246: the chain retains its memory budget.
                        FixpointExit::MemoryCap => {
                            format!(", stopped at its memory budget after {} layers", st.rounds)
                        }
                    };
                    presolve_log.push(format!(
                        "Presolve: {} → {} vars, {} → {} rows (fixed {}, \
                         free-fixed {}, substituted {}, aggregated {}, \
                         forcing {}, dominated {}, convex-dominated {}, \
                         implied-free {}, tightened {}, implied bounds dropped {}, \
                         folded {} vars / {} rows{})",
                        st.orig_vars,
                        st.reduced_vars,
                        st.orig_rows,
                        st.reduced_rows,
                        st.fixed_vars,
                        st.free_cols_fixed,
                        st.free_col_singletons,
                        st.aggregated_vars,
                        st.forcing_rows,
                        st.dominated_cols,
                        st.convex_dominated_cols,
                        st.implied_free_cols,
                        st.tightened_bounds,
                        st.relaxed_bounds,
                        st.folded_cols,
                        st.folded_rows,
                        exit,
                    ));
                }
                let red = {
                    let _t = timing.solve.guard();
                    if use_active_set {
                        let mut mk = active_set_backend;
                        solve_qp_active_set_inertia(
                            &ps.reduced,
                            &solve_opts_offset(ps.obj_offset()),
                            &engine_overrides,
                            inertia,
                            &mut mk,
                        )
                    } else {
                        let _ = pounce_convex::take_last_sigma_demotion();
                        let red = ipm_solve(&ps.reduced, &solve_opts_offset(ps.obj_offset()));
                        sigma_demoted = pounce_convex::take_last_sigma_demotion();
                        red
                    }
                };
                active_set_reduced = use_active_set;
                presolved = true;
                reduced_was_optimal = !use_active_set && red.status == QpStatus::Optimal;
                // The postsolve lift is presolve's other half, so it is
                // charged to the same row.
                let _t = timing.presolve.guard();
                if red.status == QpStatus::PrimalInfeasible {
                    farkas_lift = Some(ps.postsolve_farkas(&red));
                }
                ps.postsolve(&red)
            }
            PresolveOutcome::Infeasible(trigger) => {
                // Name the screen and what it tripped on. A presolve
                // infeasibility arrives with no iteration behind it, so this
                // line is the whole record of *why* (gh #523).
                presolve_log.push(format!("Presolve: proved primal infeasible — {trigger}"));
                trivial(QpStatus::PrimalInfeasible)
            }
            PresolveOutcome::Unbounded => {
                // A free improving column makes the model unbounded only if it
                // has a feasible point, so ask that before saying so
                // (gh#1410). The debugger is not attached: it would stop in a
                // solve of a model the user did not write.
                let check = confirm_unbounded(&qp, run_presolve, |p, _| {
                    let _t = timing.solve.guard();
                    let o = solve_opts();
                    let o = feasibility_options(&o, o.time_limit);
                    if use_active_set {
                        let mut mk = active_set_backend;
                        solve_qp_active_set_inertia(
                            p,
                            &o,
                            &engine_overrides,
                            pounce_convex::HessianInertia::Psd,
                            &mut mk,
                        )
                    } else {
                        solve_qp_ipm(p, &o, ipm_backend(p, o.tol))
                    }
                });
                presolve_log.push(unbounded_check_line(&check));
                check.sol
            }
        }
    } else if use_active_set {
        let mut mk = active_set_backend;
        let _t = timing.solve.guard();
        solve_qp_active_set_inertia(&qp, &solve_opts(), &engine_overrides, inertia, &mut mk)
    } else {
        let _t = timing.solve.guard();
        let _ = pounce_convex::take_last_sigma_demotion();
        let sol = ipm_solve(&qp, &solve_opts());
        sigma_demoted = pounce_convex::take_last_sigma_demotion();
        sol
    };
    // gh#1034: presolve's rounding can hide a recession ray from the active
    // set's exact certificate, so a reduced solve that broke down is asked
    // again of the extracted model.
    let sol = if use_active_set && active_set_reduced {
        let _t = timing.solve.guard();
        let failed = sol.status;
        let mut mk = active_set_backend;
        let sol = pounce_convex::resolve_presolved_failure(
            &qp,
            &qp_opts,
            inertia,
            sol,
            t0.elapsed(),
            |p, o| solve_qp_active_set_inertia(p, o, &engine_overrides, inertia, &mut mk),
        );
        if sol.status != failed {
            presolve_log.push(format!(
                "Presolve: the active-set solve of the reduced problem ended {failed:?}; \
                 re-solved without presolve"
            ));
        }
        sol
    } else {
        sol
    };
    // The reductions' tolerances are absolute, which in small units drops rows
    // that matter: the lifted point is judged in the model's own units.
    let sol = if presolved {
        let _t = timing.solve.guard();
        let was_demoted = sigma_demoted;
        let (sol, own) = pounce_convex::recheck_presolved(
            &qp,
            &[],
            &solve_opts(),
            sol,
            // `solve_opts` has charged the time already.
            std::time::Duration::ZERO,
            |p, o| {
                if use_active_set {
                    let mut mk = active_set_backend;
                    solve_qp_active_set_inertia(p, o, &engine_overrides, inertia, &mut mk)
                } else {
                    let sol = ipm_solve(p, o);
                    sigma_demoted = pounce_convex::take_last_sigma_demotion();
                    sol
                }
            },
        );
        if own {
            reduced_was_optimal = false;
            presolve_log.push(RESOLVED_IN_OWN_UNITS.to_string());
        } else {
            sigma_demoted = was_demoted;
        }
        sol
    } else {
        sol
    };
    // gh#984 review: the `Optimal` -> `OptimalInaccurate` rule
    // (`kkt_residuals_above_floor` against `tol`) was applied inside the
    // solver to the problem *it* was handed -- the presolved one, when
    // presolve ran. The report below, the `.sol` and the reroute gate are
    // about the extracted model, so judge the postsolved point there too. A
    // demotion only: an `OptimalInaccurate` from the solver can have other
    // causes (an uncertified `σ` path) this measure does not see. Measured on
    // Maros-Meszaros QPILOTNO: `Optimal` on the reduced problem beside a
    // constraint violation of `8.2e-7` on the model. The active-set engine
    // keeps its own verdict.
    let sol = if !use_active_set
        && qp_opts.use_hsde
        && sol.status == QpStatus::Optimal
        && sol.kkt_residuals_above_floor(&qp).kkt_error() > qp_opts.tol
    {
        pounce_convex::QpSolution {
            status: QpStatus::OptimalInaccurate,
            ..sol
        }
    } else {
        sol
    };
    // gh#1180: the reduced solve certified its point and postsolve broke it.
    // Recovering an eliminated column is arithmetic, so it can land a few ulps
    // outside its box, and the box repair (`Presolve::postsolve_once`) moves
    // that excursion into every row the column sits in, scaled by its
    // coefficient. On Maros-Meszaros QPILOTNO one column recovers at
    // `-2.69e-14`, is clamped to its bound `0`, and has coefficient `5.85e6`
    // in two equality rows: `1.57e-7` of violation on rows whose own rounding
    // floor is `1e-11`, demoted just above, and handed to the NLP path for 283
    // more iterations. Leaving the excursion in place is no better (the bound
    // carries a large multiplier: KKT `4.8e-8`). Nothing about the model is
    // hard: the same IPM without presolve certifies it in 42 iterations.
    //
    // So solve the extracted model once more, unreduced, and keep that answer
    // only if it is a clean `Optimal`; otherwise the postsolved point stands
    // and the gates below see it as before. Gated on the reduced solve having
    // been `Optimal`, so it fires only when postsolve itself is what failed --
    // a solve that stalled on the reduced problem would stall again here.
    //
    // The retry spends the caller's budget, not a fresh one (gh#1185 review):
    // it gets the `max_iter` the reduced solve left over and is skipped when
    // nothing is left, so a success is never reported past the cap. A retry
    // that does not reach `Optimal` is said on stderr and its iterations are
    // counted on the point that stands, so a stalled retry is not silent cost.
    //
    // Nor is it run once `max_wall_time` is spent (gh#1182): it would start
    // with no time, stop at once, and print a note about a retry that never
    // ran.
    let retry_budget = qp_opts.max_iter.saturating_sub(sol.iters);
    let sol = if reduced_was_optimal
        && sol.status == QpStatus::OptimalInaccurate
        && retry_budget > 0
        && !convex_budget_spent(qp_opts.time_limit, t0.elapsed())
    {
        let postsolved_kkt = sol.kkt_residuals_above_floor(&qp).kkt_error();
        let retry_t0 = std::time::Instant::now();
        let retry = {
            let _t = timing.solve.guard();
            let mut o = solve_opts();
            o.max_iter = retry_budget;
            ipm_solve(&qp, &o)
        };
        if retry.status == QpStatus::Optimal {
            presolve_log.push(format!(
                "Presolve: the postsolved point failed the KKT check (error {postsolved_kkt:.2e} \
                 against tol {:.1e}); re-solved without presolve",
                qp_opts.tol,
            ));
            pounce_convex::QpSolution {
                // Both solves' iterations were spent on this answer.
                iters: sol.iters + retry.iters,
                ..retry
            }
        } else {
            eprintln!(
                "pounce: note: the postsolved point failed the KKT check (error \
                 {postsolved_kkt:.2e} against tol {:.1e}); re-solving without presolve \
                 ended {:?} after {} iterations in {:.3}s, so the postsolved point \
                 stands (gh #1180)",
                qp_opts.tol,
                retry.status,
                retry.iters,
                retry_t0.elapsed().as_secs_f64(),
            );
            pounce_convex::QpSolution {
                iters: sol.iters + retry.iters,
                ..sol
            }
        }
    } else {
        sol
    };
    // The solve's own time: what the certificate step below takes counts only
    // where the answer reported is its own.
    let mut spent = t0.elapsed();
    // gh#1181: the certificate behind an infeasible or unbounded verdict,
    // checked against the extracted model (the `.nl` rows and variables, with
    // the `bound_relax_factor` widening — a certificate for the widened model
    // is one for the declared model, which lies inside it).
    //
    // The verdict's own ray is tried first: when presolve reduced the model,
    // as lifted by the objective-free `postsolve_farkas` (the ordinary
    // postsolve rebuilds multipliers for an optimum, not a ray), then as the
    // ordinary postsolve left it. A presolve *verdict* has no ray at all, and
    // the active-set engine's ray is its own. When none checks, the unreduced
    // model is re-solved by the IPM. If that finds a ray, the verdict, the
    // iteration count and every other reported number stay the first solve's.
    // If it reaches an optimum, the verdict was false and the optimum is the
    // answer. Either way nothing moves on a model whose first answer is an
    // optimum. Not on an indefinite `P`, which the IPM cannot be handed
    // (gh #112), and not with no budget left.
    let lift = farkas_lift
        .as_ref()
        .map(|(y, z)| (y.as_slice(), z.as_slice()));
    let mut outcome = if console.certificate == CertificateMode::Off {
        pounce_convex::CertificateOutcome {
            certificate: None,
            optimum: None,
            contradicted_by: None,
        }
    } else {
        pounce_convex::certificate_or_resolve(&qp, &[], &sol, lift, || {
            if console.certificate != CertificateMode::Resolve
                || !(presolve_on || use_active_set)
                || inertia == HessianInertia::Indefinite
            {
                return None;
            }
            let o = solve_opts();
            let o = certificate_solve_options(&o, sol.iters, o.time_limit)?;
            let _t = timing.solve.guard();
            pounce_convex::crossover::clear_report();
            let _ = pounce_convex::take_last_sigma_demotion();
            Some(solve_qp_ipm(&qp, &o, ipm_backend(&qp, o.tol)))
        })
    };
    let sol = match outcome.optimum.take() {
        Some(optimum) => {
            sigma_demoted = pounce_convex::take_last_sigma_demotion();
            spent = t0.elapsed();
            replaced_verdict = Some(sol.status);
            presolve_log.push(format!(
                "Verdict \"{}\" dropped: no certificate of it checked, and solving again \
                 without presolve reached the optimum reported here",
                match sol.status {
                    QpStatus::DualInfeasible => "unbounded",
                    _ => "infeasible",
                }
            ));
            optimum
        }
        None => {
            if outcome.contradicted_by.is_some() {
                // Of an answer that is not reported.
                pounce_convex::crossover::clear_report();
            }
            sol
        }
    };
    // The interior point's answer, whichever engine's verdict it replaced.
    let use_active_set = use_active_set && replaced_verdict.is_none();
    let elapsed = replayed
        .as_ref()
        .map_or_else(|| spent.as_secs_f64(), |r| r.0);

    // gh#1182: `max_wall_time` is charged from `t0`, which precedes extraction,
    // so once it is spent there is nothing left for a second engine. Whether
    // this solve reports or reroutes, and under which status, is decided in
    // one place: see `convex_qp_next_step`.
    //
    // A replayed answer (gh #1183) has already been judged: it was stashed
    // with the budget unspent, and its status is the one being reported, so
    // it is neither rerouted again nor remapped against this call's fresh `t0`.
    let mut next = if replayed.is_some() {
        ConvexNext::Report(sol.status)
    } else {
        convex_qp_next_step(
            class,
            sol.status,
            allow_nlp_fallback,
            qp_opts.time_limit,
            t0.elapsed(),
        )
    };
    // gh#1249: a FERAL budget refusal is terminal. The NLP arm would factor
    // a larger KKT of the same model, and be refused in turn; report the
    // refusal instead of paying for the reroute.
    if next == ConvexNext::Reroute && budget_refusal_stops_reroute() {
        next = ConvexNext::Report(sol.status);
    }

    // The model as the caller declared it — without the `bound_relax_factor`
    // widening this solve was handed — when it differs from `qp`. Both the
    // in-tol check below and the gh #1183 comparison measure on it.
    let mut declared_qp: Option<pounce_convex::QpProblem> = None;
    // A reduced-accuracy answer that already meets `tol` on the ruler the
    // fallback would judge it by is not handed to the NLP arm: whatever the
    // NLP arm returned, the comparison could only report a point no more
    // accurate than `tol`, and the re-solve is paid for in wall time. On
    // Maros-Meszaros BOYD2 (`tol=1e-8`) the convex answer read `1.1e-10`
    // relative after 44.5 s; its absolute stopping rule read `1.96e-7`, all of
    // it on one 10992-term equality row of magnitude `3.2e7`, `6.3e-14` of its
    // own terms -- the rounding of evaluating the row. The NLP re-solve ran to
    // `Maximum_WallTime_Exceeded` at `5.9e-6`, and the convex answer reported
    // anyway, 270 s later. See `convex_answer_meets_tol`.
    if next == ConvexNext::Reroute && sol.status == QpStatus::OptimalInaccurate {
        if bound_relax.active() {
            declared_qp = pounce_cli::qp_extract::extract_qp_with_map(
                prob,
                pounce_cli::qp_extract::BoundRelax::NONE,
            )
            .map(|(declared, _, _)| declared);
        }
        let declared = declared_qp.as_ref().unwrap_or(&qp);
        let honored = console.honored(&sol, declared, &declared.lb, &declared.ub);
        let rel = honored
            .as_ref()
            .unwrap_or(&sol)
            .relative_kkt_residuals(declared)
            .max();
        let res = sol.kkt_residuals_above_floor(&qp);
        if convex_answer_meets_tol(sol.status, sigma_demoted, rel, res.kkt_error(), qp_opts.tol) {
            eprintln!(
                "pounce: note: the convex ({}) solve ended at reduced accuracy after {} \
                 iterations (KKT error {:.2e} against tol {:.1e}), but its relative KKT \
                 error {rel:.2e} -- the measure the LP/QP fallback compares answers by \
                 (gh #1183) -- already meets tol, so it is reported without an NLP re-solve.",
                class.name(),
                sol.iters,
                res.kkt_error(),
                qp_opts.tol,
            );
            next = ConvexNext::Report(sol.status);
        }
    }

    // gh #535: the convex path finished an LP without a certificate. An LP is
    // also a valid NLP, and the general filter-IPM in this same binary solves
    // the degenerate rank-deficient ones the interior path cannot certify
    // (NETLIB `gen`/`gen1`: 199 iters / 191 s at reduced accuracy here, 19
    // iters / 1.0 s and a strict certificate there). Hand it over rather than
    // reporting the uncertified iterate as the last word.
    //
    // This sits above the status line, the `.sol` write and the JSON report on
    // purpose — everything below is the verdict, and the rerouted solve owns
    // it. See `lp_declines_to_nlp` for why each gate is there.
    //
    // gh #1183: "owns it" no longer means "replaces it". The candidate is
    // stashed, the NLP arm's answer is measured by the same ruler, and the
    // caller reports whichever is more accurate -- by calling this driver
    // again with the stashed point (`replay`) when the convex one wins.
    if next == ConvexNext::Reroute {
        // gh#984 review: the number beside the verdict is the one the verdict
        // was judged on (`kkt_residuals_above_floor`), raw beside it.
        let res = sol.kkt_residuals_above_floor(&qp);
        let raw = sol.kkt_residuals(&qp);
        eprintln!(
            "pounce: note: the convex ({}) solve did not certify a KKT point \
             after {} iterations in {elapsed:.3}s (KKT error {:.2e}, raw {:.2e}, \
             against tol {:.1e}); an LP or convex QP is also a valid NLP, so it is \
             being re-solved on the general NLP interior-point path, which \
             certifies the degenerate, rank-deficient and badly-scaled models \
             the interior path stalls on (gh #133, gh #535). The two answers \
             are then compared on their relative KKT residuals and the more \
             accurate one is reported (gh #1183). Use solver_selection=qp-ipm to see the \
             convex result alone.",
            class.name(),
            sol.iters,
            res.kkt_error(),
            raw.kkt_error(),
            qp_opts.tol,
        );
        timing.overall_alg.end();
        let declared = if let Some(declared) = declared_qp {
            declared
        } else if bound_relax.active() {
            match pounce_cli::qp_extract::extract_qp_with_map(
                prob,
                pounce_cli::qp_extract::BoundRelax::NONE,
            ) {
                Some((declared, _, _)) => declared,
                None => qp,
            }
        } else {
            qp
        };
        *stash = Some(Box::new(DeclinedQp {
            sol,
            declared,
            con_map,
            presolve_log,
            elapsed,
            timing: Rc::clone(&timing),
            crossover: pounce_convex::crossover::take_report(),
            second_order_refused: pounce_convex::active_set::take_second_order_refusal(),
            replaced_verdict,
            arbitration: None,
        }));
        return None;
    }
    let sol = match next {
        ConvexNext::Report(status) => pounce_convex::QpSolution { status, ..sol },
        ConvexNext::Reroute => unreachable!("returned above"),
    };

    // This solve is the one that reports, so what presolve did belongs on the
    // record after all.
    for line in &presolve_log {
        println!("{line}");
    }

    // The point the caller gets. `sol` stays what the solver returned: the
    // residuals, the certificate and the sensitivity step below are its own.
    let honored = {
        let (lb, ub) = pounce_cli::qp_extract::declared_box(prob);
        console.honored(&sol, &qp, &lb, &ub)
    };
    let reported = honored.as_ref().unwrap_or(&sol);

    // Report the objective in the user's original sense, including the
    // dropped constant term: f_user = sign * (½xᵀPx + cᵀx) + const.
    let reported_obj = sign * reported.obj + obj_const;

    let (msg, ok, srn) = convex_status_report(sol.status);
    // Name the engine that actually ran — the two report different iteration
    // counts (barrier iterations vs active-set changes), so labelling an
    // active-set solve "IPM" would misread both the solver and the number.
    let engine = if use_active_set {
        "active-set, pounce-qp"
    } else {
        "IPM, pounce-convex"
    };
    println!(
        "POUNCE ({} {engine}): {msg}  obj={reported_obj:.8}  iters={}  ({elapsed:.3}s)",
        class.name(),
        sol.iters,
    );
    // gh#990 item 12: crossover used to be silent at the default print level.
    // One line: which engine, what it had to do, and the residual it ended on.
    let crossover_report = match &mut replayed {
        Some(r) => r.1.take(),
        None => pounce_convex::crossover::take_report(),
    };
    if let Some(c) = crossover_report {
        println!(
            "Crossover: {} engine, {}; {} superbasic(s) pushed, {} pivot(s) \
             (push {}, phase 1 {}, phase 2 {}), {} bound flip(s), {} bridge \
             working-set change(s); KKT error {:.2e} -> {:.2e}",
            c.engine,
            if c.accepted {
                "vertex accepted"
            } else {
                "interior point kept"
            },
            c.superbasics,
            c.pivots_push + c.pivots_phase1 + c.pivots_phase2,
            c.pivots_push,
            c.pivots_phase1,
            c.pivots_phase2,
            c.flips,
            c.bridge_working_set_changes,
            c.kkt_error_before,
            c.kkt_error_after,
        );
    }
    // One object for the console line and the JSON, so the two cannot
    // disagree about `verified` or `margin` (gh#1181 review: the console used
    // to print the certificate before `certificate_report`'s range-row
    // netting re-checked it).
    // Project the Farkas ray's stationarity residual out through the
    // equality rows before reporting it: the IPM's ray carries the
    // residual its last iterate left on free columns, which the relative
    // check accepts but which is large next to `|value|` (DC-OPF's bus
    // angles). Kept only when the re-checked ray verifies and is tighter.
    let certificate = outcome
        .certificate
        .map(|c| match c {
            pounce_convex::Certificate::PrimalInfeasible(f) => {
                pounce_convex::Certificate::PrimalInfeasible(
                    // Default (delayed) pivoting: the polish system's
                    // `-δI` block, `δ ≈ 1e-14`, is exactly what static
                    // pivoting would perturb.
                    pounce_convex::certificate::polish_farkas(&qp, &[], f, active_set_backend),
                )
            }
            other => other,
        })
        .map(|c| pounce_cli::qp_extract::certificate_report(prob, &con_map, &qp, c));
    if let Some(contrary) = outcome.contradicted_by {
        eprintln!(
            "pounce: warning: the {:?} verdict is doubtful: it has no certificate \
             that checks, and solving again without presolve ended {contrary:?}, at a \
             point too far off to replace it. Compare qp_presolve=no.",
            sol.status
        );
    }
    if let Some(c) = certificate
        .as_ref()
        .filter(|_| console.verdict && !console.json_debug)
    {
        let what = if c.kind == "primal_infeasible" {
            "Farkas (primal infeasibility)"
        } else {
            "recession (unboundedness)"
        };
        println!(
            "Certificate: {what}, {}, margin {:.1e}{}",
            if c.verified {
                "verified"
            } else {
                "NOT verified"
            },
            c.margin.unwrap_or(f64::INFINITY),
            if c.source == "unreduced_resolve" {
                " (ray from an unreduced re-solve)"
            } else {
                ""
            },
        );
    }
    // gh #848: an indefinite QP whose claimed optimum the second-order screen
    // refuted lands here as `NumericalFailure`, which the shared console
    // vocabulary renders "INTERNAL ERROR: Unknown SolverReturn value." — a
    // message that reads like a crash for what is actually a correct and
    // deliberate refusal. Say what happened and where the answer is.
    //
    // This is a *refusal*, which is what `v0.10.0` did with the whole class
    // before gh #786 admitted it; the intervening behaviour was to return the
    // saddle under `Optimal`. `nonconvex_qp_ineq` is the corpus's own instance:
    // `min x₀x₁ s.t. x₀ + x₁ ≥ 2` over `[0, 4]²`, where the engine settles on
    // `(1, 1)` at `f = 1` — a *maximum* along the active constraint, since
    // `f(1+t, 1−t) = 1 − t²` — while `(0, 2)` is feasible at `f = 0`.
    //
    // Only when a second-order refusal is what actually happened (gh #997):
    // a `NumericalFailure` from a singular factor or a residual that did not
    // verify is not evidence the point is a saddle, and the note says it is.
    let second_order_refused = match &replayed {
        Some(r) => r.2,
        None => pounce_convex::active_set::take_second_order_refusal(),
    };
    if use_active_set && !ok && inertia == HessianInertia::Indefinite && second_order_refused {
        eprintln!(
            "pounce: note: the active-set engine reached a point that is not a \
             local minimum of this indefinite QP — a feasible direction of \
             negative curvature leads to a strictly better point — so its \
             first-order verdict was refused rather than reported as optimal \
             (gh #848). Its `optimal` on an indefinite Hessian means first-order \
             KKT plus no counterexample found, which is weaker than a local \
             guarantee. Use solver_selection=nlp for one: the NLP filter \
             line-search interior-point path is where `auto` sends this class, \
             and it does give a local optimum."
        );
    }
    // gh #293 naive-caller guardrail: if the solve did not cleanly converge and
    // the objective curvature is tiny relative to the data, say so — the status
    // is honest but a naive caller might otherwise treat a truncated objective
    // as the optimum.
    if let Some(warn) = sol.scaling_diagnostic(&qp) {
        eprintln!("pounce: {warn}");
    }

    // Final KKT residuals from pounce-convex; reused for both the Ipopt-style
    // summary block and the JSON report below.
    let res = sol.kkt_residuals(&qp);
    // gh#984 review: and the measurement the `Optimal` / `OptimalInaccurate`
    // verdict was judged on (each residual above its own finite-precision
    // floor, stationarity / complementarity in the objective's unit). Printed
    // as the `(scaled)` column beside the raw `(unscaled)` one, and written as
    // the JSON report's `final_*` residuals, so the status and the number
    // printed beside it are one measurement.
    let verdict = sol.kkt_residuals_above_floor(&qp);
    if let Some(note) = sol.unit_scaling_note(&qp, qp_opts.tol) {
        eprintln!("pounce: {note}");
    }
    if let Some(note) = sol.ignored_rows_note(&qp) {
        eprintln!("pounce: {note}");
    }
    // ... but `qp` is the model the SOLVER was handed, whose inequality rows
    // and variable box carry the `bound_relax_factor` widening
    // (`qp_extract::BoundRelax`). That is the right model for the convergence
    // test — pounce-convex's acceptance tests call `kkt_residuals` on it by
    // design, and gh #744/#745 made the widening deliberate so this arm
    // solves what the NLP arm solves — and the wrong one to REPORT as the
    // caller's feasibility. On `afiro` the returned point sits 4.99e-06
    // outside the declared row `b = 500` (exactly `1e-8·500`) while this
    // reads 8.68e-13. Report the declared model's numbers instead; every
    // solver decision still reads `res`, so no trajectory moves.
    //
    // Measured at the point the caller gets (gh#1493). With no widening `qp`
    // is the declared model, and only a projection makes the numbers differ
    // from `res`.
    let reported_res = pounce_cli::qp_extract::declared_residuals_qp(prob, reported, bound_relax)
        .or_else(|| honored.as_ref().map(|h| h.kkt_residuals(&qp)));
    // Ipopt-style summary so the objective/iteration count are scrapable by
    // consumers that parse Ipopt's end-of-run block (see print_convex_summary).
    print::print_convex_summary_measured(
        sol.iters,
        reported_obj,
        [
            verdict.primal_infeasibility,
            verdict.dual_infeasibility,
            verdict.complementarity,
            verdict.kkt_error(),
        ],
        [
            res.primal_infeasibility,
            res.dual_infeasibility,
            res.complementarity,
            res.kkt_error(),
        ],
        // Ipopt's `Variable bound violation`, measured against the box the
        // caller declared when a widening was applied and against the solved
        // box otherwise — where the two are the same object, so it is one
        // measurement either way and never a stand-in for one. This arm
        // printed a hardcoded `0.0` here until gh#900, which is the right
        // number on an unwidened solve and a false reassurance on the class
        // the line exists for.
        reported_res
            .map(|d| d.bound_violation)
            .unwrap_or(res.bound_violation),
        reported_res
            .filter(|_| bound_relax.active())
            .map(|d| d.primal_infeasibility),
    );

    // Recover per-constraint duals once (mapped from the QP multipliers back
    // to per-`.nl`-constraint order); used by both the `.sol` and the JSON
    // report.
    let recovery = timing.solution_recovery.guard();
    let lambda = pounce_cli::qp_extract::recover_duals(prob, &con_map, &sol.y, &sol.z);

    // Bound multipliers (`ipopt_zL_out`/`ipopt_zU_out`). The QP extractor puts
    // the `.nl` variable bounds in the solver's explicit box, so these come
    // back directly in `sol.z_lb`/`z_ub`. They are for the *internal* minimize
    // form (`½xᵀPx + cᵀx`, a maximize objective negated), so `sign` restores
    // the user's objective sense — the same conversion `recover_duals` applies
    // to the constraint duals. The Ipopt output convention (verified
    // numerically, gh #296) is `ipopt_zL_out = +z_l`, `ipopt_zU_out = −z_u`,
    // both equal to the objective-gradient component at the bound. QP
    // variables are 1:1 with the `.nl` variables, so no remap is needed.
    let (z_lb_raw, z_ub_raw) = pounce_cli::qp_extract::recover_bound_mults(prob, &sol);
    let z_l_suffix: Vec<f64> = z_lb_raw.iter().map(|&z| sign * z).collect();
    let z_u_suffix: Vec<f64> = z_ub_raw.iter().map(|&z| -sign * z).collect();
    let mut qp_bound_suffixes = vec![
        nl_writer::SolSuffix {
            name: "ipopt_zL_out".to_string(),
            target: nl_writer::SolSuffixTarget::Var,
            values: nl_writer::SolSuffixValues::Real(z_l_suffix),
        },
        nl_writer::SolSuffix {
            name: "ipopt_zU_out".to_string(),
            target: nl_writer::SolSuffixTarget::Var,
            values: nl_writer::SolSuffixValues::Real(z_u_suffix),
        },
    ];

    // The parametric step, on the same factored KKT the solve just produced.
    // Its `.sol` block is `sens_sol_state_1`, the same name and shape the NLP
    // path writes, so a consumer cannot tell which engine answered.
    //
    // A failure here is reported, never swallowed: by this point the verdict is
    // committed to the convex path, so the honest outcome is "solved, and here
    // is why the step is missing" rather than a silently absent suffix — which
    // is the issue #196 failure mode in a new place.
    if let Some(pins) = &sens_pins {
        match pounce_cli::convex_sens::perturbed_x(
            &qp,
            &sol,
            &solve_opts(),
            pins,
            // A sensitivity factorization, not an IPM solve: delayed pivoting,
            // as in the Python frontend's `QpSensitivity::build`.
            active_set_backend,
        ) {
            Ok(x_pert) => {
                qp_bound_suffixes.push(pounce_cli::convex_sens::sens_suffix(x_pert));
            }
            Err(why) => eprintln!(
                "pounce: warning: the parametric sensitivity step was requested but not \
                 produced on the convex path: {why}. Use solver_selection=nlp for the \
                 general path's step."
            ),
        }
    }
    recovery.stop();

    // The end-of-run verdict, in the shape the NLP path emits it (gh #767).
    // After the residual block and the dual recovery so the timing rows cover
    // the whole driver, and before the `.sol` / JSON writes, which report
    // nothing to stdout.
    timing.overall_alg.end();
    print_convex_verdict(console, sol.status, &timing);

    // Write a `.sol` if requested: primal x and recovered constraint duals in
    // the AMPL `.sol` convention.
    if let Some(path) = sol_path {
        let payload = nl_writer::SolutionFile {
            message: &format!("POUNCE {} IPM (pounce-convex): {msg}", class.name()),
            x: &reported.x,
            mult_g: &lambda,
            solve_result_num: srn,
            suffixes: &qp_bound_suffixes,
        };
        // Log a `.sol` write failure but do not early-return a distinct exit
        // code: the NLP path (main.rs:1091-1093) only logs, and under `-AMPL`
        // the final exit must still follow the solve-outcome contract.
        if let Err(e) = nl_writer::write_sol_file_with_options(path, &payload, &prob.ampl_options) {
            eprintln!("pounce: failed to write {}: {e}", path.display());
        }
    }

    // Emit the JSON solve report, when requested — same `pounce.solve-report/v1`
    // schema as the NLP path, so the benchmark harness can compare QP and NLP
    // solves uniformly. (Per-iteration history is NLP-only for now; the convex
    // driver does not yet feed the iterate trace, so `iterations` stays empty
    // even at Full detail.)
    if let Some((json_path, detail, input)) = json_cfg {
        let mut builder = ReportBuilder::new(detail, input);
        builder.problem.n_variables = qp.n as _;
        builder.problem.n_constraints = lambda.len() as _;
        builder.problem.n_objectives = 1;
        builder.problem.minimize = prob.minimize;
        builder.solution.engine = if use_active_set {
            "qp-active-set"
        } else {
            "cvx-qp"
        }
        .to_string();
        builder.solution.status = convex_ars(sol.status);
        builder.solution.solve_result_num = srn;
        builder.solution.objective = reported_obj;
        builder.solution.x = reported.x.clone();
        builder.solution.lambda = lambda.clone();
        builder.solution.certificate = certificate.clone();
        builder.solution.certificate_contradicted_by =
            outcome.contradicted_by.map(qp_status_to_ars);
        builder.solution.replaced_verdict = replaced_verdict.map(qp_status_to_ars);
        builder.stats.iteration_count = sol.iters as _;
        builder.stats.final_objective = reported_obj;
        builder.convex_fallback = arbitration.clone();
        note_integer_relaxation(&mut builder.stats);
        note_derivative_check(&mut builder.stats);
        // gh #1183 review: a replayed answer's run also paid for the NLP solve
        // it beat; the total is the whole run, each arm's share is in
        // `convex_fallback`.
        builder.stats.total_wallclock_time_secs = elapsed
            + arbitration
                .as_ref()
                .map_or(0.0, |a| a.nlp_wallclock_time_secs);
        // Real final KKT residuals (from pounce-convex, computed above), so the
        // harness sees genuine convergence numbers rather than zeros -- the
        // verdict's own measurement (gh#984 review, see `verdict`).
        builder.stats.final_constr_viol = verdict.primal_infeasibility;
        builder.stats.final_dual_inf = verdict.dual_infeasibility;
        builder.stats.final_compl = verdict.complementarity;
        builder.stats.final_kkt_error = verdict.kkt_error();
        // How far outside the model AS DECLARED the returned point sits —
        // `final_constr_viol` measures the `bound_relax_factor`-widened model
        // the solver was handed, which understates it by the widening.
        //
        // gh#987 item 4: with no widening applied the model handed to the
        // solver IS the model as declared, so the violation `res` measured
        // (on the extracted rows, in the caller's units) is the declared
        // one. It used to read NaN there -- the common case -- so the
        // field that exists to say "how far outside your model" said
        // nothing on the solves where the answer is simplest.
        builder.stats.final_declared_constr_viol = reported_res
            .map(|d| d.primal_infeasibility)
            .unwrap_or(res.primal_infeasibility);
        // Unconditional, unlike the line above: this is a summary *row*, not a
        // warning that only fires when a widening moved the answer, so it
        // carries a real number on every solve.
        builder.stats.final_declared_box_viol = reported_res
            .map(|d| d.bound_violation)
            .unwrap_or(res.bound_violation);
        // Per-iteration convergence trace at Full detail (the convex IPM's
        // iterate records map onto the report's IterRecord schema, shared with
        // the NLP path so the harness reads one format).
        if matches!(detail, ReportDetail::Full) {
            builder.iterations = sol
                .iterates
                .iter()
                .map(|it| IterRecord {
                    iter: it.iter as _,
                    objective: it.objective,
                    inf_pr: it.primal_infeasibility,
                    inf_pr_internal: it.primal_infeasibility,
                    inf_du: it.dual_infeasibility,
                    mu: it.mu,
                    alpha_primal: it.alpha_primal,
                    alpha_dual: it.alpha_dual,
                    ..IterRecord::default()
                })
                .collect();
        }
        let report = builder.finish();
        if let Err(e) = write_report_file(json_path, &report) {
            eprintln!(
                "pounce: failed to write JSON report to {}: {e}",
                json_path.display()
            );
        } else {
            eprintln!("pounce: wrote {}", json_path.display());
        }
    }

    Some(convex_exit_code(ok, ampl))
}

/// Solve a classified **convex QCQP** by reformulating it to a second-order
/// cone program and running the conic IPM (`pounce-convex`). Mirrors
/// [`run_convex_qp`]: same objective-constant fold-back, `.sol`/JSON output,
/// and per-constraint dual recovery, but the constraints carry quadratic rows
/// that become SOC blocks (see `qp_extract::extract_socp_with_map`). Presolve
/// is skipped — it is the QP-path's nonnegative-orthant reducer and is not
/// cone-aware.
///
/// Returns `None` when `allow_nlp_fallback` is set and the conic solve came
/// back without a verified KKT point: the caller then falls through to the
/// general NLP interior-point path. Nothing has been printed or written to
/// the `.sol`/JSON in that case — the decision is taken before any output, so
/// the fallback solve owns the whole report and a user never sees two verdicts
/// for one solve. See the call site for why this exists.
fn run_convex_socp(
    prob: &nl_reader::NlProblem,
    class: pounce_cli::dispatch::ProblemClass,
    sol_path: Option<&std::path::Path>,
    json_cfg: Option<(&std::path::Path, ReportDetail, InputDescriptor)>,
    debug_hook: Option<&Rc<RefCell<pounce_cli::debug_repl::SolverDebugger>>>,
    ampl: bool,
    convex_opts: pounce_convex::QpOptions,
    // gh #744/#745: see the same parameter on `run_convex_qp`.
    bound_relax: pounce_cli::qp_extract::BoundRelax,
    // #139 / gh #588 (Q9b): the shared convex-path presolve switch. Q1 left
    // this driver with no presolve at all, so `qp_presolve` was silently
    // ignored on every convex QCQP; it is honoured here through the
    // *cone-aware* entry point, never the orthant one — see the call below.
    presolve_on: bool,
    // gh #535: may an unverified conic solve be handed back to the NLP path?
    allow_nlp_fallback: bool,
    // Verdict / timing-statistics switches read off the options list.
    console: ConvexConsole,
) -> Option<ExitCode> {
    let t0 = std::time::Instant::now();
    use pounce_convex::pipeline::feasibility_options;
    use pounce_convex::presolve::{PresolveOutcome, confirm_unbounded, presolve_conic};
    use pounce_convex::{QpOptions, solve_socp_ipm, solve_socp_ipm_debug};

    // Per-phase wall clock; see the same block in `run_convex_qp` (gh #767).
    let timing = Rc::new(pounce_common::timing::ConvexTimingStatistics::new());
    timing.set_detailed_enabled(console.collect_timing);
    timing.overall_alg.start();
    let _timing_scope = pounce_common::timing::ConvexTimingScope::open(&timing);

    let (qp, con_map, obj_nl_const, cones) = {
        let _t = timing.extraction.guard();
        match pounce_cli::qp_extract::extract_socp_with_map(prob, bound_relax) {
            Some(q) => q,
            None => {
                eprintln!(
                    "pounce: internal error: {} not extractable as SOCP",
                    class.name()
                );
                return Some(ExitCode::from(2));
            }
        }
    };

    // Reported objective includes both constant sources (the `.nl` linear
    // section and the degree-0 term folded into the nonlinear objective tree),
    // in the user's sense — identical to the QP path.
    let obj_const = prob.obj_constant + obj_nl_const;
    let sign = if prob.minimize { 1.0 } else { -1.0 };

    let num_threads = console.num_threads;
    let backend = move || -> Box<dyn SparseSymLinearSolverInterface> {
        Box::new(pounce_feral::FeralSolverInterface::new().with_num_threads(num_threads))
    };
    let want_trace = matches!(&json_cfg, Some((_, ReportDetail::Full, _)));
    let qp_opts = QpOptions {
        collect_iterates: want_trace,
        // The objective constant the solver is not carrying, in its own
        // (minimize) sense — see the QP path for what it is for (gh #689).
        // This path does not presolve, so there is no reduction offset to add.
        obj_constant: sign * obj_const,
        ..convex_opts
    };
    let solve_opts = || convex_opts_with_remaining(qp_opts, t0);
    let trivial = |status| pounce_convex::QpSolution {
        status,
        x: vec![0.0; qp.n],
        y: vec![0.0; qp.m_eq()],
        z: vec![0.0; qp.m_ineq()],
        z_lb: vec![0.0; qp.n],
        z_ub: vec![0.0; qp.n],
        obj: 0.0,
        iters: 0,
        iterates: Vec::new(),
    };
    // Held back until we know this solve is the one that reports (gh #535),
    // exactly as `run_convex_qp` does: these lines describe the reduction,
    // not the verdict, and a declined conic attempt must leave no stdout.
    let mut presolve_log: Vec<String> = Vec::new();
    // The conic solve, with the interactive debugger attached when there is
    // one (gh #892). See the twin in `run_convex_qp` for why the hook goes
    // through here instead of an arm of its own: it is what keeps presolve on
    // under the debugger, so the debugged run is the same problem the plain
    // run solves. `qp_presolve=no` is how you ask for the unreduced blocks.
    let conic_solve = |p: &pounce_convex::QpProblem,
                       k: &[pounce_convex::ConeSpec],
                       o: &QpOptions|
     -> pounce_convex::QpSolution {
        match debug_hook {
            Some(hook) => {
                let mut h = hook.borrow_mut();
                solve_socp_ipm_debug(p, k, o, &mut *h, backend)
            }
            None => solve_socp_ipm(p, k, o, backend),
        }
    };
    let sol = if qp_opts.max_iter == 0 {
        // `max_iter=0` cannot reach optimality — stop before any solve, the
        // same zero-iteration contract the QP path enforces (pounce#186).
        // Above the presolve arm for the same reason it is on the QP path:
        // presolve can otherwise settle a trivial problem without iterating.
        trivial(pounce_convex::QpStatus::IterationLimit)
    } else if presolve_on {
        // **`presolve_conic`, never `presolve`.** The orthant entry point
        // would hand `dedup_rows` an unprotected row list, and this driver's
        // rows are exactly the shape that breaks it: `extract_socp_with_map`
        // emits each quadratic row's linear part `aᵢ` *verbatim* as SOC rows
        // 0 and 1 of its block, so two quadratic constraints sharing a linear
        // part produce byte-identical rows in different cones.
        // `parallel_signature` hashes on the linear triplets alone, sees a
        // duplicate, and drops one — silently deleting half of one cone. See
        // `crates/pounce-convex/tests/presolve_conic_quadratic_rows.rs`.
        // `presolve_conic` protects every non-orthant row, which is what
        // makes this call safe; §7 of `dev-notes/quadratic-structure-
        // exploitation.md` is the validity table.
        let outcome = {
            let _t = timing.presolve.guard();
            presolve_conic(&qp, &cones)
        };
        match outcome {
            PresolveOutcome::Reduced(ps) => {
                if let Some(trigger) = ps.discarded_infeasibility() {
                    presolve_log.push(format!(
                        "Presolve: discarded an unconfirmed infeasibility claim — \
                         {trigger}; solving normally"
                    ));
                }
                let st = ps.stats();
                if st.reduced_anything() {
                    // No `cap-truncated` suffix here: `presolve_conic` is a
                    // single pass by construction (gh #527's round cap is a
                    // fixpoint notion), so `rounds` is always 1.
                    presolve_log.push(format!(
                        "Presolve: {} → {} vars, {} → {} rows (fixed {}, \
                         free-fixed {}, substituted {}, forcing {}, \
                         dominated {}, tightened {})",
                        st.orig_vars,
                        st.reduced_vars,
                        st.orig_rows,
                        st.reduced_rows,
                        st.fixed_vars,
                        st.free_cols_fixed,
                        st.free_col_singletons,
                        st.forcing_rows,
                        st.dominated_cols,
                        st.tightened_bounds,
                    ));
                }
                // The reduced cone partition: orthant blocks may shrink or
                // vanish, cone blocks pass through whole (that is what the
                // protection buys). `postsolve` restores `z` at the original
                // row indices, so `con_map`'s `z_row0`/`z_row1` — and hence
                // `recover_socp_duals` below — need no remapping.
                let red_cones = ps.reduced_cones(&cones);
                let red = {
                    let _t = timing.solve.guard();
                    conic_solve(&ps.reduced, &red_cones, &solve_opts())
                };
                // The postsolve lift is presolve's other half.
                let lifted = {
                    let _t = timing.presolve.guard();
                    ps.postsolve(&red)
                };
                // See the twin in `run_convex_qp`.
                let _t = timing.solve.guard();
                let zero = std::time::Duration::ZERO;
                let solve = |p: &pounce_convex::QpProblem, o: &QpOptions| conic_solve(p, &cones, o);
                let (sol, own) = pounce_convex::recheck_presolved(
                    &qp,
                    &cones,
                    &solve_opts(),
                    lifted,
                    zero,
                    solve,
                );
                if own {
                    presolve_log.push(RESOLVED_IN_OWN_UNITS.to_string());
                }
                sol
            }
            PresolveOutcome::Infeasible(trigger) => {
                presolve_log.push(format!("Presolve: proved primal infeasible — {trigger}"));
                trivial(pounce_convex::QpStatus::PrimalInfeasible)
            }
            PresolveOutcome::Unbounded => {
                // See the twin in `run_convex_qp`.
                let check = confirm_unbounded(
                    &qp,
                    |twin| {
                        let _t = timing.presolve.guard();
                        presolve_conic(twin, &cones)
                    },
                    |p, ps| {
                        let _t = timing.solve.guard();
                        let o = solve_opts();
                        let o = feasibility_options(&o, o.time_limit);
                        let reduced_cones = ps.map(|ps| ps.reduced_cones(&cones));
                        solve_socp_ipm(p, reduced_cones.as_deref().unwrap_or(&cones), &o, backend)
                    },
                );
                presolve_log.push(unbounded_check_line(&check));
                check.sol
            }
        }
    } else {
        let _t = timing.solve.guard();
        conic_solve(&qp, &cones, &solve_opts())
    };
    let elapsed = t0.elapsed().as_secs_f64();
    // gh#1182: the same spent-budget rule as `run_convex_qp`.
    let budget_spent = convex_budget_spent(convex_opts.time_limit, t0.elapsed());
    let sol = if budget_spent {
        pounce_convex::QpSolution {
            status: timed_out_unless_verdict(sol.status),
            ..sol
        }
    } else {
        sol
    };

    // The conic path returned no verified KKT point. A convex QCQP is still a
    // valid NLP — the same reasoning `SOCP_REFORM_FLOP_BUDGET` already uses to
    // route expensive-to-reformulate ones to the filter-IPM before solving — so
    // hand it to the NLP path
    // rather than reporting a failure with a working solver one branch away.
    //
    // `NumericalFailure` only. The other non-optimal statuses must NOT reroute:
    // `PrimalInfeasible`/`DualInfeasible` are verdicts the conic solver *did*
    // verify, and `IterationLimit` is the budget the caller asked for — it is
    // also what `max_iter=0` returns, whose zero-iteration contract (pounce#186)
    // requires stopping without a solve.
    //
    // Nothing has been printed yet: this sits above the status line, the `.sol`
    // write and the JSON report, so a rerouted solve emits exactly one verdict.
    if allow_nlp_fallback
        && !budget_spent
        && matches!(sol.status, pounce_convex::QpStatus::NumericalFailure)
        && !budget_refusal_stops_reroute()
    {
        let res = sol.kkt_residuals_conic(&qp, &cones);
        eprintln!(
            "pounce: note: the conic ({}) solve returned no verified KKT point \
             after {} iterations (KKT error {:.2e}); a convex QCQP is also a \
             valid NLP, so it is being re-solved on the general NLP \
             interior-point path. Use solver_selection=socp to see the conic \
             result instead.",
            class.name(),
            sol.iters,
            res.kkt_error(),
        );
        return None;
    }

    // This solve is the one that reports, so what presolve did belongs on the
    // record after all.
    for line in &presolve_log {
        println!("{line}");
    }

    // Polish the answer in the original QCQP's terms (gh#1114): re-fit the
    // multipliers a cone dual maps to only approximately, then take Newton
    // steps on the original KKT system over the active set the solve
    // identified. The conic gap certifies the objective, not `x` or the
    // mapped multipliers to the same digits — measured, the returned
    // `(x, λ)` missed the original stationarity by up to `9e-5` on fixtures
    // reported `SolveSucceeded` with a conic `final_dual_inf` of `1e-12`.
    // `None` for a non-optimal verdict, whose `(y, z)` is a certificate.
    //
    // gh#1182 review: and `None` once `max_wall_time` is spent. The polish is
    // a sequence of Newton factorizations with no deadline of its own, and an
    // unpolished answer reports the conic residuals it actually has.
    let recovery = timing.solution_recovery.guard();
    let polished = if convex_budget_spent(convex_opts.time_limit, t0.elapsed()) {
        None
    } else {
        pounce_cli::qcqp_polish::polish_qcqp(&qp, &cones, &con_map, &sol, qp_opts.tol, &backend)
    };
    recovery.stop();
    // A polished point that still misses the KKT conditions is not
    // reported as cleanly converged without a word (PR #1120 review): the
    // status is the conic solver's verdict on the conic problem, and stands,
    // but the caller is told the original problem's multipliers are not
    // that accurate.
    if let Some(p) = polished.as_ref().filter(|p| p.misses_tol(qp_opts.tol)) {
        eprintln!(
            "pounce: warning: the {} conic solve's point misses the original \
             problem's KKT conditions after polishing (primal {:.2e}, dual \
             {:.2e} against an objective-gradient scale of {:.2e}, \
             complementarity {:.2e}; tol {:.0e}); its multipliers may be \
             inaccurate. solver_selection=nlp solves the model on the general \
             NLP path instead.",
            class.name(),
            p.residuals.primal_infeasibility,
            p.residuals.dual_infeasibility,
            p.dual_scale,
            p.residuals.complementarity,
            qp_opts.tol,
        );
    }
    let sol = match &polished {
        Some(p) => pounce_convex::QpSolution {
            x: p.x.clone(),
            obj: p.obj,
            ..sol
        },
        None => sol,
    };

    // As in `run_convex_qp`: the point the caller gets, beside the solver's.
    let honored = {
        let (lb, ub) = pounce_cli::qp_extract::declared_box(prob);
        console.honored(&sol, &qp, &lb, &ub)
    };
    let reported = honored.as_ref().unwrap_or(&sol);
    let reported_obj = sign * reported.obj + obj_const;

    let (msg, ok, srn) = convex_status_report(sol.status);
    println!(
        "POUNCE ({} conic IPM, pounce-convex): {msg}  obj={reported_obj:.8}  iters={}  ({elapsed:.3}s)",
        class.name(),
        sol.iters,
    );

    // Final KKT residuals from pounce-convex; reused for both the Ipopt-style
    // summary block and the JSON report below.
    // Cone-aware: the quadratic rows became SOC blocks, whose individual rows
    // legitimately violate `Gx ≤ h` at a perfectly feasible point, so the
    // orthant-only `kkt_residuals` reported a large bogus constraint violation
    // and NLP error for a solved problem (pounce#209).
    //
    // A polished solve reports the original problem's residuals instead: the
    // conic ones are measured on the cone duals, whose misalignment they
    // cannot see (gh#1114), and at a point the polish has since moved.
    let res = match &polished {
        Some(p) => pounce_convex::QpResiduals {
            primal_infeasibility: p.residuals.primal_infeasibility,
            bound_violation: p.residuals.bound_violation,
            dual_infeasibility: p.residuals.dual_infeasibility,
            complementarity: p.residuals.complementarity,
        },
        None => sol.kkt_residuals_conic(&qp, &cones),
    };
    // Declared-model numbers for reporting, as on the QP path above: `qp`
    // carries the `bound_relax_factor` widening, so measuring against it
    // understates how far the returned point sits outside the model the
    // caller wrote. `res` still drives every solver decision.
    // Measured at the point the caller gets, for the same reason as there.
    let reported_res = pounce_cli::qp_extract::declared_residuals_socp(prob, reported, bound_relax)
        .or_else(|| honored.as_ref().map(|h| h.kkt_residuals_conic(&qp, &cones)));
    // Ipopt-style summary so the objective/iteration count are scrapable by
    // consumers that parse Ipopt's end-of-run block (see print_convex_summary).
    print::print_convex_summary(
        sol.iters,
        reported_obj,
        res.primal_infeasibility,
        res.dual_infeasibility,
        res.complementarity,
        res.kkt_error(),
        // Ipopt's `Variable bound violation`, measured against the box the
        // caller declared when a widening was applied and against the solved
        // box otherwise — where the two are the same object, so it is one
        // measurement either way and never a stand-in for one. This arm
        // printed a hardcoded `0.0` here until gh#900, which is the right
        // number on an unwidened solve and a false reassurance on the class
        // the line exists for.
        reported_res
            .map(|d| d.bound_violation)
            .unwrap_or(res.bound_violation),
        reported_res
            .filter(|_| bound_relax.active())
            .map(|d| d.primal_infeasibility),
    );

    // Per-constraint duals, mapped from the cone multipliers back to `.nl`
    // constraint order — from the polish when there is one (gh#1114), whose
    // quadratic-row multipliers are the original problem's; otherwise
    // best-effort for the quadratic rows (see `recover_socp_duals`).
    let recovery = timing.solution_recovery.guard();
    let lambda = match &polished {
        Some(p) => p.constraint_duals(prob, &con_map),
        None => pounce_cli::qp_extract::recover_socp_duals(prob, &con_map, &sol.y, &sol.z),
    };

    // Bound multipliers (`ipopt_zL_out`/`ipopt_zU_out`). As on the QP path the
    // variable bounds live in the solver's explicit box — outside the cone
    // partition, which covers only the linear-inequality rows and the SOC
    // blocks — so they come back in `sol.z_lb`/`z_ub`. `sign` restores the
    // user objective sense and the Ipopt output convention is
    // `ipopt_zL_out = +z_l`, `ipopt_zU_out = −z_u` (gh #296).
    let (z_lb_raw, z_ub_raw) = match &polished {
        Some(p) => (p.z_lb.clone(), p.z_ub.clone()),
        None => pounce_cli::qp_extract::recover_bound_mults(prob, &sol),
    };
    let z_l_suffix: Vec<f64> = z_lb_raw.iter().map(|&z| sign * z).collect();
    let z_u_suffix: Vec<f64> = z_ub_raw.iter().map(|&z| -sign * z).collect();
    let socp_bound_suffixes = [
        nl_writer::SolSuffix {
            name: "ipopt_zL_out".to_string(),
            target: nl_writer::SolSuffixTarget::Var,
            values: nl_writer::SolSuffixValues::Real(z_l_suffix),
        },
        nl_writer::SolSuffix {
            name: "ipopt_zU_out".to_string(),
            target: nl_writer::SolSuffixTarget::Var,
            values: nl_writer::SolSuffixValues::Real(z_u_suffix),
        },
    ];
    recovery.stop();

    // The end-of-run verdict, in the shape the NLP path emits it (gh #767);
    // see the same call in `run_convex_qp` for the placement.
    timing.overall_alg.end();
    print_convex_verdict(console, sol.status, &timing);

    if let Some(path) = sol_path {
        let payload = nl_writer::SolutionFile {
            message: &format!("POUNCE {} conic IPM (pounce-convex): {msg}", class.name()),
            x: &reported.x,
            mult_g: &lambda,
            solve_result_num: srn,
            suffixes: &socp_bound_suffixes,
        };
        // Log a `.sol` write failure but do not early-return a distinct exit
        // code: the NLP path (main.rs:1091-1093) only logs, and under `-AMPL`
        // the final exit must still follow the solve-outcome contract.
        if let Err(e) = nl_writer::write_sol_file(path, &payload) {
            eprintln!("pounce: failed to write {}: {e}", path.display());
        }
    }

    if let Some((json_path, detail, input)) = json_cfg {
        let mut builder = ReportBuilder::new(detail, input);
        builder.problem.n_variables = qp.n as _;
        builder.problem.n_constraints = lambda.len() as _;
        builder.problem.n_objectives = 1;
        builder.problem.minimize = prob.minimize;
        builder.solution.engine = "cvx-qcqp".to_string();
        builder.solution.status = convex_ars(sol.status);
        builder.solution.solve_result_num = srn;
        builder.solution.objective = reported_obj;
        builder.solution.x = reported.x.clone();
        builder.solution.lambda = lambda.clone();
        builder.stats.iteration_count = sol.iters as _;
        builder.stats.final_objective = reported_obj;
        note_integer_relaxation(&mut builder.stats);
        note_derivative_check(&mut builder.stats);
        builder.stats.total_wallclock_time_secs = elapsed;
        builder.stats.final_constr_viol = res.primal_infeasibility;
        builder.stats.final_dual_inf = res.dual_infeasibility;
        builder.stats.final_compl = res.complementarity;
        builder.stats.final_kkt_error = res.kkt_error();
        // How far outside the model AS DECLARED the returned point sits —
        // `final_constr_viol` measures the `bound_relax_factor`-widened model
        // the solver was handed, which understates it by the widening.
        //
        // gh#987 item 4: with no widening applied the model handed to the
        // solver IS the model as declared, so the violation `res` measured
        // (on the extracted rows, in the caller's units) is the declared
        // one. It used to read NaN there -- the common case -- so the
        // field that exists to say "how far outside your model" said
        // nothing on the solves where the answer is simplest.
        builder.stats.final_declared_constr_viol = reported_res
            .map(|d| d.primal_infeasibility)
            .unwrap_or(res.primal_infeasibility);
        // Unconditional, unlike the line above: this is a summary *row*, not a
        // warning that only fires when a widening moved the answer, so it
        // carries a real number on every solve.
        builder.stats.final_declared_box_viol = reported_res
            .map(|d| d.bound_violation)
            .unwrap_or(res.bound_violation);
        if matches!(detail, ReportDetail::Full) {
            builder.iterations = sol
                .iterates
                .iter()
                .map(|it| IterRecord {
                    iter: it.iter as _,
                    objective: it.objective,
                    inf_pr: it.primal_infeasibility,
                    inf_pr_internal: it.primal_infeasibility,
                    inf_du: it.dual_infeasibility,
                    mu: it.mu,
                    alpha_primal: it.alpha_primal,
                    alpha_dual: it.alpha_dual,
                    ..IterRecord::default()
                })
                .collect();
        }
        let report = builder.finish();
        if let Err(e) = write_report_file(json_path, &report) {
            eprintln!(
                "pounce: failed to write JSON report to {}: {e}",
                json_path.display()
            );
        } else {
            eprintln!("pounce: wrote {}", json_path.display());
        }
    }

    Some(convex_exit_code(ok, ampl))
}

/// Process exit code for the convex (LP/QP/SOCP) solver paths, honoring the
/// AMPL solver-protocol contract. In `-AMPL` mode the termination is conveyed
/// through the `.sol` file's `solve_result_num`, so the process exits 0 for
/// any non-fatal solve outcome (infeasible, unbounded, iteration limit) just
/// as the NLP path does (main.rs:1103-1118) — a non-zero exit makes Pyomo /
/// the ASL interface raise `ApplicationError` and never read the `.sol`.
/// Genuine startup failures (bad `.nl`/option, unextractable problem) returned
/// non-zero earlier, before any solve, so reaching here in `-AMPL` mode means a
/// verdict was produced. Outside AMPL mode, an unsuccessful solve exits 1.
fn convex_exit_code(ok: bool, ampl: bool) -> ExitCode {
    if ok || ampl {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

/// Translate the CLI's `--dump …` flags into a live `DiagnosticsState`.
/// Returns `Ok(None)` when no `--dump <cat>` was given (the `--dump-dir`
/// / `--dump-format` flags alone don't activate dumping).
fn build_diagnostics(
    dump_specs: &[(String, String)],
    dump_dir: Option<&std::path::PathBuf>,
    dump_format: Option<&str>,
) -> Result<Option<Rc<DiagnosticsState>>, String> {
    if dump_specs.is_empty() {
        if dump_dir.is_some() || dump_format.is_some() {
            return Err(
                "--dump-dir / --dump-format require at least one --dump <cat>[:spec]".to_string(),
            );
        }
        return Ok(None);
    }

    let dump_dir = dump_dir.cloned().unwrap_or_else(|| {
        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        std::path::PathBuf::from(format!("pounce-dump-{secs}"))
    });

    let format = match dump_format {
        Some(f) => DumpFormat::parse(f)?,
        None => DumpFormat::Jsonl,
    };

    let mut config = DiagnosticsConfig::new(dump_dir);
    config.format = format;
    for (cat_str, spec_str) in dump_specs {
        let cat = DiagCategory::parse(cat_str)?;
        if cat == DiagCategory::Iterate {
            // `iterate:` accepts an extra `:summary` / `:full` variant
            // suffix after the iter filter. See parse_iterate_spec.
            let (filter, variant) = pounce_common::diagnostics::parse_iterate_spec(spec_str)?;
            config = config
                .with_category(cat, filter)
                .with_iterate_variant(variant);
        } else if cat == DiagCategory::Kkt {
            // `kkt:` accepts `+L` / `+L+Lvals` suffixes that pick up
            // the LDLᵀ factor's pattern (and optionally values). See
            // parse_kkt_spec.
            let (filter, variant) = pounce_common::diagnostics::parse_kkt_spec(spec_str)?;
            config = config.with_category(cat, filter).with_kkt_variant(variant);
        } else {
            let spec = IterSpec::parse(spec_str)?;
            config = config.with_category(cat, spec);
        }
    }

    let state = DiagnosticsState::new(config)
        .map_err(|e| format!("could not create dump directory: {e}"))?;
    Ok(Some(Rc::new(state)))
}

/// Drop a minimal JSON manifest summarising the run. Lets downstream
/// tools (and humans) join a dump directory back to its CLI args
/// without re-reading the per-iter files.
fn write_diagnostics_manifest(
    diag: &DiagnosticsState,
    problem_desc: &str,
    status: ApplicationReturnStatus,
) {
    let mut cats: Vec<String> = diag
        .config
        .categories
        .iter()
        .map(|(c, s)| format!("\"{}\":\"{:?}\"", c.as_str(), s))
        .collect();
    cats.sort();
    let manifest = format!(
        "{{\n  \"pounce_version\": \"{ver}\",\n  \"git\": \"{git}\",\n  \"problem\": \"{problem}\",\n  \"status\": \"{status:?}\",\n  \"format\": \"{fmt:?}\",\n  \"categories\": {{ {cats} }}\n}}\n",
        ver = env!("CARGO_PKG_VERSION"),
        git = env!("POUNCE_BUILD_GIT"),
        problem = problem_desc,
        fmt = diag.config.format,
        cats = cats.join(", "),
    );
    let _ = diag.write_top_level("manifest.json", &manifest);
}

/// Emit a sibling `timing.json` so dump consumers can correlate
/// per-iter files with the solve's wall-clock budget.
///
/// `overall_alg_secs` is always populated. The
/// `linear_system_*` splits are detailed timers gated on
/// `timing_statistics` (default "no", issue #190), so they read `0.0`
/// unless the run set `timing_statistics yes` (or
/// `print_timing_statistics yes`, which implies it).
fn write_diagnostics_timing(diag: &DiagnosticsState, app: &IpoptApplication) {
    let t = app.timing_stats();
    let body = format!(
        "{{\n  \"overall_alg_secs\": {a:.6},\n  \"linear_system_factorization_secs\": {f:.6},\n  \"linear_system_back_solve_secs\": {b:.6}\n}}\n",
        a = t.overall_alg.total_wallclock_time(),
        f = t.linear_system_factorization.total_wallclock_time(),
        b = t.linear_system_back_solve.total_wallclock_time(),
    );
    let _ = diag.write_top_level("timing.json", &body);
}

/// `--cite` output: the papers/software a user should cite when
/// publishing pounce results. Always lists the static core (pounce +
/// Wächter-Biegler); when `--cite <report.json>` supplies a solve
/// report, adds solve-aware extras for features the run used. `--bibtex`
/// switches the rendering to BibTeX. See [`pounce_cli::citations`].
fn run_cite(args: &Args) -> ExitCode {
    let report = match &args.cite_report {
        Some(path) => {
            let text = match std::fs::read_to_string(path) {
                Ok(t) => t,
                Err(e) => {
                    eprintln!("pounce: failed to read {}: {e}", path.display());
                    return ExitCode::from(2);
                }
            };
            match serde_json::from_str::<pounce_cli::solve_report::SolveReport>(&text) {
                Ok(r) => Some(r),
                Err(e) => {
                    eprintln!(
                        "pounce: {} is not a valid solve report: {e}",
                        path.display()
                    );
                    // Common mistake: passing the model (`.nl`) instead of a
                    // solve-report JSON. `--cite` takes the report produced by
                    // a prior solve (`--json-output out.json`), not the model;
                    // bare `pounce --cite` prints the static core with no run.
                    if path.extension().and_then(|e| e.to_str()) == Some("nl") {
                        eprintln!(
                            "pounce: --cite expects a solve-report JSON, not a model file. \
                             Run `pounce {} --json-output report.json` first, then \
                             `pounce --cite report.json` — or use bare `pounce --cite` for the core citations.",
                            path.display()
                        );
                    }
                    return ExitCode::from(2);
                }
            }
        }
        None => None,
    };

    let selected = pounce_cli::citations::select(report.as_ref());
    if args.cite_bibtex {
        print!("{}", pounce_cli::citations::render_bibtex(&selected));
    } else {
        print!("{}", pounce_cli::citations::render_human(&selected));
    }
    ExitCode::SUCCESS
}

/// `--about` output: version, build provenance, compiled-in features,
/// available linear-solver backends, and runtime paths. Intended for
/// bug reports — every field that distinguishes one build from another
/// should appear here.
fn print_about() {
    let pkg_ver = env!("CARGO_PKG_VERSION");
    let git = env!("POUNCE_BUILD_GIT");
    let when = env!("POUNCE_BUILD_TIME");
    let profile = env!("POUNCE_BUILD_PROFILE");
    let target = env!("POUNCE_BUILD_TARGET");
    let host = env!("POUNCE_BUILD_HOST");
    let rustc = env!("POUNCE_BUILD_RUSTC");

    println!("pounce {pkg_ver} (commit {git}, built {when})");
    println!();
    println!("Build:");
    println!("  profile:        {profile}");
    println!("  target:         {target}");
    if host != target {
        println!("  host:           {host}");
    }
    println!("  rustc:          {rustc}");
    println!();

    println!("Features:");
    #[cfg(feature = "ma57")]
    println!("  ma57:           enabled");
    #[cfg(not(feature = "ma57"))]
    println!("  ma57:           disabled (rebuild with --features ma57 to enable HSL MA57)");
    println!();

    println!("Linear solvers:");
    println!("  feral           FERAL pure-Rust sparse LDL^T  (always built-in)");
    #[cfg(feature = "ma57")]
    println!("  ma57            HSL MA57 via libcoinhsl       (compiled in)");
    #[cfg(not(feature = "ma57"))]
    println!(
        "  ma57            HSL MA57 via libcoinhsl       (not compiled; resolves to FERAL at runtime)"
    );
    println!();

    println!("Runtime paths:");
    match std::env::current_exe() {
        Ok(p) => println!("  executable:     {}", p.display()),
        Err(e) => println!("  executable:     <unknown: {e}>"),
    }
    match std::env::current_dir() {
        Ok(p) => println!("  cwd:            {}", p.display()),
        Err(e) => println!("  cwd:            <unknown: {e}>"),
    }
    println!();

    println!("Report bugs at {}/issues", env!("CARGO_PKG_REPOSITORY"));
}

/// Read a block-structure declaration: `n m` on the first line, then `n`
/// variable block ids and `m` constraint block ids, whitespace-separated and
/// negative for the shared ones.
fn read_block_structure(path: &str) -> Result<(Vec<i32>, Vec<i32>), String> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let mut it = text.split_ascii_whitespace();
    let mut next = |what: &str| -> Result<i64, String> {
        it.next()
            .ok_or_else(|| format!("file ends before {what}"))?
            .parse::<i64>()
            .map_err(|e| format!("{what}: {e}"))
    };
    // Both counts are read before either list, so a corrupt header must not
    // become an allocation: a negative is refused and the reserve is capped.
    // The loops below are the real bound -- they stop at the end of the file.
    let count = |v: i64, what: &str| -> Result<usize, String> {
        usize::try_from(v).map_err(|_| format!("{what} is negative: {v}"))
    };
    let n = count(next("the variable count")?, "the variable count")?;
    let m = count(next("the constraint count")?, "the constraint count")?;
    let reserve = |k: usize| k.min(1 << 20);
    let mut vars = Vec::with_capacity(reserve(n));
    for _ in 0..n {
        vars.push(next("a variable label")? as i32);
    }
    let mut cons = Vec::with_capacity(reserve(m));
    for _ in 0..m {
        cons.push(next("a constraint label")? as i32);
    }
    if it.next().is_some() {
        return Err(format!("more labels than the declared {n} + {m}"));
    }
    Ok((vars, cons))
}

/// Default backend factory used by the restoration sub-IPM. Mirrors
/// the `default_backend_factory` in `pounce-algorithm`: FERAL is the
/// shipping default, with MA57 available behind the `ma57` cargo
/// feature. The `feral_cfg` argument carries the `feral_*` extension
/// options (cascade-break / FMA / iterative-refinement) captured from
/// the application's options list, so per-problem `.opt` overrides
/// flow into the resto sub-IPM as well; `ma57_cfg` does the same for the
/// `ma57_*` options, read under the `"resto."` prefix by the caller.
///
/// Both arguments are snapshots. `ma57_cfg` used to be absent, which is
/// gh#825: this arm called `Ma57SolverInterface::new()` and every
/// `ma57_*` option a user set was accepted and then discarded, with no
/// warning and no observable effect on the solve.
///
/// `sink` is the application's restoration summary sink; the FERAL arms
/// record into it (MA57 does not self-instrument).
fn default_backend_factory(
    feral_cfg: pounce_feral::FeralConfig,
    ma57_cfg: Ma57Config,
    sink: std::sync::Arc<std::sync::Mutex<pounce_linsol::summary::LinearSolverSummary>>,
) -> LinearBackendFactory {
    Box::new(
        move |choice: LinearSolverChoice| -> Box<dyn SparseSymLinearSolverInterface> {
            match choice {
                LinearSolverChoice::Feral => Box::new(
                    pounce_feral::FeralSolverInterface::with_config(feral_cfg.clone())
                        .with_summary_sink(std::sync::Arc::clone(&sink)),
                ),
                LinearSolverChoice::Ma57 => {
                    #[cfg(feature = "ma57")]
                    {
                        Box::new(pounce_hsl::Ma57SolverInterface::with_options(
                            *ma57_cfg.options(),
                        ))
                    }
                    #[cfg(not(feature = "ma57"))]
                    {
                        let _ = &ma57_cfg;
                        Box::new(
                            pounce_feral::FeralSolverInterface::with_config(feral_cfg.clone())
                                .with_summary_sink(std::sync::Arc::clone(&sink)),
                        )
                    }
                }
            }
        },
    )
}

#[cfg(test)]
mod block_structure_file_tests {
    use super::read_block_structure;

    /// A scratch file that removes itself, so the tests leave nothing behind.
    /// No `tempfile` crate: this workspace depends on none, and one test
    /// helper is not the reason to add one.
    struct Scratch(std::path::PathBuf);

    impl Scratch {
        fn new(tag: &str, text: &str) -> Self {
            // The sequence number, not the clock, is what makes this unique:
            // the clock has microsecond granularity and `#[test]`s are
            // parallel threads of one process. See the same helper's note in
            // `pounce-common::diagnostics`.
            static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let p = std::env::temp_dir().join(format!(
                "pounce-blocks-{}-{}-{}-{tag}.txt",
                std::process::id(),
                SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos())
                    .unwrap_or(0),
            ));
            std::fs::write(&p, text).unwrap();
            Self(p)
        }

        fn path(&self) -> &str {
            self.0.to_str().unwrap()
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// The shape `gen_scopf.py` writes: counts, then the variable labels, then
    /// the constraint labels, with `-1` for the shared ones.
    #[test]
    fn a_well_formed_declaration_round_trips() {
        let f = Scratch::new("ok", "4 3\n0 0 -1 1\n0 1 -1\n");
        let (vars, cons) = read_block_structure(f.path()).unwrap();
        assert_eq!(vars, vec![0, 0, -1, 1]);
        assert_eq!(cons, vec![0, 1, -1]);
    }

    /// Both counts are read before either list, so a corrupt header would
    /// otherwise reach `Vec::with_capacity` as a reserve request. A negative
    /// count is refused by name, and an absurd one must fail by running out of
    /// file rather than by trying to allocate for it.
    #[test]
    fn a_corrupt_header_is_refused_without_allocating_for_it() {
        let f = Scratch::new("neg", "-1 3\n");
        let e = read_block_structure(f.path()).unwrap_err();
        assert!(e.contains("negative"), "{e}");

        let f = Scratch::new("huge", "1000000000000 1\n0 0\n");
        let e = read_block_structure(f.path()).unwrap_err();
        assert!(e.contains("file ends before"), "{e}");
    }

    /// A file with more labels than it declared is a mislabelling waiting to
    /// happen, not something to truncate silently.
    #[test]
    fn extra_labels_are_an_error() {
        let f = Scratch::new("extra", "2 1\n0 1\n-1 7\n");
        let e = read_block_structure(f.path()).unwrap_err();
        assert!(e.contains("more labels"), "{e}");
    }
}

#[cfg(test)]
mod convex_status_tests {
    use super::{convex_status_report, qp_status_to_ars};
    use pounce_convex::QpStatus;
    use pounce_nlp::return_codes::ApplicationReturnStatus;

    /// Code review 2026-06 item M20: the reduced-accuracy convex status
    /// (`OptimalInaccurate`) must surface to the user as a *distinct* outcome —
    /// not silently folded into a clean `Optimal`. It maps to AMPL
    /// `solve_result_num` 1 (Ipopt's own code for an accepted reduced-accuracy
    /// solve) with a distinct message, and onto the NLP-side
    /// `SolvedToAcceptableLevel` status, so callers reading either the `.sol`
    /// terminal line or the JSON report can tell it apart from a full-accuracy
    /// solve.
    ///
    /// The code moved out of the 100 band in gh #591 — see
    /// `pounce_solve_report::status_to_solve_result_num` — and must agree with
    /// the NLP path, which reports the same status.
    #[test]
    fn optimal_inaccurate_is_distinct_from_optimal() {
        let (msg, ok, srn) = convex_status_report(QpStatus::OptimalInaccurate);
        assert_eq!(
            srn,
            pounce_cli::solve_report::status_to_solve_result_num(
                ApplicationReturnStatus::SolvedToAcceptableLevel
            ),
            "the convex and NLP paths must report one code for one status",
        );
        assert_eq!(
            srn, 1,
            "Ipopt's code for an accepted reduced-accuracy solve"
        );
        assert!(ok, "a reduced-accuracy solve is still a usable success");
        assert!(
            msg.contains("acceptable"),
            "message should signal reduced accuracy, got {msg:?}"
        );

        let (opt_msg, _, opt_srn) = convex_status_report(QpStatus::Optimal);
        assert_eq!(opt_srn, 0);
        assert_ne!(
            srn, opt_srn,
            "OptimalInaccurate must not share Optimal's solve_result_num"
        );
        assert_ne!(msg, opt_msg, "the two must read differently to the user");

        // And on the NLP-side status vocabulary used by the JSON report.
        assert_eq!(
            qp_status_to_ars(QpStatus::OptimalInaccurate),
            ApplicationReturnStatus::SolvedToAcceptableLevel
        );
        assert_eq!(
            qp_status_to_ars(QpStatus::Optimal),
            ApplicationReturnStatus::SolveSucceeded
        );
    }

    /// A declined convex attempt is charged against the wall-clock budget, so
    /// the NLP solve that takes over cannot start a second full one.
    ///
    /// Built on a real `IpoptApplication` rather than a bare `OptionsList`
    /// because the two ways this write can silently do nothing — the option's
    /// *strict* lower bound of zero, and the clobber flag on the stored value —
    /// both live in the registration that only the real one carries.
    #[test]
    fn a_declined_convex_attempt_is_charged_against_the_wall_budget() {
        use std::time::Duration;

        let mut app = super::IpoptApplication::new();
        app.options_mut()
            .set_numeric_value("max_wall_time", 60.0, true, false)
            .unwrap();

        super::charge_wall_budget(app.options_mut(), Duration::from_secs_f64(55.0));
        let (left, set) = app
            .options()
            .get_numeric_value("max_wall_time", "")
            .unwrap();
        assert!(set, "the option must still read as explicitly set");
        assert!(
            (left - 5.0).abs() < 1e-9,
            "60s budget minus a 55s attempt must leave 5s, got {left}"
        );

        // A budget spent outright must not silently write back as the full
        // budget: `max_wall_time` is registered with a strict lower bound, so a
        // literal 0.0 would be rejected and leave 5s standing.
        super::charge_wall_budget(app.options_mut(), Duration::from_secs_f64(600.0));
        let (gone, _) = app
            .options()
            .get_numeric_value("max_wall_time", "")
            .unwrap();
        assert!(
            gone > 0.0 && gone < 1e-6,
            "an exhausted budget must store as positive-but-spent, got {gone}"
        );
    }

    /// The other half: an *unset* budget is left alone. `1e6` is the
    /// effectively-unbounded default, and rewriting it would both say nothing
    /// new and make the option read as user-chosen downstream.
    #[test]
    fn an_unset_wall_budget_is_not_rewritten() {
        use std::time::Duration;

        let mut app = super::IpoptApplication::new();
        let (before, set_before) = app
            .options()
            .get_numeric_value("max_wall_time", "")
            .unwrap();
        assert!(!set_before, "precondition: the option starts unset");

        super::charge_wall_budget(app.options_mut(), Duration::from_secs_f64(3.2));
        let (after, set_after) = app
            .options()
            .get_numeric_value("max_wall_time", "")
            .unwrap();
        assert_eq!(after, before);
        assert!(
            !set_after,
            "an untouched budget must not read as explicitly set"
        );
    }

    /// gh #1337: the `.sol` code the convex path writes must be the one the
    /// JSON report carries for the same solve, which comes from
    /// `status_to_solve_result_num(qp_status_to_ars(..))`. The two were
    /// separate tables and drifted when the shared one moved to Ipopt's
    /// codes.
    #[test]
    fn convex_sol_code_agrees_with_the_report_code() {
        for s in [
            QpStatus::Optimal,
            QpStatus::OptimalInaccurate,
            QpStatus::PrimalInfeasible,
            QpStatus::DualInfeasible,
            QpStatus::IterationLimit,
            QpStatus::TimeLimit,
            QpStatus::NumericalFailure,
        ] {
            let (_, _, srn) = convex_status_report(s);
            assert_eq!(
                srn,
                pounce_cli::solve_report::status_to_solve_result_num(qp_status_to_ars(s)),
                "{s:?}",
            );
        }
    }

    #[test]
    fn time_limit_maps_to_wall_clock_status() {
        let (msg, ok, srn) = convex_status_report(QpStatus::TimeLimit);
        assert_eq!(msg, "Maximum wallclock time exceeded.");
        assert!(!ok);
        // Ipopt's `WALLTIME_EXCEEDED` (gh #1337).
        assert_eq!(srn, 402);
        assert_eq!(
            qp_status_to_ars(QpStatus::TimeLimit),
            ApplicationReturnStatus::MaximumWallTimeExceeded
        );
    }
}

/// gh#1182: the spent-budget rule that stands the convex→NLP reroutes down.
/// Each branch of both helpers is taken; the CLI test
/// `issue_1182_convex_wall_time.rs` drives them end to end.
#[cfg(test)]
mod convex_budget_tests {
    use super::{ConvexNext, convex_budget_spent, convex_qp_next_step, timed_out_unless_verdict};
    use pounce_cli::dispatch::ProblemClass;
    use pounce_convex::QpStatus;
    use std::time::Duration;

    const ALL: [QpStatus; 7] = [
        QpStatus::Optimal,
        QpStatus::OptimalInaccurate,
        QpStatus::PrimalInfeasible,
        QpStatus::DualInfeasible,
        QpStatus::IterationLimit,
        QpStatus::TimeLimit,
        QpStatus::NumericalFailure,
    ];
    const LIMIT: Option<Duration> = Some(Duration::from_secs(30));
    const LEFT: Duration = Duration::from_secs(10);
    const SPENT: Duration = Duration::from_millis(42_750);

    #[test]
    fn no_limit_is_never_spent() {
        assert!(!convex_budget_spent(None, Duration::from_secs(1_000_000)));
    }

    #[test]
    fn spent_means_at_or_past_the_limit() {
        assert!(!convex_budget_spent(LIMIT, Duration::from_secs(29)));
        assert!(convex_budget_spent(LIMIT, Duration::from_secs(30)));
        assert!(convex_budget_spent(LIMIT, SPENT));
        assert!(convex_budget_spent(Some(Duration::ZERO), Duration::ZERO));
    }

    /// A status that concluded nothing becomes `TimeLimit`; a conclusion the
    /// solve reached outranks the clock, the rule `pounce_convex`'s
    /// `mark_timed_out` applies inside the solver.
    #[test]
    fn only_a_non_verdict_becomes_a_time_limit() {
        for status in ALL {
            let want = match status {
                QpStatus::IterationLimit | QpStatus::NumericalFailure => QpStatus::TimeLimit,
                other => other,
            };
            assert_eq!(timed_out_unless_verdict(status), want, "{status:?}");
        }
    }

    /// The issue's own case (`rmatr200-p5`): `OptimalInaccurate` returned
    /// after the deadline. It rerouted before gh#1182 and reports now, as
    /// itself.
    #[test]
    fn a_verdict_past_the_deadline_reports_instead_of_rerouting() {
        for class in [ProblemClass::Lp, ProblemClass::ConvexQp] {
            assert_eq!(
                convex_qp_next_step(class, QpStatus::OptimalInaccurate, true, LIMIT, SPENT),
                ConvexNext::Report(QpStatus::OptimalInaccurate),
                "{class:?}"
            );
        }
    }

    /// A non-verdict made stale by the clock (the solver returned before the
    /// deadline, postsolve carried the run past it) reports as `TimeLimit`.
    #[test]
    fn a_stale_non_verdict_past_the_deadline_reports_a_time_limit() {
        for status in [QpStatus::IterationLimit, QpStatus::NumericalFailure] {
            assert_eq!(
                convex_qp_next_step(ProblemClass::Lp, status, true, LIMIT, SPENT),
                ConvexNext::Report(QpStatus::TimeLimit),
                "{status:?}"
            );
        }
    }

    /// No status reroutes once the budget is spent, whatever the class or
    /// the caller's permission.
    #[test]
    fn nothing_reroutes_with_the_budget_spent() {
        for status in ALL {
            for allow in [true, false] {
                assert_ne!(
                    convex_qp_next_step(ProblemClass::Lp, status, allow, LIMIT, SPENT),
                    ConvexNext::Reroute,
                    "{status:?} allow={allow}"
                );
            }
        }
    }

    /// With budget left the decision is exactly gh #535's, statuses
    /// unchanged: the three uncertified exits reroute, the rest report as
    /// themselves. A missing limit behaves the same.
    #[test]
    fn with_budget_left_the_gh535_gate_decides() {
        for limit in [LIMIT, None] {
            for status in ALL {
                let want = if matches!(
                    status,
                    QpStatus::OptimalInaccurate
                        | QpStatus::IterationLimit
                        | QpStatus::NumericalFailure
                ) {
                    ConvexNext::Reroute
                } else {
                    ConvexNext::Report(status)
                };
                assert_eq!(
                    convex_qp_next_step(ProblemClass::Lp, status, true, limit, LEFT),
                    want,
                    "{status:?} limit={limit:?}"
                );
                assert_eq!(
                    convex_qp_next_step(ProblemClass::Lp, status, false, limit, LEFT),
                    ConvexNext::Report(status),
                    "{status:?}: a disallowed fallback reports"
                );
            }
        }
    }
}

#[cfg(test)]
mod lp_nlp_fallback_tests {
    use super::lp_declines_to_nlp;
    use pounce_cli::dispatch::ProblemClass;
    use pounce_convex::QpStatus;

    const ALL_STATUSES: [QpStatus; 7] = [
        QpStatus::Optimal,
        QpStatus::OptimalInaccurate,
        QpStatus::PrimalInfeasible,
        QpStatus::DualInfeasible,
        QpStatus::IterationLimit,
        QpStatus::TimeLimit,
        QpStatus::NumericalFailure,
    ];

    /// gh #535: the statuses that mean "the convex solve produced no
    /// certificate" are what hands an LP to the NLP path. `OptimalInaccurate`
    /// is the NETLIB `gen`/`gen1` exit (199 of 200 iterations, primal residual
    /// 1.4e-7 against `tol = 1e-8`); `IterationLimit` is the same stall when
    /// the reduced-accuracy band is missed too; `NumericalFailure` (gh #724)
    /// is the post-solve verification refusing the point outright, which is a
    /// stronger statement of the same thing and not a weaker one.
    #[test]
    fn an_uncertified_lp_is_handed_to_the_nlp_path() {
        for status in [
            QpStatus::OptimalInaccurate,
            QpStatus::IterationLimit,
            QpStatus::NumericalFailure,
        ] {
            assert!(
                lp_declines_to_nlp(ProblemClass::Lp, status, true),
                "{status:?} on an LP must reroute"
            );
        }
    }

    /// A certified result is the answer — there is nothing for a second solve
    /// to improve, and running one would double the cost of every LP.
    #[test]
    fn a_certified_lp_is_never_rerouted() {
        assert!(!lp_declines_to_nlp(
            ProblemClass::Lp,
            QpStatus::Optimal,
            true
        ));
    }

    /// `PrimalInfeasible` / `DualInfeasible` are verdicts the convex solver
    /// *verified*. Rerouting them would let a second solve overwrite a proof
    /// with a numerical opinion — the same reason `run_convex_socp` reroutes
    /// only `NumericalFailure` and not these.
    #[test]
    fn verified_verdicts_stand() {
        for status in [QpStatus::PrimalInfeasible, QpStatus::DualInfeasible] {
            assert!(
                !lp_declines_to_nlp(ProblemClass::Lp, status, true),
                "{status:?} must not reroute"
            );
        }
    }

    /// gh #724: the LP gate and the SOCP gate must agree about what an
    /// uncertified convex result means. `run_convex_socp` reroutes exactly
    /// `NumericalFailure`; if the LP gate excludes it, the same failure to
    /// verify is a fallback on one path and a final `InternalError` on the
    /// other. This is the assertion that was inverted before gh #724, so it is
    /// stated as the invariant rather than as one more status in a list.
    #[test]
    fn an_unverified_convex_result_reroutes_on_the_lp_path_as_it_does_on_the_conic_one() {
        assert!(
            lp_declines_to_nlp(ProblemClass::Lp, QpStatus::NumericalFailure, true),
            "NumericalFailure is what the conic path reroutes on; the LP path \
             must not report it as the last word"
        );
    }

    /// A wall-clock budget is a budget, exactly as `max_iter` is: `TimeLimit`
    /// is the answer to the question the user asked. Rerouting it would launch
    /// a *second*, unbudgeted solve on a problem whose whole point was to stop
    /// — the fallback would double the time limit it was told to respect.
    #[test]
    fn a_spent_time_budget_is_not_a_reason_to_solve_again() {
        assert!(!lp_declines_to_nlp(
            ProblemClass::Lp,
            QpStatus::TimeLimit,
            true
        ));
    }

    /// gh #535 scoped the fallback to `P = 0` because a convex QP that stalls
    /// was "a different and unmeasured population". It has been measured
    /// since: `scaled_feasible_a` is a convex QP with 20 orders of Jacobian
    /// spread on which the convex arm needs 3596 iterations and the NLP arm
    /// 22, and the convex arm emits the gh #293 scaling warning on it before
    /// returning `IterationLimit`. So `ConvexQp` reroutes too.
    ///
    /// `ConvexQcqp` deliberately does NOT: the conic arm has its own failure
    /// modes and no measurement behind it, which is the same reason `Lp` was
    /// alone to begin with. Widen it when there is a fixture that says so.
    #[test]
    fn only_the_convex_qp_classes_reroute() {
        assert!(lp_declines_to_nlp(
            ProblemClass::ConvexQp,
            QpStatus::IterationLimit,
            true
        ));
        for class in [
            ProblemClass::ConvexQcqp,
            ProblemClass::NonconvexQp,
            ProblemClass::Nlp,
        ] {
            for status in ALL_STATUSES {
                assert!(
                    !lp_declines_to_nlp(class, status, true),
                    "{class:?}/{status:?} must not reroute"
                );
            }
        }
    }

    /// The caller's gate wins outright: an explicitly named engine, a user-set
    /// `max_iter` (including the `max_iter=0` zero-iteration contract,
    /// pounce#186) or an attached debugger clears it, and then nothing
    /// reroutes.
    #[test]
    fn the_callers_gate_suppresses_every_case() {
        for class in [ProblemClass::Lp, ProblemClass::ConvexQp] {
            for status in ALL_STATUSES {
                assert!(
                    !lp_declines_to_nlp(class, status, false),
                    "{class:?}/{status:?} must not reroute when the caller declines"
                );
            }
        }
    }
}

/// gh #1183: which candidate of the LP / convex-QP → NLP fallback reports.
/// One test per branch of [`convex_candidate_wins`]; the end-to-end versions
/// on NETLIB models are in `tests/issue_1183_fallback_keeps_the_better_answer.rs`.
#[cfg(test)]
mod nlp_unboundedness_tests {
    use super::nlp_unboundedness_certified;
    use pounce_convex::{QpProblem, QpSolution, QpStatus, Triplet};
    use pounce_nlp::return_codes::ApplicationReturnStatus as A;

    /// gh#1351's first model; `x1_ub` finite blocks the ray `(1, 1, 0)`.
    fn model(x1_ub: f64) -> QpProblem {
        QpProblem {
            n: 3,
            p_lower: vec![
                Triplet::new(0, 0, 400.0),
                Triplet::new(1, 0, -400.0),
                Triplet::new(1, 1, 400.0),
                Triplet::new(2, 2, 400.0),
            ],
            c: vec![0.0, -1.0, -3.0],
            a: vec![],
            b: vec![],
            g: vec![],
            h: vec![],
            lb: vec![-4.0, 3.0, f64::NEG_INFINITY],
            ub: vec![f64::INFINITY, x1_ub, -2.0],
        }
    }

    fn point(x: Vec<f64>) -> QpSolution {
        QpSolution {
            status: QpStatus::OptimalInaccurate,
            x,
            y: vec![],
            z: vec![],
            z_lb: vec![0.0; 3],
            z_ub: vec![0.0; 3],
            obj: 0.0,
            iters: 26,
            iterates: Vec::new(),
        }
    }

    #[test]
    fn diverged_along_a_ray_is_certified() {
        let p = point(vec![1e20, 1e20, -2.0]);
        assert!(nlp_unboundedness_certified(
            A::DivergingIterates,
            &model(f64::INFINITY),
            Some(&p)
        ));
    }

    /// The other branches: no point, another status, or a direction the
    /// model does not admit (the ray is blocked) all leave the comparison
    /// to residuals.
    #[test]
    fn anything_else_is_not() {
        let p = point(vec![1e20, 1e20, -2.0]);
        let m = model(f64::INFINITY);
        assert!(!nlp_unboundedness_certified(A::DivergingIterates, &m, None));
        assert!(!nlp_unboundedness_certified(
            A::SolveSucceeded,
            &m,
            Some(&p)
        ));
        assert!(!nlp_unboundedness_certified(
            A::DivergingIterates,
            &model(10.0),
            Some(&p)
        ));
        // Diverged along a direction with curvature: bounded, no proof.
        let curved = point(vec![1e20, 0.0, -2.0]);
        assert!(!nlp_unboundedness_certified(
            A::DivergingIterates,
            &m,
            Some(&curved)
        ));
    }
}

#[cfg(test)]
mod convex_candidate_tests {
    use super::convex_candidate_wins;
    use pounce_convex::QpStatus::{IterationLimit, NumericalFailure, OptimalInaccurate};

    /// The issue's case: both answers usable, the convex one more accurate
    /// (WOOD1P: `1.1e-7` against `1.2e-6`). It reports.
    #[test]
    fn a_more_accurate_convex_answer_wins() {
        assert!(convex_candidate_wins(
            1.1e-7,
            OptimalInaccurate,
            Some(1.2e-6),
            true
        ));
    }

    /// gh #535's case: the NLP answer is the more accurate. It still reports.
    #[test]
    fn a_more_accurate_nlp_answer_wins() {
        assert!(!convex_candidate_wins(
            7.6e-9,
            OptimalInaccurate,
            Some(2.7e-10),
            true
        ));
    }

    /// A tie keeps the gh #535 behaviour rather than flipping on round-off.
    #[test]
    fn a_tie_keeps_the_nlp_answer() {
        assert!(!convex_candidate_wins(
            1e-9,
            OptimalInaccurate,
            Some(1e-9),
            true
        ));
    }

    /// The guard: a convex answer whose own status is a failure never
    /// displaces an NLP success, however much more accurate — the swap would
    /// turn exit 0 into a failure.
    #[test]
    fn a_failed_convex_answer_never_displaces_an_nlp_success() {
        assert!(!convex_candidate_wins(
            1e-15,
            IterationLimit,
            Some(1e-7),
            true
        ));
    }

    /// Both failed (the toguru shape): accuracy decides, and the winner's own
    /// status is what reports.
    #[test]
    fn when_both_fail_accuracy_decides() {
        assert!(convex_candidate_wins(
            2e-16,
            IterationLimit,
            Some(5e-13),
            false
        ));
        assert!(!convex_candidate_wins(
            9.4e-3,
            IterationLimit,
            Some(3.1e-6),
            false
        ));
    }

    /// No NLP point at all, or one that measures as NaN: anything finite on
    /// the convex side is better than nothing.
    #[test]
    fn a_missing_or_nan_nlp_point_loses_to_a_finite_convex_one() {
        assert!(convex_candidate_wins(1e-3, IterationLimit, None, false));
        assert!(convex_candidate_wins(
            1e-3,
            OptimalInaccurate,
            Some(f64::NAN),
            true
        ));
    }

    /// A convex `NumericalFailure` is the convex arm refusing its own point;
    /// it never wins, however small its residual and however the NLP arm
    /// fared (`lp_afiro` at `tol=1e-20 qp_tau=0.99`: `5.7e-17` vs `5.5e-13`).
    #[test]
    fn a_convex_numerical_failure_never_wins() {
        assert!(!convex_candidate_wins(
            5.7e-17,
            NumericalFailure,
            Some(5.5e-13),
            false
        ));
        assert!(!convex_candidate_wins(
            5.7e-17,
            NumericalFailure,
            None,
            false
        ));
    }

    /// A broken convex point never wins, whatever the NLP side looks like.
    #[test]
    fn a_non_finite_convex_answer_never_wins() {
        assert!(!convex_candidate_wins(
            f64::NAN,
            OptimalInaccurate,
            None,
            false
        ));
        assert!(!convex_candidate_wins(
            f64::INFINITY,
            OptimalInaccurate,
            Some(1.0),
            false
        ));
    }
}

#[cfg(test)]
mod nlp_exit_code_tests {
    //! Code review L27: the module doc claimed exit 0 only on `Solve_Succeeded`,
    //! but the NLP path also (correctly) exits 0 on `SolvedToAcceptableLevel`.
    //! The doc was corrected; these tests lock the actual behavior so the doc
    //! and code can't drift again.
    use super::nlp_solve_succeeded;
    use super::status_to_solve_result_num;
    use pounce_nlp::return_codes::ApplicationReturnStatus as A;

    #[test]
    fn acceptable_level_counts_as_success() {
        // The crux of L27: reduced-accuracy convergence is a success.
        assert!(nlp_solve_succeeded(A::SolvedToAcceptableLevel));
        assert!(nlp_solve_succeeded(A::SolveSucceeded));
    }

    /// gh #815. A square problem solved to feasibility is a success on this
    /// channel too, and the failure mode this pins is a *disagreement*: the
    /// same process writes a `.sol` whose `solve_result_num` is Ipopt's `2`,
    /// in the solved band, so exiting 1 would have the two channels of one
    /// run contradict each other.
    #[test]
    fn a_square_problem_feasible_point_counts_as_success() {
        assert!(nlp_solve_succeeded(A::FeasiblePointFound));
    }

    /// The invariant behind the test above, over the whole enum: this
    /// binary's exit code and the `.sol` it writes must never disagree
    /// about whether the solve was a success. Stated as an `iff` so it
    /// catches a future status added to one channel and not the other, in
    /// either direction — gh #815 was this predicate failing on
    /// `FeasiblePointFound`, and gh #591 was the same shape one status
    /// over.
    #[test]
    fn the_exit_code_and_the_sol_band_never_disagree() {
        for s in ALL_STATUSES {
            let code = status_to_solve_result_num(s);
            let solved_band = (0..=99).contains(&code);
            assert_eq!(
                nlp_solve_succeeded(s),
                solved_band,
                "{s:?}: exit-code success is {} but solve_result_num {code} \
                 puts the `.sol` {} the solved band",
                nlp_solve_succeeded(s),
                if solved_band { "inside" } else { "outside" },
            );
        }
    }

    /// Spelled out rather than imported: `pounce_nlp`'s copy lives in its
    /// own `#[cfg(test)]` module. `return_codes.rs` is the source of truth
    /// for membership, and the `_ =>` arm in `status_to_solve_result_num`
    /// does not exist, so a new variant fails that match first.
    const ALL_STATUSES: [A; 20] = [
        A::SolveSucceeded,
        A::SolvedToAcceptableLevel,
        A::InfeasibleProblemDetected,
        A::SearchDirectionBecomesTooSmall,
        A::DivergingIterates,
        A::UserRequestedStop,
        A::FeasiblePointFound,
        A::MaximumIterationsExceeded,
        A::RestorationFailed,
        A::ErrorInStepComputation,
        A::MaximumCpuTimeExceeded,
        A::MaximumWallTimeExceeded,
        A::NotEnoughDegreesOfFreedom,
        A::InvalidProblemDefinition,
        A::InvalidOption,
        A::InvalidNumberDetected,
        A::UnrecoverableException,
        A::NonIpoptExceptionThrown,
        A::InsufficientMemory,
        A::InternalError,
    ];

    #[test]
    fn non_convergent_statuses_are_not_success() {
        for s in [
            A::InfeasibleProblemDetected,
            A::MaximumIterationsExceeded,
            A::RestorationFailed,
            A::DivergingIterates,
            A::MaximumCpuTimeExceeded,
            A::InternalError,
        ] {
            assert!(
                !nlp_solve_succeeded(s),
                "{s:?} must not count as a successful solve"
            );
        }
    }
}

/// What the CLI's `on_converged` hook captures from one firing. See
/// `filed_captures` in `main`.
struct ConvergedCaptures {
    nominal: Option<(
        Vec<pounce_common::types::Number>,
        Vec<pounce_common::types::Number>,
    )>,
    sens: Option<Vec<pounce_common::types::Number>>,
    bound_mults: Option<(
        Vec<pounce_common::types::Number>,
        Vec<pounce_common::types::Number>,
    )>,
    red_hessian: Option<sens::RedHessianResult>,
}

/// The in-tol skip of the LP / convex-QP → NLP fallback
/// (`convex_answer_meets_tol`): one test per way the rule can answer. The CLI
/// test `convex_in_tol_skips_nlp_fallback.rs` drives the relative-error arm
/// and the `σ` arm end to end; the skip itself is reached only by models too
/// slow for the suite (BOYD2, `convex_qp_qpilotno` at `tol=1e-12`), so these
/// tests are its only pin.
#[cfg(test)]
mod convex_in_tol_tests {
    use super::convex_answer_meets_tol;
    use pounce_convex::QpStatus;

    const TOL: f64 = 1e-8;

    /// The rule with no `σ` demotion, the case every arm but one tests.
    fn meets(status: QpStatus, rel: f64, abs: f64) -> bool {
        convex_answer_meets_tol(status, false, rel, abs, TOL)
    }

    /// BOYD2's measured numbers: relative `1.12e-10`, stopping-rule error
    /// `1.96e-7`, `tol = 1e-8`. The answer reports without the re-solve.
    #[test]
    fn an_in_tol_reduced_accuracy_answer_skips_the_fallback() {
        assert!(meets(QpStatus::OptimalInaccurate, 1.12e-10, 1.96e-7));
        // At the boundary: `<=`, as the fallback's own "meets tol" reads.
        assert!(meets(QpStatus::OptimalInaccurate, TOL, 1e3 * TOL));
    }

    /// A `σ`-uncertified answer keeps the fallback however small its KKT
    /// residuals read: `issue880_sigma_uncertified`'s `1.6e-15` relative and
    /// `0` absolute. The demotion is about forward error, which they miss.
    #[test]
    fn a_sigma_uncertified_answer_still_falls_back() {
        assert!(!convex_answer_meets_tol(
            QpStatus::OptimalInaccurate,
            true,
            1.6e-15,
            0.0,
            TOL
        ));
    }

    /// A relative error above `tol` still goes to the NLP arm: it is the
    /// gh #1183 comparison's case, and the NLP answer may be the better one.
    #[test]
    fn a_relative_error_above_tol_still_falls_back() {
        assert!(!meets(QpStatus::OptimalInaccurate, 1.4e-8, 1e-9));
    }

    /// In tol relatively but outside the convex arm's own reduced-accuracy
    /// band absolutely: the relative reading alone could be an inflated scale.
    #[test]
    fn an_absolute_error_outside_the_band_still_falls_back() {
        assert!(!meets(QpStatus::OptimalInaccurate, 1e-12, 2e3 * TOL));
    }

    /// Only the reduced-accuracy success qualifies: the failures are what the
    /// fallback exists to replace, however small their residuals read.
    #[test]
    fn a_failed_convex_status_still_falls_back() {
        for status in [QpStatus::IterationLimit, QpStatus::NumericalFailure] {
            assert!(!meets(status, 1e-14, 1e-14), "{status:?}");
        }
    }

    /// A broken measurement never reads as in tol.
    #[test]
    fn a_nan_error_never_qualifies() {
        assert!(!meets(QpStatus::OptimalInaccurate, f64::NAN, 1e-9));
        assert!(!meets(QpStatus::OptimalInaccurate, 1e-12, f64::NAN));
    }
}
