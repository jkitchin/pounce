//! Batched NLP solving from Python (pounce#126).
//!
//! Two entry points, one per input kind:
//!
//! - [`solve_nlp_batch`] (phase 1) takes a list of [`PyNlProblem`]s —
//!   the native-Rust evaluators `read_nl` returns (reverse-mode AD
//!   tapes, no Python callbacks, no GIL during evaluation). It clones
//!   each problem's owned `NlTnlp` out of its pyclass, releases the
//!   GIL, and runs the batch on rayon's global pool (outer-parallel
//!   across instances, inner-serial FERAL factor per worker).
//! - [`solve_problem_batch`] (phase 2) takes callback-based
//!   `pounce.Problem`s: each instance's bridge moves to a rayon worker
//!   that owns the whole solve and re-acquires the GIL transiently per
//!   `eval_*` callback, so only the Python share of the work
//!   serializes.
//!
//! Both return one `(x, info)` pair per input, in input order, and
//! support warm-start chaining (`warms=`) and opt-in identical-
//! sparsity backend pooling (`share_structure=`).

use std::sync::atomic::{AtomicUsize, Ordering};
#[cfg(not(target_os = "emscripten"))]
use std::sync::mpsc::RecvTimeoutError;

use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use pounce_algorithm::IpoptApplication;

use pounce_algorithm::application::{
    default_backend_factory, feral_config_from_options, ma57_config_from_options,
};
use pounce_algorithm::batch::{
    FeralBackendPool, NlpBatchResult, NlpWarmStart, install_pooled_serial_feral_backend,
    install_serial_feral_backend, solve_nlp_batch as solve_batch_seq,
    solve_nlp_batch_parallel as solve_batch_par,
    solve_nlp_batch_parallel_warm as solve_batch_par_warm,
    solve_nlp_batch_warm as solve_batch_seq_warm,
};
use pounce_common::types::{Index, Number};
use pounce_nlp::return_codes::ApplicationReturnStatus;
use pounce_restoration::resto_alg_builder::RestoAlgorithmBuilder;
use pounce_restoration::resto_inner_solver::{
    InnerBackendFactoryFactory, make_default_restoration_factory_provider,
};
use std::sync::Arc;

use crate::nl_problem::PyNlProblem;
use crate::option_values;
use crate::problem::{PyProblem, extract_f64_vec, status_message};
#[cfg(not(target_os = "emscripten"))]
use crate::tnlp_bridge::SIGNAL_POLL;
use crate::tnlp_bridge::{Interrupt, PyTnlp};

/// Parallel callback batches currently running with the GIL released
/// (gh#1271).
///
/// Their instances run on the global Rayon pool and every Python callback
/// waits for the GIL, so while one is in flight a GIL holder must not wait on
/// that pool. It only changes under the GIL (raised before `allow_threads`,
/// dropped after it returns), and a Python `NlProblem` evaluation reads it
/// under the GIL and keeps the GIL for its whole walk, so no batch can start
/// mid-walk: a walk that saw zero cannot be joined by a GIL-waiting worker.
static CALLBACK_BATCHES_IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);

/// RAII count in [`CALLBACK_BATCHES_IN_FLIGHT`]; dropping it, on any exit
/// path including a panic, takes the count back down.
struct CallbackBatchInFlight;

impl CallbackBatchInFlight {
    fn enter() -> Self {
        CALLBACK_BATCHES_IN_FLIGHT.fetch_add(1, Ordering::SeqCst);
        Self
    }
}

impl Drop for CallbackBatchInFlight {
    fn drop(&mut self) {
        CALLBACK_BATCHES_IN_FLIGHT.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Whether a Python-side `NlProblem` evaluation, which holds the GIL, must
/// take the serial walks (gh#1271): when a callback batch is in flight (its
/// workers may be waiting for the GIL), or when the caller is itself a Rayon
/// worker.
///
/// The count is what both reproducers need: a callback evaluating its own
/// tape always runs inside a counted batch. Measured by removing each half:
/// without the count the cross-thread case deadlocks; without the worker
/// check every case still passes. The worker check is kept as a cheap guard
/// for a future path that runs Python on the pool outside `solve_nlp_batch`,
/// where a nested `par_iter` would steal work that then waits for the GIL.
pub(crate) fn python_eval_must_be_serial() -> bool {
    CALLBACK_BATCHES_IN_FLIGHT.load(Ordering::SeqCst) > 0 || rayon::current_thread_index().is_some()
}

/// Run a parallel `batch` with the GIL released and return its result.
///
/// The instances run on the Rayon pool, where Python never runs a signal
/// handler, so nothing in the batch notices a Ctrl-C. The calling thread would
/// only wait: it hands the batch to another thread, and looks for signals until
/// that one is done. The batch has to watch `interrupt` itself.
pub(crate) fn run_watched<R: Send>(
    py: Python<'_>,
    interrupt: &Interrupt,
    batch: impl FnOnce() -> R + Send,
) -> R {
    // A batch started inside a callback of another one is on a pool worker,
    // which must work on the batch: if every worker only waited, none would be
    // left to run it. The outer batch looks for the signals.
    #[cfg(not(target_os = "emscripten"))]
    if rayon::current_thread_index().is_none() {
        return py.allow_threads(|| {
            std::thread::scope(|s| {
                let (done, wait) = std::sync::mpsc::channel::<()>();
                let worker = s.spawn(move || {
                    // Dropped at the end, by a panic too, which ends the wait.
                    let _done = done;
                    batch()
                });
                while wait.recv_timeout(SIGNAL_POLL) == Err(RecvTimeoutError::Timeout) {
                    // Not `poll_signals`: the instances call that too, and would
                    // use up its turns on threads where it finds nothing.
                    interrupt.look_for_signals();
                }
                worker
                    .join()
                    .unwrap_or_else(|e| std::panic::resume_unwind(e))
            })
        });
    }
    let _ = interrupt;
    py.allow_threads(batch)
}

/// Options decoded from the user dict, in the three value classes the
/// `OptionsList` distinguishes. Plain data — `Sync`, shared by the
/// per-worker configure closure.
#[derive(Default)]
struct BatchOptions {
    str_opts: Vec<(String, String)>,
    int_opts: Vec<(String, Index)>,
    num_opts: Vec<(String, Number)>,
    /// gh#990: the only `mu_strategy` entry is POUNCE's own `monotone` pin
    /// (see `IpoptApplication::mark_mu_strategy_pounce_chosen`).
    mu_strategy_pounce_chosen: bool,
}

/// Decode an options dict with the same value coercion as
/// `Problem.add_option`: `bool` → `"yes"`/`"no"` (checked before
/// `int`, since Python's `bool` subclasses `int`), then `int`, then
/// `float`, then `str`.
fn decode_options(options: Option<&Bound<'_, PyDict>>) -> PyResult<BatchOptions> {
    let mut out = BatchOptions::default();
    let Some(dict) = options else {
        return Ok(out);
    };
    for (key, value) in dict.iter() {
        let name: String = key
            .extract()
            .map_err(|_| PyValueError::new_err("solve_nlp_batch: option names must be strings"))?;
        if value.is_instance_of::<pyo3::types::PyBool>() {
            if let Ok(b) = value.extract::<bool>() {
                out.str_opts
                    .push((name, if b { "yes".into() } else { "no".into() }));
                continue;
            }
        }
        if let Ok(i) = value.extract::<i64>() {
            let i = Index::try_from(i).map_err(|_| {
                PyValueError::new_err(format!(
                    "solve_nlp_batch: option {name}: integer value {i} is out of range \
                     (must be between {} and {})",
                    Index::MIN,
                    Index::MAX
                ))
            })?;
            out.int_opts.push((name, i));
            continue;
        }
        if let Ok(f) = value.extract::<f64>() {
            out.num_opts.push((name, f));
            continue;
        }
        if let Ok(s) = value.extract::<String>() {
            out.str_opts.push((name, s));
            continue;
        }
        return Err(PyValueError::new_err(format!(
            "solve_nlp_batch: option {name}: expected str / int / float / bool, got {}",
            value.get_type().name()?
        )));
    }
    Ok(out)
}

/// Apply decoded options to a fresh application, surfacing the first
/// rejected option as an error.
fn apply_options(app: &mut IpoptApplication, opts: &BatchOptions) -> Result<(), String> {
    for (k, v) in &opts.str_opts {
        option_values::set_text(app.options_mut(), k, v)
            .map_err(|e| format!("option {k}={v}: {e}"))?;
    }
    for (k, v) in &opts.num_opts {
        option_values::set_number(app.options_mut(), k, *v)
            .map_err(|e| format!("option {k}={v}: {e}"))?;
    }
    for (k, v) in &opts.int_opts {
        option_values::set_integer(app.options_mut(), k, *v)
            .map_err(|e| format!("option {k}={v}: {e}"))?;
    }
    if opts.mu_strategy_pounce_chosen {
        app.mark_mu_strategy_pounce_chosen();
    }
    Ok(())
}

/// The per-worker application recipe — the batch analog of
/// `Problem::prepare`: user options, a FERAL linear-solver backend
/// (inner-serial when the batch is parallel; drawn from `pool` when
/// the caller opted into cross-instance structure reuse), and the
/// default restoration-phase provider. Options were validated on a
/// probe app before the batch started, so rejections here are
/// unreachable and ignored.
fn configure_worker(
    app: &mut IpoptApplication,
    opts: &BatchOptions,
    parallel: bool,
    pool: Option<&Arc<FeralBackendPool>>,
) {
    let _ = apply_options(app, opts);
    let mut feral_cfg = feral_config_from_options(app.options());
    // MA57 knobs for the main IPM (prefix "") and, below, for the
    // restoration sub-IPM (prefix "resto.") — see gh#825.
    let ma57_cfg = ma57_config_from_options(app.options(), "");
    let ma57_resto_cfg = ma57_config_from_options(app.options(), "resto.");
    if let Some(pool) = pool {
        install_pooled_serial_feral_backend(app, pool);
        feral_cfg.parallel = Some(false);
    } else if parallel {
        install_serial_feral_backend(app);
        feral_cfg.parallel = Some(false);
    } else {
        let cfg = feral_cfg.clone();
        app.set_linear_backend_factory(default_backend_factory(cfg, ma57_cfg.clone()));
    }
    // Restoration phase, including for the inner solves it runs.
    let bff_mint = move || -> InnerBackendFactoryFactory {
        let feral_cfg = feral_cfg.clone();
        let ma57_cfg = ma57_resto_cfg.clone();
        Box::new(move || default_backend_factory(feral_cfg.clone(), ma57_cfg.clone()))
    };
    let resto_provider = make_default_restoration_factory_provider(
        RestoAlgorithmBuilder::new(),
        app.algorithm_builder_from_options(),
        bff_mint,
    );
    app.set_restoration_factory_provider(resto_provider);
}

/// Per-instance `(x, info)` pairs, one per input, in input order.
type BatchResults<'py> = Vec<(Bound<'py, PyArray1<Number>>, Bound<'py, PyDict>)>;

/// Decode per-instance warm starts from previous batch results: a
/// sequence of `(x, info)` pairs as returned by `solve_nlp_batch` /
/// `solve_problem_batch` (or any dict carrying `mult_g` / `mult_x_L` /
/// `mult_x_U`). Validated against each instance's dims so a mismatch
/// is a Python error here, not a silent cold start.
fn decode_warms(
    py: Python<'_>,
    warms: &Bound<'_, PyAny>,
    dims: &[(usize, usize)],
) -> PyResult<Vec<NlpWarmStart>> {
    let mut out = Vec::with_capacity(dims.len());
    for (i, item) in warms.iter()?.enumerate() {
        let item = item?;
        let (n, m) = *dims.get(i).ok_or_else(|| {
            PyValueError::new_err(format!(
                "warms: got more than the {} problems in the batch",
                dims.len()
            ))
        })?;
        let pair: (Py<PyAny>, Py<PyAny>) = item.extract().map_err(|_| {
            PyValueError::new_err(format!(
                "warms[{i}]: expected an (x, info) pair as returned by a previous batch solve"
            ))
        })?;
        let x = extract_f64_vec(&pair.0, n, &format!("warms[{i}].x"))?;
        let info = pair.1.bind(py);
        let pull = |key: &str, len: usize| -> PyResult<Vec<Number>> {
            let v = info.get_item(key).map_err(|_| {
                PyValueError::new_err(format!("warms[{i}]: info dict is missing \"{key}\""))
            })?;
            extract_f64_vec(&v.unbind(), len, &format!("warms[{i}].{key}"))
        };
        // Resume from the previous solve's barrier parameter when the
        // info dict carries one (`Problem.solve` and both batch paths
        // emit "mu" for exactly this hand-off).
        let mu = info
            .get_item("mu")
            .ok()
            .and_then(|v| v.extract::<Number>().ok());
        out.push(NlpWarmStart {
            x,
            lambda: pull("mult_g", m)?,
            z_l: pull("mult_x_L", n)?,
            z_u: pull("mult_x_U", n)?,
            mu,
        });
    }
    if out.len() != dims.len() {
        return Err(PyValueError::new_err(format!(
            "warms: got {} entries for {} problems",
            out.len(),
            dims.len()
        )));
    }
    Ok(out)
}

/// Build the per-instance `(x, info)` pair. Mirrors the key layout of
/// `Problem.solve`'s info dict — status / status_msg / obj_val / g /
/// mult_g / mult_x_L / mult_x_U / iter_count / mu / final_* metrics, plus
/// the DiffHandoff active-set masks (pinned_vars / active_constraints /
/// active_tol) — so downstream code (e.g. the JAX / torch backward passes)
/// can read a batch result exactly as it reads `Problem.solve`'s.
///
/// `equality_mask[i]` is `g_l[i] == g_u[i]` for the instance's constraint
/// rows, supplied by the caller from the (static) input problem since the
/// captured solution carries the constraint *values* but not their bounds.
fn build_result<'py>(
    py: Python<'py>,
    r: &NlpBatchResult,
    n: usize,
    m: usize,
    equality_mask: &[bool],
    callback_error: Option<&str>,
) -> PyResult<(Bound<'py, PyArray1<Number>>, Bound<'py, PyDict>)> {
    let info = PyDict::new_bound(py);
    // gh#986 review item 11: the same split `Problem.solve` makes (see
    // `problem.rs`): a raising `intermediate` stops the engine through the
    // `false` a deliberate `return False` returns, so the engine says
    // `User_Requested_Stop` for both; a broken callback gets `Callback_Error`
    // and its exception text here too.
    match (callback_error, r.status) {
        (Some(err), ApplicationReturnStatus::UserRequestedStop) => {
            info.set_item("status", crate::problem::CALLBACK_ERROR_STATUS)?;
            info.set_item("status_msg", "Callback_Error")?;
            info.set_item("callback_error", err)?;
        }
        _ => {
            info.set_item("status", r.status as i32)?;
            info.set_item("status_msg", status_message(r.status))?;
        }
    }
    info.set_item("iter_count", r.stats.iteration_count)?;
    // gh#990 item 11: parity with `Problem.solve`'s `info["wall_time"]`.
    info.set_item("wall_time", r.wall_time)?;
    info.set_item("mu", r.stats.final_mu)?;
    info.set_item("final_kkt_error", r.stats.final_kkt_error)?;
    info.set_item("final_dual_inf", r.stats.final_dual_inf)?;
    info.set_item("final_constr_viol", r.stats.final_constr_viol)?;
    // See `problem.rs`: the declared-model violation, `NaN` when the solve
    // applied no `bound_relax_factor` widening.
    info.set_item(
        "final_declared_constr_viol",
        r.stats.final_declared_constr_viol,
    )?;
    info.set_item("final_declared_box_viol", r.stats.final_declared_box_viol)?;
    info.set_item("final_compl", r.stats.final_compl)?;
    // Unscaled (user-space) residuals — see `build_info_dict` in
    // problem.rs (pounce#173). Mirrored here so the batch path's `info`
    // dict carries the same contract.
    info.set_item("final_unscaled_kkt_error", r.stats.final_unscaled_kkt_error)?;
    info.set_item("final_unscaled_dual_inf", r.stats.final_unscaled_dual_inf)?;
    info.set_item(
        "final_unscaled_dual_scale",
        r.stats.final_unscaled_dual_scale,
    )?;
    info.set_item("warnings", r.stats.warnings.clone())?;
    info.set_item("stall_stop", r.stats.stall_stop.clone())?;
    crate::problem::set_decision_items(info.as_any(), &r.stats)?;
    info.set_item(
        "final_unscaled_constr_viol",
        r.stats.final_unscaled_constr_viol,
    )?;
    info.set_item("final_unscaled_compl", r.stats.final_unscaled_compl)?;
    let x = match &r.solution {
        Some(sol) => {
            info.set_item("obj_val", sol.obj)?;
            info.set_item("g", sol.g.clone().into_pyarray_bound(py))?;
            info.set_item("mult_g", sol.lambda.clone().into_pyarray_bound(py))?;
            info.set_item("mult_x_L", sol.z_l.clone().into_pyarray_bound(py))?;
            info.set_item("mult_x_U", sol.z_u.clone().into_pyarray_bound(py))?;
            // Active-set masks, computed once here in the producer (same
            // `masks` helper and `DEFAULT_ACTIVE_TOL` as single-solve).
            let (pinned_vars, active_constraints) = pounce_sensitivity::DiffHandoff::masks(
                &sol.z_l,
                &sol.z_u,
                &sol.lambda,
                equality_mask,
                pounce_sensitivity::DEFAULT_ACTIVE_TOL,
            );
            info.set_item("pinned_vars", pinned_vars.into_pyarray_bound(py))?;
            info.set_item(
                "active_constraints",
                active_constraints.into_pyarray_bound(py),
            )?;
            sol.x.clone()
        }
        // The solve aborted before `finalize_solution` ran (e.g. an
        // invalid problem definition): no iterate to report, and hence no
        // active set — emit empty (all-false) masks of the right length.
        None => {
            info.set_item("obj_val", f64::NAN)?;
            info.set_item("g", vec![f64::NAN; m].into_pyarray_bound(py))?;
            info.set_item("mult_g", vec![f64::NAN; m].into_pyarray_bound(py))?;
            info.set_item("mult_x_L", vec![f64::NAN; n].into_pyarray_bound(py))?;
            info.set_item("mult_x_U", vec![f64::NAN; n].into_pyarray_bound(py))?;
            info.set_item("pinned_vars", vec![false; n].into_pyarray_bound(py))?;
            info.set_item("active_constraints", vec![false; m].into_pyarray_bound(py))?;
            vec![f64::NAN; n]
        }
    };
    info.set_item("active_tol", pounce_sensitivity::DEFAULT_ACTIVE_TOL)?;
    Ok((x.into_pyarray_bound(py), info))
}

/// Solve a batch of independent native (`.nl`-loaded) NLPs, one result
/// per input in input order.
///
/// `problems` is a sequence of `pounce.NlProblem` (from `read_nl` /
/// `NlProblem.variant`). Each instance is solved end-to-end with its
/// own application; with `parallel=True` (default) instances run
/// concurrently on rayon with the GIL released and each worker using
/// an inner-serial FERAL factor; `parallel=False` solves sequentially
/// (each factor may then parallelize internally).
///
/// `options` accepts the same IPOPT-style names and value coercion as
/// `Problem.add_option`, applied identically to every instance.
/// `print_level` defaults to 0 for the batch (explicit values win).
///
/// `warms` (optional) seeds each instance from a previous batch's
/// `(x, info)` results (MPC / sequential-chaining);
/// `warm_start_init_point=yes` is forced for the warm batch.
///
/// `share_structure=True` opts identical-sparsity batches into the
/// per-worker backend pool: each worker keeps its FERAL solver across
/// instances, so the symbolic analysis (fill-reducing ordering +
/// supernode structure) is computed once per worker instead of once
/// per instance. Always correct (a pattern change triggers a fresh
/// analysis); only profitable when instances share their KKT
/// sparsity, and results are then within solver tolerance of — but
/// not guaranteed bit-identical to — fresh-backend solves.
#[pyfunction]
#[pyo3(signature = (problems, options=None, parallel=true, warms=None, share_structure=false))]
pub fn solve_nlp_batch<'py>(
    py: Python<'py>,
    problems: Vec<Bound<'py, PyNlProblem>>,
    options: Option<&Bound<'py, PyDict>>,
    parallel: bool,
    warms: Option<&Bound<'py, PyAny>>,
    share_structure: bool,
) -> PyResult<BatchResults<'py>> {
    // A model with `.nl` complementarity rows needs the complementarity
    // driver; solved here as a plain NLP its pairing would be dropped. The
    // Python wrapper refuses too, but this entry point is reachable directly
    // as `pounce._pounce.solve_nlp_batch`.
    for (k, p) in problems.iter().enumerate() {
        let n = p.borrow().n_complementarity();
        if n > 0 {
            return Err(PyValueError::new_err(format!(
                "solve_nlp_batch: problem {k} declares {n} complementarity pair(s), which the \
                 batch path does not support; solve it with \
                 pounce.Problem(nl).solve(), which declares the pairs"
            )));
        }
    }
    let mut opts = decode_options(options)?;
    // Quiet by default: N workers interleaving per-iteration tables on
    // one stdout is noise, not output. An explicit user `print_level`
    // (or `sb`) still wins.
    if !opts.int_opts.iter().any(|(k, _)| k == "print_level")
        && !opts.str_opts.iter().any(|(k, _)| k == "print_level")
    {
        opts.int_opts.push(("print_level".into(), 0));
    }
    // Validate the option set once, up front, so a typo is a Python
    // error here rather than something each worker silently drops.
    // The probe also resolves the `feral_*` options the optional
    // backend pool is configured with.
    let pool = {
        let mut probe = IpoptApplication::new();
        apply_options(&mut probe, &opts).map_err(PyRuntimeError::new_err)?;
        share_structure
            .then(|| FeralBackendPool::serial(feral_config_from_options(probe.options())))
    };

    let dims: Vec<(usize, usize)> = problems.iter().map(|p| p.borrow().dims()).collect();
    let eq_masks: Vec<Vec<bool>> = problems
        .iter()
        .map(|p| p.borrow().equality_mask())
        .collect();
    // Nothing below runs Python code, which is what notices a Ctrl-C. A
    // sequential batch runs on this thread and looks for signals itself; a
    // parallel one is watched, and only reads the result.
    let interrupt = Interrupt::default();
    let tnlps: Vec<_> = problems
        .iter()
        .map(|p| {
            let mut tnlp = p.borrow().clone_tnlp();
            let interrupt = interrupt.clone();
            tnlp.set_stop_check(move || {
                if parallel {
                    interrupt.is_set()
                } else {
                    interrupt.poll_signals()
                }
            });
            tnlp
        })
        .collect();
    let warm_starts = warms.map(|w| decode_warms(py, w, &dims)).transpose()?;

    // The evaluators are native Rust (`NlTnlp: Send`) — no Python
    // callbacks — so the whole batch runs with the GIL released and
    // only plain-data results come back.
    let batch = move || -> Vec<NlpBatchResult> {
        let configure = |_i: usize, app: &mut IpoptApplication| {
            configure_worker(app, &opts, parallel, pool.as_ref())
        };
        match (parallel, warm_starts) {
            (true, None) => solve_batch_par(tnlps, configure),
            (false, None) => solve_batch_seq(tnlps, configure),
            (true, Some(ws)) => solve_batch_par_warm(tnlps, ws, configure),
            (false, Some(ws)) => solve_batch_seq_warm(tnlps, ws, configure),
        }
    };
    let results = if parallel {
        run_watched(py, &interrupt, batch)
    } else {
        py.allow_threads(batch)
    };
    interrupt.raise()?;

    results
        .iter()
        .zip(dims)
        .zip(&eq_masks)
        .map(|((r, (n, m)), eq)| build_result(py, r, n, m, eq, None))
        .collect()
}

/// Solve a batch of independent callback-based `pounce.Problem`s —
/// pounce#126 **phase 2**.
///
/// Each instance's bridge (the Python callables plus pre-resolved
/// sparsity) is assembled here under the GIL, then *moved* to a rayon
/// worker that owns the whole solve; the GIL is released for the
/// duration of the batch and re-acquired transiently inside every
/// `objective` / `gradient` / `constraints` / `jacobian` / `hessian`
/// callback. Correctness does not depend on timing — the GIL
/// serializes the Python work — but the *speedup* does: only the
/// solver's Rust share (KKT factorization, backsolves, line search)
/// runs concurrently, so the win scales with the Rust/Python work
/// ratio and tops out near zero for tiny problems whose callbacks
/// dominate. Native `.nl` batches (`solve_nlp_batch`) don't have this
/// ceiling.
///
/// Per-instance options are honored: each worker applies its
/// `Problem`'s own `add_option` settings (plus the L-BFGS default when
/// that instance lacks a Hessian callback), then the batch-level
/// `options` overlay, then the batch's quiet `print_level` default.
///
/// `x0s` supplies one starting point per instance. With `warms`, the
/// warm iterate (its `x` and duals) takes precedence and
/// `warm_start_init_point=yes` is forced. `share_structure` — see
/// [`solve_nlp_batch`]; the pool's FERAL configuration is resolved
/// from the batch-level `options` overlay.
#[pyfunction]
#[pyo3(signature = (problems, x0s, options=None, parallel=true, warms=None, share_structure=false))]
pub fn solve_problem_batch<'py>(
    py: Python<'py>,
    problems: Vec<Bound<'py, PyProblem>>,
    x0s: Vec<Py<PyAny>>,
    options: Option<&Bound<'py, PyDict>>,
    parallel: bool,
    warms: Option<&Bound<'py, PyAny>>,
    share_structure: bool,
) -> PyResult<BatchResults<'py>> {
    if x0s.len() != problems.len() {
        return Err(PyValueError::new_err(format!(
            "solve_problem_batch: got {} problems but {} starting points",
            problems.len(),
            x0s.len()
        )));
    }
    if let Some(k) = problems
        .iter()
        .position(|p| p.borrow().has_complementarity())
    {
        return Err(PyValueError::new_err(format!(
            "solve_problem_batch: problem {k} declares complementarity pairs, which the \
             batch path does not support; solve it with Problem.solve()"
        )));
    }
    let overlay = decode_options(options)?;
    let dims: Vec<(usize, usize)> = problems.iter().map(|p| p.borrow().dims()).collect();
    let eq_masks: Vec<Vec<bool>> = problems
        .iter()
        .map(|p| p.borrow().equality_mask())
        .collect();
    let warm_starts = warms.map(|w| decode_warms(py, w, &dims)).transpose()?;
    let pool = share_structure.then(|| {
        let mut probe = IpoptApplication::new();
        let _ = apply_options(&mut probe, &overlay);
        FeralBackendPool::serial(feral_config_from_options(probe.options()))
    });

    // Per-instance option sets: the instance's own `add_option`
    // settings first (after its L-BFGS default), then the batch
    // overlay so the caller can globally override, then the quiet
    // default. Validated on a probe app so a typo surfaces here.
    let mut per_instance: Vec<BatchOptions> = Vec::with_capacity(problems.len());
    for (i, p) in problems.iter().enumerate() {
        let pb = p.borrow();
        let mut o = BatchOptions::default();
        if !pb.uses_exact_hessian() {
            o.str_opts
                .push(("hessian_approximation".into(), "limited-memory".into()));
            // Pin the barrier schedule for the same reason `solve` does
            // (see `problem.rs`): gh#746's limited-memory -> adaptive
            // substitution reads a preference out of a Hessian choice
            // POUNCE made itself. The instance's own options are
            // extended after this, so an explicit `mu_strategy` wins.
            o.str_opts.push(("mu_strategy".into(), "monotone".into()));
        }
        let (s, num, int) = pb.option_sets();
        o.str_opts.extend(s.iter().cloned());
        o.num_opts.extend(num.iter().cloned());
        o.int_opts.extend(int.iter().cloned());
        o.str_opts.extend(overlay.str_opts.iter().cloned());
        o.num_opts.extend(overlay.num_opts.iter().cloned());
        o.int_opts.extend(overlay.int_opts.iter().cloned());
        o.mu_strategy_pounce_chosen = !pb.uses_exact_hessian()
            && o.str_opts
                .iter()
                .filter(|(k, _)| k == "mu_strategy")
                .count()
                == 1;
        if !o.int_opts.iter().any(|(k, _)| k == "print_level")
            && !o.str_opts.iter().any(|(k, _)| k == "print_level")
        {
            o.int_opts.push(("print_level".into(), 0));
        }
        let mut probe = IpoptApplication::new();
        apply_options(&mut probe, &o)
            .map_err(|e| PyRuntimeError::new_err(format!("problem {i}: {e}")))?;
        per_instance.push(o);
    }

    // Assemble the bridges under the GIL (sparsity-structure callbacks
    // run here, once per instance); each `PyTnlp` is plain data plus
    // `Py<PyAny>` handles, hence `Send`, and moves to its worker.
    let mut bridges: Vec<PyTnlp> = Vec::with_capacity(problems.len());
    // gh#986 review item 11: one error sink per instance, kept here while
    // the bridge itself moves onto its worker.
    let mut sinks: Vec<std::sync::Arc<std::sync::Mutex<Option<String>>>> =
        Vec::with_capacity(problems.len());
    // One for the batch: what interrupts an instance ends them all.
    let interrupt = Interrupt::default();
    for (i, (p, x0)) in problems.iter().zip(&x0s).enumerate() {
        let pb = p.borrow();
        let (n, _m) = pb.dims();
        let x0_vec = extract_f64_vec(x0, n, &format!("x0s[{i}]"))?;
        let mut init = pb.build_tnlp_init(py, x0_vec, None, None, None)?;
        let sink = std::sync::Arc::new(std::sync::Mutex::new(None));
        init.callback_error_sink = Some(std::sync::Arc::clone(&sink));
        init.interrupt = interrupt.clone();
        sinks.push(sink);
        bridges.push(PyTnlp::new(init));
    }

    // Raised under the GIL before it is released, dropped after it is
    // re-acquired: while it is up, a Python `NlProblem` evaluation on any
    // thread stays off the Rayon pool these callbacks wait on (gh#1271).
    // Only a parallel batch puts callbacks on the pool: a sequential one
    // runs every instance on this thread, so no pool worker ever waits for
    // the GIL and the count would only cost the walks their speed. If this
    // thread is itself a pool worker, the worker check covers it.
    let _in_flight = parallel.then(CallbackBatchInFlight::enter);
    let batch = move || -> Vec<NlpBatchResult> {
        let configure = |i: usize, app: &mut IpoptApplication| {
            configure_worker(app, &per_instance[i], parallel, pool.as_ref())
        };
        match (parallel, warm_starts) {
            (true, None) => solve_batch_par(bridges, configure),
            (false, None) => solve_batch_seq(bridges, configure),
            (true, Some(ws)) => solve_batch_par_warm(bridges, ws, configure),
            (false, Some(ws)) => solve_batch_seq_warm(bridges, ws, configure),
        }
    };
    let results = if parallel {
        run_watched(py, &interrupt, batch)
    } else {
        py.allow_threads(batch)
    };
    interrupt.raise()?;

    results
        .iter()
        .zip(dims)
        .zip(&eq_masks)
        .zip(&sinks)
        .map(|(((r, (n, m)), eq), sink)| {
            let err = sink.lock().unwrap_or_else(|p| p.into_inner()).clone();
            build_result(py, r, n, m, eq, err.as_deref())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    /// The phase-2 contract: a callback bridge must be movable to a
    /// rayon worker (its `Py<PyAny>` handles are `Send`; everything
    /// else is plain data). Regresses if `!Send` state lands in
    /// `PyTnlp` / `PyTnlpInit`.
    #[test]
    fn py_tnlp_is_send() {
        fn assert_send<T: Send>() {}
        assert_send::<super::PyTnlp>();
    }
}

#[cfg(test)]
mod in_flight_tests {
    use super::{CALLBACK_BATCHES_IN_FLIGHT, CallbackBatchInFlight, python_eval_must_be_serial};
    use std::sync::atomic::Ordering;

    /// gh#1271: each branch of the policy. At rest a Python evaluation keeps
    /// the parallel walks (the pyomo_pounce / sensitivity single-solve case);
    /// a callback batch in flight, or a caller on a Rayon worker, forces
    /// serial; and the guard takes the count back down, including on unwind.
    /// One test, because the count is process-wide.
    #[test]
    fn serial_exactly_when_a_pool_worker_may_wait_for_the_gil() {
        assert_eq!(CALLBACK_BATCHES_IN_FLIGHT.load(Ordering::SeqCst), 0);
        assert!(!python_eval_must_be_serial(), "at rest: parallel allowed");
        {
            let _a = CallbackBatchInFlight::enter();
            let _b = CallbackBatchInFlight::enter();
            assert!(python_eval_must_be_serial(), "batch in flight");
        }
        assert!(!python_eval_must_be_serial(), "guards dropped");
        let unwound = std::panic::catch_unwind(|| {
            let _g = CallbackBatchInFlight::enter();
            panic!("callback batch panicked");
        });
        assert!(unwound.is_err());
        assert!(!python_eval_must_be_serial(), "guard dropped on unwind");
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        assert!(
            pool.install(python_eval_must_be_serial),
            "on a Rayon worker"
        );
    }
}
