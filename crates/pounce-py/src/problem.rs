//! `Problem` PyO3 class — the cyipopt-compatible user-facing handle.
//!
//! Construction mirrors cyipopt: pass dims, bounds, and a `problem_obj`
//! with `objective`/`gradient`/`constraints`/`jacobian`/... methods.
//! A `pounce.NlProblem` is also accepted, either alone (`Problem(nl)`,
//! dims, bounds, starting point and complementarity taken from the
//! model) or in the full form with any of those overridden; either way
//! it is solved on its native evaluator, not through callbacks (gh#1273).
//! Options are set with `add_option(name, value)`. `solve(x0)` returns
//! `(x_opt, info)` where `info` is a dict (status, status_msg, obj_val,
//! mult_g, mult_x_L, mult_x_U, iter_count, ...).

use numpy::{IntoPyArray, PyArray1, PyArrayMethods, PyUntypedArrayMethods};
use pounce_algorithm::alg_builder::{LinearBackendFactory, LinearSolverChoice};
use pounce_algorithm::application::IpoptApplication;
use pounce_algorithm::init::warm_start::{BlockVerdict, WarmStartDiagnostics};
use pounce_common::types::{Index, Number};
use pounce_linsol::sparse_sym_iface::SparseSymLinearSolverInterface;
use pounce_nlp::live_iterate::{scaled_iterate, with_current_user_iterate};
use pounce_nlp::return_codes::ApplicationReturnStatus;
use pounce_nlp::solve_statistics::SolveStatistics;
use pounce_nlp::tnlp::TNLP;
use pounce_restoration::resto_alg_builder::RestoAlgorithmBuilder;
use pounce_restoration::resto_inner_solver::{
    InnerBackendFactoryFactory, make_default_restoration_factory_provider,
};
use pounce_restoration::second_opinion_driver::{SecondOpinionOutcome, run_second_opinion_ladder};
use pounce_sensitivity::SensSolve;
use pounce_solve_report::{
    InputDescriptor, ReportBuilder, ReportDetail, status_to_solve_result_num, write_report_file,
};
use pyo3::exceptions::{PyException, PyIOError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use std::cell::RefCell;
use std::rc::Rc;

use crate::nl_problem::PyNlProblem;
use crate::option_values;
use crate::tnlp_bridge::{Interrupt, PyTnlp, PyTnlpInit, call0, decode_structure, flat_array};
use pounce_nlp::tnlp::SparsityRequest;

/// One pounce problem instance. Holds the user object and bound
/// vectors; the underlying `IpoptApplication` is rebuilt per `solve()`
/// so options changes always take effect and warm-start state is owned
/// by the call site.
#[pyclass(name = "Problem", module = "pounce._pounce")]
pub struct PyProblem {
    n: Index,
    m: Index,
    x_l: Vec<Number>,
    x_u: Vec<Number>,
    g_l: Vec<Number>,
    g_u: Vec<Number>,
    /// Held until `solve` mints the bridge state.
    problem_obj: Py<PyAny>,
    /// `problem_obj` when it is a `pounce.NlProblem`: solved on its own
    /// evaluator, with no Python callbacks (gh#1273).
    native: Option<Py<PyNlProblem>>,
    /// Pending options, applied to the freshly-built application at
    /// every `solve()`. We store them as a sequence of typed setters
    /// because `OptionsList` distinguishes string / number / integer.
    str_opts: Vec<(String, String)>,
    num_opts: Vec<(String, Number)>,
    int_opts: Vec<(String, Index)>,
    /// Detected once on construction by probing whether the user object
    /// has `hessian` + `hessianstructure`. If absent, the solver runs
    /// with `hessian_approximation = limited-memory`.
    has_hessian: bool,
    /// Phase 5c §7.3 — SQP warm-start working set queued for the
    /// next solve. Set via `solve(..., working_set=…)`; consumed
    /// once and cleared after the solve completes. The IPM path
    /// ignores this.
    pending_working_set: Option<pounce_qp::WorkingSet>,
    /// Phase 5c §7.3 — most recent SQP working set, written by
    /// `solve` when the SQP path produces one. Retrieved via
    /// `get_working_set()`.
    last_working_set: Option<pounce_qp::WorkingSet>,
    /// User-supplied scaling installed via `set_problem_scaling`.
    /// Forwarded to `PyTnlpInit` on `prepare`, and from there into
    /// `TNLP::get_scaling_parameters`. Only consulted by the IPM when
    /// `nlp_scaling_method=user-scaling`.
    user_scaling: Option<UserScaling>,
    /// Caller-supplied fill-reducing KKT permutation installed via
    /// `set_ordering` (pounce#180 item 1). Forwarded to
    /// `IpoptApplication::set_external_ordering` in `prepare`, which
    /// installs `OrderingMethod::External` on the FERAL backend. `None`
    /// leaves the `feral_ordering` option / env default in charge.
    external_ordering: Option<Vec<usize>>,
    /// Caller-supplied Schur KKT partition installed via
    /// `set_kkt_schur_block` (pounce#180 item 2). Forwarded to
    /// `IpoptApplication::set_kkt_schur_block` in `prepare`. `None` uses the
    /// standard full-space solver.
    kkt_schur_block: Option<Vec<usize>>,
    /// KKT-space block labels for the block-parallel path; `< 0` is the border.
    kkt_blocks: Option<Vec<i32>>,
    /// The same structure in model space: `(variable labels, constraint labels)`.
    model_blocks: Option<(Vec<i32>, Vec<i32>)>,
    /// Declared complementarity pairs `(row, var)`; non-empty routes
    /// `solve()` through `pounce_restoration::mpcc_driver::solve_mpcc`.
    complementarity: Vec<pounce_nlp::mpcc::ComplementarityPair>,
}

/// Per-problem user scaling vector, mirroring `SetIpoptProblemScaling`
/// in the C interface. `x_scaling` / `g_scaling` are `None` when the
/// user wants that axis left unscaled.
#[derive(Clone)]
pub(crate) struct UserScaling {
    pub(crate) obj: Number,
    pub(crate) x_scaling: Option<Vec<Number>>,
    pub(crate) g_scaling: Option<Vec<Number>>,
    /// Which constraint rows the caller gave a factor, `None` for all of
    /// them (`ScalingRequest::g_scaling_given`).
    pub(crate) g_scaling_given: Option<Vec<bool>>,
}

#[pymethods]
impl PyProblem {
    /// `Problem(n, m, problem_obj, lb, ub, cl, cu, *, complementarity)`,
    /// or `Problem(nl)` for a `pounce.NlProblem` `nl`.
    ///
    /// An `NlProblem` (alone, or as `problem_obj` in the full form) is
    /// solved on its native evaluator. Whatever the full form leaves out
    /// is taken from the model: bounds, and the `.nl` complementarity
    /// pairs; `n` and `m` must match it when given.
    #[new]
    #[pyo3(signature = (n=None, m=None, problem_obj=None, lb=None, ub=None, cl=None, cu=None, *, complementarity=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        n: Option<Py<PyAny>>,
        m: Option<i64>,
        problem_obj: Option<Py<PyAny>>,
        lb: Option<Py<PyAny>>,
        ub: Option<Py<PyAny>>,
        cl: Option<Py<PyAny>>,
        cu: Option<Py<PyAny>>,
        complementarity: Option<Vec<(usize, usize)>>,
    ) -> PyResult<Self> {
        // Resolve the two forms. `Problem(nl)` puts the model where `n`
        // goes; every other call is the cyipopt form.
        let model_first = n
            .as_ref()
            .filter(|v| v.bind(py).is_instance_of::<PyNlProblem>())
            .map(|v| v.clone_ref(py));
        let (n, problem_obj): (Option<i64>, Py<PyAny>) = if let Some(model) = model_first {
            if m.is_some() || problem_obj.is_some() {
                return Err(PyValueError::new_err(
                    "Problem(nl): with an NlProblem as the first argument, m and \
                     problem_obj are taken from it; use the full form \
                     Problem(n, m, nl, ...) to pass them",
                ));
            }
            (None, model)
        } else {
            let n = n.map(|v| v.bind(py).extract::<i64>()).transpose()?;
            let obj = problem_obj.ok_or_else(|| {
                PyValueError::new_err(
                    "Problem needs a problem_obj: Problem(n, m, problem_obj, ...) \
                     or Problem(nl) for a pounce.NlProblem",
                )
            })?;
            (n, obj)
        };
        let native: Option<Py<PyNlProblem>> = problem_obj
            .bind(py)
            .downcast::<PyNlProblem>()
            .ok()
            .map(|b| b.clone().unbind());
        let (n, m, lb, ub, cl, cu, complementarity) = match &native {
            Some(nl) => {
                let nl = nl.bind(py).borrow();
                let (nn, nm) = nl.dims();
                if n.is_some_and(|v| v != nn as i64) || m.is_some_and(|v| v != nm as i64) {
                    return Err(PyValueError::new_err(format!(
                        "Problem: n = {}, m = {} do not match the NlProblem's \
                         n = {nn}, m = {nm}",
                        n.map_or("-".into(), |v| v.to_string()),
                        m.map_or("-".into(), |v| v.to_string()),
                    )));
                }
                let [xl, xu, gl, gu] = nl.bounds();
                let or_model = |v: Option<Py<PyAny>>, d: &[Number]| {
                    v.unwrap_or_else(|| d.to_vec().into_pyarray_bound(py).into_any().unbind())
                };
                (
                    nn as i64,
                    nm as i64,
                    Some(or_model(lb, xl)),
                    Some(or_model(ub, xu)),
                    Some(or_model(cl, gl)),
                    Some(or_model(cu, gu)),
                    complementarity.or_else(|| Some(nl.complementarity_pairs())),
                )
            }
            None => {
                let (Some(n), Some(m)) = (n, m) else {
                    return Err(PyValueError::new_err(
                        "Problem: n and m are required unless problem_obj is a \
                         pounce.NlProblem",
                    ));
                };
                (n, m, lb, ub, cl, cu, complementarity)
            }
        };
        if n < 0 {
            return Err(PyValueError::new_err("n must be non-negative"));
        }
        if m < 0 {
            return Err(PyValueError::new_err("m must be non-negative"));
        }
        // PR #50 review S3: guard against silent i64→i32 truncation.
        if n > i32::MAX as i64 {
            return Err(PyValueError::new_err(format!(
                "n = {n} exceeds the solver's signed-32-bit Index range"
            )));
        }
        if m > i32::MAX as i64 {
            return Err(PyValueError::new_err(format!(
                "m = {m} exceeds the solver's signed-32-bit Index range"
            )));
        }
        let n_i = n as Index;
        let m_i = m as Index;
        let x_l = decode_bounds(lb, n_i as usize, f64::NEG_INFINITY)?;
        let x_u = decode_bounds(ub, n_i as usize, f64::INFINITY)?;
        if m_i > 0 && (cl.is_none() || cu.is_none()) {
            return Err(PyValueError::new_err(
                "cl and cu must be provided when m > 0",
            ));
        }
        let g_l = decode_bounds(cl, m_i as usize, f64::NEG_INFINITY)?;
        let g_u = decode_bounds(cu, m_i as usize, f64::INFINITY)?;
        let has_hessian = native.is_some() || {
            let bound = problem_obj.bind(py);
            bound.hasattr("hessian").unwrap_or(false)
                && bound.hasattr("hessianstructure").unwrap_or(false)
        };
        Ok(Self {
            native,
            n: n_i,
            m: m_i,
            x_l,
            x_u,
            g_l,
            g_u,
            problem_obj,
            str_opts: Vec::new(),
            num_opts: Vec::new(),
            int_opts: Vec::new(),
            has_hessian,
            pending_working_set: None,
            last_working_set: None,
            user_scaling: None,
            external_ordering: None,
            kkt_schur_block: None,
            kkt_blocks: None,
            model_blocks: None,
            complementarity: complementarity
                .unwrap_or_default()
                .into_iter()
                .map(|(row, var)| pounce_nlp::mpcc::ComplementarityPair { row, var })
                .collect(),
        })
    }

    /// Set a solver option. Accepts `str`, `int`, `float` or `bool` for
    /// `value`, and the solve sets it as the option's registered type:
    /// an `int` sets a number option (`tol=1`), a whole `float` sets an
    /// integer option (`max_iter=1e4`), and a `str` is parsed as the
    /// option's type (`tol="1e-8"`). `True` and `False` set "yes" and
    /// "no".
    fn add_option(&mut self, name: &str, value: Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(s) = value.extract::<String>() {
            self.str_opts.push((name.to_string(), s));
            return Ok(());
        }
        // Order matters: in Python `bool` is a subclass of `int`, so
        // PyO3 will happily extract `True`/`False` as `1`/`0`. We want
        // cyipopt-style `True → "yes"`, so isinstance-check for `bool`
        // *before* falling through to int extraction.
        let is_bool = value.is_instance_of::<pyo3::types::PyBool>();
        if is_bool {
            if let Ok(b) = value.extract::<bool>() {
                self.str_opts
                    .push((name.to_string(), if b { "yes".into() } else { "no".into() }));
                return Ok(());
            }
        }
        if let Ok(i) = value.extract::<i64>() {
            // Convert with a checked cast: a bare `i as Index` silently
            // *wraps* values outside the signed-32-bit range, so e.g.
            // `max_iter = 2**32 + 3` would truncate to `3` and run without
            // complaint (pounce#276). Reject out-of-range integers instead,
            // quoting the value the *user* passed (not the truncated one),
            // matching how the CLI / Pyomo surfaces reject the same input.
            let converted = Index::try_from(i).map_err(|_| {
                PyValueError::new_err(format!(
                    "add_option({name}): integer value {i} is out of range for \
                     this option (must be between {} and {})",
                    Index::MIN,
                    Index::MAX
                ))
            })?;
            self.int_opts.push((name.to_string(), converted));
            return Ok(());
        }
        if let Ok(f) = value.extract::<f64>() {
            self.num_opts.push((name.to_string(), f));
            return Ok(());
        }
        Err(PyValueError::new_err(format!(
            "add_option({name}): expected str / int / float / bool, got {}",
            value.get_type().name()?
        )))
    }

    /// cyipopt-compat camelCase alias.
    #[pyo3(name = "addOption")]
    #[allow(non_snake_case)]
    fn add_option_camel(&mut self, name: &str, value: Bound<'_, PyAny>) -> PyResult<()> {
        self.add_option(name, value)
    }

    /// Solve the problem. Returns `(x, info_dict)`.
    ///
    /// `lagrange`, `zl`, `zu` seed the initial multipliers (internal
    /// conventions: `+λ` with `L = f + λᵀg`, non-negative bound
    /// multipliers). Under `warm_start_init_point=yes`, a NaN entry
    /// means "unseeded": the warm-start initializer substitutes its
    /// own resolved default (`bound_mult_init_val` for `zl`/`zu`, the
    /// warm path's 0 for `lagrange`) before its clamps. NaN is part of
    /// the warm-start contract ONLY: the batched solver's multiplier
    /// seeds and the SQP `working_set` arrays do not route through the
    /// warm-start initializer and must not contain NaN.
    ///
    /// The optional `working_set` kwarg (Phase 5c §7.3) accepts a
    /// 2-tuple `(bounds, constraints)` of numpy int arrays
    /// (length `n` and `m` respectively, status codes 0..=3), indexed
    /// like `x` and `g`: entry `i` is variable `i` / constraint row `i`
    /// in the problem's own order (a fixed variable reads 3).
    /// Consumed only by the SQP path (`algorithm = active-set-sqp`);
    /// the IPM ignores it. When provided, it overrides any value
    /// previously stashed via `set_working_set`. After every SQP
    /// solve `info_dict["working_set"]` holds the final working
    /// set, and `get_working_set()` returns the same tuple.
    /// The declared complementarity pairs, `[(row, var), ...]`.
    #[getter]
    fn complementarity(&self) -> Vec<(usize, usize)> {
        self.complementarity
            .iter()
            .map(|p| (p.row, p.var))
            .collect()
    }

    /// The current iterate, for an `intermediate` callback, as cyipopt's
    /// `get_current_iterate` gives it: a dict of `x`, `mult_x_L`,
    /// `mult_x_U`, `g` and `mult_g`, in this problem's order and units,
    /// the values `solve` would report if the solve ended at this
    /// iteration. With `scaled=True` they are in the scaled problem the
    /// algorithm solves. `None` outside an `intermediate` call, and during
    /// restoration, where the iterate is the restoration problem's.
    ///
    /// The receiver is `&Bound<Self>`, not `&self`, so the call does not
    /// borrow the `Problem`: `solve` holds it mutably for the whole solve,
    /// and this is called from inside that solve.
    #[pyo3(signature = (scaled = false))]
    fn get_current_iterate<'py>(
        slf: &Bound<'py, Self>,
        scaled: bool,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        let py = slf.py();
        with_current_user_iterate(|it| {
            let rescaled;
            let it = if scaled {
                rescaled = scaled_iterate(it);
                &rescaled
            } else {
                it
            };
            let d = PyDict::new_bound(py);
            d.set_item("x", it.x.clone().into_pyarray_bound(py))?;
            d.set_item("mult_x_L", it.z_l.clone().into_pyarray_bound(py))?;
            d.set_item("mult_x_U", it.z_u.clone().into_pyarray_bound(py))?;
            d.set_item("g", it.g.clone().into_pyarray_bound(py))?;
            d.set_item("mult_g", it.lambda.clone().into_pyarray_bound(py))?;
            Ok(d)
        })
        .transpose()
    }

    #[pyo3(signature = (x0=None, lagrange=None, zl=None, zu=None, working_set=None, report_path=None, report_detail=None))]
    fn solve<'py>(
        &mut self,
        py: Python<'py>,
        x0: Option<Py<PyAny>>,
        lagrange: Option<Py<PyAny>>,
        zl: Option<Py<PyAny>>,
        zu: Option<Py<PyAny>>,
        working_set: Option<Py<PyAny>>,
        report_path: Option<String>,
        report_detail: Option<String>,
    ) -> PyResult<(Bound<'py, PyArray1<Number>>, Bound<'py, PyDict>)> {
        let (mut app, bridge) = self.prepare(py, x0, lagrange, zl, zu)?;
        // A Full-detail solve report needs the per-iteration trace, which is
        // only captured when explicitly enabled before the solve — mirrors the
        // CLI's `--json-detail full` path (pounce#187).
        let want_iter_history = report_path.is_some() && report_detail.as_deref() == Some("full");
        if want_iter_history {
            app.enable_iter_history();
        }
        // Per-call working_set overrides any pending one set via
        // `set_working_set`. Either path lands as
        // `IpoptApplication::set_sqp_warm_start`.
        let ws_for_solve = match working_set {
            Some(obj) => Some(decode_working_set(
                py,
                &obj,
                self.n as usize,
                self.m as usize,
            )?),
            None => self.pending_working_set.take(),
        };
        if let Some(ws) = ws_for_solve {
            // PR #50 review A3: warn if the caller supplied a
            // working set but the algorithm wasn't switched to the
            // SQP path. The IPM silently ignores `set_sqp_warm_start`,
            // so users could otherwise lose their warm-start data
            // without any hint that something was misconfigured.
            let sqp_selected = self
                .str_opts
                .iter()
                .any(|(k, v)| k == "algorithm" && v.eq_ignore_ascii_case("active-set-sqp"));
            if !sqp_selected {
                let warnings = py.import_bound("warnings")?;
                let _ = warnings.call_method1(
                    "warn",
                    ("working_set was supplied but `algorithm` is not \
                         \"active-set-sqp\"; the IPM path ignores working sets. \
                         Either call add_option(\"algorithm\", \"active-set-sqp\") \
                         before solve(), or drop the working_set argument.",),
                );
            }
            // Seed the warm-start payload from the same x0 / dual
            // inputs the bridge already received. Falling back to
            // all-zeros here (the previous behavior) silently ignored
            // the caller's `x0=` argument and started the SQP from
            // x=0, which on bound-constrained or JAX-built NLPs is
            // typically far outside the feasible region and produces
            // a degenerate KKT at iter 0. See gh#57.
            let bridge_ref = bridge.borrow();
            let x_warm = bridge_ref.state.x0.clone();
            let lambda_g_warm = bridge_ref
                .state
                .lam0
                .clone()
                .unwrap_or_else(|| vec![0.0; self.m as usize]);
            let zl_warm = bridge_ref.state.z_l0.as_deref();
            let zu_warm = bridge_ref.state.z_u0.as_deref();
            // SQP's `lambda_x` follows IPOPT's user-facing
            // convention `lambda_x = z_l − z_u`. When the caller
            // supplies neither, leave it at zero. Everything here is in
            // the caller's space (`g` order, unscaled, full `n`);
            // `set_sqp_warm_start` maps it into the algorithm's.
            let lambda_x_warm = match (zl_warm, zu_warm) {
                (Some(zl), Some(zu)) => zl.iter().zip(zu).map(|(l, u)| l - u).collect(),
                (Some(zl), None) => zl.to_vec(),
                (None, Some(zu)) => zu.iter().map(|u| -u).collect(),
                (None, None) => vec![0.0; self.n as usize],
            };
            drop(bridge_ref);
            app.set_sqp_warm_start(pounce_algorithm::sqp::SqpIterates {
                x: x_warm,
                lambda_g: lambda_g_warm,
                lambda_x: lambda_x_warm,
                working: Some(ws),
            });
        }
        // Release the GIL across `optimize_tnlp` so independent
        // `Problem` instances on different OS threads can run their
        // IPM iterations in parallel. Every TNLP callback (`eval_f`,
        // `eval_grad_f`, `eval_g`, `eval_jac_g`, `eval_h`,
        // `intermediate_callback`) in `tnlp_bridge.rs` already takes
        // its own `Python::with_gil(...)` before touching Python
        // state, so re-acquiring the GIL inside the call is safe
        // and serialized by Python the usual way.
        //
        // SAFETY: `app` and `bridge` carry `Rc<RefCell<…>>` (because
        // `pounce_nlp` uses single-threaded refcounting throughout).
        // PyO3's `allow_threads` requires `Send`, so we wrap both
        // moves in a transparent `SendGuard`. The closure does *not*
        // actually cross OS threads — `Python::allow_threads` runs
        // its body on the calling thread after `PyEval_SaveThread`,
        // so the `Rc` refcount and `RefCell` borrow flag are only
        // ever touched by this one thread (no concurrent access, no
        // happens-before issue with the eventual `Drop`).
        struct SendGuard<T>(T);
        unsafe impl<T> Send for SendGuard<T> {}
        impl<T> SendGuard<T> {
            fn into_inner(self) -> T {
                self.0
            }
            fn new(v: T) -> Self {
                Self(v)
            }
        }
        // Method-call captures (vs. field-access `.0`) defeat the
        // 2021-edition disjoint-capture rule, so the closure captures
        // the whole `SendGuard<T>` (which is `Send` by our `unsafe
        // impl`) rather than peeking at the inner `Rc` directly.
        let app_guard = SendGuard::new(app);
        let bridge_guard = SendGuard::new(bridge);
        let pairs = self.complementarity.clone();
        #[allow(clippy::type_complexity)]
        let (status, stats, second_opinion, second_opinion_log, mpcc_result, app_back, bridge_back): (
            ApplicationReturnStatus,
            SolveStatistics,
            SecondOpinionOutcome,
            Vec<String>,
            Option<Result<pounce_restoration::mpcc_driver::MpccOutcome, String>>,
            SendGuard<IpoptApplication>,
            SendGuard<Rc<RefCell<PyTnlp>>>,
        ) = py.allow_threads(move || {
            let mut app = app_guard.into_inner();
            let bridge = bridge_guard.into_inner();
            let bridge_for_solve: Rc<RefCell<dyn TNLP>> = bridge.clone();
            // The run-ending `EXIT:` / `POUNCE <version>:` verdict belongs to the
            // whole run, not to each attempt. Deferred from here through the
            // second-opinion ladder below, which releases it and prints it once
            // with the status that actually ships. Without this, every retry
            // driver's attempt printed its own verdict and a run that recovered
            // reported a mid-run one that read as the final answer.
            app.defer_end_verdict();
            // Declared complementarity: the driver chooses the formulation,
            // runs the lowered solves and certifies the answer; it replaces
            // the single solve and the second-opinion ladder, which both
            // assume one solve of one model.
            if !pairs.is_empty() {
                let mut lines: Vec<String> = Vec::new();
                let res = pounce_restoration::mpcc_driver::solve_mpcc(
                    &mut app,
                    bridge_for_solve,
                    pairs,
                    &mut |line| lines.push(line.to_string()),
                );
                let (status, stats, mpcc) = match res {
                    Ok(out) => (out.status, out.statistics.clone(), Ok(out)),
                    Err(e) => (
                        ApplicationReturnStatus::InvalidProblemDefinition,
                        app.statistics(),
                        Err(e),
                    ),
                };
                if app.release_end_verdict() {
                    app.print_end_verdict(status);
                }
                return (
                    status,
                    stats.clone(),
                    SecondOpinionOutcome::unchanged(status, stats),
                    lines,
                    Some(mpcc),
                    SendGuard::new(app),
                    SendGuard::new(bridge),
                );
            }
            let status = app.optimize_tnlp(bridge_for_solve);
            let stats = app.statistics();
            // Second-opinion ladder: an `Infeasible_Problem_Detected` or
            // `Invalid_Number_Detected` gets re-solved along up to three
            // deliberately different trajectories before it is believed, and a
            // re-solve is promoted only if it converges. A converged solve —
            // which is nearly all of them — pays nothing: the ladder inspects
            // the status and returns.
            //
            // This is on by default here for the same reason it is in the CLI,
            // only more so: a caller reaching POUNCE from a modelling layer is
            // the one most likely to hand over an uninitialized starting
            // point, and an all-zero start is where a squared slack loses rank
            // or a log/sqrt goes non-finite. The three `*_retry` options turn
            // individual rungs off.
            //
            // Deliberately *not* wired into `solve_nlp_batch`: a failed start
            // is routine in a multi-start search, and up to three extra solves
            // per failed start is a large multiplier for no benefit there.
            let mut lines: Vec<String> = Vec::new();
            let outcome = run_second_opinion_ladder(
                &mut app,
                bridge.clone() as Rc<RefCell<dyn TNLP>>,
                status,
                stats.clone(),
                &mut |line| lines.push(line.to_string()),
            );
            (
                outcome.status,
                outcome.statistics.clone(),
                outcome,
                lines,
                None,
                SendGuard::new(app),
                SendGuard::new(bridge),
            )
        });
        let app = app_back.into_inner();
        let bridge = bridge_back.into_inner();
        bridge.borrow().state.interrupt.raise()?;
        let mpcc_outcome = match mpcc_result {
            Some(Err(e)) => {
                return Err(PyValueError::new_err(format!(
                    "cannot solve this model's complementarity constraints: {e}"
                )));
            }
            Some(Ok(out)) => Some(out),
            None => None,
        };
        // Pick up any working set the SQP path produced; surface
        // it in the info dict and stash on the Problem instance.
        self.last_working_set = app.last_sqp_working_set().cloned();
        let info = build_info_dict(
            py,
            &bridge.borrow(),
            status,
            &stats,
            app.warm_start_diagnostics(),
        )?;
        let ws_obj: PyObject = match &self.last_working_set {
            Some(ws) => encode_working_set(py, ws).into_any().unbind(),
            None => py.None(),
        };
        info.set_item("working_set", ws_obj)?;
        // What the second-opinion ladder did, if it ran at all: `None` on the
        // overwhelmingly common path where the solve did not fail in a way the
        // ladder second-guesses. When it did run, `tried` names the rungs in
        // order and `promoted_by` names the one whose re-solve was adopted
        // (`None` if the original verdict survived every rung). `log` is the
        // progress narration the CLI prints to stderr, collected rather than
        // printed so an embedder is not spammed on someone else's stream.
        // `proved_infeasible` (gh#1277) names presolve's proof when that proof
        // is why no rung ran (`tried` is then empty), and is `None` otherwise.
        let so_obj: PyObject = if second_opinion.reportable() {
            let d = PyDict::new_bound(py);
            d.set_item("tried", PyList::new_bound(py, &second_opinion.tried))?;
            d.set_item("promoted_by", second_opinion.promoted_by)?;
            d.set_item(
                "proved_infeasible",
                second_opinion.proved_infeasible.map(|p| p.summary()),
            )?;
            d.set_item("log", PyList::new_bound(py, &second_opinion_log))?;
            d.into_any().unbind()
        } else {
            py.None()
        };
        info.set_item("second_opinion", so_obj)?;
        // What the complementarity driver did (`None` without declared
        // pairs): which formulation answered, every lowered solve, and the
        // stationarity class of the reported point.
        let cc_obj: PyObject = match &mpcc_outcome {
            None => py.None(),
            Some(out) => {
                let d = PyDict::new_bound(py);
                d.set_item("accepted_by", out.accepted_by.map(|s| s.label()))?;
                // A weakly stationary point reported when no stage answered.
                d.set_item("fallback", out.fallback.map(|s| s.label()))?;
                d.set_item("n_solves", out.solves.len())?;
                d.set_item("total_iterations", out.total_iterations)?;
                d.set_item("max_abs_product", out.max_abs_product)?;
                let stages: Vec<(&str, Option<Number>, String, usize, Number)> = out
                    .solves
                    .iter()
                    .map(|r| {
                        (
                            r.stage.label(),
                            r.tau,
                            format!("{:?}", r.status),
                            r.iterations,
                            r.max_abs_product,
                        )
                    })
                    .collect();
                d.set_item("solves", stages)?;
                let cert: PyObject = match &out.certificate {
                    None => py.None(),
                    Some(c) => {
                        let cd = PyDict::new_bound(py);
                        let class = match c.class {
                            pounce_algorithm::mpcc::StationarityClass::S => "S",
                            pounce_algorithm::mpcc::StationarityClass::W => "W",
                            pounce_algorithm::mpcc::StationarityClass::None => "none",
                            pounce_algorithm::mpcc::StationarityClass::NotSearched => {
                                "not_searched"
                            }
                        };
                        cd.set_item("class", class)?;
                        cd.set_item("n_pairs", c.n_pairs)?;
                        cd.set_item("n_biactive", c.n_biactive)?;
                        cd.set_item("n_neither", c.n_neither)?;
                        cd.set_item("multipliers_unique", c.multipliers_unique)?;
                        cd.set_item("residual", c.residual)?;
                        cd.set_item("resid_tol", c.resid_tol)?;
                        cd.set_item("primal_violation", c.primal_violation)?;
                        cd.set_item("feasible", c.feasible)?;
                        cd.set_item("tight", c.tight)?;
                        cd.into_any().unbind()
                    }
                };
                d.set_item("certificate", cert)?;
                // The B-stationarity check of the reported point (run when it
                // is feasible and not certified S; S implies B), and how many
                // branch NLPs moved the point off a non-B-stationary one.
                let b: PyObject = match &out.b_check {
                    None => py.None(),
                    Some(bc) => {
                        use pounce_algorithm::mpcc::BVerdict;
                        let bd = PyDict::new_bound(py);
                        let (verdict, reason) = match &bc.verdict {
                            BVerdict::B => ("B", None),
                            BVerdict::NotB { .. } => ("not_B", None),
                            BVerdict::NotChecked(why) => ("not_checked", Some(*why)),
                        };
                        bd.set_item("verdict", verdict)?;
                        bd.set_item("reason", reason)?;
                        bd.set_item("n_biactive", bc.n_biactive)?;
                        bd.set_item("branches_solved", bc.branches_solved)?;
                        bd.set_item("enumerated", bc.enumerated)?;
                        bd.into_any().unbind()
                    }
                };
                d.set_item("b_stationarity", b)?;
                d.set_item("escapes", out.escapes)?;
                d.set_item("lifted", out.lifted)?;
                // How complementary the reported point is (largest
                // min(|G|, |H|)), and what the branch re-solve did, if it ran.
                d.set_item("natural_residual", out.natural_residual)?;
                let polish: PyObject = match &out.polish {
                    None => py.None(),
                    Some(p) => {
                        let pd = PyDict::new_bound(py);
                        pd.set_item("taken", p.taken)?;
                        pd.set_item("residual_before", p.residual_before)?;
                        pd.set_item(
                            "residual_after",
                            p.residual_after.is_finite().then_some(p.residual_after),
                        )?;
                        pd.set_item("reason", p.reason.as_deref())?;
                        pd.into_any().unbind()
                    }
                };
                d.set_item("polish", polish)?;
                // The residual above which that re-solve runs (10·tol).
                d.set_item("polish_threshold", out.polish_threshold)?;
                d.set_item(
                    "summary",
                    pounce_algorithm::mpcc::describe_outcome(
                        out.reported,
                        out.solves.len(),
                        out.total_iterations,
                        out.max_abs_product,
                        out.certificate.as_ref(),
                    ),
                )?;
                d.into_any().unbind()
            }
        };
        info.set_item("complementarity", cc_obj)?;
        // Per-subsystem wall-clock breakdown (seconds) of this solve
        // (pounce#180 item 3). `info["timing"]` is a dict keyed by
        // subsystem (`overall_alg`, the linear-algebra split, and the
        // per-callback objective/gradient/constraint/Jacobian/Hessian
        // eval split); `info["wall_time"]` mirrors the overall total for
        // convenience. Lets a reduced-space / variable-aggregation caller
        // attribute runtime (e.g. densified-Hessian eval cost) directly
        // instead of inferring it.
        //
        // NOTE (issue #190): the *detailed* per-subsystem timers are gated
        // on the `timing_statistics` option (default "no"), matching
        // upstream Ipopt — running them unconditionally costs two
        // `getrusage` syscalls per timed section, which is 16-20% of busy
        // CPU on fast-objective NLPs. So every key except `overall_alg`
        // (and `wall_time`) is reported as `0.0` unless the caller passes
        // `timing_statistics="yes"`. `overall_alg`/`wall_time` are always
        // populated.
        let timing = app.timing_stats();
        let timing_dict = PyDict::new_bound(py);
        for (label, secs) in timing.wall_time_breakdown() {
            timing_dict.set_item(label, secs)?;
        }
        info.set_item("wall_time", timing.overall_alg.total_wallclock_time())?;
        info.set_item("timing", timing_dict)?;
        // Linear-solver post-mortem: factorization counts, fill, the work
        // and pivoting totals, and the Schur breakdown when that path ran.
        // Same keys as the solve report's `linear_solver` object. `None`
        // when the backend does not self-instrument (MA57, custom factories).
        let linsol = app.linear_solver_summary().filter(|s| !s.is_empty());
        let linsol_obj: PyObject = match &linsol {
            Some(s) => linear_solver_dict(py, s)?.into_any().unbind(),
            None => py.None(),
        };
        info.set_item("linear_solver", linsol_obj)?;
        // Optional `pounce.solve-report/v1` JSON, written by the canonical
        // Rust writer (same schema as the CLI's `--json-output`), so callers
        // like the pip GAMS link can emit a FAIR solve report without the
        // report writer being reimplemented in Python (pounce#187).
        if let Some(path) = report_path {
            write_solve_report(
                &path,
                report_detail.as_deref(),
                self.n,
                self.m,
                &stats,
                status,
                &bridge.borrow().state,
                linsol,
                &second_opinion,
                mpcc_outcome.as_ref(),
            )?;
        }
        let x_out = bridge.borrow().state.final_x.clone().into_pyarray_bound(py);
        Ok((x_out, info))
    }

    /// Stash a warm-start working set consumed by the next
    /// `solve()` call. Equivalent to passing `working_set=` to
    /// `solve()`, but useful when configuring the problem ahead
    /// of time. Only consulted by the SQP path.
    fn set_working_set(&mut self, py: Python<'_>, working_set: Py<PyAny>) -> PyResult<()> {
        let ws = decode_working_set(py, &working_set, self.n as usize, self.m as usize)?;
        self.pending_working_set = Some(ws);
        Ok(())
    }

    /// Drop any pending warm-start working set without solving.
    fn clear_working_set(&mut self) {
        self.pending_working_set = None;
    }

    /// Return the most recent SQP working set as a
    /// `(bounds, constraints)` tuple of numpy int8 arrays, or
    /// `None` when no SQP solve has run.
    fn get_working_set<'py>(&self, py: Python<'py>) -> Option<Bound<'py, pyo3::types::PyTuple>> {
        self.last_working_set
            .as_ref()
            .map(|ws| encode_working_set(py, ws))
    }

    /// Install user-supplied NLP scaling. Mirrors
    /// `SetIpoptProblemScaling` in the C interface.
    ///
    /// * `obj_scaling` — multiplier applied to the objective (and the
    ///   final reported value is divided back out).
    /// * `x_scaling` — length-`n` per-variable factors, applied as a
    ///   change of variables `x_scaled[i] = x_scaling[i] * x[i]`
    ///   (gh#486). Everything the solve reports back, including `x` and
    ///   the bound multipliers, is in your own units. A factor that is
    ///   not finite and positive fails the solve with an explanation.
    /// * `g_scaling` — length-`m` per-constraint factors, or `None`
    ///   to leave constraint scaling off.
    /// * `g_scaling_given` — length-`m` booleans, `False` for a row the
    ///   caller gave no factor, or `None` when every row in `g_scaling`
    ///   was given. Under `nlp_scaling_untagged_constr="gradient-based"`
    ///   a row marked `False` gets the gradient-based row factor instead
    ///   of its `g_scaling` entry, the same rule the `.nl` path applies to
    ///   a row with no `scaling_factor` suffix entry. Otherwise it is not
    ///   read. It needs `g_scaling`: without row factors no row has one,
    ///   so passing it alone raises `ValueError`.
    ///
    /// The scaling only takes effect when `nlp_scaling_method` is set
    /// to `"user-scaling"`. Call once before `solve()`; cleared by
    /// `clear_problem_scaling()`.
    #[pyo3(signature = (obj_scaling, x_scaling=None, g_scaling=None, g_scaling_given=None))]
    fn set_problem_scaling(
        &mut self,
        obj_scaling: Number,
        x_scaling: Option<Py<PyAny>>,
        g_scaling: Option<Py<PyAny>>,
        g_scaling_given: Option<Vec<bool>>,
    ) -> PyResult<()> {
        let x = x_scaling
            .map(|v| extract_f64_vec(&v, self.n as usize, "x_scaling"))
            .transpose()?;
        let g = g_scaling
            .map(|v| extract_f64_vec(&v, self.m as usize, "g_scaling"))
            .transpose()?;
        if let Some(given) = &g_scaling_given {
            if g.is_none() {
                return Err(PyValueError::new_err(
                    "g_scaling_given needs g_scaling: without row factors no row has one",
                ));
            }
            if given.len() != self.m as usize {
                return Err(PyValueError::new_err(format!(
                    "g_scaling_given: expected length {}, got {}",
                    self.m,
                    given.len()
                )));
            }
        }
        self.user_scaling = Some(UserScaling {
            obj: obj_scaling,
            x_scaling: x,
            g_scaling: g,
            g_scaling_given,
        });
        Ok(())
    }

    /// Drop any installed user scaling. The next `solve()` will rely
    /// on the active `nlp_scaling_method` (the default `"gradient-based"`
    /// computes scales from the starting-point gradients).
    fn clear_problem_scaling(&mut self) {
        self.user_scaling = None;
    }

    /// Install a caller-supplied fill-reducing permutation for the KKT
    /// linear solver (pounce#180 item 1 / FERAL#107). Lets a structure-
    /// aware presolve hand pounce a block-triangular / Schur ordering the
    /// generic AMD/METIS pass cannot see (Parker, Garcia & Bent,
    /// arXiv:2602.17968).
    ///
    /// `perm` is a **0-based, new-to-old permutation** (`perm[k]` is the
    /// original index that becomes index `k`) given as a sequence or
    /// numpy integer array. Its length must equal the **augmented KKT
    /// system dimension** (variables + slacks + constraint duals), *not*
    /// the problem's `n`; supplying the wrong length or a non-bijection
    /// makes the first factorization fail with a solver error rather than
    /// return a wrong answer — the ordering only changes fill/time, never
    /// the solution. Only the default FERAL backend honors it.
    ///
    /// Persistent config: call once before `solve()`; it applies to every
    /// subsequent solve until `clear_ordering()`. Negative indices are
    /// rejected here; the bijection check happens in FERAL.
    fn set_ordering(&mut self, perm: Py<PyAny>) -> PyResult<()> {
        let idx = extract_index_vec_inferred(&perm, "ordering")?;
        let mut out = Vec::with_capacity(idx.len());
        for v in idx {
            if v < 0 {
                return Err(PyValueError::new_err(
                    "ordering: permutation indices must be non-negative (0-based)",
                ));
            }
            out.push(v as usize);
        }
        self.external_ordering = Some(out);
        Ok(())
    }

    /// Drop any installed external KKT ordering, restoring the
    /// `feral_ordering` option / `POUNCE_FERAL_ORDERING` default.
    fn clear_ordering(&mut self) {
        self.external_ordering = None;
    }

    /// The currently-installed external KKT permutation as a numpy int64
    /// array, or `None` if none is set.
    fn get_ordering<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<i64>>> {
        self.external_ordering.as_ref().map(|p| {
            p.iter()
                .map(|&v| v as i64)
                .collect::<Vec<_>>()
                .into_pyarray_bound(py)
        })
    }

    /// Install a block-triangular / Schur KKT partition (pounce#180 item 2).
    /// Lets a structure-aware presolve hand pounce the reducible block of the
    /// KKT system (e.g. from a reduced-space / variable-aggregation analysis,
    /// Parker, Garcia & Bent, arXiv:2602.17968): that block is
    /// Schur-complemented out and only the two diagonal blocks are factorized,
    /// with inertia recovered a priori via Sylvester's law.
    ///
    /// `indices` are **KKT-space indices** (`0..dim`, where
    /// `dim = n + n_slack + n_eq + n_ineq` in the solver's internal
    /// `x, slack, eq-dual, ineq-dual` block order) given as a sequence or numpy
    /// integer array. The Schur block should be a **small** fraction of the
    /// system (the method wins only when it is much smaller than the eliminated
    /// block); when the partition is unsuitable (too large, malformed, or the
    /// backend errors) the solver falls back to the standard full-space path
    /// transparently, so a stray hook never breaks a solve. Honored only on the
    /// default feral + exact-Hessian path. Negative indices are rejected.
    ///
    /// Persistent config: call once before `solve()`; drop with
    /// `clear_kkt_schur_block()`.
    fn set_kkt_schur_block(&mut self, indices: Py<PyAny>) -> PyResult<()> {
        let idx = extract_index_vec_inferred(&indices, "kkt_schur_block")?;
        let mut out = Vec::with_capacity(idx.len());
        for v in idx {
            if v < 0 {
                return Err(PyValueError::new_err(
                    "kkt_schur_block: indices must be non-negative (0-based KKT indices)",
                ));
            }
            out.push(v as usize);
        }
        self.kkt_schur_block = Some(out);
        Ok(())
    }

    /// Declare the block structure in the model's own terms: one block id per
    /// variable and per constraint, negative for the shared ones.
    ///
    /// The natural form for a structured model — "this variable is shared,
    /// everything in scenario `k` is block `k`" — with pounce mapping it to
    /// KKT indices itself (fixed variables, the equality / inequality split).
    /// Blocks must couple only through the shared entries; when they do not,
    /// or the lengths do not match the problem, the solve falls back to the
    /// standard solver and `info["linear_solver"]["blocks"]` stays `None`.
    ///
    /// Each block is then factored independently and in parallel, with a Schur
    /// complement on the shared columns. Honored on the default feral +
    /// exact-Hessian path.
    ///
    /// Persistent config; drop it with `clear_block_structure()`.
    fn set_block_structure(
        &mut self,
        var_blocks: Py<PyAny>,
        con_blocks: Py<PyAny>,
    ) -> PyResult<()> {
        let v = extract_index_vec_inferred(&var_blocks, "block structure (variables)")?;
        let c = extract_index_vec_inferred(&con_blocks, "block structure (constraints)")?;
        if v.len() != self.n as usize || c.len() != self.m as usize {
            return Err(PyValueError::new_err(format!(
                "block structure: expected {} variable and {} constraint labels, got {} and {}",
                self.n,
                self.m,
                v.len(),
                c.len()
            )));
        }
        self.model_blocks = Some((
            v.into_iter().map(|x| x as i32).collect(),
            c.into_iter().map(|x| x as i32).collect(),
        ));
        Ok(())
    }

    /// Drop any declared model-space block structure.
    fn clear_block_structure(&mut self) {
        self.model_blocks = None;
    }

    /// Install a block-parallel KKT partition (structured-KKT Phase 5b).
    ///
    /// `labels` are **KKT-space block ids** (`0..dim`, in the solver's
    /// internal `x, slack, eq-dual, ineq-dual` block order), one per KKT
    /// index, with any negative value marking the shared border: blocks couple
    /// to the border and never to each other. Each block is then factored
    /// independently and in parallel, with a Schur complement on the border
    /// and inertia by Haynsworth additivity.
    ///
    /// For arrowhead systems — scenarios, contingencies, or any blocks sharing
    /// a few global columns. When the partition does not match the matrix (an
    /// entry joining two blocks), or a block is singular, the solve falls back
    /// to the standard solver transparently; `info["linear_solver"]["blocks"]`
    /// is present only when the block path actually factored. Honored on the
    /// default feral + exact-Hessian path.
    ///
    /// Pass an empty sequence to ask the solver to *detect* the structure from
    /// the assembled KKT (equivalent to the `kkt_block_detect=yes` option).
    ///
    /// Persistent config: call once before `solve()`; drop with
    /// `clear_kkt_block_structure()`.
    fn set_kkt_block_structure(&mut self, labels: Py<PyAny>) -> PyResult<()> {
        let idx = extract_index_vec_inferred(&labels, "kkt_block_structure")?;
        self.kkt_blocks = Some(idx.into_iter().map(|v| v as i32).collect());
        Ok(())
    }

    /// Drop any installed block partition, restoring the standard solver.
    fn clear_kkt_block_structure(&mut self) {
        self.kkt_blocks = None;
    }

    /// The currently-installed block partition as a numpy int64 array, or
    /// `None`.
    fn get_kkt_block_structure<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<i64>>> {
        self.kkt_blocks.as_ref().map(|p| {
            p.iter()
                .map(|&v| v as i64)
                .collect::<Vec<_>>()
                .into_pyarray_bound(py)
        })
    }

    /// Drop any installed Schur KKT partition, restoring the standard
    /// full-space solver.
    fn clear_kkt_schur_block(&mut self) {
        self.kkt_schur_block = None;
    }

    /// The currently-installed Schur KKT partition as a numpy int64 array, or
    /// `None` if none is set.
    fn get_kkt_schur_block<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<i64>>> {
        self.kkt_schur_block.as_ref().map(|p| {
            p.iter()
                .map(|&v| v as i64)
                .collect::<Vec<_>>()
                .into_pyarray_bound(py)
        })
    }

    /// A snapshot of the pending option list, as the 3-tuple
    /// `(string_opts, number_opts, integer_opts)` where each element is
    /// a list of `(name, value)` pairs in the order `add_option`
    /// recorded them.
    ///
    /// Paired with `restore_options`, this is what makes a **scoped**
    /// option overlay possible (pounce#607). `add_option` is
    /// append-only: there is otherwise no way to take back an option a
    /// helper set for the duration of one solve, which is how the
    /// Python `solve(warm_start=…)` wrapper used to leave its enabling
    /// options behind on the Problem for every later solve.
    fn options_snapshot<'py>(&self, py: Python<'py>) -> Bound<'py, PyTuple> {
        let strs = PyList::new_bound(py, self.str_opts.iter().map(|(k, v)| (k, v)));
        let nums = PyList::new_bound(py, self.num_opts.iter().map(|(k, v)| (k, *v)));
        let ints = PyList::new_bound(py, self.int_opts.iter().map(|(k, v)| (k, *v as i64)));
        PyTuple::new_bound(py, [strs.into_any(), nums.into_any(), ints.into_any()])
    }

    /// Replace the pending option list wholesale with a snapshot taken
    /// by `options_snapshot`. Every `add_option` made since the snapshot
    /// is undone — including one that introduced a name that had never
    /// been set, which no sequence of `add_option` calls can express.
    fn restore_options(&mut self, snapshot: &Bound<'_, PyAny>) -> PyResult<()> {
        let (strs, nums, ints): (
            Vec<(String, String)>,
            Vec<(String, Number)>,
            Vec<(String, i64)>,
        ) = snapshot.extract().map_err(|e| {
            PyValueError::new_err(format!(
                "restore_options: expected a 3-tuple from options_snapshot() \
                 (string / number / integer option pairs): {e}"
            ))
        })?;
        let mut int_opts = Vec::with_capacity(ints.len());
        for (k, v) in ints {
            let converted = Index::try_from(v).map_err(|_| {
                PyValueError::new_err(format!(
                    "restore_options({k}): integer value {v} is out of range \
                     (must be between {} and {})",
                    Index::MIN,
                    Index::MAX
                ))
            })?;
            int_opts.push((k, converted));
        }
        self.str_opts = strs;
        self.num_opts = nums;
        self.int_opts = int_opts;
        Ok(())
    }

    /// The bounds this Problem was constructed with, as the 4-tuple of
    /// float ndarrays `(lb, ub, cl, cu)`. Read-only; bounds are fixed at
    /// construction. Used by `pounce.WarmStart` to fingerprint the box a
    /// warm start was captured against (pounce#607).
    fn get_bounds<'py>(&self, py: Python<'py>) -> Bound<'py, PyTuple> {
        PyTuple::new_bound(
            py,
            [
                self.x_l.clone().into_pyarray_bound(py).into_any(),
                self.x_u.clone().into_pyarray_bound(py).into_any(),
                self.g_l.clone().into_pyarray_bound(py).into_any(),
                self.g_u.clone().into_pyarray_bound(py).into_any(),
            ],
        )
    }

    /// The user scaling installed by `set_problem_scaling`, as
    /// `(obj_scaling, x_scaling, g_scaling)` with `None` for an axis
    /// left unscaled, or `None` when no user scaling is installed. The
    /// factors are returned as installed. Which rows were given one is
    /// `get_problem_scaling_given()`.
    fn get_problem_scaling<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyTuple>> {
        self.user_scaling.as_ref().map(|s| {
            let x: PyObject = match &s.x_scaling {
                Some(v) => v.clone().into_pyarray_bound(py).into_any().unbind(),
                None => py.None(),
            };
            let g: PyObject = match &s.g_scaling {
                Some(v) => v.clone().into_pyarray_bound(py).into_any().unbind(),
                None => py.None(),
            };
            PyTuple::new_bound(py, [s.obj.into_py(py), x, g])
        })
    }

    /// The `g_scaling_given` installed by `set_problem_scaling`, as a
    /// bool array, or `None` when it was not passed or no user scaling is
    /// installed. `None` with `g_scaling` set means every row was given
    /// its factor.
    fn get_problem_scaling_given<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyAny>> {
        self.user_scaling
            .as_ref()
            .and_then(|s| s.g_scaling_given.clone())
            .map(|v| v.into_pyarray_bound(py).into_any())
    }

    /// The `problem_obj` this Problem was constructed with. Exposed so
    /// Python-side helpers can interrogate the model's declared
    /// structure (`jacobianstructure` / `hessianstructure`) without the
    /// caller having to thread the object through alongside the Problem.
    #[getter]
    fn problem_obj(&self, py: Python<'_>) -> Py<PyAny> {
        self.problem_obj.clone_ref(py)
    }

    /// Solve, then run a parametric sensitivity step at the converged
    /// iterate. Returns `(x, info_dict)`; `info_dict` includes the
    /// extra keys `dx`, `dx_full`, `reduced_hessian`,
    /// `reduced_hessian_scaled`, `obj_scaling_factor`, `pin_g_scaling`,
    /// `kkt_perturbations` (the inertia-correction `(δ_x, δ_s, δ_c,
    /// δ_d)` baked into the converged factor — all zero means the
    /// factor is unregularized and the covariance reading is exact),
    /// `reduced_hessian_eigenvalues`, and `reduced_hessian_eigenvectors`
    /// (each may be `None` when the corresponding output was not
    /// requested or the solve did not converge).
    ///
    /// `reduced_hessian` is in **natural (unscaled) units**: any NLP
    /// scaling the IPM applied (`nlp_scaling_method`, default
    /// `"gradient-based"`) is undone, so `-inv(reduced_hessian)` is
    /// directly the parameter covariance of an estimation problem,
    /// independent of problem scaling and discretization (pounce#128).
    /// `reduced_hessian_scaled` is the value as the solver's internal
    /// scaled space sees it (what pounce returned before #128), and
    /// `obj_scaling_factor` / `pin_g_scaling` are the factors relating
    /// the two: `H_scaled[i,j] = obj_scaling_factor /
    /// (pin_g_scaling[i]*pin_g_scaling[j]) * H[i,j]`. `obj_scal`
    /// survives as a plain extra multiplier on both (default 1.0).
    ///
    /// **Sign convention: `reduced_hessian` is `-H_R`, not `H_R`**
    /// (gh#937). Over pin rows the quantity is the multiplier
    /// sensitivity `dlambda/dp = -d2f*/dp2`, which is why the
    /// covariance recipe above negates, and why a well-posed minimum
    /// reports an all-negative spectrum rather than signalling
    /// indefiniteness. `-info["reduced_hessian"]` reshaped
    /// column-major is the curvature.
    ///
    /// `reduced_hessian_scaled` does *not* inherit that orientation:
    /// it is the above times `obj_scaling_factor /
    /// (pin_g_scaling[i]*pin_g_scaling[j])`, and `obj_scaling_factor`
    /// is negative for a declared maximization
    /// (`obj_scaling_factor = -1`), which flips it back to `+H_R`.
    ///
    /// `pin_constraint_indices` are 0-based indices into `g(x)`
    /// identifying the parameter-pin equalities `g_i(x) = p_i`. The
    /// caller must have declared these as exact equalities in the
    /// `Problem` constructor (`cl[i] == cu[i] == p_i`).
    ///
    /// Passing `rh_eigendecomp=True` implies `compute_reduced_hessian=True`
    /// and additionally returns the ascending eigenvalues plus the
    /// column-major eigenvector matrix of `info["reduced_hessian"]`
    /// (mirrors upstream sIPOPT's `rh_eigendecomp` option). Each
    /// eigenvector column's sign is pinned (largest-magnitude component
    /// positive), so a column read as a direction reproduces across
    /// builds; a repeated eigenvalue still leaves the basis within its
    /// eigenspace free.
    ///
    /// Because the decomposed matrix is `-H_R`, ascending order runs
    /// **stiffest mode first and softest last** — the reverse of what
    /// an identifiability read wants. Take the *trailing* columns as
    /// the least-identifiable directions, or decompose `-H_R` yourself
    /// (`numpy.linalg.eigh`) and read the leading ones.
    ///
    /// The second-opinion ladder does **not** run here, unlike
    /// `solve`: a displaced start can converge to a different local
    /// solution, and the pins and deltas are posed against the one the
    /// caller expected. `info["second_opinion"]` is therefore always
    /// `None`. To get both, call `solve` first and pass the `x` it
    /// returns back in as `x0`.
    ///
    /// Passing `sens_boundcheck=True` keeps the perturbed primal step
    /// inside the **variable bounds**: violated variables are pinned at
    /// their bound and the step is re-solved, for up to 16 passes (since
    /// #587; see `pounce_sensitivity::boundcheck`). It does **not** check
    /// constraint-row limits — a perturbed `g(x)` can leave `[cl, cu]`
    /// unnoticed; use `parametric_step_bounded` when a row limit can bind.
    /// `sens_bound_eps` is the tolerance (default `1e-9`).
    #[pyo3(signature = (
        x0,
        pin_constraint_indices,
        deltas = None,
        compute_reduced_hessian = false,
        rh_eigendecomp = false,
        sens_boundcheck = false,
        sens_bound_eps = 1e-9,
        obj_scal = 1.0,
        lagrange = None,
        zl = None,
        zu = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn solve_with_sens<'py>(
        &mut self,
        py: Python<'py>,
        x0: Py<PyAny>,
        pin_constraint_indices: Vec<i64>,
        deltas: Option<Vec<Number>>,
        compute_reduced_hessian: bool,
        rh_eigendecomp: bool,
        sens_boundcheck: bool,
        sens_bound_eps: Number,
        obj_scal: Number,
        lagrange: Option<Py<PyAny>>,
        zl: Option<Py<PyAny>>,
        zu: Option<Py<PyAny>>,
    ) -> PyResult<(Bound<'py, PyArray1<Number>>, Bound<'py, PyDict>)> {
        if !self.complementarity.is_empty() {
            return Err(pyo3::exceptions::PyNotImplementedError::new_err(
                "solve_with_sens does not yet support declared complementarity pairs; \
                 use solve()",
            ));
        }
        let compute_reduced_hessian = compute_reduced_hessian || rh_eigendecomp;
        let m = self.m as usize;
        let pins: Vec<Index> = pin_constraint_indices
            .iter()
            .map(|&i| {
                if i < 0 || (i as usize) >= m {
                    Err(PyValueError::new_err(format!(
                        "pin_constraint_indices[..] = {i} out of range [0, m={m})",
                    )))
                } else {
                    Ok(i as Index)
                }
            })
            .collect::<PyResult<_>>()?;
        if let Some(d) = &deltas {
            if d.len() != pins.len() {
                return Err(PyValueError::new_err(format!(
                    "deltas length {} must equal pin_constraint_indices length {}",
                    d.len(),
                    pins.len(),
                )));
            }
        }
        if !compute_reduced_hessian && deltas.is_none() {
            return Err(PyValueError::new_err(
                "solve_with_sens: pass deltas=..., compute_reduced_hessian=True, or both",
            ));
        }

        let (mut app, bridge) = self.prepare(py, Some(x0), lagrange, zl, zu)?;
        let bridge_for_solve: Rc<RefCell<dyn TNLP>> = bridge.clone();

        let mut builder = SensSolve::new(pins).with_obj_scal(obj_scal);
        if let Some(d) = deltas {
            builder = builder.with_deltas(d);
        }
        if rh_eigendecomp {
            builder = builder.with_reduced_hessian_eigen();
        } else if compute_reduced_hessian {
            builder = builder.with_reduced_hessian();
        }
        if sens_boundcheck {
            builder = builder.with_boundcheck(sens_bound_eps);
        }
        let result = builder.run(&mut app, bridge_for_solve);
        let stats = app.statistics();

        let info = build_info_dict(
            py,
            &bridge.borrow(),
            result.status,
            &stats,
            app.warm_start_diagnostics(),
        )?;
        info.set_item("dx", opt_vec_to_py(py, result.dx))?;
        info.set_item("dx_full", opt_vec_to_py(py, result.dx_full))?;
        info.set_item("reduced_hessian", opt_vec_to_py(py, result.reduced_hessian))?;
        info.set_item(
            "reduced_hessian_scaled",
            opt_vec_to_py(py, result.reduced_hessian_scaled),
        )?;
        let obj_scaling_obj: PyObject = match result.obj_scaling_factor {
            Some(v) => v.into_py(py),
            None => py.None(),
        };
        info.set_item("obj_scaling_factor", obj_scaling_obj)?;
        info.set_item("pin_g_scaling", opt_vec_to_py(py, result.pin_g_scaling))?;
        info.set_item(
            "kkt_perturbations",
            opt_vec_to_py(py, result.kkt_perturbations.map(|p| p.to_vec())),
        )?;
        info.set_item(
            "reduced_hessian_eigenvalues",
            opt_vec_to_py(py, result.reduced_hessian_eigenvalues),
        )?;
        info.set_item(
            "reduced_hessian_eigenvectors",
            opt_vec_to_py(py, result.reduced_hessian_eigenvectors),
        )?;
        // Surface a post-solve sensitivity-stage failure (M6). The
        // underlying solve can converge (so `status` is success) while
        // the sensitivity step still fails, leaving every `dx`/Hessian
        // output `None`. Without this key, that is indistinguishable
        // from "sensitivity not requested". `Option<String>` maps
        // `None` ⇒ Python `None`, `Some(msg)` ⇒ the error string.
        info.set_item("sens_error", result.error.clone())?;
        // The second-opinion ladder deliberately does not run here, and the
        // key is set to `None` rather than left absent so `info` has the same
        // shape as `solve`'s.
        //
        // Sensitivity is taken *about a particular solution*. The third rung
        // displaces the starting point, which on a multi-modal model can
        // converge somewhere else entirely -- and the caller's
        // `pin_constraint_indices` and `deltas` are posed against the solution
        // they expected, so quietly answering about a different local optimum
        // is worse than reporting the failure. (`SensSolve` also builds its
        // Schur complement from the solve's final factorization, so a rung
        // would have to carry its factorization out with it.)
        //
        // The visible consequence is that `solve` and `solve_with_sens` can
        // disagree about whether a model is solvable. That is documented in
        // `docs/src/troubleshooting.md` under "The ladder is not a CLI
        // feature", along with the composition that gets you both: run
        // `solve`, then feed its `x` back in as `x0`.
        info.set_item("second_opinion", py.None())?;

        let x_out = bridge.borrow().state.final_x.clone().into_pyarray_bound(py);
        Ok((x_out, info))
    }

    #[getter]
    fn n(&self) -> i64 {
        self.n as i64
    }
    #[getter]
    fn m(&self) -> i64 {
        self.m as i64
    }
    #[getter]
    fn has_hessian(&self) -> bool {
        self.has_hessian
    }
}

/// `Some(vec)` → 1-D float ndarray, `None` → Python `None`. Shared by
/// the optional-output info-dict keys here and in the sibling
/// `Solver` pyclass.
pub(crate) fn opt_vec_to_py(py: Python<'_>, v: Option<Vec<Number>>) -> PyObject {
    match v {
        Some(v) => v.into_pyarray_bound(py).into_any().unbind(),
        None => py.None(),
    }
}

impl PyProblem {
    /// Number of constraints (m). Internal accessor for sibling Solver pyclass.
    pub(crate) fn m_index(&self) -> Index {
        self.m
    }

    /// Shared setup for [`Self::solve`] / [`Self::solve_with_sens`]:
    /// decode warm-start vectors, materialize Jac/Hess sparsity, build
    /// and configure the application (options + restoration), and mint
    /// the Py↔Rust TNLP bridge. Returns the application ready for
    /// `optimize_tnlp` and the bridge whose `final_*` fields the
    /// callback writes into.
    pub(crate) fn prepare(
        &self,
        py: Python<'_>,
        x0: Option<Py<PyAny>>,
        lagrange: Option<Py<PyAny>>,
        zl: Option<Py<PyAny>>,
        zu: Option<Py<PyAny>>,
    ) -> PyResult<(IpoptApplication, Rc<RefCell<PyTnlp>>)> {
        let n = self.n as usize;
        let m = self.m as usize;
        let x0_vec = match (x0, &self.native) {
            (Some(x0), _) => extract_f64_vec(&x0, n, "x0")?,
            // An `NlProblem` carries its own starting point.
            (None, Some(nl)) => nl.bind(py).borrow().start().to_vec(),
            (None, None) => {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "solve() missing required argument: 'x0' (it is optional only \
                     when the problem is a pounce.NlProblem, which carries its own)",
                ));
            }
        };
        let lam0 = lagrange
            .map(|v| extract_f64_vec(&v, m, "lagrange"))
            .transpose()?;
        let z_l0 = zl.map(|v| extract_f64_vec(&v, n, "zl")).transpose()?;
        let z_u0 = zu.map(|v| extract_f64_vec(&v, n, "zu")).transpose()?;
        let init = self.build_tnlp_init(py, x0_vec, lam0, z_l0, z_u0)?;

        let mut app = IpoptApplication::new();
        if !self.has_hessian {
            let _ = app.options_mut().set_string_value(
                "hessian_approximation",
                "limited-memory",
                true,
                false,
            );
            // gh#746 substitutes `adaptive` for an unset `mu_strategy`
            // whenever the Hessian is limited-memory, matching
            // IpAlgBuilder.cpp:1059. That inference is sound when the
            // caller *typed* `limited-memory` — upstream's only case,
            // since a cyipopt user who gets L-BFGS asked for it. Here
            // POUNCE picked the Hessian itself, on the line above,
            // because the problem object exposes no `hessian`. Reading
            // a barrier-schedule preference out of a choice the caller
            // never made is an inference on top of an inference, and it
            // measurably costs: under adaptive, a transferred warm
            // start stops beating a cold solve at every horizon of
            // gh#622's table (86/65, 88/67, 76/70, 79/68 against 45/67,
            // 50/75, 54/77, 46/76), because free-mode adaptive
            // recomputes mu from the current point's complementarity
            // and discards the barrier state the transfer carried.
            //
            // So pin the registered default explicitly on this path.
            // This is set *before* the user's own option list is
            // applied below, so an explicit `mu_strategy` still wins
            // and someone who wants the upstream pairing can ask for
            // it. Whether adaptive's warm-start handling is itself
            // repairable is gh#749's neighborhood, not this default's.
            let _ = app
                .options_mut()
                .set_string_value("mu_strategy", "monotone", true, false);
        }
        // Issue #348: when the problem object exposes no exact Lagrangian
        // Hessian (`has_hessian == false`), an explicit request for the exact
        // Hessian cannot be honored — the driver would evaluate a *zero*
        // Hessian, so the SQP QP subproblem gets a null curvature term and
        // reports "unbounded" (surfacing as `Internal_Error`), and the IPM
        // loses its curvature. The `hessian_approximation = limited-memory`
        // default set above already fixes the implicit case, but an explicit
        // `sqp_hessian = "exact"` / `hessian_approximation = "exact"` in the
        // user options is applied below and would re-enable the broken path.
        // Downgrade any such request to the limited-memory fallback and warn
        // once so the override is visible.
        let mut downgraded_exact = false;
        for (k, v) in &self.str_opts {
            let effective = if !self.has_hessian && v.eq_ignore_ascii_case("exact") {
                match k.as_str() {
                    // Downgrade to the dense Powell-damped BFGS, not L-BFGS:
                    // on the active-set-SQP path L-BFGS materializes the same
                    // dense Hessian yet stalls on convex QPs with an active
                    // inequality (issue #358), whereas damped-BFGS solves them.
                    "sqp_hessian" => {
                        downgraded_exact = true;
                        Some("damped-bfgs")
                    }
                    // `hessian_approximation = limited-memory` is itself mapped
                    // to the dense damped-BFGS on the SQP path (see
                    // `apply_sqp_options`), so this fallback is robust too and
                    // stays the correct spelling for the IPM path.
                    "hessian_approximation" => {
                        downgraded_exact = true;
                        Some("limited-memory")
                    }
                    _ => None,
                }
            } else {
                None
            };
            let v_eff = effective.unwrap_or(v.as_str());
            option_values::set_text(app.options_mut(), k, v_eff)
                .map_err(|e| PyRuntimeError::new_err(format!("option {k}={v_eff}: {e}")))?;
        }
        if downgraded_exact {
            let warnings = py.import_bound("warnings")?;
            let _ = warnings.call_method1(
                "warn",
                ("an exact Hessian was requested (sqp_hessian / \
                  hessian_approximation = \"exact\") but the problem provides no \
                  Lagrangian Hessian (no `hessian` / `hessianstructure` methods); \
                  falling back to a limited-memory (L-BFGS) approximation. Supply \
                  a `hess` for an unconstrained or all-linear-constraint problem \
                  to use the exact Hessian.",),
            );
        }
        for (k, v) in &self.num_opts {
            option_values::set_number(app.options_mut(), k, *v)
                .map_err(|e| PyRuntimeError::new_err(format!("option {k}={v}: {e}")))?;
        }
        for (k, v) in &self.int_opts {
            option_values::set_integer(app.options_mut(), k, *v)
                .map_err(|e| PyRuntimeError::new_err(format!("option {k}={v}: {e}")))?;
        }
        // gh#990: the `monotone` pin above is POUNCE's choice, not the
        // caller's; say so, so the default-on `mu_strategy_fallback`
        // (gh#748) stays on for this path as the docs promise.
        if !self.has_hessian && !self.str_opts.iter().any(|(k, _)| k == "mu_strategy") {
            app.mark_mu_strategy_pounce_chosen();
        }
        app.initialize()
            .map_err(|e| PyRuntimeError::new_err(format!("initialize: {e}")))?;

        // Caller-supplied KKT ordering (pounce#180 item 1). Installed on
        // the main-solve FERAL backend; the restoration factory built
        // below intentionally keeps its default ordering, since the
        // restoration KKT has extra p/n variables and a different
        // dimension than the permutation is sized for.
        if let Some(perm) = &self.external_ordering {
            app.set_external_ordering(perm.clone());
        }
        // Block-triangular / Schur KKT partition (pounce#180 item 2). The
        // application routes the KKT solve through a SchurAugSystemSolver over
        // these KKT-space indices, falling back to the standard solver when the
        // partition is unsuitable.
        if let Some(indices) = &self.kkt_schur_block {
            app.set_kkt_schur_block(indices.clone());
        }
        // Block-parallel KKT partition (structured-KKT Phase 5b), declared in
        // model space or directly in KKT space.
        if let Some((v, c)) = &self.model_blocks {
            app.set_block_structure(v.clone(), c.clone());
        }
        if let Some(labels) = &self.kkt_blocks {
            app.set_kkt_block_structure(labels.clone());
        }

        let feral_cfg = pounce_algorithm::application::feral_config_from_options(app.options());
        // Restoration factorizations record into their own sink, reported as
        // `info["linear_solver"]["restoration"]`.
        let resto_sink = app.restoration_summary_sink();
        let bff_mint = move || -> InnerBackendFactoryFactory {
            let feral_cfg = feral_cfg.clone();
            let sink = std::sync::Arc::clone(&resto_sink);
            Box::new(move || {
                default_backend_factory(feral_cfg.clone(), std::sync::Arc::clone(&sink))
            })
        };
        let resto_provider = make_default_restoration_factory_provider(
            RestoAlgorithmBuilder::new(),
            app.algorithm_builder_from_options(),
            bff_mint,
        );
        app.set_restoration_factory_provider(resto_provider);

        let bridge = Rc::new(RefCell::new(PyTnlp::new(init)));
        Ok((app, bridge))
    }

    /// Assemble the [`PyTnlpInit`] payload for one solve: resolve the
    /// Jacobian / Hessian sparsity through the Python object (once, so
    /// the solver's `Structure` calls are GIL-free copies) and capture
    /// bounds, starting point, optional warm duals, and the callback
    /// handle. Factored out of [`Self::prepare`] so the batch path
    /// (pounce#126 phase 2) can mint per-instance bridges without
    /// building the application on this thread — the resulting
    /// `PyTnlpInit` is plain data + `Py<PyAny>` handles, hence `Send`,
    /// and moves to the rayon worker that owns the solve.
    pub(crate) fn build_tnlp_init(
        &self,
        py: Python<'_>,
        x0_vec: Vec<Number>,
        lam0: Option<Vec<Number>>,
        z_l0: Option<Vec<Number>>,
        z_u0: Option<Vec<Number>>,
    ) -> PyResult<PyTnlpInit> {
        let n = self.n as usize;
        let m = self.m as usize;
        if let Some(nl) = &self.native {
            return self.build_native_init(py, nl, x0_vec, lam0, z_l0, z_u0);
        }
        // Jacobian sparsity. `jacobianstructure` is *optional* in the
        // cyipopt interface we advertise: an object that omits it declares a
        // dense `(m, n)` Jacobian, whose `jacobian(x)` returns all `m * n`
        // entries row-major. Feature-detect it the way the Hessian block
        // below does. Calling it unconditionally raised a bare
        // `AttributeError` out of `Problem.solve()` / `solve_nlp_batch()` for
        // every object that took that documented default — while
        // `pounce.preflight`, which implements the fallback in
        // `_preflight.py`, accepted the very same object and reported
        // `ok: True` (gh#765).
        let (jac_rows, jac_cols, nele_jac) = if m > 0 {
            let has_structure = self
                .problem_obj
                .bind(py)
                .hasattr("jacobianstructure")
                .unwrap_or(false);
            if has_structure {
                let s = call0(&self.problem_obj, "jacobianstructure")?;
                let (rows, cols) = decode_structure_inferred(&s)?;
                let nnz = rows.len() as Index;
                (rows, cols, nnz)
            } else {
                let dense = dense_jacobian_structure(m, n)?;
                check_dense_jacobian_length(&self.problem_obj, &x0_vec, m, n)?;
                dense
            }
        } else {
            (Vec::new(), Vec::new(), 0)
        };

        // Hessian sparsity. When the user provides one, use it verbatim;
        // without one, declare nothing.
        //
        // This used to declare the dense lower triangle, on the premise
        // that "the L-BFGS updater pins its work-space sparsity from
        // `curr_exact_hessian()`, so an empty space means nowhere for the
        // quasi-Newton approximation to land." That premise does not hold
        // for any path a Hessian-less problem can take. On the IPM path
        // `LimMemQuasiNewtonUpdater` builds its own
        // `LowRankUpdateSymMatrix` and never consults `h_space`; on the
        // active-set-SQP path `SqpHessianSource::{DampedBfgs, Lbfgs}`
        // build their own triplets and only `Exact` calls `eval_h` — and
        // `has_hessian == false` already downgrades an explicit `exact`
        // request below. The one remaining consumer, the zero-W structure
        // block, stopped evaluating the Hessian in gh#698 and is happy
        // with an empty space.
        //
        // The cost of the old fallback was quadratic and paid up front:
        // `n(n+1)/2` entries, which at n = 60 000 is ~1.8e9 index pairs
        // (~14 GB across the two vectors) and overflows the `i32` nele_hess
        // at n = 65 536. It made large Hessian-less problems unreachable
        // from Python for a work space nothing used.
        let (hess_rows, hess_cols, nele_hess) = if self.has_hessian {
            let s = call0(&self.problem_obj, "hessianstructure")?;
            let (rows, cols) = decode_structure_inferred(&s)?;
            (rows.clone(), cols.clone(), rows.len() as Index)
        } else {
            (Vec::new(), Vec::new(), 0)
        };

        Ok(PyTnlpInit {
            n: self.n,
            m: self.m,
            nele_jac,
            nele_hess,
            x_l: self.x_l.clone(),
            x_u: self.x_u.clone(),
            g_l: self.g_l.clone(),
            g_u: self.g_u.clone(),
            x0: x0_vec,
            lam0,
            z_l0,
            z_u0,
            py_obj: self.problem_obj.clone_ref(py),
            jac_rows,
            jac_cols,
            hess_rows,
            hess_cols,
            has_hessian: self.has_hessian,
            native: None,
            user_scaling: self.user_scaling.clone(),
            final_x: vec![0.0; n],
            final_z_l: vec![0.0; n],
            final_z_u: vec![0.0; n],
            final_g: vec![0.0; m],
            final_lambda: vec![0.0; m],
            // NaN, not 0.0. This is only overwritten in `finalize_solution`,
            // which a refused solve never reaches -- so a zero here surfaces
            // in `info["obj_val"]` as a fabricated objective for a solve that
            // evaluated nothing. `0.0` is an ordinary objective value and
            // cannot signal "never computed". Matches the NaN the batch path
            // already reports for its failure case (`nlp_batch.rs`) and the
            // `SolveStatistics` residual/objective defaults.
            final_obj: Number::NAN,
            final_status_code: 0,
            callback_error: None,
            callback_error_sink: None,
            interrupt: Interrupt::default(),
            intermediate_positional: None,
        })
    }

    /// [`Self::build_tnlp_init`] for an `NlProblem` (gh#1273): the
    /// structure comes from the model's own evaluator, which the bridge
    /// then owns, so nothing in the solve calls back into Python.
    fn build_native_init(
        &self,
        py: Python<'_>,
        nl: &Py<PyNlProblem>,
        x0_vec: Vec<Number>,
        lam0: Option<Vec<Number>>,
        z_l0: Option<Vec<Number>>,
        z_u0: Option<Vec<Number>>,
    ) -> PyResult<PyTnlpInit> {
        let n = self.n as usize;
        let m = self.m as usize;
        let mut native = nl.bind(py).borrow().native();
        let info = native
            .tnlp
            .get_nlp_info()
            .ok_or_else(|| PyRuntimeError::new_err("NlProblem: get_nlp_info failed"))?;
        let mut jac_rows = vec![0 as Index; info.nnz_jac_g as usize];
        let mut jac_cols = vec![0 as Index; info.nnz_jac_g as usize];
        let mut hess_rows = vec![0 as Index; info.nnz_h_lag as usize];
        let mut hess_cols = vec![0 as Index; info.nnz_h_lag as usize];
        let ok = native.tnlp.eval_jac_g(
            None,
            false,
            SparsityRequest::Structure {
                irow: &mut jac_rows,
                jcol: &mut jac_cols,
            },
        ) && native.tnlp.eval_h(
            None,
            false,
            1.0,
            None,
            false,
            SparsityRequest::Structure {
                irow: &mut hess_rows,
                jcol: &mut hess_cols,
            },
        );
        if !ok {
            return Err(PyRuntimeError::new_err(
                "NlProblem: structure evaluation failed",
            ));
        }
        Ok(PyTnlpInit {
            n: self.n,
            m: self.m,
            nele_jac: info.nnz_jac_g,
            nele_hess: info.nnz_h_lag,
            x_l: self.x_l.clone(),
            x_u: self.x_u.clone(),
            g_l: self.g_l.clone(),
            g_u: self.g_u.clone(),
            x0: x0_vec,
            lam0,
            z_l0,
            z_u0,
            py_obj: self.problem_obj.clone_ref(py),
            jac_rows,
            jac_cols,
            hess_rows,
            hess_cols,
            has_hessian: true,
            native: Some(native),
            user_scaling: self.user_scaling.clone(),
            final_x: vec![0.0; n],
            final_z_l: vec![0.0; n],
            final_z_u: vec![0.0; n],
            final_g: vec![0.0; m],
            final_lambda: vec![0.0; m],
            final_obj: Number::NAN,
            final_status_code: 0,
            callback_error: None,
            callback_error_sink: None,
            interrupt: Interrupt::default(),
            intermediate_positional: None,
        })
    }

    /// The pending option sets, in `OptionsList`'s three value classes
    /// — for the batch path, which applies them to a fresh per-worker
    /// application instead of going through [`Self::prepare`].
    pub(crate) fn option_sets(
        &self,
    ) -> (&[(String, String)], &[(String, Number)], &[(String, Index)]) {
        (&self.str_opts, &self.num_opts, &self.int_opts)
    }

    pub(crate) fn uses_exact_hessian(&self) -> bool {
        self.has_hessian
    }

    /// Declared complementarity pairs, for the paths that solve the bare
    /// model (`Solver`, `find_minima`) to refuse.
    pub(crate) fn has_declared_structure(&self) -> bool {
        !self.complementarity.is_empty()
    }

    /// Declared complementarity pairs, for the batch path to refuse.
    pub(crate) fn has_complementarity(&self) -> bool {
        !self.complementarity.is_empty()
    }

    pub(crate) fn dims(&self) -> (usize, usize) {
        (self.n as usize, self.m as usize)
    }

    /// Per-constraint equality mask (`g_l[i] == g_u[i]`), used by the batch
    /// info-dict builder to reproduce the single-solve `active_constraints`
    /// classification (equalities are always active).
    pub(crate) fn equality_mask(&self) -> Vec<bool> {
        self.g_l
            .iter()
            .zip(&self.g_u)
            .map(|(l, u)| l == u)
            .collect()
    }
}

/// Build and write a `pounce.solve-report/v1` JSON file from a finished
/// solve, using the canonical Rust writer (`pounce-solve-report`) — the same
/// schema and serializer the CLI's `--json-output` uses, so the Python path
/// (pounce#187) never reimplements the report format. `detail` is
/// `"summary"` (default) or `"full"`; the input is recorded as a direct TNLP
/// solve.
#[allow(clippy::too_many_arguments)]
fn write_solve_report(
    path: &str,
    detail: Option<&str>,
    n: Index,
    m: Index,
    stats: &pounce_nlp::solve_statistics::SolveStatistics,
    status: ApplicationReturnStatus,
    state: &PyTnlpInit,
    linsol: Option<pounce_linsol::summary::LinearSolverSummary>,
    second_opinion: &SecondOpinionOutcome,
    mpcc: Option<&pounce_restoration::mpcc_driver::MpccOutcome>,
) -> PyResult<()> {
    let detail = match detail {
        Some(s) => ReportDetail::parse(s).map_err(PyValueError::new_err)?,
        None => ReportDetail::Summary,
    };
    let mut builder = ReportBuilder::new(detail, InputDescriptor::TnlpDirect);
    builder.problem.n_variables = n;
    builder.problem.n_constraints = m;
    builder.problem.n_objectives = 1;
    // pounce's `Problem` always minimizes the objective callback.
    builder.problem.minimize = true;
    builder.ingest_stats(stats);
    builder.solution.status = status;
    builder.solution.solve_result_num = status_to_solve_result_num(status);
    builder.solution.objective = state.final_obj;
    builder.solution.x = state.final_x.clone();
    builder.solution.lambda = state.final_lambda.clone();
    if let Some(summary) = linsol {
        builder.set_linear_solver_summary(summary);
    }
    // The same blocks the CLI's `--json-output` attaches, through the same
    // conversions: what the second-opinion ladder did (gh #850) and what the
    // complementarity driver did. Without them a Python-written report showed
    // a rescued or multi-stage solve as the reported solve alone.
    if second_opinion.reportable() {
        builder.set_second_opinion(second_opinion.report_info());
    }
    if let Some(out) = mpcc {
        builder.set_complementarity(out.report_info());
    }
    let report = builder.finish();
    write_report_file(std::path::Path::new(path), &report)
        .map_err(|e| PyIOError::new_err(format!("failed to write solve report to {path}: {e}")))?;
    Ok(())
}

/// `info["linear_solver"]`: the [`LinearSolverSummary`] as a dict, keyed
/// exactly like the solve report's `linear_solver` object. Unset optional
/// fields are `None` here rather than omitted, so a caller can index any
/// key without guarding it.
///
/// [`LinearSolverSummary`]: pounce_linsol::summary::LinearSolverSummary
/// gh#990 items 3 and 13: `info["derivative_check"]` (the derivative checker's
/// verdict, `None` when `derivative_test` did not run) and
/// `info["objective_scaling"]` (the objective-scaling decision). Shared by the
/// single-solve and batch `info` dicts so they carry the same keys.
pub(crate) fn set_decision_items(
    info: &Bound<'_, PyAny>,
    stats: &pounce_nlp::solve_statistics::SolveStatistics,
) -> PyResult<()> {
    let py = info.py();
    let info = info.downcast::<PyDict>()?;
    let dc: PyObject = match &stats.derivative_check {
        None => py.None(),
        Some(c) => {
            let d = PyDict::new_bound(py);
            d.set_item("mode", &c.mode)?;
            d.set_item("tolerance", c.tolerance)?;
            d.set_item("perturbation", c.perturbation)?;
            d.set_item("checked", c.checked)?;
            d.set_item("suspicious", c.suspicious)?;
            d.set_item("missing_structure", c.missing_structure)?;
            d.set_item("evaluations", c.evaluations)?;
            d.set_item("clean", c.clean)?;
            d.set_item("max_rel_error_gradient", c.max_rel_error_gradient)?;
            d.set_item("max_rel_error_jacobian", c.max_rel_error_jacobian)?;
            d.set_item("max_rel_error_hessian", c.max_rel_error_hessian)?;
            let flagged = PyList::empty_bound(py);
            for e in &c.flagged {
                let row = PyDict::new_bound(py);
                row.set_item("kind", e.kind)?;
                row.set_item("block", &e.block)?;
                row.set_item("row", e.row)?;
                row.set_item("col", e.col)?;
                row.set_item("analytic", e.analytic)?;
                row.set_item("finite_difference", e.finite_difference)?;
                row.set_item("relative_error", e.relative_error)?;
                flagged.append(row)?;
            }
            d.set_item("flagged", flagged)?;
            d.into_any().unbind()
        }
    };
    info.set_item("derivative_check", dc)?;
    let os = PyDict::new_bound(py);
    let opt = |v: f64| if v.is_finite() { Some(v) } else { None };
    os.set_item("factor", opt(stats.final_obj_scaling_factor))?;
    os.set_item("total_factor", opt(stats.final_total_obj_scaling_factor))?;
    os.set_item("start_gradient_max", opt(stats.start_obj_grad_max))?;
    os.set_item("certificate_refused", stats.obj_scale_certificate_refused)?;
    os.set_item(
        "acceptable_certificate_refused",
        stats.obj_scale_acceptable_refused,
    )?;
    info.set_item("objective_scaling", os)?;
    Ok(())
}

fn linear_solver_dict<'py>(
    py: Python<'py>,
    s: &pounce_linsol::summary::LinearSolverSummary,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new_bound(py);
    d.set_item("solver_name", &s.solver_name)?;
    // gh#990 item 7: the `linear_solver` option as requested, beside the
    // backend that ran (`solver_name`).
    d.set_item("requested", s.requested.clone())?;
    d.set_item("n_factors", s.n_factors)?;
    d.set_item("n_pattern_reuse", s.n_pattern_reuse)?;
    d.set_item("n_pattern_changes", s.n_pattern_changes)?;
    d.set_item("max_fill_ratio", s.max_fill_ratio)?;
    d.set_item("min_abs_pivot", s.min_abs_pivot)?;
    d.set_item("max_abs_pivot", s.max_abs_pivot)?;
    d.set_item("last_inertia", s.last_inertia)?;
    d.set_item("last_inertia_unregularized", s.last_inertia_unregularized)?;
    d.set_item("last_nnz_a", s.last_nnz_a)?;
    d.set_item("last_nnz_l", s.last_nnz_l)?;
    d.set_item("total_factor_secs", s.total_factor_secs)?;
    d.set_item("total_factor_flops", s.total_factor_flops)?;
    d.set_item("total_delayed_cols", s.total_delayed_cols)?;
    d.set_item("total_two_by_two", s.total_two_by_two)?;
    d.set_item("total_n_tiny", s.total_n_tiny)?;
    d.set_item("last_factor_flops", s.last_factor_flops)?;
    d.set_item("last_peak_bytes", s.last_peak_bytes)?;
    d.set_item("last_n_supernodes", s.last_n_supernodes)?;
    d.set_item("last_max_front_rows", s.last_max_front_rows)?;
    d.set_item("last_delayed_cols", s.last_delayed_cols)?;
    d.set_item("last_two_by_two", s.last_two_by_two)?;
    d.set_item("last_n_tiny", s.last_n_tiny)?;
    d.set_item("last_ordering", s.last_ordering.as_deref())?;
    d.set_item(
        "last_ordering_preprocess",
        s.last_ordering_preprocess.as_deref(),
    )?;
    let schur: PyObject = match &s.schur {
        Some(c) => {
            let sd = PyDict::new_bound(py);
            sd.set_item("n_eliminated", c.n_eliminated)?;
            sd.set_item("n_schur", c.n_schur)?;
            sd.set_item("n_factors", c.n_factors)?;
            sd.set_item("eliminated_factor_secs", c.eliminated_factor_secs)?;
            sd.set_item("form_schur_secs", c.form_schur_secs)?;
            sd.set_item("schur_factor_secs", c.schur_factor_secs)?;
            sd.into_any().unbind()
        }
        None => py.None(),
    };
    d.set_item("schur", schur)?;
    let condensed: PyObject = match &s.condensed {
        Some(c) => {
            let cd = PyDict::new_bound(py);
            cd.set_item("dim", c.dim)?;
            cd.set_item("full_dim", c.full_dim)?;
            cd.set_item("nnz", c.nnz)?;
            cd.set_item("n_factors", c.n_factors)?;
            cd.set_item("n_fallbacks", c.n_fallbacks)?;
            cd.set_item("n_refinement_steps", c.n_refinement_steps)?;
            cd.set_item("form_secs", c.form_secs)?;
            cd.set_item("disabled", c.disabled)?;
            cd.set_item("work_ratio", c.work_ratio)?;
            cd.into_any().unbind()
        }
        None => py.None(),
    };
    d.set_item("condensed", condensed)?;
    let blocks: PyObject = match &s.blocks {
        Some(b) => {
            let bd = PyDict::new_bound(py);
            bd.set_item("n_blocks", b.n_blocks)?;
            bd.set_item("border_dim", b.border_dim)?;
            bd.set_item("largest_block", b.largest_block)?;
            bd.set_item("n_factors", b.n_factors)?;
            bd.set_item("factor_secs", b.factor_secs)?;
            bd.into_any().unbind()
        }
        None => py.None(),
    };
    d.set_item("blocks", blocks)?;
    let resto: PyObject = match &s.restoration {
        Some(r) => linear_solver_dict(py, r)?.into_any().unbind(),
        None => py.None(),
    };
    d.set_item("restoration", resto)?;
    Ok(d)
}

/// Stable string name for a warm-start block verdict, so
/// `info["warm_start"]` reads the same from Python as the Rust enum.
fn verdict_name(v: BlockVerdict) -> &'static str {
    match v {
        BlockVerdict::Absent => "absent",
        BlockVerdict::Accepted => "accepted",
        BlockVerdict::Reconstructed => "reconstructed",
        BlockVerdict::Discarded => "discarded",
        BlockVerdict::Unseeded => "unseeded",
        BlockVerdict::Rejected => "rejected",
        BlockVerdict::Used => "used",
    }
}

/// The `info` of a finished solve, or the exception that interrupted it.
pub(crate) fn build_info_dict<'py>(
    py: Python<'py>,
    bridge: &PyTnlp,
    status: ApplicationReturnStatus,
    stats: &SolveStatistics,
    warm_start: Option<WarmStartDiagnostics>,
) -> PyResult<Bound<'py, PyDict>> {
    bridge.state.interrupt.raise()?;
    let info = PyDict::new_bound(py);
    // gh#606: what the warm-start initializer made of the seeds this
    // call supplied. Absent on a cold solve, so a caller can tell
    // "warm start did nothing" from "warm start was not requested".
    if let Some(w) = warm_start {
        let d = PyDict::new_bound(py);
        d.set_item("primal_residual", w.primal_residual)?;
        d.set_item("dual_residual", w.dual_residual)?;
        d.set_item("complementarity", w.complementarity)?;
        d.set_item("mu_in", w.mu_in)?;
        d.set_item("mu_out", w.mu_out)?;
        d.set_item("bound_duals", verdict_name(w.bound_duals))?;
        d.set_item("eq_duals", verdict_name(w.eq_duals))?;
        d.set_item("bound_duals_reconstructed", w.bound_duals_reconstructed)?;
        d.set_item("bound_duals_rejected", w.bound_duals_rejected)?;
        d.set_item("eq_duals_rejected", w.eq_duals_rejected)?;
        d.set_item("stationarity_split", w.stationarity_split)?;
        d.set_item("recentering_disabled", w.recentering_disabled)?;
        d.set_item("slacks_closed", w.slacks_closed)?;
        d.set_item("slack_close_reverted", w.slack_close_reverted)?;
        info.set_item("warm_start", d)?;
    }
    // gh#986 item 6: an `intermediate` callback that *raised* stops the
    // engine through the same `false` return a deliberate `return False`
    // does, so the engine reports `User_Requested_Stop` for both. Tell them
    // apart here: a broken callback gets its own status (`Callback_Error`,
    // code `CALLBACK_ERROR_STATUS`) and the exception text in
    // `info["callback_error"]`; `return False` stays `User_Requested_Stop`.
    match (&bridge.state.callback_error, status) {
        (Some(err), ApplicationReturnStatus::UserRequestedStop) => {
            info.set_item("status", CALLBACK_ERROR_STATUS)?;
            info.set_item("status_msg", "Callback_Error")?;
            info.set_item("callback_error", err.as_str())?;
        }
        _ => {
            info.set_item("status", status as i32)?;
            info.set_item("status_msg", status_message(status))?;
        }
    }
    info.set_item("obj_val", bridge.state.final_obj)?;
    info.set_item("g", bridge.state.final_g.clone().into_pyarray_bound(py))?;
    info.set_item(
        "mult_g",
        bridge.state.final_lambda.clone().into_pyarray_bound(py),
    )?;
    info.set_item(
        "mult_x_L",
        bridge.state.final_z_l.clone().into_pyarray_bound(py),
    )?;
    info.set_item(
        "mult_x_U",
        bridge.state.final_z_u.clone().into_pyarray_bound(py),
    )?;
    info.set_item("iter_count", stats.iteration_count)?;
    // Active-set SQP subproblem work. `iter_count` on that path is the
    // *outer* iteration count, which says nothing about how much
    // active-set searching the QPs underneath did — and that is exactly
    // what a working-set warm start changes. Both are 0 on the IPM path,
    // which solves no QP subproblems.
    info.set_item("n_qp_solves", stats.sqp_qp_solves)?;
    info.set_item("n_qp_ws_changes", stats.sqp_qp_working_set_changes)?;

    // The solver's own callback tallies. Python-side wrappers can only
    // count what they themselves route, so a frontend that hands the
    // solver derivative callbacks it did not build (pounce.jax, the
    // NlProblem path) had no eval count at all; and *iterations* are the
    // wrong resource to compare truncated solves on, because one
    // iteration can cost anything from one evaluation to a dozen when
    // the line search backtracks. pounce#610's racer budgets in these.
    info.set_item("n_obj_evals", stats.num_obj_evals)?;
    info.set_item("n_grad_evals", stats.num_obj_grad_evals)?;
    info.set_item("n_constr_evals", stats.num_constr_evals)?;
    info.set_item("n_jac_evals", stats.num_constr_jac_evals)?;
    info.set_item("n_hess_evals", stats.num_hess_evals)?;

    // Restoration-phase audit counters (pounce#12), previously reachable
    // only through a written solve report. They are the numerical-health
    // signal pounce#610 ranks racing candidates on: a candidate that
    // spent its budget in restoration made no progress on the problem it
    // was given, whatever its objective says.
    info.set_item("restoration_calls", stats.restoration_calls)?;
    info.set_item("restoration_outer_iters", stats.restoration_outer_iters)?;
    info.set_item("restoration_inner_iters", stats.restoration_inner_iters)?;
    // gh#857. Same category of signal: an escalation reroutes the rest of
    // the solve, so two runs with the same objective and iteration count
    // are not the same run if this differs. Exposed here because the
    // Python frontend selects `limited-memory` on its own whenever no
    // exact Lagrangian Hessian is available, and the lbfgs leg is where
    // gh#857's regression is worst.
    info.set_item("quality_escalations", stats.quality_escalations)?;

    // Converged barrier parameter μ. Thread this into the next
    // warm-started solve's `mu_init` / `warm_start_target_mu` to seed
    // the corrector in predictor–corrector path following (pounce#86).
    // `0.0` on the barrier-free SQP path.
    info.set_item("mu", stats.final_mu)?;

    // Final convergence metrics (the values the IPM/SQP convergence check
    // saw at the last iterate). `final_kkt_error` is the overall NLP error
    // that `OptErrorConvCheck` tests against `tol` / `acceptable_tol`;
    // surfacing it lets the scipy-style facade judge `success` on the actual
    // optimality residual rather than solely on the exit-status enum, so a
    // verified optimum reached via a tiny-step exit (gh #119/#123) is still
    // reported as a success. NaN on a path that never computed them.
    info.set_item("final_kkt_error", stats.final_kkt_error)?;
    info.set_item("final_dual_inf", stats.final_dual_inf)?;
    info.set_item("final_constr_viol", stats.final_constr_viol)?;
    // How far outside the model AS DECLARED the point sits, when the solve
    // widened bounds by `bound_relax_factor` (gh #744/#745). `NaN` when it did
    // not. Every Python caller is on the NLP arm, which widens by default, and
    // `final_constr_viol` there is the internal slack measure -- so without
    // this the two can differ by orders with nothing in the dict saying so.
    info.set_item(
        "final_declared_constr_viol",
        stats.final_declared_constr_viol,
    )?;
    // Its variable-box half on its own — Ipopt's `Variable bound violation`.
    // Reported separately because the two are indistinguishable once maxed
    // together, and a box violation is the one a bound-pinned solution on a
    // large-multiplier model actually incurs.
    info.set_item("final_declared_box_viol", stats.final_declared_box_viol)?;
    info.set_item("final_compl", stats.final_compl)?;
    // Unscaled (user-original-space) counterparts of the four residuals
    // above — the nlp_scaling divided back out so a consumer can verify a
    // returned KKT certificate in its own units, independent of any
    // internal objective/constraint scaling (pounce#173). Equal to the
    // scaled values when no scaling is active. `final_unscaled_kkt_error`
    // is the plain max-norm of the three (no s_d/s_c optimality scaling).
    info.set_item("final_unscaled_kkt_error", stats.final_unscaled_kkt_error)?;
    info.set_item("final_unscaled_dual_inf", stats.final_unscaled_dual_inf)?;
    // gh#983 review: the yardstick `final_unscaled_dual_inf` is judged
    // against (`max |grad f|, |J^T lambda|, |z|` in the model's units), so a
    // caller -- `find_minima`'s `kkt_tol` among them -- can read the residual
    // relative to the scale of the terms it is made of.
    info.set_item("final_unscaled_dual_scale", stats.final_unscaled_dual_scale)?;
    info.set_item(
        "final_unscaled_constr_viol",
        stats.final_unscaled_constr_viol,
    )?;
    info.set_item("final_unscaled_compl", stats.final_unscaled_compl)?;
    // gh#983: structured solve-quality warnings (`"<code>: <text>"`), empty
    // on a clean run. Never changes the status.
    info.set_item("warnings", stats.warnings.clone())?;
    // gh#1373: "window" / "null_steps" when the stall stop ended the run.
    info.set_item("stall_stop", stats.stall_stop.clone())?;
    set_decision_items(info.as_any(), stats)?;

    // DiffHandoff active-set masks (dev-notes/diff-handoff-contract.md):
    // compute the active set ONCE here, in the producer, so the JAX /
    // torch backward passes read it instead of each re-deriving
    // `|mult| > tol` under its own tolerance. `pinned_vars[i]` = an
    // active variable bound (dx/dp = 0); `active_constraints[i]` = an
    // equality row or a binding inequality. We want only the two masks,
    // not a full `DiffHandoff`, so go through the shared `masks` helper on
    // the borrowed duals rather than cloning x / λ / z_L / z_U just to
    // discard them.
    let equality_mask: Vec<bool> = bridge
        .state
        .g_l
        .iter()
        .zip(bridge.state.g_u.iter())
        .map(|(l, u)| l == u)
        .collect();
    let (pinned_vars, active_constraints) = pounce_sensitivity::DiffHandoff::masks(
        &bridge.state.final_z_l,
        &bridge.state.final_z_u,
        &bridge.state.final_lambda,
        &equality_mask,
        pounce_sensitivity::DEFAULT_ACTIVE_TOL,
    );
    info.set_item("pinned_vars", pinned_vars.into_pyarray_bound(py))?;
    info.set_item(
        "active_constraints",
        active_constraints.into_pyarray_bound(py),
    )?;
    info.set_item("active_tol", pounce_sensitivity::DEFAULT_ACTIVE_TOL)?;
    Ok(info)
}

/// The dense `(m, n)` Jacobian pattern, row-major — the same index pairs
/// `np.divmod(np.arange(m * n), n)` produces in `_preflight.py`, and the
/// order in which a `jacobian(x)` written against the dense default returns
/// its values. Used when the user object omits the optional
/// `jacobianstructure` callback (gh#765).
///
/// `m * n` is computed in `usize` and range-checked before it is narrowed:
/// `nele_jac` is a signed 32-bit `Index`, so a large dense pattern (m = n =
/// 50 000 is already 2.5e9 entries) would otherwise wrap to a negative or
/// truncated count and mis-size every structure buffer downstream. Such a
/// problem cannot be meant to be dense anyway, so the message points at the
/// callback that declares the real pattern.
fn dense_jacobian_structure(m: usize, n: usize) -> PyResult<(Vec<Index>, Vec<Index>, Index)> {
    let nnz = m
        .checked_mul(n)
        .filter(|&nnz| nnz <= Index::MAX as usize)
        .ok_or_else(|| {
            PyValueError::new_err(format!(
                "problem_obj has no jacobianstructure(), so the Jacobian is taken \
                 to be dense (m, n) = ({m}, {n}) -- but m*n exceeds the solver's \
                 signed-32-bit nonzero count. Add a jacobianstructure() method \
                 returning the (rows, cols) of the actual sparse pattern."
            ))
        })?;
    let mut rows = Vec::with_capacity(nnz);
    let mut cols = Vec::with_capacity(nnz);
    for i in 0..m {
        for j in 0..n {
            rows.push(i as Index);
            cols.push(j as Index);
        }
    }
    Ok((rows, cols, nnz as Index))
}

/// With no `jacobianstructure()`, `jacobian(x)` must return all `m * n`
/// entries. One that returns its sparse values instead (a misspelled
/// structure method, gh#1273) used to fail every evaluation and end in
/// `Invalid_Number_Detected` with the cause only in the log. Ask once, at
/// `x0`, and refuse the solve with the cause. A `jacobian` that raises or
/// returns something without a length is left to the solve to report.
fn check_dense_jacobian_length(obj: &Py<PyAny>, x0: &[Number], m: usize, n: usize) -> PyResult<()> {
    Python::with_gil(|py| {
        let bound = obj.bind(py);
        let x = PyArray1::<Number>::from_slice_bound(py, x0);
        let entries = |v: Bound<'_, PyAny>| match flat_array(&v) {
            Some(flat) => Ok(flat.len()),
            None => v.len(),
        };
        let len = match bound.call_method1("jacobian", (x,)).and_then(entries) {
            Ok(len) => len,
            Err(e) if e.is_instance_of::<PyException>(py) => return Ok(()),
            // A Ctrl-C is not the solve's to report.
            Err(e) => return Err(e),
        };
        if len == m * n {
            return Ok(());
        }
        let hint = if bound.hasattr("jacobian_structure").unwrap_or(false) {
            " It has a jacobian_structure() method: the name pounce reads is \
             jacobianstructure(), without the underscore."
        } else {
            ""
        };
        Err(PyValueError::new_err(format!(
            "problem_obj has no jacobianstructure(), so the Jacobian is taken to \
             be dense and jacobian(x) must return m*n = {m}*{n} = {} values, but \
             it returned {len} at x0. Add a jacobianstructure() method returning \
             the (rows, cols) of the sparse pattern.{hint}",
            m * n
        )))
    })
}

/// Variant of `decode_structure` that infers `nnz` from the input
/// instead of validating against a pre-computed count.
fn decode_structure_inferred(val: &Py<PyAny>) -> PyResult<(Vec<Index>, Vec<Index>)> {
    Python::with_gil(|py| {
        let bound = val.bind(py);
        let rows_obj: Py<PyAny>;
        let cols_obj: Py<PyAny>;
        if let Ok(list) = bound.downcast::<PyList>() {
            if list.len() != 2 {
                return Err(PyValueError::new_err(
                    "structure must be a (rows, cols) pair",
                ));
            }
            rows_obj = list.get_item(0)?.unbind();
            cols_obj = list.get_item(1)?.unbind();
        } else if let Ok(tup) = bound.downcast::<pyo3::types::PyTuple>() {
            if tup.len() != 2 {
                return Err(PyValueError::new_err(
                    "structure must be a (rows, cols) pair",
                ));
            }
            rows_obj = tup.get_item(0)?.unbind();
            cols_obj = tup.get_item(1)?.unbind();
        } else {
            return Err(PyValueError::new_err(
                "structure must be a tuple or list (rows, cols)",
            ));
        }
        let rows = extract_index_vec_inferred(&rows_obj, "structure rows")?;
        let cols = extract_index_vec_inferred(&cols_obj, "structure cols")?;
        if rows.len() != cols.len() {
            return Err(PyValueError::new_err(format!(
                "structure rows and cols length mismatch: {} vs {}",
                rows.len(),
                cols.len()
            )));
        }
        let _ = decode_structure;
        Ok((rows, cols))
    })
}

fn extract_index_vec_inferred(val: &Py<PyAny>, what: &str) -> PyResult<Vec<Index>> {
    Python::with_gil(|py| {
        let bound = val.bind(py);
        // Non-contiguous integer views (e.g. `idx[::2]`) still downcast to
        // these array types, so fall back to a strided ndarray view instead
        // of letting `as_slice()` error (L49).
        if let Ok(arr) = bound.downcast::<PyArray1<i64>>() {
            return Ok(match unsafe { arr.as_slice() } {
                Ok(s) => s.iter().map(|&x| x as Index).collect(),
                Err(_) => arr
                    .readonly()
                    .as_array()
                    .iter()
                    .map(|&x| x as Index)
                    .collect(),
            });
        }
        if let Ok(arr) = bound.downcast::<PyArray1<i32>>() {
            return Ok(match unsafe { arr.as_slice() } {
                Ok(s) => s.iter().map(|&x| x as Index).collect(),
                Err(_) => arr
                    .readonly()
                    .as_array()
                    .iter()
                    .map(|&x| x as Index)
                    .collect(),
            });
        }
        let mut out = Vec::new();
        for item in bound.iter()? {
            let v: i64 = item?.extract().map_err(|e| {
                PyValueError::new_err(format!("{what}: expected int sequence ({e})"))
            })?;
            out.push(v as Index);
        }
        Ok(out)
    })
}

pub(crate) fn extract_f64_vec(
    val: &Py<PyAny>,
    expected: usize,
    what: &str,
) -> PyResult<Vec<Number>> {
    Python::with_gil(|py| {
        let bound = val.bind(py);
        if let Ok(arr) = bound.downcast::<PyArray1<Number>>() {
            let got = arr.len();
            if got != expected {
                return Err(PyValueError::new_err(format!(
                    "{what}: expected length {expected}, got {got}",
                )));
            }
            // `as_slice()` requires C-contiguity. A valid but non-contiguous
            // float64 array (a strided view such as `x[::2]`, or a column of
            // a 2-D array) is still a `PyArray1<f64>`, so it reaches this fast
            // path; copy it via a strided ndarray view rather than erroring
            // (L49). The generic fallback below is never hit for such arrays.
            return Ok(match unsafe { arr.as_slice() } {
                Ok(s) => s.to_vec(),
                Err(_) => arr.readonly().as_array().iter().copied().collect(),
            });
        }
        let mut out = Vec::with_capacity(expected);
        for item in bound.iter()? {
            let v: Number = item?.extract()?;
            out.push(v);
        }
        if out.len() != expected {
            return Err(PyValueError::new_err(format!(
                "{what}: expected length {expected}, got {}",
                out.len()
            )));
        }
        Ok(out)
    })
}

fn decode_bounds(
    val: Option<Py<PyAny>>,
    expected: usize,
    default: Number,
) -> PyResult<Vec<Number>> {
    if expected == 0 {
        return Ok(Vec::new());
    }
    match val {
        None => Ok(vec![default; expected]),
        Some(v) => extract_f64_vec(&v, expected, "bounds"),
    }
}

/// Mirror of `pounce-cli`'s `default_backend_factory`: FERAL with the
/// caller's `feral_*` overrides. The python wrapper always uses FERAL —
/// the optional MA57 backend would require linking against
/// `pounce-hsl`, which we deliberately keep out of the wheel.
///
/// Hence no `Ma57Config` parameter here, unlike the two factories it
/// mirrors (gh#825): there is no MA57 arm for one to reach. If the wheel
/// ever links pounce-hsl, this function gains the parameter and the
/// `"resto."`-prefixed snapshot at its call site, or the `ma57_*`
/// options go silently missing on the Python path the way they did
/// everywhere else.
///
/// `sink` is the application's restoration summary sink.
fn default_backend_factory(
    feral_cfg: pounce_feral::FeralConfig,
    sink: std::sync::Arc<std::sync::Mutex<pounce_linsol::summary::LinearSolverSummary>>,
) -> LinearBackendFactory {
    Box::new(
        move |_choice: LinearSolverChoice| -> Box<dyn SparseSymLinearSolverInterface> {
            // Only FERAL is wired into the wheel build; the `_choice`
            // argument is honored by the CLI build (which can route to
            // MA57) but ignored here.
            Box::new(
                pounce_feral::FeralSolverInterface::with_config(feral_cfg.clone())
                    .with_summary_sink(std::sync::Arc::clone(&sink)),
            )
        },
    )
}

// ─────────────────────────────────────────────────────────────
// §7.3 SQP working-set encoding helpers. Python representation:
// a 2-tuple `(bounds, constraints)` of numpy int8 arrays whose
// element values are the same `POUNCE_WS_*` integer codes used
// by the C ABI (0..=3). int8 (vs int64) keeps wire size minimal
// for large `n`/`m`.
// ─────────────────────────────────────────────────────────────

fn encode_working_set<'py>(
    py: Python<'py>,
    ws: &pounce_qp::WorkingSet,
) -> Bound<'py, pyo3::types::PyTuple> {
    use pounce_qp::{BoundStatus, ConsStatus};
    let bounds_vec: Vec<i8> = ws
        .bounds
        .iter()
        .map(|s| match s {
            BoundStatus::Inactive => 0,
            BoundStatus::AtLower => 1,
            BoundStatus::AtUpper => 2,
            BoundStatus::Fixed => 3,
        })
        .collect();
    let cons_vec: Vec<i8> = ws
        .constraints
        .iter()
        .map(|s| match s {
            ConsStatus::Inactive => 0,
            ConsStatus::AtLower => 1,
            ConsStatus::AtUpper => 2,
            ConsStatus::Equality => 3,
        })
        .collect();
    let b_arr = bounds_vec.into_pyarray_bound(py).into_any();
    let c_arr = cons_vec.into_pyarray_bound(py).into_any();
    pyo3::types::PyTuple::new_bound(py, &[b_arr, c_arr])
}

fn decode_working_set(
    py: Python<'_>,
    obj: &Py<PyAny>,
    n: usize,
    m: usize,
) -> PyResult<pounce_qp::WorkingSet> {
    let bound = obj.bind(py);
    let tup: &Bound<'_, pyo3::types::PyTuple> = bound
        .downcast::<pyo3::types::PyTuple>()
        .map_err(|_| PyValueError::new_err("working_set must be a (bounds, constraints) tuple"))?;
    if tup.len() != 2 {
        return Err(PyValueError::new_err(
            "working_set tuple must have exactly two elements",
        ));
    }
    let bounds_obj = tup.get_item(0)?;
    let cons_obj = tup.get_item(1)?;
    let bounds_codes = extract_i8_vec(&bounds_obj.unbind(), n, "working_set[0] (bounds)")?;
    let cons_codes = extract_i8_vec(&cons_obj.unbind(), m, "working_set[1] (constraints)")?;
    let mut bounds = Vec::with_capacity(n);
    for (i, &c) in bounds_codes.iter().enumerate() {
        bounds.push(match c {
            0 => pounce_qp::BoundStatus::Inactive,
            1 => pounce_qp::BoundStatus::AtLower,
            2 => pounce_qp::BoundStatus::AtUpper,
            3 => pounce_qp::BoundStatus::Fixed,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "working_set bounds[{i}] = {c} not in 0..=3"
                )));
            }
        });
    }
    let mut constraints = Vec::with_capacity(m);
    for (i, &c) in cons_codes.iter().enumerate() {
        constraints.push(match c {
            0 => pounce_qp::ConsStatus::Inactive,
            1 => pounce_qp::ConsStatus::AtLower,
            2 => pounce_qp::ConsStatus::AtUpper,
            3 => pounce_qp::ConsStatus::Equality,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "working_set constraints[{i}] = {c} not in 0..=3"
                )));
            }
        });
    }
    Ok(pounce_qp::WorkingSet {
        bounds,
        constraints,
    })
}

fn extract_i8_vec(val: &Py<PyAny>, expected: usize, what: &str) -> PyResult<Vec<i8>> {
    Python::with_gil(|py| {
        // Best-effort decode: pull an i64 list out of the object,
        // then narrow. Supports python lists, tuples, and numpy
        // arrays of any integer dtype.
        let bound = val.bind(py);
        let vals: Vec<i64> = bound
            .extract()
            .map_err(|e| PyValueError::new_err(format!("{what}: cannot extract integers: {e}")))?;
        if vals.len() != expected {
            return Err(PyValueError::new_err(format!(
                "{what}: length {} != expected {expected}",
                vals.len()
            )));
        }
        let mut out = Vec::with_capacity(expected);
        for (i, &v) in vals.iter().enumerate() {
            if !(-128..=127).contains(&v) {
                return Err(PyValueError::new_err(format!(
                    "{what}[{i}] = {v} outside int8 range"
                )));
            }
            out.push(v as i8);
        }
        Ok(out)
    })
}

/// `info["status"]` for a solve stopped by an `intermediate` callback that
/// raised (gh#986 item 6). Outside the engine's `ApplicationReturnStatus`
/// range, so it cannot collide with a real exit.
pub(crate) const CALLBACK_ERROR_STATUS: i32 = -198;

pub(crate) fn status_message(status: ApplicationReturnStatus) -> &'static str {
    use ApplicationReturnStatus::*;
    match status {
        SolveSucceeded => "Solve_Succeeded",
        SolvedToAcceptableLevel => "Solved_To_Acceptable_Level",
        InfeasibleProblemDetected => "Infeasible_Problem_Detected",
        SearchDirectionBecomesTooSmall => "Search_Direction_Becomes_Too_Small",
        DivergingIterates => "Diverging_Iterates",
        UserRequestedStop => "User_Requested_Stop",
        FeasiblePointFound => "Feasible_Point_Found",
        MaximumIterationsExceeded => "Maximum_Iterations_Exceeded",
        RestorationFailed => "Restoration_Failed",
        ErrorInStepComputation => "Error_In_Step_Computation",
        MaximumCpuTimeExceeded => "Maximum_CpuTime_Exceeded",
        MaximumWallTimeExceeded => "Maximum_WallTime_Exceeded",
        NotEnoughDegreesOfFreedom => "Not_Enough_Degrees_Of_Freedom",
        InvalidProblemDefinition => "Invalid_Problem_Definition",
        InvalidOption => "Invalid_Option",
        InvalidNumberDetected => "Invalid_Number_Detected",
        UnrecoverableException => "Unrecoverable_Exception",
        NonIpoptExceptionThrown => "NonIpopt_Exception_Thrown",
        InsufficientMemory => "Insufficient_Memory",
        InternalError => "Internal_Error",
    }
}
