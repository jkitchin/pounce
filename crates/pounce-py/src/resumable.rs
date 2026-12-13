//! `pounce._pounce.ResumableSolver`: a solve driven by reverse communication
//! (gh#1284). A thin binding over `pounce_resumable`; see that crate for how
//! the solve suspends and for the parity tests.

use numpy::{IntoPyArray, PyArray1};
use pounce_common::types::{Index, Number};
use pounce_resumable::pipeline::{OptionValue, PipelineOutcome, StandardPipeline};
use pounce_resumable::{EvalKind, Reply, Request, ResumableConfig, ResumableSolve, TnlpSpec};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyString};

use crate::problem::{decode_structure_inferred, extract_f64_vec, status_message};

const INF: Number = 2e19;

/// One request from a suspended solve. `kind` is one of `"f"`, `"grad_f"`,
/// `"g"`, `"jac_g"`, `"hess"`, `"iteration"` or `"done"`.
#[pyclass(name = "EvalRequest", module = "pounce._pounce", frozen)]
pub struct PyEvalRequest {
    #[pyo3(get)]
    kind: &'static str,
    #[pyo3(get)]
    x: Option<Py<PyArray1<Number>>>,
    /// `"hess"` only: the objective's weight in the Lagrangian Hessian.
    #[pyo3(get)]
    obj_factor: Option<Number>,
    /// `"hess"` only: constraint multipliers.
    #[pyo3(get)]
    lagrange: Option<Py<PyArray1<Number>>>,
    /// `"iteration"` only: a dict with `iter`, `restoration`, `obj_value`,
    /// `inf_pr`, `inf_du`, `mu`, `alpha_pr`, `alpha_du`.
    #[pyo3(get)]
    iteration: Option<Py<PyDict>>,
}

#[pymethods]
impl PyEvalRequest {
    fn __repr__(&self) -> String {
        format!("EvalRequest(kind={:?})", self.kind)
    }
}

fn to_request(py: Python<'_>, req: Option<&Request>) -> PyResult<PyEvalRequest> {
    let Some(req) = req else {
        return Ok(PyEvalRequest {
            kind: "done",
            x: None,
            obj_factor: None,
            lagrange: None,
            iteration: None,
        });
    };
    let x = req.x().map(|x| x.to_vec().into_pyarray_bound(py).unbind());
    let (obj_factor, lagrange) = match req {
        Request::Hess {
            obj_factor, lambda, ..
        } => (
            Some(*obj_factor),
            Some(lambda.clone().into_pyarray_bound(py).unbind()),
        ),
        _ => (None, None),
    };
    let iteration = match req {
        Request::Iteration(i) => {
            let d = PyDict::new_bound(py);
            d.set_item("iter", i.iter)?;
            d.set_item("restoration", i.restoration)?;
            d.set_item("obj_value", i.obj_value)?;
            d.set_item("inf_pr", i.inf_pr)?;
            d.set_item("inf_du", i.inf_du)?;
            d.set_item("mu", i.mu)?;
            d.set_item("alpha_pr", i.alpha_pr)?;
            d.set_item("alpha_du", i.alpha_du)?;
            let iterate = match &i.iterate {
                None => py.None(),
                Some(it) => {
                    let e = PyDict::new_bound(py);
                    e.set_item("x", it.x.clone().into_pyarray_bound(py))?;
                    e.set_item("obj_val", it.objective)?;
                    e.set_item("g", it.g.clone().into_pyarray_bound(py))?;
                    e.set_item("mult_g", it.lambda.clone().into_pyarray_bound(py))?;
                    e.set_item("mult_x_L", it.z_l.clone().into_pyarray_bound(py))?;
                    e.set_item("mult_x_U", it.z_u.clone().into_pyarray_bound(py))?;
                    e.into_any().unbind()
                }
            };
            d.set_item("iterate", iterate)?;
            Some(d.unbind())
        }
        _ => None,
    };
    Ok(PyEvalRequest {
        kind: req.kind(),
        x,
        obj_factor,
        lagrange,
        iteration,
    })
}

/// The solve and its pending reply. `ResumableSolve` holds `Rc`s and a
/// coroutine stack; it is only ever touched from the thread that owns this
/// object (the class is `unsendable`).
struct Running {
    solve: ResumableSolve<PipelineOutcome>,
    reply: Option<Reply>,
}

/// A reverse-communication ("ask/tell") interior-point solve.
///
/// ```python
/// s = pounce.ResumableSolver(n, m, x_l, x_u, g_l, g_u, options={...})
/// s.start(x0)
/// while (req := s.step()).kind != "done":
///     s.provide(evaluate(req))
/// x, info = s.result()
/// ```
///
/// Each `step()` runs the solver until it needs an evaluation and returns
/// the request; `provide()` stores the answer and the next `step()` resumes.
/// The solve's state (filter, line search, quasi-Newton memory, μ) stays
/// live between calls, so the result is the one a callback-driven solve
/// returning the same values would produce. Many solvers can be stepped in
/// lockstep and their requests answered by one batched evaluation.
#[pyclass(name = "ResumableSolver", module = "pounce._pounce", unsendable)]
pub struct PyResumableSolver {
    spec: TnlpSpec,
    options: Vec<(String, OptionValue)>,
    yield_iterations: bool,
    iterate_in_iterations: bool,
    running: Option<Running>,
}

/// A Python value as the reply to `kind`. `None` is a failed evaluation.
fn reply_for(
    py: Python<'_>,
    kind: &str,
    value: Option<&Py<PyAny>>,
    spec: &TnlpSpec,
) -> PyResult<Reply> {
    let Some(v) = value else {
        return Ok(if kind == "iteration" {
            Reply::Continue(true)
        } else {
            Reply::Failed
        });
    };
    let len = match kind {
        "f" => return Ok(Reply::Scalar(v.bind(py).extract::<f64>()?)),
        "iteration" => return Ok(Reply::Continue(v.bind(py).is_truthy()?)),
        "grad_f" => spec.n,
        "g" => spec.m,
        "jac_g" => spec.nnz_jac(),
        "hess" => spec.nnz_hess(),
        other => return Err(PyValueError::new_err(format!("unknown kind {other:?}"))),
    };
    Ok(Reply::Vector(extract_f64_vec(v, len, kind)?))
}

fn offer_kind(kind: &str) -> PyResult<EvalKind> {
    EvalKind::parse(kind).ok_or_else(|| {
        PyValueError::new_err(format!(
            "cannot offer {kind:?}: only \"f\", \"grad_f\", \"g\" and \"jac_g\" can be \
             answered ahead of the request"
        ))
    })
}

fn option_value(v: &Bound<'_, PyAny>, key: &str) -> PyResult<OptionValue> {
    if v.is_instance_of::<PyBool>() {
        let b: bool = v.extract()?;
        return Ok(OptionValue::Str(if b { "yes" } else { "no" }.into()));
    }
    if v.is_instance_of::<PyString>() {
        return Ok(OptionValue::Str(v.extract()?));
    }
    if v.is_instance_of::<PyInt>() {
        return Ok(OptionValue::Int(v.extract()?));
    }
    if v.is_instance_of::<PyFloat>() {
        return Ok(OptionValue::Num(v.extract()?));
    }
    Err(PyValueError::new_err(format!(
        "option {key}: expected str, bool, int or float"
    )))
}

fn bounds_or(
    v: Option<Py<PyAny>>,
    len: usize,
    default: Number,
    what: &str,
) -> PyResult<Vec<Number>> {
    match v {
        None => Ok(vec![default; len]),
        Some(v) => extract_f64_vec(&v, len, what),
    }
}

impl PyResumableSolver {
    fn running(&mut self) -> PyResult<&mut Running> {
        self.running
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("call start(x0) first"))
    }
}

#[pymethods]
impl PyResumableSolver {
    /// Args:
    ///     n, m: numbers of variables and constraints.
    ///     x_l, x_u, g_l, g_u: bounds (default unbounded; use +-2e19 or inf).
    ///     jac_structure: `(rows, cols)` of the constraint Jacobian; default
    ///         dense row-major `(m, n)`.
    ///     hess_structure: `(rows, cols)` of the lower-triangle Lagrangian
    ///         Hessian. Omit it to solve with L-BFGS: no `"hess"` request is
    ///         then ever issued.
    ///     options: solver options. `solver_selection` is pinned to `"nlp"`.
    ///     yield_iterations: also return an `"iteration"` request after every
    ///         iteration; `provide(False)` there stops the solve.
    ///     iterate_in_iterations: put the live iterate on each iteration
    ///         request, as `req.iteration["iterate"]` (`x`, `obj_val`, `g`,
    ///         `mult_g`, `mult_x_L`, `mult_x_U`; `None` during restoration).
    ///         Needs `yield_iterations`. Costs no evaluation.
    #[new]
    #[pyo3(signature = (n, m, x_l=None, x_u=None, g_l=None, g_u=None,
                        jac_structure=None, hess_structure=None, options=None,
                        yield_iterations=false, iterate_in_iterations=false))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        n: usize,
        m: usize,
        x_l: Option<Py<PyAny>>,
        x_u: Option<Py<PyAny>>,
        g_l: Option<Py<PyAny>>,
        g_u: Option<Py<PyAny>>,
        jac_structure: Option<Py<PyAny>>,
        hess_structure: Option<Py<PyAny>>,
        options: Option<Bound<'_, PyDict>>,
        yield_iterations: bool,
        iterate_in_iterations: bool,
    ) -> PyResult<Self> {
        if iterate_in_iterations && !yield_iterations {
            return Err(PyValueError::new_err(
                "iterate_in_iterations=True needs yield_iterations=True",
            ));
        }
        let clamp =
            |v: Vec<Number>| -> Vec<Number> { v.into_iter().map(|b| b.clamp(-INF, INF)).collect() };
        let (jac_rows, jac_cols) = match jac_structure {
            Some(s) if m > 0 => decode_structure_inferred(&s)?,
            _ => {
                let (r, c) = TnlpSpec::dense_jacobian(n, m);
                (r, c)
            }
        };
        let hess = hess_structure
            .map(|s| decode_structure_inferred(&s))
            .transpose()?;
        let spec = TnlpSpec {
            n,
            m,
            x_l: clamp(bounds_or(x_l, n, -INF, "x_l")?),
            x_u: clamp(bounds_or(x_u, n, INF, "x_u")?),
            g_l: clamp(bounds_or(g_l, m, -INF, "g_l")?),
            g_u: clamp(bounds_or(g_u, m, INF, "g_u")?),
            x0: vec![0.0; n],
            jac_rows,
            jac_cols,
            hess,
        };
        spec.validate()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let mut opts = Vec::new();
        if let Some(d) = options {
            for (k, v) in d.iter() {
                let key: String = k.extract()?;
                let val = option_value(&v, &key)?;
                opts.push((key, val));
            }
        }
        // Validate the options now, not at the first step.
        StandardPipeline::new(&opts, spec.hess.is_some()).map_err(PyValueError::new_err)?;
        Ok(Self {
            spec,
            options: opts,
            yield_iterations,
            iterate_in_iterations,
            running: None,
        })
    }

    #[getter]
    fn n(&self) -> usize {
        self.spec.n
    }

    #[getter]
    fn m(&self) -> usize {
        self.spec.m
    }

    #[getter]
    fn nnz_jac(&self) -> usize {
        self.spec.nnz_jac()
    }

    #[getter]
    fn nnz_hess(&self) -> usize {
        self.spec.nnz_hess()
    }

    /// Begin a solve from `x0`. Restarting a solver abandons any solve in
    /// progress (its stack is unwound).
    fn start(&mut self, x0: Py<PyAny>) -> PyResult<()> {
        let mut spec = self.spec.clone();
        spec.x0 = extract_f64_vec(&x0, spec.n, "x0")?;
        let pipe = StandardPipeline::new(&self.options, spec.hess.is_some())
            .map_err(PyValueError::new_err)?;
        let cfg = ResumableConfig {
            yield_iterations: self.yield_iterations,
            iterate_in_iterations: self.iterate_in_iterations,
            ..ResumableConfig::default()
        };
        let solve = ResumableSolve::new(spec, cfg, move |tnlp| pipe.run(tnlp))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        self.running = Some(Running { solve, reply: None });
        Ok(())
    }

    /// Run until the solver needs an evaluation or finishes, and return the
    /// request (`kind == "done"` once finished).
    ///
    /// Before the first step nothing is pending. After an evaluation request
    /// the answer must be `provide()`d first; an `"iteration"` request may be
    /// stepped past without one (meaning continue).
    fn step(&mut self, py: Python<'_>) -> PyResult<PyEvalRequest> {
        let run = self.running()?;
        if run.solve.is_done() {
            return to_request(py, None);
        }
        let reply = run.reply.take();
        if reply.is_none()
            && let Some(req) = run.solve.pending()
            && !matches!(req, Request::Iteration(_))
        {
            return Err(PyRuntimeError::new_err(format!(
                "a `{}` request is pending; provide() its value before stepping",
                req.kind()
            )));
        }
        // Release the GIL while the solver computes, as `Solver.solve` does,
        // so solvers stepped on other threads overlap. SAFETY: the closure
        // runs on this thread (`allow_threads` does not move it), so the
        // `Rc`s inside the solve are never shared across threads; `Send` is
        // asserted only to satisfy the signature.
        struct SendPtr(*mut ResumableSolve<PipelineOutcome>);
        unsafe impl Send for SendPtr {}
        let ptr = SendPtr(&mut run.solve);
        let res = py.allow_threads(move || {
            let p = ptr;
            // SAFETY: `p.0` is a unique borrow of `run.solve`, live for this call.
            let solve = unsafe { &mut *p.0 };
            solve.advance(reply).map(|r| r.cloned())
        });
        match res {
            Ok(req) => to_request(py, req.as_ref()),
            Err(e) => Err(PyRuntimeError::new_err(e.to_string())),
        }
    }

    /// Answer the pending request. `"f"` takes a float; `"grad_f"`, `"g"`,
    /// `"jac_g"` and `"hess"` take a 1-D array of the right length (`n`, `m`,
    /// `nnz_jac`, `nnz_hess`); `"iteration"` takes a bool (`False` stops).
    /// `None` reports that the evaluation failed at this point.
    ///
    /// `kind`, when given, must match the pending request: a cheap guard for
    /// a driver that answers out of order.
    ///
    /// `extras` answers other kinds at the same point ahead of being asked,
    /// e.g. `provide(f, extras={"g": g})` for a model that computes both in
    /// one pass: when the solver then needs `g` at this exact `x` it takes
    /// the value instead of returning a request. See `offer`.
    #[pyo3(signature = (value, kind=None, extras=None))]
    fn provide(
        &mut self,
        py: Python<'_>,
        value: Option<Py<PyAny>>,
        kind: Option<&str>,
        extras: Option<Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        let spec = self.spec.clone();
        let run = self.running()?;
        let Some(req) = run.solve.pending().cloned() else {
            return Err(PyRuntimeError::new_err("no request is pending"));
        };
        if let Some(k) = kind
            && k != req.kind()
        {
            return Err(PyValueError::new_err(format!(
                "provide(kind={k:?}) but the pending request is {:?}",
                req.kind()
            )));
        }
        let reply = reply_for(py, req.kind(), value.as_ref(), &spec)?;
        if let Some(extras) = extras {
            let Some(x) = req.x() else {
                return Err(PyValueError::new_err(
                    "extras need an evaluation point; the pending request is an iteration",
                ));
            };
            for (k, v) in extras.iter() {
                let k: String = k.extract()?;
                let ek = offer_kind(&k)?;
                let v: Option<Py<PyAny>> = (!v.is_none()).then(|| v.unbind());
                let r = reply_for(py, &k, v.as_ref(), &spec)?;
                run.solve
                    .offer(ek, x, r)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
            }
        }
        run.reply = Some(reply);
        Ok(())
    }

    /// Answer `kind` at `x` before the solver asks. The next time the solve
    /// needs `kind` at exactly this `x` (bit for bit) it uses `value` and
    /// does not return a request. One offer is held per kind; a newer one
    /// replaces it. `kind` is `"f"`, `"grad_f"`, `"g"` or `"jac_g"`;
    /// `value=None` offers a failed evaluation.
    #[pyo3(signature = (kind, x, value))]
    fn offer(
        &mut self,
        py: Python<'_>,
        kind: &str,
        x: Py<PyAny>,
        value: Option<Py<PyAny>>,
    ) -> PyResult<()> {
        let spec = self.spec.clone();
        let ek = offer_kind(kind)?;
        let x = extract_f64_vec(&x, spec.n, "x")?;
        let r = reply_for(py, kind, value.as_ref(), &spec)?;
        self.running()?
            .solve
            .offer(ek, &x, r)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Evaluations served from offers instead of a request, so far.
    #[getter]
    fn offer_hits(&self) -> usize {
        self.running.as_ref().map_or(0, |r| r.solve.offer_hits())
    }

    /// The request the solve is suspended on (`None` before the first step;
    /// `kind == "done"` once finished).
    fn pending(&self, py: Python<'_>) -> PyResult<Option<PyEvalRequest>> {
        let Some(run) = self.running.as_ref() else {
            return Ok(None);
        };
        if run.solve.is_done() {
            return to_request(py, None).map(Some);
        }
        run.solve
            .pending()
            .map(|r| to_request(py, Some(r)))
            .transpose()
    }

    #[getter]
    fn done(&self) -> bool {
        self.running.as_ref().is_some_and(|r| r.solve.is_done())
    }

    /// `(x, info)` once the solve has finished, with the `info` keys of
    /// `Problem.solve` that apply here.
    fn result<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyArray1<Number>>, Bound<'py, PyDict>)> {
        let run = self
            .running
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("call start(x0) first"))?;
        let out = run
            .solve
            .outcome()
            .ok_or_else(|| PyRuntimeError::new_err("the solve has not finished"))?;
        // A solve refused before it starts (an option the solver rejects at
        // run time, such as `fixed_variable_treatment=make_constraint`)
        // reports a status and no point. Report it the way `Problem.solve`
        // does, with zeros and a NaN objective, instead of raising.
        let spec = run.solve.spec();
        let (x, obj_value, g, lambda, z_l, z_u) = match run.solve.solution() {
            Some(s) => (s.x, s.obj_value, s.g, s.lambda, s.z_l, s.z_u),
            None => (
                vec![0.0; spec.n],
                Number::NAN,
                vec![0.0; spec.m],
                vec![0.0; spec.m],
                vec![0.0; spec.n],
                vec![0.0; spec.n],
            ),
        };
        let s = &out.statistics;
        let info = PyDict::new_bound(py);
        info.set_item("status", out.status as i32)?;
        info.set_item("status_msg", status_message(out.status))?;
        info.set_item(
            "success",
            matches!(
                out.status,
                pounce_nlp::return_codes::ApplicationReturnStatus::SolveSucceeded
                    | pounce_nlp::return_codes::ApplicationReturnStatus::SolvedToAcceptableLevel
            ),
        )?;
        info.set_item("obj_val", obj_value)?;
        info.set_item("g", g.into_pyarray_bound(py))?;
        info.set_item("mult_g", lambda.into_pyarray_bound(py))?;
        info.set_item("mult_x_L", z_l.into_pyarray_bound(py))?;
        info.set_item("mult_x_U", z_u.into_pyarray_bound(py))?;
        info.set_item("iter_count", s.iteration_count as Index)?;
        info.set_item("num_obj_evals", s.num_obj_evals)?;
        info.set_item("num_constr_evals", s.num_constr_evals)?;
        info.set_item("num_obj_grad_evals", s.num_obj_grad_evals)?;
        info.set_item("num_constr_jac_evals", s.num_constr_jac_evals)?;
        info.set_item("num_hess_evals", s.num_hess_evals)?;
        info.set_item("offer_hits", run.solve.offer_hits())?;
        let so = PyDict::new_bound(py);
        so.set_item("tried", out.second_opinion_tried.clone())?;
        so.set_item("promoted_by", out.second_opinion_promoted_by)?;
        info.set_item("second_opinion", so)?;
        Ok((x.into_pyarray_bound(py), info))
    }
}
