//! Python → Rust TNLP bridge.
//!
//! [`PyTnlp`] implements [`pounce_nlp::TNLP`] by calling Python
//! callables stored as [`Py<PyAny>`]. The Python user provides:
//!
//! ```python
//! class MyProblem:
//!     def objective(self, x):           -> float
//!     def gradient(self, x):            -> array(n)
//!     def constraints(self, x):         -> array(m)             # if m > 0
//!     def jacobian(self, x):            -> array(nnz_jac)       # if m > 0
//!     def jacobianstructure(self):      -> (rows, cols)         # optional
//!     def hessian(self, x, lam, obj_f): -> array(nnz_hess)      # if exact-hess
//!     def hessianstructure(self):       -> (rows, cols)         # called once
//!     def intermediate(self, *stats):   -> bool | None          # optional
//! ```
//!
//! Both structure callbacks are resolved once, in `build_tnlp_init`, and
//! both are optional. Omitting `jacobianstructure` declares a dense
//! `(m, n)` Jacobian whose `jacobian(x)` returns all `m * n` entries
//! row-major (cyipopt's documented default, gh#765); omitting `hessian` /
//! `hessianstructure` runs the solve with `hessian_approximation =
//! limited-memory`.
//!
//! Bounds (`lb`, `ub`, `cl`, `cu`) and starting point come through
//! [`PyTnlpInit`], populated by the `Problem.solve` wrapper.
//!
//! **Native backend (gh#1273).** When the `problem_obj` is a
//! `pounce.NlProblem`, there is nothing to call back into: the model is
//! already a Rust [`NlTnlp`]. [`PyTnlpInit::native`] then holds an owned
//! clone of it, and every evaluation, together with what the model can
//! say about itself (linearity, nonlinear variables, derivative proofs,
//! `.nl` scaling suffixes, names), goes to that clone with no Python and
//! no GIL. That is the evaluator the CLI and `solve_nlp_batch` solve the
//! same model with. The bridge keeps everything else (bounds, starting
//! point, final-iterate capture), so `Problem`, `Solver` and the
//! sensitivity layer see one type either way.
//!
//! All NumPy ↔ Rust transfers use zero-copy views where the alignment
//! and dtype permit, with a copy fallback. Buffers handed back to the
//! solver (gradient, jacobian values, hessian values) are written into
//! the `&mut [f64]` slice the trait provides, never reallocated.

use numpy::{PyArray1, PyArrayMethods, PyUntypedArrayMethods};
use pounce_common::types::{Index, Number};
use pounce_nlp::live_iterate::unscaled_objective;
use pounce_nlp::return_codes::AlgorithmMode;
use pounce_nlp::tnlp::{
    BoundsInfo, IndexStyle, IpoptCq, IpoptData, IterStats, NlpInfo, ScalingRequest, Solution,
    SparsityRequest, StartingPoint, TNLP,
};

use crate::nl_problem::NativeTnlp;
use crate::problem::UserScaling;
use pounce_nlp::constant_derivatives::DerivativeProofs;
use pounce_nlp::tnlp::{Linearity, MetaData};
use pyo3::exceptions::{PyException, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

/// What ends a solve from inside a callback: a `KeyboardInterrupt`, a
/// `SystemExit`, or any other exception that is not an `Exception`. Such an
/// exception asks the program to stop, so it must not count as a failed
/// evaluation, which the solver backtracks from and carries on. It waits here
/// until the solve has returned, and is raised then. Clones share one slot.
///
/// The exception of a signal handler (Ctrl-C is one) also waits here, whatever
/// its type: no callback raised it. Python runs handlers on its main thread
/// only, so that thread has to look for them ([`Self::look_for_signals`]).
#[derive(Clone, Default)]
pub(crate) struct Interrupt {
    slot: std::sync::Arc<std::sync::Mutex<Option<PyErr>>>,
    /// When [`Self::poll_signals`] last looked.
    polled: std::sync::Arc<std::sync::Mutex<Option<std::time::Instant>>>,
}

/// How often a solve looks for signals. Each look takes the GIL, which can mean
/// waiting for another Python thread to let go of it (5 ms if that one is busy),
/// so not at every iteration.
pub(crate) const SIGNAL_POLL: std::time::Duration = std::time::Duration::from_millis(50);

impl Interrupt {
    fn slot(&self) -> std::sync::MutexGuard<'_, Option<PyErr>> {
        self.slot.lock().unwrap_or_else(|p| p.into_inner())
    }

    pub(crate) fn is_set(&self) -> bool {
        self.slot().is_some()
    }

    /// Raise the exception, if there is one. Looks for signals once more: with one
    /// pending, the first use of NumPy's C interface to build the result panics.
    pub(crate) fn raise(&self) -> PyResult<()> {
        self.look_for_signals();
        self.slot().take().map_or(Ok(()), Err)
    }

    /// Keep `e` if it is one of these; give any other back.
    fn catch(&self, e: PyErr) -> Result<(), PyErr> {
        if Python::with_gil(|py| e.is_instance_of::<PyException>(py)) {
            return Err(e);
        }
        self.slot().get_or_insert(e);
        Ok(())
    }

    /// Run the handlers of the signals that have arrived. Python does that on its
    /// main thread only, so on any other this does nothing.
    pub(crate) fn look_for_signals(&self) {
        if let Err(e) = Python::with_gil(|py| py.check_signals()) {
            self.slot().get_or_insert(e);
        }
    }

    /// [`Self::is_set`], after [`Self::look_for_signals`] if the last call that
    /// did so is [`SIGNAL_POLL`] ago.
    pub(crate) fn poll_signals(&self) -> bool {
        let due = {
            let mut polled = self.polled.lock().unwrap_or_else(|p| p.into_inner());
            let due = polled.is_none_or(|at| at.elapsed() >= SIGNAL_POLL);
            if due {
                *polled = Some(std::time::Instant::now());
            }
            due
        };
        if due {
            self.look_for_signals();
        }
        self.is_set()
    }
}

/// One-shot initialization payload assembled by `Problem.solve`.
pub(crate) struct PyTnlpInit {
    pub n: Index,
    pub m: Index,
    pub nele_jac: Index,
    pub nele_hess: Index,
    pub x_l: Vec<Number>,
    pub x_u: Vec<Number>,
    pub g_l: Vec<Number>,
    pub g_u: Vec<Number>,
    pub x0: Vec<Number>,
    /// Optional warm-start duals. When present and the solver option
    /// `warm_start_init_point` is `"yes"`, they are reported back to
    /// the IPM via [`TNLP::get_starting_point`].
    pub lam0: Option<Vec<Number>>,
    pub z_l0: Option<Vec<Number>>,
    pub z_u0: Option<Vec<Number>>,
    /// The Python `problem_obj` (with `objective`, `gradient`, ...).
    pub py_obj: Py<PyAny>,
    /// Pre-resolved sparsity patterns. We fetch these once at solve
    /// time so the `Structure` call below is a copy, not a re-entrant
    /// Python dispatch (which would need the GIL in a context the
    /// solver doesn't grant).
    pub jac_rows: Vec<Index>,
    pub jac_cols: Vec<Index>,
    pub hess_rows: Vec<Index>,
    pub hess_cols: Vec<Index>,
    /// `true` when the user provided an `hessian` method; otherwise the
    /// solver falls back to L-BFGS.
    pub has_hessian: bool,
    /// The `NlProblem` evaluator, when `py_obj` is one (gh#1273). `Some`
    /// routes every evaluation here instead of to Python.
    pub native: Option<NativeTnlp>,
    /// User-supplied NLP scaling installed via
    /// `Problem.set_problem_scaling`. Consulted by
    /// [`TNLP::get_scaling_parameters`] only; the IPM picks it up when
    /// `nlp_scaling_method=user-scaling` is set.
    pub user_scaling: Option<UserScaling>,
    /// Final-iterate capture targets. Populated by
    /// [`TNLP::finalize_solution`].
    pub final_x: Vec<Number>,
    pub final_z_l: Vec<Number>,
    pub final_z_u: Vec<Number>,
    pub final_g: Vec<Number>,
    pub final_lambda: Vec<Number>,
    pub final_obj: Number,
    pub final_status_code: i32,
    /// Set when the user's `intermediate` callback *raised* (gh#986 item 6):
    /// the formatted exception. The engine sees only a `false` return and
    /// reports `User_Requested_Stop`; the info builder uses this to tell a
    /// broken callback from a deliberate `return False`.
    pub callback_error: Option<String>,
    /// gh#986 review item 11: where a *batch* solve reads `callback_error`
    /// back. The batch moves each bridge onto a worker and gets only the
    /// engine's result back, so the bridge's own field is gone by the time
    /// the per-instance `info` is built; the batch keeps the other end of
    /// this handle.
    pub callback_error_sink: Option<std::sync::Arc<std::sync::Mutex<Option<String>>>>,
    /// Set by the first callback that a Ctrl-C (or `sys.exit()`) ends. From then
    /// on every evaluation fails without calling Python.
    pub interrupt: Interrupt,
    /// gh#986 review item 12: how `intermediate` is called, decided once
    /// from its signature on the first call: `Some(true)` positionally
    /// (cyipopt's order), `Some(false)` with keywords, `None` not yet known.
    pub intermediate_positional: Option<bool>,
}

/// The keyword names `intermediate` is called with, in cyipopt's positional
/// order.
const INTERMEDIATE_ARGS: [&str; 11] = [
    "alg_mod",
    "iter_count",
    "obj_value",
    "inf_pr",
    "inf_du",
    "mu",
    "d_norm",
    "regularization_size",
    "alpha_du",
    "alpha_pr",
    "ls_trials",
];

/// gh#986 review item 12: decide, from its signature, whether the user's
/// `intermediate` takes pounce's keywords or must be called positionally the
/// way cyipopt calls it. Keywords when it declares `**kwargs` or every one of
/// the names; positionally otherwise (`*args`, or the cyipopt parameter list
/// under other names). A signature that cannot be inspected (a builtin, a
/// C-implemented callable) keeps the keyword call.
///
/// Decided up front rather than by retrying on a `TypeError`: the first pass
/// retried positionally whenever the call raised `TypeError("... unexpected
/// keyword argument ...")`, which a callback *body* can raise too, so such a
/// body ran twice -- side effects and all -- before its error was reported.
fn intermediate_is_positional(py: Python<'_>, method: &Bound<'_, PyAny>) -> bool {
    let decided: PyResult<bool> = (|| {
        let inspect = py.import_bound("inspect")?;
        let sig = inspect.call_method1("signature", (method,))?;
        let param_cls = inspect.getattr("Parameter")?;
        let var_kw = param_cls.getattr("VAR_KEYWORD")?;
        let kw_only = param_cls.getattr("KEYWORD_ONLY")?;
        let pos_or_kw = param_cls.getattr("POSITIONAL_OR_KEYWORD")?;
        let mut names: Vec<String> = Vec::new();
        for p in sig.getattr("parameters")?.call_method0("values")?.iter()? {
            let p = p?;
            let kind = p.getattr("kind")?;
            if kind.eq(&var_kw)? {
                return Ok(false);
            }
            if kind.eq(&kw_only)? || kind.eq(&pos_or_kw)? {
                names.push(p.getattr("name")?.extract()?);
            }
        }
        Ok(!INTERMEDIATE_ARGS
            .iter()
            .all(|a| names.iter().any(|n| n == a)))
    })();
    decided.unwrap_or(false)
}

/// Trait-impl side of the bridge.
pub(crate) struct PyTnlp {
    pub(crate) state: PyTnlpInit,
}

impl PyTnlp {
    pub(crate) fn new(state: PyTnlpInit) -> Self {
        Self { state }
    }
}

/// Acquire the GIL and call `method` on `obj` with positional args
/// `(x,)`. Returns the result as a `Py<PyAny>` (caller decodes).
fn call1(obj: &Py<PyAny>, method: &str, x: &[Number]) -> PyResult<Py<PyAny>> {
    Python::with_gil(|py| {
        let arr = PyArray1::<Number>::from_slice_bound(py, x);
        let bound = obj.bind(py);
        let res = bound.call_method1(method, (arr,))?;
        Ok(res.unbind())
    })
}

/// An array of any shape and dtype as a flat (row-major) float array, which is
/// how cyipopt reads what a callback returns. `None` for anything that is not an
/// array, or that NumPy cannot convert.
pub(crate) fn flat_array<'py>(val: &Bound<'py, PyAny>) -> Option<Bound<'py, PyArray1<Number>>> {
    if !val.hasattr("ndim").ok()? {
        return None;
    }
    let np = val.py().import_bound("numpy").ok()?;
    let flat = np
        .call_method1("asarray", (val, "float64"))
        .ok()?
        .call_method0("ravel")
        .ok()?;
    flat.downcast_into::<PyArray1<Number>>().ok()
}

/// An objective value, one-element arrays included: an objective written with
/// matrix products returns shape `(1,)` or `(1, 1)`, and `float()` refuses those
/// as of NumPy 2.5.
fn scalar_value(val: &Bound<'_, PyAny>) -> PyResult<Number> {
    val.extract::<Number>().or_else(|e| {
        let flat = flat_array(val).ok_or(e)?;
        match flat.readonly().as_array().as_slice() {
            Some([v]) => Ok(*v),
            _ => Err(PyValueError::new_err(format!(
                "must return a scalar, got an array with {} entries",
                flat.len()
            ))),
        }
    })
}

/// Copy a float array or sequence into `out`. Errors when the number of
/// entries does not match.
fn copy_pyarray_into(val: &Py<PyAny>, out: &mut [Number], what: &str) -> PyResult<()> {
    Python::with_gil(|py| {
        let bound = val.bind(py);
        // Fast path: f64 NumPy array. Another array is made into one.
        let array = match bound.downcast::<PyArray1<Number>>() {
            Ok(arr) => Some(arr.clone()),
            Err(_) => flat_array(bound),
        };
        if let Some(arr) = array {
            let len = arr.len();
            if len != out.len() {
                return Err(PyValueError::new_err(format!(
                    "{what}: expected length {}, got {}",
                    out.len(),
                    len
                )));
            }
            // `as_slice()` requires C-contiguity; a valid non-contiguous
            // float64 array (e.g. a strided view returned by a user callback)
            // still downcasts here, so copy it via a strided ndarray view
            // rather than erroring (L49).
            match unsafe { arr.as_slice() } {
                Ok(view) => out.copy_from_slice(view),
                Err(_) => {
                    for (dst, src) in out.iter_mut().zip(arr.readonly().as_array().iter()) {
                        *dst = *src;
                    }
                }
            }
            return Ok(());
        }
        // A plain number where one value is expected.
        if let ([slot], Ok(v)) = (&mut *out, bound.extract::<Number>()) {
            *slot = v;
            return Ok(());
        }
        // Generic fallback: iterate the sequence, expect floats.
        let iter = bound.iter()?;
        let mut i = 0usize;
        for item in iter {
            let v: Number = item?.extract()?;
            if i >= out.len() {
                return Err(PyValueError::new_err(format!(
                    "{what}: too many entries (expected {})",
                    out.len()
                )));
            }
            out[i] = v;
            i += 1;
        }
        if i != out.len() {
            return Err(PyValueError::new_err(format!(
                "{what}: got {} entries, expected {}",
                i,
                out.len()
            )));
        }
        Ok(())
    })
}

impl PyTnlp {
    /// Run the Python evaluation `eval`, unless a callback was interrupted
    /// before. `None` is a failed evaluation: what failed is logged, because the
    /// solve would otherwise just end in `Invalid_Number_Detected` with nothing
    /// said about why. A callback that returns the wrong number of entries is one
    /// way to get there, and for `jacobian(x)` that is a realistic mistake since
    /// gh#765: an object with no `jacobianstructure` declares a dense `(m, n)`
    /// Jacobian, so returning only the structural nonzeros mismatches.
    fn evaluate<T>(&self, what: &str, eval: impl FnOnce(&Py<PyAny>) -> PyResult<T>) -> Option<T> {
        if self.state.interrupt.is_set() {
            return None;
        }
        match eval(&self.state.py_obj) {
            Ok(v) => Some(v),
            Err(e) => {
                if let Err(e) = self.state.interrupt.catch(e) {
                    tracing::error!(target: "pounce::py", "pounce-py: {what}(): {e}");
                }
                None
            }
        }
    }
}

impl TNLP for PyTnlp {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        // A batch instance that an interrupt reaches before it starts.
        if self.state.interrupt.is_set() {
            return None;
        }
        Some(NlpInfo {
            n: self.state.n,
            m: self.state.m,
            nnz_jac_g: self.state.nele_jac,
            nnz_h_lag: self.state.nele_hess,
            // We expose 0-based indices to the Python user; the
            // adapter translates if a backend wants 1-based.
            index_style: IndexStyle::C,
        })
    }

    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        b.x_l.copy_from_slice(&self.state.x_l);
        b.x_u.copy_from_slice(&self.state.x_u);
        b.g_l.copy_from_slice(&self.state.g_l);
        b.g_u.copy_from_slice(&self.state.g_u);
        true
    }

    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        if sp.init_x {
            sp.x.copy_from_slice(&self.state.x0);
        }
        if sp.init_lambda {
            if let Some(l) = &self.state.lam0 {
                sp.lambda.copy_from_slice(l);
            }
        }
        if sp.init_z {
            if let Some(z) = &self.state.z_l0 {
                sp.z_l.copy_from_slice(z);
            }
            if let Some(z) = &self.state.z_u0 {
                sp.z_u.copy_from_slice(z);
            }
        }
        true
    }

    fn get_scaling_parameters(&mut self, req: ScalingRequest<'_>) -> bool {
        let Some(s) = self.state.user_scaling.as_ref() else {
            // No `set_problem_scaling`: an `NlProblem` may still carry
            // `.nl` scaling suffixes, which the CLI honours too.
            return match self.state.native.as_mut() {
                Some(nt) => nt.tnlp.get_scaling_parameters(req),
                None => false,
            };
        };
        *req.obj_scaling = s.obj;
        if let Some(x) = s.x_scaling.as_ref() {
            if x.len() == req.x_scaling.len() {
                req.x_scaling.copy_from_slice(x);
                *req.use_x_scaling = true;
            } else {
                *req.use_x_scaling = false;
            }
        } else {
            *req.use_x_scaling = false;
        }
        if let Some(g) = s.g_scaling.as_ref() {
            if g.len() == req.g_scaling.len() {
                req.g_scaling.copy_from_slice(g);
                *req.use_g_scaling = true;
            } else {
                *req.use_g_scaling = false;
            }
        } else {
            *req.use_g_scaling = false;
        }
        if let Some(given) = s.g_scaling_given.as_ref() {
            if given.len() == req.g_scaling_given.len() {
                req.g_scaling_given.copy_from_slice(given);
            }
        }
        true
    }

    fn eval_f(&mut self, x: &[Number], new_x: bool) -> Option<Number> {
        if let Some(nt) = self.state.native.as_mut() {
            return nt.tnlp.eval_f(x, new_x);
        }
        self.evaluate("objective", |obj| {
            let v = call1(obj, "objective", x)?;
            Python::with_gil(|py| scalar_value(v.bind(py)))
        })
    }

    fn eval_grad_f(&mut self, x: &[Number], new_x: bool, grad_f: &mut [Number]) -> bool {
        if let Some(nt) = self.state.native.as_mut() {
            return nt.tnlp.eval_grad_f(x, new_x, grad_f);
        }
        self.evaluate("gradient", |obj| {
            copy_pyarray_into(&call1(obj, "gradient", x)?, grad_f, "gradient")
        })
        .is_some()
    }

    fn eval_g(&mut self, x: &[Number], new_x: bool, g: &mut [Number]) -> bool {
        if g.is_empty() {
            return true;
        }
        if let Some(nt) = self.state.native.as_mut() {
            return nt.tnlp.eval_g(x, new_x, g);
        }
        self.evaluate("constraints", |obj| {
            copy_pyarray_into(&call1(obj, "constraints", x)?, g, "constraints")
        })
        .is_some()
    }

    fn eval_jac_g(&mut self, x: Option<&[Number]>, new_x: bool, mode: SparsityRequest<'_>) -> bool {
        if let Some(nt) = self.state.native.as_mut() {
            return nt.tnlp.eval_jac_g(x, new_x, mode);
        }
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                if irow.len() != self.state.jac_rows.len() {
                    return false;
                }
                irow.copy_from_slice(&self.state.jac_rows);
                jcol.copy_from_slice(&self.state.jac_cols);
                true
            }
            // No constraints (m == 0) → no Jacobian entries to fill. Skip the
            // Python call entirely: the user object may legitimately omit
            // `jacobian` in the unconstrained case, so calling it would raise
            // a spurious AttributeError on every iteration.
            SparsityRequest::Values { values } if values.is_empty() => true,
            SparsityRequest::Values { values } => self
                .evaluate("jacobian", |obj| {
                    let res = call1(obj, "jacobian", x.unwrap_or(&[]))?;
                    copy_pyarray_into(&res, values, "jacobian")
                })
                .is_some(),
        }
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
        if let Some(nt) = self.state.native.as_mut() {
            return nt
                .tnlp
                .eval_h(x, new_x, obj_factor, lambda, new_lambda, mode);
        }
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                if irow.len() != self.state.hess_rows.len() {
                    return false;
                }
                irow.copy_from_slice(&self.state.hess_rows);
                jcol.copy_from_slice(&self.state.hess_cols);
                true
            }
            // No user Hessian → we declared a dense lower-triangle
            // sparsity in `Problem.solve` so the L-BFGS updater has a
            // non-empty work space to project onto. Hand back zeros; the
            // quasi-Newton updater overwrites them each iteration.
            SparsityRequest::Values { values } if !self.state.has_hessian => {
                for v in values.iter_mut() {
                    *v = 0.0;
                }
                true
            }
            SparsityRequest::Values { values } => {
                let xx = x.unwrap_or(&[]);
                let lam = lambda.unwrap_or(&[]);
                self.evaluate("hessian", |obj| {
                    let res = Python::with_gil(|py| -> PyResult<Py<PyAny>> {
                        let x_arr = PyArray1::<Number>::from_slice_bound(py, xx);
                        let lam_arr = PyArray1::<Number>::from_slice_bound(py, lam);
                        let bound = obj.bind(py);
                        let res = bound.call_method1("hessian", (x_arr, lam_arr, obj_factor))?;
                        Ok(res.unbind())
                    })?;
                    copy_pyarray_into(&res, values, "hessian")
                })
                .is_some()
            }
        }
    }

    // What the model can say about itself. A callback object cannot say
    // any of it, so these keep the trait's declining defaults unless the
    // backend is an `NlProblem` (gh#1273), whose answers are the CLI's.
    fn get_var_con_metadata(&mut self, var: &mut MetaData, con: &mut MetaData) -> bool {
        match self.state.native.as_mut() {
            Some(nt) => nt.tnlp.get_var_con_metadata(var, con),
            None => false,
        }
    }

    fn get_variables_linearity(&mut self, types: &mut [Linearity]) -> bool {
        match self.state.native.as_mut() {
            Some(nt) => nt.tnlp.get_variables_linearity(types),
            None => false,
        }
    }

    fn get_objective_variables_linearity(&mut self, types: &mut [Linearity]) -> bool {
        match self.state.native.as_mut() {
            Some(nt) => nt.tnlp.get_objective_variables_linearity(types),
            None => false,
        }
    }

    fn get_constraints_linearity(&mut self, types: &mut [Linearity]) -> bool {
        match self.state.native.as_mut() {
            Some(nt) => nt.tnlp.get_constraints_linearity(types),
            None => false,
        }
    }

    fn get_number_of_nonlinear_variables(&mut self) -> Index {
        match self.state.native.as_mut() {
            Some(nt) => nt.tnlp.get_number_of_nonlinear_variables(),
            None => -1,
        }
    }

    fn get_list_of_nonlinear_variables(&mut self, pos_nonlin_vars: &mut [Index]) -> bool {
        match self.state.native.as_mut() {
            Some(nt) => nt.tnlp.get_list_of_nonlinear_variables(pos_nonlin_vars),
            None => false,
        }
    }

    // Derivative constancy is a property of the algebra, not of the bounds
    // or starting point this bridge may override, so forwarding it is the
    // transparent-decorator case `TNLP::derivative_proofs` allows.
    fn derivative_proofs(&mut self) -> DerivativeProofs {
        match self.state.native.as_mut() {
            Some(nt) => nt.tnlp.derivative_proofs(),
            None => DerivativeProofs::default(),
        }
    }

    // A Python `hessian` method is the user's own code; an `NlProblem` has none.
    fn hessian_from_algebra(&self) -> bool {
        self.state
            .native
            .as_ref()
            .is_some_and(|nt| nt.tnlp.hessian_from_algebra())
    }

    // An `NlProblem` fires only an `intermediate` attached to it; without
    // one there is nothing to fire, and the stats build is skipped as the
    // CLI skips it (gh#965), unless the call is needed to end the solve. Such
    // a solve runs no Python code that would notice a Ctrl-C, so this looks.
    fn wants_intermediate_callback(&self) -> bool {
        self.state.native.is_none()
            || self.wants_current_iterate()
            || self.state.interrupt.poll_signals()
    }

    /// An `intermediate` method may call `Problem.get_current_iterate()`,
    /// and nothing says whether it will, so the iterate is built for every
    /// call when the object has one. The objective `intermediate` receives
    /// is unscaled with that iterate's scaling too.
    fn wants_current_iterate(&self) -> bool {
        Python::with_gil(|py| {
            self.state
                .py_obj
                .bind(py)
                .hasattr("intermediate")
                .unwrap_or(false)
        })
    }

    fn intermediate_callback(
        &mut self,
        stats: IterStats,
        _ip_data: &IpoptData,
        _ip_cq: &IpoptCq,
    ) -> bool {
        // Callback convention (gh#990 item 10): `inf_pr` here is the
        // algorithm's internal scaled slack-form residual -- the report's
        // `iterations[*].inf_pr_internal`, not its `inf_pr`. On a badly
        // scaled model the two differ (up to 1.74 on the column example).
        //
        // `obj_value` is the objective in this problem's own units, as
        // cyipopt passes it: `stats.obj_value` is the algorithm's, which
        // carries the total objective scale, and the iterate holds that
        // scale. A restoration iteration has no iterate of this problem,
        // and its `stats.obj_value` is the restoration problem's, so it
        // passes NaN.
        let obj_value = if matches!(stats.mode, AlgorithmMode::RestorationPhaseMode) {
            Number::NAN
        } else {
            unscaled_objective(stats.obj_value).unwrap_or(stats.obj_value)
        };
        //
        // Optional. If the user object has no `intermediate` method we
        // just keep going; any exception aborts the iteration with a
        // user-stop status (consistent with cyipopt).
        if self.state.interrupt.poll_signals() {
            return false;
        }
        let r: PyResult<Option<bool>> = Python::with_gil(|py| {
            let bound = self.state.py_obj.bind(py);
            if !bound.hasattr("intermediate")? {
                return Ok(None);
            }
            let method = bound.getattr("intermediate")?;
            let positional = match self.state.intermediate_positional {
                Some(p) => p,
                None => {
                    let p = intermediate_is_positional(py, &method);
                    self.state.intermediate_positional = Some(p);
                    p
                }
            };
            let res = if positional {
                // cyipopt's argument order (`INTERMEDIATE_ARGS`).
                method.call1((
                    stats.mode as i32,
                    stats.iter,
                    obj_value,
                    stats.inf_pr,
                    stats.inf_du,
                    stats.mu,
                    stats.d_norm,
                    stats.regularization_size,
                    stats.alpha_du,
                    stats.alpha_pr,
                    stats.ls_trials,
                ))?
            } else {
                let kwargs = PyDict::new_bound(py);
                kwargs.set_item(INTERMEDIATE_ARGS[0], stats.mode as i32)?;
                kwargs.set_item(INTERMEDIATE_ARGS[1], stats.iter)?;
                kwargs.set_item(INTERMEDIATE_ARGS[2], obj_value)?;
                kwargs.set_item(INTERMEDIATE_ARGS[3], stats.inf_pr)?;
                kwargs.set_item(INTERMEDIATE_ARGS[4], stats.inf_du)?;
                kwargs.set_item(INTERMEDIATE_ARGS[5], stats.mu)?;
                kwargs.set_item(INTERMEDIATE_ARGS[6], stats.d_norm)?;
                kwargs.set_item(INTERMEDIATE_ARGS[7], stats.regularization_size)?;
                kwargs.set_item(INTERMEDIATE_ARGS[8], stats.alpha_du)?;
                kwargs.set_item(INTERMEDIATE_ARGS[9], stats.alpha_pr)?;
                kwargs.set_item(INTERMEDIATE_ARGS[10], stats.ls_trials)?;
                method.call((), Some(&kwargs))?
            };
            if res.is_none() {
                return Ok(Some(true));
            }
            // cyipopt truthiness: any falsy return (`False`, `0`, `0.0`, an
            // empty container) requests a stop; truthy continues. A strict
            // `extract::<bool>()` rejects a valid falsy int `0` and, via
            // `unwrap_or(true)`, silently *continued* — ignoring the user's
            // stop. Use Python truthiness so `0` stops like cyipopt.
            Ok(Some(res.is_truthy()?))
        });
        match r {
            Ok(Some(v)) => v,
            Ok(None) => true,
            // A raising `intermediate` aborts the solve with a user-stop
            // status (consistent with cyipopt). Log it like the eval
            // callbacks (`objective`/`gradient`/…) so a crashing callback
            // leaves a trace instead of masquerading as a silent
            // `User_Requested_Stop`.
            Err(e) => {
                let Err(e) = self.state.interrupt.catch(e) else {
                    return false;
                };
                tracing::error!(
                    target: "pounce::py",
                    "pounce-py: intermediate() raised, so the solve is stopped \
                     (this is a callback failure, not a deliberate `return False`): {e}"
                );
                self.state.callback_error = Some(e.to_string());
                if let Some(sink) = &self.state.callback_error_sink {
                    *sink.lock().unwrap_or_else(|p| p.into_inner()) = Some(e.to_string());
                }
                false
            }
        }
    }

    fn finalize_solution(&mut self, sol: Solution<'_>, _d: &IpoptData, _q: &IpoptCq) {
        self.state.final_x.clear();
        self.state.final_x.extend_from_slice(sol.x);
        self.state.final_z_l.clear();
        self.state.final_z_l.extend_from_slice(sol.z_l);
        self.state.final_z_u.clear();
        self.state.final_z_u.extend_from_slice(sol.z_u);
        self.state.final_g.clear();
        self.state.final_g.extend_from_slice(sol.g);
        self.state.final_lambda.clear();
        self.state.final_lambda.extend_from_slice(sol.lambda);
        self.state.final_obj = sol.obj_value;
        self.state.final_status_code = sol.status as i32;
    }
}

/// Bind a Python object's `<attr>` and call it with no args. Returns
/// the raw `Py<PyAny>` so the caller can convert.
pub(crate) fn call0(obj: &Py<PyAny>, method: &str) -> PyResult<Py<PyAny>> {
    Python::with_gil(|py| {
        let bound = obj.bind(py);
        let res = bound.call_method0(method)?;
        Ok(res.unbind())
    })
}

/// Decode a `(rows, cols)` tuple-of-int-sequences into two `Vec<Index>`.
/// Used by `Problem.solve` to materialize `jacobianstructure()` and
/// `hessianstructure()` once before handing the bridge to the IPM.
pub(crate) fn decode_structure(val: &Py<PyAny>, nnz: usize) -> PyResult<(Vec<Index>, Vec<Index>)> {
    Python::with_gil(|py| {
        let bound = val.bind(py);
        let tup = bound
            .downcast::<PyTuple>()
            .map_err(|_| PyValueError::new_err("structure: expected a (rows, cols) tuple"))?;
        if tup.len() != 2 {
            return Err(PyValueError::new_err(
                "structure: expected a (rows, cols) tuple of length 2",
            ));
        }
        let rows_obj = tup.get_item(0)?;
        let cols_obj = tup.get_item(1)?;
        let rows = extract_index_vec(&rows_obj.unbind(), nnz, "structure rows")?;
        let cols = extract_index_vec(&cols_obj.unbind(), nnz, "structure cols")?;
        Ok((rows, cols))
    })
}

fn extract_index_vec(val: &Py<PyAny>, nnz: usize, what: &str) -> PyResult<Vec<Index>> {
    Python::with_gil(|py| {
        let bound = val.bind(py);
        // Try int NumPy array first.
        if let Ok(arr) = bound.downcast::<PyArray1<i64>>() {
            let v = unsafe { arr.as_slice()? }
                .iter()
                .map(|&x| x as Index)
                .collect::<Vec<_>>();
            if v.len() != nnz {
                return Err(PyValueError::new_err(format!(
                    "{what}: expected {} entries, got {}",
                    nnz,
                    v.len()
                )));
            }
            return Ok(v);
        }
        if let Ok(arr) = bound.downcast::<PyArray1<i32>>() {
            let v = unsafe { arr.as_slice()? }
                .iter()
                .map(|&x| x as Index)
                .collect::<Vec<_>>();
            if v.len() != nnz {
                return Err(PyValueError::new_err(format!(
                    "{what}: expected {} entries, got {}",
                    nnz,
                    v.len()
                )));
            }
            return Ok(v);
        }
        // Sequence fallback (list / tuple / generic iterable).
        let mut out = Vec::with_capacity(nnz);
        for item in bound.iter()? {
            let v: i64 = item?.extract()?;
            out.push(v as Index);
        }
        if out.len() != nnz {
            return Err(PyValueError::new_err(format!(
                "{what}: expected {} entries, got {}",
                nnz,
                out.len()
            )));
        }
        Ok(out)
    })
}
