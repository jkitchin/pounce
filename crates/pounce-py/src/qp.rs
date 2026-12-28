//! PyO3 bindings for the convex LP/QP solver (`pounce-convex`).
//!
//! Exposes the standard-form convex QP
//!
//! ```text
//! minimize    ½ xᵀP x + cᵀx
//! subject to  A x = b,  G x ≤ h,  lb ≤ x ≤ ub
//! ```
//!
//! as a Python `QpProblem`, with one-shot `solve_qp`, the batched /
//! multiple-RHS entry points (`solve_qp_batch`, `solve_qp_multi_rhs`),
//! and the build-once / solve-many `QpFactorization` handle — the same
//! capabilities the Rust crate offers, including the parallel batch.
//!
//! Sparse matrices are passed as COO triplets `(rows, cols, vals)` (three
//! equal-length sequences), matching how scipy `coo_matrix` exposes its
//! data; `P` is the **lower triangle** of the symmetric Hessian.

use numpy::IntoPyArray;
use pounce_convex::pipeline::{
    EngineSwitches, PipelineError, PresolveReport, certificate_solve_options, check_ipm_inertia,
    demote_unverified_optimal, solve_presolved_with_ray,
};
use pounce_convex::{
    ActiveSetOverrides, HessianInertia, resolve_presolved_failure, solve_qp_active_set_inertia,
};
use pounce_convex::{
    ConeSpec, QpFactorization, QpOptions, QpProblem, QpSensitivity, QpSolution, QpStatus,
    QpWarmStart, SensError, StopCheck, Triplet, solve_qp_batch_parallel,
    solve_qp_batch_parallel_warm, solve_qp_ipm, solve_qp_ipm_warm, solve_socp_ipm, with_stop_check,
};
use pounce_feral::FeralSolverInterface;
use pounce_linsol::SparseSymLinearSolverInterface;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::sync::Arc;
use std::time::Duration;

use crate::nlp_batch::run_watched;
use crate::tnlp_bridge::Interrupt;

fn backend() -> Box<dyn SparseSymLinearSolverInterface> {
    Box::new(FeralSolverInterface::new())
}

/// The convex interior point's backend for problem `p`: static pivoting on at
/// `tol >= 1e-8` when at most 1% of `p`'s columns are free (see
/// [`FeralSolverInterface::for_convex_ipm`]). The CLI's convex path uses the
/// same constructor, so both frontends factor the same way.
fn ipm_backend(
    p: &QpProblem,
    tol: f64,
) -> impl Fn() -> Box<dyn SparseSymLinearSolverInterface> + Copy {
    let free = p.free_column_fraction();
    move || Box::new(FeralSolverInterface::for_convex_ipm(tol, free))
}

/// Run `solve` with the GIL released, on this thread. A convex solve runs no
/// Python code, so nothing in it would notice a Ctrl-C: it looks for signals
/// itself, and what a handler raises ends it and is raised here.
pub(crate) fn run_solve<R: Send>(py: Python<'_>, solve: impl FnOnce() -> R + Send) -> PyResult<R> {
    let interrupt = Interrupt::default();
    let seen = interrupt.clone();
    let check: StopCheck = Arc::new(move || seen.poll_signals());
    let out = py.allow_threads(|| with_stop_check(Some(check), solve));
    interrupt.raise()?;
    Ok(out)
}

/// [`run_solve`] for a `batch` that runs on the Rayon pool, where Python runs no
/// signal handler (see [`run_watched`]).
fn run_batch<R: Send>(py: Python<'_>, batch: impl FnOnce() -> R + Send) -> PyResult<R> {
    let interrupt = Interrupt::default();
    let seen = interrupt.clone();
    let check: StopCheck = Arc::new(move || seen.is_set());
    let out = run_watched(py, &interrupt, || with_stop_check(Some(check), batch));
    interrupt.raise()?;
    Ok(out)
}

/// Transparent `Send` shim used to move a non-`Send` value (a factorization /
/// sensitivity holding `dyn SparseSymLinearSolverInterface` trait objects)
/// across a `py.allow_threads` boundary. SAFETY: the closure runs on the
/// calling thread after `PyEval_SaveThread` (it never actually crosses OS
/// threads), so the wrapped value is only ever touched by this one thread.
/// Method-call accessors (vs. field `.0`) defeat the 2021-edition
/// disjoint-capture rule so the closure captures the whole guard.
struct SendGuard<T>(T);
unsafe impl<T> Send for SendGuard<T> {}
impl<T> SendGuard<T> {
    fn new(v: T) -> Self {
        Self(v)
    }
    fn into_inner(self) -> T {
        self.0
    }
}

/// Inner-serial backend for the rayon-parallel batch / multi-RHS paths:
/// each worker builds its own serial factor so the only parallelism is
/// across instances (outer-parallel / inner-serial). No global state.
fn serial_backend() -> Box<dyn SparseSymLinearSolverInterface> {
    Box::new(FeralSolverInterface::serial())
}

/// Build a triplet list from `(rows, cols, vals)`, validating equal
/// lengths and (for `lower_only`) that no strict-upper entry is given.
fn triplets(
    rows: &[i64],
    cols: &[i64],
    vals: &[f64],
    what: &str,
    lower_only: bool,
) -> PyResult<Vec<Triplet>> {
    if rows.len() != cols.len() || rows.len() != vals.len() {
        return Err(PyValueError::new_err(format!(
            "{what}: rows/cols/vals must have equal length ({}, {}, {})",
            rows.len(),
            cols.len(),
            vals.len()
        )));
    }
    let mut out = Vec::with_capacity(rows.len());
    for k in 0..rows.len() {
        let (r, c) = (rows[k], cols[k]);
        if r < 0 || c < 0 {
            return Err(PyValueError::new_err(format!(
                "{what}: negative index at entry {k}"
            )));
        }
        let (r, c) = (r as usize, c as usize);
        if lower_only && c > r {
            return Err(PyValueError::new_err(format!(
                "{what}: entry ({r},{c}) is in the strict upper triangle; \
                 pass only the lower triangle of the symmetric Hessian P"
            )));
        }
        out.push(Triplet::new(r, c, vals[k]));
    }
    Ok(out)
}

/// Convex QP in standard form. Construct from dense `c` and COO triplets
/// for `P` (lower triangle), `A`, and `G`; `b`, `h`, `lb`, `ub` are dense
/// (omit `lb`/`ub` or pass empty for unbounded).
#[pyclass(name = "QpProblem", module = "pounce._pounce")]
#[derive(Clone)]
pub struct PyQpProblem {
    inner: QpProblem,
}

#[pymethods]
impl PyQpProblem {
    #[new]
    #[pyo3(signature = (
        n, c,
        p_rows=vec![], p_cols=vec![], p_vals=vec![],
        a_rows=vec![], a_cols=vec![], a_vals=vec![], b=vec![],
        g_rows=vec![], g_cols=vec![], g_vals=vec![], h=vec![],
        lb=vec![], ub=vec![],
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        n: usize,
        c: Vec<f64>,
        p_rows: Vec<i64>,
        p_cols: Vec<i64>,
        p_vals: Vec<f64>,
        a_rows: Vec<i64>,
        a_cols: Vec<i64>,
        a_vals: Vec<f64>,
        b: Vec<f64>,
        g_rows: Vec<i64>,
        g_cols: Vec<i64>,
        g_vals: Vec<f64>,
        h: Vec<f64>,
        lb: Vec<f64>,
        ub: Vec<f64>,
    ) -> PyResult<Self> {
        if c.len() != n {
            return Err(PyValueError::new_err(format!(
                "c has length {}, expected n = {n}",
                c.len()
            )));
        }
        if !lb.is_empty() && lb.len() != n {
            return Err(PyValueError::new_err(format!(
                "lb has length {}, expected 0 or n = {n}",
                lb.len()
            )));
        }
        if !ub.is_empty() && ub.len() != n {
            return Err(PyValueError::new_err(format!(
                "ub has length {}, expected 0 or n = {n}",
                ub.len()
            )));
        }
        let inner = QpProblem {
            n,
            p_lower: triplets(&p_rows, &p_cols, &p_vals, "P", true)?,
            c,
            a: triplets(&a_rows, &a_cols, &a_vals, "A", false)?,
            b,
            g: triplets(&g_rows, &g_cols, &g_vals, "G", false)?,
            h,
            lb,
            ub,
        };
        Ok(Self { inner })
    }

    #[getter]
    fn n(&self) -> usize {
        self.inner.n
    }

    #[getter]
    fn m_eq(&self) -> usize {
        self.inner.m_eq()
    }

    #[getter]
    fn m_ineq(&self) -> usize {
        self.inner.m_ineq()
    }
}

/// Turn a `QpStatus` into the lowercase string used in the result dict.
fn status_str(s: QpStatus) -> &'static str {
    match s {
        QpStatus::Optimal => "optimal",
        QpStatus::OptimalInaccurate => "optimal_inaccurate",
        QpStatus::PrimalInfeasible => "primal_infeasible",
        QpStatus::DualInfeasible => "dual_infeasible",
        QpStatus::IterationLimit => "iteration_limit",
        QpStatus::TimeLimit => "time_limit",
        QpStatus::NumericalFailure => "numerical_failure",
    }
}

/// Build the Python result dict `{x, y, z, z_lb, z_ub, obj, iters, status,
/// iterates, residuals}` from a `QpSolution`.
///
/// When `prob` is `Some`, the final KKT `residuals` block is attached, measured
/// against `cones` when the solve had any: `Gx ≤ h` is an orthant constraint
/// only on the plain-QP path, so a conic solve needs
/// [`QpSolution::kkt_residuals_conic`] (an orthant reading of a second-order
/// block is meaningless — pounce#209). Conic solves used to pass `None` here
/// and report no residuals at all. The `iterates` trace is always attached
/// (empty unless `collect_iterates` was set, so there is no overhead off the
/// opt-in path).
fn solution_dict<'py>(
    py: Python<'py>,
    sol: QpSolution,
    prob: Option<&QpProblem>,
    cones: &[ConeSpec],
    tol: f64,
) -> PyResult<Bound<'py, PyDict>> {
    solution_dict_hsde(py, sol, prob, cones, None, tol)
}

/// [`solution_dict`] plus the HSDE homogeneous scalars (gh#990 item 9).
///
/// `tau` and `kappa` are those of the HSDE run that produced the answer (`None` when
/// the answer came from a driver that has none). On `primal_infeasible` /
/// `dual_infeasible` the returned `y`, `z`, `z_lb`, `z_ub` (resp. `x`) are a
/// *ray* carrying the `1/tau` scale of the un-homogenized embedding; its
/// magnitude is meaningless. `certificate_scale` is the inf-norm of the
/// returned ray (the factor to divide by to get a unit-norm certificate), and
/// `None` on every other status.
fn solution_dict_hsde<'py>(
    py: Python<'py>,
    sol: QpSolution,
    prob: Option<&QpProblem>,
    cones: &[ConeSpec],
    hsde: Option<pounce_convex::hsde_scalars::HsdeScalars>,
    tol: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new_bound(py);
    d.set_item("status", status_str(sol.status))?;
    d.set_item("tau", hsde.map(|h| h.tau))?;
    d.set_item("kappa", hsde.map(|h| h.kappa))?;
    // One definition with the C API's `PounceQpGetCertificate`.
    d.set_item("certificate_scale", pounce_convex::certificate_scale(&sol))?;
    // gh#1181: the certificate itself, checked against the caller's own
    // problem. `solve_qp` replaces this with one that may also use the
    // presolve lift and an unreduced re-solve (see `attach_certificate`).
    let cert = prob.and_then(|p| pounce_convex::certificate(p, cones, &sol));
    attach_certificate(py, &d, cert)?;
    d.set_item("certificate_contradicted_by", py.None())?;
    d.set_item("replaced_verdict", py.None())?;
    d.set_item("obj", sol.obj)?;
    d.set_item("iters", sol.iters)?;

    // Final KKT residuals (see the doc comment).
    if let Some(p) = prob {
        // gh#984: for the orthant QP/LP path the four numbers are read above
        // their own finite-precision floor and in the objective's units -- the
        // measurement the `optimal` verdict is judged on -- so `status ==
        // "optimal"` never sits beside `kkt_error > tol`. The plain absolute
        // max is `kkt_error_raw`. Conic solves keep the plain residuals.
        // One definition with the C API's `PounceQpGetResiduals`.
        let (r, raw) = pounce_convex::reported_kkt_residuals(&sol, p, cones);
        let rd = PyDict::new_bound(py);
        rd.set_item("primal_infeasibility", r.primal_infeasibility)?;
        rd.set_item("dual_infeasibility", r.dual_infeasibility)?;
        rd.set_item("complementarity", r.complementarity)?;
        rd.set_item("kkt_error", r.kkt_error())?;
        rd.set_item("kkt_error_raw", raw.kkt_error())?;
        // gh#984 review: the raw components too, so a reader can see which
        // residual the floor / unit reading moved.
        rd.set_item("primal_infeasibility_raw", raw.primal_infeasibility)?;
        rd.set_item("dual_infeasibility_raw", raw.dual_infeasibility)?;
        rd.set_item("complementarity_raw", raw.complementarity)?;
        d.set_item("residuals", rd)?;

        // gh #293 naive-caller guardrail: attach a tiny-curvature scaling
        // warning when the solve did not cleanly converge (or returned a
        // machine-epsilon-tail certificate) on an ill-scaled objective, so a
        // caller inspecting `result["obj"]` is told *why* it may be off. Only
        // for the orthant QP/LP path — the ratio test reads `G` as inequality
        // rows, which is meaningless for second-order/exp/power cone blocks.
        if cones.is_empty() {
            // gh#984 review: a success that is within `tol` only in the
            // objective's unit (P scaled by 1e9: raw dual residual 4041) says
            // so rather than hiding the raw number behind `optimal`.
            if let Some(warn) = sol
                .scaling_diagnostic(p)
                .or_else(|| sol.unit_scaling_note(p, tol))
                .or_else(|| sol.ignored_rows_note(p))
            {
                d.set_item("scaling_warning", warn)?;
            }
        }
    }

    // Per-iteration convergence trace (empty unless `collect_iterates` set).
    let trace = PyList::empty_bound(py);
    for it in &sol.iterates {
        let row = PyDict::new_bound(py);
        row.set_item("iter", it.iter)?;
        row.set_item("objective", it.objective)?;
        row.set_item("primal_infeasibility", it.primal_infeasibility)?;
        row.set_item("dual_infeasibility", it.dual_infeasibility)?;
        row.set_item("mu", it.mu)?;
        row.set_item("alpha_primal", it.alpha_primal)?;
        row.set_item("alpha_dual", it.alpha_dual)?;
        trace.append(row)?;
    }
    d.set_item("iterates", trace)?;

    d.set_item("x", sol.x.into_pyarray_bound(py))?;
    d.set_item("y", sol.y.into_pyarray_bound(py))?;
    d.set_item("z", sol.z.into_pyarray_bound(py))?;
    d.set_item("z_lb", sol.z_lb.into_pyarray_bound(py))?;
    d.set_item("z_ub", sol.z_ub.into_pyarray_bound(py))?;
    Ok(d)
}

/// Set `d["certificate"]` (gh#1181): `None`, or a dict with `kind`
/// (`"primal_infeasible"` / `"dual_infeasible"`), `verified`, `source`,
/// `value`, `margin`, and either the Farkas ray `y`, `z`, `z_lb`, `z_ub` with
/// `residual`, `cone_violation`, or the recession direction `d` with
/// `hessian_residual`, `equality_residual`, `cone_violation`,
/// `bound_violation`. See `pounce_convex::certificate` for the algebra.
fn attach_certificate(
    py: Python<'_>,
    d: &Bound<'_, PyDict>,
    cert: Option<pounce_convex::Certificate>,
) -> PyResult<()> {
    use pounce_convex::Certificate;
    let Some(cert) = cert else {
        return d.set_item("certificate", py.None());
    };
    let cd = PyDict::new_bound(py);
    cd.set_item("kind", cert.kind())?;
    cd.set_item("verified", cert.verified())?;
    cd.set_item("source", cert.source().as_str())?;
    match cert {
        Certificate::PrimalInfeasible(f) => {
            cd.set_item("value", f.value)?;
            cd.set_item("margin", f.margin)?;
            cd.set_item("residual", f.residual)?;
            cd.set_item("cone_violation", f.cone_violation)?;
            cd.set_item("y", f.y.into_pyarray_bound(py))?;
            cd.set_item("z", f.z.into_pyarray_bound(py))?;
            cd.set_item("z_lb", f.z_lb.into_pyarray_bound(py))?;
            cd.set_item("z_ub", f.z_ub.into_pyarray_bound(py))?;
        }
        Certificate::DualInfeasible(r) => {
            cd.set_item("value", r.value)?;
            cd.set_item("margin", r.margin)?;
            cd.set_item("hessian_residual", r.hessian_residual)?;
            cd.set_item("equality_residual", r.equality_residual)?;
            cd.set_item("cone_violation", r.cone_violation)?;
            cd.set_item("bound_violation", r.bound_violation)?;
            cd.set_item("d", r.d.into_pyarray_bound(py))?;
        }
    }
    d.set_item("certificate", cd)
}

/// [`attach_certificate`], plus `certificate_contradicted_by`: the status
/// string of an unreduced re-solve that ended at reduced accuracy against the
/// infeasible or unbounded verdict, too far off to replace it, else `None`.
/// The verdict is then doubtful, and a `RuntimeWarning` says so.
fn attach_outcome(
    py: Python<'_>,
    d: &Bound<'_, PyDict>,
    outcome: pounce_convex::CertificateOutcome,
) -> PyResult<()> {
    attach_certificate(py, d, outcome.certificate)?;
    match outcome.contradicted_by {
        Some(s) => {
            let status: String = d
                .get_item("status")?
                .map_or(Ok(String::new()), |v| v.extract())?;
            PyErr::warn_bound(
                py,
                &py.get_type_bound::<pyo3::exceptions::PyRuntimeWarning>(),
                &format!(
                    "solve_qp: the {status:?} verdict is doubtful: it has no \
                     certificate that checks, and solving again without presolve \
                     ended {:?}, at a point too far off to replace it.",
                    status_str(s)
                ),
                1,
            )?;
            d.set_item("certificate_contradicted_by", status_str(s))
        }
        None => d.set_item("certificate_contradicted_by", py.None()),
    }
}

/// `qp_certificate=`: `"yes"` (default) re-solves the unreduced problem for a
/// ray when the verdict's own does not check, and reports the optimum if it
/// finds one instead; `"check"` never re-solves; `"no"` reports none. Returns `(report, may_resolve)`.
fn parse_certificate_mode(v: Option<&str>) -> PyResult<(bool, bool)> {
    match v.unwrap_or("yes") {
        "yes" => Ok((true, true)),
        "check" => Ok((true, false)),
        "no" => Ok((false, false)),
        other => Err(PyValueError::new_err(format!(
            "solve_qp: qp_certificate must be 'yes', 'check' or 'no', got {other:?}"
        ))),
    }
}

/// Extract a `QpWarmStart` from a Python mapping (typically a previous
/// result dict). Missing vector keys default to empty, so a partial warm
/// start (e.g. only `x`) is accepted; the solver validates dimensions and
/// falls back to a cold start if they don't match.
fn warm_from_dict(warm: &Bound<'_, PyDict>) -> PyResult<QpWarmStart> {
    let get = |key: &str| -> PyResult<Vec<f64>> {
        match warm.get_item(key)? {
            Some(v) => v.extract::<Vec<f64>>(),
            None => Ok(Vec::new()),
        }
    };
    Ok(QpWarmStart {
        x: get("x")?,
        y: get("y")?,
        z: get("z")?,
        z_lb: get("z_lb")?,
        z_ub: get("z_ub")?,
    })
}

/// Parse `(kind, value)` tuples into [`ConeSpec`]s. `kind` is
/// case-insensitive. The float `value` means the **dimension** for
/// `"nonneg"`/`"nn"`/`"+"` and `"soc"`/`"q"` (rounded to an integer), the
/// **exponent α** for `"pow"`/`"power"` (the 3-D power cone, `α ∈ (0,1)`),
/// and the **matrix size n** for `"psd"`/`"sdp"` (which spans `n(n+1)/2`
/// svec rows). `"exp"`/`"exponential"` is the fixed-dimension-3 exponential
/// cone (its `value` is ignored).
fn parse_cones(specs: Vec<(String, f64)>) -> PyResult<Vec<ConeSpec>> {
    specs
        .into_iter()
        .enumerate()
        .map(|(i, (kind, v))| match kind.to_ascii_lowercase().as_str() {
            // The nonnegative orthant is empty-safe (all its ops iterate), so a
            // 0-row block is harmless and permitted (`min = 0`).
            "nonneg" | "nn" | "+" => Ok(ConeSpec::Nonneg(cone_dim(&kind, i, v, 0)?)),
            // A second-order cone needs `≥ 1` row (`m = 1` is a nonneg); `m = 0`
            // would panic in `SecondOrderCone::new`, so reject it here (gh #278).
            "soc" | "q" | "secondorder" => Ok(ConeSpec::SecondOrder(cone_dim(&kind, i, v, 1)?)),
            "exp" | "exponential" | "e" => Ok(ConeSpec::Exponential),
            "pow" | "power" | "p" if v > 0.0 && v < 1.0 => Ok(ConeSpec::Power(v)),
            "pow" | "power" | "p" => Err(PyValueError::new_err(format!(
                "cones[{i}] ('{kind}'): power-cone exponent α must be in (0, 1), got {v}"
            ))),
            // A PSD cone of size `n ≥ 1` spans `n(n+1)/2` svec rows; `n = 0`
            // would index an empty eigenvalue vector (gh #278).
            "psd" | "sdp" | "s" => Ok(ConeSpec::Psd(cone_dim(&kind, i, v, 1)?)),
            other => Err(PyValueError::new_err(format!(
                "cones[{i}]: unknown cone kind '{other}' \
                 (use 'nonneg', 'soc', 'exp', 'pow', or 'psd')"
            ))),
        })
        .collect()
}

/// Validate a cone `value` that denotes an integer dimension (`nonneg`/`soc`)
/// or matrix size (`psd`) and convert it to `usize`. Rejects non-finite,
/// non-integer, and below-`min` values with a clear, catchable `ValueError`
/// naming the offending cone's index, kind, and value.
///
/// This is the front-line guard for gh #278: a degenerate dimension (an
/// explicit `0`, a **negative** value — which would otherwise saturate to `0`
/// in `v.round() as usize` — or a **fractional** value below `0.5` that rounds
/// to `0`) must never reach a cone constructor, where it panics across the FFI
/// boundary (`SecondOrderCone::new`'s assert, `PsdCone`'s empty-vector index).
/// `min` is `0` for the empty-safe nonnegative orthant and `1` for the
/// second-order and PSD cones.
fn cone_dim(kind: &str, index: usize, v: f64, min: usize) -> PyResult<usize> {
    if !v.is_finite() {
        return Err(PyValueError::new_err(format!(
            "cones[{index}] ('{kind}'): dimension must be a finite integer, got {v}"
        )));
    }
    let rounded = v.round();
    if (v - rounded).abs() > 1e-9 {
        return Err(PyValueError::new_err(format!(
            "cones[{index}] ('{kind}'): dimension must be a whole number, got {v}"
        )));
    }
    if rounded < min as f64 {
        return Err(PyValueError::new_err(format!(
            "cones[{index}] ('{kind}'): dimension must be ≥ {min}, got {rounded}"
        )));
    }
    Ok(rounded as usize)
}

fn opts(
    tol: Option<f64>,
    max_iter: Option<usize>,
    collect_iterates: bool,
    time_limit: Option<Duration>,
) -> QpOptions {
    opts_tau(tol, max_iter, collect_iterates, None, None, time_limit)
}

/// [`opts`] plus the fraction-to-boundary pair. `tau` is the floor of the
/// adaptive rule (and the flat value on non-orthant cones); `tau_max` its
/// ceiling — see [`QpOptions::tau_max`]. Both `None` keeps the solver
/// defaults; `tau_max == tau` is the static-τ behaviour.
fn opts_tau(
    tol: Option<f64>,
    max_iter: Option<usize>,
    collect_iterates: bool,
    tau: Option<f64>,
    tau_max: Option<f64>,
    time_limit: Option<Duration>,
) -> QpOptions {
    // The override rule is shared with the C API (`PounceQpSolve`).
    let mut o = pounce_convex::qp_options_from_overrides(tol, max_iter, tau, tau_max, time_limit);
    o.collect_iterates = collect_iterates;
    o
}

/// Validate a fraction-to-boundary parameter: it must be a finite number in
/// `(0, 1)`. Rejected here rather than clamped silently, since a τ outside
/// that range is meaningless (`τ ≥ 1` steps *onto or past* the cone boundary,
/// `τ ≤ 0` never moves).
fn check_tau(value: Option<f64>, name: &str) -> PyResult<()> {
    if let Some(t) = value
        && (!t.is_finite() || t <= 0.0 || t >= 1.0)
    {
        return Err(PyValueError::new_err(format!(
            "solve_qp: `{name}` must be a finite number strictly between 0 and \
             1 (the fraction of the distance to the cone boundary a step may \
             cover); got {t}"
        )));
    }
    Ok(())
}

/// Parse the `hessian_inertia` claim the frontend attaches to a `solve_qp`
/// call into the enum `pounce-qp` carries on its problem.
///
/// The frontend spells it, not the user: `python/pounce/qp.py` runs the
/// `check_psd` guard and reports what it found. `"psd"` is the default because
/// it is what every caller claimed implicitly before `method=` existed, so an
/// old call site keeps its exact behaviour.
fn parse_hessian_inertia(value: &str) -> PyResult<HessianInertia> {
    match value {
        "psd" => Ok(HessianInertia::Psd),
        "indefinite" => Ok(HessianInertia::Indefinite),
        "unknown" => Ok(HessianInertia::Unknown),
        other => Err(PyValueError::new_err(format!(
            "solve_qp: `hessian_inertia` must be 'psd', 'indefinite', or 'unknown', \
             got {other:?}"
        ))),
    }
}

/// Convert a `time_limit` given in **seconds** into the `Duration` the convex
/// options carry. `None` means unbounded (the solver default).
///
/// `Duration::try_from_secs_f64` rejects exactly the values that have no honest
/// deadline behind them — negative, NaN, and anything past what a `Duration`
/// can hold, `f64::INFINITY` included — so a bad budget raises a named
/// `ValueError` here rather than being clamped to something enormous and
/// silently behaving like "no limit". `0.0` is a real (immediate) deadline, the
/// wall-clock twin of `max_iter=0`: stop before doing any work.
fn time_limit_duration(secs: Option<f64>, func: &str) -> PyResult<Option<Duration>> {
    match secs {
        None => Ok(None),
        Some(v) => Duration::try_from_secs_f64(v).map(Some).map_err(|_| {
            PyValueError::new_err(format!(
                "{func}: `time_limit` must be a non-negative, finite number of \
                 seconds that fits in a duration (pass None for no limit); got {v}"
            ))
        }),
    }
}

/// Map a [`PipelineError`] from the shared convex pipeline to the
/// `ValueError` `solve_qp` raises, with its own name in front.
fn pipeline_err(e: PipelineError) -> PyErr {
    PyValueError::new_err(format!("solve_qp: {e}"))
}

/// Attach `presolve` and `crossover` to a result dict: each `None` when that
/// phase did not run, so a caller can tell "not asked for" from "ran and did
/// nothing".
fn attach_engine_reports(
    py: Python<'_>,
    d: &Bound<'_, PyDict>,
    pre: Option<PresolveReport>,
    cross: Option<pounce_convex::crossover::CrossoverReport>,
) -> PyResult<()> {
    match pre {
        Some(p) => {
            let pd = PyDict::new_bound(py);
            pd.set_item("outcome", p.outcome)?;
            pd.set_item("reason", p.reason)?;
            if let Some(st) = p.stats {
                pd.set_item("orig_vars", st.orig_vars)?;
                pd.set_item("reduced_vars", st.reduced_vars)?;
                pd.set_item("orig_rows", st.orig_rows)?;
                pd.set_item("reduced_rows", st.reduced_rows)?;
                pd.set_item("fixed_vars", st.fixed_vars)?;
                pd.set_item("free_cols_fixed", st.free_cols_fixed)?;
                pd.set_item("free_col_singletons", st.free_col_singletons)?;
                pd.set_item("aggregated_vars", st.aggregated_vars)?;
                pd.set_item("forcing_rows", st.forcing_rows)?;
                pd.set_item("dominated_cols", st.dominated_cols)?;
                pd.set_item("convex_dominated_cols", st.convex_dominated_cols)?;
                pd.set_item("implied_free_cols", st.implied_free_cols)?;
                pd.set_item("tightened_bounds", st.tightened_bounds)?;
                pd.set_item("relaxed_bounds", st.relaxed_bounds)?;
                pd.set_item("folded_cols", st.folded_cols)?;
                pd.set_item("folded_rows", st.folded_rows)?;
                pd.set_item("rounds", st.rounds)?;
                pd.set_item("exit", st.exit.to_string())?;
            }
            d.set_item("presolve", pd)?;
        }
        None => d.set_item("presolve", py.None())?,
    }
    match cross {
        Some(c) => {
            let cd = PyDict::new_bound(py);
            cd.set_item("engine", c.engine)?;
            cd.set_item("accepted", c.accepted)?;
            cd.set_item("superbasics", c.superbasics)?;
            cd.set_item("pivots_push", c.pivots_push)?;
            cd.set_item("pivots_phase1", c.pivots_phase1)?;
            cd.set_item("pivots_phase2", c.pivots_phase2)?;
            cd.set_item("flips", c.flips)?;
            cd.set_item("bridge_working_set_changes", c.bridge_working_set_changes)?;
            cd.set_item("kkt_error_before", c.kkt_error_before)?;
            cd.set_item("kkt_error_after", c.kkt_error_after)?;
            d.set_item("crossover", cd)?;
        }
        None => d.set_item("crossover", py.None())?,
    }
    Ok(())
}

/// Solve one convex QP. Returns a dict with the primal `x`, duals `y`
/// (equalities), `z` (inequalities), bound duals `z_lb`/`z_ub`, the
/// objective, iteration count, and a status string.
///
/// `warm_start` (optional) is a mapping with `x`/`y`/`z`/`z_lb`/`z_ub`
/// keys — e.g. a previous result dict for a nearby problem. It only
/// affects the iteration count, not the solution; a dimension mismatch is
/// ignored (cold start).
///
/// `collect_iterates` (default `false`) opts into the per-iteration
/// convergence trace, returned under the `iterates` key.
///
/// `tau`/`tau_max` bound the interior-point fraction-to-boundary parameter
/// (both `method="ipm"` only): each step covers at most that fraction of the
/// distance to the cone boundary. `tau` is the floor — the value used on the
/// predictor step and on non-orthant cones — and `tau_max` the ceiling of the
/// adaptive tail `τ = clamp(1 − μ, tau, tau_max)` that the orthant blocks
/// take as the solve converges. Raising `tau` or leaving `tau_max` at its
/// near-1 default is more aggressive (fewer iterations, especially warm
/// starting a sequence of nearby QPs); `tau_max=tau` pins τ flat, the most
/// conservative setting.
///
/// `time_limit` (seconds, default `None` = unbounded) caps the wall clock for
/// this solve; a solve that gives up at the budget reports status
/// `"time_limit"`, while one that reaches a verdict keeps it.
///
/// `hessian_inertia` is the frontend's finding about `P`, not a user knob:
/// `"psd"` (the default) is the claim every caller made implicitly before
/// `method=` existed, `"indefinite"` says the frontend's `check_psd` guard ran
/// and found a negative eigenvalue, and `"unknown"` offers no claim. Only
/// `method="active-set"` can act on it — the convex IPM requires a PSD
/// Hessian and returns a silently-wrong `"optimal"` at a saddle point without
/// one (gh #112), so `"indefinite"` is refused there rather than ignored.
///
/// `qp_presolve`, `qp_reg`, `qp_hsde`, `qp_equilibrate` and `qp_crossover` are
/// the CLI options of the same names (gh#990; asked for by discopt#1615), with the CLI's meaning. `None`
/// (the default for each) keeps this entry point's behaviour from before they
/// existed: no presolve, and the [`QpOptions`] defaults for the other four. See
/// [`EngineSwitches`] (moved to `pounce_convex::pipeline`, gh#1147) for
/// which engine reads which, and what is refused.
#[pyfunction]
#[pyo3(signature = (prob, tol=None, max_iter=None, warm_start=None, collect_iterates=false, method="ipm", tau=None, tau_max=None, time_limit=None, hessian_inertia="psd", qp_presolve=None, qp_reg=None, qp_hsde=None, qp_equilibrate=None, qp_crossover=None, qp_certificate=None))]
#[allow(clippy::too_many_arguments)]
pub fn solve_qp<'py>(
    py: Python<'py>,
    prob: &PyQpProblem,
    tol: Option<f64>,
    max_iter: Option<usize>,
    warm_start: Option<&Bound<'py, PyDict>>,
    collect_iterates: bool,
    method: &str,
    tau: Option<f64>,
    tau_max: Option<f64>,
    time_limit: Option<f64>,
    hessian_inertia: &str,
    qp_presolve: Option<bool>,
    qp_reg: Option<f64>,
    qp_hsde: Option<bool>,
    qp_equilibrate: Option<bool>,
    qp_crossover: Option<bool>,
    qp_certificate: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    check_tau(tau, "tau")?;
    let (want_cert, may_resolve) = parse_certificate_mode(qp_certificate)?;
    let t0 = std::time::Instant::now();
    check_tau(tau_max, "tau_max")?;
    let inertia = parse_hessian_inertia(hessian_inertia)?;
    let limit = time_limit_duration(time_limit, "solve_qp")?;
    let switches = EngineSwitches {
        presolve: qp_presolve,
        reg: qp_reg,
        hsde: qp_hsde,
        equilibrate: qp_equilibrate,
        crossover: qp_crossover,
    };
    switches
        .check(method == "active-set", warm_start.is_some())
        .map_err(pipeline_err)?;
    let mut o = opts_tau(tol, max_iter, collect_iterates, tau, tau_max, limit);
    switches.apply(&mut o);
    let presolve_on = switches.presolve.unwrap_or(false);
    let warm = warm_start.map(warm_from_dict).transpose()?;
    // gh#1181: the certificate for an infeasible or unbounded verdict.
    // `lift` is the presolve-lifted Farkas ray; the re-solve (an unreduced,
    // cold interior-point solve, within what is left of `time_limit`) runs
    // only when no ray before it checks, and only where it could find a
    // different one: after presolve, or behind the active-set engine. Never
    // on a `P` the caller reported indefinite, which the IPM cannot take.
    // A Farkas ray is then polished on both engines, as the CLI and the C
    // handle polish it (`polish_farkas`: the stationarity residual projected
    // out through the equality rows, kept only when the re-checked ray
    // verifies and is tighter). The active-set path used to skip it, so its
    // certificate could differ from the CLI's on the same model.
    let certify = |sol: &QpSolution, lift: Option<(Vec<f64>, Vec<f64>)>, differs: bool| {
        if !want_cert {
            return pounce_convex::CertificateOutcome {
                certificate: None,
                optimum: None,
                contradicted_by: None,
            };
        }
        let lift = lift.as_ref().map(|(y, z)| (y.as_slice(), z.as_slice()));
        let mut outcome =
            pounce_convex::certificate_or_resolve(&prob.inner, &[], sol, lift, || {
                let left = o.time_limit.map(|l| l.saturating_sub(t0.elapsed()));
                if !(may_resolve && differs && inertia != HessianInertia::Indefinite) {
                    return None;
                }
                let ro = certificate_solve_options(&o, sol.iters, left)?;
                pounce_convex::hsde_scalars::clear();
                pounce_convex::crossover::clear_report();
                Some(solve_qp_ipm(
                    &prob.inner,
                    &ro,
                    ipm_backend(&prob.inner, ro.tol),
                ))
            });
        outcome.certificate = outcome.certificate.map(|c| match c {
            pounce_convex::Certificate::PrimalInfeasible(f) => {
                pounce_convex::Certificate::PrimalInfeasible(
                    pounce_convex::certificate::polish_farkas(&prob.inner, &[], f, backend),
                )
            }
            other => other,
        });
        outcome
    };

    // `method` selects the engine, so that the *same* engine is reachable from
    // Python and from the CLI. Before this, `solver_selection="qp-active-set"`
    // meant the convex active-set driver on the CLI and the SQP outer loop in
    // `minimize` — one selector naming two different algorithms, silently.
    match method {
        "ipm" => {
            check_ipm_inertia(inertia).map_err(pipeline_err)?;
            let (sol, hs, pre, cross, cert, replaced) = run_solve(py, || {
                pounce_convex::hsde_scalars::clear();
                pounce_convex::crossover::clear_report();
                let (sol, pre, lift) = match &warm {
                    Some(w) => (
                        solve_qp_ipm_warm(&prob.inner, &o, w, ipm_backend(&prob.inner, o.tol)),
                        None,
                        None,
                    ),
                    None if presolve_on => {
                        let (sol, pre, lift) =
                            solve_presolved_with_ray(&prob.inner, &o, |p, po| {
                                solve_qp_ipm(p, po, ipm_backend(p, po.tol))
                            });
                        (
                            demote_unverified_optimal(&prob.inner, &o, sol),
                            Some(pre),
                            lift,
                        )
                    }
                    None => (
                        solve_qp_ipm(&prob.inner, &o, ipm_backend(&prob.inner, o.tol)),
                        None,
                        None,
                    ),
                };
                // Taken before the certificate's re-solve can overwrite them.
                let hs = pounce_convex::hsde_scalars::take();
                let cross = pounce_convex::crossover::take_report();
                let mut cert = certify(&sol, lift, presolve_on || warm.is_some());
                match cert.optimum.take() {
                    None => (sol, hs, pre, cross, cert, None),
                    // The re-solve's answer comes with its own.
                    Some(optimum) => (
                        optimum,
                        pounce_convex::hsde_scalars::take(),
                        pre,
                        pounce_convex::crossover::take_report(),
                        cert,
                        Some(sol.status),
                    ),
                }
            })?;
            let d = solution_dict_hsde(py, sol, Some(&prob.inner), &[], hs, o.tol)?;
            attach_engine_reports(py, &d, pre, cross)?;
            attach_outcome(py, &d, cert)?;
            d.set_item("replaced_verdict", replaced.map(status_str))?;
            Ok(d)
        }
        "active-set" => {
            if warm.is_some() {
                return Err(PyValueError::new_err(
                    "solve_qp: warm_start= is not supported with method='active-set' \
                     (the active-set engine warm-starts from a working set, not a \
                     primal-dual point; use solve_qp(method='ipm') or the Rust \
                     `solve_parametric` API)",
                ));
            }
            let ov = ActiveSetOverrides::default();
            let (sol, hs, pre, cross, cert, replaced) = run_solve(py, || {
                let t0 = std::time::Instant::now();
                let (sol, pre, lift) = if presolve_on {
                    let (sol, pre, lift) = solve_presolved_with_ray(&prob.inner, &o, |p, po| {
                        solve_qp_active_set_inertia(p, po, &ov, inertia, &mut backend)
                    });
                    let sol = resolve_presolved_failure(
                        &prob.inner,
                        &o,
                        inertia,
                        sol,
                        t0.elapsed(),
                        |p, po| solve_qp_active_set_inertia(p, po, &ov, inertia, &mut backend),
                    );
                    (sol, Some(pre), lift)
                } else {
                    let sol =
                        solve_qp_active_set_inertia(&prob.inner, &o, &ov, inertia, &mut backend);
                    (sol, None, None)
                };
                let mut cert = certify(&sol, lift, true);
                match cert.optimum.take() {
                    None => (sol, None, pre, None, cert, None),
                    Some(optimum) => (
                        optimum,
                        pounce_convex::hsde_scalars::take(),
                        pre,
                        pounce_convex::crossover::take_report(),
                        cert,
                        Some(sol.status),
                    ),
                }
            })?;
            let d = solution_dict_hsde(py, sol, Some(&prob.inner), &[], hs, o.tol)?;
            attach_engine_reports(py, &d, pre, cross)?;
            attach_outcome(py, &d, cert)?;
            d.set_item("replaced_verdict", replaced.map(status_str))?;
            Ok(d)
        }
        other => Err(PyValueError::new_err(format!(
            "solve_qp: method must be 'ipm' or 'active-set', got {other:?}"
        ))),
    }
}

/// Solve a standard-form conic program (LP/QP plus second-order, exponential,
/// and/or **power** cones). The inequality block `Gx ≤ h` is partitioned by
/// `cones`, a list of `(kind, value)` tuples covering the `m_ineq` rows in
/// order; each `s = h − Gx` block must lie in its cone. `value` is the
/// dimension for `"nonneg"`/`"soc"` and the exponent α for `"pow"`; `"exp"`
/// is the fixed 3-D exponential cone. Variable bounds are appended as a
/// trailing nonnegative block. Returns the usual result dict.
///
/// Problems containing an exponential or power cone route to the
/// non-symmetric HSDE driver, which also handles second-order cones — so a
/// SOC may be freely mixed with an exp/power cone.
///
/// `time_limit` (seconds, default `None` = unbounded) caps the wall clock for
/// this solve; see `solve_qp`.
#[pyfunction]
#[pyo3(signature = (prob, cones, tol=None, max_iter=None, collect_iterates=false, time_limit=None))]
pub fn solve_socp<'py>(
    py: Python<'py>,
    prob: &PyQpProblem,
    cones: Vec<(String, f64)>,
    tol: Option<f64>,
    max_iter: Option<usize>,
    collect_iterates: bool,
    time_limit: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let o = opts(
        tol,
        max_iter,
        collect_iterates,
        time_limit_duration(time_limit, "solve_socp")?,
    );
    let specs = parse_cones(cones)?;
    // PSD (self-scaled, symmetric driver) cannot be mixed with the
    // exponential/power cones (non-symmetric driver) in one problem.
    let has_nonsym = specs
        .iter()
        .any(|c| matches!(c, ConeSpec::Exponential | ConeSpec::Power(_)));
    let has_psd = specs.iter().any(|c| matches!(c, ConeSpec::Psd(_)));
    if has_nonsym && has_psd {
        return Err(PyValueError::new_err(
            "the PSD cone cannot be combined with exponential/power cones in \
             one problem (they use different drivers)",
        ));
    }
    // The cones must partition the rows of G exactly (an exp/power cone is
    // always 3 rows; a PSD(n) cone is n(n+1)/2 svec rows). Catch the mismatch
    // here with a clear, catchable error rather than letting the conic driver
    // index past the slack vector.
    let cone_rows: usize = specs.iter().map(|c| c.dim()).sum();
    if cone_rows != prob.inner.m_ineq() {
        return Err(PyValueError::new_err(format!(
            "cone dimensions sum to {cone_rows}, but G has {} inequality row(s); \
             the cones must partition the rows of G exactly \
             (an exponential or power cone is always 3 rows)",
            prob.inner.m_ineq()
        )));
    }
    let (sol, hs) = run_solve(py, || {
        pounce_convex::hsde_scalars::clear();
        let sol = solve_socp_ipm(&prob.inner, &specs, &o, backend);
        (sol, pounce_convex::hsde_scalars::take())
    })?;
    // Conic slack lives in a non-orthant cone: skip the orthant residuals.
    solution_dict_hsde(py, sol, Some(&prob.inner), &specs, hs, o.tol)
}

/// Solve a batch of convex QPs in parallel (across instances). Returns a
/// list of result dicts in input order. Releases the GIL for the solve.
///
/// `warm_starts` (optional) is a list of warm-start mappings (one per
/// problem, same length as `probs`) — e.g. the previous batch's result
/// dicts for a sequence of nearby batches. Each only affects its
/// instance's iteration count; a per-instance mismatch is ignored.
///
/// `time_limit` (seconds, default `None` = unbounded) is **per instance**, not
/// per batch: each solve opens its own deadline scope, so `time_limit=10` over
/// 100 problems permits 1000 s of wall clock. A shared clock would make *which*
/// instances get cancelled depend on rayon's scheduling, and so on the machine.
#[pyfunction]
#[pyo3(signature = (probs, tol=None, max_iter=None, warm_starts=None, time_limit=None))]
pub fn solve_qp_batch<'py>(
    py: Python<'py>,
    probs: Vec<PyQpProblem>,
    tol: Option<f64>,
    max_iter: Option<usize>,
    warm_starts: Option<Vec<Bound<'py, PyDict>>>,
    time_limit: Option<f64>,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let o = opts(
        tol,
        max_iter,
        false,
        time_limit_duration(time_limit, "solve_qp_batch")?,
    );
    let inners: Vec<QpProblem> = probs.into_iter().map(|p| p.inner).collect();
    let warms: Option<Vec<QpWarmStart>> = match warm_starts {
        Some(ws) => {
            if ws.len() != inners.len() {
                return Err(PyValueError::new_err(format!(
                    "warm_starts has length {}, expected {} (one per problem)",
                    ws.len(),
                    inners.len()
                )));
            }
            Some(ws.iter().map(warm_from_dict).collect::<PyResult<_>>()?)
        }
        None => None,
    };
    let sols = run_batch(py, || match &warms {
        Some(w) => solve_qp_batch_parallel_warm(&inners, w, &o, serial_backend),
        None => solve_qp_batch_parallel(&inners, &o, serial_backend),
    })?;
    sols.into_iter()
        .zip(inners.iter())
        .map(|(s, p)| solution_dict(py, s, Some(p), &[], o.tol))
        .collect()
}

/// Solve one QP structure (`base`) against many linear objectives `cs`
/// (a sequence of length-`n` vectors), in parallel. Returns a list of
/// result dicts in order.
///
/// `time_limit` (seconds, default `None` = unbounded) is **per right-hand
/// side**, not per call — see `solve_qp_batch`.
#[pyfunction]
#[pyo3(signature = (base, cs, tol=None, max_iter=None, time_limit=None))]
pub fn solve_qp_multi_rhs<'py>(
    py: Python<'py>,
    base: &PyQpProblem,
    cs: Vec<Vec<f64>>,
    tol: Option<f64>,
    max_iter: Option<usize>,
    time_limit: Option<f64>,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    for (k, c) in cs.iter().enumerate() {
        if c.len() != base.inner.n {
            return Err(PyValueError::new_err(format!(
                "cs[{k}] has length {}, expected n = {}",
                c.len(),
                base.inner.n
            )));
        }
    }
    let o = opts(
        tol,
        max_iter,
        false,
        time_limit_duration(time_limit, "solve_qp_multi_rhs")?,
    );
    let base_inner = base.inner.clone();
    let sols = run_batch(py, || {
        pounce_convex::solve_qp_multi_rhs_parallel(&base_inner, &cs, &o, serial_backend)
    })?;
    // Each solve shares the base structure but uses its own objective `cs[k]`;
    // attach residuals against that instance (a clone with `c` swapped in).
    sols.into_iter()
        .zip(cs.iter())
        .map(|(s, c)| {
            let mut prob = base_inner.clone();
            prob.c = c.clone();
            solution_dict(py, s, Some(&prob), &[], o.tol)
        })
        .collect()
}

/// Build-once / solve-many handle: builds the KKT symbolic factor once
/// for a fixed problem *structure* (same sparsity and set of finite
/// bounds), then reuses it across `solve()` calls that vary only the
/// numeric data. Mirrors `pounce.jax.JaxProblem`'s build-once ergonomics
/// for the convex QP solver.
//
// Genuinely `!Send`, so `unsendable` stays (pounce#477): the captured
// KKT factor holds `dyn SparseSymLinearSolverInterface` /
// `dyn TSymScalingMethod` trait objects, neither of which is `Send`.
// This is why `solve` below has to reach for `SendGuard` to cross its
// own `allow_threads` boundary. Same reasoning as `PySolver`; contrast
// `NlProblem`, whose marker was a policy default and is gone.
#[pyclass(name = "QpFactorization", module = "pounce._pounce", unsendable)]
pub struct PyQpFactorization {
    inner: QpFactorization,
    tol: f64,
}

#[pymethods]
impl PyQpFactorization {
    #[new]
    #[pyo3(signature = (base, tol=None, max_iter=None))]
    fn new(base: &PyQpProblem, tol: Option<f64>, max_iter: Option<usize>) -> PyResult<Self> {
        // No `time_limit` here on purpose (gh #585): this is a build-once /
        // solve-many handle, and a budget captured at build time would apply to
        // every later `solve()` with no way to say what it means.
        let o = opts(tol, max_iter, false, None);
        let inner = QpFactorization::build(&base.inner, &o, backend).ok_or_else(|| {
            PyValueError::new_err(
                "QpFactorization: initial factorization failed (structurally singular KKT system)",
            )
        })?;
        Ok(Self { inner, tol: o.tol })
    }

    /// Solve `prob`, reusing the captured symbolic factor. `prob` must
    /// share the captured structure; otherwise the result dict has
    /// status `"numerical_failure"`.
    ///
    /// `warm_start` (optional) seeds the iteration from a nearby problem's
    /// solution, combining symbolic-factor reuse with warm starting.
    #[pyo3(signature = (prob, warm_start=None))]
    fn solve<'py>(
        &mut self,
        py: Python<'py>,
        prob: &PyQpProblem,
        warm_start: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        // Parse the (Python) warm-start dict *before* dropping the GIL, then
        // run the pure-Rust solve with the GIL released so other threads make
        // progress — the QP path never calls back into Python (mirrors the
        // one-shot `solve_qp` above).
        let warm = match warm_start {
            Some(w) => Some(warm_from_dict(w)?),
            None => None,
        };
        let qp = &prob.inner;
        // `self.inner` holds non-`Send` linear-solver trait objects, so wrap the
        // exclusive borrow in `SendGuard` to cross the GIL-release boundary.
        let guard = SendGuard::new(&mut self.inner);
        let sol = run_solve(py, move || {
            let inner = guard.into_inner();
            match &warm {
                Some(w) => inner.solve_warm(qp, w),
                None => inner.solve(qp),
            }
        })?;
        solution_dict(py, sol, Some(&prob.inner), &[], self.tol)
    }
}

/// Post-optimal sensitivity for a convex QP — the sIPOPT analog. Solves the
/// problem on construction, then holds the active-set KKT factorization so
/// each `parametric_step` is a single back-substitution. Mirrors the NLP
/// `Solver` session (which caches the converged factor for
/// `parametric_step` / `reduced_hessian`), specialized to a QP.
//
// `!Send` for the same reason [`PyQpFactorization`] is (pounce#477):
// the held active-set KKT factorization owns non-`Send` linear-solver
// trait objects.
#[pyclass(name = "QpSensitivity", module = "pounce._pounce", unsendable)]
pub struct PyQpSensitivity {
    inner: QpSensitivity,
    x: Vec<f64>,
    obj: f64,
    m_eq: usize,
}

#[pymethods]
impl PyQpSensitivity {
    /// Solve `prob` and build its sensitivity. `active_tol` (default `1e-7`)
    /// is a floor on a multiplier relative to the forces it balances, below
    /// which its constraint is inactive (see `QpSensitivity::build`). Raises
    /// `ValueError` if the QP does not solve to optimality, or if the
    /// active-set KKT is singular (the parametric step is not unique).
    #[new]
    #[pyo3(signature = (prob, tol=None, max_iter=None, active_tol=1e-7))]
    fn new(
        py: Python<'_>,
        prob: &PyQpProblem,
        tol: Option<f64>,
        max_iter: Option<usize>,
        active_tol: f64,
    ) -> PyResult<Self> {
        // Unbounded on purpose (gh #585): sensitivity is only defined at an
        // optimum, so a cancelled solve here has nothing to hand back.
        let o = opts(tol, max_iter, false, None);
        // Both the IPM solve and the sensitivity factorization are pure Rust
        // (no Python callbacks), so run them with the GIL released — other
        // threads make progress during the solve (mirrors `solve_qp`).
        let qp = &prob.inner;
        // The built `QpSensitivity` holds non-`Send` linear-solver trait
        // objects, so wrap the closure's result in `SendGuard` to return it
        // across the GIL-release boundary. The factorization runs only when the
        // solve is optimal; otherwise the closure returns just the status and
        // the caller raises below (no panic-on-`None` unwrap).
        type Payload = (Vec<f64>, f64, Result<QpSensitivity, SensError>);
        let (status, payload): (QpStatus, Option<Payload>) = run_solve(py, || {
            let sol = solve_qp_ipm(qp, &o, ipm_backend(qp, o.tol));
            // gh #880: `OptimalInaccurate` now also carries the `σ`
            // cascade's "could not certify" verdict, and that population
            // built a payload before. See `QpSensitivity::build`.
            let payload = matches!(sol.status, QpStatus::Optimal | QpStatus::OptimalInaccurate)
                .then(|| {
                    (
                        sol.x.clone(),
                        sol.obj,
                        QpSensitivity::build(qp, &sol, &o, active_tol, backend),
                    )
                });
            SendGuard::new((sol.status, payload))
        })?
        .into_inner();
        let (x, obj, build_res) = match payload {
            Some(p) => p,
            None => {
                return Err(PyValueError::new_err(format!(
                    "QpSensitivity: the QP did not solve to optimality (status {}); \
                     sensitivity is only defined at an optimum",
                    status_str(status)
                )));
            }
        };
        let inner = build_res.map_err(|e| match e {
            SensError::NotOptimal => {
                PyValueError::new_err("QpSensitivity: solution is not optimal")
            }
            SensError::FactorizationFailed => PyValueError::new_err(
                "QpSensitivity: the active-set KKT is singular (the active constraint \
                 gradients are rank-deficient), so the parametric step is not unique",
            ),
            SensError::EigenFailed => {
                PyValueError::new_err("QpSensitivity: a symmetric eigensolve did not converge")
            }
            // Unreachable from Python: this constructor solves the problem
            // itself with the QP interior-point solver and takes no `cones=`,
            // so the solution it hands `build` is always an orthant one. The
            // arm exists because `SensError` is shared with the Rust API,
            // where a conic solution *can* reach `build` — and a message that
            // says "cannot happen here" is more useful than a silent `_ =>`
            // that would swallow a future variant.
            SensError::NotOrthantComplementary { row, what } => PyValueError::new_err(format!(
                "QpSensitivity: inequality row {row} does not complement ({what}). \
                 This should be unreachable from Python, where the QP is solved \
                 internally as an orthant problem — please report it."
            )),
            SensError::NonsmoothConePoint { block, what } => PyValueError::new_err(format!(
                "QpSensitivity: cone block {block} sits at a nonsmooth point ({what}). \
                 This should be unreachable from Python, which exposes no `cones=` \
                 argument — please report it."
            )),
            SensError::ActiveSetOverdetermined { block, what } => PyValueError::new_err(format!(
                "QpSensitivity: the active set around cone block {block} has no room \
                 left for a step ({what}). This should be unreachable from Python, \
                 which exposes no `cones=` argument — please report it."
            )),
            // `build` does not run the bound refinement, so it cannot raise
            // this. Named rather than swallowed for the same reason as above.
            SensError::Refinement(msg) => PyValueError::new_err(format!(
                "QpSensitivity: bound refinement reported '{msg}' during build, which \
                 does not run the refinement — please report it."
            )),
            SensError::ConePartitionMismatch { covered, m_ineq } => PyValueError::new_err(format!(
                "QpSensitivity: the cone partition covers {covered} rows but the problem \
                 has {m_ineq}. This should be unreachable from Python, which exposes no \
                 `cones=` argument — please report it."
            )),
        })?;
        Ok(Self {
            inner,
            x,
            obj,
            m_eq: prob.inner.m_eq(),
        })
    }

    /// First-order primal step `dx ≈ x*(b + Δb) − x*(b)` for a perturbation
    /// of the equality right-hand side `b`: constraint
    /// `pin_constraint_indices[k]` is perturbed by `deltas[k]`. Returns the
    /// length-`n` sensitivity, so `sensitivity.x + dx` predicts the
    /// perturbed solution (exact to first order while the active set holds).
    fn parametric_step<'py>(
        &mut self,
        py: Python<'py>,
        pin_constraint_indices: Vec<usize>,
        deltas: Vec<f64>,
    ) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
        if pin_constraint_indices.len() != deltas.len() {
            return Err(PyValueError::new_err(format!(
                "pin_constraint_indices has length {} but deltas has length {}",
                pin_constraint_indices.len(),
                deltas.len()
            )));
        }
        for &i in &pin_constraint_indices {
            if i >= self.m_eq {
                return Err(PyValueError::new_err(format!(
                    "pin constraint index {i} out of range (the QP has {} equality \
                     constraint(s); only equality-constraint RHS values are parameters)",
                    self.m_eq
                )));
            }
        }
        let dx = self.inner.parametric_step(&pin_constraint_indices, &deltas);
        Ok(dx.into_pyarray_bound(py))
    }

    /// Reduced Hessian of the QP on its active manifold (`Zᵀ P Z`) with its
    /// eigendecomposition. Returns a dict with `n_dof` (degrees of freedom),
    /// `matrix` and `eigenvectors` (flat, column-major `n_dof × n_dof`), and
    /// `eigenvalues` (ascending). Each eigenvector column's sign is pinned
    /// (largest-magnitude component positive), so a column read as a
    /// direction reproduces across builds. `rank_tol` (default `1e-9`) is
    /// the relative threshold for the rank of the active Jacobian.
    #[pyo3(signature = (rank_tol = 1e-9))]
    fn reduced_hessian<'py>(&self, py: Python<'py>, rank_tol: f64) -> PyResult<Bound<'py, PyDict>> {
        let rh = self.inner.reduced_hessian(rank_tol).map_err(|e| match e {
            SensError::EigenFailed => PyValueError::new_err(
                "QpSensitivity.reduced_hessian: a symmetric eigensolve did not converge, \
                 so the reduced Hessian's rank / null-space cannot be trusted",
            ),
            SensError::NotOptimal => {
                PyValueError::new_err("QpSensitivity: solution is not optimal")
            }
            SensError::FactorizationFailed => {
                PyValueError::new_err("QpSensitivity: the active-set KKT is singular")
            }
            // `reduced_hessian` cannot raise either of these — both are build
            // -time refusals and this object only exists once `build` returned
            // `Ok`. Named rather than caught by `_` so that adding a variant
            // `reduced_hessian` *can* raise fails the build here.
            SensError::NotOrthantComplementary { .. }
            | SensError::ConePartitionMismatch { .. }
            | SensError::NonsmoothConePoint { .. }
            | SensError::ActiveSetOverdetermined { .. }
            | SensError::Refinement(_) => PyValueError::new_err(
                "QpSensitivity.reduced_hessian: build-time refusal reported after a \
                     successful build — please report it",
            ),
        })?;
        let d = PyDict::new_bound(py);
        d.set_item("n_dof", rh.n_dof)?;
        d.set_item("matrix", rh.matrix.into_pyarray_bound(py))?;
        d.set_item("eigenvalues", rh.eigenvalues.into_pyarray_bound(py))?;
        d.set_item("eigenvectors", rh.eigenvectors.into_pyarray_bound(py))?;
        Ok(d)
    }

    /// The optimal primal solution `x*`.
    #[getter]
    fn x<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<f64>> {
        self.x.clone().into_pyarray_bound(py)
    }

    /// The optimal objective value.
    #[getter]
    fn obj(&self) -> f64 {
        self.obj
    }

    /// The active-set KKT dimension `n + m_eq + n_active`.
    #[getter]
    fn kkt_dim(&self) -> usize {
        self.inner.kkt_dim()
    }

    /// Hager 1-norm estimate of the KKT condition number `κ₁` (gh #284).
    #[getter]
    fn kkt_cond_estimate(&self) -> f64 {
        self.inner.kkt_cond_estimate()
    }

    /// Whether the sensitivity system is near-singular enough that the
    /// parametric step may be unreliable even after refinement (gh #284).
    #[getter]
    fn ill_conditioned(&self) -> bool {
        self.inner.ill_conditioned()
    }

    /// Relative KKT residual of the most recent parametric step, or `None`
    /// before any step has been taken (gh #284).
    #[getter]
    fn last_step_residual(&self) -> Option<f64> {
        self.inner.last_step_residual()
    }

    /// Inequality rows (indices into `G`) in the active set.
    #[getter]
    fn active_inequalities(&self) -> Vec<usize> {
        self.inner.active_ineq().to_vec()
    }

    /// Variables whose bound is in the active set.
    #[getter]
    fn active_bounds(&self) -> Vec<usize> {
        self.inner.active_bound_vars().to_vec()
    }

    /// Inequality rows at which strict complementarity fails.
    #[getter]
    fn weakly_active_inequalities(&self) -> Vec<usize> {
        self.inner.weakly_active_ineq().to_vec()
    }

    /// Variables whose bound is weakly active.
    #[getter]
    fn weakly_active_bounds(&self) -> Vec<usize> {
        self.inner.weakly_active_bound_vars().to_vec()
    }
}
