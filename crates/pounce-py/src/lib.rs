//! PyO3 bindings for POUNCE.
//!
//! Exposes:
//!
//! * [`PyProblem`] — cyipopt-compatible `Problem` class wrapping
//!   [`pounce_algorithm::IpoptApplication`].
//! * `solve(...)` standalone function and `_options_keys()` for
//!   introspection from the Python facade.
//!
//! The Rust → Python callback bridge lives in [`tnlp_bridge`], which
//! implements [`pounce_nlp::TNLP`] in terms of held `Py<PyAny>` callables.

#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used))]
// PyO3 0.22's `#[pyclass]` / `#[pymethods]` macros expand to code that
// trips `unsafe_op_in_unsafe_fn` (and a handful of `clippy::needless_*`
// lints) — the workspace lint level otherwise treats these as warnings.
// Suppress them here so a clean `cargo check -p pounce-py` is achievable.
#![allow(unsafe_op_in_unsafe_fn)]
// Same family: `#[pymethods]` wraps every `PyResult`-returning function's
// error in `.into()`, which is a no-op when the error is already `PyErr`.
// The lint fires once per such function and points at the return type,
// where there is nothing to remove — the conversion is in generated code.
// Suppressed crate-wide rather than per-function so the count does not
// creep with each new binding.
#![allow(clippy::useless_conversion)]

use pyo3::prelude::*;

mod dense_lu;
mod minima;
mod nl_expr;
mod nl_problem;
mod nlp_batch;
mod problem;
mod qp;
// Targets corosensei supports; see the matching dependency in Cargo.toml.
#[cfg(any(
    all(any(target_arch = "x86_64", target_arch = "x86"), any(unix, windows)),
    all(target_arch = "aarch64", unix),
    all(target_arch = "arm", unix, not(target_vendor = "apple")),
    all(any(target_arch = "riscv64", target_arch = "riscv32"), unix),
    all(target_arch = "loongarch64", unix)
))]
mod resumable;
mod sens_port;
mod solver;
mod sos;
mod sparse_lu;
mod tnlp_bridge;
mod warm_start;

pub use nl_expr::{PyNlExpr, PyNlProblemBuilder, build_nl_problem};
pub use nl_problem::{PyNlProblem, parse_nl_text, read_nl};
pub use problem::PyProblem;
pub use qp::{PyQpFactorization, PyQpProblem, PyQpSensitivity};
pub use solver::PySolver;
pub use sparse_lu::PySparseLu;

/// Which trajectory of the running solve this is (gh#1291): ``0`` during the
/// first, one more for each re-solve POUNCE starts after it within the same
/// ``solve`` call. Call it from any callback; a change between two calls is a
/// new trajectory, whose iterates owe nothing to the previous one's.
/// ``0`` outside a solve; a solve started from inside another solve's
/// callback counts from ``0`` and leaves the outer solve's index as it was.
/// ``second_opinion="single-trajectory"`` turns every such re-solve off on
/// the plain NLP path.
#[pyfunction]
fn current_trajectory() -> i64 {
    pounce_nlp::trajectory::current() as i64
}

/// Print the pounce logo and copyright banner to stdout, matching the CLI's
/// header, so the Python in-process tee opens with the same banner (#206).
/// The engine emits the rest of the log (problem statistics, iteration table,
/// end-of-run summary) itself at `print_level >= 1`; this covers only the
/// up-front banner, which the CLI prints before the problem is read.
#[pyfunction]
fn print_banner() {
    // Derive the backend tag the same way the CLI's banner does
    // (main.rs `backend_tag`) so the two frontends never disagree. The
    // registered `linear_solver` default is "feral", which is this
    // wheel's actual backend, so the resolved value is the whole story --
    // no "was it explicitly set?" flag needed, unlike under upstream's
    // "ma57" default.
    let (solver, _) = pounce_algorithm::application::IpoptApplication::new()
        .options()
        .get_string_value("linear_solver", "")
        .unwrap_or_else(|_| ("feral".to_string(), false));
    let tag = if solver.eq_ignore_ascii_case("ma57") {
        "MA57 (HSL)"
    } else {
        "FERAL"
    };
    pounce_solve_report::console::print_logo();
    pounce_solve_report::console::print_banner(tag);
}

/// Python module entry point. The crate name (`_pounce`) and the
/// `#[pymodule]` function name must agree; maturin uses the lib name
/// from Cargo.toml to find this symbol.
#[pymodule]
fn _pounce(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Install the tracing subscriber on import so Python consumers get
    // logging and the iteration collector (pounce#71). Idempotent, so
    // re-imports / sub-interpreters are safe.
    pounce_observability::init_subscriber();
    m.add_class::<PyProblem>()?;
    m.add_class::<PySolver>()?;
    #[cfg(any(
        all(any(target_arch = "x86_64", target_arch = "x86"), any(unix, windows)),
        all(target_arch = "aarch64", unix),
        all(target_arch = "arm", unix, not(target_vendor = "apple")),
        all(any(target_arch = "riscv64", target_arch = "riscv32"), unix),
        all(target_arch = "loongarch64", unix)
    ))]
    {
        m.add_class::<resumable::PyResumableSolver>()?;
        m.add_class::<resumable::PyEvalRequest>()?;
    }
    m.add_class::<PyNlProblem>()?;
    m.add_class::<PyNlExpr>()?;
    m.add_class::<sparse_lu::PySparseLu>()?;
    m.add_class::<dense_lu::PyDenseLu>()?;
    m.add_function(wrap_pyfunction!(read_nl, m)?)?;
    m.add_function(wrap_pyfunction!(current_trajectory, m)?)?;
    m.add_function(wrap_pyfunction!(sens_port::_sens_covariance, m)?)?;
    m.add_function(wrap_pyfunction!(sens_port::_sens_information, m)?)?;
    m.add_function(wrap_pyfunction!(sens_port::_sym_eigen, m)?)?;
    m.add_function(wrap_pyfunction!(sens_port::_correlation, m)?)?;
    m.add_function(wrap_pyfunction!(sens_port::_sens_solution, m)?)?;
    m.add_function(wrap_pyfunction!(sens_port::_sens_solution_report, m)?)?;
    m.add_function(wrap_pyfunction!(sens_port::_sens_active_set_changes, m)?)?;
    m.add_function(wrap_pyfunction!(sens_port::_sens_multiplier_row, m)?)?;
    m.add_function(wrap_pyfunction!(sens_port::_sens_total_derivative, m)?)?;
    m.add_function(wrap_pyfunction!(sens_port::_classify_ratio, m)?)?;
    m.add_function(wrap_pyfunction!(sens_port::_indefinite, m)?)?;
    m.add_function(wrap_pyfunction!(sens_port::_rank_deficient, m)?)?;
    m.add_function(wrap_pyfunction!(sens_port::_pin_eigenvector_signs, m)?)?;
    m.add_function(wrap_pyfunction!(sens_port::_ratio_test, m)?)?;
    // In-memory model construction (#469): `.nl` text without a temp
    // file, and an expression builder that bypasses `.nl` entirely.
    m.add_function(wrap_pyfunction!(parse_nl_text, m)?)?;
    m.add_function(wrap_pyfunction!(build_nl_problem, m)?)?;
    m.add_class::<PyNlProblemBuilder>()?;
    // Banner for the Python in-process tee (#206); the engine emits the rest
    // of the log (stats / iteration table / summary) itself at print_level>=1.
    m.add_function(wrap_pyfunction!(print_banner, m)?)?;
    // Batched NLP solving (pounce#126): native `.nl` path (phase 1)
    // and callback-Problem path (phase 2).
    m.add_function(wrap_pyfunction!(nlp_batch::solve_nlp_batch, m)?)?;
    m.add_function(wrap_pyfunction!(nlp_batch::solve_problem_batch, m)?)?;
    m.add_function(wrap_pyfunction!(warm_start::classify_working_set, m)?)?;
    // The multistart / find-minima search on a Python `Problem` (gh#966),
    // the same code `pounce --minima` runs.
    m.add_function(wrap_pyfunction!(minima::find_minima, m)?)?;
    // Convex LP/QP solver (pounce-convex) bindings.
    m.add_class::<PyQpProblem>()?;
    m.add_class::<PyQpFactorization>()?;
    m.add_class::<PyQpSensitivity>()?;
    m.add_function(wrap_pyfunction!(qp::solve_qp, m)?)?;
    m.add_function(wrap_pyfunction!(qp::solve_socp, m)?)?;
    m.add_function(wrap_pyfunction!(qp::solve_qp_batch, m)?)?;
    m.add_function(wrap_pyfunction!(qp::solve_qp_multi_rhs, m)?)?;
    // SOS polynomial global optimizer (pounce-convex::sos).
    m.add_function(wrap_pyfunction!(sos::sos_minimize, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    // Single source of truth for the differentiable-solve active-set
    // tolerance (the `DiffHandoff` contract). The JAX / torch frontends
    // import this instead of each hardcoding `1e-6`, so the producer's
    // `info["active_tol"]` and every consumer's threshold can never drift.
    m.add("DEFAULT_ACTIVE_TOL", pounce_sensitivity::DEFAULT_ACTIVE_TOL)?;
    // Solve-report analysis for the MCP server in `pounce.studio` (the
    // `[mcp]` extra). Reached as the attribute `pounce._pounce.studio`; a
    // PyO3 submodule is not registered in `sys.modules`, so it is not
    // importable as `pounce._pounce.studio` by `import` statement.
    let studio = PyModule::new_bound(m.py(), "studio")?;
    pounce_studio_pyo3::register(&studio)?;
    m.add_submodule(&studio)?;
    Ok(())
}
