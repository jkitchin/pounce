//! The compiled half of the `pounce_acopf` Python package: cases in and
//! solutions out, as dictionaries of arrays. `python/pounce_acopf/__init__.py`
//! is the public interface.

// What the PyO3 0.22 macros expand to; pounce-py does the same.
#![allow(unsafe_op_in_unsafe_fn, clippy::useless_conversion)]

use numpy::{IntoPyArray, PyArray2, PyReadonlyArray2};
use pounce_acopf::{Case, CaseError, Engine, Network, Options, Report};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn error(e: CaseError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// Rows as a rectangular array: cost rows may differ in length, and MATPOWER
/// itself fills them up with zeros.
fn array<'py>(py: Python<'py>, rows: &[Vec<f64>]) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let width = rows.iter().map(Vec::len).max().unwrap_or(0);
    let mut rows = rows.to_vec();
    rows.iter_mut().for_each(|r| r.resize(width, 0.0));
    Ok(PyArray2::from_vec2_bound(py, &rows)?)
}

fn rows(a: &PyReadonlyArray2<'_, f64>) -> Vec<Vec<f64>> {
    a.as_array().outer_iter().map(|r| r.to_vec()).collect()
}

/// Parse the text of a MATPOWER case into its tables.
#[pyfunction]
fn parse<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    let case = Case::from_matpower(text).map_err(error)?;
    let out = PyDict::new_bound(py);
    out.set_item("baseMVA", case.base_mva)?;
    out.set_item("bus", array(py, &case.bus)?)?;
    out.set_item("gen", array(py, &case.generator)?)?;
    out.set_item("branch", array(py, &case.branch)?)?;
    out.set_item("gencost", array(py, &case.gencost)?)?;
    if !case.dcline.is_empty() {
        out.set_item("dcline", array(py, &case.dcline)?)?;
    }
    Ok(out)
}

fn label(engine: Engine) -> &'static str {
    match engine {
        Engine::Specialized => "specialized",
        Engine::Pounce => "pounce",
    }
}

/// Values of the in-service rows placed in a column as long as the table.
fn column(len: usize, rest: f64, at: impl Iterator<Item = (usize, f64)>) -> Vec<f64> {
    let mut out = vec![rest; len];
    for (row, v) in at {
        out[row] = v;
    }
    out
}

/// Solve the case given as tables. The interpreter lock is released meanwhile.
#[pyfunction]
#[pyo3(signature = (base_mva, bus, generator, branch, gencost, dcline, engines, primal_tol, dual_tol))]
#[allow(clippy::too_many_arguments)]
fn solve<'py>(
    py: Python<'py>,
    base_mva: f64,
    bus: PyReadonlyArray2<'py, f64>,
    generator: PyReadonlyArray2<'py, f64>,
    branch: PyReadonlyArray2<'py, f64>,
    gencost: PyReadonlyArray2<'py, f64>,
    dcline: PyReadonlyArray2<'py, f64>,
    engines: Vec<String>,
    primal_tol: f64,
    dual_tol: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let case = Case {
        base_mva,
        bus: rows(&bus),
        generator: rows(&generator),
        branch: rows(&branch),
        gencost: rows(&gencost),
        dcline: rows(&dcline),
    };
    let mut options = Options::default();
    options.engines = engines
        .iter()
        .map(|e| match e.as_str() {
            "specialized" => Ok(Engine::Specialized),
            "pounce" => Ok(Engine::Pounce),
            _ => Err(PyValueError::new_err(format!("unknown engine {e:?}"))),
        })
        .collect::<PyResult<_>>()?;
    options.primal_tol = primal_tol;
    options.dual_tol = dual_tol;
    let (net, report) = py
        .allow_threads(|| {
            let net = Network::from_case("", &case)?;
            let report = pounce_acopf::solve(&net, &options)?;
            Ok((net, report))
        })
        .map_err(error)?;
    solution(py, &case, &net, &report)
}

/// The solution in the case's units, one entry per row of its tables. What the
/// network left out has zero power and no voltage; without a solution
/// everything is NaN.
fn solution<'py>(
    py: Python<'py>,
    case: &Case,
    net: &Network,
    report: &Report,
) -> PyResult<Bound<'py, PyDict>> {
    let (x, base, solved) = (&report.point, net.base_mva, report.solved);
    let out = PyDict::new_bound(py);
    out.set_item("solved", solved)?;
    out.set_item("engine", report.engine.map(label))?;
    out.set_item("cost", report.cost)?;
    out.set_item("seconds", report.seconds)?;
    let off = if solved { 0.0 } else { f64::NAN };
    let flows = if solved {
        net.branch_flows(x)
    } else {
        Vec::new()
    };

    let per_bus = |name: &str, v: &[f64], unit: f64| {
        let at = net.buses.iter().zip(v).map(|(b, v)| (b.row, v * unit));
        let c = column(case.bus.len(), f64::NAN, at);
        out.set_item(name, c.into_pyarray_bound(py))
    };
    per_bus("vm", &x.vm, 1.0)?;
    per_bus("va", &x.va, 180.0 / std::f64::consts::PI)?;
    per_bus("price_p", &x.lambda_p, 1.0 / base)?;
    per_bus("price_q", &x.lambda_q, 1.0 / base)?;

    let per_generator = |name: &str, v: &[f64]| {
        let at = net.generators.iter().zip(v).map(|(g, v)| (g.row, v * base));
        let c = column(case.generator.len(), off, at);
        out.set_item(name, c.into_pyarray_bound(py))
    };
    per_generator("pg", &x.pg)?;
    per_generator("qg", &x.qg)?;

    for (k, name) in ["pf", "qf", "pt", "qt"].into_iter().enumerate() {
        let at = net
            .branches
            .iter()
            .zip(&flows)
            .map(|(b, f)| (b.row, f[k] * base));
        let c = column(case.branch.len(), off, at);
        out.set_item(name, c.into_pyarray_bound(py))?;
    }
    for (end, name) in ["price_sf", "price_st"].into_iter().enumerate() {
        // From the multiplier of the squared limit to that of the limit.
        let at = (net.branches.iter().zip(&flows).zip(&x.mu_s)).map(|((b, f), mu)| {
            let s = f[2 * end].hypot(f[2 * end + 1]);
            (b.row, 2.0 * s * mu[end] / base)
        });
        let c = column(case.branch.len(), off, at);
        out.set_item(name, c.into_pyarray_bound(py))?;
    }

    let attempts = report
        .attempts
        .iter()
        .map(|a| {
            let d = PyDict::new_bound(py);
            d.set_item("engine", label(a.engine))?;
            d.set_item("outcome", &a.outcome)?;
            d.set_item("iterations", a.iterations)?;
            d.set_item("seconds", a.seconds)?;
            d.set_item("primal", a.residuals.map(|r| r.primal))?;
            d.set_item("dual", a.residuals.map(|r| r.dual))?;
            Ok(d)
        })
        .collect::<PyResult<Vec<_>>>()?;
    out.set_item("attempts", attempts)?;
    Ok(out)
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(parse, m)?)?;
    m.add_function(wrap_pyfunction!(solve, m)?)
}
