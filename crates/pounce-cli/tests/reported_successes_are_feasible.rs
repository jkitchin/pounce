//! A success is the solver's claim; this checks it with something else.
//!
//! The other tests assert status, objective or iteration count, and all three
//! come from the run being tested. `britgas` was `SolveSucceeded` with a
//! constraint violated by `1.4e-4` (objective `-0.095`, optimum `0`), because
//! the convergence test took the violation for rounding, and nothing in the
//! suite or the benchmark report would have said so. Here the point goes back
//! through `pounce verify`, which evaluates the model from the `.nl` and does
//! not see the solver's residuals.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use pounce_cli::solve_report::SolveReport;
use pounce_nlp::return_codes::ApplicationReturnStatus;

/// Larger models are left to `make -C benchmarks verify-successes`.
const MAX_BYTES: u64 = 60_000;

const LEGS: [&str; 3] = [
    "hessian_approximation=exact",
    "hessian_approximation=limited-memory",
    "mu_strategy=adaptive",
];

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("pounce_verified_{name}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create scratch directory");
    dir
}

/// The solve's report, `None` where it wrote none, and the `.sol` beside it.
fn solve(model: &Path, dir: &Path, option: &str) -> (Option<SolveReport>, PathBuf) {
    let stem = format!(
        "{}_{}",
        model.file_stem().unwrap().to_str().unwrap(),
        option.replace(['=', '-'], "_")
    );
    let (sol, json) = (
        dir.join(format!("{stem}.sol")),
        dir.join(format!("{stem}.json")),
    );
    Command::new(env!("CARGO_BIN_EXE_pounce"))
        .arg(model)
        .arg(&sol)
        .arg("--json-output")
        .arg(&json)
        .args([option, "max_iter=500", "max_wall_time=20"])
        .output()
        .expect("spawn pounce");
    let report = std::fs::read_to_string(&json)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok());
    (report, sol)
}

/// The largest violation of a row or bound at `sol`, and whether `verify` also
/// finds it large for the row's size.
fn violation(model: &Path, sol: &Path) -> Result<(f64, bool), String> {
    let receipt = sol.with_extension("receipt.json");
    let out = Command::new(env!("CARGO_BIN_EXE_pounce"))
        .arg("verify")
        .args([model, sol])
        .args(["--feas-tol", "1e-6", "--json-output"])
        .arg(&receipt)
        .output()
        .expect("spawn pounce verify");
    let text = std::fs::read_to_string(&receipt)
        .map_err(|_| String::from_utf8_lossy(&out.stderr).trim().to_string())?;
    let doc: serde_json::Value = serde_json::from_str(&text).expect("parse receipt");
    let get = |k: &str| doc["feasibility"][k].as_f64().unwrap_or(f64::INFINITY);
    Ok((
        get("max_constraint_violation").max(get("max_bound_violation")),
        !out.status.success(),
    ))
}

fn succeeded(r: &SolveReport) -> bool {
    r.solution.status == ApplicationReturnStatus::SolveSucceeded
}

#[test]
fn every_fixture_reported_solved_satisfies_its_constraints() {
    let dir = scratch("all");
    let mut models: Vec<PathBuf> = std::fs::read_dir(fixtures())
        .expect("list fixtures")
        .map(|e| e.expect("fixture").path())
        .filter(|p| p.extension().is_some_and(|e| e == "nl"))
        .filter(|p| p.metadata().is_ok_and(|m| m.len() <= MAX_BYTES))
        .collect();
    models.sort();
    let jobs: Vec<(&PathBuf, &str)> = models
        .iter()
        .flat_map(|m| LEGS.iter().map(move |l| (m, *l)))
        .collect();
    let (next, checked) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let problems = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                while let Some((model, leg)) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let (Some(report), sol) = solve(model, &dir, leg) else {
                        continue;
                    };
                    if !succeeded(&report) {
                        continue;
                    }
                    let name = model.file_name().unwrap().to_string_lossy();
                    match violation(model, &sol) {
                        Ok((v, large)) => {
                            checked.fetch_add(1, Ordering::Relaxed);
                            if large && v > 1e-4 {
                                problems
                                    .lock()
                                    .unwrap()
                                    .push(format!("{name} {leg}: violated by {v:e}"));
                            }
                        }
                        Err(e) => problems
                            .lock()
                            .unwrap()
                            .push(format!("{name} {leg}: not checked: {e}")),
                    }
                }
            });
        }
    });
    let problems = problems.into_inner().unwrap();
    let checked = checked.into_inner();
    std::fs::remove_dir_all(&dir).ok();
    assert!(
        problems.is_empty(),
        "of {checked} points checked:\n{}",
        problems.join("\n")
    );
    // An empty loop would pass too.
    assert!(checked > 200, "only {checked} successes were checked");
}

/// Its iterates reach `1e8` with constraint gradients of `1e6`; the start is
/// `O(1)`. A stop there is wrong whatever the violation: `-0.19` at `4e-5` is
/// no better an answer than `-0.095` at `1.4e-4`.
#[test]
fn britgas_does_not_stop_on_a_runaway_iterate() {
    let dir = scratch("britgas");
    let (report, _) = solve(&fixtures().join("britgas.nl"), &dir, "print_level=0");
    let report = report.expect("a report");
    std::fs::remove_dir_all(&dir).ok();
    if succeeded(&report) {
        let f = report.solution.objective;
        assert!(f.abs() < 1e-5, "optimum is 0, reported {f:e}");
    }
}
