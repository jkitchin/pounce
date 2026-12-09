//! Issue #1336 regression: `mu_min` must not block the strict certificate when
//! `tol <= 1e-11`.
//!
//! The strict termination test bounds the complementarity by `tol`, and on
//! the central path every product sits at about μ. With `mu_min` left at its
//! default `1e-11`, μ bottomed out at `1e-11` and the overall NLP error could
//! not drop below it, so at `tol=1e-12` the monotone strategy degraded to
//! `Solved_To_Acceptable_Level` and the adaptive one exited
//! `Search_Direction_Becomes_Too_Small`, both on an iterate at the optimum.
//! #266 had capped `mu_min` against `compl_inf_tol` but not against `tol`.
//! Upstream Ipopt certifies the same model Optimal at `tol=1e-12`.
//!
//! `issue_1336_tight_tol.nl` is the issue's two-variable reproducer, written
//! by hand:
//!
//! ```text
//! min  x^2 + (y-1)^2 + 10x   s.t.  exp(x) + y >= 2,  x, y >= 0
//! ```
//!
//! Optimum: x = 0, y = 1, f = 0 (the constraint is active, the bound on x is
//! active with multiplier 10).

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use pounce_cli::solve_report::SolveReport;

fn fixture() -> PathBuf {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push("tests/fixtures/issue_1336_tight_tol.nl");
    p
}

fn tmp_path(suffix: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "pounce_issue1336_{}_{}_{suffix}",
        std::process::id(),
        n
    ))
}

fn solve(opts: &[&str]) -> SolveReport {
    let json_path = tmp_path("report.json");
    let sol_path = tmp_path("out.sol");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_pounce"));
    cmd.arg(fixture())
        .arg(&sol_path)
        .arg("--json-output")
        .arg(&json_path)
        .args(opts);
    let _ = cmd.status().expect("spawn pounce");
    let text = std::fs::read_to_string(&json_path).expect("read json report");
    let _ = std::fs::remove_file(&json_path);
    let _ = std::fs::remove_file(&sol_path);
    serde_json::from_str(&text).expect("deserialize SolveReport")
}

/// `solve_result_num == 0` is the strict certificate; `1`
/// (`Solved_To_Acceptable_Level`) is exactly the degradation this issue is
/// about, so the wider solved band is not enough.
fn assert_certified(opts: &[&str]) {
    let report = solve(opts);
    let code = report.solution.solve_result_num;
    assert!(
        code == 0,
        "{opts:?}: no strict certificate (solve_result_num={code}, status={:?}); \
         mu_min must be capped at tol/(barrier_tol_factor+1) (issue #1336)",
        report.solution.status,
    );
    // Not tighter: the default `bound_relax_factor = 1e-8` relaxes `x >= 0`
    // to `x >= -1e-8`, and the linear `10x` term then reads `-1e-7`.
    assert!(
        report.solution.objective.abs() < 1e-6,
        "{opts:?}: objective {} is not the known optimum 0",
        report.solution.objective,
    );
}

/// Pre-fix: `Solved_To_Acceptable_Level` at tol=1e-12 (monotone, the default).
#[test]
fn monotone_certifies_at_tight_tol() {
    for tol in ["1e-11", "1e-12", "1e-13"] {
        assert_certified(&[&format!("tol={tol}")]);
    }
}

/// Pre-fix: `Search_Direction_Becomes_Too_Small` at tol=1e-12.
#[test]
fn adaptive_certifies_at_tight_tol() {
    for tol in ["1e-11", "1e-12", "1e-13"] {
        assert_certified(&[&format!("tol={tol}"), "mu_strategy=adaptive"]);
    }
}

/// The mechanism, not the symptom: the complementarity must descend below
/// the old `mu_min = 1e-11` floor, where it was pinned pre-fix (the issue
/// reports `1.000000015e-11`), to under `tol` itself.
#[test]
fn complementarity_descends_below_default_mu_min() {
    let report = solve(&["tol=1e-12"]);
    let compl = report.statistics.final_compl;
    assert!(
        compl <= 1e-12,
        "final complementarity = {compl:e}; at tol=1e-12 it must fall under \
         tol, not stop at the default mu_min=1e-11 (issue #1336)",
    );
}

/// The cap applies to the *default* `mu_min` only: an explicit value is
/// honoured as given, as upstream honours one. Forcing the old floor
/// reproduces the issue's degradation, which is what makes the explicit value
/// a usable opt-out (the gh#1183 fallback tests rely on it).
#[test]
fn explicit_mu_min_is_honoured() {
    let report = solve(&["tol=1e-12", "mu_min=1e-11"]);
    assert_ne!(
        report.solution.solve_result_num, 0,
        "an explicit mu_min=1e-11 at tol=1e-12 must keep its floor, so the \
         strict certificate stays out of reach (status={:?})",
        report.solution.status,
    );
}
