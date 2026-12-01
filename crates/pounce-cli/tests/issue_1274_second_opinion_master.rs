//! gh#1274: `second_opinion=off` and `second_opinion_budget_factor` through
//! the CLI, read back from the JSON report.
//!
//! The Waechter-Biegler textbook example ends `Infeasible_Problem_Detected`
//! from its standard start and opens the ladder (gh#1176's fixture). Three
//! branches: the default run ladders, `off` ships the base verdict with no
//! `second_opinion` block, and a zero budget skips every rung and says so in
//! the report -- the block is written although no rung ran.

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use pounce_cli::solve_report::SolveReport;

fn fixture(name: &str) -> PathBuf {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push("tests");
    p.push("fixtures");
    p.push(name);
    p
}

fn tmp_path(suffix: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut p = std::env::temp_dir();
    p.push(format!(
        "pounce_issue1274_{}_{}_{suffix}",
        std::process::id(),
        n
    ));
    p
}

/// Solve the Waechter-Biegler example with `extra` options; return the JSON
/// report and stderr.
fn solve(extra: &[&str]) -> (SolveReport, String) {
    let json_path = tmp_path("report.json");
    let sol_path = tmp_path("out.sol");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_pounce"));
    cmd.arg(fixture("issue981_wachter_biegler.nl"))
        .arg(&sol_path)
        .arg("--json-output")
        .arg(&json_path)
        .arg("max_wall_time=300");
    for o in extra {
        cmd.arg(o);
    }
    let out = cmd.output().expect("spawn pounce");
    let text = std::fs::read_to_string(&json_path).expect("read json report");
    let _ = std::fs::remove_file(&json_path);
    let _ = std::fs::remove_file(&sol_path);
    (
        serde_json::from_str(&text).expect("deserialize SolveReport"),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn by_default_the_ladder_runs() {
    let (r, _) = solve(&[]);
    let so = r.second_opinion.expect("the default run ladders");
    assert_eq!(so.base_status, "Infeasible_Problem_Detected");
    assert!(so.tried.len() >= 2, "{:?}", so.tried);
}

#[test]
fn second_opinion_off_ships_the_base_verdict() {
    let (r, err) = solve(&["second_opinion=off"]);
    assert!(r.second_opinion.is_none(), "{:?}", r.second_opinion);
    assert_eq!(r.solution.status_upstream, "Infeasible_Problem_Detected");
    assert!(!err.contains("second opinion"), "{err}");
}

#[test]
fn a_zero_budget_reports_every_rung_it_skipped() {
    let (default, _) = solve(&[]);
    let default = default.second_opinion.unwrap();
    let (r, err) = solve(&["second_opinion_budget_factor=0"]);
    let so = r
        .second_opinion
        .expect("a skipped ladder is still reported");
    assert!(so.tried.is_empty(), "{:?}", so.tried);
    // The default run may stop at a promotion; the bounded one skips at
    // least every rung the default ran.
    for rung in &default.tried {
        assert!(so.skipped_for_budget.contains(rung), "{rung}: {so:?}");
    }
    assert_eq!(so.budget_iterations, Some(0));
    assert_eq!(r.solution.status_upstream, "Infeasible_Problem_Detected");
    assert!(err.contains("second-opinion budget is spent"), "{err}");
}
