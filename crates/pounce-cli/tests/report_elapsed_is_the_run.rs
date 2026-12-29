//! `fair_metadata.elapsed_seconds` in the JSON report is the wall time of the
//! run, on every kind of run the CLI makes.
//!
//! It was a clock started when the report was built, after the solve, so it
//! read about a microsecond whatever the solve took: `1.7e-5` on a declared-pair
//! model that took 28.8 s. `statistics.total_wallclock_time_secs` is not a
//! substitute, since on a run of several solves it times the reported one.
//!
//! One case per source of the number (`ReportBuilder::elapsed_seconds`), each
//! bounded below by the parts the report itself lists and above by the
//! process's wall time. The rule's arithmetic is pinned in the unit test
//! `elapsed_seconds_is_the_whole_run` of `pounce-solve-report`.

use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use pounce_cli::solve_report::SolveReport;

/// Solve `file` (under `tests/`) and return its report, with `elapsed_seconds`
/// already checked against the reported solve's time and the process's.
fn run(file: &str, args: &[&str]) -> SolveReport {
    let tests = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    // One file per call: the tests run in parallel, and two of them solve the
    // same fixture. Named after it, one's clean-up deleted the other's report.
    static CALL: AtomicUsize = AtomicUsize::new(0);
    let call = CALL.fetch_add(1, Ordering::Relaxed);
    let json =
        std::env::temp_dir().join(format!("pounce_elapsed_{}_{call}.json", std::process::id()));
    let t0 = Instant::now();
    let out = Command::new(env!("CARGO_BIN_EXE_pounce"))
        .arg(tests.join(file))
        .args(args)
        .args(["--no-sol", "--json-output"])
        .arg(&json)
        .output()
        .expect("spawn pounce");
    let process = t0.elapsed().as_secs_f64();
    let text = std::fs::read_to_string(&json)
        .unwrap_or_else(|e| panic!("{file}: no report ({e}); {out:?}"));
    let _ = std::fs::remove_file(&json);
    let report: SolveReport = serde_json::from_str(&text).expect("deserialize");
    let elapsed = report.fair_metadata.elapsed_seconds;
    let reported = report.statistics.total_wallclock_time_secs;
    assert!(
        elapsed >= reported && elapsed <= process,
        "{file}: elapsed_seconds {elapsed} is outside [{reported}, {process}], the reported \
         solve's time and the process's"
    );
    report
}

#[test]
fn a_single_nlp_solve() {
    let r = run("fixtures/parametric.nl", &["solver_selection=nlp"]);
    assert_eq!(r.solution.engine, "nlp");
    assert!(r.statistics.total_wallclock_time_secs > 0.0);
}

#[test]
fn a_convex_solve() {
    let r = run("fixtures/lp_afiro.nl", &[]);
    assert_eq!(r.solution.engine, "cvx-qp");
    assert!(r.statistics.total_wallclock_time_secs > 0.0);
}

#[test]
fn a_second_opinion_ladder() {
    let r = run("fixtures/degenerate_start_hs008.nl", &[]);
    let ladder = r
        .second_opinion
        .expect("precondition: the ladder ran")
        .total_wallclock_secs
        .expect("the ladder timed itself");
    let elapsed = r.fair_metadata.elapsed_seconds;
    assert!(elapsed >= ladder, "{elapsed} omits part of {ladder}");
}

#[test]
fn an_nlp_answer_that_beat_a_convex_one() {
    let r = run("fixtures/issue880_sigma_uncertified.nl", &["mu_min=1e-11"]);
    let fb = r.convex_fallback.expect("precondition: the fallback ran");
    assert_eq!(fb.winner, "nlp", "precondition: {fb:?}");
    let elapsed = r.fair_metadata.elapsed_seconds;
    assert!(fb.convex_wallclock_time_secs > 0.0, "precondition: {fb:?}");
    assert!(
        elapsed > fb.convex_wallclock_time_secs,
        "{elapsed} omits the convex attempt; {fb:?}"
    );
}

#[test]
fn a_model_with_declared_complementarity_pairs() {
    let r = run("fixtures_mpcc/ex9_1_8.nl", &[]);
    let cc = r.complementarity.expect("precondition: the driver ran");
    let solves: f64 = cc.solves.iter().filter_map(|s| s.seconds).sum();
    assert!(cc.solves.len() > 1, "precondition: {:?}", cc.solves);
    assert!(
        solves > r.statistics.total_wallclock_time_secs,
        "precondition: the reported solve is one of several"
    );
    let elapsed = r.fair_metadata.elapsed_seconds;
    assert!(
        elapsed >= solves,
        "{elapsed} omits part of the lowered solves' {solves}"
    );
}

#[test]
fn a_minima_search() {
    // The search ingests no statistics, so nothing else in the report times
    // it. Ten interior-point solves take far longer than building a report.
    let r = run(
        "fixtures/parametric.nl",
        &["--minima", "multistart", "--max-solves", "10"],
    );
    let elapsed = r.fair_metadata.elapsed_seconds;
    assert!(elapsed > 1e-4, "{elapsed}");
}
