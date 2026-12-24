//! gh#1442: `expect_infeasible_problem` was accepted and acted on by nothing,
//! and its two thresholds were refused. Each test here runs a model that
//! takes one branch of the heuristic, and reads which one from the trace the
//! line search writes when it takes it. The unit tests in
//! `pounce_algorithm::line_search::backtracking` pin the counting itself.

use std::path::PathBuf;
use std::process::Command;

/// Run `fixture` with `args`, returning stdout and stderr together.
fn run(fixture: &str, args: &[&str]) -> String {
    let nl = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(format!("{fixture}.nl"));
    let out = Command::new(env!("CARGO_BIN_EXE_pounce"))
        .arg(nl)
        .arg("--no-sol")
        .args(args)
        .env("POUNCE_DBG_RESTO_KAPPA", "1")
        .env(
            "RUST_LOG",
            "pounce::linesearch=debug,pounce::restoration=debug",
        )
        .env("NO_COLOR", "1")
        .output()
        .expect("spawn pounce");
    format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

const SHORTENED: &str = "expect_infeasible_problem: successive shortened steps";
const YTOL: &str = "expect_infeasible_problem: multipliers above ytol";
const CTOL: &str = "expect_infeasible_problem: violation below ctol";
const INFEASIBLE: &str = "Converged to a point of local infeasibility";

#[test]
fn off_by_default() {
    let log = run("issue_508_infeasible_gap_1em2", &[]);
    assert!(log.contains(INFEASIBLE), "{log}");
    assert!(!log.contains("expect_infeasible_problem:"), "{log}");
}

#[test]
fn large_multipliers_enter_restoration() {
    let log = run(
        "issue_508_infeasible_gap_1em2",
        &["expect_infeasible_problem=yes"],
    );
    assert!(log.contains(YTOL), "{log}");
    assert!(log.contains(INFEASIBLE), "{log}");
}

/// With the multiplier test out of the way, the same model reaches the count
/// of backtracked steps.
#[test]
fn successive_shortened_steps_enter_restoration() {
    let log = run(
        "issue_508_infeasible_gap_1em2",
        &[
            "expect_infeasible_problem=yes",
            "expect_infeasible_problem_ytol=1e300",
        ],
    );
    assert!(log.contains(SHORTENED), "{log}");
    assert!(!log.contains(YTOL), "{log}");
    assert!(log.contains(INFEASIBLE), "{log}");
}

/// A feasible model reaches `ctol`, and the heuristics stand down.
#[test]
fn a_feasible_model_switches_the_heuristics_off() {
    let log = run(
        "issue1295_circle_inactive_bilinear",
        &["expect_infeasible_problem=yes"],
    );
    assert_eq!(log.matches(CTOL).count(), 1, "{log}");
    assert!(!log.contains(SHORTENED) && !log.contains(YTOL), "{log}");
    assert!(log.contains("Optimal Solution Found"), "{log}");
}

/// The first restoration runs with the larger required reduction, later ones
/// with the usual one, and a value the user set wins over both.
#[test]
fn the_first_restoration_asks_for_a_larger_reduction() {
    let on = run("pooling_rt2stp", &["expect_infeasible_problem=yes"]);
    let first = on.find("kappa_resto=1.000e-3").expect("tight kappa");
    let later = on.find("kappa_resto=9.000e-1").expect("default kappa");
    assert!(first < later, "{on}");

    let set = run(
        "pooling_rt2stp",
        &[
            "expect_infeasible_problem=yes",
            "required_infeasibility_reduction=0.5",
        ],
    );
    assert!(set.contains("kappa_resto=5.000e-1"), "{set}");
    assert!(!set.contains("kappa_resto=1.000e-3"), "{set}");
}
