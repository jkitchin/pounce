//! gh#1324 review item 1: the feasibility gate of `gondzio_mcc`.
//!
//! The corrector runs only while the constraint violation is at most
//! `100μ` (`mcc::MAX_THETA_OVER_MU` in `pd_search_dir_calc.rs`), a pounce
//! addition to the published method. The issue's Van der Pol A/B
//! (`pounce-algorithm/tests/issue_1324_gondzio_mcc.rs`) corrects only inside
//! the gate, and the default fixture sweep never sets `gondzio_mcc=yes`, so
//! neither can see the gate's other branch. This test is that branch.
//!
//! `cresc4` under `mu_strategy=monotone` (exact Hessian): 69 iterations with
//! `gondzio_mcc=no`, 68 with `yes`. Without the gate the corrector accepts
//! corrections at `inf_pr ≈ 7e2` and the solve runs to the 3000-iteration
//! limit. The bound below (150) is loose enough for an honest
//! cross-platform trajectory difference and far below what removing or
//! loosening the gate produces.

use std::path::PathBuf;
use std::process::Command;

fn pounce_exe() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_pounce"))
}

fn fixture() -> PathBuf {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push("tests");
    p.push("fixtures");
    p.push("cresc4.nl");
    p
}

#[test]
fn cresc4_solves_with_gondzio_mcc_because_of_the_feasibility_gate() {
    let json = std::env::temp_dir().join(format!(
        "pounce_issue_1324_cresc4_{}.json",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&json);
    let out = Command::new(pounce_exe())
        .arg(fixture())
        .arg("--no-sol")
        .arg("--json-output")
        .arg(&json)
        .arg("mu_strategy=monotone")
        .arg("gondzio_mcc=yes")
        .output()
        .expect("spawn pounce");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let text = std::fs::read_to_string(&json).expect("read JSON report");
    let _ = std::fs::remove_file(&json);
    let report: serde_json::Value = serde_json::from_str(&text).expect("parse JSON report");

    let status = report["solution"]["status"].as_str().unwrap_or("?");
    let iters = report["statistics"]["iteration_count"]
        .as_i64()
        .unwrap_or(-1);
    let obj = report["solution"]["objective"].as_f64().unwrap_or(f64::NAN);
    assert_eq!(
        status, "SolveSucceeded",
        "cresc4 status {status}:\n{stdout}"
    );
    assert!(
        (0..=150).contains(&iters),
        "cresc4 under gondzio_mcc=yes took {iters} iterations (69 without the \
         corrector, 68 with the gate, the iteration limit without it)"
    );
    assert!(
        (obj - 0.8718975).abs() < 1e-5,
        "cresc4 objective {obj}, expected 0.8718975"
    );
    assert!(
        report["second_opinion"].is_null(),
        "cresc4 needed the second-opinion ladder: {}",
        report["second_opinion"]
    );
}
