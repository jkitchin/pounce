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
//!
//! gh#1332 added `gondzio_mcc_feasibility_gate=no`, which removes the gate.
//! `gate_off_option_removes_the_gate` is that option's branch: under the
//! L-BFGS Hessian the gated run on `cresc4` takes 101 iterations and needs
//! the second-opinion ladder, the ungated one 54 and does not. The option
//! must change the solve; if it is not read, both runs are identical.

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

struct Run {
    status: String,
    iters: i64,
    obj: f64,
    second_opinion: bool,
    stdout: String,
}

fn run_cresc4(tag: &str, opts: &[&str]) -> Run {
    let json = std::env::temp_dir().join(format!(
        "pounce_issue_1324_cresc4_{tag}_{}.json",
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
        .args(opts)
        .output()
        .expect("spawn pounce");
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let text = std::fs::read_to_string(&json).expect("read JSON report");
    let _ = std::fs::remove_file(&json);
    let report: serde_json::Value = serde_json::from_str(&text).expect("parse JSON report");
    Run {
        status: report["solution"]["status"]
            .as_str()
            .unwrap_or("?")
            .to_string(),
        iters: report["statistics"]["iteration_count"]
            .as_i64()
            .unwrap_or(-1),
        obj: report["solution"]["objective"].as_f64().unwrap_or(f64::NAN),
        second_opinion: !report["second_opinion"].is_null(),
        stdout,
    }
}

#[test]
fn cresc4_solves_with_gondzio_mcc_because_of_the_feasibility_gate() {
    let r = run_cresc4("exact", &[]);
    assert_eq!(
        r.status, "SolveSucceeded",
        "cresc4 status {}:\n{}",
        r.status, r.stdout
    );
    assert!(
        (0..=150).contains(&r.iters),
        "cresc4 under gondzio_mcc=yes took {} iterations (69 without the \
         corrector, 68 with the gate, the iteration limit without it)",
        r.iters
    );
    assert!(
        (r.obj - 0.8718975).abs() < 1e-5,
        "cresc4 objective {}, expected 0.8718975",
        r.obj
    );
    assert!(!r.second_opinion, "cresc4 needed the second-opinion ladder");
}

#[test]
fn gate_off_option_removes_the_gate() {
    let lbfgs = "hessian_approximation=limited-memory";
    let gated = run_cresc4("lbfgs_gated", &[lbfgs]);
    let ungated = run_cresc4("lbfgs_ungated", &[lbfgs, "gondzio_mcc_feasibility_gate=no"]);
    for r in [&gated, &ungated] {
        assert_eq!(
            r.status, "SolveSucceeded",
            "cresc4 (L-BFGS) status {}:\n{}",
            r.status, r.stdout
        );
        assert!(
            (r.obj - 0.8718975).abs() < 1e-5,
            "cresc4 objective {}, expected 0.8718975",
            r.obj
        );
    }
    // Measured: gated 101 iterations with the ladder, ungated 54 without.
    assert!(
        gated.iters != ungated.iters || gated.second_opinion != ungated.second_opinion,
        "gondzio_mcc_feasibility_gate=no did not change the cresc4 (L-BFGS) \
         solve ({} iterations both ways): the option is not reaching the gate",
        gated.iters
    );
    assert!(
        !ungated.second_opinion,
        "ungated cresc4 (L-BFGS) needed the second-opinion ladder ({} iterations)",
        ungated.iters
    );
}
