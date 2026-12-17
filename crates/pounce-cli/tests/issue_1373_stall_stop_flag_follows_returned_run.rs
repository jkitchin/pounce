//! gh#1373 review: the `stall_stop` flag and warning describe the run whose
//! point is returned.
//!
//! `IpoptAlgorithm::optimize` can replace a non-success exit with an earlier
//! iterate: a strict certificate that was refused and continued past (gh
//! #200), the best acceptable point, the decline floor. When the stall stop
//! ended the continued run and one of those hooks then handed back the
//! earlier point, the solve reported `Solve_Succeeded` with
//! `statistics.stall_stop = "window"` and a warning saying the run stopped
//! without meeting `acceptable_tol`. A caller that branches on the flag (the
//! reason it exists) would have read a converged solve as a stall.
//!
//! Fixture: Vanderbei's CUTE `palmer2` (`tests/data/palmer2_vanderbei.nl`,
//! 4 variables, 3 bounded below, written from `palmer2.mod` with Pyomo). At
//! this branch's head, with `stall_stop_iters=15` (the stop is opt-in), the stall stop fires at iteration 47 and the gh #200
//! hook returns the certified iterate, objective 3651.0895, the same as with
//! `stall_stop_iters=0`. The test asserts that premise from the log, so it
//! fails loudly, rather than passing vacuously, if the stop stops firing
//! here. The other branch, where the stop's own exit is returned and the
//! flag is set, is `pounce-algorithm`'s
//! `tests/issue_1373_noise_wolfe_gradient_count.rs`.

use std::path::PathBuf;
use std::process::Command;

fn fixture(name: &str) -> PathBuf {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push("tests");
    p.push("data");
    p.push(name);
    p
}

/// Runs the CLI on `name` with `opts`, returning stdout, stderr and the JSON
/// report's `statistics`.
fn solve(name: &str, opts: &[&str]) -> (String, String, serde_json::Value) {
    let json = std::env::temp_dir().join(format!(
        "pounce_issue_1373_{name}_{}.json",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&json);
    let out = Command::new(env!("CARGO_BIN_EXE_pounce"))
        .arg(fixture(name))
        .arg("--no-sol")
        .arg("--json-output")
        .arg(&json)
        .args(opts)
        .output()
        .expect("spawn pounce");
    let text = std::fs::read_to_string(&json).expect("read JSON report");
    let _ = std::fs::remove_file(&json);
    let report: serde_json::Value = serde_json::from_str(&text).expect("parse JSON report");
    (
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
        report["statistics"].clone(),
    )
}

/// The review's main finding, and why `stall_stop_iters` defaults to 0: on
/// Vanderbei's CUTE `palmer1` (4 variables, 3 bounded below, a clean
/// bound-constrained least-squares fit) a clean solve goes 15 iterations
/// with neither signal of progress moving at a scaled error of 2.0, then
/// converges. With the stop on at 15 it ended at iteration 30, objective
/// 11754.69949; by default it must reach main's and Ipopt's 11754.60255.
/// The `on` run keeps the premise visible: if it stops firing, this test no
/// longer shows why the default is off.
#[test]
fn the_stall_stop_is_off_by_default_and_palmer1_converges() {
    let (stdout, _, stats) = solve("palmer1_vanderbei.nl", &[]);
    assert!(stdout.contains("EXIT: Optimal Solution Found."), "{stdout}");
    let obj = stats["final_objective"].as_f64().expect("final_objective");
    assert!((obj - 11754.60255).abs() < 1e-3, "objective {obj}");
    assert!(stats.get("stall_stop").is_none(), "{}", stats["stall_stop"]);

    let (_, _, on) = solve("palmer1_vanderbei.nl", &["stall_stop_iters=15"]);
    assert_eq!(
        on["stall_stop"].as_str(),
        Some("window"),
        "the premise: at 15 the stop ends palmer1 early"
    );
}

#[test]
fn a_success_restored_after_a_stall_stop_is_not_flagged() {
    let (stdout, stderr, stats) = solve("palmer2_vanderbei.nl", &["stall_stop_iters=15"]);
    assert!(
        stderr.contains("stopping: neither the NLP error nor the objective"),
        "the premise: the stall stop fires on palmer2\n{stderr}"
    );
    assert!(
        stdout.contains("EXIT: Optimal Solution Found."),
        "the premise: an earlier certified iterate is returned\n{stdout}"
    );
    assert!(
        stats.get("stall_stop").is_none(),
        "a Solve_Succeeded run carries stall_stop = {}",
        stats["stall_stop"]
    );
    let warnings = stats["warnings"].as_array().expect("warnings");
    assert!(
        !warnings
            .iter()
            .any(|w| w.as_str().is_some_and(|w| w.starts_with("stall_stop:"))),
        "a Solve_Succeeded run carries the stall_stop warning: {warnings:?}"
    );
    let obj = stats["final_objective"].as_f64().expect("final_objective");
    assert!((obj - 3651.0895).abs() < 1e-3, "objective {obj}");
}
