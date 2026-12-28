//! gh#1429: the direct QP driver solves again, at `1e-8` and with and without
//! its regularization, when it stops on a point that is not optimal in the
//! caller's units. The retries must not turn a real failure into a success.
//!
//! On `feasible_x0_sentinel_bound` (coefficients from `1e-320` to `1e30`,
//! optimum 0) none of them reaches the optimum: the driver stopped at `0.838`,
//! which was refused. The same model in natural units solves, so what is held
//! here is the point: a success, at any tolerance, is at the optimum.
//!
//! The cases where the retry succeeds are in
//! `crates/pounce-convex/tests/issue1429_direct_driver_verdict.rs`.

use std::path::Path;
use std::process::Command;

#[test]
fn a_success_is_at_the_optimum_at_every_tolerance() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    for (tol, presolve) in [
        (1e-3, "yes"),
        (1e-4, "yes"),
        (1e-4, "no"),
        (1e-6, "yes"),
        (1e-8, "yes"),
        (1e-8, "no"),
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_pounce"))
            .arg(dir.join("feasible_x0_sentinel_bound.nl"))
            .args(["--no-sol", "solver_selection=qp-ipm", "qp_hsde=no"])
            .arg(format!("tol={tol}"))
            .arg(format!("qp_presolve={presolve}"))
            .output()
            .expect("spawn pounce");
        let text = String::from_utf8_lossy(&out.stdout);
        let name = format!("tol={tol}, qp_presolve={presolve}");
        assert!(out.status.success(), "{name}: {text}");
        assert!(text.contains("Optimal Solution Found"), "{name}: {text}");
        let obj: f64 = text
            .lines()
            .find(|l| l.starts_with("Objective."))
            .and_then(|l| l.split_whitespace().last())
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(|| panic!("{name}: no objective: {text}"));
        assert!(obj.abs() <= 10.0 * tol, "{name}: objective {obj:e}");
    }
}

/// The active-set engine solves it only after presolve, which must not stand
/// aside for the row of `1e-320` as it does for one that may be rounding.
#[test]
fn presolve_reads_the_row_below_every_unit() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let out = Command::new(env!("CARGO_BIN_EXE_pounce"))
        .arg(dir.join("feasible_x0_sentinel_bound.nl"))
        .args(["--no-sol", "solver_selection=qp-active-set"])
        .output()
        .expect("spawn pounce");
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{text}");
    assert!(text.contains("Optimal Solution Found"), "{text}");
}
