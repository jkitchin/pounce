//! gh#1429: the direct QP driver solves again, at `1e-8` and with and without
//! its regularization, when it stops on a point that is not optimal in the
//! caller's units. The retries must not turn a real failure into a success:
//! on `feasible_x0_sentinel_bound` (coefficients from `1e-320` to `1e30`,
//! optimum 0) none of them reaches the optimum, and the point stays refused.
//!
//! The cases where the retry succeeds are in
//! `crates/pounce-convex/tests/issue1429_direct_driver_verdict.rs`.

use std::path::Path;
use std::process::Command;

#[test]
fn a_false_optimum_stays_refused_at_a_loose_tolerance() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let sol = std::env::temp_dir().join(format!("pounce-1429-{}.sol", std::process::id()));
    let out = Command::new(env!("CARGO_BIN_EXE_pounce"))
        .arg(dir.join("feasible_x0_sentinel_bound.nl"))
        .arg(&sol)
        .args(["solver_selection=qp-ipm", "qp_hsde=no", "tol=1e-4"])
        .output()
        .expect("spawn pounce");
    let _ = std::fs::remove_file(&sol);
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(!out.status.success(), "reported success:\n{text}");
    assert!(!text.contains("Optimal Solution Found"), "{text}");
}
