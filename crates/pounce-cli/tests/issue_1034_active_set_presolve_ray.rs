//! gh#1034: `solver_selection=qp-active-set` at the CLI's defaults ended
//! `Error_In_Step_Computation` (502) on an unbounded convex QP. Presolve is on
//! by default, and its substitution rounded an exactly singular `P`, so no ray
//! of the reduced problem passes the certificate. The breakdown is now settled
//! on the extracted model. The library tests are in `pounce-convex`
//! (`issue1034_redundant_rows.rs`); this one covers the CLI's own wiring.
//!
//! `data/issue1034_presolve_rounds_p.nl` is
//! `min ½(5x₀ − 6x₁ + 9x₂)² + 5x₀ − 4x₁ − 5x₂`, `−9x₀ − 7x₁ = 26`, `x₀ ≤ 3`,
//! `x₂ ≥ 5`, unbounded along `(−63, 81, 89)`.

use std::process::Command;

fn run(args: &[&str]) -> String {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/issue1034_presolve_rounds_p.nl"
    );
    let out = Command::new(env!("CARGO_BIN_EXE_pounce"))
        .arg(path)
        .args(["--no-sol", "--no-options-file"])
        .args(args)
        .output()
        .expect("run pounce");
    format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

const UNBOUNDED: &str = "EXIT: Iterates diverging; problem might be unbounded";
const RESOLVED: &str = "re-solved without presolve";

#[test]
fn active_set_default_presolve_reports_unbounded() {
    let text = run(&["solver_selection=qp-active-set"]);
    assert!(text.contains(UNBOUNDED), "{text}");
    assert!(text.contains(RESOLVED), "the log must say so: {text}");
}

#[test]
fn other_routes_agree_without_the_re_solve() {
    for args in [
        &["solver_selection=qp-active-set", "qp_presolve=no"][..],
        &["solver_selection=qp-ipm"],
        &[],
    ] {
        let text = run(args);
        assert!(text.contains(UNBOUNDED), "{args:?}: {text}");
        assert!(!text.contains(RESOLVED), "{args:?}: {text}");
    }
}
