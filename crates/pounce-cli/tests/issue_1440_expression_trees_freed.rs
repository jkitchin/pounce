//! gh#1440: a `.nl` solve frees the model's expression trees once they are
//! taped, unless FBBT, the one pass that reads them afterwards, will run.
//!
//! Both branches are checked from the CLI's own trace, on a nonlinear model
//! FBBT tightens. A wrong "free" is a panic inside presolve; a wrong "keep"
//! only costs memory, so nothing but the trace would show it.

use std::path::PathBuf;
use std::process::Command;

const FREED: &str = "freed the model's expression trees";
const FBBT_RAN: &str = "Presolve FBBT:";

fn solve(tag: &str, extra: &[&str]) -> String {
    let fixture =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/circle_parabola_t0p5.nl");
    let sol = std::env::temp_dir().join(format!("pounce_gh1440_{}_{tag}.sol", std::process::id()));
    let out = Command::new(env!("CARGO_BIN_EXE_pounce"))
        .arg(fixture)
        .arg("--sol-output")
        .arg(&sol)
        .args(["--no-options-file", "solver_selection=nlp"])
        .args(extra)
        .env("RUST_LOG", "pounce::nl=debug")
        .output()
        .expect("pounce runs");
    let _ = std::fs::remove_file(&sol);
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        text.contains("EXIT: Optimal Solution Found."),
        "{tag}: {text}"
    );
    text
}

#[test]
fn trees_are_freed_when_fbbt_will_not_run() {
    for (tag, extra) in [
        ("default", &[][..]),
        ("presolve", &["presolve=yes"][..]),
        // Dormant without the master switch, so nothing reads the trees.
        ("fbbt_dormant", &["presolve_fbbt=yes"][..]),
    ] {
        let out = solve(tag, extra);
        assert!(out.contains(FREED), "{tag}: {out}");
        assert!(!out.contains(FBBT_RAN), "{tag}: {out}");
    }
}

#[test]
fn trees_are_kept_for_fbbt() {
    let out = solve("fbbt", &["presolve=yes", "presolve_fbbt=yes"]);
    assert!(!out.contains(FREED), "{out}");
    assert!(out.contains(FBBT_RAN), "{out}");
}
