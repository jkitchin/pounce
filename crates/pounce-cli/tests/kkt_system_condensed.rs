//! `kkt_system=condensed` end to end: the option reaches the solver, the
//! answer is the augmented one, and the report says which path ran.
//!
//! The unit tests in `condensed_aug_system_solver.rs` cover each fallback on a
//! hand-built matrix. Here the counters matter for the same reason: a run that
//! quietly fell back would pass every assertion on the answer.

use std::path::PathBuf;
use std::process::Command;

fn solve(tag: &str, model: &str, opts: &[&str]) -> serde_json::Value {
    let dir = std::env::temp_dir().join(format!("pounce_condensed_{tag}"));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let json = dir.join("report.json");
    let _ = std::fs::remove_file(&json);
    Command::new(env!("CARGO_BIN_EXE_pounce"))
        .arg(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures")
                .join(model),
        )
        .arg(dir.join("out.sol"))
        .arg("--json-output")
        .arg(&json)
        .arg("solver_selection=nlp")
        .args(opts)
        .output()
        .expect("spawn pounce");
    let text = std::fs::read_to_string(&json).expect("report written");
    serde_json::from_str(&text).expect("report parses")
}

#[test]
fn condensed_reaches_the_augmented_answer() {
    let aug = solve("aug", "hs71_obj1e8.nl", &[]);
    let cond = solve("cond", "hs71_obj1e8.nl", &["kkt_system=condensed"]);
    assert!(aug["linear_solver"].get("condensed").is_none());

    let c = &cond["linear_solver"]["condensed"];
    assert!(c["n_factors"].as_u64().expect("condensed ran") > 0, "{c}");
    assert_eq!(c["n_fallbacks"], 0);
    assert!(c["dim"].as_u64() < c["full_dim"].as_u64());

    assert_eq!(aug["solution"]["status"], cond["solution"]["status"]);
    let obj = |r: &serde_json::Value| r["solution"]["objective"].as_f64().unwrap();
    assert!((obj(&aug) - obj(&cond)).abs() <= 1e-7 * obj(&aug).abs());
    // The inertia reported is the augmented system's, not the condensed one's.
    assert_eq!(
        aug["linear_solver"]["last_inertia"],
        cond["linear_solver"]["last_inertia"]
    );
}

#[test]
fn restoration_condenses_too() {
    let r = solve(
        "resto",
        "square_flowsheet_resto.nl",
        &["kkt_system=condensed"],
    );
    let c = &r["linear_solver"]["restoration"]["condensed"];
    assert!(c["n_factors"].as_u64().expect("restoration ran") > 0, "{c}");
}

#[test]
fn limited_memory_ignores_it() {
    let r = solve(
        "lbfgs",
        "hs71_obj1e8.nl",
        &[
            "kkt_system=condensed",
            "hessian_approximation=limited-memory",
        ],
    );
    assert!(r["linear_solver"].get("condensed").is_none());
}
