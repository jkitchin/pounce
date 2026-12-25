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

/// AC-OPF on `case14_ieee` in the equivalent-circuit formulation (`grid_ecf`),
/// whose equality rows become dependent near the solution. The dual shift hid
/// that, the step was dropped when a later solve found out, and the run took
/// 125 to 1457 iterations where the augmented path takes 18.
#[test]
fn dependent_equality_rows_keep_the_augmented_path() {
    let aug = solve("dep_aug", "acopf_ecf_case14.nl", &[]);
    let cond = solve("dep_cond", "acopf_ecf_case14.nl", &["kkt_system=condensed"]);
    let c = &cond["linear_solver"]["condensed"];
    assert!(c["n_factors"].as_u64().expect("condensed ran") > 0, "{c}");
    assert_eq!(aug["solution"]["status"], "SolveSucceeded");
    assert_eq!(cond["solution"]["status"], "SolveSucceeded");
    let it = |r: &serde_json::Value| r["statistics"]["iteration_count"].as_u64().unwrap();
    assert!(it(&cond) <= it(&aug) + 5, "{} vs {}", it(&cond), it(&aug));
}

/// Only inequality rows, so the elimination is exact. Refined to `1e-10` only,
/// this took three solves (102, 84 and 87 iterations) instead of one.
#[test]
fn an_ill_conditioned_inequality_model_needs_no_rescue() {
    let r = solve("cresc4", "cresc4.nl", &["kkt_system=condensed"]);
    let c = &r["linear_solver"]["condensed"];
    assert!(c["n_factors"].as_u64().expect("condensed ran") > 0, "{c}");
    assert_eq!(c["n_fallbacks"], 0);
    assert_eq!(r["solution"]["status"], "SolveSucceeded");
    let n = r["statistics"]["iteration_count"].as_u64().unwrap();
    assert!(n <= 75, "{n} iterations");
}

/// Too small to gain anything: `auto` takes the default's path exactly.
#[test]
fn auto_is_the_default_on_a_small_model() {
    let aug = solve("auto_aug", "cresc4.nl", &[]);
    let auto = solve("auto_auto", "cresc4.nl", &["kkt_system=auto"]);
    for f in ["iteration_count", "final_constr_viol", "final_dual_inf"] {
        assert_eq!(auto["statistics"][f], aug["statistics"][f], "{f}");
    }
    assert!(auto["statistics"]["iteration_count"].is_u64());
    assert_eq!(auto["solution"]["objective"], aug["solution"]["objective"]);
    assert!(auto["linear_solver"]["condensed"].is_null());
}
