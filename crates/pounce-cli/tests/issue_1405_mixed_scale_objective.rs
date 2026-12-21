//! gh#1405 through the CLI: the two routes the library tests cannot reach.
//!
//! `mixed_scale_saddle.nl` is `min 1e3·(x₀−1)² + ½·s·(x₁² − 1.05·x₂²)` over
//! `[−2, 2]³` from `(0, 0.5, 0)` with `s = 1e-10`. Its minimum is `−2.1·s` at
//! `(1, 0, ±2)`; `x₂ = 0` is a saddle with objective `0`.
//!
//! * Default routing. The PSD test once used one tolerance for the whole
//!   matrix, so `−1.05e-10` beside `2e3` read as roundoff, the model went to
//!   the convex QP solver, and the saddle came back as `SolveSucceeded`.
//! * `nlp_scaling_method=curvature-based` with `obj_scaling_factor=1e8`. The
//!   factors come from the `.nl` reader, which did not know of the objective
//!   factor, and the solve stopped at the saddle.

use std::path::{Path, PathBuf};
use std::process::Command;

use pounce_cli::solve_report::SolveReport;
use pounce_nlp::return_codes::ApplicationReturnStatus;

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mixed_scale_saddle.nl")
}

fn run(model: &Path, tag: &str, options: &[&str]) -> SolveReport {
    let json = std::env::temp_dir().join(format!(
        "pounce-issue1405-{}-{tag}.json",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&json);
    let out = Command::new(env!("CARGO_BIN_EXE_pounce"))
        .arg(model)
        .arg("--no-sol")
        .arg("--json-output")
        .arg(&json)
        .args(options)
        .output()
        .expect("pounce runs");
    let report = std::fs::read_to_string(&json).unwrap_or_else(|e| {
        panic!(
            "{tag}: no JSON report ({e})\n{}",
            String::from_utf8_lossy(&out.stderr)
        )
    });
    let _ = std::fs::remove_file(&json);
    serde_json::from_str(&report).expect("parse JSON report")
}

fn assert_minimum(r: &SolveReport, tag: &str) {
    assert_eq!(
        r.solution.status,
        ApplicationReturnStatus::SolveSucceeded,
        "{tag}"
    );
    let want = -2.1e-10;
    assert!(
        ((r.solution.objective - want) / want).abs() < 1e-3,
        "{tag}: objective {:e}, expected {want:e}",
        r.solution.objective
    );
}

#[test]
fn default_routing_does_not_call_the_small_block_convex() {
    let r = run(&fixture(), "default", &[]);
    assert_eq!(r.solution.engine, "nlp");
    assert_minimum(&r, "default");
}

#[test]
fn curvature_scaling_accounts_for_the_objective_factor() {
    let r = run(
        &fixture(),
        "curvature",
        &[
            "solver_selection=nlp",
            "nlp_scaling_method=curvature-based",
            "obj_scaling_factor=1e8",
        ],
    );
    assert_minimum(&r, "curvature");
}

/// The same recipe with the factor split between the option and the model's
/// own objective `scaling_factor` suffix: the solve multiplies by both.
#[test]
fn curvature_scaling_accounts_for_an_objective_suffix() {
    let text = std::fs::read_to_string(fixture()).expect("fixture");
    let at = text.find("\nO0 0").expect("objective segment") + 1;
    let model = std::env::temp_dir().join(format!("pounce-issue1405-{}.nl", std::process::id()));
    let suffixed = format!("{}S6 1 scaling_factor\n0 1e8\n{}", &text[..at], &text[at..]);
    std::fs::write(&model, suffixed).expect("write model");
    let r = run(
        &model,
        "suffix",
        &["solver_selection=nlp", "nlp_scaling_method=curvature-based"],
    );
    let _ = std::fs::remove_file(&model);
    assert_minimum(&r, "suffix");
}

const CURVATURE: [&str; 2] = ["solver_selection=nlp", "nlp_scaling_method=curvature-based"];

/// With no factor from the user, `curvature-based` supplies one itself: the
/// per-variable factors alone leave the whole small block below `tol`. The
/// objective is still reported in the model's units.
#[test]
fn curvature_scaling_supplies_the_objective_factor() {
    assert_minimum(&run(&fixture(), "lift", &CURVATURE), "lift");

    // `no` turns it off, and the solve stops at the saddle.
    let off = run(
        &fixture(),
        "lift-off",
        &[&CURVATURE[..], &["hessian_diagonal_scaling=no"]].concat(),
    );
    assert!(
        off.solution.objective > -1e-12,
        "{:e}",
        off.solution.objective
    );
}

/// Under `limited-memory` the steps into the saddle are tiny. The run used to
/// carry that into the escape, stop one iteration later as "steps too small",
/// and hand back the saddle.
#[test]
fn limited_memory_continues_after_escaping_a_saddle_reached_by_tiny_steps() {
    for name in ["saddle_axis_first.nl", "saddle_axis_second.nl"] {
        let model = fixture().with_file_name(name);
        let r = run(
            &model,
            name,
            &[
                "solver_selection=nlp",
                "hessian_approximation=limited-memory",
            ],
        );
        assert_eq!(
            r.solution.status,
            ApplicationReturnStatus::SolveSucceeded,
            "{name}"
        );
        assert!(
            (r.solution.objective + 2.1).abs() < 1e-6,
            "{name}: {:e}",
            r.solution.objective
        );
    }
}
