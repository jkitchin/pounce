//! gh#1407: a wide LP that the default options solve through the normal
//! equations (`qp_kkt_col_elim=auto`).
//!
//! `lp_wide_set_partitioning` is `min cᵀx, A x = 1, 0 ≤ x ≤ 1` with 60 rows
//! and 3000 columns of 2 to 8 ones, the shape gh#1407 reports. It is in the
//! fixture corpus because every other convex fixture is too small or not
//! wide enough for `auto` to eliminate anything, so a change to that path
//! would diff the sweep empty.
//!
//! That `auto` engages at this shape is pinned in `pounce-convex`
//! (`kkt_reduce::tests`), where it can be observed directly. This file holds
//! the three settings to one answer, the one HiGHS gives.

use std::path::PathBuf;
use std::process::Command;

use pounce_nlp::return_codes::ApplicationReturnStatus;
use pounce_solve_report::SolveReport;

/// HiGHS (dual simplex), on the same data.
const OPTIMUM: f64 = 8.223_052_827_535_653;

fn solve(mode: &str) -> SolveReport {
    let mut model = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    model.push("tests/fixtures/lp_wide_set_partitioning.nl");
    let tmp = std::env::temp_dir().join(format!("pounce_gh1407_{}_{mode}", std::process::id()));
    let (json, sol) = (tmp.with_extension("json"), tmp.with_extension("sol"));
    let out = Command::new(env!("CARGO_BIN_EXE_pounce"))
        .arg(&model)
        .arg("--sol-output")
        .arg(&sol)
        .arg("--json-output")
        .arg(&json)
        .arg(format!("qp_kkt_col_elim={mode}"))
        .output()
        .expect("spawn pounce");
    let text = std::fs::read_to_string(&json).unwrap_or_else(|e| {
        panic!(
            "no report under {mode} ({e}): {}",
            String::from_utf8_lossy(&out.stderr)
        )
    });
    let _ = std::fs::remove_file(&json);
    let _ = std::fs::remove_file(&sol);
    serde_json::from_str(&text).expect("parse the report")
}

#[test]
fn a_wide_lp_has_one_answer_whichever_matrix_is_factored() {
    let runs = ["no", "auto", "yes"].map(|m| (m, solve(m)));
    for (mode, r) in &runs {
        assert_eq!(
            r.solution.status,
            ApplicationReturnStatus::SolveSucceeded,
            "{mode}"
        );
        let rel = ((r.solution.objective - OPTIMUM) / OPTIMUM).abs();
        assert!(
            rel < 1e-7,
            "{mode}: {} is {rel:.1e} off",
            r.solution.objective
        );
        let (a, b) = (
            r.statistics.iteration_count,
            runs[0].1.statistics.iteration_count,
        );
        assert!((a - b).abs() <= 2, "{mode}: {a} iterations against {b}");
    }
}
