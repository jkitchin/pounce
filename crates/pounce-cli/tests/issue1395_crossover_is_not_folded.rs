//! gh#1395: `pounce lp.mps solver_selection=lp-ipm qp_crossover=yes` printed
//! `Crossover: ... vertex accepted` and wrote a class average, because the
//! presolve had folded the LP's identical columns before crossover ran. The
//! library routes are tested in pounce-convex; this is the CLI's own presolve
//! call.

use pounce_cli::solve_report::SolveReport;
use std::process::Command;

/// min Σx over ten identical columns in [0, 1], Σx ≥ 1. Returns the console
/// text and `x`.
fn solve(crossover: &str) -> (String, Vec<f64>) {
    let mut mps = String::from("NAME FOLD\nROWS\n N COST\n G DEMAND\nCOLUMNS\n");
    for j in 0..10 {
        mps += &format!(" X{j} COST 1.0 DEMAND 1.0\n");
    }
    mps += "RHS\n RHS DEMAND 1.0\nBOUNDS\n";
    for j in 0..10 {
        mps += &format!(" UP BND X{j} 1.0\n");
    }
    mps += "ENDATA\n";

    let stem = std::env::temp_dir().join(format!(
        "pounce_issue1395_{}_{crossover}",
        std::process::id()
    ));
    let (input, json) = (stem.with_extension("mps"), stem.with_extension("json"));
    std::fs::write(&input, mps).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_pounce"))
        .arg(&input)
        .args(["--no-sol", "--no-options-file", "--json-output"])
        .arg(&json)
        .arg("solver_selection=lp-ipm")
        .arg(format!("qp_crossover={crossover}"))
        .output()
        .expect("run pounce");
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(out.status.success(), "{text}");
    let report: SolveReport =
        serde_json::from_str(&std::fs::read_to_string(&json).unwrap()).unwrap();
    let _ = std::fs::remove_file(&input);
    let _ = std::fs::remove_file(&json);
    (text, report.solution.x)
}

#[test]
fn crossover_returns_a_vertex() {
    let (text, x) = solve("yes");
    assert!(text.contains("vertex accepted"), "{text}");
    assert_eq!(x.len(), 10);
    // Every vertex with Σx = 1 is a unit vector.
    let ones = x.iter().filter(|v| (**v - 1.0).abs() < 1e-9).count();
    let zeros = x.iter().filter(|v| v.abs() < 1e-9).count();
    assert_eq!((ones, zeros), (1, 9), "{x:?}");
}

#[test]
fn without_crossover_the_lp_still_folds() {
    let (text, _) = solve("no");
    assert!(text.contains("folded 9 vars"), "{text}");
    assert!(!text.contains("Crossover:"), "{text}");
}
