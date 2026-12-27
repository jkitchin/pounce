//! Two models of Maros-Meszaros whose zero right-hand sides are rounding.
//!
//! The solver reads the size of every variable and row off the data
//! (`pounce-convex/src/units.rs`), right-hand sides included. In the `.mat`
//! files that `benchmarks/qp` takes these models from, 198 of the 397 rows of
//! QSCSD8 have `1.1e-16` for a zero, and all 39 non-zero right-hand sides of
//! QBORE3D are `9.1e-13` or less. Read as sizes they made the variables `1e-15`,
//! a size at which such rows contradict one another: QBORE3D came back
//! infeasible, and QSCSD8 too on arm64, or after 460 iterations for 13. The
//! fixture sweep did not see it, because neither model was in it.
//!
//! The optima are those of Maros and Meszaros' own table (DOC 97/6). The limits
//! on the iterations are far from both counts; the sweep has the exact ones.
//!
//! Regenerated with `cd benchmarks/qp && python3 generate_nl.py QBORE3D QSCSD8`.

use pounce_nlp::return_codes::ApplicationReturnStatus;
use pounce_solve_report::SolveReport;
use std::path::PathBuf;
use std::process::Command;

fn solve(fixture: &str, option: &str) -> SolveReport {
    let nl = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/{fixture}.nl"));
    let tag = option.replace('=', "_");
    let json = std::env::temp_dir().join(format!("{fixture}_{tag}_{}.json", std::process::id()));
    let out = Command::new(env!("CARGO_BIN_EXE_pounce"))
        .arg(nl)
        .arg("--no-sol")
        .arg("--json-output")
        .arg(&json)
        .arg(option)
        .output()
        .expect("run pounce");
    let text = std::fs::read_to_string(&json)
        .unwrap_or_else(|e| panic!("{e}: {}", String::from_utf8_lossy(&out.stderr)));
    let _ = std::fs::remove_file(&json);
    serde_json::from_str(&text).expect("a report")
}

/// With presolve and without, and with either driver: each of them returned
/// `Infeasible_Problem_Detected` for one of the two, or took hundreds of
/// iterations.
#[test]
fn rows_whose_constant_is_rounding_are_feasible() {
    for (fixture, optimum) in [
        ("convex_qp_qbore3d", 3.10020080e3),
        ("convex_qp_qscsd8", 9.40763574e2),
    ] {
        for option in ["qp_presolve=yes", "qp_presolve=no", "qp_hsde=no"] {
            let r = solve(fixture, option);
            let name = format!("{fixture} {option}");
            let status = r.solution.status;
            assert_eq!(status, ApplicationReturnStatus::SolveSucceeded, "{name}");
            assert_eq!(r.solution.engine, "cvx-qp", "{name}");
            let off = (r.solution.objective - optimum).abs() / optimum;
            assert!(off < 1e-6, "{name}: {}", r.solution.objective);
            let iterations = r.statistics.iteration_count;
            assert!(iterations < 60, "{name}: {iterations} iterations");
        }
    }
}
