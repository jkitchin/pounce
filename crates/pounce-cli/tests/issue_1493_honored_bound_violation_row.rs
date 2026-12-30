//! gh#1493: under `honor_original_bounds=yes` the declared-model violations
//! describe the point the caller gets.
//!
//! The `.sol` file and the objective carried the projected point, while
//! `Variable bound violation` was still the iterate's: `9.29e-09` beside an
//! `x` exactly on its bound. The projection can also move a violation from the
//! bounds to a row, so the rows are measured at the projected point too.

use std::path::PathBuf;
use std::process::Command;

struct Run {
    /// The summary's `Variable bound violation`, unscaled column.
    row: f64,
    /// Whether the summary carries the declared-model warning line.
    warned: bool,
    declared: f64,
    declared_box: f64,
    constr_evals: u64,
    /// The numeric lines of the `.sol` file.
    sol: Vec<f64>,
}

fn solve(fixture: &str, honor: &str) -> Run {
    let dir = std::env::temp_dir().join(format!(
        "pounce_i1493_{}_{fixture}_{honor}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    let (sol, json) = (dir.join("a.sol"), dir.join("a.json"));
    let out = Command::new(env!("CARGO_BIN_EXE_pounce"))
        .arg(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures")
                .join(fixture),
        )
        .arg(&sol)
        .args(["--json-output"])
        .arg(&json)
        .arg("solver_selection=nlp")
        .arg(format!("honor_original_bounds={honor}"))
        .output()
        .expect("run pounce");
    let log = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(
        log.contains("EXIT: Optimal Solution Found."),
        "{fixture}:\n{log}"
    );
    let report: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&json).expect("report")).expect("json");
    let sol = std::fs::read_to_string(&sol)
        .expect("read .sol")
        .lines()
        .filter_map(|l| l.trim().parse().ok())
        .collect();
    let _ = std::fs::remove_dir_all(&dir);
    let stat = |k: &str| {
        report["statistics"][k]
            .as_f64()
            .unwrap_or_else(|| panic!("{k}"))
    };
    Run {
        row: log
            .lines()
            .find(|l| l.starts_with("Variable bound violation:"))
            .and_then(|l| l.split_whitespace().last())
            .and_then(|v| v.parse().ok())
            .expect("bound violation row"),
        warned: log.contains("Violation of the model as declared"),
        declared: stat("final_declared_constr_viol"),
        declared_box: stat("final_declared_box_viol"),
        constr_evals: report["statistics"]["num_constr_evals"]
            .as_u64()
            .expect("num_constr_evals"),
        sol,
    }
}

/// The issue's model: `min -sin(x) - x^3`, `exp(x) <= 3`, `x` in `[0, 1]`.
#[test]
fn the_bound_violation_is_zero_at_a_projected_point() {
    let plain = solve("issue_1493_bound_pinned.nl", "no");
    assert!(plain.row > 0.0, "x must end past its bound without it");
    assert_eq!(plain.row, plain.declared_box);
    assert!(plain.warned);

    let honored = solve("issue_1493_bound_pinned.nl", "yes");
    assert!(honored.sol.contains(&1.0), "x is on its bound");
    assert_eq!(honored.row, 0.0);
    assert_eq!(honored.declared_box, 0.0);
    assert_eq!(honored.declared, 0.0);
    assert!(!honored.warned, "nothing is left to warn about");
}

/// `x + y = 2` holds at the iterate, and clamping one variable breaks it by as
/// much as the bound was missed by. Zero on the bounds must not read as zero
/// on the model.
#[test]
fn a_row_the_projection_breaks_is_reported() {
    let plain = solve("nonconvex_qp.nl", "no");
    let honored = solve("nonconvex_qp.nl", "yes");
    assert_eq!(honored.row, 0.0);
    assert_eq!(honored.declared_box, 0.0);
    assert!(
        honored.declared > 0.5 * plain.row && honored.declared < 2.0 * plain.row,
        "the equality row misses by {:e}, the bound missed by {:e}",
        honored.declared,
        plain.row
    );
    assert!(honored.warned);
}

/// Nothing to project: the same numbers, and no evaluation spent on them.
#[test]
fn a_point_inside_its_bounds_is_measured_once() {
    let plain = solve("user_scaling_suffix.nl", "no");
    let honored = solve("user_scaling_suffix.nl", "yes");
    assert_eq!(plain.sol, honored.sol);
    assert_eq!(plain.declared, honored.declared);
    assert_eq!(plain.declared_box, honored.declared_box);
    assert_eq!(plain.constr_evals, honored.constr_evals);
}
