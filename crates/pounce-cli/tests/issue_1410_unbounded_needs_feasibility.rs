//! gh#1410: the CLI reported an infeasible LP as unbounded (300) when a free
//! improving column stopped presolve before the rows were looked at. The
//! branches of the check are covered in `pounce-convex`
//! (`issue1410_unbounded_needs_feasibility.rs`); these cover the CLI's wiring
//! of it on the LP routes and the conic one.
//!
//! * `free_column_infeasible`: `min −w`, `x + y ≥ 2`, `x + y ≤ 1`, all `≥ 0`.
//! * `free_column_feasible`: the same with `x + y ≤ 3`.
//! * `free_column_conic`: `min −w`, `x² + y² ≤ 1`, `x + y ≥ 3`, `w ≥ 0`.

use std::process::Command;

fn run(model: &str, args: &[&str]) -> String {
    let path = format!(
        "{}/tests/data/issue1410_{model}.nl",
        env!("CARGO_MANIFEST_DIR")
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

const INFEASIBLE: &str = "EXIT: Converged to a point of local infeasibility";
const UNBOUNDED: &str = "EXIT: Iterates diverging; problem might be unbounded";
const ROUTES: [&[&str]; 3] = [
    &[],
    &["solver_selection=qp-ipm"],
    &["solver_selection=qp-active-set"],
];

#[test]
fn infeasible_rows_win_over_a_free_improving_column() {
    for args in ROUTES {
        let text = run("free_column_infeasible", args);
        assert!(text.contains(INFEASIBLE), "{args:?}: {text}");
        assert!(
            text.contains("Presolve: proved primal infeasible"),
            "{args:?}: {text}"
        );
    }
}

#[test]
fn feasible_rows_leave_the_verdict_unbounded() {
    for args in ROUTES {
        let text = run("free_column_feasible", args);
        assert!(text.contains(UNBOUNDED), "{args:?}: {text}");
        assert!(
            text.contains("Presolve: proved unbounded below"),
            "{args:?}: {text}"
        );
    }
}

#[test]
fn the_conic_route_checks_the_rows_too() {
    let text = run("free_column_conic", &[]);
    assert!(text.contains("conic"), "must reach the conic route: {text}");
    assert!(text.contains(INFEASIBLE), "{text}");
    assert!(
        text.contains("Presolve: proved primal infeasible"),
        "{text}"
    );
}
