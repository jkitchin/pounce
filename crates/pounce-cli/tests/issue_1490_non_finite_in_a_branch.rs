//! gh #1490: a model that guards a ratio with
//! `Expr_if(f > 0, 2*x/f, float("nan"))` was refused at parse time, because
//! the unused branch is an `nnan` literal in the `.nl` file.
//!
//! Two sides, one per branch: a NaN that is never reached does not affect the
//! solve, and a NaN that is reached is never reported as a success. The second
//! is gh #847, whose refusal of every non-finite literal this relaxes.

use std::process::Command;

/// Pyomo 6.11's output for the issue's model, `f` first:
/// `max if 0 < f then 2*x/f else nan`, `f == 6`, `0.1 <= x <= 2`.
const ISSUE: &str = "g3 1 1 0\n 2 1 1 0 1\n 0 1 0 0 0 0\n 0 0\n 0 2 0\n 0 0 0 1\n 0 0 0 0 0\n \
    1 2\n 0 0\n 0 0 0 0 0\nC0\nn0\nO0 1\no35\no22\nn0\nv0\no3\no2\nn2\nv1\nv0\nnnan\n\
    x2\n0 6.0\n1 1.0\nr\n4 6.0\nb\n2 0.0\n0 0.1 2.0\nk1\n1\nJ0 1\n0 1\nG0 2\n0 0\n1 0\n";

const ROUTES: [&[&str]; 4] = [
    &[],
    &["hessian_approximation=limited-memory"],
    &["algorithm=active-set-sqp"],
    &["presolve=yes", "presolve_fbbt=yes"],
];

fn run(name: &str, text: &str, args: &[&str]) -> (Option<i32>, String) {
    let path = format!("{}/issue_1490_{name}.nl", env!("CARGO_TARGET_TMPDIR"));
    std::fs::write(&path, text).expect("write model");
    let out = Command::new(env!("CARGO_BIN_EXE_pounce"))
        .arg(path)
        .args(["--no-sol", "--no-options-file"])
        .args(args)
        .output()
        .expect("run pounce");
    let text = String::from_utf8_lossy(&out.stdout) + String::from_utf8_lossy(&out.stderr);
    (out.status.code(), text.into_owned())
}

#[test]
fn a_nan_branch_that_is_never_taken_does_not_affect_the_solve() {
    for args in ROUTES {
        let (code, text) = run("live", ISSUE, args);
        assert!(
            code == Some(0) && text.contains("EXIT: Optimal Solution Found."),
            "{args:?}: {text}"
        );
        // Maximize x/3 up to x = 2; the summary prints the minimized sense.
        let objective: f64 = text
            .lines()
            .find(|l| l.starts_with("Objective."))
            .and_then(|l| l.split_whitespace().last()?.parse().ok())
            .unwrap_or_else(|| panic!("{args:?}: no objective line: {text}"));
        assert!(
            (objective + 2.0 / 3.0).abs() < 1e-7,
            "{args:?}: {objective}"
        );
    }
}

#[test]
fn a_non_finite_branch_that_is_taken_is_not_a_success() {
    for lit in ["nan", "inf", "-inf"] {
        // `f < 0` in place of `0 < f`: the start and the only feasible f take
        // the else branch.
        let text = ISSUE
            .replace("o22\nn0\nv0\n", "o22\nv0\nn0\n")
            .replace("nnan", &format!("n{lit}"));
        assert_ne!(text, ISSUE);
        for args in ROUTES {
            let (code, out) = run(&format!("taken_{lit}"), &text, args);
            assert!(
                !out.contains("failed to read"),
                "{lit} {args:?}: must reach the solver: {out}"
            );
            assert!(
                code != Some(0) && !out.contains("EXIT: Optimal"),
                "{lit} {args:?}: exit {code:?}: {out}"
            );
        }
    }
}
