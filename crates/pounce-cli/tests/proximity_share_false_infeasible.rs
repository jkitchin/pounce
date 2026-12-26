//! Two feasible models reported infeasible because restoration stopped part
//! of the way to a feasible point, held there by its own proximity term.
//!
//! The test for that compared the term's gradient with the largest entry of
//! the constraint Jacobian. In `share1b` the columns that had to move have
//! small entries, so the pull looked negligible (`1e-4`) while the term's
//! value was a third of the violation's. A verdict is now also questioned on
//! the value. The other fixtures here take the branches where it must not be.

use std::path::PathBuf;
use std::process::Command;

/// Run `fixture`, returning stdout and stderr together.
fn run(fixture: &str, args: &[&str]) -> String {
    let nl = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(format!("{fixture}.nl"));
    let out = Command::new(env!("CARGO_BIN_EXE_pounce"))
        .arg(nl)
        .arg("--no-sol")
        .args(args)
        .env("RUST_LOG", "pounce::restoration=debug")
        .env("NO_COLOR", "1")
        .output()
        .expect("spawn pounce");
    format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

fn objective(log: &str) -> f64 {
    let line = log
        .lines()
        .rev()
        .find(|l| l.starts_with("Objective"))
        .unwrap_or_else(|| panic!("no objective line in {log}"));
    line.split_whitespace().last().unwrap().parse().unwrap()
}

const RETESTED: &str = "[PN_RESTO_PROXIMITY]";
const INFEASIBLE: &str = "Converged to a point of local infeasibility";

/// Options under which the first restoration stops short.
const HARD: [&str; 3] = [
    "solver_selection=nlp",
    "mu_strategy=adaptive",
    "expect_infeasible_problem=yes",
];

fn is_solved(fixture: &str, optimum: f64) {
    for hessian in ["exact", "limited-memory"] {
        let h = format!("hessian_approximation={hessian}");
        let log = run(fixture, &[HARD[0], HARD[1], HARD[2], &h]);
        assert!(log.contains("EXIT: Optimal Solution Found"), "{h}: {log}");
        let f = objective(&log);
        assert!(
            (f - optimum).abs() < 1e-5 * optimum.abs(),
            "{h}: {f} is not {optimum}"
        );
        assert!(log.contains(RETESTED), "{h}: solved without the re-test");
    }
}

/// Netlib SHARE1B; published optimum -76589.318579.
#[test]
fn lp_share1b_is_feasible() {
    is_solved("lp_share1b", -7.658_931_857_9e4);
}

/// Maros-Meszaros QSHARE1B; published optimum 7.20078318e5.
#[test]
fn convex_qp_share1b_is_feasible() {
    is_solved("convex_qp_share1b", 7.200_783_18e5);
}

/// A model that is infeasible keeps its verdict on the first answer.
#[test]
fn a_right_verdict_is_not_questioned() {
    let log = run("issue_508_infeasible_gap_1em2", &[]);
    assert!(log.contains(INFEASIBLE), "{log}");
    assert!(!log.contains(RETESTED), "{log}");
}

/// On a square model restoration reports nothing until the same point has
/// come back several times, and its violation may be at round-off by then.
/// Any distance travelled is a large share of that. Questioning it there cost
/// this model 3000 iterations.
#[test]
fn a_withheld_verdict_is_not_questioned() {
    let log = run(
        "square_flowsheet_resto",
        &["hessian_approximation=limited-memory"],
    );
    assert!(log.contains("EXIT: Optimal Solution Found"), "{log}");
    assert!(!log.contains(RETESTED), "{log}");
}

/// `1e-8*x >= 2e-8` with `x <= 1`, whose violation is below `constr_viol_tol`
/// wherever `x` is: any travel is a large share of that.
#[test]
fn a_violation_below_the_tolerance_is_not_questioned() {
    let log = run(
        "infeasible_row_scaled_1em8",
        &["solver_selection=nlp", "feral_scaling=identity"],
    );
    assert!(log.contains(INFEASIBLE), "{log}");
    assert!(!log.contains(RETESTED), "{log}");
}

/// The same model with a tolerance its violation exceeds. The second attempt
/// leaves restoration without becoming feasible and the main phase goes back,
/// so the verdict returns. Asked each time, this went round until `max_iter`.
#[test]
fn a_verdict_that_returns_is_let_stand() {
    let log = run(
        "infeasible_row_scaled_1em8",
        &[
            "solver_selection=nlp",
            "feral_scaling=identity",
            "constr_viol_tol=1e-9",
        ],
    );
    assert!(log.contains(INFEASIBLE), "{log}");
    assert!(log.contains(RETESTED), "{log}");
}
