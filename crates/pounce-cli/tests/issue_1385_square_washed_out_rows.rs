//! gh#1385: a square system whose only unsolved rows are too small for the
//! absolute tolerances to see.
//!
//! All three fixtures are three equations in `z`, `x >= 0` and `y`:
//!
//! ```text
//!   z^2 = 1
//!   y - x = -2e-9            (x + y = -2e-9, y >= 0 in the infeasible one)
//!   1e-6 x + 3e-9 z = 0
//! ```
//!
//! The last row's exact root is `x = -3e-3`, outside the box, but `x = 0`
//! misses it by only `3e-9`, so the model is solvable to `tol` at the bound.
//! Newton steps aim at the exact root and are cut to almost nothing there.
//! The middle row is then whatever it was when the steps died: below every
//! absolute tolerance, and above the 1% of its own `2e-9` that the
//! certificate allows. The run ended `Error in step computation`, as
//! WaterTAP's electroNP did.
//!
//! The infeasible partner differs only in signs: `x + y = -2e-9` with both
//! nonnegative is violated by at least 100% of the row. It reaches the same
//! correction and must still be refused, or the correction has become a way
//! around gh#390.
//!
//! The rescues that follow a failed solve are off, so each verdict is the
//! first trajectory's own, except in the last test. That one turns them on:
//! the final rescue, `square_system_lm`, used to accept on the absolute
//! tolerances alone and reported the infeasible model solved.

use std::path::PathBuf;
use std::process::Command;

fn solve(fixture: &str, extra: &[&str]) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(fixture);
    let tag = format!("{}_{}", fixture, extra.join("_").replace(['=', '-'], "_"));
    let sol = std::env::temp_dir().join(format!("pounce_gh1385_{}_{tag}.sol", std::process::id()));
    let out = Command::new(env!("CARGO_BIN_EXE_pounce"))
        .arg(path)
        .arg("--sol-output")
        .arg(&sol)
        .arg("bound_relax_factor=0")
        .args(extra)
        .env("RUST_LOG", "pounce::algorithm=debug")
        .output()
        .expect("pounce runs");
    let _ = std::fs::remove_file(&sol);
    format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

const LEGS: [&[&str]; 2] = [
    &["second_opinion=off"],
    &["second_opinion=off", "hessian_approximation=limited-memory"],
];
const OPTIMAL: &str = "EXIT: Optimal Solution Found.";

/// The regular phase stalls on the row; the correction solves it.
#[test]
fn washed_out_row_is_corrected_and_certified() {
    for leg in LEGS {
        let log = solve("square_washed_out_row.nl", leg);
        assert!(log.contains(OPTIMAL), "{leg:?}:\n{log}");
        // Not vacuous: the certificate came from the corrected point.
        assert!(log.contains("kept=true"), "{leg:?}:\n{log}");
    }
}

/// Restoration returns a point that only the small row keeps from being
/// certified, and no regular step is accepted from it, so the correction has
/// to run on the restored point itself. (Last row `8e-9` here, and another
/// start; with the correction only on accepted steps this one fails.)
#[test]
fn washed_out_row_is_corrected_on_return_from_restoration() {
    let log = solve("square_washed_out_row_resto.nl", &["second_opinion=off"]);
    assert!(log.contains(OPTIMAL), "{log}");
    assert!(log.contains("kept=true"), "{log}");
    assert!(
        log.contains("Number of restoration iterations"),
        "the fixture must go through restoration:\n{log}"
    );
}

/// The refusing branch: no point in the box satisfies the row.
#[test]
fn infeasible_washed_out_row_is_still_refused() {
    for leg in LEGS {
        let log = solve("square_washed_out_row_infeasible.nl", leg);
        assert!(!log.contains(OPTIMAL), "{leg:?}:\n{log}");
        assert!(!log.contains("kept=true"), "{leg:?}:\n{log}");
        assert!(
            log.contains("row correction attempted"),
            "{leg:?}: the fixture must reach the correction:\n{log}"
        );
    }
}

/// With every rescue on, the infeasible model is still refused, by the
/// square-system stage too.
#[test]
fn infeasible_washed_out_row_is_refused_by_the_rescues() {
    for leg in [&[][..], &["hessian_approximation=limited-memory"][..]] {
        let log = solve("square_washed_out_row_infeasible.nl", leg);
        assert!(!log.contains(OPTIMAL), "{leg:?}:\n{log}");
        assert!(
            log.contains("square_system_lm did not recover"),
            "{leg:?}: the fixture must reach the last rescue:\n{log}"
        );
    }
}

/// The correction's cost on a model it cannot help. `infeasible_square_scaled_1em4`
/// (`xy = 1`, `x + y = 0.5`, rows scaled by `1e-4`) has no solution, and its
/// violation stalls, so the correction failed again on most refused
/// iterations: about 1.5x the solve's time at 20,000 variables. Once one
/// attempt fails, the next waits for the violation to halve, and here it
/// never does. The verdict is the same either way.
#[test]
fn a_failed_correction_is_not_retried_at_a_stalled_violation() {
    for leg in LEGS {
        let log = solve("infeasible_square_scaled_1em4.nl", leg);
        assert!(
            log.contains("Converged to a point of local infeasibility"),
            "{leg:?}:\n{log}"
        );
        let attempts = log.matches("row correction attempted").count();
        assert_eq!(attempts, 1, "{leg:?}: {attempts} attempts:\n{log}");
        // Not vacuous: the refused iterations after the first did ask.
        assert!(
            log.contains("row correction skipped"),
            "{leg:?}: no attempt was skipped:\n{log}"
        );
    }
}
