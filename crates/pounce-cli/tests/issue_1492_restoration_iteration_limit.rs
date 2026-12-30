//! gh#1492: a restoration phase that reaches the `max_resto_iter` the caller
//! set is an iteration limit, not a restoration failure, and no re-solve
//! follows it.
//!
//! Ipopt throws `RESTORATION_MAXITER_EXCEEDED` there and reports
//! `Maximum_Iterations_Exceeded` (AMPL 400). POUNCE reported
//! `Restoration_Failed` (501), and that verdict opened the second-opinion
//! ladder, which spent up to 200 iterations more on a model whose restoration
//! the caller had capped at 2.

use std::path::PathBuf;
use std::process::Command;

struct Run {
    /// The `.sol` file's `solve_result_num`.
    code: i64,
    solves: usize,
    log: String,
}

fn solve(fixture: &str, extra: &[&str]) -> Run {
    let nl = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(fixture);
    let tag = format!("{fixture}_{}", extra.join("_")).replace(['=', '-', '.'], "_");
    let sol = std::env::temp_dir().join(format!("pounce_i1492_{}_{tag}.sol", std::process::id()));
    let out = Command::new(env!("CARGO_BIN_EXE_pounce"))
        .arg(nl)
        .arg(&sol)
        .args(extra)
        .output()
        .expect("spawn pounce");
    let log = String::from_utf8_lossy(&out.stdout).into_owned();
    let text = std::fs::read_to_string(&sol)
        .unwrap_or_else(|_| panic!("{fixture} {extra:?} wrote no .sol:\n{log}"));
    let _ = std::fs::remove_file(&sol);
    Run {
        code: text
            .lines()
            .find_map(|l| l.strip_prefix("objno 0 "))
            .and_then(|c| c.trim().parse().ok())
            .expect("objno line"),
        solves: log
            .lines()
            .filter(|l| l.starts_with("Number of Iterations...."))
            .count(),
        log,
    }
}

const MODEL: &str = "issue_1492_restoration_limit.nl";

#[test]
fn a_caller_set_cap_is_an_iteration_limit_and_one_solve() {
    for extra in [
        &["max_resto_iter=0"][..],
        &["max_resto_iter=2"],
        &["max_resto_iter=2", "tol=1e-8", "max_iter=500"],
        &["max_resto_iter=2", "hessian_approximation=limited-memory"],
        &["max_resto_iter=2", "mu_strategy=adaptive"],
    ] {
        let run = solve(MODEL, extra);
        assert_eq!(run.code, 400, "{extra:?}:\n{}", run.log);
        assert_eq!(run.solves, 1, "{extra:?}:\n{}", run.log);
        assert!(
            run.log
                .contains("EXIT: Maximum Number of Iterations Exceeded."),
            "{extra:?}:\n{}",
            run.log
        );
    }
}

/// With room to finish, restoration shows that the model has no solution, and
/// that verdict keeps its ladder: a cap that was not reached changes nothing.
#[test]
fn a_cap_that_is_not_reached_changes_nothing() {
    for extra in [&[][..], &["max_resto_iter=500"]] {
        let run = solve(MODEL, extra);
        assert_eq!(run.code, 200, "{extra:?}:\n{}", run.log);
        assert!(run.solves > 1, "{extra:?}:\n{}", run.log);
    }
}

/// `max_iter` running out inside restoration is the other limit. It is not
/// this one, and its re-solves stay.
#[test]
fn max_iter_inside_restoration_keeps_its_re_solves() {
    let run = solve(MODEL, &["max_resto_iter=100", "max_iter=6"]);
    assert_eq!(run.code, 400, "{}", run.log);
    assert!(run.log.contains("restoration iterations"), "{}", run.log);
    assert!(run.solves > 1, "{}", run.log);
}

/// Asking for the `mu_strategy` retry by name still buys it.
#[test]
fn an_explicit_mu_strategy_fallback_still_runs() {
    let run = solve(MODEL, &["max_resto_iter=2", "mu_strategy_fallback=yes"]);
    assert_eq!(run.code, 400, "{}", run.log);
    assert_eq!(run.solves, 2, "{}", run.log);
}

/// It is bought too when the first solve raised its factorization quality.
/// The retry then normally leaves the work to the ladder's
/// `feral_increase_quality` re-solve, and after this limit there is no ladder.
/// Neither model has a solution, so no platform's round-off can solve one
/// before restoration reaches the cap, as it did with `pooling_rt2stp`.
#[test]
fn an_explicit_mu_strategy_fallback_runs_after_a_quality_escalation() {
    for fixture in [
        "infeasible_square_scaled_1em4.nl",
        "issue_1277_parallel_rows.nl",
    ] {
        let run = solve(fixture, &["max_resto_iter=1"]);
        assert_eq!((run.code, run.solves), (400, 1), "{fixture}: {}", run.log);
        let escalations: u32 = run
            .log
            .lines()
            .find(|l| l.starts_with("Number of linear solver quality escalations"))
            .and_then(|l| l.split('=').nth(1)?.trim().parse().ok())
            .unwrap_or(0);
        assert!(escalations >= 1, "premise, {fixture}: {}", run.log);
        let run = solve(fixture, &["max_resto_iter=1", "mu_strategy_fallback=yes"]);
        assert_eq!((run.code, run.solves), (400, 2), "{fixture}: {}", run.log);
    }
}

/// A few capped iterations are not evidence that a model has no solution.
/// This one has a solution, and enters restoration at iteration 29, so the
/// iteration count alone (34 at the end) passed the "ran for a while" test:
/// the five iterations it was allowed ended as local infeasibility.
#[test]
fn a_short_capped_restoration_is_not_an_infeasibility_verdict() {
    let capped = solve("circle_parabola_t0p5.nl", &["max_resto_iter=5"]);
    assert_eq!(capped.code, 400, "{}", capped.log);
    let free = solve("circle_parabola_t0p5.nl", &[]);
    assert_eq!(free.code, 0, "{}", free.log);
}
