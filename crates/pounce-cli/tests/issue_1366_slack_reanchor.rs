//! gh#1366 — slack re-anchoring at the convergence check.
//!
//! The filter IPM certifies on the internal primal residual
//! `max(|c|, |d(x) - s|)`. On an inequality row far from its bound the barrier
//! multiplier is about `mu/gap`, so nothing pulls the slack `s` toward `d(x)`.
//! It can lag by 1e-4..1e-1 while every user-facing KKT condition holds.
//! nql180 (129 601 variables, too large for this suite) sat at the optimum's
//! objective for eight iterations under one variable order because of this,
//! then entered restoration and failed.
//!
//! `try_reanchor_slacks` sets `s_i = d_i(x)` on rows strictly inside their
//! bounds and keeps the move only if the convergence test then certifies it.
//! The rule branches three ways, and each test below reaches one branch:
//!
//! * the move certifies, and the solve stops earlier
//!   (`scale_audit_bound_active`, base solve 14 -> 13 iterations);
//! * the move does not certify, and the iterate is restored untouched, so
//!   the run must be identical to `slack_reanchor=no` (`nonconvex_qcqp`:
//!   59 iterations either way, objective equal bit for bit; with the restore
//!   deleted the run changes and this test fails. Its rejected move at
//!   iteration 53 lowers `nlp_err` from 1.265 to 0.605);
//! * restoration's inner solve, where the check's `Converged` means "the phase
//!   ended" and not "the KKT conditions hold", so the re-anchor must not run.
//!   Before that was excluded, `issue1042_nonfinite_w_handback` went from 78
//!   to 16 iterations at a different objective because the re-anchor ended
//!   restoration phases early.
//!
//! The first two are identified by the debug lines the algorithm emits under
//! `RUST_LOG=pounce::algorithm=debug`, so a fixture that drifts off its branch
//! fails here instead of passing vacuously. The restore test also requires a
//! rejected move that changed `nlp_err`: on a fixture where every rejected
//! move is a no-op (`hs71_obj1e8`, the first choice here, logs
//! `1.590e-4 -> 1.590e-4`), dropping the restore leaves the run bit for bit
//! the same, and the test would pass with the restore deleted.
//!
//! The third is NOT pinned here, and the test for it says so. `slack_reanchor`
//! does not reach restoration's inner algorithm, which is switched off
//! explicitly in `pounce_restoration::resto_inner_solver`, so comparing the
//! option's two values cannot see the exclusion. It is pinned by
//! `adapter_does_not_certify_user_kkt` in `pounce-restoration`, and by the
//! fixture sweep, where losing it moves this fixture 78 -> 16.

use std::path::PathBuf;
use std::process::Command;

use pounce_nlp::return_codes::ApplicationReturnStatus;
use pounce_solve_report::SolveReport;

const CERTIFIED: &str = "gh#1366: slacks re-anchored";
const RESTORED: &str = "gh#1366: re-anchoring slacks";

fn fixture(stem: &str) -> PathBuf {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push("tests");
    p.push("fixtures");
    p.push(format!("{stem}.nl"));
    p
}

fn tmp_path(tag: &str, ext: &str) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut p = std::env::temp_dir();
    p.push(format!(
        "pounce_gh1366_{}_{seq}_{tag}.{ext}",
        std::process::id()
    ));
    p
}

/// Solve `stem` with `opts`, returning the report and stdout+stderr (the debug
/// lines go to whichever stream the subscriber writes to).
fn solve(stem: &str, opts: &[&str]) -> (SolveReport, String) {
    let json = tmp_path(stem, "json");
    let sol = tmp_path(stem, "sol");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_pounce"));
    cmd.env("RUST_LOG", "pounce::algorithm=debug")
        .arg("--no-options-file")
        .arg(fixture(stem))
        .arg("--sol-output")
        .arg(&sol)
        .arg("--json-output")
        .arg(&json);
    for o in opts {
        cmd.arg(o);
    }
    let out = cmd.output().expect("spawn pounce");
    let log = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let text = std::fs::read_to_string(&json)
        .unwrap_or_else(|e| panic!("no report for {stem} @ {opts:?} ({e}); log:\n{log}"));
    let _ = std::fs::remove_file(&json);
    let _ = std::fs::remove_file(&sol);
    (
        serde_json::from_str(&text).expect("parse SolveReport JSON"),
        log,
    )
}

/// The certify branch: the re-anchor turns a blocked check into a certificate.
/// The audit re-solve is off so the iteration count is the base solve's own.
#[test]
fn reanchor_certifies_and_stops_earlier() {
    let stem = "scale_audit_bound_active";
    let (on, log_on) = solve(stem, &["solve_quality_audit=no"]);
    let (off, log_off) = solve(stem, &["solve_quality_audit=no", "slack_reanchor=no"]);

    assert!(
        log_on.contains(CERTIFIED),
        "{stem}: fixture no longer reaches the certify branch; log:\n{log_on}"
    );
    assert!(
        !log_off.contains("gh#1366"),
        "{stem}: slack_reanchor=no must disable the re-anchor; log:\n{log_off}"
    );
    for (r, what) in [(&on, "on"), (&off, "off")] {
        assert_eq!(
            r.solution.status,
            ApplicationReturnStatus::SolveSucceeded,
            "{stem} ({what})"
        );
    }
    assert!(
        on.statistics.iteration_count < off.statistics.iteration_count,
        "{stem}: re-anchor must certify earlier: on={} off={}",
        on.statistics.iteration_count,
        off.statistics.iteration_count
    );
    let scale = 1.0_f64.max(off.solution.objective.abs());
    assert!(
        (on.solution.objective - off.solution.objective).abs() <= 1e-6 * scale,
        "{stem}: same optimum expected: on={} off={}",
        on.solution.objective,
        off.solution.objective
    );
}

/// The `(before, after)` `nlp_err` pairs of every rejected re-anchor in `log`.
fn rejected_moves(log: &str) -> Vec<(f64, f64)> {
    log.lines()
        .filter(|l| l.contains(RESTORED) && l.contains("does not certify"))
        .filter_map(|l| {
            let tail = &l[l.find("(nlp_err ")? + "(nlp_err ".len()..];
            let tail = &tail[..tail.find(')')?];
            let (a, b) = tail.split_once(" -> ")?;
            Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
        })
        .collect()
}

/// The restore branch: a probe that does not certify must leave no trace.
#[test]
fn uncertified_reanchor_restores_the_iterate() {
    let stem = "nonconvex_qcqp";
    let (on, log_on) = solve(stem, &[]);
    let (off, _) = solve(stem, &["slack_reanchor=no"]);

    assert!(
        log_on.contains(RESTORED),
        "{stem}: fixture no longer reaches the restore branch; log:\n{log_on}"
    );
    assert!(
        !log_on.contains(CERTIFIED),
        "{stem}: fixture now certifies, so it no longer tests restoring; log:\n{log_on}"
    );
    assert_eq!(on.solution.status, off.solution.status, "{stem}: status");
    assert_eq!(
        on.statistics.iteration_count, off.statistics.iteration_count,
        "{stem}: iterations"
    );
    assert_eq!(
        on.solution.objective.to_bits(),
        off.solution.objective.to_bits(),
        "{stem}: a restored iterate must reproduce the run bit for bit"
    );
    // Checked after the comparison, so a missing restore is reported as
    // such. Without a rejected move that changed the iterate's error, keeping
    // the move and restoring it are indistinguishable, and the comparison
    // above could not have failed.
    let moves = rejected_moves(&log_on);
    assert!(
        moves.iter().any(|(a, b)| a != b),
        "{stem}: every rejected re-anchor is a no-op ({moves:?}), so this test \
         cannot see a missing restore; log:\n{log_on}"
    );
}

/// A run that enters restoration is unchanged by the option. This checks
/// that the outer-loop probes around restoration leave no trace; it cannot
/// see whether restoration's inner solve re-anchors (see the module doc).
#[test]
fn restoration_run_is_unchanged_by_the_option() {
    let stem = "issue1042_nonfinite_w_handback";
    let (on, _) = solve(stem, &[]);
    let (off, _) = solve(stem, &["slack_reanchor=no"]);

    assert!(
        off.statistics.restoration_calls > 0,
        "{stem}: fixture no longer enters restoration, so it tests nothing"
    );
    assert_eq!(on.solution.status, off.solution.status, "{stem}: status");
    assert_eq!(
        on.statistics.iteration_count, off.statistics.iteration_count,
        "{stem}: iterations"
    );
    assert_eq!(
        on.statistics.restoration_inner_iters, off.statistics.restoration_inner_iters,
        "{stem}: restoration inner iterations"
    );
    assert_eq!(
        on.solution.objective.to_bits(),
        off.solution.objective.to_bits(),
        "{stem}: objective"
    );
}
