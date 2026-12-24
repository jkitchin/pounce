//! gh#1437: the probing μ-oracle's iterate-quality guard requested a
//! restoration, restoration left the ratio it fired on in place, and the
//! guard asked again before any step was taken. Ten rounds of that ended the
//! solve as `Error_In_Step_Computation` or a false
//! `Infeasible_Problem_Detected`.
//!
//! The reported models (PGLib-OPF `case10000_goc`, `case30000_goc`) are tens
//! of MB, so these fixtures stand in for them, one per branch of the rule:
//!
//! * the first μ update, where `curr_mu` is only a placeholder: guard skipped;
//! * a restoration that did not cure the ratio: guard off from there on;
//! * a restoration that did: guard stays on, and is still what asked for it.
//!
//! Each test checks from the guard's own trace that its branch was taken.

use std::path::PathBuf;
use std::process::Command;

fn solve(fixture: &str, extra: &[&str]) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(fixture);
    let tag = extra.join("_").replace(['=', '-'], "_");
    let sol = std::env::temp_dir().join(format!(
        "pounce_gh1437_{}_{fixture}_{tag}.sol",
        std::process::id()
    ));
    let out = Command::new(env!("CARGO_BIN_EXE_pounce"))
        .arg(path)
        .arg("--sol-output")
        .arg(&sol)
        .args([
            "--no-options-file",
            "solver_selection=nlp",
            "mu_strategy=adaptive",
            "mu_oracle=probing",
            // The first trajectory's own verdict, not a rescue's.
            "second_opinion=off",
            "max_iter=400",
        ])
        .args(extra)
        .env("RUST_LOG", "pounce::mu=debug")
        .env("POUNCE_DBG_ORACLE", "1")
        .output()
        .expect("pounce runs");
    let _ = std::fs::remove_file(&sol);
    format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

const OPTIMAL: &str = "EXIT: Optimal Solution Found.";
const REQUEST: &str = "→ request_resto";
const GUARD_OFF: &str = "→ guard off";

/// Before the first μ is chosen the guard has nothing to compare against.
/// It used to fire at iteration 0 here and end `Restoration_Failed`.
#[test]
fn guard_does_not_fire_on_the_placeholder_mu() {
    let out = solve("presolve_overflow_feasible.nl", &[]);
    assert!(!out.contains(REQUEST), "{out}");
    assert!(out.contains(OPTIMAL), "{out}");
}

/// The reported loop. Both used to end `Error in step computation`.
#[test]
fn guard_turns_off_when_its_restoration_does_not_help() {
    for fixture in ["feasible_x0_sentinel_bound.nl", "scaled_feasible_a.nl"] {
        let out = solve(fixture, &[]);
        assert!(out.contains(REQUEST), "{fixture}: {out}");
        assert_eq!(out.matches(GUARD_OFF).count(), 1, "{fixture}: {out}");
        assert!(out.contains(OPTIMAL), "{fixture}: {out}");
    }
}

/// Skipping only the repeated request, or answering it with a LOQO step, let
/// the guard return one step later: 3000 iterations on this model.
#[test]
fn guard_does_not_come_back_a_step_later() {
    let out = solve(
        "qcqp_offset_ball_1d.nl",
        &["hessian_approximation=limited-memory"],
    );
    assert_eq!(out.matches(REQUEST).count(), 1, "{out}");
    assert_eq!(out.matches(GUARD_OFF).count(), 1, "{out}");
    assert!(out.contains(OPTIMAL), "{out}");
}

/// The other branch: one restoration cures the ratio, so the guard did its
/// job and stays on.
#[test]
fn guard_stays_on_when_its_restoration_helps() {
    let out = solve("linear_eq_collapsed_box.nl", &[]);
    assert_eq!(out.matches(REQUEST).count(), 1, "{out}");
    assert!(!out.contains(GUARD_OFF), "{out}");
    assert!(out.contains(OPTIMAL), "{out}");
}
