//! A declined re-solve must leave `linear_solver` describing the attempt
//! whose answer is returned.
//!
//! The mu-strategy fallback, the gh#884 dual-divergence retry and the gh#983
//! scale audit each solve again and, when they decline, put back the base
//! attempt's point and statistics. They did not put back the linear-solver
//! summary, so the report carried the discarded attempt's factorizations:
//! measured before the fix, 768 factorizations against 266 on `meyer3`, 610
//! against 41 on `scholtes4`, and the retry's own 32 against 121 on
//! `mu_fallback_point_floor`. Under `kkt_system=auto` the condensed block
//! then said the main phase condensed when the reported attempt had declined.
//!
//! The reference is the same model with the re-solve switched off, where
//! there is one attempt and nothing to mix. The second-opinion ladder already
//! restores the summary this way (`second_opinion_driver.rs`).

use std::path::PathBuf;
use std::process::Command;

fn solve(model: &str, opts: &[&str]) -> (serde_json::Value, String) {
    let tag = format!("{model}_{}", opts.join("_")).replace(['=', '.', '-'], "_");
    let dir = std::env::temp_dir().join(format!("pounce_declined_linsol_{tag}"));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let json = dir.join("report.json");
    let _ = std::fs::remove_file(&json);
    let out = Command::new(env!("CARGO_BIN_EXE_pounce"))
        .arg(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures")
                .join(model),
        )
        .arg("--no-sol")
        .arg("--json-output")
        .arg(&json)
        .args(opts)
        .output()
        .expect("spawn pounce");
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let text = std::fs::read_to_string(&json).expect("report written");
    (serde_json::from_str(&text).expect("report parses"), stdout)
}

fn factors(r: &serde_json::Value) -> (Option<u64>, Option<u64>) {
    let ls = &r["linear_solver"];
    (
        ls["n_factors"].as_u64(),
        ls["restoration"]["n_factors"].as_u64(),
    )
}

/// Solve with the re-solve on and off. The model must reach the declined
/// branch (`declined`), and both runs must then report the same answer and
/// the same factorizations.
fn same_as_one_attempt(
    model: &str,
    opts: &[&str],
    off: &str,
    declined: impl Fn(&serde_json::Value, &str) -> bool,
) {
    let (with, out) = solve(model, opts);
    assert!(
        declined(&with, &out),
        "{model}: this test is about a declined re-solve. stdout:\n{out}"
    );
    let mut single = opts.to_vec();
    single.push(off);
    let (one, _) = solve(model, &single);
    assert_eq!(
        with["statistics"]["iteration_count"], one["statistics"]["iteration_count"],
        "{model}: not the same base attempt"
    );
    assert!(
        factors(&one).0.is_some_and(|n| n > 0),
        "{model}: no summary"
    );
    assert_eq!(
        factors(&with),
        factors(&one),
        "{model}: the linear-solver summary includes the declined re-solve"
    );
}

#[test]
fn a_declined_scale_audit_leaves_the_base_summary() {
    for leg in [&[][..], &["hessian_approximation=limited-memory"][..]] {
        same_as_one_attempt(
            "scale_audit_retry_meyer3.nl",
            leg,
            "solve_quality_audit=no",
            |_, out| out.contains("gh#983 scale audit: declined"),
        );
    }
}

#[test]
fn a_declined_dual_divergence_retry_leaves_the_base_summary() {
    // The options of `issue884_promotion_gate_reads_the_answer.rs`.
    same_as_one_attempt(
        "mpcc_scholtes4_biactive.nl",
        &[
            "bound_relax_factor=0",
            "mu_strategy_fallback=no",
            "tol=1e-8",
        ],
        "dual_divergence_retry=no",
        |r, _| {
            let st = &r["statistics"];
            st["dual_divergence_signature"] == true && st["dual_divergence_retry_promoted"] == false
        },
    );
}

#[test]
fn a_kept_mu_strategy_fallback_leaves_the_base_summary() {
    same_as_one_attempt(
        "mu_fallback_point_floor.nl",
        &[],
        "mu_strategy_fallback=no",
        |r, _| r["statistics"]["mu_strategy_fallback"]["promoted"] == false,
    );
}
