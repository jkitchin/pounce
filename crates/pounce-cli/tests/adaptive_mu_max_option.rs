//! `mu_max` caps μ under `mu_strategy=adaptive`.
//!
//! The option was read, forwarded to the strategy, and then reset to "unset"
//! by the strategy's own `initialize`, so setting it changed nothing. The
//! check is on the `lg(mu)` column, not the status: every one of these runs
//! solved while the option was ignored.

use std::path::PathBuf;
use std::process::Command;

fn solve(tag: &str, extra: &[&str]) -> (String, Vec<f64>) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join("pump_network_h148_brf0.nl");
    let sol = std::env::temp_dir().join(format!("pounce_mu_max_{}_{tag}.sol", std::process::id()));
    let out = Command::new(env!("CARGO_BIN_EXE_pounce"))
        .arg(path)
        .arg("--sol-output")
        .arg(&sol)
        .args([
            "--no-options-file",
            "solver_selection=nlp",
            "mu_strategy=adaptive",
            "second_opinion=off",
            "print_level=5",
        ])
        .args(extra)
        .output()
        .expect("pounce runs");
    let _ = std::fs::remove_file(&sol);
    let text =
        String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr);
    // Ordinary iterations only (`12`, not `12r`), and not iteration 0,
    // which prints the placeholder μ.
    let lg_mu = text
        .lines()
        .filter_map(|l| {
            let f: Vec<&str> = l.split_whitespace().collect();
            (f.len() >= 9 && f[0].parse::<u32>().is_ok_and(|it| it > 0))
                .then(|| f[4].parse().ok())
                .flatten()
        })
        .collect();
    (text, lg_mu)
}

fn max(v: &[f64]) -> f64 {
    v.iter().copied().fold(f64::NEG_INFINITY, f64::max)
}

#[test]
fn mu_max_caps_mu_for_every_oracle() {
    for oracle in ["quality-function", "loqo", "probing"] {
        let opt = format!("mu_oracle={oracle}");
        let (free_text, free) = solve(&format!("{oracle}_free"), &[&opt]);
        assert!(
            max(&free) > -2.0,
            "{oracle}: the cap below would not bind: {free_text}"
        );
        let (text, capped) = solve(&format!("{oracle}_cap"), &[&opt, "mu_max=1e-3"]);
        assert!(!capped.is_empty(), "{oracle}: {text}");
        assert!(max(&capped) <= -3.0, "{oracle}: {text}");
    }
}

/// A cap below `mu_min` is an empty band, which `clamp` panics on.
#[test]
fn mu_max_below_mu_min_does_not_panic() {
    for oracle in ["quality-function", "loqo", "probing"] {
        let (text, _) = solve(
            &format!("{oracle}_tiny"),
            &[
                &format!("mu_oracle={oracle}"),
                "mu_max=1e-15",
                "max_iter=30",
            ],
        );
        assert!(!text.contains("panicked"), "{oracle}: {text}");
        assert!(text.contains("EXIT:"), "{oracle}: {text}");
    }
}
