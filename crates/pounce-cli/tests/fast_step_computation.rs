//! `fast_step_computation=yes` skips the refinement of the search direction.
//! It skipped the solve too: from the second iteration on it handed back the
//! direction of the first one, and every model ended at `max_iter` or in a
//! failed restoration.

use std::path::PathBuf;
use std::process::Command;

fn solve(fixture: &str, extra: &[&str]) -> (String, u32) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(fixture);
    let sol = std::env::temp_dir().join(format!(
        "pounce_fast_step_{}_{fixture}_{}.sol",
        std::process::id(),
        extra.join("_").replace('=', "-")
    ));
    let out = Command::new(env!("CARGO_BIN_EXE_pounce"))
        .arg(path)
        .arg("--sol-output")
        .arg(&sol)
        .args([
            "--no-options-file",
            "solver_selection=nlp",
            // This arm's own verdict, not that of a rescue.
            "second_opinion=off",
            "mu_strategy_fallback=no",
        ])
        .args(extra)
        .output()
        .expect("pounce runs");
    let _ = std::fs::remove_file(&sol);
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    let its = text
        .lines()
        .find_map(|l| l.strip_prefix("Number of Iterations....: "))
        .and_then(|n| n.trim().parse().ok())
        .unwrap_or_else(|| panic!("no iteration count in {text}"));
    (text, its)
}

fn verdict(text: &str) -> &str {
    let at = text.find("EXIT: ").expect("an EXIT line");
    text[at..].lines().next().unwrap()
}

#[test]
fn fast_step_computation_solves_like_the_refined_step() {
    // Rows and bounds, no rows, and a model that goes through restoration.
    for (fixture, want) in [
        ("hs71_obj1e8.nl", "EXIT: Optimal Solution Found."),
        ("cute_palmer8e.nl", "EXIT: Optimal Solution Found."),
        (
            "issue981_wachter_biegler.nl",
            "EXIT: Converged to a point of local infeasibility.",
        ),
    ] {
        let (base, base_its) = solve(fixture, &[]);
        let (fast, fast_its) = solve(fixture, &["fast_step_computation=yes"]);
        assert!(verdict(&base).starts_with(want), "{fixture}: {base}");
        assert!(verdict(&fast).starts_with(want), "{fixture}: {fast}");
        assert!(
            fast_its <= base_its + 10,
            "{fixture}: {fast_its} iterations, {base_its} with refinement"
        );
    }
}
