//! The CLI printed "Optimal Solution Found." at a point violating the rows of
//! these two infeasible LPs. See `pounce-convex/tests/presolve_pin_outside_box.rs`
//! for the models and the cause. The planner at fault is shared with the NLP
//! arm's opt-in `presolve_linear_eq_reduction`, which is the last route here.

use std::process::Command;

fn run(model: &str, args: &[&str]) -> String {
    let path = format!(
        "{}/tests/data/presolve_pin_outside_box_{model}.nl",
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

#[test]
fn infeasible_lps_are_reported_infeasible_on_every_route() {
    for model in ["two_rows", "discarded_trigger"] {
        for args in [
            &[][..],
            &["solver_selection=qp-ipm"],
            &["solver_selection=qp-active-set"],
            &[
                "solver_selection=nlp",
                "presolve=yes",
                "presolve_linear_eq_reduction=yes",
            ],
        ] {
            let text = run(model, args);
            assert!(
                text.contains("EXIT: Converged to a point of local infeasibility"),
                "{model} {args:?}: {text}"
            );
        }
    }
}

/// The planner is reached on the NLP route, and it is what finds the conflict.
#[test]
fn the_nlp_reduction_stands_down_on_the_contradiction() {
    let text = run(
        "two_rows",
        &[
            "solver_selection=nlp",
            "presolve=yes",
            "presolve_linear_eq_reduction=yes",
        ],
    );
    assert!(
        text.contains("found the equality system contradictory"),
        "{text}"
    );
}
