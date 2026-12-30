//! gh#1491: a square system that is infeasible by less than
//! `constr_viol_tol` is infeasible, not solved.
//!
//! The restoration phase ends a square problem as `Feasible Point Found` when
//! the violation is under `constr_viol_tol` (default `1e-4`), as Ipopt 3.14
//! does. `x^2 + y^2 = 2.00004, x = y` on `[0,1]^2` misses by `4e-5` at its
//! least-violated point and was reported solved on that rule alone, at
//! `tol=1e-8`. The verdict now also asks whether a step could still remove
//! the violation.
//!
//! What stops the violation differs per fixture, because the rule reads each
//! through a different term: the variable bounds, an inequality row (whose
//! slack has the bound), and a turning point of the function, where no bound
//! is involved and the Jacobian vanishes.
//!
//! The other side of the rule, a feasible system that stops between `tol` and
//! `constr_viol_tol` on round-off and must stay solved, is
//! `issue_1084_square_round_off_floor.rs`.

use std::path::PathBuf;
use std::process::Command;

const GAPS: [&str; 3] = [
    "issue_1491_gap_held_by_bounds.nl",
    "issue_1491_gap_held_by_row.nl",
    "issue_1491_gap_at_turning_point.nl",
];

/// The `.sol` file's `solve_result_num`.
fn solve(fixture: &str, extra: &[&str]) -> i64 {
    let nl = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(fixture);
    let tag = format!("{fixture}_{}", extra.join("_")).replace(['=', '-', '.'], "_");
    let sol = std::env::temp_dir().join(format!("pounce_i1491_{}_{tag}.sol", std::process::id()));
    let out = Command::new(env!("CARGO_BIN_EXE_pounce"))
        .arg(nl)
        .arg(&sol)
        .args(extra)
        .output()
        .expect("spawn pounce");
    let text = std::fs::read_to_string(&sol).unwrap_or_else(|_| {
        panic!(
            "{fixture} {extra:?} wrote no .sol:\n{}",
            String::from_utf8_lossy(&out.stdout)
        )
    });
    let _ = std::fs::remove_file(&sol);
    text.lines()
        .find_map(|l| l.strip_prefix("objno 0 "))
        .and_then(|c| c.trim().parse().ok())
        .expect("objno line")
}

#[test]
fn a_gap_below_constr_viol_tol_is_locally_infeasible() {
    for fixture in GAPS {
        for extra in [
            &[][..],
            &["tol=1e-6"],
            &["constr_viol_tol=1e-4"],
            &["hessian_approximation=limited-memory"],
        ] {
            assert_eq!(solve(fixture, extra), 200, "{fixture} {extra:?}");
        }
    }
}

/// A `constr_viol_tol` above the default is the author saying a violation of
/// this size is acceptable, so the point stays an answer (gh#508).
#[test]
fn a_widened_constr_viol_tol_still_accepts_the_point() {
    for fixture in GAPS {
        assert_eq!(solve(fixture, &["constr_viol_tol=1e-3"]), 2, "{fixture}");
    }
}
