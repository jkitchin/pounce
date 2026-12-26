//! An inertia count that is right by chance is no reason to accept a step
//! (gh #1460).
//!
//! WHAT WENT WRONG. `eigena2` stopped at the acceptable level or solved to
//! tolerance depending on the order its constraints are listed in: 29 of 200
//! random orders stopped short, where Ipopt solves all 200. Near the solution
//! about 50 pivots of the KKT matrix are at rounding level. The gh#540 trust
//! test looked at them only when the negative count was wrong. When the noise
//! happened to give the expected 55, the factor was accepted and the step ran
//! off along a direction the matrix does not determine (length 14, right after
//! one of length 2.5e-7).
//!
//! THE RULE BRANCHES and each test reaches one branch.
//!
//! - A noise match is refused when the step has almost no curvature, which
//!   `eigena2` needs.
//! - It is accepted when the step has curvature. Refusing every noise match
//!   also passes the first test, but `square_flowsheet_resto` on the L-BFGS leg
//!   then needs six attempts and 14,339 iterations instead of one attempt and
//!   314 on x86_64. The second test is for that, and counts the rule's verdicts
//!   in the debug log, since that fixture's trajectory differs on arm64.
//! - It is accepted when the step is flat but the barrier supplies the
//!   curvature it has (gh#1462). The third test is for that.
//!
//! Two narrower mistakes are caught elsewhere: refusing negative curvature by
//! `issue884_promotion_gate_reads_the_answer.rs`, and refusing steps in a
//! linear program by `issue_1183_fallback_keeps_the_better_answer.rs`.
//!
//! The first test counts failures over many orders, because which ones fail
//! depends on rounding, so on the CPU. On x86_64, 142 of 1000 orders failed
//! before the fix and 2 after it. Those 2 meet no noise match: their inertia
//! is right and the reduced Hessian is almost singular, which is another
//! problem. Of the 96 orders used here, 13 failed before and 1 after.

use std::path::{Path, PathBuf};
use std::process::Command;

use pounce_cli::solve_report::SolveReport;
use pounce_nlp::return_codes::ApplicationReturnStatus;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn solve(model: &Path, dir: &Path, extra: &[&str]) -> SolveReport {
    let stem = model.file_stem().unwrap().to_str().unwrap();
    let json = dir.join(format!("{stem}.json"));
    let out = Command::new(env!("CARGO_BIN_EXE_pounce"))
        .arg(model)
        .arg(dir.join(format!("{stem}.sol")))
        .arg("--json-output")
        .arg(&json)
        .args(extra)
        .output()
        .expect("spawn pounce");
    let text = std::fs::read_to_string(&json)
        .unwrap_or_else(|e| panic!("{e}: {}", String::from_utf8_lossy(&out.stdout)));
    serde_json::from_str(&text).expect("parse report")
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("pounce_issue1460_{name}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create scratch directory");
    dir
}

/// `model` with its constraints listed in a random order. Only the `C`, `J`
/// and `r` segments depend on it; all constraints are nonlinear equalities,
/// so any order is a valid `.nl` file.
fn shuffled_rows(model: &str, seed: u64) -> String {
    let lines: Vec<&str> = model.lines().collect();
    let m: usize = lines[1].split_whitespace().nth(1).unwrap().parse().unwrap();
    let is_header = |l: &str| {
        let mut c = l.chars();
        c.next().is_some_and(|k| "CJGOxrbkd".contains(k))
            && c.next().is_none_or(|d| d.is_ascii_digit())
    };
    let mut segments: Vec<Vec<&str>> = Vec::new();
    for &line in &lines[10..] {
        if is_header(line) {
            segments.push(Vec::new());
        }
        segments.last_mut().unwrap().push(line);
    }

    // Fisher-Yates with a linear congruential generator.
    let mut order: Vec<usize> = (0..m).collect();
    let mut state = seed;
    for i in (1..m).rev() {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        order.swap(i, (state >> 33) as usize % (i + 1));
    }

    let index = |s: &[&str]| -> usize {
        let word = s[0].split_whitespace().next().unwrap();
        word[1..].parse().unwrap()
    };
    let mut out: Vec<String> = lines[..10].iter().map(|l| l.to_string()).collect();
    for kind in ["C", "O", "x", "r", "b", "k", "J", "G"] {
        let of_kind: Vec<&Vec<&str>> = segments.iter().filter(|s| s[0].starts_with(kind)).collect();
        match kind {
            "C" | "J" => {
                assert_eq!(of_kind.len(), m);
                for (new, &old) in order.iter().enumerate() {
                    let s = of_kind.iter().find(|s| index(s) == old).unwrap();
                    let tail = s[0].trim_start_matches(|c: char| c.is_ascii_alphanumeric());
                    out.push(format!("{kind}{new}{tail}"));
                    out.extend(s[1..].iter().map(|l| l.to_string()));
                }
            }
            "r" => {
                let s = of_kind[0];
                assert_eq!(s.len(), m + 1);
                out.push(s[0].to_string());
                out.extend(order.iter().map(|&old| s[1 + old].to_string()));
            }
            _ => out.extend(of_kind.iter().flat_map(|s| s.iter().map(|l| l.to_string()))),
        }
    }
    assert_eq!(out.len(), lines.len(), "a segment was lost or repeated");
    out.join("\n") + "\n"
}

#[test]
fn eigena2_rarely_depends_on_the_order_of_its_constraints() {
    let model = std::fs::read_to_string(fixture("eigena2.nl")).expect("read eigena2");
    let dir = scratch("orders");
    let seeds: Vec<u64> = (1..=96).collect();
    let failures: Vec<String> = std::thread::scope(|scope| {
        let workers: Vec<_> = seeds
            .chunks(24)
            .map(|chunk| {
                let (model, dir) = (&model, &dir);
                scope.spawn(move || {
                    let mut failures = Vec::new();
                    for &seed in chunk {
                        let path = dir.join(format!("order{seed}.nl"));
                        std::fs::write(&path, shuffled_rows(model, seed)).expect("write model");
                        let r = solve(&path, dir, &[]);
                        let (s, obj) = (r.solution.status, r.solution.objective);
                        if s != ApplicationReturnStatus::SolveSucceeded || (obj - 82.5).abs() > 1e-6
                        {
                            failures.push(format!("order {seed}: {s:?}, objective {obj}"));
                        }
                    }
                    failures
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|w| w.join().unwrap())
            .collect()
    });
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        failures.len() <= 3,
        "{} of 96 orders:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// The rule's verdicts on this fixture, read from its debug log rather than
/// from the trajectory, because the trajectory depends on the CPU. On x86_64
/// the first attempt solves in 314 iterations. On arm64 it already ran to
/// `max_iter` before gh#1460 and is rescued by the second-opinion ladder, so
/// asserting on attempts or iterations failed there with the rule correct.
/// Measured on arm64: 529 noise matches, all of them accepted. Refusing every
/// noise match refuses all 835 that the solve then meets.
#[test]
fn a_noise_match_with_a_sound_step_is_still_accepted() {
    let dir = scratch("accept");
    let model = fixture("square_flowsheet_resto.nl");
    let out = Command::new(env!("CARGO_BIN_EXE_pounce"))
        .arg(&model)
        .arg(dir.join("square_flowsheet_resto.sol"))
        .arg("hessian_approximation=limited-memory")
        .env("RUST_LOG", "pounce::kkt=debug")
        .env("NO_COLOR", "1")
        .output()
        .expect("spawn pounce");
    let _ = std::fs::remove_dir_all(&dir);
    let log = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let accepted = log
        .matches("the inertia match is noise but the step has curvature")
        .count();
    let refused = log
        .matches("the inertia match is noise and the step has no curvature")
        .count();
    // The fixture has to reach the branch, or this test says nothing about it.
    assert!(
        accepted > 0,
        "no noise match was accepted ({refused} refused)"
    );
    // Most of those steps are sound. A rule that refuses them all has
    // `accepted == 0`.
    assert!(
        10 * refused < accepted,
        "{refused} noise matches refused against {accepted} accepted"
    );
}

/// gh#1462: MacMPEC's `ex9.1.8` is linear except for its complementarity
/// pairs, so the Hessian along its flat steps is tiny but not zero, and the
/// rule refused steps that the barrier determines. Which steps meet a noise
/// match depends on rounding, so this counts over 40 starts that differ by
/// 1e-12. On x86_64, 14 of them stopped at the acceptable level when the
/// barrier was not looked at, 3 without the rule, and none now.
#[test]
fn a_flat_step_that_the_barrier_determines_is_accepted() {
    let dir = scratch("barrier");
    let model = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures_mpcc/ex9_1_8.nl");
    let failures: Vec<String> = (0..40)
        .filter_map(|k| {
            let push = format!("bound_push={}", 0.01 * (1.0 + f64::from(k) * 1e-12));
            let r = solve(&model, &dir, &[&push]);
            let (s, obj) = (r.solution.status, r.solution.objective);
            let ok = s == ApplicationReturnStatus::SolveSucceeded && (obj + 3.25).abs() <= 1e-6;
            (!ok).then(|| format!("{push}: {s:?}, objective {obj}"))
        })
        .collect();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        failures.len() <= 4,
        "{} of 40 starts:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
