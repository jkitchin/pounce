//! `overdetermined_fallback` end to end: what the CLI writes for a model with
//! more equality rows than free variables.
//!
//! The point the `.sol` and the JSON report carry comes from the converged
//! iterate, and under the l1 penalty that iterate has the penalty's slacks in
//! it. `l1_exact_penalty_barrier=yes` wrote 14 values for a 4-variable model,
//! which AMPL and Pyomo read by position. So each fixture is checked for the
//! number of values as well as for the answer.

use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

struct Run {
    status: String,
    report: Value,
    /// The `.sol`'s primal block, and its dual block's length.
    x: Vec<f64>,
    n_duals: usize,
    /// The `sens_sol_state_1` suffix, empty if there is none.
    sens: Vec<f64>,
    /// Entries of the per-variable suffixes whose index is not a variable.
    past_the_end: usize,
}

fn run(fixture: &str, options: &[&str]) -> Run {
    let nl = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(fixture);
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "pounce_overdetermined_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let (sol, json) = (dir.join("m.sol"), dir.join("m.json"));
    let out = Command::new(env!("CARGO_BIN_EXE_pounce"))
        .args([nl.as_path(), sol.as_path(), Path::new("--json-output")])
        .arg(&json)
        .args(options)
        .output()
        .unwrap();
    assert!(out.status.code().is_some(), "{out:?}");
    let report: Value = serde_json::from_slice(&std::fs::read(&json).unwrap()).unwrap();
    let text = std::fs::read_to_string(&sol).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    let mut lines = text.lines().skip_while(|l| *l != "Options").skip(1);
    let mut count = || lines.next().unwrap().trim().parse::<usize>().unwrap();
    let options = count();
    for _ in 0..options {
        count();
    }
    let (_m, n_duals, _n, n_x) = (count(), count(), count(), count());
    let values: Vec<f64> = lines
        .by_ref()
        .take(n_duals + n_x)
        .map(|l| l.trim().parse().unwrap())
        .collect();
    // `suffix <kind> <entries> ...`, the name, then `<index> <value>` lines.
    let (mut sens, mut past_the_end) = (Vec::new(), 0);
    while let Some(line) = lines.next() {
        let Some(header) = line.strip_prefix("suffix ") else {
            continue;
        };
        let head: Vec<usize> = header.split(' ').map(|w| w.parse().unwrap()).collect();
        let name = lines.next().unwrap();
        for entry in lines.by_ref().take(head[1]) {
            let (index, value) = entry.split_once(' ').unwrap();
            // The low two bits are the kind; 0 is a variable's.
            past_the_end += usize::from(head[0] & 3 == 0 && index.parse::<usize>().unwrap() >= n_x);
            if name == "sens_sol_state_1" {
                sens.push(value.parse().unwrap());
            }
        }
    }
    Run {
        status: report["solution"]["status"].as_str().unwrap().to_string(),
        report,
        x: values[n_duals..].to_vec(),
        n_duals,
        sens,
        past_the_end,
    }
}

fn close(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-5)
}

/// Fixture, rows, the point, the status, the step that gets it. The linear one
/// is `min x·y` on `x + y = 2` written three times: convex, it would go to the
/// QP engine and never reach the gate.
const FIXTURES: [(&str, usize, [f64; 2], &str, &str); 3] = [
    (
        "overdetermined_linear.nl",
        3,
        [10.0, -8.0],
        "SolveSucceeded",
        "redundant linear rows",
    ),
    (
        "overdetermined_penalty.nl",
        4,
        [1.216, 0.912],
        "SolveSucceeded",
        "l1 exact penalty",
    ),
    (
        "overdetermined_widened.nl",
        3,
        [-2.132, 1.19],
        "SolvedToAcceptableLevel",
        "widening",
    ),
];

#[test]
fn each_step_writes_the_models_own_point() {
    for (fixture, m, point, status, step) in FIXTURES {
        let r = run(fixture, &[]);
        assert_eq!(r.status, status, "{fixture}");
        assert!(close(&r.x, &point), "{fixture}: {:?}", r.x);
        assert_eq!(r.n_duals, m, "{fixture}");
        let x: Vec<f64> = serde_json::from_value(r.report["solution"]["x"].clone()).unwrap();
        assert!(close(&x, &r.x), "{fixture}: the report has {x:?}");
        let warnings = r.report["statistics"]["warnings"].to_string();
        assert!(warnings.contains(step), "{fixture}: {warnings}");
    }
}

#[test]
fn off_refuses_as_ipopt_does() {
    for (fixture, ..) in FIXTURES {
        let r = run(fixture, &["overdetermined_fallback=no"]);
        assert_eq!(r.status, "NotEnoughDegreesOfFreedom", "{fixture}");
    }
}

#[test]
fn the_penalty_mode_itself_writes_no_slacks() {
    for (fixture, m, point) in [
        ("overdetermined_linear.nl", 3, [10.0, -8.0]),
        ("overdetermined_penalty.nl", 4, [1.216, 0.912]),
    ] {
        let r = run(fixture, &["l1_exact_penalty_barrier=yes"]);
        assert_eq!(r.status, "SolveSucceeded", "{fixture}");
        assert!(close(&r.x, &point), "{fixture}: {:?}", r.x);
        assert_eq!(r.n_duals, m, "{fixture}");
        assert_eq!(
            r.past_the_end, 0,
            "{fixture}: a suffix names a variable the model lacks"
        );
    }
}

/// The step itself was right all along; only its length was wrong. It must
/// still be written, and agree with the ordinary solve's.
#[test]
fn the_penalty_mode_keeps_the_sensitivity_step() {
    let ordinary = run("parametric.nl", &[]);
    let penalized = run("parametric.nl", &["l1_exact_penalty_barrier=yes"]);
    assert_eq!(ordinary.sens.len(), 5);
    assert!(
        close(&ordinary.sens, &penalized.sens),
        "{:?} {:?}",
        ordinary.sens,
        penalized.sens
    );
    assert_eq!(penalized.past_the_end, 0);
}

/// The six models of the GEKKO benchmark suite that POUNCE refused
/// (`fixtures/README-overdetermined.md`). `orth_d3m6_pl` has other local
/// minima than its best known 0.7071, so only a bound is asked of it.
#[test]
fn the_benchmark_models_that_were_refused() {
    let solved = |name: &str, n: usize, step: &str| {
        let r = run(&format!("overdetermined_{name}.nl"), &[]);
        assert_eq!(r.status, "SolveSucceeded", "{name}");
        assert_eq!(r.x.len(), n, "{name}");
        let warnings = r.report["statistics"]["warnings"].to_string();
        assert!(warnings.contains(step), "{name}: {warnings}");
        let violation = &r.report["statistics"]["final_declared_constr_viol"];
        assert!(violation.as_f64().unwrap() < 1e-7, "{name}: {violation}");
        r.report["solution"]["objective"].as_f64().unwrap()
    };
    let near = |found: f64, best: f64| (found - best).abs() < 1e-5 * best.abs().max(1.0);
    assert!(near(solved("ex9_2_8", 4, "redundant linear rows"), 1.5));
    for (name, n) in [
        ("pooling_foulds3stp", 832),
        ("pooling_foulds4stp", 832),
        ("pooling_foulds5stp", 704),
    ] {
        assert!(near(solved(name, n, "l1 exact penalty"), -8.0), "{name}");
    }
    let orth = solved("orth_d3m6_pl", 42, "l1 exact penalty");
    assert!(orth > std::f64::consts::FRAC_1_SQRT_2 - 1e-5);
}

/// No step reaches a feasible point of `lewispol` from its start (it has one,
/// with objective 3). It is refused as it was before, and nothing is reported
/// as an answer.
#[test]
fn a_model_no_step_solves_has_no_point() {
    let r = run("overdetermined_lewispol.nl", &[]);
    assert_eq!(r.status, "NotEnoughDegreesOfFreedom");
    assert!(r.report["solution"].get("x").is_none_or(Value::is_null));
    // A `.sol` has to have its primal block: it holds what it always did.
    let off = run(
        "overdetermined_lewispol.nl",
        &["overdetermined_fallback=no"],
    );
    assert_eq!((off.x, off.n_duals), (r.x, r.n_duals));
}
