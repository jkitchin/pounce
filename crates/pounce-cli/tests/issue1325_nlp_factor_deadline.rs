//! gh#1325: `max_wall_time` reaches FERAL on the NLP path.
//!
//! Only the convex arm installed `pounce_feral::factor_deadline`, so an NLP
//! solve started every factorization however late in the budget: FERAL's
//! symbolic analysis was never interrupted, and a cached pattern's numeric
//! factor started even after the deadline had passed. Now `optimize_tnlp`
//! installs the deadline, and the backend refuses to start any factorization
//! once it has passed.
//!
//! feral 0.26 (feral#257) makes the numeric factorization poll the same
//! deadline, so a factorization that is already running stops too. That is
//! tested at the backend, in `pounce-feral/tests/issue1325_numeric_interrupt.rs`:
//! a model whose factorization is long enough to show it is slow to build
//! through the `.nl` reader.

use std::path::PathBuf;
use std::process::Command;

use pounce_cli::solve_report::SolveReport;
use pounce_nlp::return_codes::ApplicationReturnStatus;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

/// Run `model` with `options`, returning the JSON report and the console log.
fn run(model: &str, tag: &str, options: &[&str]) -> (SolveReport, String) {
    let json = std::env::temp_dir().join(format!(
        "pounce-issue1325-{}-{model}-{tag}.json",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&json);
    let out = Command::new(env!("CARGO_BIN_EXE_pounce"))
        .arg(fixture(&format!("{model}.nl")))
        .arg("--no-sol")
        .arg("--json-output")
        .arg(&json)
        .args(options)
        .env("NO_COLOR", "1")
        .env_remove("POUNCE_FERAL_REPORT_SYMBOLIC")
        .env_remove("POUNCE_FERAL_MAX_FACTOR_BYTES")
        .output()
        .expect("pounce runs");
    let log = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let report = std::fs::read_to_string(&json)
        .unwrap_or_else(|e| panic!("{model}: no JSON report ({e})\n{log}"));
    let _ = std::fs::remove_file(&json);
    (
        serde_json::from_str(&report).expect("parse JSON report"),
        log,
    )
}

/// A budget that has already run out when the first KKT is factored stops the
/// NLP solve before FERAL does any work on it, and the solve reports the time
/// limit. Before the fix every one of these factorizations ran.
#[test]
fn an_nlp_starts_no_factorization_past_its_deadline() {
    for model in ["hs13_bigstart", "deb7"] {
        let (r, log) = run(model, "spent", &["max_wall_time=1e-9"]);
        assert_eq!(
            r.solution.status,
            ApplicationReturnStatus::MaximumWallTimeExceeded,
            "{model}\n{log}"
        );
        assert_eq!(r.solution.engine, "nlp", "{model}: the NLP arm");
        assert!(
            log.contains("FERAL factorization not started: the wall-clock deadline passed"),
            "{model}: the deadline reached FERAL\n{log}"
        );
    }
}

/// An armed deadline that does not pass changes nothing: the same status,
/// iterations, objective and point, to the bit, as with no limit at all.
#[test]
fn an_unexpired_nlp_deadline_is_bit_identical_to_none() {
    for model in ["hs13_bigstart", "deb7"] {
        let (free, _) = run(model, "free", &[]);
        let (armed, log) = run(model, "armed", &["max_wall_time=1e5"]);
        assert!(
            !log.contains("FERAL factorization not started"),
            "{model}\n{log}"
        );
        assert_eq!(free.solution.status, armed.solution.status, "{model}");
        assert_eq!(free.solution.engine, armed.solution.engine, "{model}");
        assert_eq!(
            free.statistics.iteration_count, armed.statistics.iteration_count,
            "{model}"
        );
        assert_eq!(
            free.solution.objective.to_bits(),
            armed.solution.objective.to_bits(),
            "{model}"
        );
        assert_eq!(free.solution.x.len(), armed.solution.x.len(), "{model}");
        assert!(
            free.solution
                .x
                .iter()
                .zip(&armed.solution.x)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "{model}: the point moved"
        );
    }
}
