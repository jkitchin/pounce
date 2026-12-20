//! gh#965: `feral_num_threads` reaches the FERAL backend on every engine the
//! CLI routes to, and wins over `POUNCE_FERAL_NUM_THREADS`.
//!
//! The convex drivers build FERAL from the environment, so an option mapped
//! only in `feral_config_from_options` is accepted and ignored there. Results
//! are bit-identical at every thread count, so the answer cannot show that;
//! the backend's `pounce::linsol` debug line can.

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use pounce_cli::solve_report::SolveReport;

const ENV: &str = "POUNCE_FERAL_NUM_THREADS";

struct Run {
    engine: String,
    objective: f64,
    /// Every distinct count a FERAL backend was given.
    counts: Vec<usize>,
}

fn run(fixture: &str, env: Option<&str>, args: &[&str]) -> Run {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("pounce_feral_nt_{}_{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("scratch dir");
    let src = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(fixture);
    std::fs::copy(&src, dir.join("m.nl")).expect("copy fixture");
    let mut cmd = Command::new(PathBuf::from(env!("CARGO_BIN_EXE_pounce")));
    cmd.current_dir(&dir)
        .env_remove(ENV)
        .env("RUST_LOG", "pounce::linsol=debug")
        .env("NO_COLOR", "1")
        .args(["m.nl", "--json-output", "r.json", "print_level=0"])
        .args(args);
    if let Some(e) = env {
        cmd.env(ENV, e);
    }
    let out = cmd.output().expect("run pounce");
    let log = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let mut counts: Vec<usize> = log
        .lines()
        .filter(|l| l.contains("FERAL thread count requested"))
        .map(|l| {
            let tail = l.split("num_threads=").nth(1).expect("num_threads field");
            let digits: String = tail.chars().take_while(char::is_ascii_digit).collect();
            digits.parse().expect("thread count")
        })
        .collect();
    counts.sort_unstable();
    counts.dedup();
    let json = std::fs::read_to_string(dir.join("r.json")).expect("json report");
    let report: SolveReport = serde_json::from_str(&json).expect("deserialize SolveReport");
    let _ = std::fs::remove_dir_all(&dir);
    Run {
        engine: report.solution.engine,
        objective: report.solution.objective,
        counts,
    }
}

/// One fixture per construction site: the NLP arm, the convex QP IPM, the
/// active-set QP, and the conic arm, whose convexity check at dispatch also
/// factors.
const LEGS: &[(&str, &str, &[&str])] = &[
    ("csfi2.nl", "nlp", &[]),
    ("lp_degen2.nl", "cvx-qp", &[]),
    (
        "convex_qp.nl",
        "qp-active-set",
        &["solver_selection=qp-active-set"],
    ),
    ("airport.nl", "cvx-qcqp", &[]),
];

#[test]
fn the_option_reaches_every_engine_and_beats_the_environment() {
    for &(fixture, engine, base) in LEGS {
        let with = |opt: &'static str| [base, &[opt]].concat();
        let default = run(fixture, None, base);
        assert_eq!(default.engine, engine, "{fixture} changed engine");
        assert_eq!(default.counts, [0], "{fixture}: default");

        let one = run(fixture, None, &with("feral_num_threads=1"));
        assert_eq!(one.counts, [1], "{fixture}: option");
        let three = run(fixture, Some("2"), &with("feral_num_threads=3"));
        assert_eq!(three.counts, [3], "{fixture}: option over variable");
        let zero = run(fixture, Some("2"), &with("feral_num_threads=0"));
        assert_eq!(zero.counts, [0], "{fixture}: explicit 0 over variable");
        let env = run(fixture, Some("2"), base);
        assert_eq!(env.counts, [2], "{fixture}: variable alone");

        for r in [one, three, zero, env] {
            assert_eq!(r.engine, engine);
            assert_eq!(
                r.objective.to_bits(),
                default.objective.to_bits(),
                "{fixture}: the thread count changed the answer"
            );
        }
    }
}
