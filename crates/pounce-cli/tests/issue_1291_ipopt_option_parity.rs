//! gh#1291 items 1 and 2, on the reporter's model (the repository fixture
//! `batch_reactor_radau_n50.nl`, 450 variables, 398 constraints).
//!
//! 1. Five registered `alpha_for_y` values ran as `primal`, bit for bit:
//!    `min-dual-infeas`, `safer-min-dual-infeas`, `primal-and-full`,
//!    `dual-and-full` and `acceptor`. Each now has its own rule (or, for
//!    `acceptor`, the refusal upstream gives it).
//! 2. `mu_target` only floored the monotone μ. Under monotone the solve
//!    reached the barrier solution and could not stop there, ending
//!    `Search_Direction_Becomes_Too_Small` (16 iterations) where Ipopt returns
//!    `Solve_Succeeded` (13); under adaptive it was ignored outright.
//!
//! Measured at the fix against Ipopt 3.14 (MUMPS, from the issue):
//!
//! | options                               | Ipopt | before    | after |
//! |---------------------------------------|------:|----------:|------:|
//! | `alpha_for_y=min-dual-infeas`         | 12    | 17 (=primal) | 12 |
//! | `alpha_for_y=safer-min-dual-infeas`   | 12    | 17 (=primal) | 12 |
//! | `alpha_for_y=dual-and-full`           | 15    | 17 (=primal) | 15 |
//! | `alpha_for_y=primal-and-full`         | 17    | 17 (=primal) | 17 |
//! | `mu_strategy=monotone mu_target=1e-3` | 13 ok | 16 fail   | 13 ok |
//! | `mu_strategy=adaptive mu_target=1e-3` | 8     | 9 (ignored) | 8 |
//!
//! With `min-dual-infeas` each iteration also cost a second evaluation of the
//! Jacobian and gradient until the #1292 review (25 for 12 iterations; 13 now,
//! as Ipopt's container sharing gives).
//!
//! The tests assert what is not platform-sensitive: that each rule takes its
//! own path, and the statuses and the barrier solution of item 2. The
//! iteration counts above are the measurement, not the assertion.
use std::path::PathBuf;
use std::process::Command;

/// A private copy of the model per run: the CLI writes `<stem>.sol` beside
/// the model, which must not overwrite the fixture's checked-in `.sol`.
fn model() -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let mut src = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    src.push("tests/data/batch_reactor_radau_n50.nl");
    let dir = std::env::temp_dir().join(format!(
        "pounce_gh1291_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let dst = dir.join("model.nl");
    std::fs::copy(&src, &dst).unwrap();
    dst
}

struct Run {
    code: Option<i32>,
    stdout: String,
    stderr: String,
}

fn run(opts: &[&str]) -> Run {
    let nl = model();
    let out = Command::new(env!("CARGO_BIN_EXE_pounce"))
        .arg(&nl)
        .arg("linear_solver=feral")
        .args(opts)
        .output()
        .expect("run pounce");
    let _ = std::fs::remove_dir_all(nl.parent().unwrap());
    Run {
        code: out.status.code(),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

/// The per-iteration table rows: equal rows mean bit-identical iterates.
fn iteration_rows(stdout: &str) -> Vec<&str> {
    stdout
        .lines()
        .filter(|l| {
            let mut w = l.split_whitespace();
            matches!(
                (w.next(), w.next()),
                (Some(it), Some(obj))
                    if it.trim_end_matches(['r', 'w']).parse::<u32>().is_ok()
                        && obj.parse::<f64>().is_ok()
            )
        })
        .collect()
}

fn summary_value(stdout: &str, label: &str) -> f64 {
    let line = stdout
        .lines()
        .find(|l| l.starts_with(label))
        .unwrap_or_else(|| panic!("no `{label}` line in:\n{stdout}"));
    line.split_whitespace().last().unwrap().parse().unwrap()
}

#[test]
fn every_alpha_for_y_value_runs_its_own_rule() {
    let primal = run(&["alpha_for_y=primal"]);
    assert!(primal.stdout.contains("EXIT: Optimal Solution Found"));
    let primal_rows = iteration_rows(&primal.stdout);
    assert!(primal_rows.len() > 5, "{}", primal.stdout);
    let f_star = summary_value(&primal.stdout, "Objective");

    // `primal-and-full` reaches the same iterates as `primal` on this model
    // (as it does under Ipopt: both 17) -- the primal step never falls under
    // the default `alpha_for_y_tol = 10` before convergence. With the
    // threshold raised past every step it must take the full step at once.
    for (opts, differs) in [
        (&["alpha_for_y=min-dual-infeas"][..], true),
        (&["alpha_for_y=safer-min-dual-infeas"][..], true),
        (&["alpha_for_y=dual-and-full"][..], true),
        (&["alpha_for_y=primal-and-full"][..], false),
        (
            &["alpha_for_y=primal-and-full", "alpha_for_y_tol=1e30"][..],
            true,
        ),
    ] {
        let r = run(opts);
        assert!(
            r.stdout.contains("EXIT: Optimal Solution Found"),
            "{opts:?}:\n{}\n{}",
            r.stdout,
            r.stderr
        );
        let f = summary_value(&r.stdout, "Objective");
        assert!((f - f_star).abs() < 1e-7, "{opts:?}: {f} vs {f_star}");
        // No step on this model backtracks (`primal`: 17 iterations, 18
        // evaluations), so one evaluation per iterate is all a rule may cost.
        // The dual-infeasibility rules once deep-copied `x` into their probe
        // trial, which re-evaluated the Jacobian at a point already evaluated:
        // 25 evaluations for 12 iterations (#1292 review item 7).
        let iters = summary_value(&r.stdout, "Number of Iterations");
        let jac = summary_value(
            &r.stdout,
            "Number of equality constraint Jacobian evaluations",
        );
        assert_eq!(
            jac,
            iters + 1.0,
            "{opts:?}: {iters} iterations, {jac} Jacobians"
        );
        assert_eq!(
            iteration_rows(&r.stdout) != primal_rows,
            differs,
            "{opts:?}: expected the run to {} `primal`'s",
            if differs { "differ from" } else { "match" }
        );
    }
    // `primal-and-full` with an infinite threshold is `full`.
    let full = run(&["alpha_for_y=full"]);
    let paf = run(&["alpha_for_y=primal-and-full", "alpha_for_y_tol=1e30"]);
    assert_eq!(iteration_rows(&full.stdout), iteration_rows(&paf.stdout));
}

#[test]
fn alpha_for_y_acceptor_is_refused() {
    let r = run(&["alpha_for_y=acceptor"]);
    assert_eq!(r.code, Some(2), "{}\n{}", r.stdout, r.stderr);
    assert!(r.stderr.contains("issues/1291"), "{}", r.stderr);
}

/// `mu_target` defines the termination test against the barrier problem for
/// that μ, under either strategy. The barrier solution's objective is
/// `-0.7247118...` (Ipopt: `-0.7247118729` monotone, `-0.7247118745`
/// adaptive); the NLP optimum is `-0.7278984851`.
#[test]
fn mu_target_stops_at_the_barrier_solution() {
    for strategy in ["monotone", "adaptive"] {
        let r = run(&[&format!("mu_strategy={strategy}"), "mu_target=1e-3"]);
        assert!(
            r.stdout.contains("EXIT: Optimal Solution Found"),
            "{strategy}:\n{}",
            r.stdout
        );
        let f = summary_value(&r.stdout, "Objective");
        assert!((f - -0.72471187).abs() < 1e-7, "{strategy}: {f}");
        // Complementarity is reported against zero, as upstream reports it,
        // so it reads `mu_target`; the NLP error is measured against it.
        let compl = summary_value(&r.stdout, "Complementarity");
        assert!((compl - 1e-3).abs() < 1e-8, "{strategy}: {compl}");
        let err = summary_value(&r.stdout, "Overall NLP error");
        assert!(err < 1e-8, "{strategy}: {err}");
    }
    // `mu_target = 0` (the default) is untouched: the adaptive solve goes to
    // the NLP optimum, iterate for iterate.
    let a = run(&["mu_strategy=adaptive"]);
    let b = run(&["mu_strategy=adaptive", "mu_target=0"]);
    assert_eq!(iteration_rows(&a.stdout), iteration_rows(&b.stdout));
    let f = summary_value(&a.stdout, "Objective");
    assert!((f - -0.72789849).abs() < 1e-7, "{f}");
}
