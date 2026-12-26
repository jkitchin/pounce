//! gh#1461: `mu_target > 0` must not reach a convex engine.
//!
//! The option asks for the solution of the barrier problem at that value.
//! `resolve_solver` looks at the problem class and `solver_selection` only,
//! so an LP, convex QP or convex QCQP went to `pounce-convex`, which does not
//! read it, and the optimum of the *original* problem came back as
//! `SolveSucceeded`. Under `auto` such a model now goes to the NLP interior
//! point; a convex engine forced by name is refused, as it is for a negative
//! `obj_scaling_factor`, because it would answer a different question.
//!
//! One model per class, since the convex dispatch has a separate arm for the
//! QCQP. Each has a barrier solution that bisection gives independently of
//! the solver, `kappa_d` damping included, and `mu = 0.1` puts it far enough
//! from the optimum that the two cannot be confused.
//!
//! The option was also dropped in silence wherever an active-set method gives
//! the answer, on any class of model: `algorithm=active-set-sqp`, and the
//! `crossover` and `ipm_sqp_handover` steps that replace the interior point's
//! iterate. Those runs still report the optimum and now say so. The fourth
//! model classifies NLP, which the convex ones cannot stand in for.

use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

const KAPPA_D: f64 = 1e-5;
const MU: f64 = 0.1;

/// Costs of the issue's LP.
const C: [f64; 6] = [1.0, 2.0, 0.5, 3.0, 1.5, 0.75];

struct Model {
    name: &'static str,
    nl: String,
    /// `x` at the optimum of the original problem.
    optimum: Vec<f64>,
    /// `x` at the solution of the barrier problem at [`MU`].
    barrier: Vec<f64>,
}

/// Root of the increasing function `g` on `(lo, hi)`.
fn root(mut lo: f64, mut hi: f64, g: impl Fn(f64) -> f64) -> f64 {
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if g(mid) < 0.0 { lo = mid } else { hi = mid }
    }
    0.5 * (lo + hi)
}

/// `min c·x  s.t.  sum(x) = 1, x >= 0`, with `0.01·sin(x_0)` added to the
/// objective when `sin`, which makes the model classify NLP.
fn simplex_nl(c: &[f64], sin: bool) -> String {
    let n = c.len();
    let lines = |f: &dyn Fn(usize) -> String| (0..n).map(f).collect::<String>();
    let (k, obj) = if sin {
        (1, "o2\nn0.01\no41\nv0\n")
    } else {
        (0, "n0\n")
    };
    format!(
        "g3 1 1 0\n {n} 1 1 0 1\n 0 {k}\n 0 0\n 0 {k} 0\n 0 0 0 1\n 0 0 0 0 0\n {n} {n}\n \
         0 0\n 0 0 0 0 0\nC0\nn0\nO0 0\n{obj}x{n}\n{}r\n4 1\nb\n{}k{}\n{}J0 {n}\n{}G0 {n}\n{}",
        lines(&|i| format!("{i} 0.2\n")),
        lines(&|_| "2 0\n".to_string()),
        n - 1,
        (1..n).map(|i| format!("{i}\n")).collect::<String>(),
        lines(&|i| format!("{i} 1\n")),
        lines(&|i| format!("{i} {}\n", c[i])),
    )
}

/// The issue's LP, or that LP plus `0.01·sin(x_0)`. The barrier solution is
/// `x_i = mu / (c_i + kappa_d mu + lam)`, `c_0` gaining `0.01·cos(x_0)` in the
/// second, with `lam` the root of `sum(x) = 1`. The optimum is `e_3` in both.
fn simplex(name: &'static str, sin: bool) -> Model {
    let x_of = |lam: f64| {
        let mut x = C.map(|c| MU / (c + KAPPA_D * MU + lam));
        if sin {
            x[0] = root(0.0, 1.0, |x| {
                x * (C[0] + 0.01 * x.cos() + KAPPA_D * MU + lam) - MU
            });
        }
        x
    };
    let lam = root(-0.45, 1e3, |lam| 1.0 - x_of(lam).iter().sum::<f64>());
    let mut optimum = vec![0.0; C.len()];
    optimum[2] = 1.0;
    Model {
        name,
        nl: simplex_nl(&C, sin),
        optimum,
        barrier: x_of(lam).to_vec(),
    }
}

fn lp() -> Model {
    simplex("lp", false)
}

fn nlp() -> Model {
    simplex("nlp", true)
}

/// `min (x + 1)^2  s.t.  x >= 0`.
fn qp() -> Model {
    Model {
        name: "qp",
        nl: "g3 1 1 0\n 1 0 1 0 0\n 0 1\n 0 0\n 0 1 0\n 0 0 0 1\n 0 0 0 0 0\n 0 1\n 0 0\n \
             0 0 0 0 0\nO0 0\no5\no0\nv0\nn1\nn2\nx1\n0 0.5\nb\n2 0\nk0\nG0 1\n0 0\n"
            .to_string(),
        optimum: vec![0.0],
        barrier: vec![root(1e-300, 10.0, |x| {
            2.0 * (x + 1.0) - MU / x + KAPPA_D * MU
        })],
    }
}

/// `min x + y  s.t.  x^2 + y^2 <= 1`. By symmetry `x = y = t`.
fn qcqp() -> Model {
    let edge = -0.5f64.sqrt();
    let t = root(edge, 0.0, |t| {
        2.0 + 4.0 * MU * t / (1.0 - 2.0 * t * t) - 4.0 * KAPPA_D * MU * t
    });
    Model {
        name: "qcqp",
        nl: "g3 1 1 0\n 2 1 1 0 0\n 1 0\n 0 0\n 2 0 0\n 0 0 0 1\n 0 0 0 0 0\n 2 2\n 0 0\n \
             0 0 0 0 0\nC0\no0\no5\nv0\nn2\no5\nv1\nn2\nO0 0\nn0\nx2\n0 0.1\n1 0.1\nr\n1 1\n\
             b\n3\n3\nk1\n1\nJ0 2\n0 0\n1 0\nG0 2\n0 1\n1 1\n"
            .to_string(),
        optimum: vec![edge; 2],
        barrier: vec![t; 2],
    }
}

struct Run {
    code: Option<i32>,
    stderr: String,
    /// The JSON report; `Null` when the run wrote none.
    report: serde_json::Value,
}

impl Run {
    fn engine(&self) -> &str {
        self.report["solution"]["engine"].as_str().unwrap_or("")
    }

    fn assert_solved_at(&self, want: &[f64], tol: f64, what: &str) {
        let s = &self.report["solution"];
        assert_eq!(self.code, Some(0), "{what}: {}", self.stderr);
        assert_eq!(s["status"], "SolveSucceeded", "{what}");
        let x: Vec<f64> = s["x"]
            .as_array()
            .unwrap_or_else(|| panic!("{what}: no x in {s}"))
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        assert_eq!(x.len(), want.len(), "{what}");
        for (got, want_i) in x.iter().zip(want) {
            assert!((got - want_i).abs() < tol, "{what}: {x:?} vs {want:?}");
        }
    }
}

fn run(m: &Model, opts: &[&str]) -> Run {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "pounce_gh1461_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let nl = dir.join("model.nl");
    std::fs::write(&nl, &m.nl).unwrap();
    let json = dir.join("report.json");
    let out = Command::new(env!("CARGO_BIN_EXE_pounce"))
        .arg(&nl)
        .args(["--no-sol", "--json-detail", "full", "--json-output"])
        .arg(&json)
        .args(["linear_solver=feral", "bound_relax_factor=0"])
        .args(opts)
        .output()
        .expect("run pounce");
    let report = std::fs::read_to_string(&json)
        .ok()
        .map(|s| serde_json::from_str(&s).expect("report is JSON"))
        .unwrap_or_default();
    let _ = std::fs::remove_dir_all(&dir);
    Run {
        code: out.status.code(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        report,
    }
}

/// The engine each class gets when nothing keeps it off the convex path.
fn models() -> [(Model, &'static str); 3] {
    [(lp(), "cvx-qp"), (qp(), "cvx-qp"), (qcqp(), "cvx-qcqp")]
}

#[test]
fn auto_returns_the_barrier_solution() {
    let target = format!("mu_target={MU}");
    for (m, _) in models() {
        for strategy in ["mu_strategy=monotone", "mu_strategy=adaptive"] {
            let what = format!("{} {strategy}", m.name);
            let r = run(&m, &[&target, strategy]);
            r.assert_solved_at(&m.barrier, 1e-6, &what);
            assert_eq!(r.engine(), "nlp", "{what}");
            assert!(
                r.stderr
                    .contains("routing to the general NLP interior-point path"),
                "{what}: the reroute must say why: {}",
                r.stderr
            );
        }
    }
}

/// The interior point reads the option on a model that was never convex, and
/// there is nothing to say about it.
#[test]
fn the_nlp_class_model_is_solved_at_the_barrier_solution() {
    let m = nlp();
    let r = run(&m, &["mu_target=0.1"]);
    r.assert_solved_at(&m.barrier, 1e-6, m.name);
    assert_eq!(r.engine(), "nlp");
    assert!(!r.stderr.contains("mu_target"), "{}", r.stderr);
}

/// The control: `mu_target=0`, the default, spelled out or not, keeps the
/// convex engine and the optimum, and is never warned about. It also shows
/// that these models do classify convex, without which the first test would
/// pass on the unfixed code.
#[test]
fn a_zero_mu_target_keeps_the_convex_engine() {
    for (m, engine) in models() {
        for opts in [
            &[][..],
            &["mu_target=0"][..],
            &["mu_target=0", "algorithm=active-set-sqp"][..],
        ] {
            let what = format!("{} {opts:?}", m.name);
            let r = run(&m, opts);
            r.assert_solved_at(&m.optimum, 1e-4, &what);
            assert_eq!(r.engine(), engine, "{what}");
            assert!(!r.stderr.contains("mu_target"), "{what}: {}", r.stderr);
        }
    }
}

#[test]
fn a_forced_convex_engine_is_refused() {
    let lp = lp();
    for sel in ["lp-ipm", "qp-ipm", "socp", "qp-active-set"] {
        let selection = format!("solver_selection={sel}");
        let r = run(&lp, &["mu_target=0.1", &selection]);
        assert_eq!(r.code, Some(2), "{sel}: {}", r.stderr);
        assert!(
            r.stderr.contains("optimum of the original problem instead"),
            "{sel}: {}",
            r.stderr
        );
        // The refusal is about `mu_target`, not about the engine.
        let r = run(&lp, &["mu_target=0", &selection]);
        r.assert_solved_at(&lp.optimum, 1e-4, sel);
    }
}

/// The active-set SQP has no barrier parameter, so it answers with the
/// optimum on every route. On a convex model under `auto` a reroute would only
/// change the engine, so the convex one is kept. The warning first covered
/// that route alone, and the NLP-class model is on none of the convex ones.
#[test]
fn the_active_set_sqp_warns_on_every_route() {
    let convex = models().map(|(m, engine)| (m, engine, "auto"));
    let forced = models().map(|(m, _)| (m, "sqp-active-set", "nlp"));
    let general = [(nlp(), "sqp-active-set", "auto")];
    for (m, engine, sel) in convex.into_iter().chain(forced).chain(general) {
        let what = format!("{} solver_selection={sel}", m.name);
        let selection = format!("solver_selection={sel}");
        let r = run(
            &m,
            &["mu_target=0.1", "algorithm=active-set-sqp", &selection],
        );
        r.assert_solved_at(&m.optimum, 1e-4, &what);
        assert_eq!(r.engine(), engine, "{what}");
        assert!(
            r.stderr
                .contains("algorithm=active-set-sqp asks for the optimum"),
            "{what}: {}",
            r.stderr
        );
        assert!(!r.stderr.contains("unless"), "{what}: {}", r.stderr);
        assert!(!r.stderr.contains("routing to"), "{what}: {}", r.stderr);
    }
}

/// `crossover` and `ipm_sqp_handover` replace the barrier solution with an
/// active-set point when they accept one, so the warning is conditional. Both
/// accept here. (The handover declines at `mu_target=2`, which is not pinned:
/// it is a matter of tolerances.)
#[test]
fn a_step_that_replaces_the_barrier_solution_warns() {
    for m in [lp(), nlp()] {
        for opt in ["crossover=yes", "ipm_sqp_handover=yes"] {
            let what = format!("{} {opt}", m.name);
            let r = run(&m, &["mu_target=0.1", opt]);
            r.assert_solved_at(&m.optimum, 1e-4, &what);
            assert!(
                r.stderr.contains(&format!("{opt} asks for the optimum"))
                    && r.stderr.contains("unless the active-set step is declined"),
                "{what}: {}",
                r.stderr
            );
        }
    }
}

/// From `n + m = 5000` an SQP request starts from the interior point and hands
/// over, so its warning is conditional too. One iteration is enough to see it.
#[test]
fn a_large_sqp_request_warns_conditionally() {
    let c: Vec<f64> = (0..5000).map(|i| 1.0 + f64::from(i % 7)).collect();
    let m = Model {
        name: "large nlp",
        nl: simplex_nl(&c, true),
        optimum: Vec::new(),
        barrier: Vec::new(),
    };
    let r = run(
        &m,
        &["mu_target=0.1", "algorithm=active-set-sqp", "max_iter=1"],
    );
    assert!(
        r.stderr
            .contains("algorithm=active-set-sqp asks for the optimum")
            && r.stderr.contains("unless the active-set step is declined"),
        "{}",
        r.stderr
    );
}

/// `--minima` returns before the solver routing, so it warns on its own.
#[test]
fn a_minima_search_with_the_sqp_warns() {
    let sqp = "algorithm=active-set-sqp";
    let r = run(&nlp(), &["--minima", "multistart", "mu_target=0.1", sqp]);
    assert!(
        r.stderr.contains(&format!("{sqp} asks for the optimum")),
        "{}",
        r.stderr
    );
    let r = run(&nlp(), &["--minima", "multistart", sqp]);
    assert!(!r.stderr.contains("mu_target"), "{}", r.stderr);
}
