//! gh#1454: with `mu_target` above `tol / kappa_d` (`1e-3` at the defaults) a
//! problem with a one-sided bound could not terminate.
//!
//! The Newton system solves for a gradient of the Lagrangian that carries the
//! `kappa_d · mu` damping term on every variable or slack with only one limit.
//! The termination test measured the gradient without it, so at the barrier
//! solution the dual infeasibility read exactly `kappa_d · mu_target` and
//! stayed there: `Search_Direction_Becomes_Too_Small`. Ipopt 3.14 does the
//! same (same status and iteration counts), so what is asserted here is a
//! deliberate deviation from it. gh#1291 is the complementarity half.
//!
//! Two more ways μ itself missed a positive `mu_target` are covered below:
//! the adaptive strategy's fixed mode went under it, and the monotone one
//! never climbed to it from a smaller `mu_init`.
//!
//! The model is `min c·(x − a)²` with one limit, on the variable or on a row
//! `d(x) = x`, whose barrier solution has a closed form. The two-sided cases
//! have no damping term and solved before; they are here because they take the
//! other branch, not as evidence for the fix.
use std::process::Command;

/// `.nl` bound/range line for `lo <= x <= hi`.
fn range_line(lo: Option<f64>, hi: Option<f64>) -> String {
    match (lo, hi) {
        (Some(l), Some(u)) => format!("0 {l} {u}"),
        (None, Some(u)) => format!("1 {u}"),
        (Some(l), None) => format!("2 {l}"),
        (None, None) => "3".to_string(),
    }
}

/// `min c·(x − a)²` from `x0`, with the limits on the variable, or on a row
/// `d(x) = x` when `on_row`.
struct Model {
    name: &'static str,
    a: f64,
    c: f64,
    x0: f64,
    lo: Option<f64>,
    hi: Option<f64>,
    on_row: bool,
}

impl Model {
    fn nl(&self) -> String {
        let m = usize::from(self.on_row);
        let limits = range_line(self.lo, self.hi);
        let (con, ranges, bounds, jac) = if self.on_row {
            ("C0\nn0\n", format!("r\n{limits}\n"), "3", "J0 1\n0 1\n")
        } else {
            ("", String::new(), limits.as_str(), "")
        };
        format!(
            "g3 1 1 0\n 1 {m} 1 0 0\n 0 1\n 0 0\n 0 1 0\n 0 0 0 1\n 0 0 0 0 0\n \
             {m} 1\n 0 0\n 0 0 0 0 0\n{con}O0 0\no2\nn{}\no5\no0\nv0\nn{}\nn2\n\
             x1\n0 {}\n{ranges}b\n{bounds}\nk0\n{jac}G0 1\n0 0\n",
            self.c, -self.a, self.x0
        )
    }

    /// `x` at the solution of the barrier problem for `mu`, damping term
    /// included, by bisection on its (increasing) derivative.
    fn barrier_solution(&self, mu: f64) -> f64 {
        let kappa_d = 1e-5;
        let deriv = |x: f64| {
            let mut g = 2.0 * self.c * (x - self.a);
            if let Some(l) = self.lo {
                g -= mu / (x - l);
            }
            if let Some(u) = self.hi {
                g += mu / (u - x);
            }
            match (self.lo, self.hi) {
                (Some(_), None) => g + kappa_d * mu,
                (None, Some(_)) => g - kappa_d * mu,
                _ => g,
            }
        };
        let (mut l, mut u) = (self.lo.unwrap_or(-10.0), self.hi.unwrap_or(10.0));
        for _ in 0..200 {
            let mid = 0.5 * (l + u);
            if deriv(mid) < 0.0 { l = mid } else { u = mid }
        }
        0.5 * (l + u)
    }

    fn solve(&self, opts: &[&str]) -> Run {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "pounce_gh1454_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let nl = dir.join("model.nl");
        std::fs::write(&nl, self.nl()).unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_pounce"))
            .arg(&nl)
            .args(["solver_selection=nlp", "linear_solver=feral"])
            .args(["bound_relax_factor=0", "nlp_scaling_method=none"])
            .args(opts)
            .output()
            .expect("run pounce");
        let _ = std::fs::remove_dir_all(&dir);
        Run {
            label: format!("{} {opts:?}", self.name),
            stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        }
    }
}

struct Run {
    label: String,
    stdout: String,
}

impl Run {
    fn optimal(&self) -> bool {
        self.stdout.contains("EXIT: Optimal Solution Found")
    }

    /// The unscaled column of a summary line.
    fn value(&self, line: &str) -> f64 {
        self.stdout
            .lines()
            .find(|l| l.starts_with(line))
            .unwrap_or_else(|| panic!("{}: no `{line}` in:\n{}", self.label, self.stdout))
            .split_whitespace()
            .last()
            .unwrap()
            .parse()
            .unwrap()
    }
}

/// One limit, both sides, on `x` and on a slack, with the optimum of the
/// original problem inside the limit and beyond it.
fn one_sided() -> Vec<Model> {
    let mut v = Vec::new();
    for on_row in [false, true] {
        for (name, a, x0, lo, hi) in [
            ("lower, inactive", 1.0, 0.5, Some(0.0), None),
            ("lower, active", -1.0, 0.5, Some(0.0), None),
            ("upper, inactive", -1.0, -0.5, None, Some(0.0)),
            ("upper, active", 1.0, -0.5, None, Some(0.0)),
        ] {
            let c = 1.0;
            v.push(Model {
                name,
                a,
                c,
                x0,
                lo,
                hi,
                on_row,
            });
        }
    }
    v
}

/// Both limits, on `x` and on a slack: no damping term.
fn two_sided() -> Vec<Model> {
    [false, true]
        .into_iter()
        .map(|on_row| Model {
            name: "two-sided",
            a: 1.0,
            c: 1.0,
            x0: 0.5,
            lo: Some(0.0),
            hi: Some(3.0),
            on_row,
        })
        .collect()
}

#[test]
fn one_sided_limits_stop_at_the_barrier_solution() {
    // Below, just above and well above `tol / kappa_d = 1e-3`.
    for mu_target in [5e-4, 2e-3, 1e-2, 0.1] {
        for m in one_sided() {
            let r = m.solve(&[&format!("mu_target={mu_target}")]);
            assert!(r.optimal(), "{}:\n{}", r.label, r.stdout);
            let x = m.barrier_solution(mu_target);
            let (f, want) = (r.value("Objective"), m.c * (x - m.a).powi(2));
            assert!((f - want).abs() < 2e-8, "{}: {f} vs {want}", r.label);
            // The error the test was judged on has no floor left in it; the
            // reported dual infeasibility is still the undamped gradient, as
            // Ipopt reports it.
            let err = r.value("Overall NLP error");
            assert!(err <= 1e-8, "{}: {err}", r.label);
            let du = r.value("Dual infeasibility");
            let floor = 1e-5 * mu_target;
            assert!((du - floor).abs() < 1e-8, "{}: {du} vs {floor}", r.label);
        }
    }
}

/// `kappa_d = 0` has no damping term and always stopped here, so it is the
/// oracle for how long the damped solve should take: it used to run on for
/// extra iterations at the solution until the step underflowed.
#[test]
fn damping_does_not_cost_iterations() {
    for m in one_sided() {
        let iters = |kappa_d: &str| {
            let r = m.solve(&["mu_target=1e-2", kappa_d]);
            assert!(r.optimal(), "{}:\n{}", r.label, r.stdout);
            r.value("Number of Iterations")
        };
        assert_eq!(iters("kappa_d=1e-5"), iters("kappa_d=0"), "{}", m.name);
    }
}

/// Under the adaptive strategy the fixed mode had no `mu_target` floor, so
/// whichever solve left free mode near the barrier solution went on to the
/// `mu = 0` optimum and ended `Search_Direction_Becomes_Too_Small` there. Not
/// a damping defect: two-sided limits and `kappa_d = 0` did it as well.
/// Ipopt 3.14 does the same, so this too is a deliberate deviation.
#[test]
fn adaptive_mu_stops_at_the_barrier_solution() {
    for mu_target in [1e-6, 1e-4, 1e-3, 1e-2, 0.1, 0.5] {
        for m in one_sided().into_iter().chain(two_sided()) {
            for kappa_d in ["kappa_d=1e-5", "kappa_d=0"] {
                let target = format!("mu_target={mu_target}");
                let r = m.solve(&[&target, kappa_d, "mu_strategy=adaptive"]);
                assert!(r.optimal(), "{}:\n{}", r.label, r.stdout);
                let compl = r.value("Complementarity");
                assert!((compl - mu_target).abs() < 1e-7, "{}: {compl}", r.label);
                let x = m.barrier_solution(mu_target);
                let (f, want) = (r.value("Objective"), m.c * (x - m.a).powi(2));
                assert!((f - want).abs() < 1e-6, "{}: {f} vs {want}", r.label);
            }
        }
    }
}

/// `mu_target` above `mu_init` (0.1). The monotone strategy held μ at
/// `mu_init`, on a barrier problem the test does not accept; Ipopt raises it.
#[test]
fn monotone_mu_is_raised_to_a_target_above_mu_init() {
    for m in one_sided().into_iter().chain(two_sided()) {
        for opts in [
            ["mu_target=0.5", "mu_init=0.1"],
            ["mu_target=1e-2", "mu_init=1e-6"],
        ] {
            let r = m.solve(&opts);
            assert!(r.optimal(), "{}:\n{}", r.label, r.stdout);
            let mu: f64 = opts[0].trim_start_matches("mu_target=").parse().unwrap();
            let x = m.barrier_solution(mu);
            let (f, want) = (r.value("Objective"), m.c * (x - m.a).powi(2));
            assert!((f - want).abs() < 1e-6, "{}: {f} vs {want}", r.label);
        }
    }
}

/// The damping term scales with the objective factor like the rest of the
/// gradient, in the strict test's scaled space and in the unscaled gates.
#[test]
fn a_scaled_objective_stops_at_the_barrier_solution() {
    let m = Model {
        name: "lower, inactive, scaled",
        a: 1.0,
        c: 1e4,
        x0: 0.5,
        lo: Some(0.0),
        hi: None,
        on_row: false,
    };
    for df in ["obj_scaling_factor=1e-2", "obj_scaling_factor=1e2"] {
        let r = m.solve(&["mu_target=1e-2", df]);
        assert!(r.optimal(), "{}:\n{}", r.label, r.stdout);
    }
    // The gate on the unscaled dual infeasibility reads the damped one too:
    // `kappa_d · mu_target / 1e-2 = 1e-5` would fail this `dual_inf_tol`.
    let r = m.solve(&[
        "mu_target=1e-2",
        "obj_scaling_factor=1e-2",
        "dual_inf_tol=1e-6",
        "dual_inf_scale_kappa=0",
    ]);
    assert!(r.optimal(), "{}:\n{}", r.label, r.stdout);
    let du = r.value("Dual infeasibility");
    assert!(du > 1e-6, "{}: {du} must exceed dual_inf_tol", r.label);
}

/// The acceptable-level gate asks the same question. `tol` is out of reach,
/// so only that gate can stop the solve: on the aggregate KKT error in the
/// first run, and on the unscaled dual infeasibility against its own
/// tolerance in the second.
#[test]
fn the_acceptable_level_gate_stops_there_too() {
    for m in one_sided() {
        for opts in [
            ["acceptable_tol=1e-8", "acceptable_dual_inf_tol=1e10"],
            ["acceptable_tol=1e-6", "acceptable_dual_inf_tol=1e-8"],
        ] {
            let mut all = vec!["mu_target=1e-2", "tol=1e-30", "acceptable_iter=1"];
            all.push("second_opinion=single-trajectory");
            all.extend(opts);
            let r = m.solve(&all);
            assert!(
                r.stdout.contains("EXIT: Solved To Acceptable Level"),
                "{}:\n{}",
                r.label,
                r.stdout
            );
        }
    }
}

/// No damping term, on either of the two branches that have none.
#[test]
fn two_sided_limits_and_the_default_target_are_unchanged() {
    for m in two_sided() {
        let r = m.solve(&["mu_target=1e-2"]);
        assert!(r.optimal(), "{}:\n{}", r.label, r.stdout);
        let want = (m.barrier_solution(1e-2) - m.a).powi(2);
        let f = r.value("Objective");
        assert!((f - want).abs() < 1e-8, "{}: {f} vs {want}", r.label);
        assert!(r.value("Dual infeasibility") < 1e-8, "{}", r.stdout);
    }
    // At `mu_target = 0` the KKT error still counts the undamped gradient.
    for m in one_sided() {
        let r = m.solve(&["mu_target=0"]);
        assert!(r.optimal(), "{}:\n{}", r.label, r.stdout);
        assert!(r.value("Dual infeasibility") <= 1e-8, "{}", r.stdout);
        let err = r.value("Overall NLP error");
        let max = ["Dual inf", "Constraint viol", "Complementarity"]
            .map(|l| r.value(l))
            .into_iter()
            .fold(0.0, f64::max);
        assert_eq!(err, max, "{}", r.label);
    }
}
