//! A bounded LP whose feasible set is a thin wedge must not be reported
//! unbounded, and a genuinely unbounded thin cone must stay unbounded.
//!
//! `min −x₀` with `x₁ + ε·x₀ ≤ h`, `x ≥ 0` is bounded: `x₀* = h/ε`. Along
//! `d = (1, 0)` the row grows by `ε`, which sits inside the ray certificate's
//! `1e-7·‖d‖` slack for every `ε ≤ 1e-7`, so the IPM reported it
//! `DualInfeasible` at default options (found in review of gh#1034's fix,
//! PR #1361), and the active set did too at `ε = 1e-9` and under small
//! iteration caps. No slack-only rule separates this from a noisy genuine ray;
//! `active_set::ray_survives_cleaning` does, by projecting the ray onto the
//! constraints it leaves and asking whether it survives.
//!
//! The other branch is the mirror image, `x₁ − ε·x₀ ≤ h`: unbounded along
//! `(1, 0)` for every `ε`, and satisfied by that ray strictly (`Gd = −ε`), so
//! cleaning holds nothing and the verdict must stand at every `ε`.

use pounce_convex::{
    ActiveSetOverrides, QpOptions, QpProblem, QpSolution, QpStatus, Triplet, solve_qp_active_set,
    solve_qp_ipm,
};
use pounce_feral::FeralSolverInterface;
use pounce_linsol::SparseSymLinearSolverInterface;

fn backend() -> Box<dyn SparseSymLinearSolverInterface> {
    Box::new(FeralSolverInterface::new())
}

/// `sign = 1`: the bounded wedge; `sign = −1`: the unbounded cone.
fn lp(sign: f64, eps: f64, h: f64) -> QpProblem {
    QpProblem {
        n: 2,
        p_lower: vec![],
        c: vec![-1.0, 0.0],
        a: vec![],
        b: vec![],
        g: vec![Triplet::new(0, 1, 1.0), Triplet::new(0, 0, sign * eps)],
        h: vec![h],
        lb: vec![0.0, 0.0],
        ub: vec![f64::INFINITY, f64::INFINITY],
    }
}

/// Every engine and option set the defect was seen on.
fn solves(p: &QpProblem) -> Vec<(String, QpSolution)> {
    let mut out = vec![
        (
            "ipm".to_string(),
            solve_qp_ipm(p, &QpOptions::default(), backend),
        ),
        (
            "ipm direct".to_string(),
            solve_qp_ipm(
                p,
                &QpOptions {
                    use_hsde: false,
                    ..QpOptions::default()
                },
                backend,
            ),
        ),
    ];
    for max_iter in [2, 3, 5, QpOptions::default().max_iter] {
        let opts = QpOptions {
            max_iter,
            ..QpOptions::default()
        };
        let mut mk = backend;
        out.push((
            format!("active set, max_iter {max_iter}"),
            solve_qp_active_set(p, &opts, &ActiveSetOverrides::default(), &mut mk),
        ));
    }
    out
}

const EPS: [f64; 6] = [1e-7, 1e-8, 1e-9, 1e-10, 1e-12, 1e-14];

#[test]
fn a_thin_bounded_wedge_is_never_reported_unbounded() {
    for eps in EPS {
        for h in [1e-6, 1.0] {
            let opt = -h / eps;
            for (who, s) in solves(&lp(1.0, eps, h)) {
                assert_ne!(
                    s.status,
                    QpStatus::DualInfeasible,
                    "ε = {eps:e}, h = {h:e}, {who}: bounded (x₀* = {:e}) reported unbounded",
                    h / eps
                );
                // The objective is `1/ε`-sensitive to the row's slack: a slack
                // of `5e-10`, inside the feasibility tolerance, moves `x₀` by
                // `0.05` at `ε = 1e-8` (the active set under `max_iter 5`
                // stops at `−99.947`, as it did before this fix). So the check
                // is that a reported optimum is the right one, not its digits.
                if matches!(s.status, QpStatus::Optimal | QpStatus::OptimalInaccurate) {
                    assert!(
                        (s.obj - opt).abs() <= 1e-3 * opt.abs(),
                        "ε = {eps:e}, h = {h:e}, {who}: {:?} at {} vs {opt}",
                        s.status,
                        s.obj
                    );
                }
            }
        }
    }
}

#[test]
fn a_thin_unbounded_cone_stays_unbounded() {
    for eps in EPS.into_iter().chain([1e-6, 1e-3]) {
        for h in [0.0, 1e-6, 1.0] {
            for (who, s) in solves(&lp(-1.0, eps, h)) {
                assert_eq!(
                    s.status,
                    QpStatus::DualInfeasible,
                    "ε = {eps:e}, h = {h:e}, {who}: unbounded along (1, 0)"
                );
            }
        }
    }
}

// The rule's other branches: an equality row (always held), and a QP, whose
// cleaning also holds `Pw = 0` when `P` is PSD on the ray. Both wedges were
// `DualInfeasible` on the IPM before the fix (found in review of PR #1363).

/// `min −x₀ + ½·q·x₁²` with `x₁ + ε·x₀` `= 1` (`eq`) or `≤ 1`, `x ≥ 0`:
/// bounded at `x₀ = 1/ε, x₁ = 0`, objective `−1/ε`.
fn wedge(eps: f64, q: f64, eq: bool) -> QpProblem {
    let row = vec![Triplet::new(0, 1, 1.0), Triplet::new(0, 0, eps)];
    let (a, b, g, h) = if eq {
        (row, vec![1.0], vec![], vec![])
    } else {
        (vec![], vec![], row, vec![1.0])
    };
    QpProblem {
        n: 2,
        p_lower: if q == 0.0 {
            vec![]
        } else {
            vec![Triplet::new(1, 1, q)]
        },
        c: vec![-1.0, 0.0],
        a,
        b,
        g,
        h,
        lb: vec![0.0, 0.0],
        ub: vec![f64::INFINITY, f64::INFINITY],
    }
}

fn assert_bounded(p: &QpProblem, opt: f64, what: &str) {
    for (who, s) in solves(p) {
        assert_ne!(
            s.status,
            QpStatus::DualInfeasible,
            "{what}, {who}: bounded (optimum {opt:e}) reported unbounded"
        );
        if matches!(s.status, QpStatus::Optimal | QpStatus::OptimalInaccurate) {
            assert!(
                (s.obj - opt).abs() <= 1e-3 * opt.abs(),
                "{what}, {who}: {:?} at {} vs {opt}",
                s.status,
                s.obj
            );
        }
    }
}

#[test]
fn an_equality_row_wedge_is_never_reported_unbounded() {
    for eps in [1e-8, 1e-10, 1e-12] {
        assert_bounded(
            &wedge(eps, 0.0, true),
            -1.0 / eps,
            &format!("eq, ε = {eps:e}"),
        );
    }
}

#[test]
fn a_qp_wedge_is_never_reported_unbounded() {
    for eps in [1e-8, 1e-10, 1e-12] {
        assert_bounded(
            &wedge(eps, 1.0, false),
            -1.0 / eps,
            &format!("qp, ε = {eps:e}"),
        );
    }
}

/// `min −x₀ + ½x₁²` with `x₁ ≤ 1`, `x ≥ 0`: unbounded along `(1, 0)`, which
/// lies in `null(P)` and leaves nothing, so cleaning (with `Pw = 0` held)
/// must leave it standing.
#[test]
fn a_qp_ray_in_the_null_space_of_p_stays_unbounded() {
    let p = QpProblem {
        n: 2,
        p_lower: vec![Triplet::new(1, 1, 1.0)],
        c: vec![-1.0, 0.0],
        a: vec![],
        b: vec![],
        g: vec![Triplet::new(0, 1, 1.0)],
        h: vec![1.0],
        lb: vec![0.0, 0.0],
        ub: vec![f64::INFINITY, f64::INFINITY],
    };
    for (who, s) in solves(&p) {
        assert_eq!(
            s.status,
            QpStatus::DualInfeasible,
            "{who}: unbounded along (1, 0)"
        );
    }
}

/// The IPM's re-solve arm that stops short. On `x₁ + 1e-8·x₀ ≤ 1` the first
/// solve's withdrawn verdict rests at `x₀ ≈ 2.5e6`, and the direct driver's
/// re-solve reaches `x₀ ≈ 1e8` without converging. Its point is the one
/// reported: preferring the first solve's whenever the re-solve does not
/// settle (suggested in review of PR #1363) drops this one by a factor of 40.
#[test]
fn a_re_solve_that_stops_short_keeps_its_own_point() {
    let s = solve_qp_ipm(&lp(1.0, 1e-8, 1.0), &QpOptions::default(), backend);
    assert_ne!(s.status, QpStatus::DualInfeasible);
    assert!(
        s.obj <= -0.5e8,
        "reported a point at obj {} (optimum -1e8), not the re-solve's",
        s.obj
    );
}
