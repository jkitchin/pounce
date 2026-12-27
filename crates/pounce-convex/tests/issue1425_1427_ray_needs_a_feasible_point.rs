//! gh#1425, gh#1427: a recession direction is unboundedness only if some point
//! is feasible. gh#1410 settled that on the cold interior-point path; the
//! active-set engine and the warm-started interior point still reported
//! `DualInfeasible` on infeasible models.
//!
//! Each route is run on an infeasible model with a ray (the verdict moves) and
//! on a feasible one with the same ray (it must not).

use pounce_convex::{
    ActiveSetOverrides, ActiveSetSession, Certificate, ConeSpec, HessianInertia, QpFactorization,
    QpOptions, QpProblem, QpStatus, QpWarmStart, Reuse, Triplet, certificate, solve_qp_active_set,
    solve_qp_active_set_inertia, solve_qp_ipm, solve_qp_ipm_warm, solve_socp_ipm,
    solve_socp_ipm_warm,
};
use pounce_feral::FeralSolverInterface;
use pounce_linsol::SparseSymLinearSolverInterface;

const INF: f64 = f64::INFINITY;

fn backend() -> Box<dyn SparseSymLinearSolverInterface> {
    Box::new(FeralSolverInterface::new())
}

fn triplets(rows: &[&[f64]]) -> Vec<Triplet> {
    let mut out = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        for (j, &v) in row.iter().enumerate() {
            if v != 0.0 {
                out.push(Triplet::new(i, j, v));
            }
        }
    }
    out
}

/// gh#1425's QP: `Σx ≤ cap`, `Σx ≥ 0`, `x₀ ≥ 2`, with `P` of rank one.
/// Infeasible for `cap < 0`, and unbounded along `null(P)` at `cap = 10`.
fn rank_one_qp(cap: f64) -> QpProblem {
    QpProblem {
        n: 3,
        p_lower: triplets(&[&[1.0], &[1.0, 1.0], &[-2.0, -2.0, 4.0]]),
        c: vec![-2.0, -1.0, -2.0],
        a: vec![],
        b: vec![],
        g: triplets(&[&[1.0, 1.0, 1.0], &[-1.0, -1.0, -1.0]]),
        h: vec![cap, 0.0],
        lb: vec![2.0, -INF, 0.0],
        ub: vec![INF; 3],
    }
}

/// gh#1427's LP: `min −w` over `u + v ≥ 2`, `u + v ≤ cap`, all `≥ 0`.
fn ray_lp(cap: f64) -> QpProblem {
    QpProblem {
        n: 3,
        p_lower: vec![],
        c: vec![0.0, 0.0, -1.0],
        a: vec![],
        b: vec![],
        g: triplets(&[&[-1.0, -1.0, 0.0], &[1.0, 1.0, 0.0]]),
        h: vec![-2.0, cap],
        lb: vec![0.0; 3],
        ub: vec![INF; 3],
    }
}

fn assert_farkas(name: &str, prob: &QpProblem, sol: &pounce_convex::QpSolution) {
    assert_eq!(sol.status, QpStatus::PrimalInfeasible, "{name}");
    match certificate(prob, &[], sol) {
        Some(Certificate::PrimalInfeasible(c)) => assert!(c.verified, "{name}: {c:?}"),
        other => panic!("{name}: {other:?}"),
    }
}

fn active_set(prob: &QpProblem) -> pounce_convex::QpSolution {
    solve_qp_active_set(
        prob,
        &QpOptions::default(),
        &ActiveSetOverrides::default(),
        &mut backend,
    )
}

#[test]
fn active_set_settles_feasibility() {
    let prob = rank_one_qp(-10.0);
    assert_farkas("rank-one QP", &prob, &active_set(&prob));

    // An empty row `0 ≤ −3` in place of the contradiction.
    let mut empty_row = rank_one_qp(0.0);
    empty_row.g = triplets(&[&[0.0; 3], &[-1.0, -1.0, -1.0]]);
    empty_row.h = vec![-3.0, 0.0];
    assert_eq!(active_set(&empty_row).status, QpStatus::PrimalInfeasible);
}

#[test]
fn active_set_keeps_a_genuine_unbounded_verdict() {
    // Drop the cap: `d = (0, 2, 1)` has `Pd = 0` and `cᵀd = −4`.
    let mut prob = rank_one_qp(0.0);
    prob.g = triplets(&[&[-1.0, -1.0, -1.0]]);
    prob.h = vec![0.0];
    assert_eq!(active_set(&prob).status, QpStatus::DualInfeasible);
}

/// Feasibility does not depend on `P`, so neither does the check.
#[test]
fn active_set_settles_an_indefinite_model() {
    for (cap, want) in [
        (1.0, QpStatus::PrimalInfeasible),
        (3.0, QpStatus::DualInfeasible),
    ] {
        let mut prob = ray_lp(cap);
        prob.p_lower = vec![Triplet::new(2, 2, -1.0)];
        let sol = solve_qp_active_set_inertia(
            &prob,
            &QpOptions::default(),
            &ActiveSetOverrides::default(),
            HessianInertia::Unknown,
            &mut backend,
        );
        assert_eq!(sol.status, want, "cap = {cap}");
    }
}

/// The parametric route does not go through the cold entry.
#[test]
fn active_set_session_settles_feasibility() {
    for (cap, want) in [
        (1.0, QpStatus::PrimalInfeasible),
        (3.0, QpStatus::DualInfeasible),
    ] {
        let mut session = ActiveSetSession::new(backend).with_presolve(false);
        // Curvature off the ray, so the base is a pair the engine can trace.
        let curved = |cap| QpProblem {
            p_lower: vec![Triplet::new(0, 0, 1.0), Triplet::new(1, 1, 1.0)],
            ..ray_lp(cap)
        };
        let mut first = curved(3.0);
        first.c = vec![1.0, 1.0, 1.0];
        assert_eq!(session.solve(&first).status, QpStatus::Optimal);
        let next = curved(cap);
        assert_eq!(session.solve(&next).status, want, "cap = {cap}");
        assert_eq!(session.stats().parametric_attempts, 1);
        if want == QpStatus::DualInfeasible {
            assert_eq!(session.last_reuse(), Reuse::Homotopy);
        }
    }
}

fn warm_from(prob: &QpProblem) -> Vec<(&'static str, QpWarmStart)> {
    let cold = solve_qp_ipm(prob, &QpOptions::default(), backend);
    let far = QpWarmStart {
        x: vec![0.5, 0.5, 100.0],
        ..QpWarmStart::from_solution(&cold)
    };
    vec![
        ("own cold result", QpWarmStart::from_solution(&cold)),
        ("far", far),
    ]
}

#[test]
fn warm_start_settles_feasibility() {
    let opts = QpOptions::default();
    let mut fixed = ray_lp(1.0);
    // A pinned column, so the reduced problem and the lift are reached.
    fixed.n = 4;
    fixed.c.push(1.0);
    fixed.lb.push(1.0);
    fixed.ub.push(1.0);
    for (name, prob) in [("plain", ray_lp(1.0)), ("pinned", fixed)] {
        for (from, mut warm) in warm_from(&prob) {
            warm.x.resize(prob.n, 1.0);
            let sol = solve_qp_ipm_warm(&prob, &opts, &warm, backend);
            assert_farkas(&format!("{name}, {from}"), &prob, &sol);
        }
    }
}

#[test]
fn warm_start_keeps_a_genuine_unbounded_verdict() {
    let prob = ray_lp(3.0);
    for (from, warm) in warm_from(&prob) {
        let sol = solve_qp_ipm_warm(&prob, &QpOptions::default(), &warm, backend);
        assert_eq!(sol.status, QpStatus::DualInfeasible, "{from}");
    }
}

/// The reuse handle runs the direct driver on its own factor.
#[test]
fn reuse_handle_settles_feasibility() {
    for (cap, want) in [
        (1.0, QpStatus::PrimalInfeasible),
        (3.0, QpStatus::DualInfeasible),
    ] {
        // `P` is on `u`, so the twin must keep its pattern to reuse the factor.
        let prob = QpProblem {
            p_lower: vec![Triplet::new(0, 0, 1.0)],
            ..ray_lp(cap)
        };
        let mut handle =
            QpFactorization::build(&prob, &QpOptions::default(), backend).expect("factor");
        assert_eq!(handle.solve(&prob).status, want, "cold, cap = {cap}");
        for (from, warm) in warm_from(&prob) {
            let sol = handle.solve_warm(&prob, &warm);
            assert_eq!(sol.status, want, "{from}, cap = {cap}");
        }
    }
}

/// `min −w` over `x₀ ≥ 2`, `(x₀, …) ∈ K` with `K` keeping `x₀ ≤ cap`.
fn conic(cap: f64) -> Vec<(QpProblem, [ConeSpec; 2])> {
    let model = |g: &[&[f64]], h: Vec<f64>| QpProblem {
        c: vec![0.0, 0.0, -1.0],
        g: triplets(g),
        h,
        ..ray_lp(cap)
    };
    let r2 = std::f64::consts::SQRT_2;
    vec![
        // ‖(x₀, x₁)‖ ≤ cap
        (
            model(
                &[
                    &[-1.0, 0.0, 0.0],
                    &[0.0; 3],
                    &[-1.0, 0.0, 0.0],
                    &[0.0, -1.0, 0.0],
                ],
                vec![-2.0, cap, 0.0, 0.0],
            ),
            [ConeSpec::Nonneg(1), ConeSpec::SecondOrder(3)],
        ),
        // [[cap, x₀], [x₀, cap]] ⪰ 0
        (
            model(
                &[&[-1.0, 0.0, 0.0], &[0.0; 3], &[-r2, 0.0, 0.0], &[0.0; 3]],
                vec![-2.0, cap, 0.0, cap],
            ),
            [ConeSpec::Nonneg(1), ConeSpec::Psd(2)],
        ),
        // e^{x₀} ≤ e^cap
        (
            model(
                &[&[-1.0, 0.0, 0.0], &[-1.0, 0.0, 0.0], &[0.0; 3], &[0.0; 3]],
                vec![-2.0, 0.0, 1.0, cap.exp()],
            ),
            [ConeSpec::Nonneg(1), ConeSpec::Exponential],
        ),
    ]
}

#[test]
fn conic_solves_settle_feasibility() {
    let opts = QpOptions::default();
    let mut wrong = Vec::new();
    for (cap, want) in [
        (1.0, QpStatus::PrimalInfeasible),
        (3.0, QpStatus::DualInfeasible),
    ] {
        for (prob, cones) in conic(cap) {
            let cold = solve_socp_ipm(&prob, &cones, &opts, backend);
            let mut check = |name: &str, got| {
                if got != want {
                    wrong.push(format!("{cones:?} cap={cap} {name}: {got:?}"));
                }
            };
            check("cold", cold.status);
            let own = QpWarmStart::from_solution(&cold);
            let far = QpWarmStart {
                x: vec![0.5, 0.0, 100.0],
                ..own.clone()
            };
            for (from, warm) in [("own", own), ("far", far)] {
                let sol = solve_socp_ipm_warm(&prob, &cones, &warm, &opts, backend);
                check(from, sol.status);
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// The direct driver (`use_hsde: false`) returned before the check, and it has
/// no certificate of infeasibility of its own: it ended with a ray on the first
/// model and without a verdict on the second.
#[test]
fn the_direct_driver_settles_feasibility() {
    let direct = QpOptions {
        use_hsde: false,
        ..QpOptions::default()
    };
    let lp = |cap: f64| QpProblem {
        n: 2,
        p_lower: vec![],
        c: vec![3.0, -3.0],
        a: vec![],
        b: vec![],
        g: triplets(&[
            &[3.0, -1.0],
            &[0.0, -3.0],
            &[-3.0, -3.0],
            &[-3.0, 0.0],
            &[-3.0, -2.0],
        ]),
        h: vec![-9.0, 2.0, 7.0, cap, 9.0],
        lb: vec![-INF; 2],
        ub: vec![-2.0, INF],
    };
    // `h₃ ≥ 6` lets `x₀ ≤ -2` in, and `x₁` runs off.
    assert_farkas("LP", &lp(1.0), &solve_qp_ipm(&lp(1.0), &direct, backend));
    let unbounded = solve_qp_ipm(&lp(9.0), &direct, backend);
    assert_eq!(unbounded.status, QpStatus::DualInfeasible);

    // Bounded below, so there is no ray to find.
    let qp = |h1: f64| QpProblem {
        n: 3,
        p_lower: triplets(&[&[9.0], &[9.0, 9.0], &[-6.0, -6.0, 4.0]]),
        c: vec![-3.0, 2.0, 3.0],
        a: vec![],
        b: vec![],
        g: triplets(&[&[1.0, 3.0, 0.0], &[-1.0, 2.0, -2.0], &[1.0, -3.0, -3.0]]),
        h: vec![-14.0, h1, 5.0],
        lb: vec![-INF; 3],
        ub: vec![2.0, INF, 2.0],
    };
    assert_farkas(
        "QP",
        &qp(-11.0),
        &solve_qp_ipm(&qp(-11.0), &direct, backend),
    );
    let feasible = solve_qp_ipm(&qp(20.0), &direct, backend);
    assert_eq!(feasible.status, QpStatus::Optimal, "{:?}", feasible.x);
}
