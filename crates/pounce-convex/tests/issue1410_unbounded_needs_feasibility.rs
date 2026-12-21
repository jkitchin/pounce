//! gh#1410: a free improving column makes a problem unbounded only if some
//! point is feasible. Presolve stopped at the column and every frontend
//! reported `DualInfeasible` on infeasible models.
//!
//! One fixture per way `confirm_unbounded` can settle the question:
//!
//! * [`screened`]: presolve proves the objective-free twin infeasible;
//! * [`engine_needed`]: only the engine can;
//! * a reduction that lost a row, so its word for "feasible" is wrong and the
//!   point must be checked ([`a_lifted_point_is_checked_against_the_rows`]);
//! * [`feasible`]: rows remain and admit a point, so unbounded stands;
//! * [`no_rows`]: nothing to decide, no engine call.
//!
//! In each, the last column is in no row, `≥ 0`, with cost `−1`.

use pounce_convex::pipeline::solve_presolved_with_ray;
use pounce_convex::presolve::{
    PresolveOutcome, confirm_unbounded, presolve, presolve_conic, solve_with_presolve,
};
use pounce_convex::{
    ActiveSetSession, Certificate, ConeSpec, ConvexPresolveSession, PresolveNote, QpOptions,
    QpProblem, QpStatus, Reuse, Triplet, certificate_or_resolve, solve_qp_ipm, solve_socp_ipm,
};
use pounce_feral::FeralSolverInterface;
use pounce_linsol::SparseSymLinearSolverInterface;
use std::cell::Cell;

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

/// `min −w` over `Ax = b`, `Gx ≤ h`, `x ≥ lb`, with `w` the last column.
fn model(a: &[&[f64]], b: &[f64], g: &[&[f64]], h: &[f64], lb: &[f64]) -> QpProblem {
    let n = lb.len() + 1;
    let mut c = vec![0.0; n];
    c[n - 1] = -1.0;
    let mut lb = lb.to_vec();
    lb.push(0.0);
    QpProblem {
        n,
        p_lower: vec![],
        c,
        a: triplets(a),
        b: b.to_vec(),
        g: triplets(g),
        h: h.to_vec(),
        lb,
        ub: vec![INF; n],
    }
}

/// The issue's model: `x + y ≥ 2`, `x + y ≤ 1`.
fn screened() -> QpProblem {
    model(
        &[],
        &[],
        &[&[-1.0, -1.0], &[1.0, 1.0]],
        &[-2.0, 1.0],
        &[0.0; 2],
    )
}

/// Every pair sums to at most 1 and all three to at least 2.
fn engine_needed() -> QpProblem {
    model(
        &[],
        &[],
        &[
            &[1.0, 1.0, 0.0],
            &[0.0, 1.0, 1.0],
            &[1.0, 0.0, 1.0],
            &[-1.0, -1.0, -1.0],
        ],
        &[1.0, 1.0, 1.0, -2.0],
        &[0.0; 3],
    )
}

/// `engine_needed` with the total relaxed to `≥ 1`.
fn feasible() -> QpProblem {
    let mut p = engine_needed();
    p.h[3] = -1.0;
    p
}

fn no_rows() -> QpProblem {
    model(&[], &[], &[], &[], &[0.0])
}

fn infeasible_models() -> [(&'static str, QpProblem); 2] {
    [("screened", screened()), ("engine_needed", engine_needed())]
}

/// Which branch each fixture takes: `(calls, calls without a reduction)`.
#[test]
fn each_fixture_reaches_its_own_branch() {
    for (name, prob, calls, status) in [
        ("screened", screened(), (0, 0), QpStatus::PrimalInfeasible),
        (
            "engine_needed",
            engine_needed(),
            (1, 0),
            QpStatus::PrimalInfeasible,
        ),
        ("feasible", feasible(), (1, 0), QpStatus::DualInfeasible),
        ("no_rows", no_rows(), (0, 0), QpStatus::DualInfeasible),
    ] {
        assert!(
            matches!(presolve(&prob), PresolveOutcome::Unbounded),
            "{name}: the fixture must reach the free-column verdict"
        );
        let (all, unreduced) = (Cell::new(0), Cell::new(0));
        let check = confirm_unbounded(&prob, presolve, |p, ps| {
            all.set(all.get() + 1);
            unreduced.set(unreduced.get() + usize::from(ps.is_none()));
            solve_qp_ipm(p, &QpOptions::default(), backend)
        });
        assert_eq!((all.get(), unreduced.get()), calls, "{name}");
        assert_eq!(check.sol.status, status, "{name}");
        assert_eq!(
            check.infeasible.is_some(),
            status == QpStatus::PrimalInfeasible,
            "{name}"
        );
    }
}

/// A presolve that loses a contradiction hands back a feasible reduction of an
/// infeasible model. It did so on real models until the equality planner
/// stopped accepting pins outside the box, so the loss is made here on
/// purpose: `x + y ≤ 1` is presolved as `x + y ≤ 3`. Every point that admits
/// has `x + y ≥ 2`, so the lifted one fails the real row and the model is
/// solved again unreduced.
#[test]
fn a_lifted_point_is_checked_against_the_rows() {
    let prob = screened();
    let (all, unreduced) = (Cell::new(0), Cell::new(0));
    let check = confirm_unbounded(
        &prob,
        |twin| {
            let mut loose = twin.clone();
            loose.h[1] = 3.0;
            presolve(&loose)
        },
        |p, ps| {
            all.set(all.get() + 1);
            unreduced.set(unreduced.get() + usize::from(ps.is_none()));
            solve_qp_ipm(p, &QpOptions::default(), backend)
        },
    );
    assert_eq!(unreduced.get(), 1);
    assert_eq!(all.get(), 1, "the reduction has no rows left to solve");
    assert_eq!(check.sol.status, QpStatus::PrimalInfeasible);
    assert!(check.infeasible.is_some());
}

/// Out of time before feasibility was settled: neither verdict is proved.
#[test]
fn a_time_limit_is_reported_as_one() {
    let prob = engine_needed();
    let check = confirm_unbounded(&prob, presolve, |p, _| {
        let mut sol = solve_qp_ipm(p, &QpOptions::default(), backend);
        sol.status = QpStatus::TimeLimit;
        sol
    });
    assert_eq!(check.sol.status, QpStatus::TimeLimit);
    assert!(check.infeasible.is_none());
}

#[test]
fn solve_with_presolve_agrees_with_the_bare_engine() {
    let o = QpOptions::default();
    for (name, prob) in infeasible_models() {
        let bare = solve_qp_ipm(&prob, &o, backend);
        let sol = solve_with_presolve(&prob, |p| solve_qp_ipm(p, &o, backend));
        assert_eq!(bare.status, QpStatus::PrimalInfeasible, "{name}");
        assert_eq!(sol.status, bare.status, "{name}");
    }
    let sol = solve_with_presolve(&feasible(), |p| solve_qp_ipm(p, &o, backend));
    assert_eq!(sol.status, QpStatus::DualInfeasible);
}

/// The path Python's `solve_qp` and the C handle take, to the certificate.
#[test]
fn pipeline_reports_infeasible_with_a_verified_certificate() {
    let o = QpOptions::default();
    for (name, prob) in infeasible_models() {
        let (sol, report, ray) =
            solve_presolved_with_ray(&prob, &o, |p, o| solve_qp_ipm(p, o, backend));
        assert_eq!(sol.status, QpStatus::PrimalInfeasible, "{name}");
        assert_eq!(report.outcome, "infeasible", "{name}");
        assert!(report.reason.is_some(), "{name}");
        let lift = ray.as_ref().map(|(y, z)| (y.as_slice(), z.as_slice()));
        let out = certificate_or_resolve(&prob, &[], &sol, lift, || {
            Some(solve_qp_ipm(&prob, &o, backend))
        });
        assert_eq!(out.contradicted_by, None, "{name}");
        match out.certificate {
            Some(Certificate::PrimalInfeasible(c)) => assert!(c.verified, "{name}: {c:?}"),
            other => panic!("{name}: {other:?}"),
        }
    }
    let (sol, report, _) =
        solve_presolved_with_ray(&feasible(), &o, |p, o| solve_qp_ipm(p, o, backend));
    assert_eq!(sol.status, QpStatus::DualInfeasible);
    assert_eq!(report.outcome, "unbounded");
}

#[test]
fn active_set_session_reports_infeasible() {
    for (name, prob, reuse) in [
        ("screened", screened(), Reuse::NoSolve),
        ("engine_needed", engine_needed(), Reuse::Cold),
    ] {
        let mut s = ActiveSetSession::new(backend);
        assert_eq!(s.solve(&prob).status, QpStatus::PrimalInfeasible, "{name}");
        assert!(
            matches!(s.last_presolve(), PresolveNote::Infeasible { .. }),
            "{name}: {:?}",
            s.last_presolve()
        );
        assert_eq!(s.last_reuse(), reuse, "{name}");
        // The feasibility solve is no start for what follows.
        assert_eq!(s.solve(&feasible()).status, QpStatus::DualInfeasible);
        assert!(matches!(s.last_presolve(), PresolveNote::Unbounded));
        assert_eq!(s.last_reuse(), Reuse::Cold, "{name}");
    }
}

#[test]
fn convex_session_reports_infeasible() {
    let o = QpOptions::default();
    let mut s = ConvexPresolveSession::new();
    for (name, prob) in infeasible_models() {
        let sol = s.solve(&prob, None, &o, backend);
        assert_eq!(sol.status, QpStatus::PrimalInfeasible, "{name}");
    }
    let sol = s.solve(&feasible(), None, &o, backend);
    assert_eq!(sol.status, QpStatus::DualInfeasible);
}

/// `‖(x, y)‖ ≤ 1` as a cone, plus `x + y ≥ total`. At 3 that is infeasible
/// through the cone alone; at 1 it is not.
#[test]
fn conic_problems_are_settled_too() {
    let o = QpOptions::default();
    for (total, status) in [
        (3.0, QpStatus::PrimalInfeasible),
        (1.0, QpStatus::DualInfeasible),
    ] {
        let prob = model(
            &[],
            &[],
            &[&[0.0, 0.0], &[-1.0, 0.0], &[0.0, -1.0], &[-1.0, -1.0]],
            &[1.0, 0.0, 0.0, -total],
            &[-INF, -INF],
        );
        let cones = [ConeSpec::SecondOrder(3), ConeSpec::Nonneg(1)];
        assert!(matches!(
            presolve_conic(&prob, &cones),
            PresolveOutcome::Unbounded
        ));
        let check = confirm_unbounded(
            &prob,
            |twin| presolve_conic(twin, &cones),
            |p, ps| {
                let reduced = ps.map(|ps| ps.reduced_cones(&cones));
                solve_socp_ipm(p, reduced.as_deref().unwrap_or(&cones), &o, backend)
            },
        );
        assert_eq!(check.sol.status, status, "total = {total}");
    }
}
