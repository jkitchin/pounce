//! gh#1318: the ray an engine reports with a `PrimalInfeasible` or
//! `DualInfeasible` verdict is a certificate for the problem it was given, as
//! the engine returns it — before any boundary re-derives or re-solves.
//!
//! The C handle (and, through `certificate_or_resolve`, Python's `solve_qp`
//! and the CLI) checks every ray before reporting it, which would hide an
//! engine that still emits a bad one. These tests read the engines' own
//! output, on the issue's two models, one per engine branch:
//!
//! * HSDE: the bound multipliers were the iterate's, off by 0.17% of the ray
//!   at any `tol`, because the bound rows are singletons that the box proof
//!   certifies without them.
//! * direct IPM: was already right; kept as the branch that never broke.
//! * active-set, Farkas: the bound multipliers were zero.
//! * active-set, recession: `x` was the point `(1, 0)`, not the ray.
//!
//! Presolve's own verdict carries no ray at all (no engine ran); that branch
//! is covered at the last test, through `certificate_or_resolve`, which is
//! what every frontend reports from.
//!
//! The checks are written out against the data, nothing borrowed from
//! `pounce_convex::certificate`.

use pounce_convex::pipeline::solve_presolved_with_ray;
use pounce_convex::{
    ActiveSetOverrides, Certificate, QpOptions, QpProblem, QpSolution, QpStatus, Triplet,
    certificate_or_resolve, solve_qp_active_set, solve_qp_ipm,
};
use pounce_feral::FeralSolverInterface;
use pounce_linsol::SparseSymLinearSolverInterface;

fn backend() -> Box<dyn SparseSymLinearSolverInterface> {
    Box::new(FeralSolverInterface::new())
}

/// `n = 2`, one row `g·x ≤ h`, `x ≥ 0`.
fn model(c: [f64; 2], g: [f64; 2], h: f64) -> QpProblem {
    QpProblem {
        n: 2,
        p_lower: vec![],
        c: c.to_vec(),
        a: vec![],
        b: vec![],
        g: vec![Triplet::new(0, 0, g[0]), Triplet::new(0, 1, g[1])],
        h: vec![h],
        lb: vec![0.0, 0.0],
        ub: vec![],
    }
}

/// `x ≥ 0`, `2 x1 + x2 ≤ −1`.
fn primal_infeasible() -> QpProblem {
    model([0.0, 0.0], [2.0, 1.0], -1.0)
}

/// `min −x1 − x2`, `x ≥ 0`, `x1 − x2 ≤ 1`: unbounded along `(1, 1)`.
fn dual_infeasible() -> QpProblem {
    model([-1.0, -1.0], [1.0, -1.0], 1.0)
}

fn inf_norm(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

fn hsde() -> QpOptions {
    QpOptions::default()
}

fn direct() -> QpOptions {
    QpOptions {
        use_hsde: false,
        ..QpOptions::default()
    }
}

fn active_set(p: &QpProblem) -> QpSolution {
    solve_qp_active_set(
        p,
        &QpOptions::default(),
        &ActiveSetOverrides::default(),
        &mut backend,
    )
}

/// `z, z_lb ≥ 0`, `z_ub = 0`, `G'z − z_lb = 0` to `1e-9` of the ray, and
/// `−h'z + lb'z_lb > 0` (`lb = 0`).
fn assert_farkas(what: &str, p: &QpProblem, s: &QpSolution) {
    assert_eq!(s.status, QpStatus::PrimalInfeasible, "{what}");
    let scale = inf_norm(&s.z).max(inf_norm(&s.z_lb)).max(inf_norm(&s.z_ub));
    assert!(scale > 0.0, "{what}: zero ray");
    assert!(
        s.z.iter().chain(&s.z_lb).all(|v| *v >= 0.0),
        "{what}: z {:?}, z_lb {:?}",
        s.z,
        s.z_lb
    );
    assert!(
        s.z_ub.iter().all(|v| *v == 0.0),
        "{what}: z_ub {:?}",
        s.z_ub
    );
    let mut r = [0.0; 2];
    for t in &p.g {
        r[t.col] += t.val * s.z[t.row];
    }
    for j in 0..2 {
        let rj = r[j] - s.z_lb[j] + s.z_ub[j];
        assert!(
            rj.abs() <= 1e-9 * scale,
            "{what}: stationarity residual {rj:e} on column {j}, scale {scale} \
             (z {:?}, z_lb {:?})",
            s.z,
            s.z_lb
        );
    }
    assert!(-p.h[0] * s.z[0] > 1e-6 * scale, "{what}: value");
}

/// `c'x < 0`, `g·x ≤ 0`, `x ≥ 0`, each to `1e-9` of `‖x‖`.
fn assert_recession(what: &str, p: &QpProblem, s: &QpSolution) {
    assert_eq!(s.status, QpStatus::DualInfeasible, "{what}");
    let scale = inf_norm(&s.x);
    assert!(scale > 0.0, "{what}: zero ray");
    let cx: f64 = p.c.iter().zip(&s.x).map(|(c, x)| c * x).sum();
    let gx: f64 = p.g.iter().map(|t| t.val * s.x[t.col]).sum();
    assert!(cx < -1e-6 * scale, "{what}: c'x = {cx:e}");
    assert!(gx <= 1e-9 * scale, "{what}: g·x = {gx:e} (x {:?})", s.x);
    assert!(
        s.x.iter().all(|v| *v >= -1e-9 * scale),
        "{what}: x {:?}",
        s.x
    );
}

#[test]
fn hsde_farkas_ray_carries_its_bound_multipliers() {
    let p = primal_infeasible();
    assert_farkas("hsde", &p, &solve_qp_ipm(&p, &hsde(), backend));
    // The miss did not shrink with `tol`.
    let tight = QpOptions {
        tol: 1e-12,
        ..hsde()
    };
    assert_farkas("hsde, tol=1e-12", &p, &solve_qp_ipm(&p, &tight, backend));
}

#[test]
fn direct_ipm_farkas_ray() {
    let p = primal_infeasible();
    assert_farkas("direct", &p, &solve_qp_ipm(&p, &direct(), backend));
}

#[test]
fn active_set_farkas_ray_carries_its_bound_multipliers() {
    let p = primal_infeasible();
    assert_farkas("active-set", &p, &active_set(&p));
}

#[test]
fn ipm_recession_rays() {
    let p = dual_infeasible();
    assert_recession("hsde", &p, &solve_qp_ipm(&p, &hsde(), backend));
    assert_recession("direct", &p, &solve_qp_ipm(&p, &direct(), backend));
}

#[test]
fn active_set_reports_the_ray_not_the_point() {
    let p = dual_infeasible();
    assert_recession("active-set", &p, &active_set(&p));
}

/// What every frontend reports from: the verdict's ray (lifted through
/// presolve when it ran), else an unreduced IPM re-solve. A presolve verdict
/// has no ray, so this is the only way it gets a certificate; on every other
/// branch the engine's own ray must already verify.
#[test]
fn every_branch_yields_a_verified_certificate() {
    type Solve = fn(&QpProblem) -> QpSolution;
    let engines: [(&str, Solve); 3] = [
        ("hsde", |p| solve_qp_ipm(p, &hsde(), backend)),
        ("direct", |p| solve_qp_ipm(p, &direct(), backend)),
        ("active-set", active_set),
    ];
    for (model, p) in [("primal", primal_infeasible()), ("dual", dual_infeasible())] {
        for (name, solve) in engines {
            for presolve in [false, true] {
                let what = format!("{model} / {name} / presolve={presolve}");
                let (sol, lift) = if presolve {
                    let (sol, _, lift) =
                        solve_presolved_with_ray(&p, &QpOptions::default(), |q, _| solve(q));
                    (sol, lift)
                } else {
                    (solve(&p), None)
                };
                let lift = lift.as_ref().map(|(y, z)| (y.as_slice(), z.as_slice()));
                // Without presolve the engine's own ray must verify: the
                // re-solve is refused, so it cannot stand in for it.
                let out = certificate_or_resolve(&p, &[], &sol, lift, || {
                    presolve.then(|| solve_qp_ipm(&p, &hsde(), backend))
                });
                let c = out
                    .certificate
                    .unwrap_or_else(|| panic!("{what}: no certificate"));
                assert!(c.verified(), "{what}: {c:?}");
                match (model, &c) {
                    ("primal", Certificate::PrimalInfeasible(_)) => {}
                    ("dual", Certificate::DualInfeasible(_)) => {}
                    _ => panic!("{what}: wrong kind {c:?}"),
                }
                assert_eq!(out.contradicted_by, None, "{what}");
            }
        }
    }
}
