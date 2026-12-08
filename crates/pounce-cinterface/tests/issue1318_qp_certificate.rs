//! gh#1318: the `PounceQp*` handle reports the **checked** certificate behind
//! an infeasible or unbounded verdict, the one Python's `QpResult.certificate`
//! and the CLI's `solution.certificate` report (gh#1181), beside the engine's
//! raw ray.
//!
//! Before the fix the handle reported only the raw ray, and on two-variable
//! LPs three of four engine settings returned one that is not a certificate.
//! Every fixture below first asserts that its raw ray has the defect gh#1318
//! measured, so a fixture that drifts onto a branch where the raw ray happens
//! to be fine fails here instead of passing vacuously (CLAUDE.md, "A test is
//! only evidence about the branch it reaches"). Branches:
//!
//! | engine setting           | Farkas ray (infeasible LP)       | recession ray (unbounded LP)  |
//! |--------------------------|----------------------------------|-------------------------------|
//! | default (HSDE IPM)       | raw ray off stationarity; repaired | raw ray already valid       |
//! | `qp_hsde=no` (direct IPM)| raw ray valid                    | raw ray valid                 |
//! | `method=active-set`      | raw `z_lb = 0`; repaired         | raw ray leaves the feasible set; re-solved |
//! | `qp_presolve=yes`        | raw ray zero; re-solved          | raw ray valid                 |
//! | active-set + presolve    | raw ray zero; re-solved          | —                             |
//! | presolve, engine verdict | presolve's lifted ray            | —                             |
//!
//! plus `qp_certificate=check` (never re-solves) and `=no` (none), a feasible
//! model (no certificate), a conic verdict, and the JSON report.

#[path = "common/qp_c.rs"]
mod qp_c;

use pounce_cinterface::*;
use qp_c::{FALSE, Qp, TRUE};
use std::ptr::null_mut;

const SOLVE: Index = POUNCE_QP_CERT_SOURCE_SOLVE;
const RESOLVE: Index = POUNCE_QP_CERT_SOURCE_UNREDUCED_RESOLVE;

fn inf_norm(vs: &[&[f64]]) -> f64 {
    vs.iter()
        .flat_map(|v| v.iter())
        .fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// Infeasible: `x >= 0`, `2 x1 + x2 <= -1`, zero objective.
fn infeasible(opts: &[(&str, &str)]) -> Qp {
    let qp = Qp::new(2, 0, 1, 0);
    assert_eq!(qp.objective(&[], &[0.0, 0.0]), TRUE);
    assert_eq!(qp.inequalities(&[(0, 0, 2.0), (0, 1, 1.0)], &[-1.0]), TRUE);
    assert_eq!(qp.bounds(Some(&[0.0, 0.0]), None), TRUE);
    for (k, v) in opts {
        assert_eq!(qp.str_opt(k, v), TRUE, "{k}={v}");
    }
    assert_eq!(qp.solve(), POUNCE_QP_STATUS_PRIMAL_INFEASIBLE, "{opts:?}");
    qp
}

/// Unbounded along `(1, 1)`: `min -x1 - x2`, `x >= 0`, `x1 - x2 <= 1`.
fn unbounded(opts: &[(&str, &str)]) -> Qp {
    let qp = Qp::new(2, 0, 1, 0);
    assert_eq!(qp.objective(&[], &[-1.0, -1.0]), TRUE);
    assert_eq!(qp.inequalities(&[(0, 0, 1.0), (0, 1, -1.0)], &[1.0]), TRUE);
    assert_eq!(qp.bounds(Some(&[0.0, 0.0]), None), TRUE);
    for (k, v) in opts {
        assert_eq!(qp.str_opt(k, v), TRUE, "{k}={v}");
    }
    assert_eq!(qp.solve(), POUNCE_QP_STATUS_DUAL_INFEASIBLE, "{opts:?}");
    qp
}

struct FarkasRay {
    z: Vec<f64>,
    z_lb: Vec<f64>,
    z_ub: Vec<f64>,
}

fn farkas_ray(qp: &Qp) -> Option<FarkasRay> {
    let (mut z, mut z_lb, mut z_ub) = (vec![f64::NAN], vec![f64::NAN; 2], vec![f64::NAN; 2]);
    let ok = unsafe {
        PounceQpGetCertificateRay(
            qp.h,
            null_mut(),
            z.as_mut_ptr(),
            z_lb.as_mut_ptr(),
            z_ub.as_mut_ptr(),
            null_mut(),
        )
    };
    (ok == TRUE).then_some(FarkasRay { z, z_lb, z_ub })
}

fn recession_ray(qp: &Qp) -> Option<Vec<f64>> {
    let mut d = vec![f64::NAN; 2];
    let ok = unsafe {
        PounceQpGetCertificateRay(
            qp.h,
            null_mut(),
            null_mut(),
            null_mut(),
            null_mut(),
            d.as_mut_ptr(),
        )
    };
    (ok == TRUE).then_some(d)
}

/// The Farkas checks, independently of the solver: unit inf-norm,
/// `Gᵀz − z_lb + z_ub = 0`, `z, z_lb, z_ub >= 0`, `z_ub = 0` (no upper
/// bounds), and value `hᵀz − lbᵀz_lb = −z < 0` (lb = 0).
fn assert_farkas(name: &str, qp: &Qp, source: Index) {
    let c = qp.certificate();
    assert_eq!(c.kind, POUNCE_QP_CERT_PRIMAL_INFEASIBLE, "{name}");
    assert_eq!(c.verified, 1, "{name}: not verified");
    assert_eq!(c.source, source, "{name}: source");
    assert_eq!(c.contradicted_by, -1, "{name}");
    let r = farkas_ray(qp).unwrap_or_else(|| panic!("{name}: no certificate ray"));
    assert!(
        (inf_norm(&[&r.z, &r.z_lb, &r.z_ub]) - 1.0).abs() < 1e-12,
        "{name}: not unit"
    );
    let stat = [
        2.0 * r.z[0] - r.z_lb[0] + r.z_ub[0],
        r.z[0] - r.z_lb[1] + r.z_ub[1],
    ];
    assert!(inf_norm(&[&stat]) <= 1e-12, "{name}: stationarity {stat:?}");
    assert!(c.residual <= 1e-12, "{name}: residual {}", c.residual);
    assert!(
        r.z[0] > 0.0 && r.z_lb.iter().all(|&v| v >= 0.0),
        "{name}: signs"
    );
    assert!(
        r.z_ub.iter().all(|&v| v == 0.0),
        "{name}: z_ub on an infinite bound"
    );
    let value = -r.z[0];
    assert!(value < 0.0, "{name}: Farkas value {value}");
    assert!(
        (c.value - value).abs() <= 1e-12,
        "{name}: value {} vs {value}",
        c.value
    );
    assert!(
        c.hessian_residual.is_nan() && c.bound_violation.is_nan(),
        "{name}"
    );
}

/// The recession checks: unit inf-norm, `cᵀd < 0`, `d >= 0`, `G d <= 0`.
fn assert_recession(name: &str, qp: &Qp, source: Index) {
    let c = qp.certificate();
    assert_eq!(c.kind, POUNCE_QP_CERT_DUAL_INFEASIBLE, "{name}");
    assert_eq!(c.verified, 1, "{name}: not verified");
    assert_eq!(c.source, source, "{name}: source");
    let d = recession_ray(qp).unwrap_or_else(|| panic!("{name}: no certificate ray"));
    assert!((inf_norm(&[&d]) - 1.0).abs() < 1e-12, "{name}: not unit");
    let value = -d[0] - d[1];
    assert!(value < 0.0, "{name}: c'd {value}");
    assert!((c.value - value).abs() <= 1e-12, "{name}: value");
    assert!(
        d.iter().all(|&v| v >= -1e-12),
        "{name}: d leaves x >= 0: {d:?}"
    );
    assert!(d[0] - d[1] <= 1e-9, "{name}: d leaves x1 - x2 <= 1: {d:?}");
    assert!(c.residual.is_nan(), "{name}");
    // A Farkas getter call on a recession certificate writes nothing.
    assert!(farkas_ray(qp).is_none_or(|r| r.z[0].is_nan()), "{name}");
}

// error-path: PounceQpGetCertificateRay
#[test]
fn certificate_ray_is_refused_without_a_certificate() {
    let n = null_mut();
    assert_eq!(
        unsafe { PounceQpGetCertificateRay(std::ptr::null_mut(), n, n, n, n, n) },
        FALSE
    );
    // Before a solve, and after an optimal one.
    let qp = Qp::new(1, 0, 0, 0);
    assert_eq!(qp.objective(&[(0, 0, 1.0)], &[-1.0]), TRUE);
    assert_eq!(
        unsafe { PounceQpGetCertificateRay(qp.h, n, n, n, n, n) },
        FALSE
    );
    assert_eq!(qp.solve(), POUNCE_QP_STATUS_OPTIMAL);
    assert_eq!(
        unsafe { PounceQpGetCertificateRay(qp.h, n, n, n, n, n) },
        FALSE
    );
    let c = qp.certificate();
    assert_eq!(
        (c.kind, c.verified, c.source, c.contradicted_by),
        (POUNCE_QP_CERT_NONE, -1, -1, -1)
    );
    assert!(c.value.is_nan() && c.margin.is_nan());
    // An unknown qp_certificate value is refused.
    assert_eq!(qp.str_opt("qp_certificate", "maybe"), FALSE);
}

#[test]
fn hsde_farkas_ray_is_repaired() {
    let qp = infeasible(&[]);
    // The raw ray misses stationarity in its bound multipliers (gh#1318: 0.17%).
    let s = qp.solution();
    let raw = (2.0 * s.z[0] - s.z_lb[0]).abs() / qp.certificate().scale;
    assert!(
        raw > 1e-4,
        "the HSDE raw ray is now exact ({raw:e}): fixture off its branch"
    );
    assert_farkas("hsde", &qp, SOLVE);
    // The raw solution is left as the engine returned it (Python parity).
    assert_eq!(qp.solution().z_lb[0].to_bits(), s.z_lb[0].to_bits());
}

#[test]
fn direct_ipm_farkas_ray_is_already_exact() {
    let qp = infeasible(&[("qp_hsde", "no")]);
    let s = qp.solution();
    assert!((2.0 * s.z[0] - s.z_lb[0]).abs() / qp.certificate().scale < 1e-9);
    assert_farkas("direct", &qp, SOLVE);
}

#[test]
fn active_set_farkas_ray_gets_its_bound_multipliers() {
    let qp = infeasible(&[("method", "active-set")]);
    let s = qp.solution();
    assert!(
        s.z[0] > 0.0 && s.z_lb == [0.0, 0.0],
        "raw active-set ray changed: {s:?}"
    );
    assert_farkas("active-set", &qp, SOLVE);
}

#[test]
fn presolve_verdict_is_certified_by_an_unreduced_resolve() {
    for opts in [
        &[("qp_presolve", "yes")][..],
        &[("method", "active-set"), ("qp_presolve", "yes")][..],
    ] {
        let qp = infeasible(opts);
        assert_eq!(
            qp.certificate().scale,
            0.0,
            "{opts:?}: presolve's raw ray is no longer zero"
        );
        assert_farkas(&format!("{opts:?}"), &qp, RESOLVE);
    }
}

/// Presolve reduces the model and the engine then finds the infeasibility:
/// the certificate is presolve's lifted ray (`postsolve_farkas`), not the
/// plain postsolve's. The model is pounce-convex's
/// `objective_free_lift_is_a_certificate_where_the_plain_postsolve_is_not`
/// (gh#1181), whose plain postsolve ray does not check; under
/// `qp_certificate=check` nothing re-solves, so a verified certificate from
/// `SOLVE` can only be the lift.
#[test]
fn presolve_lifted_ray_is_the_certificate() {
    let qp = Qp::new(5, 0, 4, 0);
    assert_eq!(qp.objective(&[], &[-1.0, 0.0, -1.0, 0.0, 0.0]), TRUE);
    let g = [
        (0, 0, -1.0),
        (0, 1, -1.0),
        (0, 2, 1.0),
        (1, 0, 2.0),
        (1, 1, 2.0),
        (1, 2, -2.0),
        (2, 0, -1.0),
        (2, 1, 1.0),
        (2, 4, 2.0),
        (3, 3, -1.0),
    ];
    assert_eq!(qp.inequalities(&g, &[-1.0, -3.0, 2.0, 0.0]), TRUE);
    let inf = f64::INFINITY;
    assert_eq!(
        qp.bounds(Some(&[0.0; 5]), Some(&[10.0, inf, inf, 10.0, 10.0])),
        TRUE
    );
    assert_eq!(qp.str_opt("qp_presolve", "yes"), TRUE);
    assert_eq!(qp.str_opt("qp_certificate", "check"), TRUE);
    assert_eq!(qp.solve(), POUNCE_QP_STATUS_PRIMAL_INFEASIBLE);
    let c = qp.certificate();
    assert_eq!((c.verified, c.source), (1, SOLVE), "{c:?}");
    assert!(c.value < 0.0 && c.residual <= 1e-9, "{c:?}");
}

/// The Farkas ray is polished as Python's `solve_qp` and the CLI polish it
/// (`polish_farkas`: the stationarity residual projected out through the
/// equality rows; #1319 review). The model is pounce-convex's
/// `angle_model`: a free column in two equality rows, where the HSDE ray
/// leaves a residual (3.9e-11 when measured) that the relative check
/// accepts. The C handle must give exactly what `certificate_or_resolve`
/// followed by `polish_farkas` gives, and the fixture must be one where the
/// polish changes the ray, or a handle that skipped it would pass.
#[test]
fn farkas_ray_is_polished_as_python_and_the_cli_polish_it() {
    use pounce_convex::certificate::polish_farkas;
    use pounce_convex::{
        Certificate, NEG_INF, POS_INF, QpOptions, QpProblem, Triplet, certificate_or_resolve,
        solve_qp_ipm,
    };
    fn feral() -> Box<dyn pounce_linsol::SparseSymLinearSolverInterface> {
        Box::new(pounce_feral::FeralSolverInterface::new())
    }
    let a: [(usize, usize, f64); 4] = [(0, 0, 1.0), (0, 1, 1.0), (1, 0, -1.0), (1, 1, 1.0)];
    let a_c: Vec<(Index, Index, f64)> = a
        .iter()
        .map(|&(i, j, v)| (i as Index, j as Index, v))
        .collect();
    let prob = QpProblem {
        n: 2,
        p_lower: vec![],
        c: vec![0.0; 2],
        a: a.iter().map(|&(i, j, v)| Triplet::new(i, j, v)).collect(),
        b: vec![0.0; 2],
        g: vec![Triplet::new(0, 1, -1.0)],
        h: vec![-1.0],
        lb: vec![NEG_INF; 2],
        ub: vec![POS_INF; 2],
    };
    let sol = solve_qp_ipm(&prob, &QpOptions::default(), feral);
    let Some(Certificate::PrimalInfeasible(raw)) =
        certificate_or_resolve(&prob, &[], &sol, None, || None).certificate
    else {
        panic!("the angle model is no longer primal infeasible with a ray")
    };
    let want = polish_farkas(&prob, &[], raw.clone(), feral);
    assert!(
        raw.residual > 0.0 && want != raw,
        "the polish no longer changes this ray: {raw:?}"
    );

    let qp = Qp::new(2, 2, 1, 0);
    assert_eq!(qp.objective(&[], &[0.0, 0.0]), TRUE);
    assert_eq!(qp.equalities(&a_c, &[0.0, 0.0]), TRUE);
    assert_eq!(qp.inequalities(&[(0, 1, -1.0)], &[-1.0]), TRUE);
    assert_eq!(qp.solve(), POUNCE_QP_STATUS_PRIMAL_INFEASIBLE);
    let c = qp.certificate();
    assert_eq!(c.verified, 1);
    assert_eq!(c.residual.to_bits(), want.residual.to_bits(), "residual");
    assert_eq!(c.value.to_bits(), want.value.to_bits(), "value");
    assert_eq!(c.margin.to_bits(), want.margin.to_bits(), "margin");
    let (mut y, mut z) = (vec![f64::NAN; 2], vec![f64::NAN; 1]);
    let (mut z_lb, mut z_ub) = (vec![f64::NAN; 2], vec![f64::NAN; 2]);
    let ok = unsafe {
        PounceQpGetCertificateRay(
            qp.h,
            y.as_mut_ptr(),
            z.as_mut_ptr(),
            z_lb.as_mut_ptr(),
            z_ub.as_mut_ptr(),
            null_mut(),
        )
    };
    assert_eq!(ok, TRUE);
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&y), bits(&want.y), "y");
    assert_eq!(bits(&z), bits(&want.z), "z");
    assert_eq!(bits(&z_lb), bits(&want.z_lb), "z_lb");
    assert_eq!(bits(&z_ub), bits(&want.z_ub), "z_ub");
}

#[test]
fn recession_rays_on_the_interior_point_paths() {
    for opts in [
        &[][..],
        &[("qp_hsde", "no")][..],
        &[("qp_presolve", "yes")][..],
    ] {
        let qp = unbounded(opts);
        let x = qp.solution().x;
        assert!(
            x[0] - x[1] <= 0.0 && x[0] + x[1] > 0.0,
            "{opts:?}: raw ray {x:?}"
        );
        assert_recession(&format!("{opts:?}"), &qp, SOLVE);
    }
}

#[test]
fn active_set_recession_ray_is_replaced_by_a_resolve() {
    let qp = unbounded(&[("method", "active-set")]);
    let x = qp.solution().x;
    assert!(
        x[0] - x[1] > 0.5,
        "raw active-set ray no longer leaves x1 - x2 <= 1: {x:?}"
    );
    assert_recession("active-set", &qp, RESOLVE);
}

#[test]
fn check_mode_never_resolves() {
    // The active-set ray is reported, checked and failed: verified = 0.
    let qp = unbounded(&[("method", "active-set"), ("qp_certificate", "check")]);
    let c = qp.certificate();
    assert_eq!(
        (c.kind, c.verified, c.source),
        (POUNCE_QP_CERT_DUAL_INFEASIBLE, 0, SOLVE)
    );
    assert!(c.bound_violation > 0.0 || c.cone_violation > 0.0, "{c:?}");
    assert!(recession_ray(&qp).is_some());
    // Presolve's verdict has no ray to check, and nothing re-solves.
    let qp = infeasible(&[("qp_presolve", "yes"), ("qp_certificate", "check")]);
    let c = qp.certificate();
    assert_eq!(
        (c.kind, c.verified, c.source),
        (POUNCE_QP_CERT_PRIMAL_INFEASIBLE, -1, -1)
    );
    assert!(farkas_ray(&qp).is_none());
}

#[test]
fn no_mode_reports_none_and_leaves_the_solution() {
    let with = infeasible(&[("method", "active-set")]);
    let without = infeasible(&[("method", "active-set"), ("qp_certificate", "no")]);
    let c = without.certificate();
    assert_eq!(
        (c.kind, c.verified, c.source),
        (POUNCE_QP_CERT_PRIMAL_INFEASIBLE, -1, -1)
    );
    assert!(farkas_ray(&without).is_none());
    // Certifying changes nothing the engine reported.
    let (a, b) = (with.solution(), without.solution());
    for (x, y) in [
        (&a.x, &b.x),
        (&a.z, &b.z),
        (&a.z_lb, &b.z_lb),
        (&a.z_ub, &b.z_ub),
    ] {
        assert_eq!(
            x.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            y.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
    assert_eq!(with.certificate().scale.to_bits(), c.scale.to_bits());
}

#[test]
fn conic_verdict_is_checked_and_accepts_the_option() {
    // (t, x) in Q2 (t >= |x|) and t <= -1: infeasible on the conic IPM.
    let qp = Qp::new(2, 0, 3, 0);
    assert_eq!(qp.objective(&[], &[0.0, 0.0]), TRUE);
    assert_eq!(
        qp.inequalities(
            &[(0, 0, 1.0), (1, 0, -1.0), (2, 1, -1.0)],
            &[-1.0, 0.0, 0.0]
        ),
        TRUE
    );
    assert_eq!(qp.cone(POUNCE_CONE_NONNEG, 1, 0.0), 0);
    assert_eq!(qp.cone(POUNCE_CONE_SOC, 2, 0.0), 1);
    assert_eq!(qp.str_opt("qp_certificate", "yes"), TRUE);
    assert_eq!(qp.solve(), POUNCE_QP_STATUS_PRIMAL_INFEASIBLE);
    let c = qp.certificate();
    assert_eq!(
        (c.kind, c.verified, c.source),
        (POUNCE_QP_CERT_PRIMAL_INFEASIBLE, 1, SOLVE)
    );
    assert!(c.value < 0.0);
    let mut z = vec![f64::NAN; 3];
    let n = null_mut();
    assert_eq!(
        unsafe { PounceQpGetCertificateRay(qp.h, n, z.as_mut_ptr(), n, n, n) },
        TRUE
    );
    // Gᵀz = 0 on both columns, z in R+ × Q2, and hᵀz = −z0 < 0.
    assert!((z[0] - z[1]).abs() < 1e-9 && z[2].abs() < 1e-9, "{z:?}");
    assert!(z[0] > 0.0 && z[1] >= z[2].abs());
}

#[test]
fn report_carries_the_checked_certificate() {
    let qp = unbounded(&[("method", "active-set")]);
    let dir = std::env::temp_dir().join(format!("issue1318_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("report.json");
    let p = qp_c::cs(path.to_str().unwrap());
    assert_eq!(
        unsafe { PounceQpWriteSolveReport(qp.h, p.as_ptr(), std::ptr::null()) },
        TRUE
    );
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let cert = &v["solution"]["certificate"];
    assert_eq!(cert["kind"], "dual_infeasible");
    assert_eq!(cert["verified"], true);
    assert_eq!(cert["source"], "unreduced_resolve");
    assert!(cert["value"].as_f64().unwrap() < 0.0);
    assert_eq!(cert["d"].as_array().unwrap().len(), 2);
    assert!(v["solution"].get("certificate_contradicted_by").is_none());
    std::fs::remove_dir_all(&dir).ok();
}
