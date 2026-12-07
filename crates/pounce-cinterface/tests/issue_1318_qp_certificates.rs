//! gh#1318: every ray `PounceQpGetCertificate` reports is a certificate for
//! the caller's problem, on every engine, with presolve on or off.
//!
//! The two models are the issue's, the smallest that separate the four
//! engine settings:
//!
//! * primal infeasible: `x ≥ 0`, `2 x1 + x2 ≤ −1`. Before the fix the HSDE
//!   ray missed stationarity by 0.17% of its scale (at any `tol`), the
//!   active-set ray had no bound multipliers, and the presolve verdict came
//!   back as a zero ray with `kind = PRIMAL_INFEASIBLE`.
//! * dual infeasible: `min −x1 − x2`, `x ≥ 0`, `x1 − x2 ≤ 1`. Before the fix
//!   the active-set engine reported `x = (1, 0)`, which leaves `x1 − x2 ≤ 1`.
//!
//! The checks below are the issue's, written out against the C header's sign
//! convention `P x + c + Aᵀy + Gᵀz − z_lb + z_ub = 0`. They read nothing from
//! `pounce_convex::certificate`, so a defect in that module cannot pass them.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use pounce_cinterface::*;
use std::ffi::CString;
use std::ptr::null;

/// One engine setting. `None` is the default (HSDE interior point).
const SETTINGS: [(&str, Option<(&str, &str)>); 4] = [
    ("hsde", None),
    ("direct ipm", Some(("qp_hsde", "no"))),
    ("active-set", Some(("method", "active-set"))),
    ("presolve", Some(("qp_presolve", "yes"))),
];

/// Active-set with presolve too: the presolve verdict behind the other
/// engine, which re-solves through a different closure.
const ACTIVE_SET_PRESOLVE: [(&str, &str); 2] = [("method", "active-set"), ("qp_presolve", "yes")];

struct Qp(PounceQp);
impl Drop for Qp {
    fn drop(&mut self) {
        unsafe { PounceFreeQp(self.0) }
    }
}

fn opt(qp: &Qp, k: &str, v: &str) {
    let (k, v) = (CString::new(k).unwrap(), CString::new(v).unwrap());
    assert_eq!(
        unsafe { PounceQpSetStrOption(qp.0, k.as_ptr(), v.as_ptr()) },
        1
    );
}

/// `n = 2`, no equalities, one inequality row `g·x ≤ h`, `x ≥ 0`.
fn model(c: [f64; 2], g: [f64; 2], h: f64, opts: &[(&str, &str)]) -> Qp {
    let qp = Qp(unsafe { PounceCreateQp(2, 0, 1, 0) });
    assert!(!qp.0.is_null());
    unsafe {
        assert_eq!(
            PounceQpSetObjective(qp.0, 0, null(), null(), null(), c.as_ptr()),
            1
        );
        let (rows, cols) = ([0 as Index, 0], [0 as Index, 1]);
        assert_eq!(
            PounceQpSetInequalities(
                qp.0,
                2,
                rows.as_ptr(),
                cols.as_ptr(),
                g.as_ptr(),
                [h].as_ptr()
            ),
            1
        );
        assert_eq!(PounceQpSetBounds(qp.0, [0.0, 0.0].as_ptr(), null()), 1);
    }
    for (k, v) in opts {
        opt(&qp, k, v);
    }
    qp
}

fn primal_infeasible(opts: &[(&str, &str)]) -> Qp {
    model([0.0, 0.0], [2.0, 1.0], -1.0, opts)
}

fn dual_infeasible(opts: &[(&str, &str)]) -> Qp {
    model([-1.0, -1.0], [1.0, -1.0], 1.0, opts)
}

struct Out {
    x: [f64; 2],
    z: [f64; 1],
    z_lb: [f64; 2],
    z_ub: [f64; 2],
    cert: PounceQpCertificate,
}

fn out(qp: &Qp) -> Out {
    let mut o = Out {
        x: [f64::NAN; 2],
        z: [f64::NAN; 1],
        z_lb: [f64::NAN; 2],
        z_ub: [f64::NAN; 2],
        cert: PounceQpCertificate {
            struct_size: size_of::<PounceQpCertificate>() as Index,
            ..Default::default()
        },
    };
    unsafe {
        assert_eq!(
            PounceQpGetSolution(
                qp.0,
                o.x.as_mut_ptr(),
                std::ptr::null_mut(),
                o.z.as_mut_ptr(),
                o.z_lb.as_mut_ptr(),
                o.z_ub.as_mut_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            ),
            1
        );
        assert_eq!(PounceQpGetCertificate(qp.0, &mut o.cert), 1);
    }
    o
}

fn inf_norm(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// The issue's Farkas checks for `x ≥ 0`, `g·x ≤ h`: `z, z_lb, z_ub ≥ 0`,
/// `z_ub = 0` (no upper bounds), `gᵀz − z_lb = 0`, and
/// `−h z + lbᵀz_lb > 0` (`lb = 0`, so `−h z > 0`). Tolerances are relative
/// to `scale`, which must be the ray's inf-norm.
fn assert_farkas(what: &str, o: &Out, g: [f64; 2], h: f64) {
    let c = &o.cert;
    assert_eq!(c.kind, POUNCE_QP_CERT_PRIMAL_INFEASIBLE, "{what}: {c:?}");
    let ray: Vec<f64> = o.z.iter().chain(&o.z_lb).chain(&o.z_ub).copied().collect();
    let scale = inf_norm(&ray);
    assert!(scale > 0.0 && scale.is_finite(), "{what}: zero ray {ray:?}");
    assert!(
        (c.scale - scale).abs() <= 1e-12 * scale,
        "{what}: scale {} is not the ray's norm {scale}",
        c.scale
    );
    assert!(
        ray.iter().all(|v| *v >= 0.0),
        "{what}: negative multiplier {ray:?}"
    );
    assert_eq!(
        o.z_ub,
        [0.0, 0.0],
        "{what}: z_ub on a column with no upper bound"
    );
    for j in 0..2 {
        let r = g[j] * o.z[0] - o.z_lb[j] + o.z_ub[j];
        assert!(
            r.abs() <= 1e-9 * scale,
            "{what}: stationarity residual {r:e} on column {j} (scale {scale}, z {:?}, z_lb {:?})",
            o.z,
            o.z_lb
        );
    }
    let value = -h * o.z[0];
    assert!(
        value > 1e-6 * scale,
        "{what}: Farkas value {value:e} not positive"
    );
}

/// The issue's recession checks for `x ≥ 0`, `g·x ≤ h`: `cᵀx < 0`,
/// `g·x ≤ 0`, `x ≥ 0` (the recession cone of the bounds).
fn assert_recession(what: &str, o: &Out, c: [f64; 2], g: [f64; 2]) {
    let k = &o.cert;
    assert_eq!(k.kind, POUNCE_QP_CERT_DUAL_INFEASIBLE, "{what}: {k:?}");
    let scale = inf_norm(&o.x);
    assert!(
        scale > 0.0 && scale.is_finite(),
        "{what}: zero ray {:?}",
        o.x
    );
    assert!(
        (k.scale - scale).abs() <= 1e-12 * scale,
        "{what}: scale {} is not the ray's norm {scale}",
        k.scale
    );
    let cx = c[0] * o.x[0] + c[1] * o.x[1];
    let gx = g[0] * o.x[0] + g[1] * o.x[1];
    assert!(cx < -1e-6 * scale, "{what}: cᵀx = {cx:e} is not negative");
    assert!(
        gx <= 1e-9 * scale,
        "{what}: g·x = {gx:e} leaves the row (x {:?})",
        o.x
    );
    assert!(
        o.x.iter().all(|v| *v >= -1e-9 * scale),
        "{what}: x {:?} leaves x ≥ 0",
        o.x
    );
}

#[test]
fn primal_infeasible_rays_verify_on_every_engine() {
    let all = SETTINGS
        .iter()
        .map(|(name, o)| (name.to_string(), o.iter().copied().collect::<Vec<_>>()))
        .chain([("active-set + presolve".into(), ACTIVE_SET_PRESOLVE.to_vec())]);
    for (name, opts) in all {
        let qp = primal_infeasible(&opts);
        assert_eq!(
            unsafe { PounceQpSolve(qp.0) },
            POUNCE_QP_STATUS_PRIMAL_INFEASIBLE,
            "{name}"
        );
        assert_farkas(&name, &out(&qp), [2.0, 1.0], -1.0);
    }
}

/// The HSDE miss did not shrink with `tol`; at `tol = 1e-12` the ray must
/// verify too.
#[test]
fn the_hsde_farkas_ray_verifies_at_a_tight_tolerance() {
    let qp = primal_infeasible(&[]);
    let k = CString::new("tol").unwrap();
    assert_eq!(unsafe { PounceQpSetNumOption(qp.0, k.as_ptr(), 1e-12) }, 1);
    assert_eq!(
        unsafe { PounceQpSolve(qp.0) },
        POUNCE_QP_STATUS_PRIMAL_INFEASIBLE
    );
    assert_farkas("hsde, tol=1e-12", &out(&qp), [2.0, 1.0], -1.0);
}

#[test]
fn dual_infeasible_rays_verify_on_every_engine() {
    let all = SETTINGS
        .iter()
        .map(|(name, o)| (name.to_string(), o.iter().copied().collect::<Vec<_>>()))
        .chain([("active-set + presolve".into(), ACTIVE_SET_PRESOLVE.to_vec())]);
    for (name, opts) in all {
        let qp = dual_infeasible(&opts);
        assert_eq!(
            unsafe { PounceQpSolve(qp.0) },
            POUNCE_QP_STATUS_DUAL_INFEASIBLE,
            "{name}"
        );
        assert_recession(&name, &out(&qp), [-1.0, -1.0], [1.0, -1.0]);
    }
}

/// A feasible solve reports no certificate, and the solution is the engine's.
#[test]
fn an_optimal_solve_reports_no_certificate() {
    // min x1 + x2, x ≥ 0, 2 x1 + x2 ≤ 1: optimum x = 0.
    let qp = model([1.0, 1.0], [2.0, 1.0], 1.0, &[]);
    assert_eq!(unsafe { PounceQpSolve(qp.0) }, POUNCE_QP_STATUS_OPTIMAL);
    let o = out(&qp);
    assert_eq!(o.cert.kind, POUNCE_QP_CERT_NONE);
    assert!(o.cert.scale.is_nan());
}
