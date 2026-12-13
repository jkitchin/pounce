//! gh#1351 — `qp-ipm` reported `OptimalInaccurate` (`success=True`) on small
//! integer convex QPs that are unbounded along `null(P)`, when `P` is exactly
//! singular and large.
//!
//! The HSDE runs off along the ray and stops at `x ~ 3e8`, where every
//! residual relative to the iterate's size is inside `1e3·tol`; the unscaled
//! dual residual there is `0.5` against `‖c‖∞ = 3`. The fix asks every
//! `OptimalInaccurate` the active-set driver's gh#1034 question: is the
//! iterate's direction, projected onto `null(P)`, a certified recession ray?
//!
//! Oracle: closed form, exact in floating point (all data small integers).
//! Instance A: `x0 = (3, 3, -2)` is feasible, `d = (1, 1, 0)` has `Pd = 0`,
//! `c·d = -1`, and moves only columns with no upper bound. Instance B: ray
//! `(0, 1, 1)`, `c·d = -1`. The bounded twins cap one column the ray needs,
//! which leaves the same `P` and `c` with a finite optimum; they must not read
//! as unbounded.

use pounce_convex::{QpOptions, QpProblem, QpSolution, QpStatus, Triplet, solve_qp_ipm};
use pounce_feral::FeralSolverInterface;
use pounce_linsol::SparseSymLinearSolverInterface;

fn backend() -> Box<dyn SparseSymLinearSolverInterface> {
    Box::new(FeralSolverInterface::new())
}

fn ipm(prob: &QpProblem) -> QpSolution {
    let mut mk = backend;
    solve_qp_ipm(prob, &QpOptions::default(), &mut mk)
}

const INF: f64 = f64::INFINITY;

/// `P = s·[[1,-1,0],[-1,1,0],[0,0,1]]`, `c = (0,-1,-3)`, `x₀ ≥ -4`,
/// `x₁ ≥ 3`, `x₂ ≤ -2`; `x₁ ≤ x1_ub` blocks the ray when finite.
fn instance_a(s: f64, x1_ub: f64) -> QpProblem {
    QpProblem {
        n: 3,
        p_lower: vec![
            Triplet::new(0, 0, s),
            Triplet::new(1, 0, -s),
            Triplet::new(1, 1, s),
            Triplet::new(2, 2, s),
        ],
        c: vec![0.0, -1.0, -3.0],
        a: vec![],
        b: vec![],
        g: vec![],
        h: vec![],
        lb: vec![-4.0, 3.0, -INF],
        ub: vec![INF, x1_ub, -2.0],
    }
}

/// The issue's second instance: `P = [[900,-200,200],[-200,600,-600],
/// [200,-600,600]]`, `c = (-1,1,-2)`, `-4 ≤ x₀ ≤ -1`, `x₁ ≥ -1`, `x₂` free;
/// `x₂ ≤ x2_ub` blocks the ray `(0,1,1)` when finite.
fn instance_b(x2_ub: f64) -> QpProblem {
    QpProblem {
        n: 3,
        p_lower: vec![
            Triplet::new(0, 0, 900.0),
            Triplet::new(1, 0, -200.0),
            Triplet::new(1, 1, 600.0),
            Triplet::new(2, 0, 200.0),
            Triplet::new(2, 1, -600.0),
            Triplet::new(2, 2, 600.0),
        ],
        c: vec![-1.0, 1.0, -2.0],
        a: vec![],
        b: vec![],
        g: vec![],
        h: vec![],
        lb: vec![-4.0, -1.0, -INF],
        ub: vec![-1.0, INF, x2_ub],
    }
}

/// The reported `x` is a recession ray of `prob`: checked against the data,
/// nothing borrowed from the solver.
fn assert_ray(prob: &QpProblem, d: &[f64]) {
    let dn = d.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    assert!(dn > 0.0 && dn.is_finite(), "ray {d:?}");
    let u: Vec<f64> = d.iter().map(|v| v / dn).collect();
    let mut pu = vec![0.0; prob.n];
    prob.p_mul(&u, &mut pu);
    assert!(pu.iter().all(|v| v.abs() < 1e-6), "Pu = {pu:?}");
    let slope: f64 = prob.c.iter().zip(&u).map(|(c, u)| c * u).sum();
    assert!(slope < -1e-3, "c·u = {slope}");
    for (j, &uj) in u.iter().enumerate() {
        assert!(
            !(uj < -1e-9 && prob.lb[j].is_finite()),
            "u[{j}] = {uj} leaves lb"
        );
        assert!(
            !(uj > 1e-9 && prob.ub[j].is_finite()),
            "u[{j}] = {uj} leaves ub"
        );
    }
}

#[test]
fn singular_ray_is_not_an_inaccurate_optimum() {
    // 1..200 already ended `DualInfeasible`; 300 and up ended `OptimalInaccurate`.
    for s in [1.0, 200.0, 300.0, 400.0, 1e3, 3e3, 1e4, 1e5] {
        let prob = instance_a(s, INF);
        let r = ipm(&prob);
        assert_eq!(r.status, QpStatus::DualInfeasible, "s = {s}, x = {:?}", r.x);
        assert_ray(&prob, &r.x);
    }
}

#[test]
fn second_instance_is_unbounded() {
    let prob = instance_b(INF);
    let r = ipm(&prob);
    assert_eq!(r.status, QpStatus::DualInfeasible, "x = {:?}", r.x);
    assert_ray(&prob, &r.x);
}

/// The other branch: the same `P` and `c` with the ray blocked by a bound far
/// out, so the optimum sits at a large `x` and is genuine.
#[test]
fn blocked_ray_twins_still_solve() {
    for (s, cap) in [(400.0, 10.0), (400.0, 1e6), (1e5, 1e6)] {
        let prob = instance_a(s, cap);
        let r = ipm(&prob);
        assert!(
            matches!(r.status, QpStatus::Optimal | QpStatus::OptimalInaccurate),
            "s = {s}, cap = {cap}: {:?}, x = {:?}",
            r.status,
            r.x
        );
        // x₁ = cap, x₀ = cap (P's null pair), x₂ at its bound or interior.
        assert!((r.x[1] - cap).abs() <= 1e-6 * cap.max(1.0), "x = {:?}", r.x);
    }
    for cap in [5.0, 1e6] {
        let prob = instance_b(cap);
        let r = ipm(&prob);
        assert!(
            matches!(r.status, QpStatus::Optimal | QpStatus::OptimalInaccurate),
            "cap = {cap}: {:?}, x = {:?}",
            r.status,
            r.x
        );
        assert!((r.x[2] - cap).abs() <= 1e-6 * cap.max(1.0), "x = {:?}", r.x);
    }
}
