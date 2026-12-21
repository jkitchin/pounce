//! gh#1411: `solve_qp_ipm` reported `PrimalInfeasible` with a ray that fails
//! the independent certificate check.
//!
//! * [`twin`]: the model also has a recession direction, the HSDE converges to
//!   that, and the infeasible verdict comes from the objective-free twin, whose
//!   ray was dropped.
//! * [`weak_ray`]: no recession direction; the HSDE's own ray stops at a margin
//!   of 352 against the required 1e4.
//! * [`weakest_ray`]: likewise, with a margin of 4.5; from the random sweep.
//! * [`sound_ray`]: already verified, so left alone.

use pounce_convex::certificate::farkas_certificate;
use pounce_convex::{QpOptions, QpProblem, QpStatus, Triplet, solve_qp_ipm};
use pounce_feral::FeralSolverInterface;

const INF: f64 = f64::INFINITY;

fn lp(c: &[f64], g: &[(usize, usize, f64)], h: &[f64], lb: &[f64]) -> QpProblem {
    QpProblem {
        n: c.len(),
        p_lower: vec![],
        c: c.to_vec(),
        a: vec![],
        b: vec![],
        g: g.iter().map(|&(i, j, v)| Triplet::new(i, j, v)).collect(),
        h: h.to_vec(),
        lb: lb.to_vec(),
        ub: vec![INF; c.len()],
    }
}

/// `min −2x − w` s.t. `2w ≤ −1`, `−2w ≤ 2`, `x, w ≥ 0`.
fn twin() -> QpProblem {
    lp(
        &[-2.0, -1.0],
        &[(0, 1, 2.0), (1, 1, -2.0)],
        &[-1.0, 2.0],
        &[0.0, 0.0],
    )
}

/// `min −x − y` s.t. `2x + 2y ≤ −3`, `−y ≤ −3`, `x ≥ 0`, `y` free.
fn weak_ray() -> QpProblem {
    lp(
        &[-1.0, -1.0],
        &[(0, 0, 2.0), (0, 1, 2.0), (1, 1, -1.0)],
        &[-3.0, -3.0],
        &[0.0, -INF],
    )
}

/// `x − 2y ≤ 3`, `x − 3y ≤ 0`, `y ≤ −5`, `x ≥ 0`, `y` free.
fn weakest_ray() -> QpProblem {
    lp(
        &[-1.0, -2.0],
        &[
            (0, 0, 1.0),
            (0, 1, -2.0),
            (1, 0, 1.0),
            (1, 1, -3.0),
            (2, 1, 1.0),
        ],
        &[3.0, 0.0, -5.0],
        &[0.0, -INF],
    )
}

/// `x + y ≤ −1`, `x, y ≥ 0`, no objective.
fn sound_ray() -> QpProblem {
    lp(
        &[0.0, 0.0],
        &[(0, 0, 1.0), (0, 1, 1.0)],
        &[-1.0],
        &[0.0, 0.0],
    )
}

#[test]
fn every_infeasible_verdict_carries_a_verified_ray() {
    let fixtures = [
        ("twin", twin()),
        ("weak_ray", weak_ray()),
        ("weakest_ray", weakest_ray()),
        ("sound_ray", sound_ray()),
    ];
    for (name, prob) in fixtures {
        let sol = solve_qp_ipm(&prob, &QpOptions::default(), || {
            Box::new(FeralSolverInterface::new())
        });
        assert_eq!(sol.status, QpStatus::PrimalInfeasible, "{name}");
        let cert = farkas_certificate(&prob, &[], &sol.y, &sol.z).expect("a ray");
        assert!(cert.verified && cert.value < 0.0, "{name}: {cert:?}");
        // The engine's own ray, checked against the data directly.
        let scale = sol.z.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        assert!(scale > 0.0 && sol.z.iter().all(|&v| v >= 0.0), "{name}");
        for j in 0..prob.n {
            let gtz: f64 = prob
                .g
                .iter()
                .filter(|t| t.col == j)
                .map(|t| t.val * sol.z[t.row])
                .sum();
            let r = (gtz - sol.z_lb[j] + sol.z_ub[j]) / scale;
            assert!(r.abs() < 1e-4, "{name}: column {j} residual {r:e}");
        }
    }
}
