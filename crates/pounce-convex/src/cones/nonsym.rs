//! Generic 3-D non-symmetric-cone machinery, shared by the exponential and
//! power cones (and any future 3-D [`BarrierCone`]).
//!
//! A non-symmetric cone has no Nesterov–Todd scaling point; the path-following
//! driver instead needs, per iterate, three cone-agnostic ingredients built
//! only from the barrier oracles:
//!
//! - the **shadow primal iterate** `x̃ = −F'_*(z)`
//!   ([`BarrierCone::conjugate_point`]);
//! - the **dual-aware primal–dual scaling** `M = WᵀW` (the Tunçel scaling
//!   specialized to 3-D, computed by a BFGS update — Dahl & Andersen 2021),
//!   whose defining secants are the `W`-free identities `M·s = z`, `M·x̃ = s̃`;
//! - the **third-order term** `F'''(s)[u, v]` for the nonsymmetric corrector
//!   ([`BarrierCone::barrier_third`]).
//!
//! The scaling is here, generic over the cone. The cones supply the other two in
//! closed form, from the pieces they share ([`slope_one_to_two`],
//! [`log_barrier_third`]).

use super::BarrierCone;

// --- small fixed-size 3-vector / 3×3 helpers ------------------------------

#[inline]
fn dot3(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// The root `t > 0` of `f(t) = target` for an increasing concave `f` with
/// `f(0) = 0` and a slope between 1 and 2, given as `t ↦ (f(t), f′(t))`. `None`
/// unless `target > 0`.
///
/// Newton from `target/2`, which is never past the root, so concavity makes the
/// iterates increase to it.
pub(crate) fn slope_one_to_two(target: f64, f: impl Fn(f64) -> (f64, f64)) -> Option<f64> {
    if !(target > 0.0 && target.is_finite()) {
        return None;
    }
    let mut t = 0.5 * target;
    for _ in 0..50 {
        let (value, slope) = f(t);
        let step = (target - value) / slope;
        t += step;
        if step.abs() <= 4.0 * f64::EPSILON * t {
            break;
        }
    }
    (t > 0.0).then_some(t)
}

/// The dual-aware **primal–dual scaling** of a 3-D non-symmetric cone (Tunçel's
/// scaling in three dimensions; Dahl & Andersen 2021, §5–6), as the matrix
/// `M⁻¹` that the KKT system's `(z, z)` block and every right-hand side need.
///
/// pounce's convention is `s` primal and `z` dual, so in Dahl–Andersen's
/// letters `x = s` and `s_DA = z`. With the shadow points `x̃ = −∇F*(z)` and
/// `s̃ = −∇F(s)`, the scaling is defined by `M⁻¹·z = s` and `M⁻¹·s̃ = x̃`.
#[derive(Debug, Clone)]
pub struct NonsymScaling {
    /// `M⁻¹`, symmetric positive definite.
    pub minv: [[f64; 3]; 3],
    /// `M⁻¹·z`: the slack `s` itself, unless `M` is the Hessian (see
    /// [`scaling`]).
    pub minv_z: [f64; 3],
    /// `M⁻¹·s̃`, the shadow primal point `x̃`.
    pub x_tilde: [f64; 3],
}

impl NonsymScaling {
    /// Apply `M⁻¹`.
    #[inline]
    pub fn apply(&self, v: &[f64; 3]) -> [f64; 3] {
        self.minv.map(|row| dot3(&row, v))
    }
}

/// How far from the central path, as `μμ̃ − 1`, a block has to be for the
/// primal–dual scaling. Closer than this the scaling's secants are differences
/// of nearly equal vectors, and the Hessian it tends to is as good.
const OFF_CENTRE: f64 = 1e-13;

/// The scaling [`NonsymScaling`] at `(s, z)`. `None` if `⟨s, z⟩ ≤ 0`.
///
/// `M⁻¹` is a sum of three rank-one terms with positive weights, so it is formed
/// without inverting `M`, whose condition number grows like `1/ψ²` near the
/// boundary:
///
/// ```text
///   M⁻¹ = s·sᵀ/⟨s,z⟩ + δ_p·δ_pᵀ/⟨δ_p,δ_d⟩ + c·w·wᵀ,   δ_p = s − μx̃, δ_d = z − μs̃.
/// ```
///
/// The first two are the secants. `w = z × s̃` is the direction they leave, and
/// `c` makes `M` agree with `μ∇²F(s)` along `n = s × x̃` (the BFGS update of
/// `μ∇²F(s)`). On the central path the secants degenerate and `M = μ∇²F(s)`.
pub(crate) fn scaling<C: BarrierCone>(cone: &C, s: &[f64], z: &[f64]) -> Option<NonsymScaling> {
    let s = [s[0], s[1], s[2]];
    let z = [z[0], z[1], z[2]];
    let sz = dot3(&s, &z);
    // NaN-safe: also rejects a NaN product.
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    if !(sz > 0.0) {
        return None;
    }
    let mu = sz / 3.0;
    let primal_dual = || {
        let x_tilde = cone.conjugate_point(&z)?;
        let mut g = [0.0; 3];
        cone.barrier_grad(&s, &mut g);
        let s_tilde = g.map(|v| -v);
        // `δ_p` and `w` are orthogonal to `z`. Both are small differences when
        // the block is near the path, so what rounding leaves along `z` would
        // be large beside them, and `z` is long near the boundary: take it out.
        let d_p: [f64; 3] = std::array::from_fn(|i| s[i] - mu * x_tilde[i]);
        let along = dot3(&d_p, &z) / sz;
        let d_p: [f64; 3] = std::array::from_fn(|i| d_p[i] - along * s[i]);
        let d_d: [f64; 3] = std::array::from_fn(|i| z[i] - mu * s_tilde[i]);
        let gap = dot3(&d_p, &d_d);
        if gap <= OFF_CENTRE * sz {
            return None;
        }
        let n = cross3(&s, &x_tilde);
        let w = cross3(&z, &s_tilde);
        let along = dot3(&w, &z) / dot3(&z, &z);
        let w: [f64; 3] = std::array::from_fn(|i| w[i] - along * z[i]);
        let nw = dot3(&n, &w);
        let c = dot3(&n, &cone.barrier_hess_solve(&s, &n)) / (mu * nw * nw);
        if !(c > 0.0 && c.is_finite()) {
            return None;
        }
        let entry = |i: usize, j: usize| s[i] * s[j] / sz + d_p[i] * d_p[j] / gap + c * w[i] * w[j];
        Some(NonsymScaling {
            minv: std::array::from_fn(|i| std::array::from_fn(|j| entry(i, j))),
            minv_z: s,
            x_tilde,
        })
    };
    primal_dual().or_else(|| {
        let col = |k: usize| {
            let e = std::array::from_fn(|i| if i == k { 1.0 / mu } else { 0.0 });
            cone.barrier_hess_solve(&s, &e)
        };
        let mut sc = NonsymScaling {
            minv: [col(0), col(1), col(2)],
            minv_z: s,
            x_tilde: s.map(|v| v / mu),
        };
        sc.minv_z = sc.apply(&z);
        sc.minv
            .iter()
            .flatten()
            .all(|v| v.is_finite())
            .then_some(sc)
    })
}

/// `F'''(p)[u, v]` for a barrier `F = −log ψ − c_y·log y − c_z·log z`, the form
/// of both 3-D cones, given `ψ`, `∇ψ`, `∇²ψ·u`, `∇²ψ·v` and `∇³ψ[u, v]` at `p`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn log_barrier_third(
    psi: f64,
    grad: &[f64; 3],
    hess_u: &[f64; 3],
    hess_v: &[f64; 3],
    third: &[f64; 3],
    (c_y, c_z): (f64, f64),
    p: &[f64],
    u: &[f64; 3],
    v: &[f64; 3],
) -> [f64; 3] {
    let (gu, gv) = (dot3(grad, u) / psi, dot3(grad, v) / psi);
    let along_grad = dot3(u, hess_v) / psi - 2.0 * gu * gv;
    let c = [0.0, c_y, c_z];
    std::array::from_fn(|i| {
        let log_term = if c[i] == 0.0 {
            0.0
        } else {
            2.0 * c[i] * (u[i] / p[i]) * (v[i] / p[i]) / p[i]
        };
        (gu * hess_v[i] + gv * hess_u[i] + along_grad * grad[i] - third[i]) / psi - log_term
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cones::{ExponentialCone, PowerCone};

    /// Validate the machinery on one cone: the shadow-point round-trip, the
    /// scaling's defining secants `M·s = z`, `M·x̃ = s̃` (with
    /// `M` SPD), and the third-derivative homogeneity identity
    /// `F'''(s)[s, v] = −2∇²F·v`.
    fn check_machinery<C: BarrierCone>(cone: &C, pts: &[[f64; 3]]) {
        // --- shadow-point round-trip: d = −∇F(p) ⇒ recover p. ---
        for &p in pts {
            let mut g = [0.0; 3];
            cone.barrier_grad(&p, &mut g);
            let d = [-g[0], -g[1], -g[2]];
            assert!(cone.in_dual_cone(&d, 1e-12), "−∇F(p) must be dual-interior");
            let xt = cone.conjugate_point(&d).expect("dual-interior");
            for k in 0..3 {
                assert!(
                    (xt[k] - p[k]).abs() < 1e-8,
                    "round-trip[{k}] {} vs {}",
                    xt[k],
                    p[k]
                );
            }
        }

        // --- scaling secants on off-path pairs (s, z = −∇F(s2)), s2 ≁ s. ---
        for i in 0..pts.len() {
            for j in 0..pts.len() {
                if i == j {
                    continue;
                }
                let s = pts[i];
                let mut g = [0.0; 3];
                cone.barrier_grad(&pts[j], &mut g);
                let z = [-g[0], -g[1], -g[2]];
                let sc = match scaling(cone, &s, &z) {
                    Some(sc) => sc,
                    None => continue, // (rare) numerically on-path: skip
                };
                let mz = sc.apply(&z);
                cone.barrier_grad(&s, &mut g);
                let mst = sc.apply(&[-g[0], -g[1], -g[2]]);
                for k in 0..3 {
                    assert!(
                        (mz[k] - s[k]).abs() < 1e-10,
                        "secant M⁻¹·z=s [{k}]: {} vs {}",
                        mz[k],
                        s[k]
                    );
                    assert!(
                        (mst[k] - sc.x_tilde[k]).abs() < 1e-10,
                        "secant M⁻¹·s̃=x̃ [{k}]: {} vs {}",
                        mst[k],
                        sc.x_tilde[k]
                    );
                }
            }
        }

        // --- third-derivative homogeneity: F'''(s)[s, v] = −2∇²F·v. ---
        let vs = [[1.0, 0.0, 0.0], [0.3, -0.7, 1.1], [-2.0, 0.5, 0.4]];
        for &p in pts {
            let mut hl = [0.0; 6];
            cone.barrier_hess_lower(&p, &mut hl);
            for v in vs {
                let hv = [
                    hl[0] * v[0] + hl[1] * v[1] + hl[3] * v[2],
                    hl[1] * v[0] + hl[2] * v[1] + hl[4] * v[2],
                    hl[3] * v[0] + hl[4] * v[1] + hl[5] * v[2],
                ];
                let back = cone.barrier_hess_solve(&p, &hv);
                let t3 = cone.barrier_third(&p, &p, &v);
                for k in 0..3 {
                    assert!(
                        (t3[k] + 2.0 * hv[k]).abs() < 1e-11 * (1.0 + hv[k].abs()),
                        "F'''[s,v][{k}] {} vs −2Hv {}",
                        t3[k],
                        -2.0 * hv[k]
                    );
                    assert!((back[k] - v[k]).abs() < 1e-12, "∇²F·v solved for v");
                }
            }
        }
    }

    /// The same identities a relative `delta` from the boundary, where the
    /// Hessian's condition number is near `1/delta²`: rounding may cost
    /// `1/delta`, not more.
    ///
    /// `near(t)` is such a point for each `t` in a neighbourhood of 0.
    fn check_near_boundary<C: BarrierCone>(cone: &C, near: impl Fn(f64) -> [f64; 3], delta: f64) {
        let tol = 1e-13 / delta;
        let close = |a: &[f64; 3], b: &[f64; 3], what: &str| {
            let size = b.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            for k in 0..3 {
                assert!(
                    (a[k] - b[k]).abs() < tol * size,
                    "{what} at {delta:e}: {a:?} vs {b:?}"
                );
            }
        };
        let shadow = |p: &[f64; 3]| {
            let mut g = [0.0; 3];
            cone.barrier_grad(p, &mut g);
            g.map(|v| -v)
        };
        let s = near(0.0);
        let s_tilde = shadow(&s);
        close(&cone.conjugate_point(&s_tilde).unwrap(), &s, "round-trip");
        close(&cone.barrier_hess_solve(&s, &s_tilde), &s, "∇²F·p = −∇F");

        // A dual point beside the ray that s is complementary to, so that both
        // are near the boundary and off the central path.
        let z = shadow(&near(delta.sqrt()));
        let sc = scaling(cone, &s, &z).unwrap();
        close(&sc.apply(&z), &s, "M⁻¹·z = s");
        close(&sc.apply(&s_tilde), &sc.x_tilde, "M⁻¹·s̃ = x̃");
    }

    #[test]
    fn exponential_cone_near_its_boundary() {
        for delta in [1e-4, 1e-8, 1e-10] {
            for x in [-3.0, 0.0, 2.0] {
                let near = |t: f64| [x + t, 1.5, 1.5 * ((x + t) / 1.5).exp() * (1.0 + delta)];
                check_near_boundary(&ExponentialCone, near, delta);
            }
        }
    }

    #[test]
    fn power_cone_near_its_boundary() {
        for delta in [1e-4, 1e-8, 1e-10] {
            for alpha in [0.2, 0.5, 0.85] {
                let near = |t: f64| {
                    let (y, z) = (0.7 + t, 2.0_f64);
                    [-y.powf(alpha) * z.powf(1.0 - alpha) * (1.0 - delta), y, z]
                };
                check_near_boundary(&PowerCone::new(alpha), near, delta);
            }
        }
    }

    /// `F'''` against the difference of two Hessians, at points where that is
    /// accurate.
    fn check_third<C: BarrierCone>(cone: &C, p: [f64; 3]) {
        let hess = |p: &[f64; 3], v: &[f64; 3]| {
            let mut h = [0.0; 6];
            cone.barrier_hess_lower(p, &mut h);
            [
                h[0] * v[0] + h[1] * v[1] + h[3] * v[2],
                h[1] * v[0] + h[2] * v[1] + h[4] * v[2],
                h[3] * v[0] + h[4] * v[1] + h[5] * v[2],
            ]
        };
        let (u, v) = ([0.4, -0.3, 0.7], [-0.2, 0.5, 0.6]);
        let step = 1e-5;
        let at = |sign: f64| std::array::from_fn(|i| p[i] + sign * step * u[i]);
        let (up, down) = (hess(&at(1.0), &v), hess(&at(-1.0), &v));
        let t = cone.barrier_third(&p, &u, &v);
        for k in 0..3 {
            let fd = (up[k] - down[k]) / (2.0 * step);
            assert!((t[k] - fd).abs() < 1e-6 * (1.0 + fd.abs()), "{t:?}: {fd}");
        }
    }

    #[test]
    fn third_derivatives_match_differences_of_hessians() {
        check_third(&ExponentialCone, [-1.0, 2.0, 3.0]);
        check_third(&ExponentialCone, [0.5, 1.5, 4.0]);
        for alpha in [0.3, 0.5, 0.7] {
            check_third(&PowerCone::new(alpha), [-0.5, 1.2, 3.0]);
            check_third(&PowerCone::new(alpha), [0.1, 0.7, 0.9]);
        }
    }

    #[test]
    fn machinery_on_exponential_cone() {
        use std::f64::consts::E;
        check_machinery(
            &ExponentialCone,
            &[
                [0.0, 1.0, E],
                [-1.0, 2.0, 3.0],
                [0.5, 1.5, 4.0],
                [-2.0, 0.7, 1.2],
            ],
        );
    }

    #[test]
    fn machinery_on_power_cone() {
        let pts = [
            [0.0, 1.0, 1.0],
            [0.3, 2.0, 1.5],
            [-0.5, 1.2, 3.0],
            [0.1, 0.7, 0.9],
        ];
        for alpha in [0.5, 0.3, 0.7] {
            check_machinery(&PowerCone::new(alpha), &pts);
        }
    }
}
