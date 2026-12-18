//! gh#1386 — `qp-ipm` reported `NumericalFailure` on small unbounded integer
//! LPs when one equality row is a combination of the others.
//!
//! The solve itself was right: it ended `DualInfeasible` on a ray exact to
//! `1e-11`. The last test on that verdict,
//! `active_set::ray_survives_cleaning`, projects the ray onto the null space
//! of the equality rows through a KKT matrix regularized by `ρ`, and took the
//! smallest `ρ` that *factored*. With dependent rows the last pivot is `−ρ`
//! plus round-off, so at `ρ = 1e-32` it is noise, and the "projection" came
//! back `~0` (instance L2) or off by `1e-3` (instance A). The ray was judged
//! not to survive and the verdict withdrawn. Each solve is now checked to be a
//! projection before it is used.
//!
//! Oracles are closed form: every datum is a small integer and each ray is
//! checked by hand below. The bounded twins cap a column the ray needs.

use pounce_convex::{QpOptions, QpProblem, QpSolution, QpStatus, Triplet, solve_qp_ipm};
use pounce_feral::FeralSolverInterface;
use pounce_linsol::SparseSymLinearSolverInterface;

const INF: f64 = f64::INFINITY;

fn backend() -> Box<dyn SparseSymLinearSolverInterface> {
    Box::new(FeralSolverInterface::new())
}

fn ipm(prob: &QpProblem, use_hsde: bool) -> QpSolution {
    let opts = QpOptions {
        use_hsde,
        ..QpOptions::default()
    };
    let mut mk = backend;
    solve_qp_ipm(prob, &opts, &mut mk)
}

fn lp(c: &[f64], rows: &[&[f64]], b: &[f64], lb: &[f64], ub: &[f64]) -> QpProblem {
    let mut a = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        for (j, &v) in row.iter().enumerate() {
            if v != 0.0 {
                a.push(Triplet::new(i, j, v));
            }
        }
    }
    QpProblem {
        n: c.len(),
        p_lower: vec![],
        c: c.to_vec(),
        a,
        b: b.to_vec(),
        g: vec![],
        h: vec![],
        lb: lb.to_vec(),
        ub: ub.to_vec(),
    }
}

/// The issue's instance. Ray `(0, 0, 1, -2)`, `c·d = -2`; `x = 0` is feasible.
/// `third` is the redundant row (twice the first in the issue).
fn instance_a(third: &[f64], b: &[f64], x2_ub: f64) -> QpProblem {
    lp(
        &[1.0, -1.0, -2.0, 0.0],
        &[&[1.0, -1.0, 2.0, 1.0], &[-1.0, -2.0, 2.0, 1.0], third],
        b,
        &[-3.0, 0.0, -INF, -INF],
        &[INF, INF, x2_ub, INF],
    )
}

const TWICE_FIRST: [f64; 4] = [2.0, -2.0, 4.0, 2.0];

/// The instance reported on gh#1034. Its rows force `x₀ = x₃ = 1`, `x₂ = 0`,
/// `x₄ = x₁ - 2`, so the objective is `4 - x₁`: ray `(0, 1, 0, 0, 1)`.
fn instance_l2(x1_ub: f64) -> QpProblem {
    lp(
        &[2.0, 0.0, -1.0, 0.0, -1.0],
        &[
            &[1.0, 2.0, 2.0, -1.0, -2.0],
            &[-1.0, -1.0, 2.0, 0.0, 1.0],
            &[0.0, 2.0, 0.0, 2.0, -2.0],
            &[2.0, 4.0, 4.0, -2.0, -4.0],
        ],
        &[4.0, -3.0, 6.0, 8.0],
        &[-INF, 0.0, -INF, 1.0, -4.0],
        &[1.0, x1_ub, INF, 3.0, INF],
    )
}

fn assert_unbounded_along(prob: &QpProblem, ray: &[f64], use_hsde: bool) {
    let r = ipm(prob, use_hsde);
    assert_eq!(
        r.status,
        QpStatus::DualInfeasible,
        "use_hsde = {use_hsde}, x = {:?}",
        r.x
    );
    let dn = r.x.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let rn = ray.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    for (x, d) in r.x.iter().zip(ray) {
        assert!((x / dn - d / rn).abs() < 1e-7, "x = {:?}", r.x);
    }
}

#[test]
fn redundant_multiple_row_does_not_hide_the_ray() {
    for use_hsde in [true, false] {
        let a = instance_a(&TWICE_FIRST, &[0.0; 3], INF);
        assert_unbounded_along(&a, &[0.0, 0.0, 1.0, -2.0], use_hsde);
        let l2 = instance_l2(INF);
        assert_unbounded_along(&l2, &[0.0, 1.0, 0.0, 0.0, 1.0], use_hsde);
    }
}

/// Dependent without being parallel: the third row is a combination of the
/// first two, so no duplicate-row filter would see it.
#[test]
fn redundant_combination_row_does_not_hide_the_ray() {
    for k in [1.0, 2.0, 3.0, -1.0, -2.0] {
        let third = [1.0 - k, -1.0 - 2.0 * k, 2.0 + 2.0 * k, 1.0 + k];
        let prob = instance_a(&third, &[0.0; 3], INF);
        assert_unbounded_along(&prob, &[0.0, 0.0, 1.0, -2.0], true);
    }
}

/// The same rows with the ray capped: `x₁ = -2x₀` and `f = 3x₀ - 2x₂`, so
/// `-109` at `x₂ = 50`; and `4 - 50` for L2.
#[test]
fn bounded_twins_keep_their_optimum() {
    for (prob, f) in [
        (instance_a(&TWICE_FIRST, &[0.0; 3], 50.0), -109.0),
        (instance_l2(50.0), -46.0),
    ] {
        let r = ipm(&prob, true);
        assert_eq!(r.status, QpStatus::Optimal);
        assert!((r.obj - f).abs() < 1e-6, "obj = {}", r.obj);
    }
}

/// The ray is still there, the feasible set is not: the third row contradicts
/// the first.
#[test]
fn inconsistent_redundant_row_is_infeasible_not_unbounded() {
    let prob = instance_a(&TWICE_FIRST, &[0.0, 0.0, 1.0], INF);
    assert_eq!(ipm(&prob, true).status, QpStatus::PrimalInfeasible);
}

/// The models cleaning exists to refuse, with a dependent row added so that
/// the small `ρ` are rejected and a larger one has to tell the wedge from a
/// ray: `min -x₀`, `ε·x₀ + x₁ + x₂ = 1`, `x ≥ 0`, optimum `x₀ = 1/ε`.
#[test]
fn wedge_with_a_redundant_row_is_never_unbounded() {
    for e in 5..=14 {
        for k in [2.0, 3.0] {
            let eps = 10f64.powi(-e);
            let prob = lp(
                &[-1.0, 0.0, 0.0],
                &[&[eps, 1.0, 1.0], &[k * eps, k, k]],
                &[1.0, k],
                &[0.0; 3],
                &[INF; 3],
            );
            for use_hsde in [true, false] {
                let r = ipm(&prob, use_hsde);
                assert_ne!(r.status, QpStatus::DualInfeasible, "eps = {eps}, k = {k}");
            }
        }
    }
}

/// A dense 250-variable QP with a built-in ray and no redundant row, where the
/// projection is good but its stationarity residual is above the tolerance at
/// every `ρ`: the round-off of `P/δ` is `1e-5` on its own. The residual ranks
/// the `ρ`; used as a veto it withdrew this verdict.
#[test]
fn large_dense_qp_ray_is_not_vetoed_by_round_off() {
    let n = 250;
    let mut s = 2u64
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(n as u64);
    let mut unit = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    for _ in 0..9 {
        unit();
    }
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let mut d = vec![0.0; n];
    for v in &mut d {
        if unit() < 0.5 {
            *v = 2.0 * unit() - 1.0;
        }
    }
    let x0: Vec<f64> = (0..n).map(|_| 3.0 * (2.0 * unit() - 1.0)).collect();
    let k = (0..n).fold(0, |k, j| if d[j].abs() > d[k].abs() { j } else { k });
    // A random row orthogonal to `d`.
    let perp = |unit: &mut dyn FnMut() -> f64| {
        let mut w: Vec<f64> = (0..n)
            .map(|_| {
                unit();
                2.0 * unit() - 1.0
            })
            .collect();
        w[k] = 0.0;
        w[k] = -dot(&w, &d) / d[k];
        w
    };
    let rows: Vec<Vec<f64>> = (0..n / 2).map(|_| perp(&mut unit)).collect();
    let b: Vec<f64> = rows.iter().map(|w| dot(w, &x0)).collect();
    let (mut lb, mut ub) = (vec![-INF; n], vec![INF; n]);
    for j in 0..n {
        if d[j] >= 0.0 && unit() < 0.6 {
            lb[j] = x0[j] - unit();
        }
        if d[j] <= 0.0 && unit() < 0.6 {
            ub[j] = x0[j] + unit();
        }
    }
    let mut c: Vec<f64> = (0..n).map(|_| 2.0 * unit() - 1.0).collect();
    if dot(&c, &d) > 0.0 {
        c.iter_mut().for_each(|v| *v = -*v);
    }
    let q = perp(&mut unit);
    let refs: Vec<&[f64]> = rows.iter().map(Vec::as_slice).collect();
    let mut prob = lp(&c, &refs, &b, &lb, &ub);
    for i in 0..n {
        for j in 0..=i {
            prob.p_lower.push(Triplet::new(i, j, q[i] * q[j]));
        }
    }
    assert_eq!(ipm(&prob, true).status, QpStatus::DualInfeasible);
}
