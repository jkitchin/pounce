//! gh#1430: one exp/power block on (or near) a face of its cone must not cost
//! the rest of the problem its active-set polish.
//!
//! The polish (gh#1085, gh#1090) used to give up on the whole product when any
//! block had `s₁ = 0` or `s₂ = 0`, leaving every coordinate at the IPM's
//! `~1e-5` under an `Optimal` status. Each test below takes one branch of the
//! per-block active set in `crate::nonsym_polish`, always beside ordinary
//! smooth-boundary blocks whose accuracy is what used to be lost.
//!
//! Oracles are closed forms: Hölder's equality case for the p-norm, the Gibbs
//! distribution for the entropy.

use pounce_convex::{
    ConeSpec, QpOptions, QpProblem, QpSolution, QpStatus, Triplet, solve_socp_ipm,
};
use pounce_feral::FeralSolverInterface;
use pounce_linsol::SparseSymLinearSolverInterface;

fn backend() -> Box<dyn SparseSymLinearSolverInterface> {
    Box::new(FeralSolverInterface::new())
}

fn solve(prob: &QpProblem, cones: &[ConeSpec]) -> QpSolution {
    solve_socp_ipm(prob, cones, &QpOptions::default(), backend)
}

fn inf_err(x: &[f64], want: &[f64]) -> f64 {
    x.iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

/// The issue's vector (`numpy` `default_rng(7)`, six normals after three).
const A6: [f64; 6] = [-0.8906, -0.4547, -0.9916, 0.0601, 1.3402, -0.4922];

/// `min ‖x‖_p s.t. aᵀx = 1` over `(x, r, t)`: `Σr = t`, and
/// `|xᵢ| ≤ rᵢ^{1/p} t^{1−1/p}`. `mirror` swaps the roles of `s₁` and `s₂`, so
/// a zero `rᵢ` is the other face of the power cone.
fn pnorm(a: &[f64], p: f64, mirror: bool) -> (QpProblem, Vec<ConeSpec>, Vec<f64>) {
    let n = a.len();
    let q = p / (p - 1.0);
    let norm_q: f64 = a.iter().map(|v| v.abs().powf(q)).sum();
    let want = a
        .iter()
        .map(|v| v.signum() * v.abs().powf(q - 1.0) / norm_q)
        .collect();
    let nv = 2 * n + 1;
    let mut c = vec![0.0; nv];
    c[2 * n] = 1.0;
    let mut eq = Vec::new();
    let mut g = Vec::new();
    let (rr, rt) = if mirror { (2, 1) } else { (1, 2) };
    for i in 0..n {
        if a[i] != 0.0 {
            eq.push(Triplet::new(0, i, a[i]));
        }
        eq.push(Triplet::new(1, n + i, 1.0));
        g.push(Triplet::new(3 * i, i, -1.0));
        g.push(Triplet::new(3 * i + rr, n + i, -1.0));
        g.push(Triplet::new(3 * i + rt, 2 * n, -1.0));
    }
    eq.push(Triplet::new(1, 2 * n, -1.0));
    let prob = QpProblem {
        n: nv,
        p_lower: vec![],
        c,
        a: eq,
        b: vec![1.0, 0.0],
        g,
        h: vec![0.0; 3 * n],
        lb: vec![],
        ub: vec![],
    };
    let alpha = if mirror { 1.0 - 1.0 / p } else { 1.0 / p };
    (prob, vec![ConeSpec::Power(alpha); n], want)
}

/// `max −Σ pᵢ log pᵢ s.t. Σp = 1, Σ i·pᵢ = μ` over `(p, t)`, with
/// `(tᵢ, pᵢ, 1) ∈ K_exp`. The optimum is `pᵢ ∝ e^{λi}`; `μ` is computed from
/// `λ`, so no root finding is needed.
fn entropy(lambda: f64) -> (QpProblem, Vec<ConeSpec>, Vec<f64>) {
    let n = 8;
    let w: Vec<f64> = (0..n).map(|i| (lambda * i as f64).exp()).collect();
    let z: f64 = w.iter().sum();
    let want: Vec<f64> = w.iter().map(|v| v / z).collect();
    let mu = want.iter().enumerate().map(|(i, p)| i as f64 * p).sum();
    let mut c = vec![0.0; 2 * n];
    let (mut eq, mut g, mut h) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..n {
        c[n + i] = -1.0;
        eq.push(Triplet::new(0, i, 1.0));
        if i > 0 {
            eq.push(Triplet::new(1, i, i as f64));
        }
        g.push(Triplet::new(3 * i, n + i, -1.0));
        g.push(Triplet::new(3 * i + 1, i, -1.0));
        h.extend_from_slice(&[0.0, 0.0, 1.0]);
    }
    let prob = QpProblem {
        n: 2 * n,
        p_lower: vec![],
        c,
        a: eq,
        b: vec![1.0, mu],
        g,
        h,
        lb: vec![],
        ub: vec![],
    };
    (prob, vec![ConeSpec::Exponential; n], want)
}

/// Append a block on three new variables (or constants, where `None`), with
/// costs `cost`, that does not interact with the rest of the problem.
fn append_block(
    prob: &mut QpProblem,
    cones: &mut Vec<ConeSpec>,
    cone: ConeSpec,
    rows: [Option<f64>; 3],
    fixed: [f64; 3],
) {
    let m = prob.h.len();
    for q in 0..3 {
        prob.h.push(fixed[q]);
        if let Some(cost) = rows[q] {
            prob.g.push(Triplet::new(m + q, prob.n, -1.0));
            prob.c.push(cost);
            prob.n += 1;
        }
    }
    cones.push(cone);
}

fn check(name: &str, prob: &QpProblem, cones: &[ConeSpec], want: &[f64], bound: f64) -> QpSolution {
    let sol = solve(prob, cones);
    let err = inf_err(&sol.x[..want.len()], want);
    assert_eq!(sol.status, QpStatus::Optimal, "{name}");
    assert!(err < bound, "{name}: |x − x*|∞ = {err:e}, x = {:?}", sol.x);
    sol
}

/// Exact power face, both sides: `a₀ = 0` puts `x₀ = r₀ = 0`. Was `1.5e-5`
/// (p = 1.5) and `1.1e-4` (p = 3).
#[test]
fn power_block_on_a_face() {
    let mut a = A6;
    a[0] = 0.0;
    for p in [1.5, 3.0, 10.0] {
        for mirror in [false, true] {
            let (prob, cones, want) = pnorm(&a, p, mirror);
            let sol = check(&format!("p={p} {mirror}"), &prob, &cones, &want, 1e-12);
            assert!(sol.x[0].abs() < 1e-13, "x₀ = {:e}", sol.x[0]);
        }
    }
}

/// Near a power face, from clearly smooth to beyond double precision: the
/// first guess holds the block on the face, and the polished multipliers have
/// to send it back to the smooth boundary. Was `6.6e-6` at `a₀ = 1e-3`.
#[test]
fn power_block_near_a_face() {
    for p in [1.5, 3.0, 10.0] {
        for mirror in [false, true] {
            for e in [1, 2, 3, 4, 6, 9, 13] {
                for sign in [1.0, -1.0] {
                    let mut a = A6;
                    a[0] = sign * 10f64.powi(-e);
                    let (prob, cones, want) = pnorm(&a, p, mirror);
                    let name = format!("p={p} {mirror} a0={:e}", a[0]);
                    check(&name, &prob, &cones, &want, 1e-12);
                }
            }
        }
    }
}

/// Several blocks at once: two on the face, one near it.
#[test]
fn several_power_blocks_on_and_near_faces() {
    let mut a = A6;
    a[0] = 0.0;
    a[2] = 1e-3;
    a[5] = 0.0;
    for p in [1.5, 3.0, 10.0] {
        let (prob, cones, want) = pnorm(&a, p, false);
        check(&format!("p={p}"), &prob, &cones, &want, 1e-12);
    }
}

/// Near the exp face `s₁ = 0`: the smallest `pᵢ` runs from `1e-2` to `1e-46`.
/// Was `2.2e-6` at μ = 0.05 (λ ≈ −3) and `6.1e-7` at μ = 0.01 (λ ≈ −4.6).
#[test]
fn exp_blocks_near_the_face() {
    for lambda in [
        -0.3, -1.0, -2.0, -3.0, -3.5, -4.6, -7.0, -9.0, -15.0, 3.0, 4.6,
    ] {
        let (prob, cones, want) = entropy(lambda);
        check(&format!("λ={lambda}"), &prob, &cones, &want, 1e-12);
    }
}

/// Exactly on the exp face: `(−1, r, 1)` with cost on `r` alone is optimal at
/// `r = 0` with dual `(0, 1, 0)`, a point of the closure of the dual cone the
/// certificate has to accept.
#[test]
fn exp_block_on_the_face() {
    let (mut prob, mut cones, want) = entropy(-1.0);
    let exp = ConeSpec::Exponential;
    let rows = [None, Some(1.0), None];
    append_block(&mut prob, &mut cones, exp, rows, [-1.0, 0.0, 1.0]);
    let sol = check("exp face", &prob, &cones, &want, 1e-12);
    assert!(sol.x[16].abs() < 1e-13, "r = {:e}", sol.x[16]);
}

/// A block at the apex, exp and power: every coordinate costs, `z ∈ int K*`.
#[test]
fn block_at_the_apex() {
    let (mut prob, mut cones, want) = entropy(-1.0);
    let rows = [Some(-1.0), Some(3.0), Some(3.0)];
    append_block(&mut prob, &mut cones, ConeSpec::Exponential, rows, [0.0; 3]);
    let sol = check("exp apex", &prob, &cones, &want, 1e-12);
    assert!(inf_err(&sol.x[16..], &[0.0; 3]) < 1e-13);

    let (mut prob, mut cones, want) = pnorm(&A6, 1.5, false);
    let rows = [Some(0.1), Some(1.0), Some(1.0)];
    append_block(&mut prob, &mut cones, ConeSpec::Power(0.4), rows, [0.0; 3]);
    let sol = check("power apex", &prob, &cones, &want, 1e-12);
    assert!(inf_err(&sol.x[13..], &[0.0; 3]) < 1e-13);
}

/// An inactive block (interior slack, zero dual) beside a face block.
#[test]
fn inactive_block_beside_a_face_block() {
    let mut a = A6;
    a[0] = 0.0;
    let (mut prob, mut cones, want) = pnorm(&a, 1.5, false);
    // s = (x₁, 5, 5), |x₁| < 1.
    let m = prob.h.len();
    prob.g.push(Triplet::new(m, 1, -1.0));
    prob.h.extend_from_slice(&[0.0, 5.0, 5.0]);
    cones.push(ConeSpec::Power(0.5));
    check("inactive", &prob, &cones, &want, 1e-12);
}

/// The polish's guess compares slacks with duals, and scaling the cost scales
/// only the duals. At a cost of `1e-4` every near-face block read as inactive
/// and the polish stalled (`x` off by `5e-5` to `4e-3` at `Optimal`); at `1e3`
/// to `1e4` the interior-point loop itself ended `NumericalFailure`, at a
/// scale-relative KKT error of 30–50, on models it solves exactly at cost `1`.
/// The answer `x` does not depend on the cost scale.
#[test]
fn cost_scale_does_not_matter() {
    let mut a = A6;
    a[4] = -0.02;
    for p in [1.05, 1.3, 2.0, 3.0, 8.0] {
        for scale in [1e-6, 1e-4, 1e-2, 1e2, 1e3, 1e4, 1e6] {
            let (mut prob, cones, want) = pnorm(&a, p, false);
            for v in prob.c.iter_mut() {
                *v *= scale;
            }
            check(
                &format!("p={p} scale={scale:e}"),
                &prob,
                &cones,
                &want,
                1e-11,
            );
        }
    }
    for scale in [1e-4, 1e4] {
        let (mut prob, cones, want) = entropy(-4.6);
        for v in prob.c.iter_mut() {
            *v *= scale;
        }
        check(
            &format!("entropy scale={scale:e}"),
            &prob,
            &cones,
            &want,
            1e-11,
        );
    }
}

/// Second-order blocks beside exp/power ones used to turn the polish off for
/// the whole product (`x` off by `1e-6` to `3e-5`). One block of each kind:
/// inactive (`‖p‖ ≤ 2` around an entropy), active (`‖p − c‖ ≤ ρ` cutting the
/// unconstrained optimum off) and at its apex (`(u, u, u) ∈ SOC₃` with a cost
/// on `u`, so `u = 0`).
#[test]
fn second_order_blocks_beside_exp_blocks() {
    let n = 8;
    let soc_rows = |prob: &mut QpProblem, cones: &mut Vec<ConeSpec>, h0: f64, shift: &[f64]| {
        let m = prob.h.len();
        prob.h.push(h0);
        for i in 0..n {
            prob.g.push(Triplet::new(m + 1 + i, i, -1.0));
            prob.h.push(-shift[i]);
        }
        cones.push(ConeSpec::SecondOrder(n + 1));
    };

    // Inactive: the entropy optimum is unchanged.
    let (mut prob, mut cones, want) = entropy(-1.0);
    soc_rows(&mut prob, &mut cones, 2.0, &[0.0; 8]);
    check("inactive SOC", &prob, &cones, &want, 1e-12);

    // Apex: u = 0 beside the entropy.
    let (mut prob, mut cones, want) = entropy(-1.0);
    let m = prob.h.len();
    for q in 0..3 {
        prob.g.push(Triplet::new(m + q, prob.n, -1.0));
    }
    prob.h.extend_from_slice(&[0.0; 3]);
    prob.c.push(1.0);
    prob.n += 1;
    cones.push(ConeSpec::SecondOrder(3));
    let sol = check("SOC apex", &prob, &cones, &want, 1e-12);
    assert!(sol.x[2 * n].abs() < 1e-13, "u = {:e}", sol.x[2 * n]);

    // Active: a ball of radius 0.06 around `c = p* + δ`, with `δ` in the
    // constraints' null space (`Σδ = Σ i·δᵢ = 0`) and `‖δ‖ = 0.122`, so the
    // ball meets the feasible set and excludes the optimum. No closed form:
    // the point must sit on the sphere and satisfy the KKT conditions, which
    // an unpolished point does to only ~1e-6.
    let (mut prob, mut cones, want) = entropy(-1.0);
    let rho = 0.06;
    let mut center = want.clone();
    for (ci, di) in center.iter_mut().zip([0.05, -0.1, 0.05]) {
        *ci += di;
    }
    soc_rows(&mut prob, &mut cones, rho, &center);
    let sol = solve(&prob, &cones);
    assert_eq!(sol.status, QpStatus::Optimal);
    let p = &sol.x[..n];
    let dist: f64 = p
        .iter()
        .zip(&center)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt();
    assert!((dist - rho).abs() < 1e-15, "‖p − c‖ = {dist}");
    // Stationarity of max H(p) on the ball, Σp = 1, Σ i·pᵢ = μ:
    // −log pᵢ − 1 = y₀ + i·y₁ + κ(pᵢ − cᵢ) for some y and κ. Solve for them
    // from three rows and check all eight.
    let r: Vec<f64> = p.iter().map(|v| -v.ln() - 1.0).collect();
    let d: Vec<f64> = p.iter().zip(&center).map(|(v, c)| v - c).collect();
    // Solve [1 i dᵢ] (y₀, y₁, κ) = rᵢ from rows 0, 1, 2 and check the rest.
    let m3 = [[1.0, 0.0, d[0]], [1.0, 1.0, d[1]], [1.0, 2.0, d[2]]];
    let det = |m: [[f64; 3]; 3]| {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let dm = det(m3);
    let mut coef = [0.0; 3];
    for (k, c) in coef.iter_mut().enumerate() {
        let mut mk = m3;
        for row in 0..3 {
            mk[row][k] = r[row];
        }
        *c = det(mk) / dm;
    }
    for i in 0..n {
        let fit = coef[0] + coef[1] * i as f64 + coef[2] * d[i];
        assert!((fit - r[i]).abs() < 1e-10, "row {i}: {fit} vs {}", r[i]);
    }
}

/// A Farkas ray leaves every exp block it does not involve on the dual face
/// `{0} × ℝ₊²`, which the strict-interior dual tests reject for a positive
/// tolerance as well as a negative one. An exp model made infeasible by a
/// second-order block (a ball around the uniform distribution that misses the
/// moment constraint; the nearest feasible point is 0.545 away) ended
/// `NumericalFailure` with a valid certificate in hand; its orthant twin was
/// already `PrimalInfeasible`.
#[test]
fn exp_model_infeasible_through_a_second_order_block() {
    let n = 8;
    for rho in [0.3, 0.5, 0.54] {
        let (mut prob, mut cones, _) = entropy(-1.0);
        let m = prob.h.len();
        prob.h.push(rho);
        for i in 0..n {
            prob.g.push(Triplet::new(m + 1 + i, i, -1.0));
            prob.h.push(-1.0 / n as f64);
        }
        cones.push(ConeSpec::SecondOrder(n + 1));
        let sol = solve(&prob, &cones);
        assert_eq!(sol.status, QpStatus::PrimalInfeasible, "ρ = {rho}");
    }
}
