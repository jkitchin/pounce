//! gh#1498: a PSD cone beside an exponential or power cone. The pair used to
//! be refused with `NumericalFailure` at 0 iterations.
//!
//! Each test takes a different branch: which non-symmetric cone, whether the
//! PSD block binds and with what nullity, whether it is split first, and what
//! else is in the product. Every optimal point is checked against the KKT
//! conditions of the problem as posed ([`assert_kkt`]), which for a convex
//! problem prove it optimal, so a dual that came back wrong fails too.

use pounce_common::debug::{Checkpoint, DebugAction, DebugHook, DebugState};
use pounce_convex::{
    ConeSpec, QpOptions, QpProblem, QpSolution, QpStatus, QpWarmStart, Triplet, solve_socp_ipm,
    solve_socp_ipm_debug, solve_socp_ipm_warm,
};
use pounce_feral::FeralSolverInterface;
use pounce_linsol::SparseSymLinearSolverInterface;
use std::f64::consts::SQRT_2;

fn backend() -> Box<dyn SparseSymLinearSolverInterface> {
    Box::new(FeralSolverInterface::new())
}

/// `min cᵀx s.t. h − Gx ∈ K` with nothing else.
fn conic(n: usize, c: &[f64], g: &[(usize, usize, f64)], h: &[f64]) -> QpProblem {
    QpProblem {
        n,
        p_lower: vec![],
        c: c.to_vec(),
        a: vec![],
        b: vec![],
        g: g.iter().map(|&(i, j, v)| Triplet::new(i, j, v)).collect(),
        h: h.to_vec(),
        lb: vec![],
        ub: vec![],
    }
}

fn solve(p: &QpProblem, cones: &[ConeSpec]) -> QpSolution {
    solve_socp_ipm(p, cones, &QpOptions::default(), backend)
}

/// Whether the `svec` block `v` plus `eps·I` has a Cholesky factor.
fn is_psd(v: &[f64], n: usize, eps: f64) -> bool {
    let mut m = vec![vec![0.0; n]; n];
    let mut k = 0;
    for j in 0..n {
        for i in j..n {
            m[i][j] = if i == j { v[k] + eps } else { v[k] / SQRT_2 };
            k += 1;
        }
    }
    for j in 0..n {
        for i in j..n {
            let dot: f64 = (0..j).map(|q| m[i][q] * m[j][q]).sum();
            let d = m[i][j] - dot;
            if i == j {
                if d <= 0.0 {
                    return false;
                }
                m[j][j] = d.sqrt();
            } else {
                m[i][j] = d / m[j][j];
            }
        }
    }
    true
}

/// Whether `v` is within `eps` of the cone (its dual if `dual`).
fn in_cone(v: &[f64], cone: &ConeSpec, dual: bool, eps: f64) -> bool {
    match *cone {
        ConeSpec::Nonneg(_) => v.iter().all(|&a| a >= -eps),
        ConeSpec::SecondOrder(_) => v[0] + eps >= v[1..].iter().map(|a| a * a).sum::<f64>().sqrt(),
        ConeSpec::Psd(n) => is_psd(v, n, eps),
        // K = {y·exp(x/y) ≤ z, y > 0}; K* = {−u·exp(v/u − 1) ≤ w, u < 0}.
        ConeSpec::Exponential if dual => {
            v[0] < eps && -v[0] * (v[1] / v[0] - 1.0).exp() <= v[2] + eps
        }
        ConeSpec::Exponential => v[1] > -eps && v[1] * (v[0] / v[1]).exp() <= v[2] + eps,
        ConeSpec::Power(a) => {
            let (ya, zb) = if dual { (a, 1.0 - a) } else { (1.0, 1.0) };
            let (y, z) = (v[1].max(0.0) / ya, v[2].max(0.0) / zb);
            v[0].abs() <= y.powf(a) * z.powf(1.0 - a) + eps
        }
    }
}

/// `sol` is optimal for `p`, by the KKT conditions of `p` itself. The
/// tolerance is one the interior point alone does not reach (it leaves `1e-9`
/// to `1e-5`), so this also tests that the active-set polish ran on the PSD
/// block.
#[track_caller]
fn assert_kkt(p: &QpProblem, cones: &[ConeSpec], sol: &QpSolution) {
    const EPS: f64 = 1e-11;
    assert_eq!(sol.status, QpStatus::Optimal, "iters {}", sol.iters);
    let x = &sol.x;
    let mut grad = p.c.clone();
    for t in &p.p_lower {
        grad[t.row] += t.val * x[t.col];
        if t.row != t.col {
            grad[t.col] += t.val * x[t.row];
        }
    }
    let mut r_eq: Vec<f64> = p.b.iter().map(|b| -b).collect();
    for t in &p.a {
        grad[t.col] += t.val * sol.y[t.row];
        r_eq[t.row] += t.val * x[t.col];
    }
    let mut s = p.h.clone();
    for t in &p.g {
        grad[t.col] += t.val * sol.z[t.row];
        s[t.row] -= t.val * x[t.col];
    }
    let mut gap: f64 = s.iter().zip(&sol.z).map(|(a, b)| a * b).sum();
    for i in 0..p.n {
        if let Some(&l) = p.lb.get(i).filter(|l| l.is_finite()) {
            assert!(x[i] >= l - EPS && sol.z_lb[i] >= -EPS);
            grad[i] -= sol.z_lb[i];
            gap += (x[i] - l) * sol.z_lb[i];
        }
        if let Some(&u) = p.ub.get(i).filter(|u| u.is_finite()) {
            assert!(x[i] <= u + EPS && sol.z_ub[i] >= -EPS);
            grad[i] += sol.z_ub[i];
            gap += (u - x[i]) * sol.z_ub[i];
        }
    }
    assert!(grad.iter().all(|g| g.abs() < EPS), "stationarity {grad:?}");
    assert!(r_eq.iter().all(|r| r.abs() < EPS), "equalities {r_eq:?}");
    assert!(gap.abs() < EPS, "complementarity {gap}");
    let mut off = 0;
    for c in cones {
        let of = off..off + c.dim();
        off = of.end;
        let (sb, zb) = (&s[of.clone()], &sol.z[of]);
        assert!(in_cone(sb, c, false, EPS), "slack {sb:?} not in {c:?}");
        assert!(in_cone(zb, c, true, EPS), "dual {zb:?} not in dual {c:?}");
    }
    assert_eq!(off, p.h.len());
}

#[track_caller]
fn assert_near(got: f64, want: f64, tol: f64) {
    assert!((got - want).abs() <= tol, "{got} vs {want}");
}

/// The reproducer: `min t` over `(x, 1, t) ∈ K_exp`, `[[1, x], [x, 1]] ⪰ 0`.
fn reproducer() -> (QpProblem, Vec<ConeSpec>) {
    (
        conic(
            2,
            &[0.0, 1.0],
            &[(0, 0, -1.0), (2, 1, -1.0), (4, 0, -SQRT_2)],
            &[0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        ),
        vec![ConeSpec::Exponential, ConeSpec::Psd(2)],
    )
}

#[test]
fn exponential_with_a_binding_psd_block() {
    let (p, cones) = reproducer();
    let sol = solve(&p, &cones);
    assert_kkt(&p, &cones, &sol);
    let e = (-1.0f64).exp();
    assert_near(sol.x[0], -1.0, 1e-11);
    assert_near(sol.x[1], e, 1e-11);
    // The multiplier is unique: Z = (e⁻¹/2)·[[1, 1], [1, 1]].
    for (i, want) in [(3, e / 2.0), (4, e / SQRT_2), (5, e / 2.0)] {
        assert_near(sol.z[i], want, 1e-11);
    }
}

/// The warm entry had a refusal of its own.
#[test]
fn warm_entry_solves_it_too() {
    let (p, cones) = reproducer();
    let cold = solve(&p, &cones);
    let ws = QpWarmStart::from_solution(&cold);
    let sol = solve_socp_ipm_warm(&p, &cones, &ws, &QpOptions::default(), backend);
    assert_kkt(&p, &cones, &sol);
}

#[test]
fn debug_entry_solves_it_too() {
    #[derive(Default)]
    struct Count(usize);
    impl DebugHook for Count {
        fn at_checkpoint(&mut self, st: &mut dyn DebugState) -> DebugAction {
            self.0 += usize::from(st.checkpoint() == Checkpoint::IterStart);
            DebugAction::Resume
        }
    }
    let (p, cones) = reproducer();
    let mut hook = Count::default();
    let sol = solve_socp_ipm_debug(&p, &cones, &QpOptions::default(), &mut hook, backend);
    assert_kkt(&p, &cones, &sol);
    assert!(hook.0 > 1);
}

/// `max x` over `(x, y, w) ∈ K_pow(0.3)`, `w ≤ 4`, `[[1, y], [y, 1]] ⪰ 0`:
/// `y = 1`, `w = 4`, `x = 4^0.7`. The PSD block comes first, so the 3-D block
/// does not start at row 0.
#[test]
fn power_with_a_binding_psd_block() {
    let p = conic(
        3,
        &[-1.0, 0.0, 0.0],
        &[
            (1, 1, -SQRT_2),
            (3, 0, -1.0),
            (4, 1, -1.0),
            (5, 2, -1.0),
            (6, 2, 1.0),
        ],
        &[1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 4.0],
    );
    let cones = [ConeSpec::Psd(2), ConeSpec::Power(0.3), ConeSpec::Nonneg(1)];
    let sol = solve(&p, &cones);
    assert_kkt(&p, &cones, &sol);
    assert_near(sol.obj, -(4f64.powf(0.7)), 1e-6);
}

/// The other side of the activity branch: `x ≥ −1` binds and
/// `[[9, x], [x, 9]]` stays positive definite, so its multiplier is 0.
#[test]
fn psd_block_that_does_not_bind() {
    let p = conic(
        2,
        &[0.0, 1.0],
        &[(0, 0, -1.0), (2, 1, -1.0), (4, 0, -SQRT_2), (6, 0, -1.0)],
        &[0.0, 1.0, 0.0, 9.0, 0.0, 9.0, 1.0],
    );
    let cones = [ConeSpec::Exponential, ConeSpec::Psd(2), ConeSpec::Nonneg(1)];
    let sol = solve(&p, &cones);
    assert_kkt(&p, &cones, &sol);
    assert_near(sol.x[0], -1.0, 1e-6);
    assert!(sol.z[3..6].iter().all(|z| z.abs() < 1e-6), "{:?}", sol.z);
}

/// `(x + 1)·I + 11ᵀ ⪰ 0` of order 3 binds at `x = −1` with nullity 2.
#[test]
fn psd_block_with_nullity_two() {
    let r = SQRT_2;
    let p = conic(
        2,
        &[0.0, 1.0],
        &[
            (0, 0, -1.0),
            (2, 1, -1.0),
            (3, 0, -1.0),
            (6, 0, -1.0),
            (8, 0, -1.0),
        ],
        &[0.0, 1.0, 0.0, 2.0, r, r, 2.0, r, 2.0],
    );
    let cones = [ConeSpec::Exponential, ConeSpec::Psd(3)];
    let sol = solve(&p, &cones);
    assert_kkt(&p, &cones, &sol);
    assert_near(sol.x[0], -1.0, 1e-6);
}

/// Two disjoint `2×2` blocks and a `1×1` one inside one `Psd(5)`, which is
/// split before the solve; the multiplier must come back on the posed rows.
/// `min t` with `exp(x + y + w) ≤ t`, `|x| ≤ 1`, `|y| ≤ 1`, `w ≥ −1`.
#[test]
fn block_diagonal_psd_block_is_split_and_put_back() {
    let p = conic(
        4,
        &[0.0, 0.0, 0.0, 1.0],
        &[
            (0, 0, -1.0),
            (0, 1, -1.0),
            (0, 2, -1.0),
            (2, 3, -1.0),
            (4, 0, -SQRT_2),  // (1, 0)
            (13, 1, -SQRT_2), // (3, 2)
            (17, 2, -1.0),    // (4, 4)
        ],
        &[
            0.0, 1.0, 0.0, // exponential
            1.0, 0.0, 0.0, 0.0, 0.0, // column 0
            1.0, 0.0, 0.0, 0.0, // column 1
            1.0, 0.0, 0.0, // column 2
            1.0, 0.0, // column 3
            1.0, // column 4
        ],
    );
    let cones = [ConeSpec::Exponential, ConeSpec::Psd(5)];
    let sol = solve(&p, &cones);
    assert_kkt(&p, &cones, &sol);
    assert_near(sol.x[3], (-3.0f64).exp(), 1e-6);
}

/// A connected but sparse block (tridiagonal, order 4). The clique split of
/// the symmetric path returns a multiplier that is zero off the pattern and
/// need not be positive semidefinite, so this path keeps the block whole;
/// [`assert_kkt`] tests that multiplier against the full cone.
#[test]
fn connected_sparse_psd_block_has_a_dual_in_the_cone() {
    // M − xI ⪰ 0, M = tridiag(1; 2, 1, 3, 2; 1), and exp(−x) ≤ t.
    let r = SQRT_2;
    let p = conic(
        2,
        &[0.0, 1.0],
        &[
            (0, 0, 1.0),
            (2, 1, -1.0),
            (3, 0, 1.0),
            (7, 0, 1.0),
            (10, 0, 1.0),
            (12, 0, 1.0),
        ],
        &[0.0, 1.0, 0.0, 2.0, r, 0.0, 0.0, 1.0, r, 0.0, 3.0, r, 2.0],
    );
    let cones = [ConeSpec::Exponential, ConeSpec::Psd(4)];
    let sol = solve(&p, &cones);
    assert_kkt(&p, &cones, &sol);
}

/// Maximum-determinant model, the usual reason to want the pair:
/// `min ⟨M, X⟩ − log det X` has `X = M⁻¹` and value `2 + log det M`.
/// `log det X ≥ Σ log Lᵢᵢ` with `[[X, L], [Lᵀ, diag(L)]] ⪰ 0`, `L` lower
/// triangular.
#[test]
fn log_det_known_optimum() {
    let r = SQRT_2;
    // x = (X00, X10, X11, L00, L10, L11, t0, t1); M = [[2, 1], [1, 2]].
    let p = conic(
        8,
        &[2.0, 2.0, 2.0, 0.0, 0.0, 0.0, -1.0, -1.0],
        &[
            (0, 0, -1.0), // (0,0) = X00
            (1, 1, -r),   // (1,0) = X10
            (2, 3, -r),   // (2,0) = L00
            (4, 2, -1.0), // (1,1) = X11
            (5, 4, -r),   // (2,1) = L10
            (6, 5, -r),   // (3,1) = L11
            (7, 3, -1.0), // (2,2) = L00
            (9, 5, -1.0), // (3,3) = L11
            (10, 6, -1.0),
            (12, 3, -1.0),
            (13, 7, -1.0),
            (15, 5, -1.0),
        ],
        &[
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, // PSD
            0.0, 1.0, 0.0, 0.0, 1.0, 0.0, // two exponentials
        ],
    );
    let cones = [
        ConeSpec::Psd(4),
        ConeSpec::Exponential,
        ConeSpec::Exponential,
    ];
    let sol = solve(&p, &cones);
    assert_kkt(&p, &cones, &sol);
    assert_near(sol.obj, 2.0 + 3f64.ln(), 1e-11);
    for (got, want) in sol.x.iter().zip([2.0 / 3.0, -1.0 / 3.0, 2.0 / 3.0]) {
        assert_near(*got, want, 1e-11);
    }
}

/// Every kind of block and row at once: a quadratic objective, an equality,
/// variable bounds, and orthant, second-order, PSD, exponential and power
/// cones.
#[test]
fn every_kind_of_block_together() {
    let r = SQRT_2;
    let mut p = conic(
        4,
        &[-1.0, -2.0, 0.5, 1.0],
        &[
            (0, 0, 1.0),  // x0 ≤ 1.5
            (2, 0, -1.0), // ‖(x0, x1)‖ ≤ 2
            (3, 1, -1.0),
            (5, 1, -r), // [[2, x1], [x1, 1]] ⪰ 0
            (7, 0, -1.0),
            (9, 3, -1.0),  // exp(x0) ≤ x3
            (10, 2, -1.0), // |x2| ≤ x3^0.4
            (11, 3, -1.0),
        ],
        &[
            1.5, 2.0, 0.0, 0.0, 2.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0,
        ],
    );
    p.p_lower = vec![Triplet::new(0, 0, 1.0), Triplet::new(1, 1, 0.1)];
    p.a = vec![Triplet::new(0, 0, 1.0), Triplet::new(0, 2, 1.0)];
    p.b = vec![0.2];
    p.lb = vec![f64::NEG_INFINITY, -5.0, -0.25, f64::NEG_INFINITY];
    p.ub = vec![f64::INFINITY, 5.0, f64::INFINITY, 10.0];
    let cones = [
        ConeSpec::Nonneg(1),
        ConeSpec::SecondOrder(3),
        ConeSpec::Psd(2),
        ConeSpec::Exponential,
        ConeSpec::Power(0.4),
    ];
    let sol = solve(&p, &cones);
    assert_kkt(&p, &cones, &sol);
}

/// `exp(x) ≤ 0.1` and `|x| ≤ 1` have no common point.
#[test]
fn infeasible_pair_is_certified() {
    let p = conic(
        1,
        &[1.0],
        &[(0, 0, -1.0), (4, 0, -SQRT_2)],
        &[0.0, 1.0, 0.1, 1.0, 0.0, 1.0],
    );
    let cones = [ConeSpec::Exponential, ConeSpec::Psd(2)];
    assert_eq!(solve(&p, &cones).status, QpStatus::PrimalInfeasible);
}

/// `min x` with `exp(x) ≤ t` has no lower bound; the PSD block is on `y`.
#[test]
fn unbounded_beside_a_psd_block_is_certified() {
    let p = conic(
        3,
        &[1.0, 0.0, 0.0],
        &[(0, 0, -1.0), (2, 1, -1.0), (4, 2, -SQRT_2)],
        &[0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
    );
    let cones = [ConeSpec::Exponential, ConeSpec::Psd(2)];
    assert_eq!(solve(&p, &cones).status, QpStatus::DualInfeasible);
}

/// A random model (generator seed 5594) on which the second-order term taken
/// in the unscaled coordinates went into a cycle of growing `μ` and ended
/// `OptimalInaccurate` after 400 iterations. It takes 9 with the term taken in
/// the scaled ones (`PsdCone::scaled_corrector`).
#[test]
fn second_order_term_does_not_cycle() {
    let mut p = conic(
        2,
        &[4.447269261659943, 3.2930205395733037],
        &[
            (1, 1, 2.1754307313878636),
            (3, 0, -0.1922903740977329),
            (3, 1, -1.4190902234823854),
            (4, 0, 2.0140940255596766),
            (5, 0, -0.08741875060944733),
            (6, 0, 0.6756641023367489),
            (7, 0, -0.2659944940154667),
            (7, 1, 0.5012424785507168),
        ],
        &[
            1.5135291570072125,
            -0.7766840628856051,
            0.9460673699993902,
            0.8931909864054092,
            2.1555634842933826,
            0.45387563431322875,
            0.6798825376020513,
            0.6487539231521865,
            1.9842091235117791,
        ],
    );
    p.p_lower = vec![
        Triplet::new(0, 0, 0.09977259736810028),
        Triplet::new(1, 0, 0.49606595819061994),
        Triplet::new(1, 1, 2.466423059707335),
    ];
    let cones = [
        ConeSpec::Psd(2),
        ConeSpec::Psd(2),
        ConeSpec::Power(0.26009663030956065),
    ];
    let sol = solve(&p, &cones);
    assert_kkt(&p, &cones, &sol);
    assert!(sol.iters <= 20, "{} iterations", sol.iters);
}
