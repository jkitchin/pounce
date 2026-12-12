//! gh#1347 — `qp-active-set` reported `Optimal` (every residual exactly 0) on
//! small integer LPs that are unbounded below, with multipliers of `2^53`.
//!
//! Two defects in `pounce-qp`'s Schur loop, one per LP below:
//!
//! * **The stationarity guard could not see the residual.** The simplex seed
//!   hands the engine a working set whose normals are dependent (both equality
//!   rows plus a bound). It factors without complaint, the multipliers come
//!   back as `‖g‖/ε`, and the guard that exists for exactly this case
//!   ("multipliers are only worth reading if they solve the system") summed
//!   the residual in plain floating point: `−1 − 2·2⁵³ + 2·2⁵³` reads `0`.
//!   It is now summed in doubled precision and reads `−1`.
//! * **The prune that guard triggers cycled.** On the second LP the guard
//!   fired, but the slot it pruned was re-added by its drift rate along the
//!   next step (the recession ray, `‖p‖∞ = 1.6e8`), until the repair budget
//!   ran out and the dependent set's `1e16` multipliers were reported
//!   `Optimal`. The Schur path now carries the refactor path's rate-aware
//!   rank-tabu.
//!
//! Oracle: closed form, cross-checked against POUNCE's IPM on identical data.
//! For `lp3`, `x = (−3, 0, 0)` is feasible and `d = (0, 1, 2)` has `A d = 0`,
//! respects both bounds and gives `c·d = −1`. For `lp4`, `d = (0, 0, 1, 2)`.
//! The bounded twin caps `x₂`, which leaves the same dependent working set at
//! the seed but a finite optimum `−5` at `x = (−3, 5, 10)`.

use pounce_convex::{
    ActiveSetOverrides, QpOptions, QpProblem, QpSolution, QpStatus, Triplet, solve_qp_active_set,
    solve_qp_ipm,
};
use pounce_feral::FeralSolverInterface;
use pounce_linsol::SparseSymLinearSolverInterface;

fn backend() -> Box<dyn SparseSymLinearSolverInterface> {
    Box::new(FeralSolverInterface::new())
}

fn active_set(prob: &QpProblem) -> QpSolution {
    let mut mk = backend;
    solve_qp_active_set(
        prob,
        &QpOptions::default(),
        &ActiveSetOverrides::default(),
        &mut mk,
    )
}

fn ipm(prob: &QpProblem) -> QpSolution {
    let mut mk = backend;
    solve_qp_ipm(prob, &QpOptions::default(), &mut mk)
}

const INF: f64 = f64::INFINITY;

/// The issue's first LP: `min −x₂` s.t. `x₁ − 2x₂ + x₃ = −3`,
/// `−3x₁ + 2x₂ − x₃ = 9`, `x₁ ≤ −3`, `x₃ ≥ −2`. Reported `Optimal` at
/// `x = (−3, 0, 0)`, `y = (2⁵³, 2⁵³)`, iteration 0.
fn lp3(x2_ub: f64) -> QpProblem {
    QpProblem {
        n: 3,
        p_lower: vec![],
        c: vec![0.0, -1.0, 0.0],
        a: vec![
            Triplet::new(0, 0, 1.0),
            Triplet::new(0, 1, -2.0),
            Triplet::new(0, 2, 1.0),
            Triplet::new(1, 0, -3.0),
            Triplet::new(1, 1, 2.0),
            Triplet::new(1, 2, -1.0),
        ],
        b: vec![-3.0, 9.0],
        g: vec![],
        h: vec![],
        lb: vec![-INF, -INF, -2.0],
        ub: vec![-3.0, x2_ub, INF],
    }
}

/// The issue's second LP: `min −2x₄` s.t. `−x₁ − x₂ + 2x₃ − x₄ = −2`,
/// `−3x₁ + 3x₂ − 2x₃ + x₄ = 16`, `x₁ ≤ −2`, `x₂ ≥ 3`. Reported `Optimal` at
/// `f = −1.39e7` after 13 iterations, `|y| = 1.1e16`, raw dual residual 12.
fn lp4() -> QpProblem {
    QpProblem {
        n: 4,
        p_lower: vec![],
        c: vec![0.0, 0.0, 0.0, -2.0],
        a: vec![
            Triplet::new(0, 0, -1.0),
            Triplet::new(0, 1, -1.0),
            Triplet::new(0, 2, 2.0),
            Triplet::new(0, 3, -1.0),
            Triplet::new(1, 0, -3.0),
            Triplet::new(1, 1, 3.0),
            Triplet::new(1, 2, -2.0),
            Triplet::new(1, 3, 1.0),
        ],
        b: vec![-2.0, 16.0],
        g: vec![],
        h: vec![],
        lb: vec![-INF, 3.0, -INF, -INF],
        ub: vec![-2.0, INF, INF, INF],
    }
}

#[test]
fn cancelled_stationarity_residual_is_not_an_optimum() {
    let prob = lp3(INF);
    assert_eq!(ipm(&prob).status, QpStatus::DualInfeasible, "oracle");
    let s = active_set(&prob);
    assert_eq!(
        s.status,
        QpStatus::DualInfeasible,
        "x = {:?}, y = {:?}, obj = {}",
        s.x,
        s.y,
        s.obj
    );
}

#[test]
fn pruned_slot_does_not_re_enter_on_its_drift_rate() {
    let prob = lp4();
    assert_eq!(ipm(&prob).status, QpStatus::DualInfeasible, "oracle");
    let s = active_set(&prob);
    assert_eq!(
        s.status,
        QpStatus::DualInfeasible,
        "x = {:?}, y = {:?}, obj = {}",
        s.x,
        s.y,
        s.obj
    );
}

/// The other branch: same rows, same seed working set, a finite optimum.
#[test]
fn bounded_twin_still_solves() {
    let prob = lp3(5.0);
    let reference = ipm(&prob);
    assert_eq!(reference.status, QpStatus::Optimal, "oracle");
    assert!(
        (reference.obj + 5.0).abs() < 1e-6,
        "oracle obj {}",
        reference.obj
    );
    let s = active_set(&prob);
    assert_eq!(s.status, QpStatus::Optimal);
    assert!((s.obj + 5.0).abs() < 1e-9, "obj {}", s.obj);
    let res = s.kkt_residuals(&prob);
    assert!(res.kkt_error() < 1e-8, "{res:?}");
    assert!(s.y.iter().all(|y| y.abs() < 1e6), "multipliers {:?}", s.y);
}

/// The adversary's measurement, reproduced: 12 000 random integer LPs (and
/// one-term QPs), 2–4 variables, half built around a pair of rows that agree
/// up to sign on a subset of their columns. Before the fix 6 came back solved
/// where the IPM said `DualInfeasible`; after, none, and no objective or
/// status disagrees. About a minute, so not on every `cargo test`.
#[test]
#[ignore = "sweep, ~1 min; run with --ignored"]
fn random_dependent_pair_sweep_matches_ipm() {
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn int(&mut self, lo: i64, hi: i64) -> f64 {
            (lo + (self.next() % ((hi - lo + 1) as u64)) as i64) as f64
        }
    }
    fn draw(r: &mut Rng, dependent: bool, quadratic: bool) -> QpProblem {
        let n = 2 + (r.next() % 3) as usize;
        let m = 1 + (r.next() % 2) as usize;
        let mut rows = vec![vec![0.0; n]; m];
        for row in rows.iter_mut() {
            for v in row.iter_mut() {
                *v = r.int(-3, 3);
            }
        }
        if dependent && m == 2 {
            let k = 1 + (r.next() as usize % (n - 1));
            let s = if r.next().is_multiple_of(2) {
                1.0
            } else {
                -1.0
            };
            let (head, tail) = rows.split_at_mut(1);
            for (dst, src) in tail[0][k..].iter_mut().zip(&head[0][k..]) {
                *dst = s * src;
            }
        }
        let mut a = vec![];
        for (i, row) in rows.iter().enumerate() {
            for (j, &v) in row.iter().enumerate() {
                if v != 0.0 {
                    a.push(Triplet::new(i, j, v));
                }
            }
        }
        let x0: Vec<f64> = (0..n).map(|_| r.int(-3, 3)).collect();
        let b = rows
            .iter()
            .map(|row| row.iter().zip(&x0).map(|(a, x)| a * x).sum())
            .collect();
        let (mut lb, mut ub) = (vec![-INF; n], vec![INF; n]);
        for j in 0..n {
            match r.next() % 4 {
                0 => lb[j] = x0[j] - r.int(0, 2),
                1 => ub[j] = x0[j] + r.int(0, 2),
                2 => {}
                _ => {
                    lb[j] = x0[j] - r.int(0, 2);
                    ub[j] = x0[j] + r.int(0, 2);
                }
            }
        }
        let c = (0..n).map(|_| r.int(-2, 2)).collect();
        let mut p_lower = vec![];
        if quadratic {
            let j = (r.next() as usize) % n;
            p_lower.push(Triplet::new(j, j, r.int(1, 3)));
        }
        QpProblem {
            n,
            p_lower,
            c,
            a,
            b,
            g: vec![],
            h: vec![],
            lb,
            ub,
        }
    }

    let solved = |s: QpStatus| matches!(s, QpStatus::Optimal | QpStatus::OptimalInaccurate);
    let mut r = Rng(0x9e37_79b9_7f4a_7c15);
    let mut bad = Vec::new();
    for k in 0..12_000 {
        let prob = draw(&mut r, k % 2 == 0, k % 5 == 0);
        let (a, b) = (active_set(&prob), ipm(&prob));
        let agree = if solved(a.status) && solved(b.status) {
            (a.obj - b.obj).abs() <= 1e-5 * (1.0 + b.obj.abs())
        } else {
            a.status == b.status
        };
        if !agree {
            bad.push(format!("{:?}/{:?} {prob:?}", a.status, b.status));
        }
    }
    assert!(
        bad.is_empty(),
        "{} disagreements, first: {}",
        bad.len(),
        bad[0]
    );
}

// ---- The verification layer, fed the points the unfixed engine returned ----

use pounce_convex::{SecondOrderVerdict, verify_status};
use pounce_qp::QpStatus as ActiveSetStatus;

fn claimed(prob: &QpProblem, x: &[f64], y: &[f64], z_lb: &[f64], z_ub: &[f64]) -> QpStatus {
    let sol = QpSolution {
        status: QpStatus::Optimal,
        x: x.to_vec(),
        y: y.to_vec(),
        z: vec![],
        z_lb: z_lb.to_vec(),
        z_ub: z_ub.to_vec(),
        obj: prob.c.iter().zip(x).map(|(c, x)| c * x).sum(),
        iters: 0,
        iterates: Vec::new(),
    };
    verify_status(
        ActiveSetStatus::Optimal,
        None,
        SecondOrderVerdict::NotChecked,
        &sol,
        prob,
        &QpOptions::default(),
    )
}

#[test]
fn verifier_refuses_lp3_point() {
    let p53 = 2f64.powi(53);
    let s = claimed(
        &lp3(INF),
        &[-3.0, 0.0, 0.0],
        &[p53, p53],
        &[0.0; 3],
        &[2.0 * p53, 0.0, 0.0],
    );
    assert_ne!(s, QpStatus::Optimal);
}

#[test]
fn verifier_refuses_lp4_point() {
    let s = claimed(
        &lp4(),
        &[-2.0, 3.0, 3_484_331.924_103_697_3, 6_968_664.848_207_395],
        &[1.101_223_539_980_136e16, 1.101_223_539_980_136_2e16],
        &[0.0, 2.202_447_079_960_271_6e16, 0.0, 0.0],
        &[4.404_894_159_920_544e16, 0.0, 0.0, 0.0],
    );
    assert_ne!(s, QpStatus::Optimal);
}

/// The verifier's other branch: large multipliers that a nonsingular, merely
/// ill-conditioned working set *does* determine. Two equality rows at angle
/// `δ = 1e-9` pin `x = (1, 1)`; balancing `c = (0, −1)` takes `y ≈ ±1/δ`, a
/// multiplier-to-gradient ratio of about `2e9`, with about seven correct
/// digits. That is a solve, and it must stay one.
///
/// Why not closer to the cutoff: below `δ ≈ 1e-10` the model itself stops
/// being well posed at the default tolerances. `(0, 2)` violates the second
/// row by `δ`, inside `tol`, and `d = (−1, 1)` has `‖Ad‖ = δ`; the IPM then
/// reports `DualInfeasible` and this engine `Optimal` at `−2`, both
/// tolerance-legal. Measured over `δ = 1e-4 … 1e-14`.
#[test]
fn ill_conditioned_but_nonsingular_vertex_keeps_its_verdict() {
    let delta = 1e-9;
    let prob = QpProblem {
        n: 2,
        p_lower: vec![],
        c: vec![0.0, -1.0],
        a: vec![
            Triplet::new(0, 0, 1.0),
            Triplet::new(0, 1, 1.0),
            Triplet::new(1, 0, 1.0),
            Triplet::new(1, 1, 1.0 + delta),
        ],
        b: vec![2.0, 2.0 + delta],
        g: vec![],
        h: vec![],
        lb: vec![-INF; 2],
        ub: vec![INF; 2],
    };
    let reference = ipm(&prob);
    assert_eq!(reference.status, QpStatus::Optimal, "oracle");
    let s = active_set(&prob);
    assert_eq!(s.status, QpStatus::Optimal, "y = {:?}", s.y);
    assert!(
        (reference.obj + 1.0).abs() < 1e-4,
        "oracle obj {}",
        reference.obj
    );
    assert!((s.obj + 1.0).abs() < 1e-6, "obj {}", s.obj);
    // The multipliers really are large: this fixture reaches the branch.
    assert!(s.y.iter().any(|y| y.abs() > 1e8), "y = {:?}", s.y);
}
