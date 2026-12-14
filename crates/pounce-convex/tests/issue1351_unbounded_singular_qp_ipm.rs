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
/// nothing borrowed from the solver. Bound crossings are allowed to the
/// certificate's own slack, `1e-7` of the ray: a direction certified before
/// any projection still carries the feasible point's offset at `~1e-9`.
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
            !(uj < -1e-7 && prob.lb[j].is_finite()),
            "u[{j}] = {uj} leaves lb"
        );
        assert!(
            !(uj > 1e-7 && prob.ub[j].is_finite()),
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

/// The issue's model plus two boxed columns `x₃, x₄ ∈ [0, 10]` tied by
/// `x₃ + x₄ = rhs` (the row duplicated when `dup`). Still feasible and
/// unbounded along `(1, 1, 0, 0, 0)`; with `x1_ub` finite, bounded.
fn with_row(s: f64, rhs: f64, dup: bool, x1_ub: f64) -> QpProblem {
    let mut prob = instance_a(s, x1_ub);
    prob.n = 5;
    prob.c.extend([0.0, 0.0]);
    prob.lb.extend([0.0, 0.0]);
    prob.ub.extend([10.0, 10.0]);
    let rows = if dup { 2 } else { 1 };
    for r in 0..rows {
        prob.a.push(Triplet::new(r, 3, 1.0));
        prob.a.push(Triplet::new(r, 4, 1.0));
        prob.b.push(rhs);
    }
    prob
}

/// PR #1352 review: at `s ≥ 1e4` the solve stops at `‖x‖∞ ~ 1e6`, so the
/// feasible point's offset (`x₃ = x₄ = rhs/2`) is `~1e-6` of the ray and,
/// on columns `P` does not touch, survives the `null(P)` projection: `Au`
/// failed the row slack and the model stayed `OptimalInaccurate` whenever
/// `rhs ≠ 0`. The rows and held bounds are now projected out too.
#[test]
fn nonzero_rhs_row_offset_does_not_hide_the_ray() {
    for dup in [false, true] {
        for s in [400.0, 1e4, 1e5] {
            for rhs in [0.0, 1.0, 10.0] {
                let prob = with_row(s, rhs, dup, INF);
                let r = ipm(&prob);
                assert_eq!(
                    r.status,
                    QpStatus::DualInfeasible,
                    "dup = {dup}, s = {s}, rhs = {rhs}, x = {:?}",
                    r.x
                );
                assert_ray(&prob, &r.x);
                let xn = r.x.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
                assert!(
                    r.x[3].abs() < 1e-7 * xn && r.x[4].abs() < 1e-7 * xn,
                    "x = {:?}",
                    r.x
                );
            }
        }
    }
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
    for s in [1e4, 1e5] {
        let prob = with_row(s, 1.0, true, 1e6);
        let r = ipm(&prob);
        assert!(
            matches!(r.status, QpStatus::Optimal | QpStatus::OptimalInaccurate),
            "row twin s = {s}: {:?}, x = {:?}",
            r.status,
            r.x
        );
        assert!((r.x[1] - 1e6).abs() <= 1.0, "x = {:?}", r.x);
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

/// The issue's rate measurement, both branches: random integer QPs with 2–4
/// variables, `P = k·BᵀB` with `B` of rank `n − 1` (entries in `−3..3`), so
/// `null(P)` is exactly the integer cofactor vector `d` of `B`; `c` is signed
/// so `c·d < 0`, and the box admits `d`. Each draw is solved twice: as drawn
/// (unbounded) and with one bound blocking `d` (bounded, since `−d` ascends).
///
/// The issue measured 14/1014 false `OptimalInaccurate` at `k = 100` and
/// 24/983 at `k = 1000` (Python 0.20.0). Half the draws also carry a
/// nonzero-rhs row block on two extra boxed columns (PR #1352 review), and
/// `k` runs to `1e5`, where the solve stops near `‖x‖ ~ 1e6` and the feasible
/// point's offset is large enough to matter. Unbounded draws misreported at
/// `k = 100, 1e3, 1e4, 1e5`: 4, 28, 22, 27 of 600 on `main` before gh#1351;
/// 1, 6, 10, 15 with only the `null(P)` projection; none now. No bounded
/// twin reads as unbounded, but none ends `OptimalInaccurate` either (printed
/// as a count), so this sweep does not reach the reject branch: that branch
/// is pinned by the unit tests beside `inaccurate_runaway_is_unbounded`.
#[test]
#[ignore = "sweep, run with --ignored"]
fn planted_ray_sweep_both_branches() {
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn int(&mut self, lo: i64, hi: i64) -> i64 {
            lo + (self.next() % ((hi - lo + 1) as u64)) as i64
        }
    }
    fn det(m: &[Vec<i64>]) -> i64 {
        match m.len() {
            0 => 1,
            1 => m[0][0],
            _ => (0..m.len())
                .map(|j| {
                    let minor: Vec<Vec<i64>> = m[1..]
                        .iter()
                        .map(|r| {
                            r.iter()
                                .enumerate()
                                .filter(|&(k, _)| k != j)
                                .map(|(_, &v)| v)
                                .collect()
                        })
                        .collect();
                    let s = if j % 2 == 0 { 1 } else { -1 };
                    s * m[0][j] * det(&minor)
                })
                .sum(),
        }
    }
    let mut rng = Rng(0x1351_1351_dead_beef);
    for k in [1.0, 10.0, 100.0, 1000.0, 1e4, 1e5] {
        let (mut drawn, mut unb_wrong, mut bnd_wrong, mut bnd_inacc) = (0, 0, 0, 0);
        while drawn < 600 {
            let n = 2 + (rng.next() % 3) as usize;
            let b: Vec<Vec<i64>> = (0..n - 1)
                .map(|_| (0..n).map(|_| rng.int(-3, 3)).collect())
                .collect();
            // Cofactor vector: d_j = (−1)^j · det(B without column j).
            let mut d: Vec<i64> = (0..n)
                .map(|j| {
                    let minor: Vec<Vec<i64>> = b
                        .iter()
                        .map(|r| {
                            r.iter()
                                .enumerate()
                                .filter(|&(c, _)| c != j)
                                .map(|(_, &v)| v)
                                .collect()
                        })
                        .collect();
                    if j % 2 == 0 {
                        det(&minor)
                    } else {
                        -det(&minor)
                    }
                })
                .collect();
            if d.iter().all(|&v| v == 0) {
                continue;
            }
            let c: Vec<i64> = (0..n).map(|_| rng.int(-3, 3)).collect();
            let cd: i64 = c.iter().zip(&d).map(|(a, b)| a * b).sum();
            if cd == 0 {
                continue;
            }
            if cd > 0 {
                d.iter_mut().for_each(|v| *v = -*v);
            }
            let mut p_lower = vec![];
            for i in 0..n {
                for j in 0..=i {
                    let v: i64 = b.iter().map(|r| r[i] * r[j]).sum();
                    if v != 0 {
                        p_lower.push(Triplet::new(i, j, k * v as f64));
                    }
                }
            }
            let mut lb = vec![-INF; n];
            let mut ub = vec![INF; n];
            for j in 0..n {
                let lo = rng.int(-4, 3) as f64;
                match d[j].signum() {
                    1 => lb[j] = lo,
                    -1 => ub[j] = lo,
                    _ => {
                        if rng.next().is_multiple_of(2) {
                            lb[j] = lo;
                        }
                        if rng.next().is_multiple_of(2) {
                            ub[j] = lo + rng.int(0, 4) as f64;
                        }
                    }
                }
            }
            let mut unbounded = QpProblem {
                n,
                p_lower,
                c: c.iter().map(|&v| v as f64).collect(),
                a: vec![],
                b: vec![],
                g: vec![],
                h: vec![],
                lb: lb.clone(),
                ub: ub.clone(),
            };
            // PR #1352 review: half the draws get two boxed columns tied by
            // a nonzero-rhs equality row (duplicated half of those), and
            // sometimes an inequality row over them, so the feasible point's
            // offset sits on columns `P` does not touch.
            if rng.next().is_multiple_of(2) {
                let (ja, jb) = (n, n + 1);
                unbounded.n += 2;
                unbounded
                    .c
                    .extend([rng.int(-3, 3) as f64, rng.int(-3, 3) as f64]);
                unbounded.lb.extend([0.0, 0.0]);
                unbounded.ub.extend([10.0, 10.0]);
                let rhs = rng.int(1, 10) as f64;
                let rows = 1 + (rng.next() % 2) as usize;
                for r in 0..rows {
                    unbounded.a.push(Triplet::new(r, ja, 1.0));
                    unbounded.a.push(Triplet::new(r, jb, 1.0));
                    unbounded.b.push(rhs);
                }
                if rng.next().is_multiple_of(2) {
                    unbounded.g.push(Triplet::new(0, ja, 1.0));
                    unbounded.g.push(Triplet::new(0, jb, -1.0));
                    unbounded.h.push(rng.int(0, 5) as f64);
                }
            }
            let Some(jb) = (0..n).find(|&j| d[j] != 0) else {
                continue;
            };
            let mut bounded = unbounded.clone();
            if d[jb] > 0 {
                bounded.ub[jb] = bounded.lb[jb] + 5.0;
            } else {
                bounded.lb[jb] = bounded.ub[jb] - 5.0;
            }
            drawn += 1;
            let ru = ipm(&unbounded);
            if ru.status != QpStatus::DualInfeasible {
                unb_wrong += 1;
                eprintln!("k={k} unbounded {:?}: {unbounded:?}", ru.status);
            }
            let rb = ipm(&bounded);
            if rb.status == QpStatus::OptimalInaccurate {
                bnd_inacc += 1;
            }
            if !matches!(rb.status, QpStatus::Optimal | QpStatus::OptimalInaccurate) {
                bnd_wrong += 1;
                eprintln!("k={k} bounded {:?}: {bounded:?}", rb.status);
            }
        }
        eprintln!(
            "k={k}: {drawn} draws, unbounded misreported {unb_wrong}, \
             bounded misreported {bnd_wrong}, bounded OptimalInaccurate {bnd_inacc}"
        );
        assert_eq!(unb_wrong, 0, "k = {k}");
        assert_eq!(bnd_wrong, 0, "k = {k}");
    }
}
