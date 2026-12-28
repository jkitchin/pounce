//! One model, stated in many units: the answer and the verdict are the model's.
//!
//! `tol` is absolute, so a row of size `1e-9` held at any point at all, a cone
//! block in units of `1e6` asked for more digits than there are, and a model
//! with both was called optimal at a wrong point, infeasible, or unbounded.
//!
//! Each random model is solved in ordinary units, checked there by its KKT
//! residuals, and then in units of its own for every variable, every row and
//! the objective. The rule under test branches on the cone (each is scaled only
//! by what maps it onto itself), on the engine, and on the verdict; a test for
//! each.

use pounce_convex::cones::ConeSpec;
use pounce_convex::ipm::{solve_qp_ipm, solve_socp_ipm};
use pounce_convex::pipeline::solve_presolved;
use pounce_convex::qp::{QpProblem, QpSolution, QpStatus, Triplet};
use pounce_convex::sensitivity::QpSensitivity;
use pounce_convex::{
    ActiveSetSession, ConvexPresolveSession, QpFactorization, QpOptions, solve_qp_active_set,
};
use pounce_feral::FeralSolverInterface;
use pounce_linsol::SparseSymLinearSolverInterface;

/// No limit. A box of [`FAR`] is one, of a size that only stands for none.
const BOUND_INF: f64 = f64::INFINITY;
const FAR: f64 = 2e19;

fn backend() -> Box<dyn SparseSymLinearSolverInterface> {
    Box::new(FeralSolverInterface::new())
}

fn tri(row: usize, col: usize, val: f64) -> Triplet {
    Triplet { row, col, val }
}

/// xorshift, so that a failure names its model.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng((seed + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15))
    }
    /// Uniform on `[0, 1)`.
    fn u(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    /// Uniform on `[-1, 1)`.
    fn s(&mut self) -> f64 {
        2.0 * self.u() - 1.0
    }
    /// A unit: `10^e`, `e` uniform on `[-spread, spread)`.
    fn unit(&mut self, spread: f64) -> f64 {
        10.0_f64.powf(spread * self.s())
    }
}

/// A point inside the cone.
fn inside(cone: &ConeSpec, r: &mut Rng) -> Vec<f64> {
    match *cone {
        ConeSpec::Nonneg(d) => (0..d).map(|_| 0.2 + r.u()).collect(),
        ConeSpec::SecondOrder(d) => {
            let tail: Vec<f64> = (1..d).map(|_| r.s()).collect();
            let norm = tail.iter().map(|v| v * v).sum::<f64>().sqrt();
            std::iter::once(norm + 0.2 + r.u()).chain(tail).collect()
        }
        ConeSpec::Psd(n) => (0..n)
            .flat_map(|j| (j..n).map(move |i| i == j))
            .map(|diagonal| if diagonal { 1.0 + r.u() } else { 0.3 * r.s() })
            .collect(),
        ConeSpec::Exponential => {
            let (y, z) = (0.5 + r.u(), 1.0 + r.u());
            vec![y * (z / y).ln() - 0.2 - r.u(), y, z]
        }
        ConeSpec::Power(a) => {
            let (y, z) = (0.5 + r.u(), 0.5 + r.u());
            vec![0.8 * r.s() * y.powf(a) * z.powf(1.0 - a), y, z]
        }
    }
}

/// A strictly convex model over `cone` with an interior point, one equality and
/// a box far from the answer.
fn model(cone: &ConeSpec, r: &mut Rng) -> QpProblem {
    const N: usize = 5;
    let x: Vec<f64> = (0..N).map(|_| r.s()).collect();
    let mut row = |i: usize, out: &mut Vec<Triplet>| {
        let v: Vec<f64> = (0..N).map(|_| 0.2_f64.copysign(r.s()) + r.s()).collect();
        out.extend(v.iter().enumerate().map(|(j, v)| tri(i, j, *v)));
        v.iter().zip(&x).map(|(v, x)| v * x).sum::<f64>()
    };
    let mut a = vec![];
    let b = vec![row(0, &mut a)];
    let mut g = vec![];
    let gx: Vec<f64> = (0..cone.dim()).map(|i| row(i, &mut g)).collect();
    let h = gx.iter().zip(inside(cone, r)).map(|(g, s)| g + s).collect();
    QpProblem {
        n: N,
        p_lower: (0..N).map(|j| tri(j, j, 0.5 + r.u())).collect(),
        c: (0..N).map(|_| 3.0 * r.s()).collect(),
        a,
        b,
        g,
        h,
        lb: vec![-50.0; N],
        ub: vec![50.0; N],
    }
}

/// Units of each variable, each row and the objective.
struct Units {
    x: Vec<f64>,
    a: Vec<f64>,
    g: Vec<f64>,
    f: f64,
}

impl Units {
    /// Every variable, equality and objective by a factor of its own, and the
    /// rows of `cone` by the ones that map it onto itself.
    fn random(prob: &QpProblem, cone: &ConeSpec, spread: f64, r: &mut Rng) -> Units {
        let g = match *cone {
            ConeSpec::Nonneg(d) => (0..d).map(|_| r.unit(spread)).collect(),
            ConeSpec::Psd(n) => {
                let d: Vec<f64> = (0..n).map(|_| r.unit(0.5 * spread)).collect();
                (0..n)
                    .flat_map(|j| (j..n).map(move |i| (i, j)))
                    .map(|(i, j)| d[i] * d[j])
                    .collect()
            }
            ConeSpec::Power(a) => {
                let (y, z) = (r.unit(spread), r.unit(spread));
                vec![y.powf(a) * z.powf(1.0 - a), y, z]
            }
            ConeSpec::SecondOrder(_) | ConeSpec::Exponential => {
                vec![r.unit(spread); cone.dim()]
            }
        };
        Units {
            x: (0..prob.n).map(|_| r.unit(spread)).collect(),
            a: (0..prob.b.len()).map(|_| r.unit(spread)).collect(),
            g,
            f: r.unit(spread),
        }
    }

    fn restate(&self, p: &QpProblem) -> QpProblem {
        let rows = |ts: &[Triplet], u: &[f64]| {
            (ts.iter())
                .map(|t| tri(t.row, t.col, t.val * u[t.row] / self.x[t.col]))
                .collect()
        };
        let times = |v: &[f64], u: &[f64]| v.iter().zip(u).map(|(v, u)| v * u).collect();
        QpProblem {
            n: p.n,
            p_lower: (p.p_lower.iter())
                .map(|t| {
                    let unit = self.f / self.x[t.row] / self.x[t.col];
                    tri(t.row, t.col, t.val * unit)
                })
                .collect(),
            c: (p.c.iter().zip(&self.x))
                .map(|(c, x)| c * self.f / x)
                .collect(),
            a: rows(&p.a, &self.a),
            b: times(&p.b, &self.a),
            g: rows(&p.g, &self.g),
            h: times(&p.h, &self.g),
            lb: times(&p.lb, &self.x),
            ub: times(&p.ub, &self.x),
        }
    }

    /// `sol`, an answer of the problem in ordinary units, in these.
    fn restate_answer(&self, sol: &QpSolution) -> QpSolution {
        let times = |v: &[f64], u: &[f64]| v.iter().zip(u).map(|(v, u)| v * u).collect();
        let duals = |v: &[f64], u: &[f64]| v.iter().zip(u).map(|(v, u)| v * self.f / u).collect();
        QpSolution {
            x: times(&sol.x, &self.x),
            y: duals(&sol.y, &self.a),
            z: duals(&sol.z, &self.g),
            z_lb: duals(&sol.z_lb, &self.x),
            z_ub: duals(&sol.z_ub, &self.x),
            obj: sol.obj * self.f,
            ..sol.clone()
        }
    }

    /// Largest difference from `x`, each variable in its own unit.
    fn error(&self, sol: &QpSolution, x: &[f64]) -> f64 {
        (sol.x.iter().zip(&self.x).zip(x))
            .map(|((v, u), x)| (v / u - x).abs())
            .fold(0.0, f64::max)
    }
}

fn conic(p: &QpProblem, cone: &ConeSpec, tol: f64) -> QpSolution {
    let opts = QpOptions {
        tol,
        ..QpOptions::default()
    };
    solve_socp_ipm(p, std::slice::from_ref(cone), &opts, backend)
}

/// Solve 25 models over `cone` in units spread over `10^±spread`.
fn same_answer_in_every_unit(cone: ConeSpec, spread: f64) {
    for seed in 0..25 {
        let mut r = Rng::new(seed);
        let p = model(&cone, &mut r);
        let plain = conic(&p, &cone, 1e-10);
        assert_eq!(plain.status, QpStatus::Optimal, "{cone:?} {seed}");
        let kkt = plain.kkt_residuals_conic(&p, std::slice::from_ref(&cone));
        let worst = kkt.primal_infeasibility.max(kkt.dual_infeasibility);
        assert!(worst < 1e-6, "{cone:?} {seed}: {kkt:?}");
        for system in 0..4 {
            let u = Units::random(&p, &cone, spread, &mut r);
            let sol = conic(&u.restate(&p), &cone, 1e-8);
            let name = format!("{cone:?}, model {seed}, units {system}");
            assert_eq!(sol.status, QpStatus::Optimal, "{name}");
            let err = u.error(&sol, &plain.x);
            assert!(err < 5e-4, "{name}: x is off by {err:e} of its size");
            let f = (sol.obj / u.f - plain.obj).abs();
            assert!(f < 1e-5, "{name}: f is off by {f:e}");
        }
    }
}

#[test]
fn orthant() {
    same_answer_in_every_unit(ConeSpec::Nonneg(4), 6.0);
}

#[test]
fn second_order() {
    same_answer_in_every_unit(ConeSpec::SecondOrder(4), 4.0);
}

#[test]
fn semidefinite() {
    same_answer_in_every_unit(ConeSpec::Psd(3), 4.0);
}

#[test]
fn exponential() {
    same_answer_in_every_unit(ConeSpec::Exponential, 4.0);
}

#[test]
fn power() {
    same_answer_in_every_unit(ConeSpec::Power(0.4), 4.0);
}

/// `min −x₀ − x₁` with `x₀² + x₁² ≤ u`, written as the cone
/// `((u + 1)/2, (u − 1)/2, x₀, x₁)`: no common factor of the rows gives both
/// the `1` and the `u` a size, whatever `x` is measured in.
#[test]
fn a_quadratic_constraint_of_any_size() {
    for u in [1e-10, 1e-6, 1.0, 1e6, 1e10] {
        for f in [1e-6, 1.0, 1e6] {
            let p = QpProblem {
                n: 2,
                p_lower: vec![],
                c: vec![-f, -f],
                a: vec![],
                b: vec![],
                g: vec![tri(2, 0, -1.0), tri(3, 1, -1.0)],
                h: vec![0.5 * (u + 1.0), 0.5 * (u - 1.0), 0.0, 0.0],
                lb: vec![],
                ub: vec![],
            };
            let sol = conic(&p, &ConeSpec::SecondOrder(4), 1e-8);
            let name = format!("u={u:e} f={f:e}");
            assert_eq!(sol.status, QpStatus::Optimal, "{name}");
            let want = (0.5 * u).sqrt();
            for x in &sol.x {
                assert!((x / want - 1.0).abs() < 1e-3, "{name}: {x:e}, not {want:e}");
            }
        }
    }
}

type Engine = (&'static str, fn(&QpProblem) -> QpSolution);

const QP_ENGINES: [Engine; 3] = [
    ("ipm", |p| solve_qp_ipm(p, &QpOptions::default(), backend)),
    ("direct ipm", |p| {
        let opts = QpOptions {
            use_hsde: false,
            ..QpOptions::default()
        };
        solve_qp_ipm(p, &opts, backend)
    }),
    ("active set", |p| {
        let mut backend = backend;
        let warm = Default::default();
        solve_qp_active_set(p, &QpOptions::default(), &warm, &mut backend)
    }),
];

/// Every QP engine, the active set included, which holds a row to an absolute
/// feasibility tolerance as well.
#[test]
fn qp_engines() {
    let cone = ConeSpec::Nonneg(4);
    for (engine, solve) in QP_ENGINES {
        for seed in 0..25 {
            let mut r = Rng::new(seed);
            let p = model(&cone, &mut r);
            let plain = solve(&p);
            assert_eq!(plain.status, QpStatus::Optimal, "{engine} {seed}");
            for _ in 0..4 {
                let u = Units::random(&p, &cone, 4.0, &mut r);
                let sol = solve(&u.restate(&p));
                assert_eq!(sol.status, QpStatus::Optimal, "{engine} {seed}");
                let err = u.error(&sol, &plain.x);
                assert!(err < 1e-4, "{engine} {seed}: x is off by {err:e}");
            }
        }
    }
}

/// A model without a feasible point, or with one and no lowest value, is so in
/// every unit. The third branch, a feasible bounded model, is every other test
/// here.
#[test]
fn verdicts() {
    let free = |n: usize| (vec![-BOUND_INF; n], vec![BOUND_INF; n]);
    // x₀ + x₁ ≤ −1 with x ≥ 0.
    let infeasible = QpProblem {
        n: 2,
        p_lower: vec![tri(0, 0, 1.0), tri(1, 1, 1.0)],
        c: vec![1.0, -1.0],
        a: vec![],
        b: vec![],
        g: vec![
            tri(0, 0, 1.0),
            tri(0, 1, 1.0),
            tri(1, 0, -1.0),
            tri(2, 1, -1.0),
        ],
        h: vec![-1.0, 0.0, 0.0],
        lb: free(2).0,
        ub: free(2).1,
    };
    // Falls along (1, 1, 0); x₂ has curvature.
    let unbounded = QpProblem {
        n: 3,
        p_lower: vec![
            tri(0, 0, 1.0),
            tri(1, 0, -1.0),
            tri(1, 1, 1.0),
            tri(2, 2, 1.0),
        ],
        c: vec![-1.0, 0.0, 1.0],
        a: vec![],
        b: vec![],
        g: vec![tri(0, 0, -1.0), tri(1, 1, -1.0), tri(1, 2, 1.0)],
        h: vec![0.0, 2.0],
        lb: free(3).0,
        ub: free(3).1,
    };
    for (engine, solve) in QP_ENGINES {
        for (p, cone, want) in [
            (&infeasible, ConeSpec::Nonneg(3), QpStatus::PrimalInfeasible),
            (&unbounded, ConeSpec::Nonneg(2), QpStatus::DualInfeasible),
        ] {
            assert_eq!(solve(p).status, want, "{engine}");
            let mut r = Rng::new(7);
            for system in 0..25 {
                let u = Units::random(p, &cone, 4.0, &mut r);
                let got = solve(&u.restate(p)).status;
                assert_eq!(got, want, "{engine}, units {system}");
            }
        }
    }
}

/// `P = vvᵀ` rounded has no exact null vector, and its smallest eigenvalue is a
/// rounding error of either sign. The objective still has no lowest value.
#[test]
fn unbounded_along_a_direction_that_rounding_curves() {
    for seed in 0..40 {
        let mut r = Rng::new(seed);
        let v: Vec<f64> = (0..4).map(|_| 0.1_f64.copysign(r.s()) + r.s()).collect();
        // `c` has a part outside the range of `P`.
        let p = QpProblem {
            n: 4,
            p_lower: (0..4)
                .flat_map(|i| (0..=i).map(move |j| (i, j)))
                .map(|(i, j)| tri(i, j, v[i] * v[j]))
                .collect(),
            c: vec![v[1], -v[0], v[3], -v[2]],
            a: vec![],
            b: vec![],
            g: vec![
                tri(0, 0, v[0]),
                tri(0, 1, v[1]),
                tri(0, 2, v[2]),
                tri(0, 3, v[3]),
            ],
            h: vec![1.0],
            lb: vec![-BOUND_INF; 4],
            ub: vec![BOUND_INF; 4],
        };
        for (engine, solve) in QP_ENGINES {
            let got = solve(&p).status;
            assert_eq!(got, QpStatus::DualInfeasible, "{engine} {seed}");
        }
    }
}

/// Unbounded along a pair of variables that are held at zero from below, with a
/// small objective. The ray found in natural units left a bound by a hair in the
/// caller's, and a point where all of the slope was within `tol` replaced it as
/// `Optimal`.
#[test]
fn a_ray_beats_a_point_that_only_looks_optimal() {
    for (engine, solve) in QP_ENGINES {
        for seed in 0..60 {
            let mut r = Rng::new(seed);
            let mut v: Vec<f64> = (0..6).map(|_| 0.1 + r.u()).collect();
            v[1] = -v[1];
            v[4] = -v[4];
            // `P = vvᵀ` is zero along `d`, and `c` falls along it.
            let mut c: Vec<f64> = (0..6).map(|_| 0.5 + r.u()).collect();
            c[0] = (c[1] * v[0] + 0.2) / v[1];
            let p = QpProblem {
                n: 6,
                p_lower: (0..6)
                    .flat_map(|i| (0..=i).map(move |j| (i, j)))
                    .map(|(i, j)| tri(i, j, v[i] * v[j]))
                    .collect(),
                c,
                a: vec![],
                b: vec![],
                g: vec![],
                h: vec![],
                lb: vec![0.0; 6],
                ub: vec![BOUND_INF; 6],
            };
            let d = [-v[1], v[0]];
            assert!(p.c[0] * d[0] + p.c[1] * d[1] < -0.1);
            let mut u = Units::random(&p, &ConeSpec::Nonneg(0), 3.0, &mut r);
            u.f *= 1e-8;
            let got = solve(&u.restate(&p)).status;
            assert_eq!(got, QpStatus::DualInfeasible, "{engine} {seed}");
        }
    }
}

/// Unbounded along `x₃`, whose unit is `1e6` times the others'. The ray found in
/// natural units left a row by a hair in the caller's, where the active set then
/// proved the model infeasible, with a multiplier that was `1e-6` below zero.
#[test]
fn a_ray_beats_a_contradiction_in_units_that_hide_it() {
    for unit in [1.0, 1e-3, 3.1897e-6, 1e-9] {
        let p = QpProblem {
            n: 4,
            p_lower: vec![],
            c: vec![6e-10, -3e-10, -8e-10, -4e-10 * unit],
            a: vec![tri(0, 0, 1.6), tri(0, 2, 1.1), tri(1, 1, 0.4)],
            b: vec![2.4, 1.7],
            g: vec![tri(0, 2, -2.0), tri(1, 1, 1e-5), tri(1, 3, -1e-5 * unit)],
            h: vec![-3.0, 1e-5],
            lb: vec![0.0; 4],
            ub: vec![],
        };
        // The other branch: `x₂ ≥ 3` leaves no `x₀` for the first row.
        let mut infeasible = p.clone();
        infeasible.h[0] = -6.0;
        infeasible.c[3] = 0.0;
        for (engine, solve) in QP_ENGINES {
            let name = format!("{engine}, unit {unit:e}");
            assert_eq!(solve(&p).status, QpStatus::DualInfeasible, "{name}");
            let status = solve(&infeasible).status;
            assert_eq!(status, QpStatus::PrimalInfeasible, "{name}");
        }
    }
}

/// The slope along `x₀`, which has no bound on that side, was reported as a
/// multiplier on it: by the engine for a QP and by the simplex for an LP. So no
/// residual saw it, and the point was `Optimal`. Infinity and `1e20` both say
/// that there is no bound.
#[test]
fn a_slope_without_a_bound_to_hold_it() {
    let mut cases = vec![];
    for engine in QP_ENGINES {
        for (linear, none) in [
            (false, 1e20),
            (false, f64::INFINITY),
            (true, 1e20),
            (true, f64::INFINITY),
        ] {
            for slope in [1e-3, 1e-6, 1e-9, 1e-12] {
                cases.extend([1.0, -1.0].map(|side| (engine, linear, none, side, slope)));
            }
        }
    }
    for ((engine, solve), linear, none, side, slope) in cases {
        // `x₁` is held by its cost, or by a row where there is no curvature.
        let p = QpProblem {
            n: 2,
            p_lower: if linear { vec![] } else { vec![tri(1, 1, 1.0)] },
            c: vec![-side * slope, -side],
            a: if linear {
                vec![tri(0, 1, side)]
            } else {
                vec![]
            },
            b: if linear { vec![1.0] } else { vec![] },
            g: vec![],
            h: vec![],
            lb: vec![if side > 0.0 { 0.0 } else { -none }; 2],
            ub: vec![if side > 0.0 { none } else { 0.0 }; 2],
        };
        let sol = solve(&p);
        let name = format!("{engine}, linear {linear}, {none:e}, side {side}, slope {slope:e}");
        assert_eq!(sol.status, QpStatus::DualInfeasible, "{name}");
        // The other branch: with a bound there is an answer.
        let mut bounded = p;
        let far = if side > 0.0 {
            &mut bounded.ub
        } else {
            &mut bounded.lb
        };
        far[0] = side / slope;
        let sol = solve(&bounded);
        assert_eq!(sol.status, QpStatus::Optimal, "{name}");
        let at = sol.x[0] * side * slope;
        assert!((at - 1.0).abs() < 1e-6, "{name}: {:?}", sol.x);
    }
}

/// Rows `1e-16` the size of the others that are data: held, or found
/// contradictory. The test after the next has what rounding left of a cancelled
/// row, of the same size, which must say nothing.
#[test]
fn rows_of_the_size_of_rounding() {
    let cone = ConeSpec::Nonneg(4);
    for seed in 0..60 {
        let mut r = Rng::new(seed);
        let p = model(&cone, &mut r);
        let plain = conic(&p, &cone, 1e-10);
        let mut u = Units::random(&p, &cone, 2.0, &mut r);
        // One tiny row, one large one and a small objective.
        u.g[0] = 1e-8 * r.unit(1.0);
        u.g[1] = 1e8;
        u.f *= 1e-5;
        let sol = solve_qp_ipm(&u.restate(&p), &QpOptions::default(), backend);
        assert_eq!(sol.status, QpStatus::Optimal, "{seed}");
        let err = u.error(&sol, &plain.x);
        assert!(err < 1e-4, "{seed}: x is off by {err:e}");
        // The first row again, turned round and a unit short.
        let mut no = p.clone();
        let first: Vec<Triplet> = p.g.iter().filter(|t| t.row == 0).copied().collect();
        no.g.extend(first.iter().map(|t| tri(4, t.col, -t.val)));
        no.h.push(-p.h[0] - 1.0);
        u.g.push(u.g[0]);
        let sol = solve_qp_ipm(&u.restate(&no), &QpOptions::default(), backend);
        assert_eq!(sol.status, QpStatus::PrimalInfeasible, "{seed}");
    }
}

/// Ordinary rows beside one with a coefficient of `1e15` are data, which presolve
/// goes on reducing: here a row that only repeats the box.
#[test]
fn one_huge_coefficient_puts_no_row_in_doubt() {
    let cone = ConeSpec::Nonneg(4);
    for seed in 0..25 {
        let mut r = Rng::new(seed);
        let mut p = model(&cone, &mut r);
        let want = conic(&p, &cone, 1e-10);
        // `1e15·x₀ ≤ 1e17` and `x₁ + x₂ ≤ 200`, both beyond the box.
        p.g.extend([tri(4, 0, 1e15), tri(5, 1, 1.0), tri(5, 2, 1.0)]);
        p.h.extend([1e17, 200.0]);
        for (engine, solve) in PRESOLVED_ENGINES {
            let mut rows = usize::MAX;
            let (sol, _) = solve_presolved(&p, &QpOptions::default(), |p, o| {
                rows = rows.min(p.m_ineq());
                solve(p, o)
            });
            assert_eq!(sol.status, QpStatus::Optimal, "{engine} {seed}");
            assert!((sol.obj - want.obj).abs() < 1e-6, "{engine} {seed}");
            assert!(rows <= 4, "{engine} {seed}: {rows} rows are left");
        }
    }
}

/// No unit brings a row of `1e-320` or `1e-150` to ordinary size. The others have
/// theirs all the same, without which the direct driver fails on such a row.
#[test]
fn a_row_beyond_every_unit() {
    let cone = ConeSpec::Nonneg(4);
    for seed in 0..20 {
        let mut r = Rng::new(seed);
        let p = model(&cone, &mut r);
        let want = conic(&p, &cone, 1e-10);
        for size in [1e-320, 1.2345e-150] {
            let mut q = p.clone();
            // `x₀ + x₁ ≤ 200` and `x₀ + 0.77·x₁ ≤ 200`, beyond the box.
            let second = if size < 1e-200 { size } else { 0.77 * size };
            q.g.extend([tri(4, 0, size), tri(4, 1, second)]);
            q.h.push(200.0 * size);
            for (engine, solve) in QP_ENGINES {
                let sol = solve(&q);
                let name = format!("{engine} {seed}, {size:e}");
                assert_eq!(sol.status, QpStatus::Optimal, "{name}");
                assert!((sol.obj - want.obj).abs() < 1e-6, "{name}: {}", sol.obj);
            }
        }
    }
}

/// `p` with a combination of its rows less itself: as an equality if `equality`,
/// else as an inequality before the others. Rounding is all that is left.
fn with_a_cancelled_row(p: &QpProblem, equality: bool, r: &mut Rng) -> QpProblem {
    let mut q = p.clone();
    let (ts, rhs) = if equality { (&p.a, &p.b) } else { (&p.g, &p.h) };
    let (part, times) = (r.u(), r.s());
    let mut row = vec![0.0; p.n + 1];
    for (k, rhs) in rhs.iter().enumerate() {
        let of_row = ts.iter().filter(|t| t.row == k).map(|t| (t.col, t.val));
        let weight = times + k as f64 * r.s();
        for (j, v) in of_row.chain([(p.n, *rhs)]) {
            row[j] += (part * weight) * v + ((1.0 - part) * weight) * v - weight * v;
        }
    }
    let new = |at: usize| (0..p.n).map(move |j| (at, j));
    if equality {
        q.a.extend(new(p.b.len()).map(|(i, j)| tri(i, j, row[j])));
        q.b.push(row[p.n]);
    } else {
        q.g.iter_mut().for_each(|t| t.row += 1);
        q.g.extend(new(0).map(|(i, j)| tri(i, j, row[j])));
        q.h.insert(0, row[p.n]);
    }
    q
}

/// A cancelled row says nothing. To presolve it fixed a variable or was a
/// contradiction, and the active set held `−7e-18·x₁ + 1.4e-17·x₂ ≤ 0` as exactly
/// as any other row. In mixed units it is up to `1e-9`, and any engine held it.
#[test]
fn rows_that_cancelled_say_nothing() {
    let cone = ConeSpec::Nonneg(4);
    let opts = QpOptions::default();
    let mut some = 0;
    for seed in 0..60 {
        let mut r = Rng::new(seed);
        let p = model(&cone, &mut r);
        let want = conic(&p, &cone, 1e-10);
        for spread in [0.0, 1.0, 2.0] {
            let u = Units::random(&p, &cone, spread, &mut r);
            let noisy = with_a_cancelled_row(&u.restate(&p), seed % 2 == 0, &mut r);
            some += usize::from(noisy.a.iter().chain(&noisy.g).any(|t| {
                let size = t.val.abs();
                size > 0.0 && size < 1e-9
            }));
            let check = |route: &str, sol: QpSolution| {
                let name = format!("{seed}, units 10^±{spread}, {route}");
                assert_eq!(sol.status, QpStatus::Optimal, "{name}");
                let f = (sol.obj / u.f - want.obj).abs();
                assert!(f < 1e-5, "{name}: f is off by {f:e}");
            };
            for (engine, solve) in PRESOLVED_ENGINES {
                check(engine, solve(&noisy, &opts));
                let (sol, _) = solve_presolved(&noisy, &opts, solve);
                check(&format!("{engine}, presolved"), sol);
            }
            let mut session = ActiveSetSession::new(backend);
            check("session", session.solve(&noisy));
            check("session again", session.solve(&noisy));
            let mut factor = QpFactorization::build(&noisy, &opts, backend).unwrap();
            check("factorization", factor.solve(&noisy));
        }
    }
    assert!(some > 120, "only {some} models have such a row");
}

/// The same row multiplied by a number since. It has full-length numbers then,
/// in ratios of small whole ones.
#[test]
fn a_multiple_of_a_cancelled_row_says_nothing() {
    let cone = ConeSpec::Nonneg(4);
    let opts = QpOptions::default();
    for (engine, solve) in PRESOLVED_ENGINES {
        for seed in 0..100 {
            let mut r = Rng::new(seed);
            let p = model(&cone, &mut r);
            let want = conic(&p, &cone, 1e-10);
            let equality = seed % 2 == 0;
            let mut noisy = with_a_cancelled_row(&p, equality, &mut r);
            let by = 0.5 + r.u();
            let (ts, rhs) = match equality {
                true => (&mut noisy.a, &mut noisy.b[1]),
                false => (&mut noisy.g, &mut noisy.h[0]),
            };
            let row = usize::from(equality);
            (ts.iter_mut().filter(|t| t.row == row)).for_each(|t| t.val *= by);
            *rhs *= by;
            let (presolved, _) = solve_presolved(&noisy, &opts, solve);
            for (route, sol) in [("presolved", presolved), ("as given", solve(&noisy, &opts))] {
                let name = format!("{engine} {seed}, {route}");
                assert_eq!(sol.status, QpStatus::Optimal, "{name}");
                assert!((sol.obj - want.obj).abs() < 1e-6, "{name}: {}", sol.obj);
            }
        }
    }
}

/// A row of a second-order cone is not cleared, however small: it would read
/// `s = 1`. The orthant row before it is.
#[test]
fn a_cancelled_row_beside_a_cone() {
    let cone = ConeSpec::SecondOrder(4);
    for seed in 0..20 {
        let mut r = Rng::new(seed);
        let mut p = model(&cone, &mut r);
        p.g.retain(|t| t.row != 3);
        p.h[3] = 0.0;
        let want = conic(&p, &cone, 1e-10);
        assert_eq!(want.status, QpStatus::Optimal, "{seed}");
        p.h[3] = 2.0_f64.powi(-50);
        let noisy = with_a_cancelled_row(&p, false, &mut r);
        let cones = [ConeSpec::Nonneg(1), cone];
        let sol = solve_socp_ipm(&noisy, &cones, &QpOptions::default(), backend);
        assert_eq!(sol.status, QpStatus::Optimal, "{seed}");
        assert!((sol.obj - want.obj).abs() < 1e-5, "{seed}: {}", sol.obj);
    }
}

/// Bounded, by a hair: along `(1, 0)` a row grows by `1e-8`, and in the second
/// model the objective has a curvature of `1e-12` beside one of `1e6`. A test
/// for a ray that rounds either away calls the model unbounded.
#[test]
fn a_direction_that_ends_far_away_is_no_ray() {
    let row = QpProblem {
        n: 2,
        p_lower: vec![],
        c: vec![-1.0, -1.0],
        a: vec![],
        b: vec![],
        g: vec![tri(0, 0, 1e-8), tri(0, 1, 1.0), tri(1, 1, -1.0)],
        h: vec![1.0, 0.0],
        lb: vec![-BOUND_INF; 2],
        ub: vec![BOUND_INF; 2],
    };
    let curved = QpProblem {
        n: 2,
        p_lower: vec![tri(0, 0, 1e6), tri(1, 1, 1e-12)],
        c: vec![-1.0, -1e-6],
        a: vec![],
        b: vec![],
        g: vec![],
        h: vec![],
        lb: vec![],
        ub: vec![],
    };
    // The box is far outside what the data say. Rounding in a number this size
    // is no allowance for the row.
    let boxed = QpProblem {
        lb: vec![-FAR; 2],
        ub: vec![FAR; 2],
        ..row.clone()
    };
    for (engine, solve) in QP_ENGINES {
        for (p, want) in [
            (&row, [1e8, 0.0]),
            (&boxed, [1e8, 0.0]),
            (&curved, [1e-6, 1e6]),
        ] {
            let sol = solve(p);
            assert_ne!(sol.status, QpStatus::DualInfeasible, "{engine}");
            if sol.status == QpStatus::Optimal {
                let off = (sol.x[0] - want[0]).abs() / want[0];
                assert!(off < 1e-2, "{engine}: {:?}, not {want:?}", sol.x);
            }
        }
    }
}

/// The derivative of the answer by the right-hand side of the equality, from
/// the same answer in units spread over 18 decades within one model. The KKT
/// matrix is scaled before it is factored, and a scaling that depends on where
/// it starts lost the step of one model in a hundred.
#[test]
fn a_sensitivity_step_in_every_unit() {
    for cone in [
        ConeSpec::Nonneg(4),
        ConeSpec::SecondOrder(4),
        ConeSpec::Psd(3),
        ConeSpec::Exponential,
        ConeSpec::Power(0.4),
    ] {
        let cones = [cone];
        let step = |p: &QpProblem, s: &QpSolution, by: f64| {
            QpSensitivity::build_conic(p, &cones, s, &QpOptions::default(), 1e-7, backend)
                .map(|mut q| (q.parametric_step(&[0], &[by]), q.ill_conditioned()))
        };
        let mut served = 0;
        for seed in 0..40 {
            let mut r = Rng::new(seed);
            let p = model(&cones[0], &mut r);
            let plain = conic(&p, &cones[0], 1e-9);
            // A face the answer does not decide is refused in every unit.
            let Ok((want, false)) = step(&p, &plain, 1.0) else {
                continue;
            };
            served += 1;
            let size = want.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
            for system in 0..10 {
                let u = Units::random(&p, &cones[0], 9.0, &mut r);
                let name = format!("{:?}, model {seed}, units {system}", cones[0]);
                let (dx, _) = step(&u.restate(&p), &u.restate_answer(&plain), u.a[0])
                    .unwrap_or_else(|e| panic!("{name}: {e:?}"));
                let off = (dx.iter().zip(&u.x).zip(&want))
                    .fold(0.0_f64, |m, ((d, x), w)| m.max((d / x - w).abs()));
                assert!(off < 1e-3 * size, "{name}: off by {:e}", off / size);
            }
        }
        assert!(served >= 20, "{:?}: only {served} models", cones[0]);
    }
}

/// The active-set session, first cold and then from its last answer: a family
/// of right-hand sides of one model, with variables of `1e8` beside rows of `1e-10`,
/// and in units of its own for everything.
#[test]
fn a_session_in_every_unit() {
    let cone = ConeSpec::Nonneg(4);
    for system in ["small rows", "small objective", "mixed"] {
        let mut reused = 0;
        for seed in 0..25 {
            let mut r = Rng::new(seed);
            let p = model(&cone, &mut r);
            let u = match system {
                "mixed" => Units::random(&p, &cone, 6.0, &mut r),
                _ => {
                    let small = system == "small rows";
                    let row = if small { 1e-10 } else { 1.0 };
                    Units {
                        x: vec![1e8; 5],
                        a: vec![row],
                        g: vec![row; 4],
                        f: if small { 1.0 } else { 1e-12 },
                    }
                }
            };
            let mut session = ActiveSetSession::new(backend);
            for k in 0..4 {
                let mut q = p.clone();
                q.b[0] += 0.02 * k as f64;
                let want = conic(&q, &cone, 1e-10);
                let sol = session.solve(&u.restate(&q));
                let reuse = session.last_reuse();
                let name = format!("{system}, model {seed}, step {k}, {reuse:?}");
                assert_eq!(sol.status, QpStatus::Optimal, "{name}");
                let err = u.error(&sol, &want.x);
                assert!(err < 1e-4, "{name}: x is off by {err:e} of its size");
                reused += usize::from(reuse.is_warm());
            }
        }
        assert!(reused >= 50, "{system}: only {reused} of 75 warm solves");
    }
}

/// The units [`a_session_in_every_unit`] and the presolve tests use: all
/// variables in units of `x`, all rows in units of `row`.
fn uniform(x: f64, row: f64) -> Units {
    Units {
        x: vec![x; 5],
        a: vec![row],
        g: vec![row; 4],
        f: 1.0,
    }
}

type PresolvedEngine = (&'static str, fn(&QpProblem, &QpOptions) -> QpSolution);

const PRESOLVED_ENGINES: [PresolvedEngine; 2] = [
    ("ipm", |p, o| solve_qp_ipm(p, o, backend)),
    ("active set", |p, o| {
        let mut backend = backend;
        solve_qp_active_set(p, o, &Default::default(), &mut backend)
    }),
];

/// Presolve compares activities with tolerances that are absolute below one,
/// so to it every row of size `1e-10` was implied, and the point without them
/// was `Optimal`. The answer is checked in natural units and the model solved
/// without presolve where it fails; in ordinary units it is not solved twice.
#[test]
fn presolve_in_every_unit() {
    let cone = ConeSpec::Nonneg(4);
    for (engine, solve) in PRESOLVED_ENGINES {
        for (x, row) in [(1.0, 1.0), (1e4, 1e-8), (1e8, 1e-10), (1.0, 1e-7)] {
            let mut again = 0;
            for seed in 0..25 {
                let p = model(&cone, &mut Rng::new(seed));
                let want = conic(&p, &cone, 1e-10);
                let u = uniform(x, row);
                let mut calls = 0;
                let (sol, _) = solve_presolved(&u.restate(&p), &QpOptions::default(), |p, o| {
                    calls += 1;
                    solve(p, o)
                });
                let name = format!("{engine}, x {x:e}, rows {row:e}, model {seed}");
                assert_eq!(sol.status, QpStatus::Optimal, "{name}");
                let err = u.error(&sol, &want.x);
                assert!(err < 1e-4, "{name}: x is off by {err:e} of its size");
                again += usize::from(calls == 2);
            }
            // Both branches of the check: it holds, and it does not.
            match row {
                1.0 => assert_eq!(again, 0, "{engine}: solved twice in ordinary units"),
                1e-10 => assert!(again > 0, "{engine}: never solved without presolve"),
                _ => {}
            }
        }
    }
}

/// The same through the interior-point session, which sets presolve aside for
/// the rest of the family once its answer has failed the check.
#[test]
fn a_presolve_session_in_every_unit() {
    let cone = ConeSpec::Nonneg(4);
    for (x, row) in [(1.0, 1.0), (1e8, 1e-10)] {
        for seed in 0..25 {
            let p = model(&cone, &mut Rng::new(seed));
            let u = uniform(x, row);
            let mut session = ConvexPresolveSession::new();
            for k in 0..3 {
                let mut q = p.clone();
                q.b[0] += 0.02 * k as f64;
                let want = conic(&q, &cone, 1e-10);
                let sol = session.solve(&u.restate(&q), None, &QpOptions::default(), backend);
                let name = format!("x {x:e}, rows {row:e}, model {seed}, step {k}");
                assert_eq!(sol.status, QpStatus::Optimal, "{name}");
                let err = u.error(&sol, &want.x);
                assert!(err < 1e-4, "{name}: x is off by {err:e} of its size");
            }
        }
    }
}

/// `DualInfeasible` returns the direction along which the objective falls.
/// Presolve lifted it as if it were a point: a removed column got its value
/// and not zero.
#[test]
fn a_ray_through_presolve() {
    // min ½(x₀ − x₁)² − x₀ + x₂ + x₃² with x₂ = 3 (a row), x₃ in a box.
    let p = QpProblem {
        n: 4,
        p_lower: vec![
            tri(0, 0, 1.0),
            tri(1, 0, -1.0),
            tri(1, 1, 1.0),
            tri(3, 3, 2.0),
        ],
        c: vec![-1.0, 0.0, 1.0, 0.0],
        a: vec![tri(0, 2, 1.0)],
        b: vec![3.0],
        g: vec![
            tri(0, 0, -1.0),
            tri(0, 2, 1.0),
            tri(1, 1, -1.0),
            tri(1, 3, 1.0),
        ],
        h: vec![10.0, 5.0],
        lb: vec![-BOUND_INF, -BOUND_INF, -BOUND_INF, 1.0],
        ub: vec![BOUND_INF, BOUND_INF, BOUND_INF, 2.0],
    };
    for (engine, solve) in PRESOLVED_ENGINES {
        let (sol, report) = solve_presolved(&p, &QpOptions::default(), solve);
        assert_eq!(sol.status, QpStatus::DualInfeasible, "{engine}");
        assert_eq!(report.outcome, "reduced", "{engine}: {:?}", report.reason);
        let d = &sol.x;
        let size = d.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        assert!(size > 0.0, "{engine}: no ray");
        assert!(p.c.iter().zip(d).map(|(c, d)| c * d).sum::<f64>() < 0.0);
        // The column presolve removed: 3 beside a direction of size 1e10 is
        // small, and still not a direction the row allows.
        assert!(d[2].abs() < 1e-14 * size, "{engine}: {d:?}");
        let tiny = 1e-6 * size;
        assert!(d[3].abs() < tiny, "the box: {engine}: {d:?}");
        assert!((d[0] - d[1]).abs() < tiny, "the curvature: {engine}: {d:?}");
        assert!(d[0] > 0.0 && d[1] > 0.0, "the rows: {engine}: {d:?}");
    }
}

/// A `max_iter` the caller sets is for all solves of a call together: as
/// given, in natural units, and without presolve.
#[test]
fn max_iter_bounds_every_solve_together() {
    let cone = ConeSpec::Nonneg(4);
    for hsde in [true, false] {
        let mut most = 0;
        for seed in 0..10 {
            let mut r = Rng::new(seed);
            let p = model(&cone, &mut r);
            let units = [uniform(1e8, 1e-10), Units::random(&p, &cone, 5.0, &mut r)];
            for (k, u) in units.iter().enumerate() {
                let q = u.restate(&p);
                for max_iter in [1, 5, 12, 20, 30] {
                    let opts = QpOptions {
                        max_iter,
                        use_hsde: hsde,
                        ..QpOptions::default()
                    };
                    let sol = solve_qp_ipm(&q, &opts, backend);
                    let (pre, _) = solve_presolved(&q, &opts, |p, o| solve_qp_ipm(p, o, backend));
                    for sol in [sol, pre] {
                        let name = format!("hsde {hsde}, model {seed}, units {k}, {max_iter}");
                        assert!(sol.iters <= max_iter, "{name}: {} iterations", sol.iters);
                        most = most.max(sol.iters);
                    }
                }
            }
        }
        assert!(most > 12, "hsde {hsde}: no second solve, {most} iterations");
    }
}

/// Presolve leaves this QP, whose two rows give `x`, in a box `1e-9` wide, and
/// a solve that stops there has multipliers of `5e-7`. Lifted, the answer
/// missed `tol` and was `OptimalInaccurate`.
#[test]
fn a_lifted_answer_that_misses_tol_is_solved_again() {
    let prob = QpProblem {
        n: 2,
        p_lower: vec![
            Triplet::new(0, 0, 6.4455034374042075),
            Triplet::new(1, 0, 6.7192182887051475),
            Triplet::new(1, 1, 7.125430070016961),
        ],
        c: vec![-2.9268698381495954, -1.9472250942333227],
        a: vec![
            Triplet::new(0, 0, 0.031602283339098314),
            Triplet::new(0, 1, 1.7406482583949714),
            Triplet::new(1, 0, -1.3000461897381423),
            Triplet::new(1, 1, -0.7935851596226509),
        ],
        b: vec![-3.4233131939280335, 4.518954656647933],
        g: vec![
            Triplet::new(0, 0, -1.8375778286549955),
            Triplet::new(0, 1, -2.184367508950844),
        ],
        h: vec![9.90646907727991],
        lb: vec![f64::NEG_INFINITY, -2.9249134100491756],
        ub: vec![-0.30097358423611453, 0.0750865899508244],
    };
    let opts = QpOptions::default();
    let (sol, _) = solve_presolved(&prob, &opts, |p, o| solve_qp_ipm(p, o, backend));
    assert_eq!(sol.status, QpStatus::Optimal);
    assert!(sol.kkt_residuals(&prob).kkt_error() <= opts.tol);
    let x = [-2.30097358423611453, -1.92491341004917563];
    for (v, want) in sol.x.iter().zip(x) {
        assert!((v - want).abs() < 1e-8, "{v} for {want}");
    }
}

/// `min ½xᵀPx + cᵀx` over two equality rows and `‖Fx‖² + qᵀx ≤ r`, where what
/// should be zero in `P`, `A` and `F` is times `noise` the rounding of a
/// computed matrix.
fn quadratic_with_rounding(r: &mut Rng, noise: f64) -> (QpProblem, ConeSpec) {
    let n = 5 + (4.0 * r.u()) as usize;
    let entry = |r: &mut Rng, zero: bool| {
        let (size, rounding) = (5.0 * r.s(), r.s() * 10.0_f64.powf(-16.0 - 6.0 * r.u()));
        if zero { noise * rounding } else { size }
    };
    let (mut p, mut a, mut g) = (Vec::new(), Vec::new(), Vec::new());
    for j in 0..n {
        for i in j..n {
            let zero = r.u() < 0.7;
            let off = 0.1 * entry(r, zero);
            p.push(tri(i, j, if i == j { 20.0 + 10.0 * r.u() } else { off }));
        }
        for i in 0..2 {
            a.push(tri(i, j, entry(r, i != j % 3)));
        }
        let linear = r.s();
        g.push(tri(0, j, linear));
        g.push(tri(1, j, linear));
        for i in 0..2 * n {
            let zero = i > j || r.u() < 0.5;
            let v = if i == j {
                3.0 + 5.0 * r.u()
            } else {
                entry(r, zero)
            };
            g.push(tri(2 + i, j, v));
        }
    }
    let radius = 30.0 + 100.0 * r.u();
    let mut h = vec![0.0; 2 + 2 * n];
    (h[0], h[1]) = ((radius + 1.0) / 2.0, (radius - 1.0) / 2.0);
    let c = (0..n).map(|_| 80.0 * r.s()).collect();
    let b = vec![r.s(), r.s()];
    let model = QpProblem {
        n,
        p_lower: p,
        c,
        a,
        b,
        g,
        h,
        lb: vec![],
        ub: vec![],
    };
    (model, ConeSpec::SecondOrder(2 + 2 * n))
}

/// Its answer with the default driver on the clean data, if it has one, is the
/// one of either driver on the noisy data. Half of the time a third of the
/// curvatures are rounding too, which can outvote the rest of the data. Nothing
/// is known to tell those from data, so the direct driver may answer with a
/// doubt, but not with another point.
#[test]
fn rounding_in_the_data_is_no_unit() {
    let mut doubts = 0;
    for seed in 0..300 {
        let flat = seed % 2 == 1;
        let model = |noise: f64| {
            let (mut p, cone) = quadratic_with_rounding(&mut Rng::new(seed), noise);
            for t in p.p_lower.iter_mut().filter(|t| flat && t.row % 3 != 1) {
                t.val *= noise * 1e-17;
            }
            (p, cone)
        };
        let ((clean, cone), (noisy, _)) = (model(0.0), model(1.0));
        let want = conic(&clean, &cone, 1e-8);
        if want.status != QpStatus::Optimal {
            continue;
        }
        for use_hsde in [true, false] {
            let opts = QpOptions {
                use_hsde,
                ..QpOptions::default()
            };
            let got = solve_socp_ipm(&noisy, &[cone], &opts, backend);
            let name = format!("model {seed}, hsde {use_hsde}: {:?}", got.status);
            let off = (got.obj - want.obj).abs() / (1.0 + want.obj.abs());
            assert!(off < 1e-5, "{name}, {} for {}", got.obj, want.obj);
            if got.status != QpStatus::Optimal {
                let allowed = flat && !use_hsde && got.status == QpStatus::OptimalInaccurate;
                assert!(allowed, "{name}");
                doubts += 1;
            }
        }
    }
    assert!(doubts > 0, "no model whose units are rounding");
}

/// Where [`stages`] puts the rounding.
#[derive(Debug, Clone, Copy, PartialEq)]
enum In {
    Equality,
    Inequality,
    Bound,
}

/// Twenty stages, each of which passes on what the one before it made: every
/// constant is zero but `first`. Those zeros are `noise` times what rounding or
/// a file of ten digits leaves in place of one, `2^-53` up to `2^-30`, or for a
/// bound, which is read as stated from further down, `2^-39`. A linear program,
/// or one of four variables is curved.
fn stages(r: &mut Rng, first: f64, noise: f64, place: In, curved: bool) -> QpProblem {
    const WIDE: usize = 3;
    const LONG: usize = 20;
    let digits = if place == In::Bound { 15.0 } else { 24.0 };
    let n = WIDE * LONG;
    let sign = if place == In::Inequality { -1.0 } else { 1.0 };
    let (mut rows, mut rhs, mut lb) = (Vec::new(), Vec::new(), vec![0.0; n]);
    for i in 0..LONG {
        for k in 0..WIDE {
            rows.push(tri(i, WIDE * i + k, sign * (0.25 + 0.75 * r.u())));
            if i > 0 {
                rows.push(tri(i, WIDE * (i - 1) + k, -sign * (0.25 + 0.75 * r.u())));
            }
        }
        let zero = noise * 2.0_f64.powi(-53 + (digits * r.u()) as i32);
        rhs.push(sign * if i == 0 { first } else { zero });
        if place == In::Bound {
            rhs[i] = if i == 0 { first } else { 0.0 };
            lb[WIDE * i] = zero;
        }
    }
    let p_lower = (0..n)
        .filter(|j| curved && j % 4 == 0)
        .map(|j| tri(j, j, 1.0 + 19.0 * r.u()))
        .collect();
    let c = (0..n).map(|_| 1.0 + 39.0 * r.u()).collect();
    let (a, b, g, h) = match place {
        In::Inequality => (vec![], vec![], rows, rhs),
        _ => (rows, rhs, vec![], vec![]),
    };
    QpProblem {
        n,
        p_lower,
        c,
        a,
        b,
        g,
        h,
        lb,
        ub: vec![],
    }
}

/// QBORE3D and QSCSD8 of Maros-Meszaros have `2^-53` and the like for most of
/// their zero right-hand sides. Read as the sizes of their rows, they made the
/// variables `1e-15` and the first model infeasible.
#[test]
fn constants_that_are_rounding_say_nothing() {
    let opts = QpOptions::default();
    for place in [In::Equality, In::Inequality, In::Bound] {
        for seed in 0..10 {
            let model = |noise: f64| stages(&mut Rng::new(seed), 5.0, noise, place, seed % 2 == 1);
            let (clean, noisy) = (model(0.0), model(1.0));
            let want = solve_qp_ipm(&clean, &opts, backend);
            assert_eq!(want.status, QpStatus::Optimal, "{place:?} {seed}");
            let got = solve_qp_ipm(&noisy, &opts, backend);
            let name = format!("{place:?} {seed}: {:?} {}", got.status, got.iters);
            assert_eq!(got.status, QpStatus::Optimal, "{name}");
            assert!((got.obj - want.obj).abs() < 1e-6 * want.obj, "{name}");
            assert!(got.iters <= want.iters + 3, "{name} for {}", want.iters);
            let cone = ConeSpec::Nonneg(noisy.h.len());
            let u = Units::random(&noisy, &cone, 5.0, &mut Rng::new(seed + 100));
            let got = solve_qp_ipm(&u.restate(&noisy), &opts, backend);
            let name = format!("{place:?} {seed} restated: {:?}", got.status);
            assert_eq!(got.status, QpStatus::Optimal, "{name}");
            assert!((got.obj / u.f - want.obj).abs() < 1e-5 * want.obj, "{name}");
        }
    }
}

/// The other side of it: a constant of `1e-15` beside a 5 is data where the
/// amounts it belongs to are that small, which their cost says.
#[test]
fn a_tiny_constant_that_is_data_is_kept() {
    let (unit, small) = (1e-15, 5e-15);
    for place in [In::Equality, In::Inequality] {
        for seed in 0..10 {
            let mut p = stages(&mut Rng::new(seed), small, 0.0, place, false);
            p.c.iter_mut().for_each(|c| *c /= unit);
            let q = stages(&mut Rng::new(seed + 50), 5.0, 0.0, place, false);
            let (n, m) = (p.n, p.b.len().max(p.h.len()));
            let join = |p: &[Triplet], q: &[Triplet], row: usize| -> Vec<Triplet> {
                let moved = q.iter().map(|t| tri(t.row + row, t.col + n, t.val));
                p.iter().copied().chain(moved).collect()
            };
            let both = QpProblem {
                n: 2 * n,
                p_lower: join(&p.p_lower, &q.p_lower, n),
                c: [&p.c[..], &q.c].concat(),
                a: join(&p.a, &q.a, m),
                b: [&p.b[..], &q.b].concat(),
                g: join(&p.g, &q.g, m),
                h: [&p.h[..], &q.h].concat(),
                lb: vec![0.0; 2 * n],
                ub: vec![],
            };
            let sol = solve_qp_ipm(&both, &QpOptions::default(), backend);
            assert_eq!(sol.status, QpStatus::Optimal, "{place:?} {seed}");
            let first = both.a.iter().chain(&both.g).filter(|t| t.row == 0);
            let made: f64 = first.map(|t| t.val.abs() * sol.x[t.col]).sum();
            assert!(
                (made - small).abs() < 1e-3 * small,
                "{place:?} {seed}: {made:e}"
            );
        }
    }
}

/// Rows in units of their own, and coefficients over three decades. A variable can
/// be a thousand times what it is without standing out in a row where its
/// coefficient is small, and a row it is large in was then measured by that: one
/// that was off by `5e-4` of its terms was held, and the point without it optimal.
#[test]
fn a_row_is_measured_by_its_terms_at_the_answer() {
    let cone = ConeSpec::Nonneg(6);
    for seed in 0..150 {
        let mut r = Rng::new(seed);
        let mut p = model(&cone, &mut r);
        let middle: Vec<f64> = (0..p.n).map(|_| r.s()).collect();
        for (ts, side) in [(&mut p.a, &mut p.b), (&mut p.g, &mut p.h)] {
            side.iter_mut().for_each(|v| *v = 0.0);
            for t in ts.iter_mut() {
                t.val *= 10.0_f64.powf(-3.0 * r.u());
                side[t.row] += t.val * middle[t.col];
            }
        }
        let plain = conic(&p, &cone, 1e-10);
        assert_eq!(plain.status, QpStatus::Optimal, "{seed}");
        let mut u = Units::random(&p, &cone, 9.0, &mut r);
        (u.x, u.f) = (vec![1.0; p.n], 1.0);
        let sol = solve_qp_ipm(&u.restate(&p), &QpOptions::default(), backend);
        assert_eq!(sol.status, QpStatus::Optimal, "{seed}");
        let off = (sol.obj - plain.obj).abs() / (1.0 + plain.obj.abs());
        assert!(off < 1e-5, "{seed}: f is off by {off:e}");
    }
}

/// `0 ≤ x₀ ≤ 1e-9` with `x₀ ≥ 5e-10` and a cost of `1e9` that asks for less, beside
/// another variable near one. The size of a limit on one variable is stated: it
/// is no noise, though in a sum it would be.
#[test]
fn a_tiny_limit_on_one_variable_is_kept() {
    let least = 5e-10;
    for row in [1.0, 1e30] {
        for as_bound in [false, true] {
            let p = QpProblem {
                n: 2,
                p_lower: vec![tri(0, 0, 1.0), tri(1, 1, 1.0)],
                c: vec![1e9, -1.0],
                a: vec![],
                b: vec![],
                g: if as_bound {
                    vec![]
                } else {
                    vec![tri(0, 0, -row)]
                },
                h: if as_bound { vec![] } else { vec![-row * least] },
                lb: vec![if as_bound { least } else { 0.0 }, 0.0],
                ub: vec![2.0 * least, 10.0],
            };
            for (engine, solve) in QP_ENGINES {
                let sol = solve(&p);
                let name = format!("{engine}, row {row:e}, bound {as_bound}: {:?}", sol.x);
                // The direct driver gives up on the two bounds, which it may: it
                // is not to call another point the optimum.
                if engine == "direct ipm" && sol.status == QpStatus::NumericalFailure {
                    continue;
                }
                assert_eq!(sol.status, QpStatus::Optimal, "{name}");
                assert!((sol.x[0] - least).abs() < 1e-2 * least, "{name}");
                assert!((sol.x[1] - 1.0).abs() < 1e-6, "{name}");
            }
        }
    }
}

/// A concave curve through noise, with a limit on its slope, like STADAT3 of
/// Maros-Meszaros. Nothing is small but its objective, a mean, and it is solved
/// in the units it comes in: with its rows and variables restated as well this
/// one took twice the iterations, and STADAT3 35 for 17.
#[test]
fn a_small_objective_alone_costs_no_iterations() {
    const N: usize = 800;
    let steep = N as f64 / 2.0;
    for seed in 0..4 {
        let mut r = Rng::new(seed);
        let mean = |total: f64, r: &mut Rng| {
            let weight = |j: usize| if j == 0 { 0.0 } else { total / steep };
            let (mut g, mut h) = (Vec::new(), Vec::new());
            for sign in [1.0, -1.0] {
                for j in 0..N {
                    g.push(tri(h.len(), j, -sign * steep));
                    g.push(tri(h.len(), j + 1, sign * steep));
                    h.push(6.0);
                }
            }
            for j in 1..N {
                for (k, v) in [(j - 1, 1.0), (j, -2.0), (j + 1, 1.0)] {
                    g.push(tri(h.len(), k, v * steep));
                }
                h.push(0.0);
            }
            QpProblem {
                n: N + 1,
                p_lower: (1..=N).map(|j| tri(j, j, weight(j))).collect(),
                c: (0..=N).map(|j| -weight(j) * 50.0 * r.s()).collect(),
                a: vec![],
                b: vec![],
                g,
                h,
                lb: vec![],
                ub: vec![],
            }
        };
        let (small, plain) = (mean(1.0, &mut Rng::new(seed)), mean(steep, &mut r));
        let small = solve_qp_ipm(&small, &QpOptions::default(), backend);
        let plain = solve_qp_ipm(&plain, &QpOptions::default(), backend);
        assert_eq!(plain.status, QpStatus::Optimal, "{seed}");
        assert_eq!(small.status, QpStatus::Optimal, "{seed}");
        let off = (steep * small.obj - plain.obj).abs();
        assert!(off < 1e-6 * plain.obj.abs(), "{seed}: {off:e}");
        let (some, usual) = (small.iters, plain.iters);
        assert!(some <= usual + 3, "{seed}: {some} iterations for {usual}");
    }
}

/// HUES-MOD of Maros-Meszaros, small: two rows with coefficients from `1e-4`
/// down to `1e-21`, and for each variable the bound that they imply. Units read
/// off such bounds are wrong by `1e11`, and an answer found in them misses `tol`
/// in the caller's. That is not the last word: the model is solved as given too.
#[test]
fn an_answer_that_misses_tol_in_the_callers_units_is_not_the_last_word() {
    for seed in 0..10 {
        let mut r = Rng::new(seed);
        const N: usize = 200;
        let mut a = Vec::new();
        for j in 0..N {
            let along = j as f64 / N as f64;
            a.push(tri(0, j, 1e-4 * (0.1 + along)));
            a.push(tri(
                1,
                j,
                1e-4 * 10.0_f64.powf(-17.0 * along.powi(3) - 0.1 * r.u()),
            ));
        }
        let b: Vec<f64> = (0..2)
            .map(|i| a.iter().filter(|t| t.row == i).map(|t| 1e5 * t.val).sum())
            .collect();
        let ub = (0..N).map(|j| b[1] / a[2 * j + 1].val).collect();
        let p = QpProblem {
            n: N,
            p_lower: (0..N).map(|j| tri(j, j, 2e-4)).collect(),
            c: vec![0.0; N],
            a,
            b,
            g: vec![],
            h: vec![],
            lb: vec![0.0; N],
            ub,
        };
        let sol = solve_qp_ipm(&p, &QpOptions::default(), backend);
        assert_eq!(
            sol.status,
            QpStatus::Optimal,
            "{seed}, {} iterations",
            sol.iters
        );
        let error = sol.kkt_residuals_above_floor(&p).kkt_error();
        assert!(error < 1e-8, "{seed}: {error:e}");
    }
}

/// Data of up to six digits beside numbers `1e15` as large looks like what
/// rounding leaves, and the result says so where the row is not held. With seven
/// digits it is held, and a row that says nothing is not worth a note.
#[test]
fn a_tiny_row_that_is_not_held_is_reported() {
    for size in [1e-15, 3e-14] {
        for (row, limit, held) in [
            ([0.123456, 0.654321], 0.5, false),
            ([0.1234567, 0.7654321], 0.5, true),
            ([0.123456, 0.654321], 5.0, true),
        ] {
            let p = QpProblem {
                n: 2,
                p_lower: vec![],
                c: vec![-1.0, -1.0],
                a: vec![],
                b: vec![],
                g: vec![
                    tri(0, 0, size * row[0]),
                    tri(0, 1, size * row[1]),
                    tri(1, 0, 1.0),
                    tri(1, 1, 1.0),
                ],
                h: vec![size * limit, 3.0],
                lb: vec![0.0; 2],
                ub: vec![2.0; 2],
            };
            let sol = solve_qp_ipm(&p, &QpOptions::default(), backend);
            assert_eq!(sol.status, QpStatus::Optimal);
            let name = format!("{size:e} {row:?} {limit}: {:?}", sol.x);
            let used = row[0] * sol.x[0] + row[1] * sol.x[1];
            assert_eq!(used < limit + 1e-6, held, "{name}");
            assert_eq!(sol.ignored_rows_note(&p).is_none(), held, "{name}");
        }
    }
}

/// `x₀ − x₁ = gap`, `x₁ − x₂ = gap`, `x₂ − x₀ = 0` within a box contradict one
/// another. By `1e-10` of the box that is a rounded constant, and `tol` allows
/// for it: units read off the constants made it infeasible. By `1e-4` it is.
/// What `1e-16` leaves beside the box costs no iterations either.
#[test]
fn a_contradiction_within_rounding_is_none() {
    let place = |unit: f64, gap: f64, cost: f64, use_hsde: bool| {
        let p = QpProblem {
            n: 3,
            p_lower: vec![],
            c: vec![-cost; 3],
            a: vec![
                tri(0, 0, 1.0),
                tri(0, 1, -1.0),
                tri(1, 1, 1.0),
                tri(1, 2, -1.0),
                tri(2, 2, 1.0),
                tri(2, 0, -1.0),
            ],
            b: vec![gap * unit, gap * unit, 0.0],
            g: vec![],
            h: vec![],
            lb: vec![0.0; 3],
            ub: vec![unit; 3],
        };
        let opts = QpOptions {
            use_hsde,
            ..QpOptions::default()
        };
        let sol = solve_qp_ipm(&p, &opts, backend);
        (sol.status, sol.x[0] / unit, sol.iters)
    };
    for use_hsde in [true, false] {
        for unit in [1e-6, 1e-2, 1.0] {
            for cost in [1e-3, 1.0, 1e3] {
                let name = format!("hsde {use_hsde}, unit {unit:e}, cost {cost:e}");
                for gap in [1e-13, 1e-10, 1e-9] {
                    let (status, x, _) = place(unit, gap, cost / unit, use_hsde);
                    assert_eq!(status, QpStatus::Optimal, "{name}, gap {gap:e}");
                    assert!((x - 1.0).abs() < 1e-4, "{name}, gap {gap:e}: {x}");
                }
                let iters = |gap: f64| place(unit, gap, cost / unit, use_hsde).2;
                assert!(iters(1e-16) <= iters(0.0) + 3, "{name}: {}", iters(1e-16));
                let (status, ..) = place(unit, 1e-4, cost / unit, use_hsde);
                assert_eq!(status, QpStatus::PrimalInfeasible, "{name}");
            }
        }
    }
}
