//! Exponential- and power-cone models with many blocks, where the
//! non-symmetric driver used to take more iterations the more blocks there were:
//! 170 on the 100-point entropy model below and 183 on the logistic one, where it
//! now takes 10 and 12.
//!
//! A slow solve still gives the right answer, so an answer alone would not show
//! it: every test bounds the iteration count too, at about 1.5 times what the
//! solve takes. The answers are checked against first-order conditions of the
//! smooth problem each model encodes, evaluated at the returned point.

use pounce_convex::{
    ConeSpec, QpOptions, QpProblem, QpSolution, QpStatus, Triplet, solve_socp_ipm,
};
use pounce_feral::FeralSolverInterface;
use pounce_linsol::SparseSymLinearSolverInterface;

fn backend() -> Box<dyn SparseSymLinearSolverInterface> {
    Box::new(FeralSolverInterface::new())
}

/// Numbers in `(−1, 1)` that are the same on every run (splitmix64).
struct Draws(u64);

impl Draws {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }

    fn vec(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.next()).collect()
    }
}

/// A conic model built row by row, in the `s = h − Gx` convention.
struct Model {
    prob: QpProblem,
    cones: Vec<ConeSpec>,
}

impl Model {
    fn new(c: Vec<f64>) -> Self {
        Model {
            prob: QpProblem {
                n: c.len(),
                p_lower: vec![],
                c,
                a: vec![],
                b: vec![],
                g: vec![],
                h: vec![],
                lb: vec![],
                ub: vec![],
            },
            cones: vec![],
        }
    }

    /// Put `rows` in `cone`, each `(terms, constant)` for `Σ v·x_j + constant`.
    fn cone(&mut self, cone: ConeSpec, rows: &[(&[(usize, f64)], f64)]) {
        for (terms, constant) in rows {
            let r = self.prob.h.len();
            let g = terms.iter().map(|&(j, v)| Triplet::new(r, j, -v));
            self.prob.g.extend(g);
            self.prob.h.push(*constant);
        }
        self.cones.push(cone);
    }

    fn equality(&mut self, terms: &[(usize, f64)], b: f64) {
        let r = self.prob.b.len();
        let a = terms.iter().map(|&(j, v)| Triplet::new(r, j, v));
        self.prob.a.extend(a);
        self.prob.b.push(b);
    }

    fn solve(&self, most: usize) -> QpSolution {
        let sol = solve_socp_ipm(&self.prob, &self.cones, &QpOptions::default(), backend);
        assert_eq!(sol.status, QpStatus::Optimal);
        assert!(
            sol.iters <= most,
            "{} iterations, expected at most {most}",
            sol.iters
        );
        sol
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `min Σ xᵢ log(xᵢ/qᵢ)` with `Σ xᵢ` and `Σ (i/K)·xᵢ` given: at the minimum
/// `log(xᵢ/qᵢ)` is affine in `i`.
#[test]
fn relative_entropy_with_many_exponential_blocks() {
    for (k, most) in [(100, 15), (1000, 15)] {
        let mut draws = Draws(1);
        let q: Vec<f64> = draws.vec(k).iter().map(|v| v.exp() / k as f64).collect();
        let at = |i: usize| i as f64 / k as f64;
        // Variables x then t, with (−tᵢ, xᵢ, qᵢ) ∈ K_exp, i.e. tᵢ ≥ xᵢlog(xᵢ/qᵢ).
        let mut m = Model::new([vec![0.0; k], vec![1.0; k]].concat());
        for i in 0..k {
            let rows: [(&[(usize, f64)], f64); 3] =
                [(&[(k + i, -1.0)], 0.0), (&[(i, 1.0)], 0.0), (&[], q[i])];
            m.cone(ConeSpec::Exponential, &rows);
        }
        m.equality(&(0..k).map(|i| (i, 1.0)).collect::<Vec<_>>(), 1.0);
        m.equality(&(0..k).map(|i| (i, at(i))).collect::<Vec<_>>(), 0.4);
        let sol = m.solve(most);
        let level: Vec<f64> = (0..k).map(|i| (sol.x[i] / q[i]).ln()).collect();
        let slope = (level[k - 1] - level[0]) / (at(k - 1) - at(0));
        for (i, l) in level.iter().enumerate() {
            let want = level[0] + slope * at(i);
            assert!((l - want).abs() < 1e-5, "x[{i}]: {l} vs {want}");
        }
    }
}

/// Ridge logistic regression, two exponential blocks and a row for every
/// observation: `min 0.05‖w‖² + Σ log(1 + exp(−dᵢᵀw))`.
#[test]
fn logistic_regression_with_many_exponential_blocks() {
    let (k, d) = (80, 5);
    let mut draws = Draws(2);
    let rows: Vec<Vec<f64>> = (0..k)
        .map(|_| draws.vec(d).iter().map(|v| 2.0 * v + 0.3).collect())
        .collect();
    let (t, u, v) = (|i| d + i, |i| d + k + i, |i| d + 2 * k + i);
    let mut m = Model::new([vec![0.0; d], vec![1.0; k], vec![0.0; 2 * k]].concat());
    m.prob.p_lower = (0..d).map(|j| Triplet::new(j, j, 0.1)).collect();
    for i in 0..k {
        // u ≥ exp(−t), v ≥ exp(−dᵀw − t), u + v ≤ 1.
        m.cone(
            ConeSpec::Exponential,
            &[(&[(t(i), -1.0)], 0.0), (&[], 1.0), (&[(u(i), 1.0)], 0.0)],
        );
        let mut e: Vec<(usize, f64)> = (0..d).map(|j| (j, -rows[i][j])).collect();
        e.push((t(i), -1.0));
        m.cone(
            ConeSpec::Exponential,
            &[(&e, 0.0), (&[], 1.0), (&[(v(i), 1.0)], 0.0)],
        );
        m.cone(ConeSpec::Nonneg(1), &[(&[(u(i), -1.0), (v(i), -1.0)], 1.0)]);
    }
    let sol = m.solve(18);
    let w = &sol.x[..d];
    for j in 0..d {
        let g: f64 = rows
            .iter()
            .map(|r| -r[j] / (1.0 + dot(r, w).exp()))
            .sum::<f64>()
            + 0.1 * w[j];
        assert!(g.abs() < 1e-5, "gradient[{j}] = {g}");
    }
}

/// `min cᵀx − Σ log(bᵢ − aᵢᵀx)`, one exponential block for every logarithm.
#[test]
fn analytic_centre_with_many_exponential_blocks() {
    let (k, n) = (80, 10);
    let mut draws = Draws(3);
    let rows: Vec<Vec<f64>> = (0..k).map(|_| draws.vec(n)).collect();
    let b: Vec<f64> = draws.vec(k).iter().map(|v| 1.25 + 0.75 * v).collect();
    let c = draws.vec(n);
    let mut m = Model::new([c.clone(), vec![-1.0; k]].concat());
    for i in 0..k {
        // tᵢ ≤ log(bᵢ − aᵢᵀx)
        let slack: Vec<(usize, f64)> = (0..n).map(|j| (j, -rows[i][j])).collect();
        m.cone(
            ConeSpec::Exponential,
            &[(&[(n + i, 1.0)], 0.0), (&[], 1.0), (&slack, b[i])],
        );
    }
    let sol = m.solve(18);
    let x = &sol.x[..n];
    for j in 0..n {
        let g: f64 = c[j]
            + rows
                .iter()
                .zip(&b)
                .map(|(r, bi)| r[j] / (bi - dot(r, x)))
                .sum::<f64>();
        assert!(g.abs() < 1e-5, "gradient[{j}] = {g}");
    }
}

/// `min ‖Fx − g‖_p` through `|rᵢ| ≤ tᵢ^{1/p}·T^{1−1/p}`, `Σ tᵢ = T`, one power
/// block for every residual.
#[test]
fn p_norm_with_many_power_blocks() {
    let (k, d) = (60, 12);
    for (p, most) in [(1.5, 18), (3.0, 19), (6.0, 21)] {
        let mut draws = Draws(4);
        let f: Vec<Vec<f64>> = (0..k).map(|_| draws.vec(d)).collect();
        let g = draws.vec(k);
        let (t, total) = (|i| d + i, d + k);
        let mut c = vec![0.0; d + k + 1];
        c[total] = 1.0;
        let mut m = Model::new(c);
        for i in 0..k {
            let r: Vec<(usize, f64)> = (0..d).map(|j| (j, f[i][j])).collect();
            m.cone(
                ConeSpec::Power(1.0 / p),
                &[(&r, -g[i]), (&[(t(i), 1.0)], 0.0), (&[(total, 1.0)], 0.0)],
            );
        }
        let mut sum: Vec<(usize, f64)> = (0..k).map(|i| (t(i), 1.0)).collect();
        sum.push((total, -1.0));
        m.equality(&sum, 0.0);
        let sol = m.solve(most);
        let x = &sol.x[..d];
        let r: Vec<f64> = f.iter().zip(&g).map(|(fi, gi)| dot(fi, x) - gi).collect();
        let norm = r.iter().map(|v| v.abs().powf(p)).sum::<f64>().powf(1.0 / p);
        assert!((sol.obj - norm).abs() < 1e-6 * norm, "p = {p}");
        for j in 0..d {
            let grad: f64 = r
                .iter()
                .zip(&f)
                .map(|(ri, fi)| (ri.abs() / norm).powf(p - 1.0) * ri.signum() * fi[j])
                .sum();
            assert!(grad.abs() < 1e-3, "p = {p}: gradient[{j}] = {grad}");
        }
    }
}

/// `s ∈ K_exp` for 60 blocks whose combination with `z ∈ K_exp*` is a Farkas
/// certificate: `Gᵀz = 0`, `hᵀz < 0`.
#[test]
fn many_blocks_that_cannot_all_hold() {
    let (k, n) = (60, 8);
    let mut draws = Draws(5);
    let mut m = Model::new(draws.vec(n));
    // z = (−1, 0, e^{−1}·1.5) is inside K_exp*.
    let z = [-1.0, 0.0, 1.5 / std::f64::consts::E];
    let zz = k as f64 * dot(&z, &z);
    let g: Vec<Vec<f64>> = (0..3 * k).map(|_| draws.vec(n)).collect();
    let h = draws.vec(3 * k);
    let along = |f: &dyn Fn(usize) -> f64| (0..3 * k).map(|i| z[i % 3] * f(i)).sum::<f64>() / zz;
    let shift: Vec<f64> = (0..n).map(|j| along(&|i| g[i][j])).collect();
    let shift_h = along(&|i| h[i]) + 1.0 / zz;
    for i in 0..k {
        let row = |r: usize| -> (Vec<(usize, f64)>, f64) {
            let e = 3 * i + r;
            let terms = (0..n).map(|j| (j, -(g[e][j] - z[r] * shift[j]))).collect();
            (terms, h[e] - z[r] * shift_h)
        };
        let (a, b, c) = (row(0), row(1), row(2));
        m.cone(
            ConeSpec::Exponential,
            &[(&a.0, a.1), (&b.0, b.1), (&c.0, c.1)],
        );
    }
    let sol = solve_socp_ipm(&m.prob, &m.cones, &QpOptions::default(), backend);
    assert_eq!(sol.status, QpStatus::PrimalInfeasible);
    assert!(sol.iters <= 25, "{} iterations", sol.iters);
}

/// `min Σ exp(aᵢᵀu + bᵢ)` with `bᵢ` up to 16 or 18, so an objective near `1e7`.
/// An absolute `1e-8` on its duality gap is more than double precision has left:
/// the solve has to end on the scale-relative residual. The first model gets
/// that below `tol`, and took 66 iterations to end without the test for it. The
/// second stops short of `tol` at a point that passes the certificate (100
/// without), and the third at one that passes it after the polish (274).
#[test]
fn a_large_objective_stops_on_the_relative_residual() {
    for (seed, k, n, size, most) in [
        (2, 30, 8, 8.0, 35),
        (9, 60, 4, 8.0, 50),
        (3, 60, 4, 9.0, 60),
    ] {
        let mut draws = Draws(seed);
        let a: Vec<Vec<f64>> = (0..k).map(|_| draws.vec(n)).collect();
        let b: Vec<f64> = draws.vec(k).iter().map(|v| size * (1.0 + v)).collect();
        let mut m = Model::new([vec![0.0; n], vec![1.0; k]].concat());
        for i in 0..k {
            let e: Vec<(usize, f64)> = (0..n).map(|j| (j, a[i][j])).collect();
            m.cone(
                ConeSpec::Exponential,
                &[(&e, b[i]), (&[], 1.0), (&[(n + i, 1.0)], 0.0)],
            );
        }
        let sol = m.solve(most);
        let u = &sol.x[..n];
        let terms = || a.iter().zip(&b).map(|(r, bi)| (dot(r, u) + bi).exp());
        let total: f64 = terms().sum();
        assert!((sol.obj - total).abs() < 1e-9 * total);
        for j in 0..n {
            let g: f64 = terms().zip(&a).map(|(t, r)| t * r[j]).sum();
            assert!(g.abs() < 1e-8 * total, "gradient[{j}] = {g}");
        }
    }
}
