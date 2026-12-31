//! Programs whose only non-polyhedral cone is a PSD one, on the symmetric
//! drivers. Two defects found while fixing gh#1498:
//!
//! - the Mehrotra corrector was taken in unscaled coordinates, which cycled
//!   (hundreds of iterations on models that need ten), as gh#1050 did for the
//!   second-order cone;
//! - a sparse block solved by its cliques came back with zeros in the dual
//!   entries outside the pattern, so `Optimal` carried a `z` outside the cone.
//!
//! Status and objective were right in both, so the tests read the iteration
//! count and the dual.

use pounce_convex::{
    ConeSpec, QpOptions, QpProblem, QpSolution, QpStatus, Triplet, solve_socp_ipm,
};
use pounce_feral::FeralSolverInterface;
use pounce_linsol::SparseSymLinearSolverInterface;
use std::f64::consts::SQRT_2;

fn backend() -> Box<dyn SparseSymLinearSolverInterface> {
    Box::new(FeralSolverInterface::new())
}

/// Row of entry `(i, j)`, `i ≥ j`, in the `svec` of a matrix of order `n`.
fn row(n: usize, i: usize, j: usize) -> usize {
    j * n - j * (j + 1) / 2 + i
}

/// Whether the `svec` block `v` plus `eps·I` has a Cholesky factor.
fn is_psd(v: &[f64], n: usize, eps: f64) -> bool {
    let mut l = vec![vec![0.0; n]; n];
    for j in 0..n {
        for i in j..n {
            let a = v[row(n, i, j)];
            let a = if i == j { a + eps } else { a / SQRT_2 };
            let d = a - (0..j).map(|q| l[i][q] * l[j][q]).sum::<f64>();
            if i > j {
                l[i][j] = d / l[j][j];
            } else if d > 0.0 {
                l[j][j] = d.sqrt();
            } else {
                return false;
            }
        }
    }
    true
}

/// `max λ s.t. M − λI ⪰ 0`: `λ = λ_min(M)`, dual `Z ⪰ 0` with `tr Z = 1` and
/// `⟨M, Z⟩ = λ`. `M` has the given lower-triangle entries. `extra` rows
/// `λ ≤ bound` follow the block when given.
fn least_eigenvalue(n: usize, entries: &[(usize, usize, f64)], bound: Option<f64>) -> QpProblem {
    let d = n * (n + 1) / 2;
    let mut h = vec![0.0; d];
    for &(i, j, v) in entries {
        h[row(n, i, j)] = if i == j { v } else { SQRT_2 * v };
    }
    let mut g: Vec<Triplet> = (0..n).map(|i| Triplet::new(row(n, i, i), 0, 1.0)).collect();
    if let Some(b) = bound {
        g.push(Triplet::new(d, 0, 1.0));
        h.push(b);
    }
    QpProblem {
        n: 1,
        p_lower: vec![],
        c: vec![-1.0],
        a: vec![],
        b: vec![],
        g,
        h,
        lb: vec![],
        ub: vec![],
    }
}

/// `z` certifies the bound: in the cone, `tr Z = 1`, `⟨M, Z⟩ = λ`. Together
/// they prove `λ` optimal with no reference to how the solve went.
#[track_caller]
fn assert_certified(p: &QpProblem, n: usize, sol: &QpSolution) {
    const EPS: f64 = 1e-7;
    assert_eq!(sol.status, QpStatus::Optimal);
    let z = &sol.z[..n * (n + 1) / 2];
    assert!(is_psd(z, n, EPS), "dual outside the cone: {z:?}");
    let trace: f64 = (0..n).map(|i| z[row(n, i, i)]).sum();
    assert!((trace - 1.0).abs() < EPS, "tr Z = {trace}");
    let value: f64 = p.h.iter().zip(z).map(|(a, b)| a * b).sum();
    assert!((value - sol.x[0]).abs() < EPS, "{value} vs {}", sol.x[0]);
}

fn band(n: usize, width: usize) -> Vec<(usize, usize, f64)> {
    (0..n)
        .flat_map(|j| (j..n.min(j + width + 1)).map(move |i| (i, j)))
        .map(|(i, j)| (i, j, if i == j { 1.0 + j as f64 * 0.3 } else { 0.7 }))
        .collect()
}

/// One pattern per shape the clique tree can take. A connected sparse block
/// is split by cliques; the last one is split into its components first, and
/// one of those by cliques.
#[test]
fn a_sparse_psd_block_returns_a_dual_in_the_cone() {
    let arrow: Vec<_> = (0..5)
        .flat_map(|i| [(i, i, 1.0 + i as f64), (5, i, 0.8)])
        .chain([(5, 5, 2.0)])
        .collect();
    let mut cycle: Vec<_> = (0..5).map(|i| (i, i, 1.0)).collect();
    cycle.extend([
        (1, 0, 0.9),
        (2, 1, 0.9),
        (3, 2, 0.9),
        (4, 3, 0.9),
        (4, 0, 0.9),
    ]);
    let mut parts = band(3, 1);
    parts.extend([(3, 3, 0.4), (4, 3, 0.1), (4, 4, 0.4)]);
    for (name, n, m) in [
        ("tridiagonal", 4, band(4, 1)),
        ("pentadiagonal", 8, band(8, 2)),
        ("arrow", 6, arrow),
        ("cycle, with fill", 5, cycle),
        ("two components", 5, parts),
    ] {
        for use_hsde in [true, false] {
            let p = least_eigenvalue(n, &m, None);
            let opts = QpOptions {
                use_hsde,
                ..QpOptions::default()
            };
            let sol = solve_socp_ipm(&p, &[ConeSpec::Psd(n)], &opts, backend);
            println!("{name}, hsde {use_hsde}");
            assert_certified(&p, n, &sol);
        }
    }
}

/// The dual of a primal-infeasible program is a certificate, and it is one
/// only if it is in the cone. `M − λI ⪰ 0` with `λ ≥ 0.6`, which is above
/// `λ_min(M) = 0.21` but below every diagonal entry of `M`: no multiplier on
/// the diagonal alone proves it.
#[test]
fn an_infeasibility_certificate_of_a_sparse_block_is_in_the_cone() {
    let n = 5;
    let mut p = least_eigenvalue(n, &band(n, 1), Some(-0.6));
    let last = p.g.len() - 1;
    p.g[last].val = -1.0;
    let d = n * (n + 1) / 2;
    let cones = [ConeSpec::Psd(n), ConeSpec::Nonneg(1)];
    let sol = solve_socp_ipm(&p, &cones, &QpOptions::default(), backend);
    assert_eq!(sol.status, QpStatus::PrimalInfeasible);
    let scale = sol.z.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    assert!(scale > 0.0);
    assert!(is_psd(&sol.z[..d], n, 1e-7 * scale) && sol.z[d] >= 0.0);
    let gz: f64 = p.g.iter().map(|t| t.val * sol.z[t.row]).sum();
    let hz: f64 = p.h.iter().zip(&sol.z).map(|(a, b)| a * b).sum();
    assert!(gz.abs() < 1e-7 * scale && hz < 0.0, "Gᵀz {gz}, hᵀz {hz}");
}

/// Took 216 iterations with the unscaled second-order term, 8 with the scaled
/// one.
#[test]
fn the_corrector_does_not_cycle() {
    let p = QpProblem {
        n: 2,
        p_lower: vec![
            Triplet::new(0, 0, 0.403),
            Triplet::new(1, 0, 0.838),
            Triplet::new(1, 1, 1.745),
        ],
        c: vec![4.233, -0.08],
        a: vec![],
        b: vec![],
        g: vec![
            Triplet::new(0, 0, 0.923),
            Triplet::new(1, 0, 1.865),
            Triplet::new(1, 1, -1.382),
            Triplet::new(2, 0, -0.799),
            Triplet::new(2, 1, 0.042),
            Triplet::new(4, 0, -0.886),
        ],
        h: vec![3.009, 0.404, 0.306, 1.723, 2.02],
        lb: vec![],
        ub: vec![],
    };
    let cones = [ConeSpec::Psd(2), ConeSpec::Nonneg(2)];
    let sol = solve_socp_ipm(&p, &cones, &QpOptions::default(), backend);
    assert_eq!(sol.status, QpStatus::Optimal);
    assert!(sol.iters <= 20, "{} iterations", sol.iters);
}
