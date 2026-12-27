//! gh#1434: a stopped exp/power solve must not be promoted to `Optimal` while
//! its objective is still far off.
//!
//! The gate read the largest single block's `⟨s, z⟩`, over `1 + |objective|`.
//! With many blocks and a small objective both hide the error: CBLIB
//! `LogExpCR-n500-m400` was `optimal` with the objective wrong by `1.2e-3`,
//! relative. This is a 3-asset, 20-scenario model of the same family, stopped
//! by the iteration cap at every point on its way in.
//!
//! The oracle is the converged solve; see `hsde_nonsym`'s unit tests for each
//! term of the gap on its own.

use pounce_convex::{
    ConeSpec, QpOptions, QpProblem, QpSolution, QpStatus, Triplet, solve_socp_ipm,
};
use pounce_feral::FeralSolverInterface;
use pounce_linsol::SparseSymLinearSolverInterface;

fn backend() -> Box<dyn SparseSymLinearSolverInterface> {
    Box::new(FeralSolverInterface::new())
}

/// Entropic value-at-risk of a long-only portfolio, over `(x, v, t, u)`:
/// `min v s.t. Σx = 1, x ≥ 0, Σuᵢ ≤ 0.05·m·t, t·exp((−rᵢ·x − v)/t) ≤ uᵢ`.
/// Returns are about 1%, so the objective is about `1e-2`.
fn entropic_portfolio(n: usize, m: usize, seed: f64) -> (QpProblem, Vec<ConeSpec>) {
    let (v, t, u) = (n, n + 1, n + 2);
    let mut c = vec![0.0; n + 2 + m];
    c[v] = 1.0;
    let mut g: Vec<Triplet> = (0..n).map(|j| Triplet::new(j, j, -1.0)).collect();
    g.push(Triplet::new(n, t, -0.05 * m as f64));
    let mut cones = vec![ConeSpec::Nonneg(n + 1)];
    for i in 0..m {
        g.push(Triplet::new(n, u + i, 1.0));
        let k = n + 1 + 3 * i;
        for j in 0..n {
            let wave = (seed + 12.9898 * i as f64 + 78.233 * j as f64).sin();
            g.push(Triplet::new(k, j, 0.001 + 0.015 * wave));
        }
        g.push(Triplet::new(k, v, 1.0));
        g.push(Triplet::new(k + 1, t, -1.0));
        g.push(Triplet::new(k + 2, u + i, -1.0));
        cones.push(ConeSpec::Exponential);
    }
    let prob = QpProblem {
        n: n + 2 + m,
        p_lower: vec![],
        c,
        a: (0..n).map(|j| Triplet::new(0, j, 1.0)).collect(),
        b: vec![1.0],
        g,
        h: vec![0.0; n + 1 + 3 * m],
        lb: vec![],
        ub: vec![],
    };
    (prob, cones)
}

fn solve(prob: &QpProblem, cones: &[ConeSpec], max_iter: usize) -> QpSolution {
    let opts = QpOptions {
        max_iter,
        ..QpOptions::default()
    };
    solve_socp_ipm(prob, cones, &opts, backend)
}

/// Two cases. As stated the objective is `1e-3`, and such a model is solved in
/// units in which it is near one. With 250 times the objective it is solved as
/// given, which is where the old gate was wrong by over ten times the bound.
#[test]
fn a_stopped_solve_is_optimal_only_with_an_accurate_objective() {
    for factor in [1.0, 250.0] {
        let mut demoted = 0;
        for seed in 0..3 {
            let (mut prob, cones) = entropic_portfolio(3, 20, seed as f64);
            prob.c.iter_mut().for_each(|c| *c *= factor);
            let full = solve(&prob, &cones, 200);
            assert_eq!(full.status, QpStatus::Optimal, "seed {seed}");
            for max_iter in 3..full.iters {
                let sol = solve(&prob, &cones, max_iter);
                let err = (sol.obj - full.obj).abs();
                // Three gap terms, each allowed `tol + 1e2·tol·|obj|`; twice
                // over because the oracle is only as good as the same bound.
                let bound = 6.0 * (1e-8 + 1e-6 * full.obj.abs());
                match sol.status {
                    QpStatus::Optimal => assert!(
                        err <= bound,
                        "factor {factor}, seed {seed}, {max_iter} iterations: \
                         optimal, off by {err:e} of {:e}",
                        full.obj
                    ),
                    QpStatus::OptimalInaccurate if err > bound => demoted += 1,
                    _ => {}
                }
            }
        }
        // The points this is about: close enough for the old gate, not for the
        // new.
        if factor > 1.0 {
            assert!(demoted > 0, "no stopped solve reached the band under test");
        }
    }
}
