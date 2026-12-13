//! gh#1344 — the residual columns of a stabilized subproblem
//! ([`QpOptions::stabilized_columns`]) are eliminated from every KKT before
//! it reaches the backend, and the §4.5 inertia ladder leaves their `1/σ`
//! diagonal alone.
//!
//! The elimination is exact, so a stabilized QP solved with the columns
//! declared must reach the same point, multipliers and working set as the
//! same QP solved without — on both the refactor and the Schur path, and on
//! a QP whose `H` block needs an inertia shift.

#![allow(clippy::unwrap_used)]
use pounce_common::types::{NLP_LOWER_BOUND_INF, NLP_UPPER_BOUND_INF};
use pounce_linalg::triplet::{GenTMatrix, GenTMatrixSpace, SymTMatrix, SymTMatrixSpace};
use pounce_qp::{
    BoundStatus, ConsStatus, HessianInertia, KktTriplet, LinearSolver, ParametricActiveSetSolver,
    QpOptions, QpProblem, QpSolution, QpSolver, QpStatus, QpWarmStart, WorkingSet,
};

/// A stabilized chain: `x_0 … x_K ≥ 0`, rows `x_k − x_{k+1} − r_k = 0`, the
/// lift `r` free with `1/σ` on the diagonal and `λ0` in the gradient. Once
/// the gradient pushes every `x` to its bound, each row and its two bounds
/// are the rank-2, 3-row block `[[1, −1], [1, 0], [0, 1]]` (LICQ fails) of
/// the issue.
struct Chain {
    n: usize,
    m: usize,
    h: SymTMatrix,
    a: GenTMatrix,
    g: Vec<f64>,
    bl: Vec<f64>,
    bu: Vec<f64>,
    xl: Vec<f64>,
    xu: Vec<f64>,
}

fn chain(k: usize, h_diag: f64, sigma: f64) -> Chain {
    let nx = k + 1;
    let m = k;
    let n = nx + m;
    let (mut ir, mut jc, mut hv) = (vec![], vec![], vec![]);
    for i in 0..nx {
        ir.push((i + 1) as i32);
        jc.push((i + 1) as i32);
        hv.push(h_diag);
        if i > 0 {
            // A coupling so an indefinite `h_diag` is not just diagonal.
            ir.push((i + 1) as i32);
            jc.push(i as i32);
            hv.push(0.1);
        }
    }
    for i in 0..m {
        ir.push((nx + i + 1) as i32);
        jc.push((nx + i + 1) as i32);
        hv.push(1.0 / sigma);
    }
    let mut h = SymTMatrix::new(SymTMatrixSpace::new(n as i32, ir, jc));
    h.set_values(&hv);
    let (mut ir, mut jc, mut av) = (vec![], vec![], vec![]);
    for r in 0..m {
        for (col, v) in [(r, 1.0), (r + 1, -1.0), (nx + r, -1.0)] {
            ir.push((r + 1) as i32);
            jc.push((col + 1) as i32);
            av.push(v);
        }
    }
    let mut a = GenTMatrix::new(GenTMatrixSpace::new(m as i32, n as i32, ir, jc));
    a.set_values(&av);
    let mut g: Vec<f64> = (0..nx).map(|i| 1.0 + 0.1 * i as f64).collect();
    // λ0: a stale multiplier estimate.
    g.extend((0..m).map(|i| 0.3 - 0.05 * i as f64));
    let mut xl = vec![0.0; nx];
    let mut xu = vec![5.0; nx];
    xl.resize(n, NLP_LOWER_BOUND_INF);
    xu.resize(n, NLP_UPPER_BOUND_INF);
    Chain {
        n,
        m,
        h,
        a,
        g,
        bl: vec![0.0; m],
        bu: vec![0.0; m],
        xl,
        xu,
    }
}

impl Chain {
    fn qp(&self, inertia: HessianInertia) -> QpProblem<'_> {
        QpProblem {
            n: self.n,
            m: self.m,
            h: &self.h,
            g: &self.g,
            a: &self.a,
            bl: &self.bl,
            bu: &self.bu,
            xl: &self.xl,
            xu: &self.xu,
            hessian_inertia: inertia,
        }
    }

    /// The degenerate working set: every row and every `x` bound active,
    /// and the feasible point `x = 0, r = 0` that satisfies it.
    fn warm(&self) -> QpWarmStart {
        let nx = self.n - self.m;
        let mut w = WorkingSet::cold(self.n, self.m);
        for b in w.bounds.iter_mut().take(nx) {
            *b = BoundStatus::AtLower;
        }
        for c in w.constraints.iter_mut() {
            *c = ConsStatus::Equality;
        }
        QpWarmStart {
            x: vec![0.0; self.n],
            lambda_g: self.g[nx..].to_vec(),
            lambda_x: vec![0.0; self.n],
            working: w,
        }
    }
}

fn solve(c: &Chain, inertia: HessianInertia, schur: bool, stabilized: bool) -> QpSolution {
    let opts = QpOptions {
        use_schur_updates: schur,
        max_iter: 500,
        stabilized_columns: stabilized.then_some((c.n - c.m, c.n)),
        ..QpOptions::default()
    };
    let mut s = ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()));
    s.solve(&c.qp(inertia), Some(&c.warm()), &opts).unwrap()
}

fn max_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(0.0, |m, (x, y)| m.max((x - y).abs()))
}

fn assert_same(lifted: &QpSolution, condensed: &QpSolution) {
    assert_eq!(lifted.status, QpStatus::Optimal);
    assert_eq!(condensed.status, QpStatus::Optimal);
    assert!(max_diff(&lifted.x, &condensed.x) < 1e-9, "x");
    assert!(
        max_diff(&lifted.lambda_g, &condensed.lambda_g) < 1e-9,
        "λ_g"
    );
    assert!(
        max_diff(&lifted.lambda_x, &condensed.lambda_x) < 1e-9,
        "λ_x"
    );
    assert!((lifted.obj - condensed.obj).abs() < 1e-9, "objective");
    assert_eq!(lifted.working.bounds, condensed.working.bounds);
    assert_eq!(lifted.working.constraints, condensed.working.constraints);
}

#[test]
fn condensed_solve_matches_the_lifted_one_on_both_paths() {
    let c = chain(8, 1e-2, 1e-2);
    for schur in [false, true] {
        let lifted = solve(&c, HessianInertia::Psd, schur, false);
        let condensed = solve(&c, HessianInertia::Psd, schur, true);
        assert_same(&lifted, &condensed);
        // The stabilized point: `r = σ(λ − λ0)` on every row.
        let nx = c.n - c.m;
        for i in 0..c.m {
            let r = condensed.x[nx + i];
            let want = 1e-2 * (condensed.lambda_g[i] - c.g[nx + i]);
            assert!((r - want).abs() < 1e-9, "r_{i} = {r}, σ(λ − λ0) = {want}");
        }
    }
}

/// An indefinite `x` block needs the inertia ladder: started with only the
/// rows active, `H_xx = −0.5 I + …` is not PD on their null space. With the
/// columns declared the ladder shifts `H_xx` only, and the QP still reaches a
/// KKT point of the unshifted problem with the stabilization intact.
#[test]
fn an_inertia_shift_leaves_the_regularization_alone() {
    let c = chain(6, -0.5, 1e-2);
    let nx = c.n - c.m;
    let mut warm = c.warm();
    for b in warm.working.bounds.iter_mut() {
        *b = BoundStatus::Inactive;
    }
    for schur in [false, true] {
        let opts = QpOptions {
            use_schur_updates: schur,
            max_iter: 500,
            stabilized_columns: Some((nx, c.n)),
            ..QpOptions::default()
        };
        let mut s =
            ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()));
        let sol = s
            .solve(&c.qp(HessianInertia::Indefinite), Some(&warm), &opts)
            .unwrap();
        assert_eq!(sol.status, QpStatus::Optimal);
        // Along `x = 1` (where `Jx = 0`) the reduced curvature is
        // `−0.5·7 + 0.2·6 < 0`: the unshifted factor fails and a rung follows.
        assert!(s.linsol_time_split().n_factor > 1);
        for i in 0..c.m {
            let want = 1e-2 * (sol.lambda_g[i] - c.g[nx + i]);
            assert!((sol.x[nx + i] - want).abs() < 1e-9, "r_{i}");
        }
        // Stationarity of the unshifted QP: H x + g + Aᵀλ_g − λ_x = 0, with
        // `lambda_x` packed signed (`z_l − z_u`).
        let hx = pounce_qp::h_times_x(&c.h, &sol.x);
        let mut r: Vec<f64> = (0..c.n).map(|j| hx[j] + c.g[j] - sol.lambda_x[j]).collect();
        let (ir, jc, av) = (c.a.irows(), c.a.jcols(), c.a.values());
        for k in 0..av.len() {
            r[(jc[k] - 1) as usize] += av[k] * sol.lambda_g[(ir[k] - 1) as usize];
        }
        let worst = r.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        assert!(
            worst < 1e-8,
            "stationarity residual {worst:e} (schur={schur})"
        );
    }
}

#[test]
fn the_shift_skips_the_declared_columns() {
    let mut k = KktTriplet {
        dim: 4,
        irn: vec![1, 2, 3, 4],
        jcn: vec![1, 2, 3, 4],
        vals: vec![1.0, 2.0, 100.0, 0.0],
    };
    k.add_h_diagonal_shift_except(3, 1e6, Some((2, 3)));
    assert_eq!(k.vals, vec![1.0 + 1e6, 2.0 + 1e6, 100.0, 0.0]);
}

/// The wrapper itself: a lifted KKT `[H 0 Jᵀ; 0 I/σ −I; J −I 0]` solved
/// condensed and uncondensed, then back-solved against the cached factor.
#[test]
fn linear_solver_condensation_is_exact() {
    let c = chain(5, 2.0, 0.1);
    let qp = c.qp(HessianInertia::Psd);
    let active: Vec<usize> = (0..c.m).collect();
    // Two of the x bounds, so `E_W` rows are in the matrix too.
    let kkt = pounce_qp::assemble_active_set_kkt(&qp, &active, &[0, 3]);
    let rhs: Vec<f64> = (0..kkt.dim).map(|i| (i as f64 * 0.37).sin()).collect();
    let backend = || Box::new(pounce_feral::FeralSolverInterface::new());

    let mut plain = LinearSolver::new(backend());
    let mut x_plain = rhs.clone();
    let neg = (c.m + 2) as i32;
    plain
        .factorize_and_solve(&kkt, &mut x_plain, Some(neg))
        .unwrap();

    let mut cond = LinearSolver::new(backend());
    cond.set_stabilized_columns(Some((c.n - c.m, c.n)));
    let mut x_cond = rhs.clone();
    cond.factorize_and_solve(&kkt, &mut x_cond, Some(neg))
        .unwrap();
    assert_eq!(plain.condensed_columns(), 0);
    assert_eq!(cond.condensed_columns(), c.m);
    assert!(max_diff(&x_plain, &x_cond) < 1e-10);
    // Same negative-eigenvalue count on a factor `c.m` rows smaller.
    assert_eq!(plain.number_of_neg_evals(), cond.number_of_neg_evals());

    let rhs2: Vec<f64> = (0..kkt.dim).map(|i| (i as f64 * 1.3).cos()).collect();
    let (mut y_plain, mut y_cond) = (rhs2.clone(), rhs2);
    plain.resolve(&mut y_plain).unwrap();
    cond.resolve(&mut y_cond).unwrap();
    assert!(max_diff(&y_plain, &y_cond) < 1e-10);
}
