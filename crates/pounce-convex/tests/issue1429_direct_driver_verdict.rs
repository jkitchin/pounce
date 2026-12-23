//! gh#1429: the direct driver (`use_hsde = false`) returned the solution of a
//! QP with an ill-conditioned Hessian under a status other than `Optimal`, in
//! three ways.
//!
//! * Equilibrated, at any `tol` from `1e-2` to `1e-6`: the scaled solve
//!   stopped a step early, the gate on the caller's units refused the point,
//!   and the solve ended `NumericalFailure` after one iteration. A tighter
//!   `tol` certified the same model.
//! * Not equilibrated, at `1e-8`: the dual residual cancels `1e9`-sized terms,
//!   so its round-off floor is above `tol`, while the relative stopping test
//!   looked only at `c`, `b`, `h` and `s`, all `O(1)`. It ran to `max_iter`.
//! * Equilibrated, `cond(P) = 1e12`, at any `tol`: scaling brings the smallest
//!   eigenvalue below the static regularization, so the solve crawled along it
//!   and was refused about `3e-3` from the answer.
//!
//! The unit tests beside `scale_relative_stop` in `ipm.rs` cover what the
//! second fix must not excuse.

use pounce_convex::{QpOptions, QpProblem, QpSolution, QpStatus, Triplet, solve_qp_ipm};
use pounce_feral::FeralSolverInterface;
use pounce_linsol::SparseSymLinearSolverInterface;

const LOOSE_TO_TIGHT: [f64; 7] = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8];

const X_STAR: [f64; 6] = [
    0.4454713731474005,
    -0.21850575902151007,
    0.07161334374561197,
    -0.03340437446882287,
    -0.10148872839170685,
    0.08977384726971493,
];

fn backend() -> Box<dyn SparseSymLinearSolverInterface> {
    Box::new(FeralSolverInterface::new())
}

/// The issue's model: 6 variables, 2 equalities, `cond(P) = 1e10`.
fn model() -> QpProblem {
    let p: [&[f64]; 6] = [
        &[18081272.955092374],
        &[-66310941.991669886, 325294911.99443287],
        &[-167816483.89903775, 669471246.3130968, 1594822674.5534544],
        &[
            78615306.97307968,
            -308225681.8350164,
            -742912609.036637,
            346681070.9670671,
        ],
        &[
            -193119492.34359866,
            760661513.2193155,
            1827555357.8918772,
            -852476703.83718,
            2096426961.942337,
        ],
        &[
            -306319387.4204259,
            1331989759.2603257,
            2979597319.7287703,
            -1382402746.442152,
            3404644447.5896287,
            5719703208.587615,
        ],
    ];
    let a = [
        [
            0.9621555437726979,
            -1.649206803175677,
            -0.7133713481582212,
            0.28996866572309277,
            -1.6823936753767161,
            1.4718807814018096,
        ],
        [
            -1.017348199619935,
            -1.4978022370187938,
            -0.7614302141268862,
            -0.7640095664566192,
            -0.026283924899902982,
            -0.15793461410276913,
        ],
    ];
    let dense = |rows: &[&[f64]]| -> Vec<Triplet> {
        rows.iter()
            .enumerate()
            .flat_map(|(i, r)| {
                r.iter()
                    .enumerate()
                    .map(move |(j, &v)| Triplet::new(i, j, v))
            })
            .collect()
    };
    QpProblem {
        n: 6,
        p_lower: dense(&p),
        c: vec![
            1.0554538371570383,
            1.085198198172033,
            1.1913930981684038,
            1.4954686333505183,
            0.7610350163668245,
            -0.6044836257551762,
        ],
        a: dense(&[&a[0], &a[1]]),
        b: vec![1.0310812013462103, -0.16643926260653358],
        g: vec![],
        h: vec![],
        lb: vec![],
        ub: vec![],
    }
}

/// The same model with a cone in play: `x0 <= 0.4` cuts the optimum off (it is
/// active), `x1 <= 1` never binds.
fn model_with_inequalities() -> QpProblem {
    QpProblem {
        g: vec![Triplet::new(0, 0, 1.0), Triplet::new(1, 1, 1.0)],
        h: vec![0.4, 1.0],
        ..model()
    }
}

fn direct(p: &QpProblem, tol: f64, equilibrate: bool, max_iter: usize) -> QpSolution {
    let opts = QpOptions {
        tol,
        use_hsde: false,
        equilibrate,
        max_iter,
        ..QpOptions::default()
    };
    solve_qp_ipm(p, &opts, backend)
}

fn dx(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .fold(0.0, |m, (x, y)| f64::max(m, (x - y).abs()))
}

#[test]
fn every_tolerance_certifies_the_model() {
    for equilibrate in [true, false] {
        for tol in LOOSE_TO_TIGHT {
            let sol = direct(&model(), tol, equilibrate, 200);
            let at = format!("equilibrate={equilibrate} tol={tol:e}");
            assert_eq!(sol.status, QpStatus::Optimal, "{at}");
            assert!(sol.iters < 20, "{at}: {} iterations", sol.iters);
            let err = dx(&sol.x, &X_STAR);
            assert!(err < 1e-5, "{at}: x is {err:e} from x*");
        }
    }
}

#[test]
fn every_tolerance_certifies_the_model_with_inequalities() {
    let p = model_with_inequalities();
    let reference = solve_qp_ipm(&p, &QpOptions::default(), backend);
    assert_eq!(reference.status, QpStatus::Optimal);
    assert!((reference.x[0] - 0.4).abs() < 1e-6, "x0 <= 0.4 is active");
    for equilibrate in [true, false] {
        for tol in LOOSE_TO_TIGHT {
            let sol = direct(&p, tol, equilibrate, 200);
            let at = format!("equilibrate={equilibrate} tol={tol:e}");
            assert_eq!(sol.status, QpStatus::Optimal, "{at}");
            assert!(sol.iters < 60, "{at}: {} iterations", sol.iters);
            let err = dx(&sol.x, &reference.x);
            assert!(err < 10.0 * tol.max(1e-6), "{at}: x is {err:e} off");
        }
    }
}

/// The extra steps come out of the caller's `max_iter`, and with none left the
/// refused point keeps its refusal.
#[test]
fn the_retry_stays_inside_the_iteration_limit() {
    let sol = direct(&model(), 1e-4, true, 1);
    assert_ne!(sol.status, QpStatus::Optimal);
    assert!(sol.iters <= 1, "{} iterations", sol.iters);
}

/// Unconstrained, `P = H·diag(1 .. 1e12)·H` with `H` a Householder reflection,
/// so `x* = −H·diag⁻¹·H·c` is known without a solver.
fn unconstrained_cond_1e12() -> (QpProblem, Vec<f64>) {
    let n = 6;
    let v = [0.3, -0.5, 0.7, 0.2, -0.4, 0.6];
    let vv: f64 = v.iter().map(|t| t * t).sum();
    let h = |i: usize, j: usize| f64::from(u8::from(i == j)) - 2.0 * v[i] * v[j] / vv;
    let lam: Vec<f64> = (0..n)
        .map(|k| 10f64.powf(12.0 * k as f64 / (n - 1) as f64))
        .collect();
    let c = vec![1.1, -0.7, 0.4, 1.5, 0.8, -0.6];
    let mut p_lower = Vec::new();
    for i in 0..n {
        for j in 0..=i {
            let p = (0..n).map(|k| h(i, k) * lam[k] * h(k, j)).sum();
            p_lower.push(Triplet::new(i, j, p));
        }
    }
    let hc: Vec<f64> = (0..n)
        .map(|k| (0..n).map(|j| h(k, j) * c[j]).sum::<f64>() / lam[k])
        .collect();
    let x = (0..n)
        .map(|i| -(0..n).map(|k| h(i, k) * hc[k]).sum::<f64>())
        .collect();
    let prob = QpProblem {
        n,
        p_lower,
        c,
        a: vec![],
        b: vec![],
        g: vec![],
        h: vec![],
        lb: vec![],
        ub: vec![],
    };
    (prob, x)
}

#[test]
fn an_eigenvalue_below_the_regularization_is_still_solved() {
    let (p, x_star) = unconstrained_cond_1e12();
    for equilibrate in [true, false] {
        for tol in LOOSE_TO_TIGHT {
            let sol = direct(&p, tol, equilibrate, 200);
            let at = format!("equilibrate={equilibrate} tol={tol:e}");
            assert_eq!(sol.status, QpStatus::Optimal, "{at}");
            let err = dx(&sol.x, &x_star);
            assert!(err < 1e-4, "{at}: x is {err:e} from x*");
        }
    }
}

/// A variable in no term of the model leaves a zero row in the KKT matrix, so
/// the retry without regularization cannot factor it. The one with it answers.
#[test]
fn a_model_that_needs_the_regularization_still_gets_the_tight_retry() {
    let mut p = model();
    p.n = 7;
    p.c.push(0.0);
    for tol in [1e-2, 1e-4, 1e-6] {
        let sol = direct(&p, tol, true, 200);
        assert_eq!(sol.status, QpStatus::Optimal, "tol={tol:e}");
        let err = dx(&sol.x[..6], &X_STAR);
        assert!(err < 1e-5, "tol={tol:e}: x is {err:e} from x*");
    }
}
