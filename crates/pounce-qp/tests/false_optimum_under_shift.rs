//! An inertia shift `δ` makes the active-set step about `gradient / δ`, so a
//! large one leaves a step that passes for zero at a point that is no optimum.
//! Dependent active rows drive `δ` up to 1e10, and the solver reported
//! `Optimal` there: on 2% of small random feasible QPs, by up to the whole
//! gradient, on the refactor and the Schur path alike.
//!
//! Every `Optimal` here is checked against the KKT conditions from the
//! problem data, not against anything the solver reports about itself.

use pounce_common::types::{Index, Number};
use pounce_linalg::triplet::{GenTMatrix, GenTMatrixSpace, SymTMatrix, SymTMatrixSpace};
use pounce_qp::{
    BoundStatus, ConsStatus, HessianInertia, ParametricActiveSetSolver, QpOptions, QpProblem,
    QpSolution, QpSolver, QpStatus, QpWarmStart, WorkingSet,
};

const FREE: Number = 1e20;

/// `min ½xᵀdiag(h)x + gᵀx`, `bl ≤ a x ≤ bu`, `xl ≤ x ≤ xu`.
struct Case {
    h: Vec<Number>,
    g: Vec<Number>,
    a: Vec<Vec<Number>>,
    bl: Vec<Number>,
    bu: Vec<Number>,
    xl: Vec<Number>,
    xu: Vec<Number>,
}

impl Case {
    /// Solve, warm from the feasible point `x0` with every row active at its
    /// upper side if given.
    fn solve(&self, x0: Option<&[Number]>, schur: bool) -> QpSolution {
        let (n, m) = (self.g.len(), self.bl.len());
        let (mut ir, mut jc, mut v) = (vec![], vec![], vec![]);
        for (i, row) in self.a.iter().enumerate() {
            for (j, &a) in row.iter().enumerate().filter(|(_, a)| **a != 0.0) {
                ir.push((i + 1) as Index);
                jc.push((j + 1) as Index);
                v.push(a);
            }
        }
        let mut a = GenTMatrix::new(GenTMatrixSpace::new(m as Index, n as Index, ir, jc));
        a.set_values(&v);
        let d: Vec<Index> = (1..=n as Index).collect();
        let mut h = SymTMatrix::new(SymTMatrixSpace::new(n as Index, d.clone(), d));
        h.set_values(&self.h);
        let qp = QpProblem {
            n,
            m,
            h: &h,
            g: &self.g,
            a: &a,
            bl: &self.bl,
            bu: &self.bu,
            xl: &self.xl,
            xu: &self.xu,
            hessian_inertia: if self.h.iter().any(|&h| h < 0.0) {
                HessianInertia::Indefinite
            } else {
                HessianInertia::Psd
            },
        };
        let ws = x0.map(|x| QpWarmStart {
            x: x.to_vec(),
            lambda_g: vec![0.0; m],
            lambda_x: vec![0.0; n],
            working: WorkingSet {
                bounds: vec![BoundStatus::Inactive; n],
                constraints: (0..m)
                    .map(|i| {
                        if self.bl[i] == self.bu[i] {
                            ConsStatus::Equality
                        } else {
                            ConsStatus::AtUpper
                        }
                    })
                    .collect(),
            },
        });
        let opts = QpOptions {
            max_iter: 1000,
            use_schur_updates: schur,
            ..QpOptions::sqp_subproblem()
        };
        ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()))
            .solve(&qp, ws.as_ref(), &opts)
            .unwrap()
    }

    /// The largest violation of the KKT conditions at `sol`.
    fn kkt_error(&self, sol: &QpSolution) -> Number {
        let (x, lam, z) = (&sol.x, &sol.lambda_g, &sol.lambda_x);
        let mut err: Number = 0.0;
        // A multiplier's sign says which side it holds, and that side must be
        // met. Not `mult * gap`: on dependent rows a multiplier can be 1e6,
        // and the product then reads a point right to 1e-10 as wrong.
        let mut side = |v: Number, mult: Number, lo: Number, up: Number| {
            err = err.max(lo - v).max(v - up);
            if lo != up {
                let gap = if mult > 0.0 { up - v } else { v - lo };
                err = err.max(gap.min(mult.abs()));
            }
        };
        for (i, row) in self.a.iter().enumerate() {
            let ax = row.iter().zip(x).map(|(a, x)| a * x).sum();
            side(ax, lam[i], self.bl[i], self.bu[i]);
        }
        for j in 0..x.len() {
            side(x[j], -z[j], self.xl[j], self.xu[j]);
        }
        for j in 0..x.len() {
            let at: Number = self.a.iter().zip(lam).map(|(row, l)| row[j] * l).sum();
            err = err.max((self.h[j] * x[j] + self.g[j] + at - z[j]).abs());
        }
        err
    }
}

/// `x₁` appears in no row, so its optimum is its bound. The two rows both
/// hold `x₀` at zero, and the solver stopped at `x₁ = 0`.
#[test]
fn parallel_active_rows_do_not_stop_the_other_variable() {
    let case = Case {
        h: vec![1.0, 1.0],
        g: vec![0.0, -3.0],
        a: vec![vec![-1.0, 0.0], vec![0.1, 0.0]],
        bl: vec![-0.5, -0.5],
        bu: vec![0.0, 0.0],
        xl: vec![-1.0, -1.0],
        xu: vec![1.0, 1.0],
    };
    for schur in [false, true] {
        let sol = case.solve(None, schur);
        assert_eq!(sol.status, QpStatus::Optimal, "schur={schur}");
        assert!((sol.x[1] - 1.0).abs() < 1e-9, "schur={schur}: {:?}", sol.x);
        assert!(case.kkt_error(&sol) < 1e-7, "schur={schur}: {sol:?}");
    }
}

/// The dependent row is pruned, and on this indefinite QP the shift that is
/// left is still large: the step is short, but no row is to blame, and it has
/// to be taken. On the Schur path the shift then belongs to a working set the
/// next bound has changed, and the leftover step is round-off on that bound:
/// taken for a direction, it made this bounded QP `Unbounded`.
#[test]
fn a_short_step_on_independent_rows_is_taken() {
    let case = Case {
        h: vec![-1.0, 1.0, -1.0, 0.0],
        g: vec![-2.0, 1.0, 2.0, 1.0],
        a: vec![
            vec![0.0, -1.0, -7.0, 0.0],
            vec![0.0, 3.0, 0.0, -0.3],
            vec![0.0, 0.0, -0.3, 0.0],
            vec![0.0, 0.1, 0.0, 1.0],
        ],
        bl: vec![-1.75, -0.425, -0.075, -0.25],
        bu: vec![-1.75, 0.075, -0.075, -0.25],
        xl: vec![-1.0; 4],
        xu: vec![1.0; 4],
    };
    for schur in [false, true] {
        let sol = case.solve(Some(&[0.25, 0.0, 0.25, -0.25]), schur);
        assert_eq!(sol.status, QpStatus::Optimal, "schur={schur}");
        assert!((sol.x[0] - 1.0).abs() < 1e-9, "schur={schur}: {:?}", sol.x);
        assert!(case.kkt_error(&sol) < 1e-7, "schur={schur}: {sol:?}");
    }
}

/// Small feasible QPs whose rows are often dependent: strictly convex, flat,
/// linear and indefinite objectives, with and without bounds, cold and warm.
/// `Optimal` must mean a KKT point. Each has an optimum, so nothing may be
/// called `Infeasible` or `Unbounded`, and nearly all must be solved.
#[test]
fn optimal_is_a_kkt_point_on_random_dependent_rows() {
    const COEFS: [Number; 9] = [0.0, 0.0, 1.0, -1.0, 2.0, -0.3, 0.1, 3.0, -7.0];
    const CASES: usize = 3000;
    let mut state = 777u64;
    let mut next = |k: usize| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 33) % k as u64) as usize
    };
    let mut unsolved = 0;
    for k in 0..CASES {
        let (n, m) = (2 + next(6), 1 + next(5));
        let mut a = vec![vec![0.0; n]; m];
        for row in &mut a {
            for _ in 0..2 + next(3) {
                row[next(n)] = COEFS[next(9)];
            }
        }
        let x0: Vec<Number> = (0..n).map(|_| next(5) as Number * 0.25 - 0.5).collect();
        let bu: Vec<Number> = a
            .iter()
            .map(|row| row.iter().zip(&x0).map(|(a, x)| a * x).sum())
            .collect();
        let curvatures: &[Number] = match k % 4 {
            0 => &[1.0],
            1 => &[0.0, 1.0, 100.0],
            2 => &[0.0],
            _ => &[-1.0, 0.0, 1.0],
        };
        // Only the strictly convex ones can go without a box.
        let boxed: Vec<bool> = (0..n).map(|_| k % 4 != 0 || next(3) == 0).collect();
        let edge = |b: &bool| if *b { 1.0 } else { FREE };
        let case = Case {
            h: (0..n).map(|_| curvatures[next(curvatures.len())]).collect(),
            g: (0..n).map(|_| next(9) as Number - 4.0).collect(),
            bl: bu
                .iter()
                .map(|b| {
                    if k % 7 == 0 || next(4) > 0 {
                        *b
                    } else {
                        b - 0.5
                    }
                })
                .collect(),
            bu,
            a,
            xl: boxed.iter().map(|b| -edge(b)).collect(),
            xu: boxed.iter().map(edge).collect(),
        };
        let x0 = (k % 3 == 0).then_some(&x0[..]);
        for schur in [false, true] {
            let sol = case.solve(x0, schur);
            match sol.status {
                QpStatus::Optimal => {
                    let err = case.kkt_error(&sol);
                    assert!(err < 1e-6, "case {k}, schur={schur}: KKT error {err:e}");
                }
                QpStatus::MaxIter => unsolved += 1,
                other => panic!("case {k}, schur={schur}: {other:?}"),
            }
        }
    }
    assert!(unsolved <= CASES / 100, "{unsolved} QPs unsolved");
}
