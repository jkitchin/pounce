//! An inertia shift `δ` makes the active-set step about `gradient / δ`, so a
//! large one leaves a step that passes for zero at a point that is no optimum.
//! Dependent active rows drive `δ` up to 1e10, and the solver reported
//! `Optimal` there: on 2% of small random feasible QPs, by up to the whole
//! gradient, on the refactor and the Schur path alike.
//!
//! The same dependent rows made it cycle until `max_iter`, fail with "inertia
//! control exhausted 12 shifts", or call a feasible QP `Infeasible`: on 1 in
//! 1000 of these QPs, and 1 in 100 with rows that combine others.
//!
//! Every `Optimal` here is checked against the KKT conditions from the
//! problem data, not against anything the solver reports about itself.

use std::cell::Cell;
use std::rc::Rc;

use pounce_common::types::{Index, Number};
use pounce_feral::FeralSolverInterface;
use pounce_linalg::triplet::{GenTMatrix, GenTMatrixSpace, SymTMatrix, SymTMatrixSpace};
use pounce_linsol::{EMatrixFormat, ESymSolverStatus, SparseSymLinearSolverInterface};
use pounce_qp::{
    BoundStatus, ConsStatus, HessianInertia, ParametricActiveSetSolver, QpError, QpOptions,
    QpProblem, QpSolution, QpSolver, QpStatus, QpWarmStart, WorkingSet,
};

const FREE: Number = 1e20;

/// `min ½xᵀHx + gᵀx`, `bl ≤ a x ≤ bu`, `xl ≤ x ≤ xu`.
struct Case {
    /// The diagonal of `H`.
    h: Vec<Number>,
    /// Its entries `(i, j, H_ij)`, `i > j`.
    off: Vec<(usize, usize, Number)>,
    g: Vec<Number>,
    a: Vec<Vec<Number>>,
    bl: Vec<Number>,
    bu: Vec<Number>,
    xl: Vec<Number>,
    xu: Vec<Number>,
}

impl Case {
    fn solve(&self, x0: Option<&[Number]>, schur: bool) -> QpSolution {
        self.solve_with(1.0, x0, schur, None)
    }

    /// The tolerance the SQP passes for this QP with its objective times
    /// `scale`: it grows with the objective, up to 1e-3.
    fn tol(&self, scale: Number) -> Number {
        if scale == 1.0 {
            return 1e-9;
        }
        let off = self.off.iter().map(|e| &e.2);
        let entries = self.g.iter().chain(&self.h).chain(off);
        1e-9 * (scale * entries.fold(0.0_f64, |m, v| m.max(v.abs()))).clamp(1.0, 1e6)
    }

    /// The KKT error a solve to [`Self::tol`] may leave: the step tolerance
    /// times the curvature it is taken in.
    fn allowed(&self, scale: Number) -> Number {
        let off = self.off.iter().map(|e| &e.2);
        let h = self
            .h
            .iter()
            .chain(off)
            .fold(0.0_f64, |m, v| m.max(v.abs()));
        (2.0 * self.tol(scale) * (1.0 + h)).max(1e-6)
    }

    /// Solve with the objective times `scale`, warm from the feasible point
    /// `x0` with every row active if given. The multipliers are scaled back.
    /// With `max_stall_iters`, however large, on the path asked for alone.
    fn solve_with(
        &self,
        scale: Number,
        x0: Option<&[Number]>,
        schur: bool,
        max_stall_iters: Option<u32>,
    ) -> QpSolution {
        let backend = Box::new(FeralSolverInterface::new());
        self.solve_on(backend, scale, x0, schur, max_stall_iters)
            .unwrap()
    }

    fn solve_on(
        &self,
        backend: Box<dyn SparseSymLinearSolverInterface>,
        scale: Number,
        x0: Option<&[Number]>,
        schur: bool,
        max_stall_iters: Option<u32>,
    ) -> Result<QpSolution, QpError> {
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
        let diagonal = self.h.iter().enumerate().map(|(i, &v)| (i, i, v));
        let entries: Vec<_> = diagonal.chain(self.off.iter().copied()).collect();
        let index = |i: usize| (i + 1) as Index;
        let mut h = SymTMatrix::new(SymTMatrixSpace::new(
            n as Index,
            entries.iter().map(|e| index(e.0)).collect(),
            entries.iter().map(|e| index(e.1)).collect(),
        ));
        h.set_values(&entries.iter().map(|e| scale * e.2).collect::<Vec<_>>());
        let g: Vec<Number> = self.g.iter().map(|g| scale * g).collect();
        let qp = QpProblem {
            n,
            m,
            h: &h,
            g: &g,
            a: &a,
            bl: &self.bl,
            bu: &self.bu,
            xl: &self.xl,
            xu: &self.xu,
            hessian_inertia: if self.is_psd() {
                HessianInertia::Psd
            } else {
                HessianInertia::Indefinite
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
                        let ax: Number = self.a[i].iter().zip(x).map(|(a, x)| a * x).sum();
                        if self.bl[i] == self.bu[i] {
                            ConsStatus::Equality
                        } else if (ax - self.bu[i]).abs() <= 1e-9 * (1.0 + ax.abs()) {
                            ConsStatus::AtUpper
                        } else {
                            ConsStatus::AtLower
                        }
                    })
                    .collect(),
            },
        });
        let opts = QpOptions {
            max_iter: 1000,
            feas_tol: self.tol(scale),
            opt_tol: self.tol(scale),
            use_schur_updates: schur,
            max_stall_iters,
            ..QpOptions::sqp_subproblem()
        };
        let mut sol = ParametricActiveSetSolver::new(backend).solve(&qp, ws.as_ref(), &opts)?;
        for v in sol.lambda_g.iter_mut().chain(&mut sol.lambda_x) {
            *v /= scale;
        }
        Ok(sol)
    }

    /// Whether symmetric elimination, largest pivot first, meets no negative one.
    fn is_psd(&self) -> bool {
        let n = self.h.len();
        let mut q = vec![vec![0.0; n]; n];
        for (i, &v) in self.h.iter().enumerate() {
            q[i][i] = v;
        }
        for &(i, j, v) in &self.off {
            q[i][j] = v;
            q[j][i] = v;
        }
        let mut left: Vec<usize> = (0..n).collect();
        while let Some(&p) = left.iter().max_by(|&&a, &&b| q[a][a].total_cmp(&q[b][b])) {
            if q[p][p] <= 1e-10 {
                return left
                    .iter()
                    .all(|&i| left.iter().all(|&j| q[i][j].abs() <= 1e-10));
            }
            left.retain(|&i| i != p);
            for &i in &left {
                for &j in &left {
                    q[i][j] -= q[i][p] * q[p][j] / q[p][p];
                }
            }
        }
        true
    }

    /// The largest violation of the KKT conditions at `sol`, over the size of
    /// the largest row coefficient.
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
            let hx = self.off.iter().fold(self.h[j] * x[j], |hx, &(r, c, v)| {
                hx + if r == j {
                    v * x[c]
                } else if c == j {
                    v * x[r]
                } else {
                    0.0
                }
            });
            err = err.max((hx + self.g[j] + at - z[j]).abs());
        }
        let largest = self.a.iter().flatten().fold(1.0_f64, |m, a| m.max(a.abs()));
        err / largest
    }
}

/// `rows` as `(bl, a, bu)`.
fn qp(
    h: &[Number],
    off: &[(usize, usize, Number)],
    g: &[Number],
    rows: &[(Number, &[Number], Number)],
    xl: &[Number],
    xu: &[Number],
) -> Case {
    Case {
        h: h.to_vec(),
        off: off.to_vec(),
        g: g.to_vec(),
        a: rows.iter().map(|r| r.1.to_vec()).collect(),
        bl: rows.iter().map(|r| r.0).collect(),
        bu: rows.iter().map(|r| r.2).collect(),
        xl: xl.to_vec(),
        xu: xu.to_vec(),
    }
}

/// `x₁` appears in no row, so its optimum is its bound. The two rows both
/// hold `x₀` at zero, and the solver stopped at `x₁ = 0`.
#[test]
fn parallel_active_rows_do_not_stop_the_other_variable() {
    let case = Case {
        h: vec![1.0, 1.0],
        off: vec![],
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
        off: vec![],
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

/// An LP on a strip of the five-point stencil, `width` across, with each row
/// written on the variables one step further along. The gradient is a positive
/// combination of the rows, so the optimum is at zero, where all are active.
///
/// Eliminated in order, every pivot is one, and yet the smallest singular
/// values fall with each step along the strip: the rows are dependent to
/// round-off, and only in a combination of all of them.
fn shifted_stencil(width: usize, length: usize, seed: u64) -> Case {
    let n = width * length;
    let mut a = vec![vec![0.0; n]; n];
    for (i, row) in a.iter_mut().enumerate() {
        let across = i % width;
        let entries = [
            (true, i, -1.0),
            (across > 0, i + width - 1, -1.0),
            (true, i + width, 4.0),
            (across + 1 < width, i + width + 1, -1.0),
            (true, i + 2 * width, -1.0),
        ];
        for (_, j, v) in entries.into_iter().filter(|e| e.0 && e.1 < n) {
            row[j] = v;
        }
    }
    let mut next = generator(seed);
    let mut g = vec![0.0; n];
    for row in &a {
        let y = (1 + next(3)) as Number;
        for (g, a) in g.iter_mut().zip(row) {
            *g += y * a;
        }
    }
    Case {
        h: vec![0.0; n],
        off: vec![],
        g,
        a,
        bl: vec![0.0; n],
        bu: vec![FREE; n],
        xl: vec![-1.0; n],
        xu: vec![10.0; n],
    }
}

/// No inertia shift helps a KKT matrix whose rows are dependent, and three of
/// these ended in an error on both paths, as Maros-Meszaros MOSARQP2 did: the
/// probe for dependent rows goes by the pivots of an elimination.
#[test]
fn a_dependency_no_pivot_shows_is_found() {
    for (width, length) in [(3, 24), (3, 30), (4, 30)] {
        for seed in [1, 2, 3] {
            let case = shifted_stencil(width, length, seed);
            for schur in [false, true] {
                let name = format!("{width} x {length}, seed {seed}, schur={schur}");
                let sol = case.solve(Some(&vec![0.0; width * length]), schur);
                assert_eq!(sol.status, QpStatus::Optimal, "{name}");
                assert!(sol.obj.abs() < 1e-6, "{name}: {}", sol.obj);
                let err = case.kkt_error(&sol);
                assert!(err < 1e-6, "{name}: KKT error {err:e}");
            }
        }
    }
}

/// `(name, objective scale, warm start, QP)`.
type Named = (&'static str, Number, Option<&'static [Number]>, Case);

/// One QP for each rule the step loops go by, which without that rule ends in
/// `MaxIter`, an error or a wrong verdict. Shrunk from random ones. On each
/// path alone: the other one would solve most of them.
#[test]
fn each_rule_of_the_step_loops_decides_its_qp() {
    #[rustfmt::skip]
    let cases: Vec<Named> = vec![
("a shifted step the model is flat along is round-off", 1.0, Some(&[0.0, 0.0]), qp(&[0.0, 0.0], &[], &[-3.0, 1.0], &[(-0.5, &[3.0, -1.0], 0.0)], &[-FREE, -FREE], &[FREE, FREE])),
("and flat but for 1e-12 is flat", 1.0, None, qp(&[0.0, 0.0], &[], &[-3.00000000000261, -2.00000000000022], &[(-2.5, &[3.0, 2.0], -2.5)], &[-1.0, -1.0], &[1.0, 1.0])),
("at a vertex, what is left of a step is round-off", 1.0, None, qp(&[1.0, 1.0, 0.1], &[], &[2.0, 0.0, 0.0], &[(0.85, &[0.0, 0.0, 1.0], 0.85), (-FREE, &[0.0, 0.0, 0.03436189049725], 0.029207606922662496), (-FREE, &[-1.0, 0.0, 0.0], 0.0), (0.0, &[0.0, 3.0, 0.0], 0.0), (-FREE, &[0.0, 0.0, -6600.0], -5610.0)], &[-FREE, -FREE, -FREE], &[FREE, FREE, FREE])),
("unless it moves along the vertex's rows, which are then dependent", 1.0, Some(&[0.0, 0.0, 0.0, 0.0]), qp(&[0.0, -0.21420790627599998, 0.0, 0.0], &[(3, 1, -0.4)], &[0.0, 3.0, 0.0, 0.0], &[(0.0, &[0.00916781, 0.00411848, 0.001, 0.0], FREE), (-FREE, &[1.0990728172590003, 0.4937394444719999, 0.11988390000000002, 0.0], 0.0), (-FREE, &[1000.0, 0.0, 0.0, -6000.0], 0.0), (0.0, &[0.0, -0.008, -0.009, 0.0], 0.009)], &[-FREE, -FREE, -FREE, -FREE], &[FREE, FREE, FREE, 1.0])),
("or the vertex took a shift to factor", 1.0, Some(&[0.0, 0.0, 0.0, 1.0, -1.0, 0.0]), qp(&[1.0, 1.0, 1.0, 51.71248743570799, 0.0, 0.8671520641000001], &[(5, 3, -6.6365753643000005)], &[0.0, 0.0, 0.0, 0.0, 0.0, -2.0], &[(-FREE, &[0.0, 0.0, 0.0, 0.01, 0.01, 0.0], 0.0), (0.0, &[0.0, 0.0, 1.0, 0.0, 0.0, 0.0], 0.0), (-FREE, &[0.0, -0.3, 0.0, 0.0, -0.3, 0.0], 0.3), (-FREE, &[0.0, 0.0, 0.0, -0.002, -0.002, 0.0], 0.0), (-1.0, &[0.0, 0.0, 0.0, -1.0, 0.0, 0.0], FREE), (0.0, &[-1.0, 1.0, 0.0, 0.0, 0.0, 0.0], 0.0)], &[-FREE, -FREE, -FREE, -FREE, -FREE, -FREE], &[FREE, FREE, FREE, FREE, FREE, FREE])),
("a step without positive curvature is from a bad factor", 1.0, Some(&[0.5, 0.0, -0.5, 0.0, 0.0, 0.0, 0.0]), qp(&[0.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0], &[], &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0], &[(0.0, &[0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0], 0.0), (-1.5, &[0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0], -1.5), (-0.45, &[0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 0.05), (-0.7, &[-0.3, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0], -0.2)], &[-FREE, -FREE, -FREE, -FREE, -FREE, -FREE, -1.0], &[FREE, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])),
("the slope is corrected for what the step misses its rows by", 1.0, None, qp(&[1.0, 0.0, 0.0, -1.0], &[], &[0.0, -4.0, -4.0, -3.0], &[(0.0, &[-0.3, -1.0, -1.0, 0.0], 0.0)], &[-FREE, -FREE, -FREE, -FREE], &[FREE, FREE, FREE, 1.0])),
("bounds and dependent equalities go to the general loop", 1.0, None, qp(&[1.0, 1.0], &[], &[1.0, -1.0], &[(0.0, &[-7.0, -7.0], 0.0)], &[-1.0, -FREE], &[FREE, 1.0])),
("a long step looks again for slow rows, or this is `Infeasible`", 1.0, None, qp(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0], &[], &[0.0, 0.0, 0.0, 0.0, 0.0, 2.0], &[(0.3, &[0.1, 1.0, 0.0, 0.0, 0.0, 0.0], 0.3), (-0.7, &[0.0, 0.0, 0.0, 1.0, 3.0, 0.0], -0.2), (0.05, &[0.1, 0.0, 0.0, 0.0, 0.0, 0.0], 0.05), (0.75, &[0.0, 3.0, 0.0, 0.0, 0.1, 0.0], 0.75), (1.55, &[0.0, 0.0, -0.3, -7.0, 0.0, 0.0], 1.55), (-0.5, &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 0.0)], &[-FREE, -FREE, -FREE, -FREE, -FREE, -1.0], &[FREE, FREE, FREE, 1.0, FREE, FREE])),
("a long step looks again for slow rows", 1.0, None, qp(&[1.0, 1.0, 1.0, 1.0, 1.0, 1.0], &[], &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0], &[(0.0, &[0.0, 3.0, 0.1, 0.0, 0.0, 0.0], 0.0), (1.5, &[3.0, 0.0, 0.0, 0.0, -1.0, 0.0], 1.5), (0.4, &[0.0, 1.0, 0.0, 2.0, 0.0, 0.0], 0.4), (-0.5, &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 0.0), (-0.7, &[0.0, 0.0, 0.0, -1.0, -7.0, 0.0], -0.2), (0.5, &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], 0.5)], &[-FREE, -FREE, -FREE, -FREE, -FREE, -FREE], &[FREE, FREE, FREE, FREE, FREE, FREE])),
("a row dropped by its multiplier that blocks by round-off stays out", 1.0, None, qp(&[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], &[], &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0], &[(-FREE, &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0], 0.0), (-0.5, &[0.0, 0.0, -0.3, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], 0.0), (0.0, &[-0.3, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -7.0, 0.0], 0.0), (0.0, &[-0.3, 0.0, 1.0, -0.3, 0.0, 0.0, 0.0, 0.0, 0.0], 0.0), (-FREE, &[0.0, 0.0, 0.0, 0.0, -0.3, 0.0, 0.0, 0.0, 0.0], 0.0), (0.0, &[0.0, -1.0, 0.0, 0.0, 0.0, -0.3, 0.0, 0.0, 0.0], 0.0), (-0.5, &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -0.3, 0.0], 0.0), (0.0, &[-0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 0.0), (0.0, &[0.0, 0.0, 0.0, -0.3, 0.0, -7.0, -0.3, 0.0, 0.0], 0.0)], &[-FREE, -FREE, -FREE, -FREE, -FREE, -FREE, -FREE, -FREE, -FREE], &[FREE, FREE, FREE, FREE, FREE, FREE, FREE, FREE, FREE])),
("a row dropped by round-off in its multiplier goes back", 1.0, Some(&[0.0, 0.0, 0.0]), qp(&[0.0, 0.0, 0.0], &[], &[0.0, 1.0, 0.0], &[(0.0, &[-7.0, 0.247525, -0.601641], 0.0), (-FREE, &[11914.538999999999, -421.306609425, 1024.0393083569998], 0.0), (-FREE, &[-7.0, 0.0, 0.0], 7.0)], &[-FREE, -FREE, -1.0], &[FREE, FREE, FREE])),
("a pruned row too slow to be violated does not block", 1.0, None, qp(&[-1.0, 0.0, 1.0], &[], &[0.0, 0.0, -4.0], &[(0.5, &[0.0, 0.0, 1.0], 0.5), (0.025, &[0.0, 0.1, 0.1], 0.025), (1.8, &[0.0, -7.0, 1.0], 2.25), (0.75, &[2.0, -1.0, 0.0], 1.25)], &[-FREE, -FREE, -FREE], &[FREE, FREE, FREE])),
("an equality row left out comes back when the step leaves it", 1.0, None, qp(&[1.0, 0.0, 0.0, 0.0], &[], &[0.0, -1.0, -1.0, 0.0], &[(-FREE, &[0.0, 0.0, 0.0, -1.0], 0.0), (0.0, &[0.0, 0.0, 0.0, -1000.0], 0.0), (0.0, &[-0.002, -0.01, 0.0, 0.0], 0.0)], &[-FREE, -FREE, -FREE, -FREE], &[FREE, FREE, 1.0, FREE])),
("a pin repair is not judged as descent", 1.0, None, qp(&[1.0, 1.0, 0.0, 0.0, 1.0, -1.0, 0.0], &[], &[-3.0, 0.0, 0.0, 0.0, -2.0, 0.0, 4.0], &[(0.025, &[0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 0.025), (3.0, &[0.0, 0.0, 0.1, 0.0, 0.0, 0.0, -7.0], 3.5), (0.0, &[0.0, -0.3, 3.0, 0.0, 0.0, 0.0, 0.0], 0.0)], &[-FREE, -1.0, -FREE, -FREE, -FREE, -FREE, -FREE], &[1.0, FREE, 1.0, 1.0, 1.0, 1.0, 1.0])),
("a pin repair is no ray", 1.0, None, qp(&[0.0, 0.0, 0.0, 0.0, -1.0, -1.0], &[], &[0.0, 0.0, 0.0, 0.0, -3.0, -1.0], &[(-3.5, &[-7.0, 0.0, 0.0, -7.0, 0.0, 0.0], -3.5), (1.25, &[0.0, 0.0, -7.0, 1.0, 0.0, 0.0], 1.8), (-0.25, &[0.0, 0.0, 1.0, 0.0, 0.0, 0.0], -0.25), (0.225, &[0.0, -0.3, 0.1, 0.0, 1.0, 0.0], 0.225)], &[-FREE, -FREE, -FREE, -FREE, -FREE, -FREE], &[1.0, FREE, FREE, FREE, 1.0, 1.0])),
("two shifted steps in a row ask for dependent rows", 1.0, Some(&[0.0, 0.0, 0.5]), qp(&[70.0, 0.3, 1.0], &[(2, 0, -0.17), (2, 1, -0.3)], &[0.0, 0.0, 0.0], &[(-0.5, &[0.0, 0.0, -1.0], -0.5), (-FREE, &[0.0, 0.0, -2.0], 20.0)], &[-FREE, -FREE, -FREE], &[FREE, FREE, FREE])),
("a step short because of the shift is not stationary", 1.0, Some(&[0.0, 0.0, 0.0, 0.0, 0.0]), qp(&[0.0, 0.0, 1.0, 1.0, 0.0], &[(3, 2, 0.02)], &[0.0, 0.0, 0.0, 4.0, -2.0], &[(0.0, &[0.750901, 0.0, 0.0, 0.0, -0.107406], FREE), (-5.7e-14, &[2489.54468441, 0.0, 0.0, 0.0, -356.09492645999995], -5.7e-14), (-FREE, &[-1.0, 0.0, 1.0, 0.0, 0.0], 0.0), (0.0, &[0.0, -1.0, 0.0, 0.0, 0.0], FREE)], &[-FREE, -FREE, -FREE, -FREE, -FREE], &[FREE, FREE, FREE, FREE, 1.0])),
("unless nothing free is left to move", 1.0, Some(&[0.0, 0.0, 0.0]), qp(&[0.0, -1.0, 0.0], &[], &[0.0, -4.0, 0.0], &[(0.0, &[-1.0, 0.0, 0.0], 0.0), (0.0, &[0.0, 0.0, 1.0], 0.0), (0.0, &[3.0, 0.0, -1.0], 0.0)], &[-FREE, -FREE, -FREE], &[FREE, 1.0, FREE])),
("round-off of huge multipliers does not excuse a gradient", 1.0, Some(&[0.0, 0.0, 0.0, 0.0]), qp(&[0.0, 0.0, 0.0, 0.0], &[], &[0.0, 0.0, 0.0, -2.0], &[(0.0, &[0.0, 0.0, -1.0, 0.0], 0.0), (0.0, &[0.0, 2.0, 3.0, -1.0], 0.0), (0.0, &[0.0, 2.0, 0.0, -1.0], 0.0), (0.0, &[0.1, 0.0, 0.0, 0.0], 0.0)], &[-FREE, -FREE, -FREE, -FREE], &[FREE, FREE, FREE, 1.0])),
("nor in the loops without general rows", 1e4, None, qp(&[-60.0, 0.0, -20.0], &[(1, 0, -44.0), (2, 0, 30.0), (2, 1, 22.0)], &[0.0, -3.0, 0.0], &[], &[-FREE, -FREE, -1.0], &[1.0, 1.0, FREE])),
("a row and a bound that are dependent go to the general loop", 1.0, None, qp(&[-20.0, 0.0, -3.0], &[(2, 0, 9.0)], &[0.0, 0.0, 0.0], &[(0.6, &[0.0, 0.6, 0.0], 0.6), (-0.4, &[-1.0, -1.0, 0.0], -0.4)], &[-FREE, -FREE, -1.0], &[FREE, 1.0, 1.0])),
("a pruned row is held back for round-off, not for `feas_tol`", 1e6, None, qp(&[0.0, 1.0, 0.0], &[(1, 0, 0.029)], &[0.0, -2.0, 0.0], &[(-200.0, &[0.0, 200.0, 3000.0], -200.0), (0.006, &[-0.006, 0.0, 0.02], 0.006)], &[-1.0, -1.0, -FREE], &[FREE, 1.0, FREE])),
("a slow bound still stops a step without end", 1e4, None, qp(&[-60.0, 0.0, -20.0], &[(1, 0, -44.0), (2, 0, 30.0), (2, 1, 22.0)], &[0.0, -3.0, 0.0], &[], &[-FREE, -FREE, -1.0], &[1.0, 1.0, FREE])),
("a ray keeps the active rows", 1e6, None, qp(&[0.0, -0.2003350177440001], &[], &[0.0, -3.0], &[(-999.0, &[-1000.0, 1.0], -999.0)], &[-FREE, -FREE], &[1.0, 1.0])),
("a bound the final projection missed is not active", 1e6, None, qp(&[0.0, 0.0, 0.0], &[], &[4.0, 0.0, -2.0], &[(0.0, &[2.0, 0.0, 0.0], 0.0)], &[-1.0, -FREE, -FREE], &[FREE, FREE, 1.0])),
("and a slot dropped before it is not put back", 1e7, None, qp(&[-1.0, 0.0, 1.0], &[], &[0.0, -2.0, -4.0], &[(-2.0, &[3.0, 2.0, 3.0], -1.5)], &[-1.0, -FREE, -FREE], &[FREE, 1.0, 1.0])),
("updates of a nearly singular factor are not believed", 1e6, Some(&[0.0, -0.5]), qp(&[0.0008124780160000049, 0.43241803222499997], &[(1, 0, -0.018743802840000056)], &[-3.007984, 0.0], &[], &[-FREE, -FREE], &[FREE, 1.0])),
("a flat step off a gradient that does not balance is no round-off", 1.0, None, qp(&[0.0, -1.0], &[], &[1e6, 1e-6], &[(-FREE, &[0.0, 0.0], FREE)], &[-1.0, -1.0], &[FREE, 1.0])),
("a rate that is round-off of a long step does not block", 1.0, None, qp(&[0.0, 0.0, 0.0, 0.0, 0.0], &[], &[0.0, 1e-6, -4.0, -10000.0, 0.0], &[(0.0, &[-0.3, 0.0, 0.0, 0.0, 0.0], FREE), (-FREE, &[-1.0, -2.1, 14.0, -2.1, 0.0], -0.525), (-FREE, &[0.0, -302.1, 2014.0, -302.1, 0.0], -75.525)], &[-FREE, -FREE, -FREE, -FREE, -FREE], &[FREE, 1.0, FREE, 1.0, FREE])),
("a bad factor prunes once per objective value", 1.0, Some(&[0.0, 0.0, 0.0]), qp(&[1.0, 100.0, 0.0], &[], &[1e6, 0.0, 0.0], &[(-2.220446049250313e-16, &[0.1, 1.0, -7.0], -2.220446049250313e-16), (-FREE, &[700.1008001, 7001.008001, -49007.056007], 0.0)], &[-1.0, -FREE, -FREE], &[FREE, FREE, FREE])),
("the same with two rows it moves along", 1.0, Some(&[0.0, -0.25, 0.0, 0.0, 0.5]), qp(&[100.0, 1.0, 0.0, 1.0, 1.0], &[], &[-4000.0, 0.0, 0.0, -3.0, 0.0], &[(-FREE, &[0.1, 0.0, 0.0, 0.0, 3.0], 1.5), (0.0, &[-1.0, 0.0, 0.0, 0.0, 0.0], 0.0), (-FREE, &[0.0, 0.0, 0.0, 0.0, 0.0], 0.0), (-FREE, &[0.0, 0.0, -7.0, 0.0, -1.0], -0.5), (1000.0, &[-300.0, 0.0, -0.001, 0.0, 2000.0], 1000.0)], &[-FREE, -FREE, -FREE, -FREE, -FREE], &[FREE, FREE, FREE, 1.0, FREE])),
    ];
    for (rule, scale, x0, case) in &cases {
        for schur in [false, true] {
            let sol = case.solve_with(*scale, *x0, schur, Some(u32::MAX));
            assert_eq!(sol.status, QpStatus::Optimal, "{rule}, schur={schur}");
            let err = case.kkt_error(&sol);
            assert!(
                err < case.allowed(*scale),
                "{rule}, schur={schur}: KKT error {err:e}"
            );
        }
    }
}

/// The shift made the last Newton step a little short, by more than `opt_tol`
/// asks for and less than the costs of 3000 excuse. The rest is one step more,
/// on the factor that is there.
#[test]
fn the_last_step_is_not_left_out() {
    let case = qp(
        &[1.0, 1.0, 0.0, 100.0, 0.0],
        &[],
        &[0.0, 3.0, -2000.0, 0.0, 3000.0],
        &[],
        &[-FREE, -1.0, -FREE, -FREE, -1.0],
        &[FREE, FREE, 1.0, FREE, FREE],
    );
    for schur in [false, true] {
        let sol = case.solve(Some(&[-0.5, 0.0, 0.0, -0.25, 0.0]), schur);
        assert_eq!(sol.status, QpStatus::Optimal, "schur={schur}");
        let err = case.kkt_error(&sol);
        assert!(err < 1e-10, "schur={schur}: KKT error {err:e}");
    }
}

/// Fails every factorization, and counts them.
struct Failing(FeralSolverInterface, Rc<Cell<usize>>);

impl SparseSymLinearSolverInterface for Failing {
    fn initialize_structure(
        &mut self,
        dim: Index,
        nonzeros: Index,
        ia: &[Index],
        ja: &[Index],
    ) -> ESymSolverStatus {
        self.0.initialize_structure(dim, nonzeros, ia, ja)
    }
    fn values_array_mut(&mut self) -> &mut [Number] {
        self.0.values_array_mut()
    }
    fn multi_solve(
        &mut self,
        _: bool,
        _: &[Index],
        _: &[Index],
        _: Index,
        _: &mut [Number],
        _: bool,
        _: Index,
    ) -> ESymSolverStatus {
        self.1.set(self.1.get() + 1);
        ESymSolverStatus::WrongInertia
    }
    fn number_of_neg_evals(&self) -> Index {
        self.0.number_of_neg_evals()
    }
    fn increase_quality(&mut self) -> bool {
        false
    }
    fn provides_inertia(&self) -> bool {
        true
    }
    fn matrix_format(&self) -> EMatrixFormat {
        self.0.matrix_format()
    }
}

/// The loops for QPs without inequality rows are the same on both
/// linear-algebra paths, so a second try there only repeats the first.
#[test]
fn a_failed_solve_is_repeated_only_where_the_other_path_differs() {
    let factorizations = |case: &Case, max_stall_iters| {
        let count = Rc::new(Cell::new(0));
        let backend = Failing(FeralSolverInterface::new(), Rc::clone(&count));
        let sol = case.solve_on(Box::new(backend), 1.0, None, true, max_stall_iters);
        assert!(sol.is_err(), "{sol:?}");
        count.get()
    };
    let bounds = (&[-1.0, -1.0], &[1.0, 1.0]);
    let of = |rows: &[(Number, &[Number], Number)]| {
        qp(&[1.0, 1.0], &[], &[1.0, 1.0], rows, bounds.0, bounds.1)
    };
    let (equality, inequality) = (
        of(&[(0.5, &[1.0, 1.0], 0.5)]),
        of(&[(-0.5, &[1.0, 1.0], 0.5)]),
    );
    // `max_stall_iters` turns the second try off.
    for once in [of(&[]), equality] {
        assert_eq!(
            factorizations(&once, None),
            factorizations(&once, Some(u32::MAX))
        );
    }
    assert!(factorizations(&inequality, None) > factorizations(&inequality, Some(u32::MAX)));
}

/// Each of these still cycles on one of the two linear-algebra paths, on the
/// round-off of its factors, and is solved by trying the other.
#[test]
fn a_qp_one_path_gives_up_on_is_solved_on_the_other() {
    #[rustfmt::skip]
    let cases: Vec<Named> = vec![
("two parallel rows", 1.0, None, qp(&[0.0, -20.0], &[], &[0.0, 0.0], &[(1.0, &[0.5, 0.5], 1.0), (-0.005, &[0.0, -0.005], FREE)], &[-FREE, -FREE], &[1.0, FREE])),
("an LP with a scaled copy of a row", 1.0, Some(&[0.0, 0.0, 0.0, 0.0]), qp(&[0.0, 0.0, 0.0, 0.0], &[], &[3.0, 0.0, -2.29, 0.0], &[(0.0, &[0.7380059999999999, 0.0, 0.7510330000000001, -7.0], 0.0), (-FREE, &[15994.265293619996, 0.0, 16276.589954909998, -151705.88999999996], 0.0)], &[-1.0, -FREE, -FREE, -FREE], &[FREE, FREE, FREE, 1.0])),
("nearly parallel rows", 1.0, None, qp(&[80.27317782089999, 96.1664616025], &[(1, 0, -87.86118296849999)], &[-3.0, 0.0], &[(0.18229296063999992, &[-0.3, 0.9766360000000001], FREE), (-0.0014751255750765173, &[0.0024276179999999986, -0.007902997110159996], FREE)], &[-FREE, -FREE], &[FREE, FREE])),
("a multiplier withheld as round-off that is not", 1.0, Some(&[0.0, 0.0, 0.0, 0.0]), qp(&[4.725754254399996, 44.745129072400005, 0.0, 0.0], &[(1, 0, -14.541474618399995)], &[0.0, 0.0, 0.0, -4.0], &[(-FREE, &[0.0, 0.0, 800.0, 1.0], -2.8e-14), (0.0, &[-680.3000000000001, 0.0, 0.0, 3000.0], FREE), (-0.49, &[0.0, 0.0, 1.0, 0.0], 0.0)], &[-FREE, -FREE, -FREE, -FREE], &[FREE, FREE, FREE, FREE])),
    ];
    let mut gave_up = 0;
    for (name, scale, x0, case) in &cases {
        for schur in [false, true] {
            let alone = case.solve_with(*scale, *x0, schur, Some(u32::MAX));
            gave_up += usize::from(alone.status == QpStatus::MaxIter);
            let sol = case.solve_with(*scale, *x0, schur, None);
            assert_eq!(sol.status, QpStatus::Optimal, "{name}, schur={schur}");
            let err = case.kkt_error(&sol);
            assert!(err < 1e-6, "{name}, schur={schur}: KKT error {err:e}");
        }
    }
    // Which ones is up to round-off, so to the platform.
    assert!(gave_up > 0, "nothing here reaches the second path any more");
}

/// A small feasible QP whose rows are often dependent, and a feasible point:
/// strictly convex, flat, linear or indefinite, with or without bounds. Each
/// has an optimum.
fn random_case(k: usize, next: &mut impl FnMut(usize) -> usize) -> (Case, Vec<Number>) {
    const COEFS: [Number; 9] = [0.0, 0.0, 1.0, -1.0, 2.0, -0.3, 0.1, 3.0, -7.0];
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
        off: vec![],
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
    (case, x0)
}

fn generator(seed: u64) -> impl FnMut(usize) -> usize {
    let mut state = seed;
    move |k| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 33) % k as u64) as usize
    }
}

/// Cold and warm, every one must be solved, and `Optimal` must mean a KKT
/// point. With `noise`, the data are off by round-off, as a model that computes
/// them has it: ties that were exact are then broken by `1e-12`. `scale` is
/// that of [`Case::solve_with`].
fn solve_random_dependent_rows(seed: u64, cases: usize, noise: Number, scale: Number) {
    let mut next = generator(seed);
    for k in 0..cases {
        let (mut case, x0) = random_case(k, &mut next);
        if noise > 0.0 {
            for v in case.g.iter_mut().chain(&mut case.h) {
                *v *= 1.0 + noise * (next(2001) as Number * 1e-3 - 1.0);
            }
        }
        let x0 = (k % 3 == 0).then_some(&x0[..]);
        for schur in [false, true] {
            let sol = case.solve_with(scale, x0, schur, None);
            assert_eq!(sol.status, QpStatus::Optimal, "case {k}, schur={schur}");
            let err = case.kkt_error(&sol);
            let allowed = case.allowed(scale);
            assert!(err < allowed, "case {k}, schur={schur}: KKT error {err:e}");
        }
    }
}

#[test]
fn random_dependent_rows_are_solved() {
    solve_random_dependent_rows(777, 3000, 0.0, 1.0);
}

#[test]
fn random_dependent_rows_with_noise_are_solved() {
    solve_random_dependent_rows(778, 3000, 1e-12, 1.0);
}

/// As the step QPs of an SQP on a model with a large gradient: they come with
/// a tolerance of up to `1e-3`, which is no measure of round-off.
#[test]
fn random_dependent_rows_with_a_large_objective_are_solved() {
    solve_random_dependent_rows(780, 1000, 0.0, 1e4);
    solve_random_dependent_rows(781, 1000, 0.0, 1e7);
}

/// The same QPs with costs from 1e-6 to 1e6 in one objective, as an elastic
/// phase has them, and rows that are combinations of others. The larger costs
/// hide what the smaller ones ask for. One solve in about 2,000 is given up on;
/// none may be wrong.
#[test]
fn random_dependent_rows_with_costs_of_mixed_size_are_solved() {
    let mut next = generator(782);
    let mut undecided = 0;
    for k in 0..1500 {
        let (mut case, x0) = random_case(k, &mut next);
        for g in &mut case.g {
            *g *= [1.0, 1.0, 0.0, 1e-6, 1e3, 1e6][next(6)];
        }
        for _ in 0..next(4) {
            let (i, j) = (next(case.a.len()), next(case.a.len()));
            let (u, v) = (
                [1.0, -0.3, 7.0, 1000.0][next(4)],
                [0.0, 1.0, -2.0, 0.001][next(4)],
            );
            let row: Vec<Number> = case.a[i]
                .iter()
                .zip(&case.a[j])
                .map(|(a, b)| u * a + v * b)
                .collect();
            let ax: Number = row.iter().zip(&x0).map(|(a, x)| a * x).sum();
            case.a.push(row);
            case.bl.push(if next(2) == 0 { -FREE } else { ax });
            case.bu.push(ax);
        }
        // What the largest cost leaves of accuracy in the others.
        let allowed = case
            .g
            .iter()
            .fold(1e-6, |m: Number, g| m.max(1e-9 * g.abs()));
        let x0 = (k % 3 == 0).then_some(&x0[..]);
        for schur in [false, true] {
            let sol = case.solve(x0, schur);
            if sol.status == QpStatus::MaxIter {
                undecided += 1;
                continue;
            }
            assert_eq!(sol.status, QpStatus::Optimal, "case {k}, schur={schur}");
            let err = case.kkt_error(&sol);
            assert!(err < allowed, "case {k}, schur={schur}: KKT error {err:e}");
        }
    }
    assert!(undecided <= 4, "{undecided} of 3000 given up on");
}

/// The same QPs with two more rows, which hold a combination of the others
/// both below a value and above it by `gap`.
#[test]
fn random_contradicting_rows_are_infeasible() {
    let mut next = generator(779);
    let mut undecided = 0;
    for k in 0..500 {
        let (mut case, x0) = random_case(k, &mut next);
        let mut s = vec![0.0; x0.len()];
        for _ in 0..1 + next(3) {
            let (q, c) = (next(case.a.len()), next(5) as Number - 2.0);
            for (s, a) in s.iter_mut().zip(&case.a[q]) {
                *s += c * a;
            }
        }
        let largest = s.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        if largest == 0.0 {
            continue;
        }
        s.iter_mut().for_each(|v| *v /= largest);
        let at: Number = s.iter().zip(&x0).map(|(s, x)| s * x).sum();
        let gap = [1.0, 0.1, 1e-2][next(3)];
        case.a.push(s.clone());
        case.bl.push(-FREE);
        case.bu.push(at);
        case.a.push(s);
        case.bl.push(at + gap);
        case.bu.push(FREE);
        for schur in [false, true] {
            match case.solve(None, schur).status {
                QpStatus::Infeasible => {}
                QpStatus::MaxIter => undecided += 1,
                other => panic!("case {k}, schur={schur}: {other:?}"),
            }
        }
    }
    assert!(undecided <= 5, "{undecided} of 1000 undecided");
}

/// The feasibility phase charges 1e6 for each unit a row is violated by. Here
/// violating it gains 1e8, so that phase is unbounded. The QP is not, and the
/// solver gave up on it.
#[test]
fn a_cost_above_the_elastic_penalty_is_no_reason_to_give_up() {
    let case = qp(
        &[0.0, 1.0],
        &[],
        &[-1e8, 0.0],
        &[(0.5, &[1.0, 0.0], 1.0)],
        &[-FREE; 2],
        &[FREE; 2],
    );
    for schur in [false, true] {
        let sol = case.solve(None, schur);
        assert_eq!(sol.status, QpStatus::Optimal, "schur={schur}");
        assert!((sol.x[0] - 1.0).abs() < 1e-9, "schur={schur}: {:?}", sol.x);
    }
}

/// Each falls without end along `x₂ = −x₃` or a multiple of it. The first two
/// took steps of 5e7 along it until `max_iter`, for round-off in the ray; on
/// the last two a zero pivot came out as `1e-17`, and the step of `1e17` it
/// gave ended in an `Optimal`.
#[test]
fn an_unbounded_qp_is_neither_optimal_nor_out_of_iterations() {
    let free = [FREE; 4];
    let lower = [-FREE; 4];
    let cases = [
        qp(
            &[1.0, 0.0, 0.0, 0.0],
            &[],
            &[2.0, 2.0, 0.0, -1.0],
            &[
                (0.0, &[1.0, 2.0, 1.0, 1.0], 0.0),
                (-0.05, &[0.1, 0.0, 0.1, 0.1], -0.05),
            ],
            &[-1.0, -1.0, -FREE, -FREE],
            &[1.0, 1.0, FREE, FREE],
        ),
        qp(
            &[1.0, 1.0, 0.0, 0.0],
            &[],
            &[1.0, -2.0, 4.0, 3.0],
            &[
                (-3.5, &[2.0, -7.0, 2.0, 2.0], -3.5),
                (-0.65, &[-0.3, -0.3, -0.3, -0.3], -0.15),
                (0.5, &[0.0, 1.0, 0.0, 0.0], 0.5),
            ],
            &[-1.0, -1.0, -FREE, -FREE],
            &[1.0, 1.0, FREE, FREE],
        ),
        qp(
            &[1.0, 1.0, 0.0, 0.0],
            &[],
            &[1.0, 4.0, 4.0, 1.4],
            &[
                (-0.75, &[0.0, 3.0, 0.0, 0.0], -0.75),
                (0.725, &[3.0, 0.1, 3.0, 0.30000000000000004], 0.725),
            ],
            &[-1.0, -FREE, -FREE, -FREE],
            &[1.0, FREE, FREE, FREE],
        ),
        qp(
            &[1.0, 1.0, 0.0, 0.0],
            &[],
            &[-4.0, -2.0, 0.0, 1.0],
            &[
                (0.75, &[-1.0, 3.0, -1.0, -0.1], 0.75),
                (-0.475, &[-7.0, 0.1, -7.0, -0.7000000000000001], 0.025),
                (0.0, &[0.0; 4], 0.0),
            ],
            &lower,
            &free,
        ),
    ];
    for (k, case) in cases.iter().enumerate() {
        for schur in [false, true] {
            let sol = case.solve(None, schur);
            assert_eq!(sol.status, QpStatus::Unbounded, "case {k}, schur={schur}");
        }
    }
}

/// Unbounded along the last two variables. The first step ends 5e13 along that
/// ray, where what is left of its slope is round-off, but for a gradient that
/// does not balance. The loop for equality rows and bounds cannot look for a
/// ray. If it takes that step it ends at 4e30, where all of it passes for
/// `Optimal`.
#[test]
fn a_flat_ray_is_left_to_the_general_loop() {
    let case = qp(
        &[1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
        &[],
        &[-2.0, 0.0, -2.0, -1.0, -4.0, -2.0, -1.9],
        &[
            (-3.225, &[1.0, 0.0, 0.0, 0.1, -7.0, 0.1, 0.1], -3.225),
            (0.5, &[0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], 0.5),
            (-0.5, &[0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0], -0.5),
            (0.0, &[0.0, -1.0, 0.0, 1.0, 0.0, 1.0, 1.0], 0.0),
            (0.275, &[3.0, 0.1, -1.0, 0.0, 0.0, 0.0, 0.0], 0.275),
        ],
        &[-FREE, -FREE, -FREE, -FREE, -1.0, -FREE, -FREE],
        &[FREE, FREE, FREE, FREE, 1.0, FREE, FREE],
    );
    for schur in [false, true] {
        let sol = case.solve_with(1e7, None, schur, None);
        assert_eq!(sol.status, QpStatus::Unbounded, "schur={schur}: {sol:?}");
    }
}

/// The random QPs with two more free variables that enter the rows as one of
/// the others does, but for a factor, and the objective at another price. A
/// few are given up on; none may be called `Optimal` or `Infeasible`.
#[test]
fn random_unbounded_qps_are_not_optimal() {
    let mut next = generator(782);
    let mut undecided = 0;
    for k in 0..500 {
        let (mut case, _) = random_case(k, &mut next);
        let j = next(case.g.len());
        let factor = [1.0, -2.0, 0.1][next(3)];
        for row in &mut case.a {
            row.extend([row[j], factor * row[j]]);
        }
        let price = next(9) as Number - 4.0;
        let gain = [1.0, 0.1, -1.0, 3.0][next(4)];
        case.g.extend([price, factor * price + gain]);
        case.h.extend([0.0; 2]);
        case.xl.extend([-FREE; 2]);
        case.xu.extend([FREE; 2]);
        for schur in [false, true] {
            match case.solve(None, schur).status {
                QpStatus::Unbounded => {}
                QpStatus::MaxIter => undecided += 1,
                other => panic!("case {k}, schur={schur}: {other:?}"),
            }
        }
    }
    assert!(undecided <= 30, "{undecided} of 1000 undecided");
}
