//! Feasible models with large right-hand sides reported
//! `Infeasible_Problem_Detected`.
//!
//! Restoration minimizes the constraint violation plus a proximity term that
//! pulls toward the point it started from. With `x_ref` near zero and the
//! nearest feasible point `1e10` away, that pull matched the violation's whole
//! gradient: restoration converged part of the way there, and its stationary
//! point was certified as a local infeasibility although moving on would have
//! reduced the violation to zero.
//!
//! A certificate held up by the proximity term is now re-tested with the term
//! reduced. Each outcome of that has a fixture: a feasible model must be
//! solved, a contradictory one of the same size must keep its verdict, and a
//! model of ordinary size must not be re-tested at all.

use pounce_algorithm::alg_builder::{
    AlgorithmBuilder, HessianApproxChoice, LinearBackendFactory, LinearSolverChoice,
};
use pounce_algorithm::application::IpoptApplication;
use pounce_common::types::Number;
use pounce_linsol::SparseSymLinearSolverInterface;
use pounce_nlp::return_codes::ApplicationReturnStatus;
use pounce_nlp::tnlp::{
    BoundsInfo, IndexStyle, IpoptCq, IpoptData, NlpInfo, Solution, SparsityRequest, StartingPoint,
    TNLP,
};
use pounce_restoration::resto_alg_builder::RestoAlgorithmBuilder;
use pounce_restoration::resto_inner_solver::{
    InnerBackendFactoryFactory, make_default_restoration_factory,
};
use std::cell::{Cell, RefCell};
use std::rc::Rc;

const N: usize = 3;

/// `min ½x'Px + c'x` over free `x`, rows `g_l <= k + Gx <= g_u`, from `x = 0`.
struct Qp {
    p: [[Number; N]; N],
    c: [Number; N],
    g: Vec<[Number; N]>,
    g_l: Vec<Number>,
    g_u: Vec<Number>,
    /// Constant term inside each row, `k + Gx`.
    k: Vec<Number>,
    x: Vec<Number>,
    /// Rows this many and up are linear; those below are in `x_j^2`.
    curved: usize,
    x0: Number,
}

fn dot(a: &[Number], b: &[Number]) -> Number {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

impl TNLP for Qp {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        Some(NlpInfo {
            n: N as i32,
            m: self.g.len() as i32,
            nnz_jac_g: (self.g.len() * N) as i32,
            nnz_h_lag: 6,
            index_style: IndexStyle::C,
        })
    }
    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        b.x_l.fill(-2e19);
        b.x_u.fill(2e19);
        b.g_l.copy_from_slice(&self.g_l);
        b.g_u.copy_from_slice(&self.g_u);
        true
    }
    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        sp.x.fill(self.x0);
        true
    }
    fn eval_f(&mut self, x: &[Number], _: bool) -> Option<Number> {
        let px: Vec<_> = self.p.iter().map(|r| dot(r, x)).collect();
        Some(0.5 * dot(&px, x) + dot(&self.c, x))
    }
    fn eval_grad_f(&mut self, x: &[Number], _: bool, g: &mut [Number]) -> bool {
        for j in 0..N {
            g[j] = dot(&self.p[j], x) + self.c[j];
        }
        true
    }
    fn eval_g(&mut self, x: &[Number], _: bool, g: &mut [Number]) -> bool {
        for i in 0..self.g.len() {
            let x2: Vec<_> = x.iter().map(|v| v * v).collect();
            let row = if i < self.curved { &x2[..] } else { x };
            g[i] = self.k[i] + dot(&self.g[i], row);
        }
        true
    }
    fn eval_jac_g(&mut self, x: Option<&[Number]>, _: bool, mode: SparsityRequest<'_>) -> bool {
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                for k in 0..self.g.len() * N {
                    irow[k] = (k / N) as i32;
                    jcol[k] = (k % N) as i32;
                }
            }
            SparsityRequest::Values { values } => {
                values.copy_from_slice(&self.g.concat());
                if let Some(x) = x {
                    for k in 0..self.curved * N {
                        values[k] *= 2.0 * x[k % N];
                    }
                }
            }
        }
        true
    }
    fn eval_h(
        &mut self,
        _: Option<&[Number]>,
        _: bool,
        obj_factor: Number,
        lambda: Option<&[Number]>,
        _: bool,
        mode: SparsityRequest<'_>,
    ) -> bool {
        let lower = (0..N).flat_map(|i| (0..=i).map(move |j| (i, j)));
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                for (k, (i, j)) in lower.enumerate() {
                    irow[k] = i as i32;
                    jcol[k] = j as i32;
                }
            }
            SparsityRequest::Values { values } => {
                for (k, (i, j)) in lower.enumerate() {
                    values[k] = obj_factor * self.p[i][j];
                    if i == j {
                        let y = lambda.unwrap_or(&[0.0; 2]);
                        for r in 0..self.curved {
                            values[k] += 2.0 * y[r] * self.g[r][j];
                        }
                    }
                }
            }
        }
        true
    }
    fn finalize_solution(&mut self, sol: Solution<'_>, _: &IpoptData, _: &IpoptCq) {
        self.x = sol.x.to_vec();
    }
}

/// `(status, x, restoration sub-solves)`. A re-test mints a second backend
/// within one restoration entry, so backends are what is counted.
fn solve(qp: Qp, hessian: &str) -> (ApplicationReturnStatus, Vec<Number>, usize) {
    let mut app = IpoptApplication::new();
    let o = app.options_mut();
    o.set_integer_value("print_level", 0, true, false).unwrap();
    o.set_string_value("hessian_approximation", hessian, true, false)
        .unwrap();
    app.initialize().unwrap();

    let sub_solves = Rc::new(Cell::new(0));
    let count = Rc::clone(&sub_solves);
    let bff: InnerBackendFactoryFactory = Box::new(move || -> LinearBackendFactory {
        count.set(count.get() + 1);
        Box::new(
            |_: LinearSolverChoice| -> Box<dyn SparseSymLinearSolverInterface> {
                Box::new(pounce_feral::FeralSolverInterface::new())
            },
        )
    });
    let mut builder = AlgorithmBuilder::new();
    if hessian == "limited-memory" {
        builder.hessian_approximation = HessianApproxChoice::LimitedMemory;
    }
    app.set_restoration_factory(make_default_restoration_factory(
        RestoAlgorithmBuilder::new(),
        builder,
        bff,
    ));

    let qp = Rc::new(RefCell::new(qp));
    let tnlp: Rc<RefCell<dyn TNLP>> = qp.clone();
    let status = app.optimize_tnlp(tnlp);
    let x = qp.borrow().x.clone();
    (status, x, sub_solves.get())
}

/// `lo*s <= a'x <= hi*s`, written as two rows `h - Gx >= 0`. Feasible when
/// `lo <= hi`, contradictory otherwise.
fn strip(p: [[Number; N]; N], c: [Number; N], a: [Number; N], lo: f64, hi: f64, s: f64) -> Qp {
    Qp {
        p,
        c: c.map(|v| v * s),
        g: vec![a.map(|v| -v), a],
        g_l: vec![0.0; 2],
        g_u: vec![2e19; 2],
        k: vec![hi * s, -lo * s],
        x: vec![],
        curved: 0,
        x0: 0.0,
    }
}

type Model = ([[Number; N]; N], [Number; N], [Number; N], f64, f64, f64);

const MODELS: [Model; 3] = [
    (
        [[3.0, -4.0, 3.0], [-4.0, 9.0, -6.0], [3.0, -6.0, 6.0]],
        [-1.0, -4.0, -9.0],
        [4.0, 9.0, 5.0],
        -3.0,
        -1.0,
        1e11,
    ),
    (
        [[9.0, -4.0, 0.0], [-4.0, 3.0, 0.0], [0.0, 0.0, 1.0]],
        [-2.0, -1.0, -9.0],
        [-6.0, 3.0, 1.0],
        4.0,
        6.0,
        1e11,
    ),
    (
        [[5.0, -2.0, 2.0], [-2.0, 3.0, -1.0], [2.0, -1.0, 2.0]],
        [0.0, 4.0, 1.0],
        [-7.0, 0.0, 4.0],
        6.0,
        9.0,
        1e12,
    ),
];

#[test]
fn feasible_models_with_large_right_hand_sides_are_solved() {
    for hessian in ["limited-memory", "exact"] {
        for (p, c, a, lo, hi, s) in MODELS {
            let (status, x, _) = solve(strip(p, c, a, lo, hi, s), hessian);
            assert!(
                matches!(
                    status,
                    ApplicationReturnStatus::SolveSucceeded
                        | ApplicationReturnStatus::SolvedToAcceptableLevel
                ),
                "{hessian}, {a:?}: {status:?} at {x:?}"
            );
            let row = dot(&a, &x) / s;
            assert!(
                row > lo - 1e-6 && row < hi + 1e-6,
                "{hessian}: {lo} <= {row} <= {hi}"
            );
        }
    }
}

/// The same rows with the strip turned inside out: no point satisfies both.
#[test]
fn contradictory_models_of_the_same_size_stay_infeasible() {
    let mut retested = 0;
    for hessian in ["limited-memory", "exact"] {
        for (p, c, a, lo, hi, s) in MODELS {
            let (status, x, sub_solves) = solve(strip(p, c, a, hi, lo, s), hessian);
            assert_eq!(
                status,
                ApplicationReturnStatus::InfeasibleProblemDetected,
                "{hessian}, {a:?} at {x:?}"
            );
            retested += usize::from(sub_solves > 1);
        }
    }
    assert!(retested > 0, "no fixture reached the re-test");
}

/// At ordinary size the proximity term is negligible beside the violation, so
/// the verdict stands on the first sub-solve.
#[test]
fn an_ordinary_infeasible_model_is_not_re_tested() {
    for (p, c, a, lo, hi, _) in MODELS {
        let (status, x, sub_solves) = solve(strip(p, c, a, hi, lo, 1.0), "exact");
        assert_eq!(
            status,
            ApplicationReturnStatus::InfeasibleProblemDetected,
            "{a:?} at {x:?}"
        );
        assert_eq!(sub_solves, 1, "{a:?}");
    }
}

/// `x0^2 <= -1`, beside a linear row and alone. The violation's stationary
/// point is `x0 = 0`, where that variable's Jacobian column vanishes, and with
/// no other row the whole Jacobian does. Measured against either, any pull
/// looks strong, and a sound verdict was re-tested.
#[test]
fn a_vanishing_jacobian_is_not_mistaken_for_a_strong_pull() {
    for rows in [2, 1] {
        let qp = Qp {
            p: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            c: [0.0; N],
            g: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]][..rows].to_vec(),
            g_l: [-2e19, -1.0][..rows].to_vec(),
            g_u: [-1.0, 1.0][..rows].to_vec(),
            k: vec![0.0; rows],
            x: vec![],
            curved: 1,
            x0: 1.0,
        };
        let (status, x, sub_solves) = solve(qp, "exact");
        assert_eq!(
            status,
            ApplicationReturnStatus::InfeasibleProblemDetected,
            "{rows} rows: {x:?}"
        );
        assert_eq!(sub_solves, 1, "{rows} rows");
    }
}
