//! False success on nonlinear rows: the primal noise floor followed a row's
//! gradient out with a diverging iterate.
//!
//! The floor forgives `64 · eps · |∇g_i| · ‖x‖`. gh#1394 stopped `‖x‖` from
//! justifying itself, and every fixture it added has affine rows, whose
//! gradient cannot move. On a nonlinear row it can: `xyz = 5` with
//! `xyz = 5.5` was reported `Solve_Succeeded` at `‖x‖ = 1e11`, violated by
//! `7e11`.
//!
//! None of these models has a feasible point, so no solve of any of them, at
//! any setting, may end in a success. The grid is what makes that a test: a
//! false success needs the iterate to reach a certain region, and which
//! model, start and setting does that changes with the trajectory. The
//! feasible models beside it are what stops the rule from refusing
//! everything.

use pounce_algorithm::application::IpoptApplication;
use pounce_common::types::Number;
use pounce_nlp::return_codes::ApplicationReturnStatus;
use pounce_nlp::tnlp::{
    BoundsInfo, IndexStyle, IpoptCq, IpoptData, NlpInfo, Solution, SparsityRequest, StartingPoint,
    TNLP,
};
use std::cell::RefCell;
use std::rc::Rc;

const N: usize = 3;
const INF: Number = 2e19;

/// `g(x)`, the same in both rows.
#[derive(Clone, Copy, Debug)]
enum Row {
    /// `x0 x1`
    Bilinear,
    /// `x0 x1 x2`
    Trilinear,
    /// `x0² − x1²`
    Squares,
}

impl Row {
    fn value(self, x: &[Number]) -> Number {
        match self {
            Row::Bilinear => x[0] * x[1],
            Row::Trilinear => x[0] * x[1] * x[2],
            Row::Squares => x[0] * x[0] - x[1] * x[1],
        }
    }
    fn gradient(self, x: &[Number]) -> [Number; N] {
        match self {
            Row::Bilinear => [x[1], x[0], 0.0],
            Row::Trilinear => [x[1] * x[2], x[0] * x[2], x[0] * x[1]],
            Row::Squares => [2.0 * x[0], -2.0 * x[1], 0.0],
        }
    }
    /// Lower triangle, by rows: 00, 10, 11, 20, 21, 22.
    fn hessian(self, x: &[Number]) -> [Number; 6] {
        match self {
            Row::Bilinear => [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            Row::Trilinear => [0.0, x[2], 0.0, x[1], x[0], 0.0],
            Row::Squares => [2.0, 0.0, -2.0, 0.0, 0.0, 0.0],
        }
    }
}

/// `min c'x + ½ q‖x − t‖²` subject to `scale · g(x) − inside` in each of
/// `scale · bounds`.
#[derive(Clone)]
struct Model {
    row: Row,
    scale: Number,
    inside: Number,
    c: [Number; N],
    q: Number,
    t: [Number; N],
    bounds: Vec<(Number, Number)>,
    start: [Number; N],
    x: Vec<Number>,
}

impl TNLP for Model {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        Some(NlpInfo {
            n: N as i32,
            m: self.bounds.len() as i32,
            nnz_jac_g: (self.bounds.len() * N) as i32,
            nnz_h_lag: 6,
            index_style: IndexStyle::C,
        })
    }
    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        b.x_l.fill(-INF);
        b.x_u.fill(INF);
        for (i, (lo, hi)) in self.bounds.iter().enumerate() {
            b.g_l[i] = if lo.is_finite() {
                lo * self.scale
            } else {
                -INF
            };
            b.g_u[i] = if hi.is_finite() { hi * self.scale } else { INF };
        }
        true
    }
    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        sp.x.copy_from_slice(&self.start);
        true
    }
    fn eval_f(&mut self, x: &[Number], _: bool) -> Option<Number> {
        Some(
            (0..N)
                .map(|i| self.c[i] * x[i] + 0.5 * self.q * (x[i] - self.t[i]).powi(2))
                .sum(),
        )
    }
    fn eval_grad_f(&mut self, x: &[Number], _: bool, g: &mut [Number]) -> bool {
        for i in 0..N {
            g[i] = self.c[i] + self.q * (x[i] - self.t[i]);
        }
        true
    }
    fn eval_g(&mut self, x: &[Number], _: bool, g: &mut [Number]) -> bool {
        g.fill(self.scale * self.row.value(x) - self.inside);
        true
    }
    fn eval_jac_g(&mut self, x: Option<&[Number]>, _: bool, mode: SparsityRequest<'_>) -> bool {
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                for k in 0..self.bounds.len() * N {
                    irow[k] = (k / N) as i32;
                    jcol[k] = (k % N) as i32;
                }
            }
            SparsityRequest::Values { values } => {
                let grad = self.row.gradient(x.expect("values need a point"));
                for (k, v) in values.iter_mut().enumerate() {
                    *v = self.scale * grad[k % N];
                }
            }
        }
        true
    }
    fn eval_h(
        &mut self,
        x: Option<&[Number]>,
        _: bool,
        obj_factor: Number,
        lambda: Option<&[Number]>,
        _: bool,
        mode: SparsityRequest<'_>,
    ) -> bool {
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                irow.copy_from_slice(&[0, 1, 1, 2, 2, 2]);
                jcol.copy_from_slice(&[0, 0, 1, 0, 1, 2]);
            }
            SparsityRequest::Values { values } => {
                let h = self.row.hessian(x.expect("values need a point"));
                let y: Number = lambda.expect("values need multipliers").iter().sum();
                for (v, h) in values.iter_mut().zip(h) {
                    *v = self.scale * y * h;
                }
                for k in [0, 2, 5] {
                    values[k] += obj_factor * self.q;
                }
            }
        }
        true
    }
    fn finalize_solution(&mut self, sol: Solution<'_>, _: &IpoptData, _: &IpoptCq) {
        self.x = sol.x.to_vec();
    }
}

const SETTINGS: [Option<(&str, &str)>; 3] = [
    None,
    Some(("mu_strategy", "adaptive")),
    Some(("hessian_approximation", "limited-memory")),
];

fn solve(model: Model, setting: Option<(&str, &str)>) -> (ApplicationReturnStatus, Vec<Number>) {
    let mut app = IpoptApplication::new();
    app.options_mut()
        .set_integer_value("print_level", 0, true, false)
        .unwrap();
    app.options_mut()
        .set_integer_value("max_iter", 500, true, false)
        .unwrap();
    if let Some((k, v)) = setting {
        app.options_mut()
            .set_string_value(k, v, true, false)
            .unwrap();
    }
    app.initialize().unwrap();
    let model = Rc::new(RefCell::new(model));
    let tnlp: Rc<RefCell<dyn TNLP>> = model.clone();
    let status = app.optimize_tnlp(tnlp);
    let x = model.borrow().x.clone();
    (status, x)
}

fn success(status: ApplicationReturnStatus) -> bool {
    matches!(
        status,
        ApplicationReturnStatus::SolveSucceeded
            | ApplicationReturnStatus::SolvedToAcceptableLevel
            | ApplicationReturnStatus::FeasiblePointFound
    )
}

#[test]
fn no_contradictory_nonlinear_model_is_reported_solved() {
    let mut wrong = Vec::new();
    let mut solves = 0;
    for row in [Row::Bilinear, Row::Trilinear, Row::Squares] {
        for gap in [1e-3, 1e-2, 0.5, 2.0] {
            for start in [[1.0, 1.0, 1.0], [2.0, 1.0, 1.0], [10.0, 10.0, 1.0]] {
                for scale in [1.0, 1e3] {
                    for equality in [false, true] {
                        for sign in [1.0, -1.0] {
                            let b = 5.0;
                            let bounds = if equality {
                                vec![(b, b), (b + gap, b + gap)]
                            } else {
                                vec![(Number::NEG_INFINITY, b), (b + gap, Number::INFINITY)]
                            };
                            let model = Model {
                                row,
                                scale,
                                inside: 0.0,
                                c: [-sign, -1.0, 0.0],
                                q: 0.0,
                                t: [0.0; N],
                                bounds,
                                start,
                                x: vec![],
                            };
                            for setting in SETTINGS {
                                solves += 1;
                                let (status, x) = solve(model.clone(), setting);
                                if success(status) {
                                    let g = row.value(&x);
                                    wrong.push(format!(
                                        "{status:?}: {row:?} gap {gap} start {start:?} scale \
                                         {scale} equality {equality} sign {sign} {setting:?}: \
                                         g = {g:e} at {x:?}"
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} of {solves} solves of infeasible models succeeded:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

/// The other side of the rule. The solution is far from the start and the
/// rows' gradients there are far above their starting values, as on the
/// models above; here the data says so, and the point is feasible. It says so
/// as the row's bound, or as a constant inside a row whose bound is `0`: the
/// second is what the recorded start data is for.
#[test]
fn a_nonlinear_model_written_at_a_large_scale_is_still_solved() {
    for (row, t) in [
        (Row::Bilinear, [3e5, 2e5, 1.0]),
        (Row::Trilinear, [3e3, 2e3, 1e3]),
        (Row::Squares, [3e5, 1e5, 1.0]),
    ] {
        let b = row.value(&t);
        for inside in [false, true] {
            let (bound, inside) = if inside { (0.0, b) } else { (b, 0.0) };
            let (status, x) = solve(
                Model {
                    row,
                    scale: 1.0,
                    inside,
                    c: [0.0; N],
                    q: 1.0,
                    t: t.map(|v| 1.01 * v),
                    bounds: vec![(bound, bound)],
                    start: [20.0, 10.0, 1.0],
                    x: vec![],
                },
                None,
            );
            assert_eq!(
                status,
                ApplicationReturnStatus::SolveSucceeded,
                "{row:?} inside {inside} at {x:?}"
            );
            let g = row.value(&x);
            assert!((g / b - 1.0).abs() < 1e-9, "{row:?}: {g:e} vs {b:e}");
        }
    }
}
