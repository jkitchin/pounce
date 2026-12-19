//! gh#1394: contradictory constraints certified `Solve_Succeeded` because the
//! iterate diverged and took the primal noise floor up with it.
//!
//! The floor forgives a residual of up to `64 · eps · ‖x‖_∞` per unit of row
//! gradient. On a model with no feasible point and a direction of unbounded
//! descent `‖x‖` reached `2e15`, the floor passed the infeasibility gap, and
//! `a'x <= 5, a'x >= 7` was reported optimal at a point violating it by `2`.
//!
//! Each side of the rule has its own fixture. Data `O(1)` and a diverging
//! iterate must not be certified, whether the contradicted row has a
//! right-hand side or is homogeneous (the relative veto abstains on the
//! latter at any scale). Data that is genuinely large, with **no** variable
//! bounds to say so, must still be: there the rows alone have to account for
//! `‖x‖`. The bounded large-data family is gh#528's and gh#590's own tests.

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
            nnz_h_lag: 0,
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
        sp.x.fill(0.0);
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
            g[i] = self.k[i] + dot(&self.g[i], x);
        }
        true
    }
    fn eval_jac_g(&mut self, _: Option<&[Number]>, _: bool, mode: SparsityRequest<'_>) -> bool {
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                for k in 0..self.g.len() * N {
                    irow[k] = (k / N) as i32;
                    jcol[k] = (k % N) as i32;
                }
            }
            SparsityRequest::Values { values } => {
                values.copy_from_slice(&self.g.concat());
            }
        }
        true
    }
    fn eval_h(
        &mut self,
        _: Option<&[Number]>,
        _: bool,
        _: Number,
        _: Option<&[Number]>,
        _: bool,
        _: SparsityRequest<'_>,
    ) -> bool {
        false
    }
    fn finalize_solution(&mut self, sol: Solution<'_>, _: &IpoptData, _: &IpoptCq) {
        self.x = sol.x.to_vec();
    }
}

/// Solve under L-BFGS, the mode the issue was reported in.
fn solve(qp: Qp) -> (ApplicationReturnStatus, Vec<Number>) {
    let mut app = IpoptApplication::new();
    app.options_mut()
        .set_integer_value("print_level", 0, true, false)
        .unwrap();
    app.options_mut()
        .set_string_value("hessian_approximation", "limited-memory", true, false)
        .unwrap();
    app.initialize().unwrap();
    let qp = Rc::new(RefCell::new(qp));
    let tnlp: Rc<RefCell<dyn TNLP>> = qp.clone();
    let status = app.optimize_tnlp(tnlp);
    let x = qp.borrow().x.clone();
    (status, x)
}

fn certified(status: ApplicationReturnStatus) -> bool {
    matches!(
        status,
        ApplicationReturnStatus::SolveSucceeded
            | ApplicationReturnStatus::SolvedToAcceptableLevel
            | ApplicationReturnStatus::FeasiblePointFound
    )
}

/// The issue's model with `a'x <= hi` and `a'x >= lo`, `lo > hi`.
fn contradictory(hi: Number, lo: Number) -> Qp {
    let a = [5.0, 5.0, -9.0];
    Qp {
        p: [[0.0, 0.0, 0.0], [0.0, 1.0, 2.0], [0.0, 2.0, 4.0]],
        c: [8.0, 7.0, 3.0],
        // `h - Gx >= 0`, the form `pounce.minimize` hands over.
        g: vec![a.map(|v| -v), a],
        g_l: vec![0.0; 2],
        g_u: vec![2e19; 2],
        k: vec![hi, -lo],
        x: vec![],
    }
}

#[test]
fn contradictory_rows_are_not_certified_on_a_diverging_iterate() {
    let (status, x) = solve(contradictory(5.0, 7.0));
    assert!(!certified(status), "{status:?} at {x:?}");
}

#[test]
fn a_contradicted_homogeneous_row_is_not_certified_either() {
    for (hi, lo) in [(0.0, 2.0), (-2.0, 0.0)] {
        let (status, x) = solve(contradictory(hi, lo));
        assert!(!certified(status), "{status:?} at {x:?} for ({hi}, {lo})");
    }
}

/// Free variables, right-hand sides at `1e10`: `x = (1, 2, 3)·1e10` is the
/// only feasible point and only the rows say so — as a declared bound, or as
/// the constant of a row whose declared bound is `0`.
#[test]
fn naturally_large_rows_without_variable_bounds_still_certify() {
    let g = vec![[2.0, 1.0, 1.0], [1.0, 3.0, 1.0], [1.0, 1.0, 4.0]];
    let want = [1e10, 2e10, 3e10];
    let b: Vec<_> = g.iter().map(|r| dot(r, &want)).collect();
    for inside in [false, true] {
        let (bound, k) = if inside {
            (vec![0.0; N], b.iter().map(|b| -b).collect())
        } else {
            (b.clone(), vec![0.0; N])
        };
        let (status, x) = solve(Qp {
            p: [[0.0; N]; N],
            c: [1.0, 1.0, 1.0],
            g: g.clone(),
            g_l: bound.clone(),
            g_u: bound,
            k,
            x: vec![],
        });
        assert_eq!(status, ApplicationReturnStatus::SolveSucceeded, "{x:?}");
        for (x, w) in x.iter().zip(want) {
            assert!((x / w - 1.0).abs() < 1e-9, "{x} vs {w}");
        }
    }
}

/// Feasible inequality QPs in the `h - Gx >= 0` form: reading only the
/// declared bounds (`0`) lost these certificates while the fix was written.
#[test]
fn naturally_large_inequality_rows_still_certify() {
    let qp = |p, c: [Number; N], a: [Number; N], lo: Number, hi: Number, s: Number| Qp {
        p,
        c: c.map(|v| v * s),
        g: vec![a.map(|v| -v), a],
        g_l: vec![0.0; 2],
        g_u: vec![2e19; 2],
        k: vec![hi * s, -lo * s],
        x: vec![],
    };
    for model in [
        qp(
            [[3.0, -3.0, -1.0], [-3.0, 10.0, 1.0], [-1.0, 1.0, 2.0]],
            [-9.0, -6.0, -9.0],
            [5.0, -6.0, 7.0],
            9.0,
            11.0,
            1e8,
        ),
        qp(
            [[5.0, 2.0, -4.0], [2.0, 6.0, -2.0], [-4.0, -2.0, 5.0]],
            [-1.0, 2.0, 9.0],
            [-5.0, 7.0, 5.0],
            -2.0,
            -1.0,
            1e7,
        ),
    ] {
        let (status, x) = solve(model);
        assert_eq!(status, ApplicationReturnStatus::SolveSucceeded, "{x:?}");
    }
}
