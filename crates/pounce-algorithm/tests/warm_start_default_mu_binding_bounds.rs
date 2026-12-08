//! gh#1308 review: a warm start from a converged answer, with `mu_init`
//! left at its default, must not overwrite the multipliers stationarity
//! implies at binding bounds with `mu_init / slack`.
//!
//! The model has the shape the review describes: three variables, one
//! active upper bound, one active lower bound and one active nonlinear
//! inequality.
//!
//! ```text
//! max -(x1-3)^2 - (x2+2)^2 - (x3-2)^2
//!  s.t. x1^2 + x3^2 <= 2,  x1 <= 1,  x2 >= 0
//! ```
//!
//! Optimum `(1, 0, 1)` with `y = 1`, `z_L(x2) = 4`, `z_U(x1) = 2`. It is
//! posed both as a maximization through `obj_scaling_factor = -1` (how
//! Pounce.jl's NLPModels front end maximizes) and as the minimization of
//! the negation.
//!
//! Before the fix, the slack multiplier of the inequality (which no API can
//! seed) was rebuilt as `0.1 / 0.002 = 50` against its stationary `1`, and
//! with a zero `z` the bound multipliers came back as `0.1 / 0.001 = 100`
//! against 4 and 2. The restart started at `inf_du` 49 (true `z`) or 98
//! (zero `z`) and took 6 and 5 iterations; it now starts stationary and
//! takes 4 either way.
//!
//! The rule branches on whether the caller set `mu_init`, so both branches
//! have a test: an explicit `mu_init = 0.1` still fills from the barrier
//! (the complementarity driver depends on it), and the default does not.

use pounce_algorithm::application::IpoptApplication;
use pounce_algorithm::init::warm_start::WarmStartDiagnostics;
use pounce_common::types::Number;
use pounce_nlp::return_codes::ApplicationReturnStatus;
use pounce_nlp::tnlp::{
    BoundsInfo, IndexStyle, IpoptCq, IpoptData, NlpInfo, Solution, SparsityRequest, StartingPoint,
    TNLP,
};
use std::cell::RefCell;
use std::rc::Rc;

#[derive(Clone, Debug)]
struct Seed {
    x: Vec<Number>,
    lambda: Vec<Number>,
    z_l: Vec<Number>,
    z_u: Vec<Number>,
}

struct Model {
    /// `+1`: maximize under `obj_scaling_factor = -1`; `-1`: minimize the
    /// negation.
    sign: Number,
    start: Option<Seed>,
    out: Option<Seed>,
}

impl TNLP for Model {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        Some(NlpInfo {
            n: 3,
            m: 1,
            nnz_jac_g: 2,
            nnz_h_lag: 3,
            index_style: IndexStyle::C,
        })
    }

    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        b.x_l.copy_from_slice(&[-1e19, 0.0, -1e19]);
        b.x_u.copy_from_slice(&[1.0, 1e19, 1e19]);
        b.g_l.copy_from_slice(&[-1e19]);
        b.g_u.copy_from_slice(&[2.0]);
        true
    }

    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        match &self.start {
            None => {
                if sp.init_x {
                    sp.x.fill(0.0);
                }
            }
            Some(s) => {
                if sp.init_x {
                    sp.x.copy_from_slice(&s.x);
                }
                if sp.init_lambda {
                    sp.lambda.copy_from_slice(&s.lambda);
                }
                if sp.init_z {
                    sp.z_l.copy_from_slice(&s.z_l);
                    sp.z_u.copy_from_slice(&s.z_u);
                }
            }
        }
        true
    }

    fn eval_f(&mut self, x: &[Number], _new_x: bool) -> Option<Number> {
        let q = (x[0] - 3.0).powi(2) + (x[1] + 2.0).powi(2) + (x[2] - 2.0).powi(2);
        Some(-self.sign * q)
    }

    fn eval_grad_f(&mut self, x: &[Number], _new_x: bool, g: &mut [Number]) -> bool {
        g[0] = -self.sign * 2.0 * (x[0] - 3.0);
        g[1] = -self.sign * 2.0 * (x[1] + 2.0);
        g[2] = -self.sign * 2.0 * (x[2] - 2.0);
        true
    }

    fn eval_g(&mut self, x: &[Number], _new_x: bool, g: &mut [Number]) -> bool {
        g[0] = x[0] * x[0] + x[2] * x[2];
        true
    }

    fn eval_jac_g(
        &mut self,
        x: Option<&[Number]>,
        _new_x: bool,
        mode: SparsityRequest<'_>,
    ) -> bool {
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                irow.copy_from_slice(&[0, 0]);
                jcol.copy_from_slice(&[0, 2]);
            }
            SparsityRequest::Values { values } => {
                let Some(x) = x else { return false };
                values.copy_from_slice(&[2.0 * x[0], 2.0 * x[2]]);
            }
        }
        true
    }

    fn eval_h(
        &mut self,
        _x: Option<&[Number]>,
        _new_x: bool,
        obj_factor: Number,
        lambda: Option<&[Number]>,
        _new_lambda: bool,
        mode: SparsityRequest<'_>,
    ) -> bool {
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                irow.copy_from_slice(&[0, 1, 2]);
                jcol.copy_from_slice(&[0, 1, 2]);
            }
            SparsityRequest::Values { values } => {
                let Some(l) = lambda else { return false };
                let h = -self.sign * 2.0 * obj_factor;
                values.copy_from_slice(&[h + 2.0 * l[0], h, h + 2.0 * l[0]]);
            }
        }
        true
    }

    fn finalize_solution(&mut self, s: Solution<'_>, _d: &IpoptData, _q: &IpoptCq) {
        self.out = Some(Seed {
            x: s.x.to_vec(),
            lambda: s.lambda.to_vec(),
            z_l: s.z_l.to_vec(),
            z_u: s.z_u.to_vec(),
        });
    }
}

fn solve(
    sign: Number,
    start: Option<Seed>,
    mu_init: Option<Number>,
) -> (i32, Option<Seed>, Option<WarmStartDiagnostics>) {
    let mut app = IpoptApplication::new();
    let o = app.options_mut();
    o.set_integer_value("print_level", 0, true, false).unwrap();
    o.set_numeric_value("tol", 1e-10, true, false).unwrap();
    if sign > 0.0 {
        o.set_numeric_value("obj_scaling_factor", -1.0, true, false)
            .unwrap();
    }
    if start.is_some() {
        o.set_string_value("warm_start_init_point", "yes", true, false)
            .unwrap();
    }
    if let Some(mu) = mu_init {
        o.set_numeric_value("mu_init", mu, true, false).unwrap();
    }
    app.initialize().unwrap();
    let m = Rc::new(RefCell::new(Model {
        sign,
        start,
        out: None,
    }));
    let status = app.optimize_tnlp(Rc::clone(&m) as Rc<RefCell<dyn TNLP>>);
    assert!(
        matches!(status, ApplicationReturnStatus::SolveSucceeded),
        "{status:?}"
    );
    let out = m.borrow().out.clone();
    (
        app.statistics().iteration_count,
        out,
        app.warm_start_diagnostics(),
    )
}

fn cold(sign: Number) -> (i32, Seed) {
    let (it, out, _) = solve(sign, None, None);
    let s = out.unwrap();
    assert!(
        (s.x[0] - 1.0).abs() < 1e-6 && s.x[1].abs() < 1e-6,
        "x = {:?}",
        s.x
    );
    assert!((s.lambda[0].abs() - 1.0).abs() < 1e-6, "y = {:?}", s.lambda);
    (it, s)
}

#[test]
fn default_mu_init_keeps_the_stationary_multipliers_at_binding_bounds() {
    for sign in [1.0, -1.0] {
        let (it_cold, seed) = cold(sign);
        let (it, _, d) = solve(sign, Some(seed.clone()), None);
        let d = d.unwrap();
        let zero = Seed {
            z_l: vec![0.0; 3],
            z_u: vec![0.0; 3],
            ..seed.clone()
        };
        let (it_zero, _, d_zero) = solve(sign, Some(zero), None);
        let d_zero = d_zero.unwrap();
        eprintln!(
            "sense {sign}: cold={it_cold} true z={it} (inf_du {:e}) zero z={it_zero} (inf_du {:e})",
            d.dual_residual, d_zero.dual_residual
        );
        // Before: 49 (v_U = 50 against y_d = 1) and 98 (z = 100 against 4, 2).
        assert!(
            d.dual_residual < 1e-2,
            "true z: inf_du {:e}",
            d.dual_residual
        );
        assert!(
            d_zero.dual_residual < 1e-2,
            "zero z: inf_du {:e}",
            d_zero.dual_residual
        );
        assert!(it <= 4, "true z: {it} iterations, was 6");
        assert!(it_zero <= 4, "zero z: {it_zero} iterations, was 5");
        assert!(it < it_cold && it_zero < it_cold);
    }
}

/// The other branch: a caller who sets `mu_init` keeps the barrier fill,
/// even at the default's value. The complementarity driver relies on it
/// (its warm stages restart at an explicit `mu_init`, and taking the
/// stationary targets there moved its answers and statuses).
#[test]
fn an_explicit_mu_init_still_fills_from_the_barrier() {
    let (_, seed) = cold(-1.0);
    let (_, _, d) = solve(-1.0, Some(seed), Some(0.1));
    let d = d.unwrap();
    assert!(
        (d.dual_residual - 49.0).abs() < 0.1,
        "explicit mu_init = 0.1 fills v_U = 0.1 / 0.002 = 50 against y_d = 1, \
         inf_du {:e}",
        d.dual_residual
    );
}
