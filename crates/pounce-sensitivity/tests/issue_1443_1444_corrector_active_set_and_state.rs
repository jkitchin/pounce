//! Two ways a correction went wrong without saying so.
//!
//! **gh#1443: a bound the step holds has to stay held.** The corrector's
//! barrier diagonal is `z / s` with the step's own multipliers. A step that
//! holds a bound can still extrapolate its multiplier through zero, and the
//! floor that follows left the bound with no stiffness: the iterations
//! walked the variable off it while the residual fell. [`Model::Held`] is
//! that case, and its truth holds the bound too.
//!
//! The other side of the rule, a bound whose multiplier goes negative
//! because it really does release, looks the same to the corrector. It is
//! pinned by `corrector.rs`'s
//! `a_release_the_step_hides_is_left_to_the_releasing_modes`.
//!
//! **gh#1444: a correction leaves nothing behind.** [`Model::Concave`] is
//! predicted onto a point of negative curvature, so the corrector's
//! operator needs an inertia correction. The handler's memory of it seeded
//! the next call, and the held factor was reported as perturbed.

use std::cell::RefCell;
use std::rc::Rc;

use pounce_algorithm::application::IpoptApplication;
use pounce_common::types::{Index, Number};
use pounce_nlp::TNLP;
use pounce_nlp::return_codes::ApplicationReturnStatus;
use pounce_nlp::tnlp::{
    BoundsInfo, IndexStyle, IpoptCq, IpoptData, NlpInfo, ScalingRequest, Solution, SparsityRequest,
    StartingPoint,
};
use pounce_sensitivity::Solver;

/// Coupling between the two variables.
const C: Number = 0.5;
/// `x1`'s linear cost per unit of the parameter.
const A1: Number = 1.5;
/// `x2`'s linear cost per unit of the parameter in [`Model::Concave`].
const B: Number = 0.8;
/// `x2`'s linear cost in [`Model::Held`], `B0 + B1 p`.
const B0: Number = -0.5;
const B1: Number = 2.15;

#[derive(Clone, Copy, PartialEq)]
enum Model {
    /// ```text
    /// min (1 + x1) ln(1 + x1) - x1 + ½ x2² + C x1 x2 - A1 p x1 - (B0 + B1 p) x2
    /// s.t. p = 0,   x1 >= -0.9,   0 <= x2 <= 10
    /// ```
    ///
    /// With `x2` held, `ln(1 + x1) = A1 p`, so at `p = 1` the plain step
    /// puts `x1` at 1.5 and the solution is `e^1.5 - 1 = 3.48`. `x2`'s
    /// multiplier is `C x1 - B0 - B1 p`: `0.5` at the base, `-0.9` where the
    /// step extrapolates it, and `+0.09` at the solution. So the step's
    /// multiplier says release, and the bound is in fact active.
    Held,
    /// ```text
    /// min -cos(x1) + ½ x2² + ¼ x2⁴ - p x1 - B p x2     s.t. p = 0
    /// ```
    ///
    /// Curvature 1 in `x1` at the base and `cos(2.5) = -0.80` where the
    /// plain step for `p = 2.5` lands. `x2` is there so that a correction is
    /// accepted: its residual is the largest, and an iteration reduces it by
    /// an amount that depends on the inertia correction. With `x1` alone
    /// every iteration raises the residual, the step comes back unchanged,
    /// and two calls agree whatever the first one left behind.
    Concave,
}

struct Tiny {
    model: Model,
    x_scaling: Option<[Number; 3]>,
}

impl TNLP for Tiny {
    fn get_scaling_parameters(&mut self, req: ScalingRequest<'_>) -> bool {
        let Some(d) = self.x_scaling else {
            return false;
        };
        *req.obj_scaling = 1.0;
        *req.use_x_scaling = true;
        req.x_scaling.copy_from_slice(&d);
        *req.use_g_scaling = false;
        true
    }

    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        Some(NlpInfo {
            n: 3,
            m: 1,
            nnz_jac_g: 1,
            nnz_h_lag: 5,
            index_style: IndexStyle::C,
        })
    }

    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        let inf = 1.0e19;
        let (l, u) = match self.model {
            Model::Held => ([-0.9, 0.0, -inf], [inf, 10.0, inf]),
            Model::Concave => ([-inf; 3], [inf; 3]),
        };
        b.x_l.copy_from_slice(&l);
        b.x_u.copy_from_slice(&u);
        b.g_l[0] = 0.0;
        b.g_u[0] = 0.0;
        true
    }

    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        sp.x.copy_from_slice(&[0.2, 0.2, 0.0]);
        true
    }

    fn eval_f(&mut self, x: &[Number], _new_x: bool) -> Option<Number> {
        let (x1, x2, p) = (x[0], x[1], x[2]);
        Some(match self.model {
            Model::Held => {
                (1.0 + x1) * (1.0 + x1).ln() - x1 + 0.5 * x2 * x2 + C * x1 * x2
                    - A1 * p * x1
                    - (B0 + B1 * p) * x2
            }
            Model::Concave => -x1.cos() + 0.5 * x2 * x2 + 0.25 * x2.powi(4) - p * x1 - B * p * x2,
        })
    }

    fn eval_grad_f(&mut self, x: &[Number], _new_x: bool, g: &mut [Number]) -> bool {
        let (x1, x2, p) = (x[0], x[1], x[2]);
        g.copy_from_slice(&match self.model {
            Model::Held => [
                (1.0 + x1).ln() + C * x2 - A1 * p,
                x2 + C * x1 - (B0 + B1 * p),
                -A1 * x1 - B1 * x2,
            ],
            Model::Concave => [x1.sin() - p, x2 + x2.powi(3) - B * p, -x1 - B * x2],
        });
        true
    }

    fn eval_g(&mut self, x: &[Number], _new_x: bool, g: &mut [Number]) -> bool {
        g[0] = x[2];
        true
    }

    fn eval_jac_g(&mut self, _x: Option<&[Number]>, _nx: bool, mode: SparsityRequest<'_>) -> bool {
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                irow[0] = 0;
                jcol[0] = 2;
            }
            SparsityRequest::Values { values } => values[0] = 1.0,
        }
        true
    }

    fn eval_h(
        &mut self,
        x: Option<&[Number]>,
        _new_x: bool,
        obj_factor: Number,
        _lambda: Option<&[Number]>,
        _new_lambda: bool,
        mode: SparsityRequest<'_>,
    ) -> bool {
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                let rs: [Index; 5] = [0, 1, 1, 2, 2];
                let cs: [Index; 5] = [0, 1, 0, 0, 1];
                irow.copy_from_slice(&rs);
                jcol.copy_from_slice(&cs);
            }
            SparsityRequest::Values { values } => {
                let x = x.expect("the Hessian is evaluated at a point");
                let (x1, x2) = (x[0], x[1]);
                let h = match self.model {
                    Model::Held => [1.0 / (1.0 + x1), 1.0, C, -A1, -B1],
                    Model::Concave => [x1.cos(), 1.0 + 3.0 * x2 * x2, 0.0, -1.0, -B],
                };
                for (v, e) in values.iter_mut().zip(h) {
                    *v = obj_factor * e;
                }
            }
        }
        true
    }

    fn finalize_solution(&mut self, _s: Solution<'_>, _d: &IpoptData, _q: &IpoptCq) {}
}

fn solved(model: Model, x_scaling: Option<[Number; 3]>) -> Solver {
    let mut app = IpoptApplication::new();
    let o = app.options_mut();
    o.set_integer_value("print_level", 0, true, false).unwrap();
    o.set_string_value("sb", "yes", true, false).unwrap();
    o.set_numeric_value("tol", 1e-10, true, false).unwrap();
    o.set_numeric_value("bound_relax_factor", 0.0, true, false)
        .unwrap();
    if x_scaling.is_some() {
        o.set_string_value("nlp_scaling_method", "user-scaling", true, false)
            .unwrap();
    }
    app.initialize().unwrap();
    let tnlp: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(Tiny { model, x_scaling }));
    let mut solver = Solver::new(app, tnlp);
    let status = solver.solve();
    assert!(
        matches!(status, ApplicationReturnStatus::SolveSucceeded),
        "base solve failed: {status:?}",
    );
    solver
}

/// The bound the step holds stays held at every budget, and the correction
/// closes the curvature the step missed. Run in the model's units and under
/// a change of variables, since the rule compares multipliers.
#[test]
fn a_bound_the_step_holds_stays_held() {
    for x_scaling in [None, Some([3.0, 1.0e3, 0.2])] {
        let s = solved(Model::Held, x_scaling);
        let base = s.converged().expect("converged").x.clone();
        let step = s.parametric_step_full(&[0], &[1.0]).expect("plain step");
        let truth = A1.exp() - 1.0;

        // the branch this fixture is for: `x2` held by the step and by the
        // solution, with a multiplier the step carries through zero
        assert!(base[1].abs() < 1e-6 && (base[1] + step[1]).abs() < 1e-6);
        let z = |x1: Number| C * x1 - B0 - B1;
        assert!(z(base[0] + step[0]) < -0.5 && z(truth) > 0.05);

        let plain = (base[0] + step[0] - truth).abs();
        for budget in [1, 2, 4, 8, 16] {
            let (out, rep) = s
                .correct_step(&[0], &[1.0], &step, budget)
                .expect("corrector");
            let (x1, x2) = (base[0] + out[0], base[1] + out[1]);
            assert!(
                x2.abs() < 1e-6,
                "scaling {x_scaling:?}, budget {budget}: the step and the solution both \
                 hold x2 at 0, the correction put it at {x2} ({rep:?})",
            );
            assert!(
                (x1 - truth).abs() < plain / 2.0,
                "scaling {x_scaling:?}, budget {budget}: x1 {x1}, solution {truth}, plain \
                 step off by {plain} ({rep:?})",
            );
        }
        let (out, _) = s.correct_step(&[0], &[1.0], &step, 60).expect("corrector");
        assert!(
            (base[0] + out[0] - truth).abs() < 1e-6,
            "with the right active set the iterations reach the solution: {} vs {truth}",
            base[0] + out[0],
        );
    }
}

/// The same correction twice on one held solve is the same correction, and
/// neither the factor's reported perturbation nor a later step notices it
/// ran.
#[test]
fn a_correction_leaves_no_inertia_state_behind() {
    let s = solved(Model::Concave, None);
    let dp = 2.5;
    let step = s.parametric_step_full(&[0], &[dp]).expect("plain step");
    let before = s.kkt_perturbations().expect("perturbations");
    assert_eq!(before, [0.0; 4], "the base point is convex");

    let first = s.correct_step(&[0], &[dp], &step, 1).expect("corrector");
    // The branch this fixture is for: the operator was corrected. With the
    // exact curvature the first direction would be the Newton one, which
    // points the other way in x1. Strict, so the correction was accepted.
    let x1 = step[0];
    let newton = -(x1.sin() - dp) / x1.cos();
    assert!(
        newton < 0.0 && first.0[0] > x1,
        "the predicted point should need an inertia correction: Newton moves x1 by \
         {newton}, the corrector by {}",
        first.0[0] - x1,
    );

    for call in 2..=4 {
        let again = s.correct_step(&[0], &[dp], &step, 1).expect("corrector");
        assert_eq!(first, again, "call {call} differs from the first");
        assert_eq!(
            s.kkt_perturbations().expect("perturbations"),
            before,
            "call {call} left its own perturbation reported as the held factor's",
        );
    }
    let after = s.parametric_step_full(&[0], &[dp]).expect("plain step");
    assert_eq!(step, after, "the plain step moved after a correction");
}
