//! The strict progress gate (`strict_progress_kappa`): a strict certificate
//! is refused while the step that reached the iterate was cut short and still
//! lowered the objective by a large fraction of `|f|`.
//!
//! The model is `1e3·(x₀ − 1)² + ½·s·(x₁² − 1.05·x₂²)` over `[−2, 2]³` from
//! `(0, 0.5, 0)`: a stiff block beside a small, indefinite one. The optimum is
//! `−2.1·s` at `x = (1, 0, ±2)`. Gradient-based scaling sizes the problem on
//! the `1e3` block, so at `s = 1e-6` the small block's gradients are under
//! `tol` long before its variables settle: without the gate the solve
//! certifies at `f = −2.003e-6`, 5% off, with `x₁ = 0.045`.
//!
//! The gate branches, so each branch has its own test:
//!
//! * refuses (`s = 1e-6`): the answer improves, and with the gate off it does
//!   not — the second half is what shows this fixture reaches the branch;
//! * does not fire on a step that was not cut short (a quadratic a full Newton
//!   step solves) — iteration count and point identical with the gate off;
//! * does not fire where the solve has settled (`s = 1e-4`) — identical;
//! * the refusal is undone when the continued run does no better: capped by
//!   `max_iter` right after the refusal, the solve must return the refused
//!   point under its original `Solve_Succeeded`.

use pounce_algorithm::application::IpoptApplication;
use pounce_common::types::Number;
use pounce_nlp::return_codes::ApplicationReturnStatus;
use pounce_nlp::tnlp::{
    BoundsInfo, IndexStyle, IpoptCq, IpoptData, NlpInfo, Solution, SparsityRequest, StartingPoint,
    TNLP,
};
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Metadata, Subscriber};

// ------------------------------------------------------------ log capture

#[derive(Clone, Default)]
struct Capture {
    lines: Arc<Mutex<Vec<String>>>,
}

struct MessageVisitor<'a>(&'a mut String);

impl Visit for MessageVisitor<'_> {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        if field.name() == "message" {
            self.0.push_str(&format!("{value:?}"));
        }
    }
}

impl Subscriber for Capture {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        metadata
            .target()
            .starts_with("pounce_algorithm::conv_check")
    }
    fn new_span(&self, _span: &Attributes<'_>) -> Id {
        Id::from_u64(1)
    }
    fn record(&self, _span: &Id, _values: &Record<'_>) {}
    fn record_follows_from(&self, _span: &Id, _follows: &Id) {}
    fn event(&self, event: &Event<'_>) {
        let mut msg = String::new();
        event.record(&mut MessageVisitor(&mut msg));
        self.lines.lock().unwrap().push(msg);
    }
    fn enter(&self, _span: &Id) {}
    fn exit(&self, _span: &Id) {}
}

/// Substring of the gate's refusal line in `conv_check/opt_error.rs`.
const REFUSAL: &str = "the last step was cut short of its target";

struct Outcome {
    status: ApplicationReturnStatus,
    x: Vec<Number>,
    obj: Number,
    iters: i32,
    refused: bool,
}

fn solve<T: TNLP + Reported + 'static>(
    tnlp: T,
    kappa: Option<Number>,
    max_iter: Option<i32>,
) -> Outcome {
    let capture = Capture::default();
    let tnlp = Rc::new(RefCell::new(tnlp));
    let (status, iters) = tracing::subscriber::with_default(capture.clone(), || {
        let mut app = IpoptApplication::new();
        let o = app.options_mut();
        o.set_integer_value("print_level", 0, true, false).unwrap();
        if let Some(k) = kappa {
            o.set_numeric_value("strict_progress_kappa", k, true, false)
                .unwrap();
        }
        if let Some(m) = max_iter {
            o.set_integer_value("max_iter", m, true, false).unwrap();
        }
        app.initialize().expect("initialize");
        let as_dyn: Rc<RefCell<dyn TNLP>> = tnlp.clone();
        let status = app.optimize_tnlp(as_dyn);
        (status, app.statistics().iteration_count)
    });
    let lines = capture.lines.lock().unwrap().clone();
    let (x, obj) = tnlp.borrow().reported();
    Outcome {
        status,
        x,
        obj,
        iters,
        refused: lines.iter().any(|l| l.contains(REFUSAL)),
    }
}

trait Reported {
    fn reported(&self) -> (Vec<Number>, Number);
}

// ------------------------------------------------------------- test models

/// `1e3·(x₀ − 1)² + ½·s·(x₁² − 1.05·x₂²)` over `[−2, 2]³`.
struct MixedScale {
    s: Number,
    x: Vec<Number>,
    obj: Number,
}

impl MixedScale {
    fn new(s: Number) -> Self {
        Self {
            s,
            x: Vec::new(),
            obj: Number::NAN,
        }
    }
}

impl Reported for MixedScale {
    fn reported(&self) -> (Vec<Number>, Number) {
        (self.x.clone(), self.obj)
    }
}

impl TNLP for MixedScale {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        Some(NlpInfo {
            n: 3,
            m: 0,
            nnz_jac_g: 0,
            nnz_h_lag: 3,
            index_style: IndexStyle::C,
        })
    }
    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        b.x_l.copy_from_slice(&[-2.0; 3]);
        b.x_u.copy_from_slice(&[2.0; 3]);
        true
    }
    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        sp.x.copy_from_slice(&[0.0, 0.5, 0.0]);
        true
    }
    fn eval_f(&mut self, x: &[Number], _new_x: bool) -> Option<Number> {
        Some(1e3 * (x[0] - 1.0) * (x[0] - 1.0) + 0.5 * self.s * (x[1] * x[1] - 1.05 * x[2] * x[2]))
    }
    fn eval_grad_f(&mut self, x: &[Number], _new_x: bool, g: &mut [Number]) -> bool {
        g[0] = 2e3 * (x[0] - 1.0);
        g[1] = self.s * x[1];
        g[2] = -1.05 * self.s * x[2];
        true
    }
    fn eval_g(&mut self, _x: &[Number], _new_x: bool, _g: &mut [Number]) -> bool {
        true
    }
    fn eval_jac_g(
        &mut self,
        _x: Option<&[Number]>,
        _new_x: bool,
        _mode: SparsityRequest<'_>,
    ) -> bool {
        true
    }
    fn eval_h(
        &mut self,
        _x: Option<&[Number]>,
        _new_x: bool,
        obj_factor: Number,
        _lambda: Option<&[Number]>,
        _new_lambda: bool,
        mode: SparsityRequest<'_>,
    ) -> bool {
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                irow.copy_from_slice(&[0, 1, 2]);
                jcol.copy_from_slice(&[0, 1, 2]);
            }
            SparsityRequest::Values { values } => {
                values[0] = 2e3 * obj_factor;
                values[1] = self.s * obj_factor;
                values[2] = -1.05 * self.s * obj_factor;
            }
        }
        true
    }
    fn finalize_solution(&mut self, sol: Solution<'_>, _d: &IpoptData, _q: &IpoptCq) {
        self.x = sol.x.to_vec();
        self.obj = sol.obj_value;
    }
}

/// `(x₀ − 1)² + (x₁ + 2)²`, unconstrained from `(3, 3)`: one full Newton
/// step lands on the answer.
struct FullStep {
    x: Vec<Number>,
    obj: Number,
}

impl Reported for FullStep {
    fn reported(&self) -> (Vec<Number>, Number) {
        (self.x.clone(), self.obj)
    }
}

impl TNLP for FullStep {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        Some(NlpInfo {
            n: 2,
            m: 0,
            nnz_jac_g: 0,
            nnz_h_lag: 2,
            index_style: IndexStyle::C,
        })
    }
    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        b.x_l.copy_from_slice(&[-1.0e19; 2]);
        b.x_u.copy_from_slice(&[1.0e19; 2]);
        true
    }
    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        sp.x.copy_from_slice(&[3.0, 3.0]);
        true
    }
    fn eval_f(&mut self, x: &[Number], _new_x: bool) -> Option<Number> {
        Some((x[0] - 1.0).powi(2) + (x[1] + 2.0).powi(2))
    }
    fn eval_grad_f(&mut self, x: &[Number], _new_x: bool, g: &mut [Number]) -> bool {
        g[0] = 2.0 * (x[0] - 1.0);
        g[1] = 2.0 * (x[1] + 2.0);
        true
    }
    fn eval_g(&mut self, _x: &[Number], _new_x: bool, _g: &mut [Number]) -> bool {
        true
    }
    fn eval_jac_g(
        &mut self,
        _x: Option<&[Number]>,
        _new_x: bool,
        _mode: SparsityRequest<'_>,
    ) -> bool {
        true
    }
    fn eval_h(
        &mut self,
        _x: Option<&[Number]>,
        _new_x: bool,
        obj_factor: Number,
        _lambda: Option<&[Number]>,
        _new_lambda: bool,
        mode: SparsityRequest<'_>,
    ) -> bool {
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                irow.copy_from_slice(&[0, 1]);
                jcol.copy_from_slice(&[0, 1]);
            }
            SparsityRequest::Values { values } => {
                values[0] = 2.0 * obj_factor;
                values[1] = 2.0 * obj_factor;
            }
        }
        true
    }
    fn finalize_solution(&mut self, sol: Solution<'_>, _d: &IpoptData, _q: &IpoptCq) {
        self.x = sol.x.to_vec();
        self.obj = sol.obj_value;
    }
}

fn rel_err(obj: Number, s: Number) -> Number {
    let opt = -2.1 * s;
    (obj - opt).abs() / opt.abs()
}

// ------------------------------------------------------------------- tests

#[test]
fn a_mixed_scale_certificate_is_refused_and_the_answer_improves() {
    let on = solve(MixedScale::new(1e-6), None, None);
    let off = solve(MixedScale::new(1e-6), Some(0.0), None);

    // Without the gate: the fixture must actually reach the defect, or the
    // half below says nothing.
    assert_eq!(off.status, ApplicationReturnStatus::SolveSucceeded);
    assert!(!off.refused);
    assert!(
        rel_err(off.obj, 1e-6) > 1e-2 && off.x[1].abs() > 1e-2,
        "gate off: expected the 5%-off certificate, got f = {:e}, x = {:?}",
        off.obj,
        off.x
    );

    assert_eq!(on.status, ApplicationReturnStatus::SolveSucceeded);
    assert!(on.refused, "the gate must refuse on this model");
    assert!(
        rel_err(on.obj, 1e-6) < 1e-3,
        "f = {:e} (optimum -2.1e-6), x = {:?}",
        on.obj,
        on.x
    );
    assert!(on.x[1].abs() < 1e-2, "x = {:?}", on.x);
    assert!((on.x[2].abs() - 2.0).abs() < 1e-3, "x = {:?}", on.x);
    assert!(
        on.iters <= off.iters + 5,
        "the refusal should cost a few iterations: {} vs {}",
        on.iters,
        off.iters
    );
}

#[test]
fn a_full_newton_step_is_never_refused() {
    let on = solve(
        FullStep {
            x: vec![],
            obj: 0.0,
        },
        None,
        None,
    );
    let off = solve(
        FullStep {
            x: vec![],
            obj: 0.0,
        },
        Some(0.0),
        None,
    );
    assert_eq!(on.status, ApplicationReturnStatus::SolveSucceeded);
    assert!(!on.refused);
    assert_eq!(on.iters, off.iters);
    assert_eq!(on.x, off.x);
    assert!((on.x[0] - 1.0).abs() < 1e-8 && (on.x[1] + 2.0).abs() < 1e-8);
}

#[test]
fn a_settled_mixed_scale_solve_is_not_refused() {
    let on = solve(MixedScale::new(1e-4), None, None);
    let off = solve(MixedScale::new(1e-4), Some(0.0), None);
    assert_eq!(on.status, ApplicationReturnStatus::SolveSucceeded);
    assert!(!on.refused);
    assert_eq!(on.iters, off.iters);
    assert_eq!(on.x, off.x);
    assert!(rel_err(on.obj, 1e-4) < 1e-3, "f = {:e}", on.obj);
}

#[test]
fn a_refusal_the_continued_run_cannot_improve_on_is_undone() {
    // Where the gate-off solve certifies is where the refusal happens.
    let off = solve(MixedScale::new(1e-6), Some(0.0), None);
    let capped = solve(MixedScale::new(1e-6), None, Some(off.iters));
    assert!(capped.refused, "the refusal must happen inside the cap");
    assert_eq!(
        capped.status,
        ApplicationReturnStatus::SolveSucceeded,
        "a run cut off right after the refusal must hand back the refused \
         certificate, not MaxIterationsExceeded"
    );
    assert_eq!(capped.x, off.x, "the refused point itself must come back");
    assert_eq!(capped.obj, off.obj);
}
