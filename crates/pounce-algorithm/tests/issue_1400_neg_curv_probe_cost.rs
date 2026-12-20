//! gh#1400 — the gh#797 negative-curvature probe must not spend its whole
//! inverse-iteration budget at a point whose reduced Hessian is merely
//! singular.
//!
//! On a 107k-variable, mostly linear model the probe's ladder fixed the
//! inertia at its very first rung (`δ_x = 1e-8`) and then ran twenty refined
//! back-solves — 2.3–4 s after a 24-iteration solve — converging to curvature
//! exactly 0 and declining. A first-rung success brackets `|λ_min|` at or
//! below `1e-8`, inside the factorization's noise, so the probe now declines
//! there for the price of two factorizations.
//!
//! The rule branches on which rung fixes the inertia, so there is one model
//! per branch:
//!
//! * [`SingularDirection`]: `min (x₀ − 1)²` with `x₁` free and absent from
//!   the objective. `W = diag(2, 0)` is singular, nothing is indefinite, and
//!   the first rung fixes the inertia. The probe must decline via the gh#1400
//!   branch, never reaching the inverse iteration.
//! * [`Saddle`]: `min ½(x₀² − 1.05·x₁²)` over `[−2, 2]²` from the origin, the
//!   gh#797 case whose `|λ_min|` is far above the first rung and whose
//!   inverse iteration converges slowly (spectral ratio near one). The probe
//!   must still find the direction and the solve must leave the saddle — the
//!   evidence that neither the first-rung decline nor the stagnation stop
//!   cuts a genuine escape short.
//!
//! The probe's verdict is read from its own `pounce::kkt` debug lines through
//! a minimal capturing subscriber, because both branches return the same
//! status at the singular point; only the route differs.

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
        metadata.target() == "pounce::kkt" || metadata.target() == "pounce::algorithm"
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

fn solve_capturing<T: TNLP + 'static>(
    tnlp: T,
) -> (ApplicationReturnStatus, Rc<RefCell<T>>, Vec<String>) {
    let capture = Capture::default();
    let tnlp = Rc::new(RefCell::new(tnlp));
    let status = tracing::subscriber::with_default(capture.clone(), || {
        let mut app = IpoptApplication::new();
        app.options_mut()
            .set_integer_value("print_level", 0, true, false)
            .unwrap();
        app.initialize().expect("initialize");
        let as_dyn: Rc<RefCell<dyn TNLP>> = tnlp.clone();
        app.optimize_tnlp(as_dyn)
    });
    let lines = capture.lines.lock().unwrap().clone();
    (status, tnlp, lines)
}

// ------------------------------------------------------------- test models

/// `min (x₀ − 1)²`, `x₁` free and absent: a singular, not indefinite, `W`.
struct SingularDirection {
    /// Objective scale `c`: `W = diag(2c, 0)`.
    c: Number,
    x: Vec<Number>,
}

impl SingularDirection {
    fn new(c: Number) -> Self {
        Self { c, x: Vec::new() }
    }
}

impl TNLP for SingularDirection {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        Some(NlpInfo {
            n: 2,
            m: 0,
            nnz_jac_g: 0,
            nnz_h_lag: 1,
            index_style: IndexStyle::C,
        })
    }
    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        b.x_l.copy_from_slice(&[-1.0e19, -1.0e19]);
        b.x_u.copy_from_slice(&[1.0e19, 1.0e19]);
        true
    }
    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        sp.x.copy_from_slice(&[3.0, 0.5]);
        true
    }
    fn eval_f(&mut self, x: &[Number], _new_x: bool) -> Option<Number> {
        Some(self.c * (x[0] - 1.0) * (x[0] - 1.0))
    }
    fn eval_grad_f(&mut self, x: &[Number], _new_x: bool, g: &mut [Number]) -> bool {
        g[0] = 2.0 * self.c * (x[0] - 1.0);
        g[1] = 0.0;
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
                irow[0] = 0;
                jcol[0] = 0;
            }
            SparsityRequest::Values { values } => values[0] = 2.0 * self.c * obj_factor,
        }
        true
    }
    fn finalize_solution(&mut self, sol: Solution<'_>, _d: &IpoptData, _q: &IpoptCq) {
        self.x = sol.x.to_vec();
    }
}

/// `min ½(x₀² − 1.05·x₁²)` over `[−2, 2]²` from the origin (gh#797's slow
/// inverse-iteration case).
struct Saddle {
    /// Objective scale `c`: `W = c·diag(1, −1.05)`, box `±2/√c`.
    c: Number,
    obj: Number,
}

impl Saddle {
    fn new(c: Number) -> Self {
        Self { c, obj: 0.0 }
    }
}

impl TNLP for Saddle {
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
        // `±2/√c`: the same model in units `X = x/√c`, so the box minimum is
        // −2.1 at every scale and the barrier's `Σ` scales with `W`.
        let r = 2.0 / self.c.sqrt();
        b.x_l.copy_from_slice(&[-r, -r]);
        b.x_u.copy_from_slice(&[r, r]);
        true
    }
    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        sp.x.copy_from_slice(&[0.0, 0.0]);
        true
    }
    fn eval_f(&mut self, x: &[Number], _new_x: bool) -> Option<Number> {
        Some(0.5 * self.c * (x[0] * x[0] - 1.05 * x[1] * x[1]))
    }
    fn eval_grad_f(&mut self, x: &[Number], _new_x: bool, g: &mut [Number]) -> bool {
        g[0] = self.c * x[0];
        g[1] = -1.05 * self.c * x[1];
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
                values[0] = self.c * obj_factor;
                values[1] = -1.05 * self.c * obj_factor;
            }
        }
        true
    }
    fn finalize_solution(&mut self, sol: Solution<'_>, _d: &IpoptData, _q: &IpoptCq) {
        self.obj = sol.obj_value;
    }
}

// ------------------------------------------------------------------- tests

// The assertions match substrings of the probe's `pounce::kkt` debug lines in
// `pd_full_space_solver.rs` (each is marked there). Both routes return the
// same status, so the log is the only place the route shows. The positive
// assertions are what keep a reworded line from passing silently: every test
// requires the line of the route it expects to be present.
const FIRST_RUNG_DECLINE: &str = "(the ladder's first rung) fixed the inertia";
const INVERSE_ITERATION_DECLINE: &str = "inverse iterations produced no direction";
const ESCAPE_TAKEN: &str = "escaping along it";

fn mentions(lines: &[String], needle: &str) -> bool {
    lines.iter().any(|l| l.contains(needle))
}

/// The step count the inverse-iteration decline reports: `… but {N} inverse
/// iterations produced no direction …`.
fn inverse_iterations_run(lines: &[String]) -> Option<usize> {
    let line = lines
        .iter()
        .find(|l| l.contains(INVERSE_ITERATION_DECLINE))?;
    let head = &line[..line.find(INVERSE_ITERATION_DECLINE)?];
    head.split_whitespace().last()?.parse().ok()
}

/// `‖W‖ = 2 ≥ 1`: the first-rung decline, never entering the iteration.
#[test]
fn a_singular_reduced_hessian_declines_at_the_first_rung() {
    let (status, tnlp, lines) = solve_capturing(SingularDirection::new(1.0));
    assert_eq!(
        status,
        ApplicationReturnStatus::SolveSucceeded,
        "{lines:#?}"
    );
    let x = tnlp.borrow().x.clone();
    assert!((x[0] - 1.0).abs() < 1e-6, "x = {x:?}");
    assert!(
        mentions(&lines, FIRST_RUNG_DECLINE),
        "the probe must decline via the first-rung branch; log:\n{lines:#?}"
    );
    assert!(
        !mentions(&lines, INVERSE_ITERATION_DECLINE),
        "the probe must not reach the inverse iteration; log:\n{lines:#?}"
    );
}

/// The same singular model at `‖W‖ = 2e-2 < 1`: the first-rung decline is
/// gated off (gh#872's units argument), so the inverse iteration runs — and
/// must stop on stagnation rather than spend all twenty back-solves. The
/// quotient here decays geometrically toward zero (`λ_min = 0`,
/// `λ₂ = 2e-2`, shift `1e-8`), so it is the direction test that fires.
#[test]
fn a_singular_reduced_hessian_in_small_units_stops_on_stagnation() {
    let (status, tnlp, lines) = solve_capturing(SingularDirection::new(1e-2));
    assert_eq!(
        status,
        ApplicationReturnStatus::SolveSucceeded,
        "{lines:#?}"
    );
    let x = tnlp.borrow().x.clone();
    assert!((x[0] - 1.0).abs() < 1e-4, "x = {x:?}");
    assert!(
        !mentions(&lines, FIRST_RUNG_DECLINE),
        "‖W‖ < 1 must not take the first-rung decline; log:\n{lines:#?}"
    );
    assert!(
        !mentions(&lines, ESCAPE_TAKEN),
        "there is no negative curvature to escape along; log:\n{lines:#?}"
    );
    let steps = inverse_iterations_run(&lines)
        .unwrap_or_else(|| panic!("the inverse iteration must run and decline; log:\n{lines:#?}"));
    assert!(
        steps < 20,
        "the iteration must stop on stagnation, not run all twenty steps \
         (ran {steps}); log:\n{lines:#?}"
    );
}

/// gh#797's slow saddle: `|λ_min| = 1.05` is far above the first rung, and
/// the inverse iteration must still find the direction.
#[test]
fn a_genuine_saddle_is_still_escaped() {
    let (status, tnlp, lines) = solve_capturing(Saddle::new(1.0));
    assert_eq!(
        status,
        ApplicationReturnStatus::SolveSucceeded,
        "{lines:#?}"
    );
    assert!(
        !mentions(&lines, FIRST_RUNG_DECLINE),
        "|λ_min| = 1.05 is far above the first rung; log:\n{lines:#?}"
    );
    assert!(mentions(&lines, ESCAPE_TAKEN), "log:\n{lines:#?}");
    let obj = tnlp.borrow().obj;
    // The saddle is f = 0; the box minimum is f = ½(0 − 1.05·4) = −2.1.
    assert!(obj < -2.0, "expected the escape to reach −2.1, got {obj}");
}

/// The same saddle at `‖W‖ ≈ 1e-2 < 1`, box `±20`: the small-units route
/// past the gate, with `|λ_min|` above the first rung. It must still escape.
#[test]
fn a_saddle_in_small_units_is_still_escaped() {
    let (status, tnlp, lines) = solve_capturing(Saddle::new(1e-2));
    assert_eq!(
        status,
        ApplicationReturnStatus::SolveSucceeded,
        "{lines:#?}"
    );
    assert!(mentions(&lines, ESCAPE_TAKEN), "log:\n{lines:#?}");
    let obj = tnlp.borrow().obj;
    assert!(obj < -2.0, "expected the escape to reach −2.1, got {obj}");
}

/// The saddle in units where `|λ_min| = 1.05e-10` lies entirely below the
/// first rung: `units_qp_k1e5`'s shape, box `±2e5` so the barrier's `Σ` scales
/// with `W`. The first rung fixes the inertia and the `‖W‖ < 1` gate must keep
/// the probe searching rather than declining.
///
/// The NLP arm does NOT escape this model, before this change or after: a
/// `1e-8` shift against `|λ_min| = 1e-10` amplifies the negative direction by
/// about `1.02` per back-solve, which twenty cannot turn into a witness. That
/// is the absolute-ladder gap `issue872_qp_second_order_scale.rs` records as
/// not covered on this arm. What is pinned here is that this PR does not
/// change the route: all twenty steps still run, because the iterate is still
/// moving — the slow approach the stagnation stop must leave alone.
#[test]
fn a_saddle_below_the_first_rung_keeps_searching() {
    let (status, _tnlp, lines) = solve_capturing(Saddle::new(1e-10));
    assert_eq!(
        status,
        ApplicationReturnStatus::SolveSucceeded,
        "{lines:#?}"
    );
    assert!(
        !mentions(&lines, FIRST_RUNG_DECLINE),
        "‖W‖ < 1 must not take the first-rung decline; log:\n{lines:#?}"
    );
    let steps = inverse_iterations_run(&lines)
        .unwrap_or_else(|| panic!("the inverse iteration must run; log:\n{lines:#?}"));
    assert_eq!(
        steps, 20,
        "a slowly moving iteration must not be stopped as stagnant; log:\n{lines:#?}"
    );
}
