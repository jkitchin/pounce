//! Reverse-communication ("ask/tell") driver for the POUNCE solve (gh#1284).
//!
//! [`ResumableSolve`] runs a solve whose model is answered by the caller one
//! request at a time: the solver advances until it needs an evaluation,
//! hands back a [`Request`] describing what and where, and is resumed with
//! the [`Reply`]. The caller owns the evaluation loop, so it can answer the
//! requests of many independent solves with one batched call, evaluate
//! asynchronously or remotely, or cache across solves.
//!
//! # How it suspends
//!
//! The algorithm is **not** restructured. The solve pipeline (application,
//! restoration, `mu_strategy_fallback`, the second-opinion ladder; see
//! [`pipeline`]) runs unchanged on its own stack inside a stackful coroutine,
//! against a [`TNLP`] whose evaluation methods
//! suspend that coroutine with a request and return the reply they are
//! resumed with. Everything the algorithm holds (filter history, line-search
//! state, quasi-Newton memory, μ) stays live on the suspended stack, so a
//! solve answered this way is the same computation as one whose callbacks
//! return the same values directly: `tests/parity.rs` holds the two to
//! bit-identical iterates.
//!
//! Everything stays on the calling thread: no OS threads, no channels, and
//! the `Rc`-based solver state never has to be `Send`.
//!
//! # Limits of the prototype
//!
//! * Not available on wasm32 (corosensei has no backend there).
//! * One request per suspension, but a caller can answer ahead: a trial
//!   point asks for `f` and then `g` at the same `x`, an accepted one for
//!   `grad_f` and then `jac_g`, and [`ResumableSolve::offer`] hands over the
//!   partner with the first reply so the second is never asked.
//! * The solve stack is a fixed-size allocation ([`ResumableConfig::stack_size`]);
//!   it is reserved, not committed, so the default is generous.
//! * Interleaving many solves on one thread costs wall time per step,
//!   growing with how many are live. Measured on 5-variable Rosenbrock from
//!   Python: ~80 µs per step at 10 live solves, ~250 µs at 200, against
//!   ~70 µs for the same 200 solves stepped one after another. Each solve
//!   keeps ~0.8 MB resident, so 200 of them do not fit in cache; that is the
//!   likely cause, not yet confirmed with a cache profile. It matters only
//!   when the evaluation is cheap: at 200 starts the batched driver made
//!   1 648 evaluation calls where solo solves make 76 622.
//!
//! # Thread-local state
//!
//! Solves interleaved on one thread share its thread-locals. The ones held
//! across a TNLP call are the callback window: the intermediate context the
//! interior-point loop installs around *every* regular-mode
//! `intermediate_callback`, and the user-space iterate it installs when the
//! TNLP asks for it. A solve suspended inside its callback would leave both
//! visible to the caller and to the next solve, and the next solve's guards
//! would clear or restore them out of order. So each [`ResumableSolve`]
//! owns its window ([`pounce_algorithm::intermediate::swap_callback_window`]):
//! it is swapped in for every resume and back out at every suspension, and
//! for the unwind when an unfinished solve is dropped.
//! `tests/parity.rs::interleaved_callback_windows_stay_separate` fails
//! without the swap. The other thread-locals on this path are not held
//! across a TNLP call: tag counters only need uniqueness, and the FERAL / QP
//! deadlines are scoped to one factorization on the convex and QP arms.
//! Re-check this before adding thread-local state that spans a TNLP call.

mod tnlp;

pub mod pipeline;

use corosensei::stack::DefaultStack;
use corosensei::{Coroutine, CoroutineResult, Yielder};
use pounce_algorithm::intermediate::{CallbackWindow, swap_callback_window};
use pounce_common::types::{Index, Number};
use pounce_nlp::return_codes::AlgorithmMode;
use pounce_nlp::tnlp::TNLP;
use std::cell::{Cell, RefCell};
use std::fmt;
use std::rc::Rc;

pub use tnlp::FinalSolution;

/// The static description of the model the caller will evaluate: sizes,
/// bounds, starting point and derivative sparsity. Everything the solver
/// reads once, as opposed to the evaluations it requests.
#[derive(Debug, Clone)]
pub struct TnlpSpec {
    pub n: usize,
    pub m: usize,
    pub x_l: Vec<Number>,
    pub x_u: Vec<Number>,
    pub g_l: Vec<Number>,
    pub g_u: Vec<Number>,
    pub x0: Vec<Number>,
    /// Constraint Jacobian sparsity, 0-based triplets. A [`Request::JacG`]
    /// is answered with one value per entry, in this order.
    pub jac_rows: Vec<Index>,
    pub jac_cols: Vec<Index>,
    /// Lower-triangle Lagrangian Hessian sparsity, 0-based. `None` means the
    /// caller provides no Hessian: no [`Request::Hess`] is ever issued, and
    /// the pipeline must select `hessian_approximation=limited-memory`
    /// ([`pipeline::StandardPipeline`] does).
    pub hess: Option<(Vec<Index>, Vec<Index>)>,
}

impl TnlpSpec {
    /// A dense row-major `m × n` Jacobian structure.
    pub fn dense_jacobian(n: usize, m: usize) -> (Vec<Index>, Vec<Index>) {
        let mut rows = Vec::with_capacity(n * m);
        let mut cols = Vec::with_capacity(n * m);
        for i in 0..m {
            for j in 0..n {
                rows.push(i as Index);
                cols.push(j as Index);
            }
        }
        (rows, cols)
    }

    /// Check sizes and index ranges. Run by [`ResumableSolve::new`], so a
    /// malformed spec fails before any solving starts.
    pub fn validate(&self) -> Result<(), ResumableError> {
        let bad = |what: &str, got: usize, want: usize| {
            Err(ResumableError::InvalidSpec(format!(
                "{what} has length {got}, expected {want}"
            )))
        };
        for (what, v, want) in [
            ("x_l", &self.x_l, self.n),
            ("x_u", &self.x_u, self.n),
            ("x0", &self.x0, self.n),
            ("g_l", &self.g_l, self.m),
            ("g_u", &self.g_u, self.m),
        ] {
            if v.len() != want {
                return bad(what, v.len(), want);
            }
        }
        if self.jac_rows.len() != self.jac_cols.len() {
            return bad("jac_cols", self.jac_cols.len(), self.jac_rows.len());
        }
        let out_of_range = |r: &[Index], c: &[Index], nr: usize, nc: usize| {
            r.iter()
                .zip(c)
                .any(|(&i, &j)| i < 0 || j < 0 || i as usize >= nr || j as usize >= nc)
        };
        if out_of_range(&self.jac_rows, &self.jac_cols, self.m, self.n) {
            return Err(ResumableError::InvalidSpec(
                "Jacobian structure has an entry outside (m, n)".into(),
            ));
        }
        if let Some((r, c)) = &self.hess {
            if r.len() != c.len() {
                return bad("hess cols", c.len(), r.len());
            }
            if out_of_range(r, c, self.n, self.n) || r.iter().zip(c).any(|(i, j)| j > i) {
                return Err(ResumableError::InvalidSpec(
                    "Hessian structure must be lower-triangle entries inside (n, n)".into(),
                ));
            }
        }
        Ok(())
    }

    pub fn nnz_jac(&self) -> usize {
        self.jac_rows.len()
    }

    pub fn nnz_hess(&self) -> usize {
        self.hess.as_ref().map_or(0, |(r, _)| r.len())
    }
}

/// What the suspended solve needs from the caller.
#[derive(Debug, Clone, PartialEq)]
pub enum Request {
    /// Objective value at `x`; answer [`Reply::Scalar`].
    F { x: Vec<Number> },
    /// Objective gradient at `x`; answer [`Reply::Vector`] of length `n`.
    GradF { x: Vec<Number> },
    /// Constraint values at `x`; answer [`Reply::Vector`] of length `m`.
    G { x: Vec<Number> },
    /// Constraint Jacobian values at `x` in the spec's triplet order;
    /// answer [`Reply::Vector`] of length `nnz_jac`.
    JacG { x: Vec<Number> },
    /// `obj_factor ∇²f(x) + Σ lambda_i ∇²g_i(x)` in the spec's lower-triangle
    /// order; answer [`Reply::Vector`] of length `nnz_hess`.
    Hess {
        x: Vec<Number>,
        obj_factor: Number,
        lambda: Vec<Number>,
    },
    /// An iteration finished (only with [`ResumableConfig::yield_iterations`]).
    /// Answer [`Reply::Continue`]; `false` stops the solve with
    /// `User_Requested_Stop`. This is the natural pause point between
    /// iterations: nothing is pending inside an evaluation.
    Iteration(IterationInfo),
}

impl Request {
    /// Short name of the request kind, as the Python binding reports it.
    pub fn kind(&self) -> &'static str {
        match self {
            Request::F { .. } => "f",
            Request::GradF { .. } => "grad_f",
            Request::G { .. } => "g",
            Request::JacG { .. } => "jac_g",
            Request::Hess { .. } => "hess",
            Request::Iteration(_) => "iteration",
        }
    }

    /// The evaluation point, for every kind but [`Request::Iteration`].
    pub fn x(&self) -> Option<&[Number]> {
        match self {
            Request::F { x }
            | Request::GradF { x }
            | Request::G { x }
            | Request::JacG { x }
            | Request::Hess { x, .. } => Some(x),
            Request::Iteration(_) => None,
        }
    }
}

/// Per-iteration summary carried by [`Request::Iteration`].
#[derive(Debug, Clone, PartialEq)]
pub struct IterationInfo {
    pub iter: Index,
    /// `true` while the restoration phase is iterating.
    pub restoration: bool,
    pub obj_value: Number,
    pub inf_pr: Number,
    pub inf_du: Number,
    pub mu: Number,
    pub alpha_pr: Number,
    pub alpha_du: Number,
    /// The current iterate in the model's own units, with
    /// [`ResumableConfig::iterate_in_iterations`]; `None` otherwise and
    /// during restoration (which has no user-space iterate to report).
    pub iterate: Option<Box<IterateSnapshot>>,
}

/// The live iterate at an iteration boundary, in the model's own units.
/// Everything a caller needs to rank, deduplicate or report a paused solve
/// without evaluating anything.
#[derive(Debug, Clone, PartialEq)]
pub struct IterateSnapshot {
    pub x: Vec<Number>,
    /// Unscaled objective at `x`.
    pub objective: Number,
    /// Constraint values at `x`.
    pub g: Vec<Number>,
    pub lambda: Vec<Number>,
    pub z_l: Vec<Number>,
    pub z_u: Vec<Number>,
}

/// The evaluation kinds a caller may answer ahead of being asked
/// ([`ResumableSolve::offer`]). The Hessian is not one: it depends on the
/// multipliers as well as `x`, so an offer would rarely match.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvalKind {
    F = 0,
    GradF = 1,
    G = 2,
    JacG = 3,
}

impl EvalKind {
    pub fn parse(kind: &str) -> Option<Self> {
        Some(match kind {
            "f" => EvalKind::F,
            "grad_f" => EvalKind::GradF,
            "g" => EvalKind::G,
            "jac_g" => EvalKind::JacG,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            EvalKind::F => "f",
            EvalKind::GradF => "grad_f",
            EvalKind::G => "g",
            EvalKind::JacG => "jac_g",
        }
    }
}

/// The caller's answer to a [`Request`].
#[derive(Debug, Clone, PartialEq)]
pub enum Reply {
    Scalar(Number),
    Vector(Vec<Number>),
    Continue(bool),
    /// The evaluation could not be performed at this point (a domain error,
    /// a NaN). The solver treats it as it treats a failing callback: the
    /// line search cuts back, or the solve ends with an evaluation error.
    Failed,
}

/// Knobs for [`ResumableSolve::new`].
#[derive(Debug, Clone)]
pub struct ResumableConfig {
    /// Issue a [`Request::Iteration`] after every iteration.
    pub yield_iterations: bool,
    /// Attach the live iterate ([`IterateSnapshot`]) to every regular-mode
    /// [`Request::Iteration`]. Needs `yield_iterations`. It is assembled
    /// from quantities the iteration has already computed; on a model with
    /// fixed variables under `fixed_variable_treatment=make_parameter` it
    /// also recovers their bound multipliers.
    pub iterate_in_iterations: bool,
    /// Bytes reserved for the solve's stack. Reserved, not committed: pages
    /// are touched only as deep as the solve actually recurses.
    pub stack_size: usize,
}

impl Default for ResumableConfig {
    fn default() -> Self {
        Self {
            yield_iterations: false,
            iterate_in_iterations: false,
            stack_size: 64 << 20,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum ResumableError {
    InvalidSpec(String),
    /// A reply that does not answer the pending request (wrong kind or
    /// length). Nothing was resumed; the request is still pending.
    BadReply(String),
    /// [`ResumableSolve::advance`] after the solve finished.
    Finished,
    /// The solve's stack could not be allocated.
    Stack(String),
}

impl fmt::Display for ResumableError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ResumableError::InvalidSpec(s) => write!(f, "invalid problem spec: {s}"),
            ResumableError::BadReply(s) => write!(f, "reply does not answer the request: {s}"),
            ResumableError::Finished => write!(f, "the solve has already finished"),
            ResumableError::Stack(s) => write!(f, "could not allocate the solve stack: {s}"),
        }
    }
}

impl std::error::Error for ResumableError {}

type BoxedPipeline<R> = Box<dyn FnOnce(Rc<RefCell<dyn TNLP>>) -> R>;

/// State shared between the driver and the TNLP living on the solve stack.
pub(crate) struct Shared {
    /// The coroutine's yielder while the solve body is running; null before
    /// it starts and after it returns or unwinds. The TNLP is an `Rc` the
    /// pipeline may keep past the body, so every suspension checks this
    /// rather than trusting a borrowed lifetime.
    pub(crate) yielder: Cell<*const Yielder<Reply, Request>>,
    pub(crate) solution: RefCell<Option<FinalSolution>>,
    /// Values the caller answered ahead of being asked, one slot per
    /// [`EvalKind`], keyed on the bit pattern of `x`. An evaluation at
    /// exactly that point is served from here without suspending.
    pub(crate) offers: RefCell<[Option<(Vec<u64>, Reply)>; 4]>,
    pub(crate) offer_hits: Cell<usize>,
}

pub(crate) fn x_bits(x: &[Number]) -> Vec<u64> {
    x.iter().map(|v| v.to_bits()).collect()
}

/// One solve driven by reverse communication. `R` is whatever the pipeline
/// returns (for [`pipeline::StandardPipeline`], a [`pipeline::PipelineOutcome`]).
pub struct ResumableSolve<R> {
    // Closure and result are boxed: corosensei moves both across the stack
    // switch by value and refuses anything over 1 KiB, and an application
    // (or a `SolveStatistics`) is far larger.
    //
    // `Option` only so `Drop` can unwind it while this solve's callback
    // window is swapped in; it is `Some` for the solve's whole life.
    co: Option<Coroutine<Reply, Request, Box<R>, DefaultStack>>,
    /// This solve's share of the thread's callback state (see
    /// [`pounce_algorithm::intermediate::swap_callback_window`]): swapped in
    /// for every resume, back out at every suspension.
    window: CallbackWindow,
    spec: Rc<TnlpSpec>,
    shared: Rc<Shared>,
    pending: Option<Request>,
    outcome: Option<R>,
}

impl<R: 'static> ResumableSolve<R> {
    /// Prepare a solve. Nothing runs until the first [`Self::advance`].
    ///
    /// `pipeline` receives the request-issuing TNLP and runs whatever solve
    /// sequence it likes against it; [`pipeline::StandardPipeline::run`] is
    /// the one the Python frontend uses.
    pub fn new<F>(
        spec: TnlpSpec,
        config: ResumableConfig,
        pipeline: F,
    ) -> Result<Self, ResumableError>
    where
        F: FnOnce(Rc<RefCell<dyn TNLP>>) -> R + 'static,
    {
        spec.validate()?;
        let spec = Rc::new(spec);
        let shared = Rc::new(Shared {
            yielder: Cell::new(std::ptr::null()),
            solution: RefCell::new(None),
            offers: RefCell::new(Default::default()),
            offer_hits: Cell::new(0),
        });
        if config.iterate_in_iterations && !config.yield_iterations {
            return Err(ResumableError::InvalidSpec(
                "iterate_in_iterations needs yield_iterations".into(),
            ));
        }
        let stack = DefaultStack::new(config.stack_size)
            .map_err(|e| ResumableError::Stack(e.to_string()))?;
        let body_spec = Rc::clone(&spec);
        let body_shared = Rc::clone(&shared);
        let yield_iterations = config.yield_iterations;
        let want_iterate = config.iterate_in_iterations;
        let pipeline: BoxedPipeline<R> = Box::new(pipeline);
        let co = Coroutine::with_stack(
            stack,
            move |yielder: &Yielder<Reply, Request>, _start: Reply| {
                struct Clear(Rc<Shared>);
                impl Drop for Clear {
                    fn drop(&mut self) {
                        self.0.yielder.set(std::ptr::null());
                    }
                }
                body_shared.yielder.set(yielder as *const _);
                let _clear = Clear(Rc::clone(&body_shared));
                let tnlp =
                    tnlp::YieldingTnlp::new(body_spec, body_shared, yield_iterations, want_iterate);
                Box::new(pipeline(Rc::new(RefCell::new(tnlp))))
            },
        );
        Ok(Self {
            co: Some(co),
            window: CallbackWindow::default(),
            spec,
            shared,
            pending: None,
            outcome: None,
        })
    }

    pub fn spec(&self) -> &TnlpSpec {
        &self.spec
    }

    /// The request the solve is suspended on, if any.
    pub fn pending(&self) -> Option<&Request> {
        self.pending.as_ref()
    }

    pub fn is_done(&self) -> bool {
        self.outcome.is_some()
    }

    /// The pipeline's result, once the solve has finished.
    pub fn outcome(&self) -> Option<&R> {
        self.outcome.as_ref()
    }

    /// Answer an evaluation before the solver asks for it: the value of
    /// `kind` at `x`. When the solve next needs `kind` at exactly this `x`
    /// (bit for bit) it takes the offered value instead of suspending.
    ///
    /// This is how a caller whose model computes several quantities in one
    /// pass (`f` with `g`, or a gradient with the Jacobian) hands them all
    /// over at once. A trial point is asked for `f` and then `g`; an
    /// accepted one for `grad_f` and then `jac_g`; offering the partner with
    /// each reply removes one suspension in each pair. One offer is held per
    /// kind; a newer one replaces it. An offer never changes what the solve
    /// computes, only whether it has to ask: the parity tests run with every
    /// kind offered at every request.
    pub fn offer(
        &mut self,
        kind: EvalKind,
        x: &[Number],
        value: Reply,
    ) -> Result<(), ResumableError> {
        if x.len() != self.spec.n {
            return Err(ResumableError::BadReply(format!(
                "offered `{}` at a point of length {}, expected {}",
                kind.name(),
                x.len(),
                self.spec.n
            )));
        }
        let probe = match kind {
            EvalKind::F => Request::F { x: Vec::new() },
            EvalKind::GradF => Request::GradF { x: Vec::new() },
            EvalKind::G => Request::G { x: Vec::new() },
            EvalKind::JacG => Request::JacG { x: Vec::new() },
        };
        check_reply(&self.spec, &probe, &value)?;
        self.shared.offers.borrow_mut()[kind as usize] = Some((x_bits(x), value));
        Ok(())
    }

    /// Evaluations served from offers instead of a suspension, so far.
    pub fn offer_hits(&self) -> usize {
        self.shared.offer_hits.get()
    }

    /// The point the TNLP's `finalize_solution` last reported.
    pub fn solution(&self) -> Option<FinalSolution> {
        self.shared.solution.borrow().clone()
    }

    /// Run the solve until it needs something or finishes.
    ///
    /// The first call starts the solve and takes `None`. Every later call
    /// answers the pending request: `Some(reply)`, or `None` for a pending
    /// [`Request::Iteration`] (meaning continue). Returns the next request,
    /// or `Ok(None)` once the solve has finished. A reply that does not fit
    /// the pending request is rejected without resuming.
    ///
    /// A panic inside the solve propagates out of this call and leaves the
    /// solve finished without an outcome.
    pub fn advance(&mut self, reply: Option<Reply>) -> Result<Option<&Request>, ResumableError> {
        let co = self.co.as_mut().expect("coroutine lives until drop");
        if self.outcome.is_some() || co.done() {
            return Err(ResumableError::Finished);
        }
        let input = match (&self.pending, reply) {
            (None, None) if !co.started() => Reply::Continue(true),
            (None, _) => {
                return Err(ResumableError::BadReply(
                    "the solve has not started; the first advance takes no reply".into(),
                ));
            }
            (Some(Request::Iteration(_)), None) => Reply::Continue(true),
            (Some(req), None) => {
                return Err(ResumableError::BadReply(format!(
                    "a `{}` request is pending and needs an answer",
                    req.kind()
                )));
            }
            (Some(req), Some(r)) => {
                check_reply(&self.spec, req, &r)?;
                r
            }
        };
        self.pending = None;
        // Give the solve its own callback window for the duration of the
        // resume, and put the caller's back however the resume ends (a panic
        // in the solve unwinds through here).
        struct Restore<'a> {
            outer: Option<CallbackWindow>,
            into: &'a mut CallbackWindow,
        }
        impl Drop for Restore<'_> {
            fn drop(&mut self) {
                if let Some(outer) = self.outer.take() {
                    *self.into = swap_callback_window(outer);
                }
            }
        }
        let outer = swap_callback_window(std::mem::take(&mut self.window));
        let restore = Restore {
            outer: Some(outer),
            into: &mut self.window,
        };
        let co = self.co.as_mut().expect("coroutine lives until drop");
        let result = co.resume(input);
        drop(restore);
        match result {
            CoroutineResult::Yield(req) => {
                self.pending = Some(req);
                Ok(self.pending.as_ref())
            }
            CoroutineResult::Return(r) => {
                self.outcome = Some(*r);
                Ok(None)
            }
        }
    }

    /// Consume the solve, returning the pipeline's result if it finished.
    /// Dropping an unfinished solve unwinds its stack, running every
    /// destructor on it; no further requests are issued.
    pub fn into_outcome(mut self) -> Option<R> {
        self.outcome.take()
    }
}

impl<R> Drop for ResumableSolve<R> {
    fn drop(&mut self) {
        // Unwinding an unfinished solve runs the guards on its stack, and
        // they write the callback window: let them write this solve's, not
        // the caller's.
        if let Some(co) = self.co.take() {
            let outer = swap_callback_window(std::mem::take(&mut self.window));
            drop(co);
            self.window = swap_callback_window(outer);
        }
    }
}

fn check_reply(spec: &TnlpSpec, req: &Request, reply: &Reply) -> Result<(), ResumableError> {
    let want_len = match req {
        Request::F { .. } => {
            return match reply {
                Reply::Scalar(_) | Reply::Failed => Ok(()),
                other => Err(ResumableError::BadReply(format!(
                    "`f` takes a scalar, got {}",
                    reply_kind(other)
                ))),
            };
        }
        Request::Iteration(_) => {
            return match reply {
                Reply::Continue(_) => Ok(()),
                other => Err(ResumableError::BadReply(format!(
                    "`iteration` takes continue/stop, got {}",
                    reply_kind(other)
                ))),
            };
        }
        Request::GradF { .. } => spec.n,
        Request::G { .. } => spec.m,
        Request::JacG { .. } => spec.nnz_jac(),
        Request::Hess { .. } => spec.nnz_hess(),
    };
    match reply {
        Reply::Failed => Ok(()),
        Reply::Vector(v) if v.len() == want_len => Ok(()),
        Reply::Vector(v) => Err(ResumableError::BadReply(format!(
            "`{}` takes {want_len} values, got {}",
            req.kind(),
            v.len()
        ))),
        other => Err(ResumableError::BadReply(format!(
            "`{}` takes a vector, got {}",
            req.kind(),
            reply_kind(other)
        ))),
    }
}

fn reply_kind(r: &Reply) -> &'static str {
    match r {
        Reply::Scalar(_) => "a scalar",
        Reply::Vector(_) => "a vector",
        Reply::Continue(_) => "continue/stop",
        Reply::Failed => "a failure",
    }
}

pub(crate) fn is_restoration(mode: AlgorithmMode) -> bool {
    !matches!(mode, AlgorithmMode::RegularMode)
}
