//! A resumable solve is the same computation as a direct one (gh#1284).
//!
//! Each case runs [`StandardPipeline`] twice on one model: once against a
//! TNLP that calls the model directly, once inside a [`ResumableSolve`]
//! whose requests a driver loop answers from the same model functions. The
//! iterates must match **bit for bit**, along with the status, the iteration
//! count and every evaluation tally. Tolerance would hide exactly the defect
//! this guards against: a suspension that perturbs the algorithm's state.
//!
//! The cases are chosen per branch the suspension can take, and each asserts
//! that its branch was reached: exact and limited-memory Hessians, the
//! restoration phase (a nested IPM issuing its own requests), an evaluation
//! the caller reports as failed, and a stop requested at an iteration
//! boundary.

use pounce_common::types::{Index, Number};
use pounce_nlp::return_codes::ApplicationReturnStatus;
use pounce_nlp::tnlp::{
    BoundsInfo, IndexStyle, IpoptCq, IpoptData, IterStats, NlpInfo, Solution, SparsityRequest,
    StartingPoint, TNLP,
};
use pounce_resumable::pipeline::{OptionValue, PipelineOutcome, StandardPipeline};
use pounce_resumable::{
    EvalKind, IterationInfo, Reply, Request, ResumableConfig, ResumableError, ResumableSolve,
    TnlpSpec,
};
use std::cell::RefCell;
use std::rc::Rc;

const INF: Number = 2e19;

/// A model as plain functions; `None` means the evaluation fails there.
trait Model {
    fn spec(&self) -> TnlpSpec;
    fn f(&self, x: &[Number]) -> Option<Number>;
    fn grad(&self, x: &[Number]) -> Option<Vec<Number>>;
    fn g(&self, _x: &[Number]) -> Vec<Number> {
        Vec::new()
    }
    fn jac(&self, _x: &[Number]) -> Vec<Number> {
        Vec::new()
    }
    fn hess(&self, _x: &[Number], _of: Number, _lam: &[Number]) -> Vec<Number> {
        unreachable!("no Hessian declared")
    }
}

// ── models ──────────────────────────────────────────────────────────

struct Hs071 {
    exact: bool,
}

impl Model for Hs071 {
    fn spec(&self) -> TnlpSpec {
        TnlpSpec {
            n: 4,
            m: 2,
            x_l: vec![1.0; 4],
            x_u: vec![5.0; 4],
            g_l: vec![25.0, 40.0],
            g_u: vec![INF, 40.0],
            x0: vec![1.0, 5.0, 5.0, 1.0],
            jac_rows: vec![0, 0, 0, 0, 1, 1, 1, 1],
            jac_cols: vec![0, 1, 2, 3, 0, 1, 2, 3],
            hess: self.exact.then(|| {
                (
                    vec![0, 1, 1, 2, 2, 2, 3, 3, 3, 3],
                    vec![0, 0, 1, 0, 1, 2, 0, 1, 2, 3],
                )
            }),
        }
    }
    fn f(&self, x: &[Number]) -> Option<Number> {
        Some(x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2])
    }
    fn grad(&self, x: &[Number]) -> Option<Vec<Number>> {
        Some(vec![
            x[3] * (2.0 * x[0] + x[1] + x[2]),
            x[0] * x[3],
            x[0] * x[3] + 1.0,
            x[0] * (x[0] + x[1] + x[2]),
        ])
    }
    fn g(&self, x: &[Number]) -> Vec<Number> {
        vec![
            x[0] * x[1] * x[2] * x[3],
            x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3],
        ]
    }
    fn jac(&self, x: &[Number]) -> Vec<Number> {
        vec![
            x[1] * x[2] * x[3],
            x[0] * x[2] * x[3],
            x[0] * x[1] * x[3],
            x[0] * x[1] * x[2],
            2.0 * x[0],
            2.0 * x[1],
            2.0 * x[2],
            2.0 * x[3],
        ]
    }
    fn hess(&self, x: &[Number], of: Number, lam: &[Number]) -> Vec<Number> {
        let (l0, l1) = (lam[0], lam[1]);
        vec![
            of * (2.0 * x[3]) + l1 * 2.0,
            of * x[3] + l0 * (x[2] * x[3]),
            l1 * 2.0,
            of * x[3] + l0 * (x[1] * x[3]),
            l0 * (x[0] * x[3]),
            l1 * 2.0,
            of * (2.0 * x[0] + x[1] + x[2]) + l0 * (x[1] * x[2]),
            of * x[0] + l0 * (x[0] * x[2]),
            of * x[0] + l0 * (x[0] * x[1]),
            l1 * 2.0,
        ]
    }
}

/// Rosenbrock, unconstrained, exact Hessian.
struct Rosenbrock;

impl Model for Rosenbrock {
    fn spec(&self) -> TnlpSpec {
        TnlpSpec {
            n: 2,
            m: 0,
            x_l: vec![-INF; 2],
            x_u: vec![INF; 2],
            g_l: vec![],
            g_u: vec![],
            x0: vec![-1.2, 1.0],
            jac_rows: vec![],
            jac_cols: vec![],
            hess: Some((vec![0, 1, 1], vec![0, 0, 1])),
        }
    }
    fn f(&self, x: &[Number]) -> Option<Number> {
        Some(100.0 * (x[1] - x[0] * x[0]).powi(2) + (1.0 - x[0]).powi(2))
    }
    fn grad(&self, x: &[Number]) -> Option<Vec<Number>> {
        Some(vec![
            -400.0 * x[0] * (x[1] - x[0] * x[0]) - 2.0 * (1.0 - x[0]),
            200.0 * (x[1] - x[0] * x[0]),
        ])
    }
    fn hess(&self, x: &[Number], of: Number, _lam: &[Number]) -> Vec<Number> {
        vec![
            of * (1200.0 * x[0] * x[0] - 400.0 * x[1] + 2.0),
            of * (-400.0 * x[0]),
            of * 200.0,
        ]
    }
}

/// Two incompatible equalities, `x² + y² = 1` and `x + y = 3`: there is no
/// feasible point, so the filter line search falls into the restoration
/// phase and the solve ends infeasible (and opens the second-opinion
/// ladder, which re-solves through the same TNLP).
struct Infeasible;

impl Model for Infeasible {
    fn spec(&self) -> TnlpSpec {
        let (jac_rows, jac_cols) = TnlpSpec::dense_jacobian(2, 2);
        TnlpSpec {
            n: 2,
            m: 2,
            x_l: vec![-INF; 2],
            x_u: vec![INF; 2],
            g_l: vec![1.0, 3.0],
            g_u: vec![1.0, 3.0],
            x0: vec![0.5, 0.5],
            jac_rows,
            jac_cols,
            hess: Some((vec![0, 1, 1], vec![0, 0, 1])),
        }
    }
    fn f(&self, x: &[Number]) -> Option<Number> {
        Some(x[0] * x[0] + x[1])
    }
    fn grad(&self, x: &[Number]) -> Option<Vec<Number>> {
        Some(vec![2.0 * x[0], 1.0])
    }
    fn g(&self, x: &[Number]) -> Vec<Number> {
        vec![x[0] * x[0] + x[1] * x[1], x[0] + x[1]]
    }
    fn jac(&self, x: &[Number]) -> Vec<Number> {
        vec![2.0 * x[0], 2.0 * x[1], 1.0, 1.0]
    }
    fn hess(&self, _x: &[Number], of: Number, lam: &[Number]) -> Vec<Number> {
        vec![of * 2.0 + lam[0] * 2.0, 0.0, lam[0] * 2.0]
    }
}

/// `min x - ln x` with `x` free, from `x0 = 3`. The first Newton step lands
/// at `x = -3`, outside the log's domain, so the objective evaluation there
/// fails and the line search has to cut back. Exercises `Reply::Failed`.
struct LogDomain;

impl Model for LogDomain {
    fn spec(&self) -> TnlpSpec {
        TnlpSpec {
            n: 1,
            m: 0,
            x_l: vec![-INF],
            x_u: vec![INF],
            g_l: vec![],
            g_u: vec![],
            x0: vec![3.0],
            jac_rows: vec![],
            jac_cols: vec![],
            hess: Some((vec![0], vec![0])),
        }
    }
    fn f(&self, x: &[Number]) -> Option<Number> {
        (x[0] > 0.0).then(|| x[0] - x[0].ln())
    }
    fn grad(&self, x: &[Number]) -> Option<Vec<Number>> {
        (x[0] > 0.0).then(|| vec![1.0 - 1.0 / x[0]])
    }
    fn hess(&self, x: &[Number], of: Number, _lam: &[Number]) -> Vec<Number> {
        vec![of / (x[0] * x[0])]
    }
}

// ── the direct TNLP ─────────────────────────────────────────────────

/// What a run observed, for comparing the two paths.
#[derive(Debug, Default, Clone, PartialEq)]
struct Trace {
    /// Every point anything was evaluated at, with the kind, in order.
    evals: Vec<(&'static str, Vec<u64>)>,
    failed_evals: usize,
    restoration_iters: usize,
    final_x: Vec<u64>,
    final_obj: u64,
    final_lambda: Vec<u64>,
}

fn bits(x: &[Number]) -> Vec<u64> {
    x.iter().map(|v| v.to_bits()).collect()
}

/// The model answered directly, with no coroutine. Mirrors the TNLP the
/// resumable solve builds, field for field.
struct Direct<'a> {
    model: &'a dyn Model,
    spec: TnlpSpec,
    trace: Rc<RefCell<Trace>>,
    stop_at: Option<Index>,
}

impl TNLP for Direct<'static> {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        Some(NlpInfo {
            n: self.spec.n as Index,
            m: self.spec.m as Index,
            nnz_jac_g: self.spec.nnz_jac() as Index,
            nnz_h_lag: self.spec.nnz_hess() as Index,
            index_style: IndexStyle::C,
        })
    }
    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        b.x_l.copy_from_slice(&self.spec.x_l);
        b.x_u.copy_from_slice(&self.spec.x_u);
        b.g_l.copy_from_slice(&self.spec.g_l);
        b.g_u.copy_from_slice(&self.spec.g_u);
        true
    }
    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        if sp.init_x {
            sp.x.copy_from_slice(&self.spec.x0);
        }
        !(sp.init_z || sp.init_lambda)
    }
    fn eval_f(&mut self, x: &[Number], _new_x: bool) -> Option<Number> {
        let mut t = self.trace.borrow_mut();
        t.evals.push(("f", bits(x)));
        let v = self.model.f(x);
        t.failed_evals += v.is_none() as usize;
        v
    }
    fn eval_grad_f(&mut self, x: &[Number], _new_x: bool, g: &mut [Number]) -> bool {
        let mut t = self.trace.borrow_mut();
        t.evals.push(("grad_f", bits(x)));
        match self.model.grad(x) {
            Some(v) => {
                g.copy_from_slice(&v);
                true
            }
            None => {
                t.failed_evals += 1;
                false
            }
        }
    }
    fn eval_g(&mut self, x: &[Number], _new_x: bool, g: &mut [Number]) -> bool {
        if self.spec.m == 0 {
            return true;
        }
        self.trace.borrow_mut().evals.push(("g", bits(x)));
        g.copy_from_slice(&self.model.g(x));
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
                irow.copy_from_slice(&self.spec.jac_rows);
                jcol.copy_from_slice(&self.spec.jac_cols);
            }
            SparsityRequest::Values { values } => {
                if values.is_empty() {
                    return true;
                }
                let x = x.unwrap();
                self.trace.borrow_mut().evals.push(("jac_g", bits(x)));
                values.copy_from_slice(&self.model.jac(x));
            }
        }
        true
    }
    fn eval_h(
        &mut self,
        x: Option<&[Number]>,
        _new_x: bool,
        of: Number,
        lambda: Option<&[Number]>,
        _new_lambda: bool,
        mode: SparsityRequest<'_>,
    ) -> bool {
        let Some((rows, cols)) = self.spec.hess.clone() else {
            return false;
        };
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                irow.copy_from_slice(&rows);
                jcol.copy_from_slice(&cols);
            }
            SparsityRequest::Values { values } => {
                if values.is_empty() {
                    return true;
                }
                let x = x.unwrap();
                let lam = lambda.map_or_else(|| vec![0.0; self.spec.m], <[Number]>::to_vec);
                self.trace.borrow_mut().evals.push(("hess", bits(x)));
                values.copy_from_slice(&self.model.hess(x, of, &lam));
            }
        }
        true
    }
    fn finalize_solution(&mut self, sol: Solution<'_>, _d: &IpoptData, _q: &IpoptCq) {
        let mut t = self.trace.borrow_mut();
        t.final_x = bits(sol.x);
        t.final_obj = sol.obj_value.to_bits();
        t.final_lambda = bits(sol.lambda);
    }
    fn wants_intermediate_callback(&self) -> bool {
        true
    }
    fn intermediate_callback(&mut self, s: IterStats, _d: &IpoptData, _q: &IpoptCq) -> bool {
        let resto = !matches!(s.mode, pounce_nlp::return_codes::AlgorithmMode::RegularMode);
        self.trace.borrow_mut().restoration_iters += resto as usize;
        self.stop_at.is_none_or(|k| s.iter < k)
    }
}

// ── the two runs ────────────────────────────────────────────────────

fn quiet() -> Vec<(String, OptionValue)> {
    vec![("print_level".into(), OptionValue::Int(0))]
}

fn run_direct(model: &'static dyn Model, stop_at: Option<Index>) -> (PipelineOutcome, Trace) {
    let spec = model.spec();
    let pipe = StandardPipeline::new(&quiet(), spec.hess.is_some()).unwrap();
    let trace = Rc::new(RefCell::new(Trace::default()));
    let tnlp = Direct {
        model,
        spec,
        trace: Rc::clone(&trace),
        stop_at,
    };
    let out = pipe.run(Rc::new(RefCell::new(tnlp)));
    let t = trace.borrow().clone();
    (out, t)
}

fn answer(model: &dyn Model, req: &Request, t: &mut Trace) -> Reply {
    let x = req.x().unwrap();
    t.evals.push((req.kind(), bits(x)));
    match req {
        Request::F { x } => model.f(x).map_or_else(
            || {
                t.failed_evals += 1;
                Reply::Failed
            },
            Reply::Scalar,
        ),
        Request::GradF { x } => model.grad(x).map_or_else(
            || {
                t.failed_evals += 1;
                Reply::Failed
            },
            Reply::Vector,
        ),
        Request::G { x } => Reply::Vector(model.g(x)),
        Request::JacG { x } => Reply::Vector(model.jac(x)),
        Request::Hess {
            x,
            obj_factor,
            lambda,
        } => Reply::Vector(model.hess(x, *obj_factor, lambda)),
        Request::Iteration(_) => unreachable!(),
    }
}

fn run_resumable(model: &'static dyn Model, stop_at: Option<Index>) -> (PipelineOutcome, Trace) {
    let spec = model.spec();
    let pipe = StandardPipeline::new(&quiet(), spec.hess.is_some()).unwrap();
    let cfg = ResumableConfig {
        // The direct TNLP always wants the callback; match it so both runs
        // take the same `wants_intermediate_callback` branch.
        yield_iterations: true,
        ..ResumableConfig::default()
    };
    let mut solve = ResumableSolve::new(spec, cfg, move |tnlp| pipe.run(tnlp)).unwrap();
    let mut t = Trace::default();
    let mut reply = None;
    while let Some(req) = solve.advance(reply.take()).unwrap() {
        reply = Some(match req {
            Request::Iteration(info) => {
                t.restoration_iters += info.restoration as usize;
                Reply::Continue(stop_at.is_none_or(|k| info.iter < k))
            }
            other => answer(model, other, &mut t),
        });
    }
    let sol = solve.solution().expect("finalize_solution ran");
    t.final_x = bits(&sol.x);
    t.final_obj = sol.obj_value.to_bits();
    t.final_lambda = bits(&sol.lambda);
    (solve.into_outcome().unwrap(), t)
}

fn assert_parity(model: &'static dyn Model, stop_at: Option<Index>) -> (PipelineOutcome, Trace) {
    let (od, td) = run_direct(model, stop_at);
    let (or, tr) = run_resumable(model, stop_at);
    assert_eq!(od.status, or.status, "status");
    assert_eq!(od.statistics.iteration_count, or.statistics.iteration_count);
    let counts = |s: &pounce_nlp::solve_statistics::SolveStatistics| {
        [
            s.num_obj_evals,
            s.num_constr_evals,
            s.num_obj_grad_evals,
            s.num_constr_jac_evals,
            s.num_hess_evals,
        ]
    };
    assert_eq!(
        counts(&od.statistics),
        counts(&or.statistics),
        "eval tallies"
    );
    assert_eq!(od.second_opinion_tried, or.second_opinion_tried);
    assert_eq!(td.evals.len(), tr.evals.len(), "number of evaluations");
    assert_eq!(td, tr, "evaluation sequence / final point differ");
    (od, td)
}

// ── cases ───────────────────────────────────────────────────────────

#[test]
fn hs071_exact_hessian() {
    let (out, t) = assert_parity(&Hs071 { exact: true }, None);
    assert_eq!(out.status, ApplicationReturnStatus::SolveSucceeded);
    assert!(
        t.evals.iter().any(|(k, _)| *k == "hess"),
        "exact path asks for H"
    );
}

#[test]
fn hs071_limited_memory() {
    let (out, t) = assert_parity(&Hs071 { exact: false }, None);
    assert_eq!(out.status, ApplicationReturnStatus::SolveSucceeded);
    assert!(
        t.evals.iter().all(|(k, _)| *k != "hess"),
        "L-BFGS never asks for H"
    );
}

#[test]
fn rosenbrock_unconstrained() {
    let (out, _) = assert_parity(&Rosenbrock, None);
    assert_eq!(out.status, ApplicationReturnStatus::SolveSucceeded);
}

#[test]
fn restoration_phase_and_second_opinion() {
    let (out, t) = assert_parity(&Infeasible, None);
    assert!(t.restoration_iters > 0, "fixture must reach restoration");
    assert!(
        !out.second_opinion_tried.is_empty(),
        "fixture must open the ladder"
    );
    assert_ne!(out.status, ApplicationReturnStatus::SolveSucceeded);
}

#[test]
fn failed_evaluation() {
    let (out, t) = assert_parity(&LogDomain, None);
    assert!(
        t.failed_evals > 0,
        "fixture must reach a failing evaluation"
    );
    assert_eq!(out.status, ApplicationReturnStatus::SolveSucceeded);
}

#[test]
fn stop_at_iteration_boundary() {
    let (out, _) = assert_parity(&Rosenbrock, Some(3));
    assert_eq!(out.status, ApplicationReturnStatus::UserRequestedStop);
    assert_eq!(out.statistics.iteration_count, 3);
}

// ── protocol ────────────────────────────────────────────────────────

fn hs071_solve(cfg: ResumableConfig) -> ResumableSolve<PipelineOutcome> {
    let pipe = StandardPipeline::new(&quiet(), true).unwrap();
    ResumableSolve::new(Hs071 { exact: true }.spec(), cfg, move |t| pipe.run(t)).unwrap()
}

#[test]
fn bad_reply_is_rejected_and_request_stays_pending() {
    let mut s = hs071_solve(ResumableConfig::default());
    let first = s.advance(None).unwrap().unwrap().clone();
    assert_ne!(first.kind(), "iteration");
    let err = s.advance(Some(Reply::Continue(true))).unwrap_err();
    assert!(matches!(err, ResumableError::BadReply(_)));
    assert_eq!(s.pending(), Some(&first));
    let err = s.advance(None).unwrap_err();
    assert!(matches!(err, ResumableError::BadReply(_)));
    if first.kind() != "f" {
        // Right kind, wrong length.
        let err = s.advance(Some(Reply::Vector(vec![1.0]))).unwrap_err();
        assert!(matches!(err, ResumableError::BadReply(_)));
    }
    // A correct answer still goes through.
    let reply = answer(&Hs071 { exact: true }, &first, &mut Trace::default());
    assert!(s.advance(Some(reply)).unwrap().is_some());
}

#[test]
fn invalid_spec_and_option_fail_before_solving() {
    let mut spec = Hs071 { exact: true }.spec();
    spec.jac_cols[0] = 9;
    let r = ResumableSolve::new(spec, ResumableConfig::default(), |_t| ());
    assert!(matches!(r, Err(ResumableError::InvalidSpec(_))));
    // A valid value for another arm, so the refusal is the NLP-arm guard's
    // and not the option registry's.
    let bad = vec![(
        "solver_selection".to_string(),
        OptionValue::Str("qp-ipm".into()),
    )];
    let err = StandardPipeline::new(&bad, true).err().unwrap();
    assert!(err.contains("NLP arm"), "{err}");
    let bad = vec![("no_such_option".to_string(), OptionValue::Num(1.0))];
    assert!(StandardPipeline::new(&bad, true).is_err());
}

/// Dropping a solve suspended mid-evaluation unwinds its stack: everything
/// the pipeline owned is released.
#[test]
fn drop_mid_solve_releases_the_stack() {
    let token = Rc::new(());
    let held = Rc::clone(&token);
    let pipe = StandardPipeline::new(&quiet(), true).unwrap();
    let mut s = ResumableSolve::new(
        Hs071 { exact: true }.spec(),
        ResumableConfig::default(),
        move |t| {
            let _held = held;
            pipe.run(t)
        },
    )
    .unwrap();
    let model = Hs071 { exact: true };
    let mut t = Trace::default();
    let mut reply = None;
    for _ in 0..12 {
        let req = s.advance(reply.take()).unwrap().unwrap().clone();
        reply = Some(answer(&model, &req, &mut t));
    }
    assert_eq!(
        Rc::strong_count(&token),
        2,
        "pipeline holds its capture while suspended"
    );
    drop(s);
    assert_eq!(
        Rc::strong_count(&token),
        1,
        "unwinding released the capture"
    );
}

/// Many independent solves interleaved on one thread, answered in lockstep
/// rounds, end exactly where each ends alone: this is the batched-multistart
/// driver gh#1284 asks for, in miniature.
#[test]
fn lockstep_rounds_match_solo_solves() {
    let starts = [[-1.2, 1.0], [0.0, 0.0], [2.0, -1.0], [-0.5, 3.0]];
    let make = |x0: [Number; 2]| {
        let mut spec = Rosenbrock.spec();
        spec.x0 = x0.to_vec();
        let pipe = StandardPipeline::new(&quiet(), true).unwrap();
        ResumableSolve::new(spec, ResumableConfig::default(), move |t| pipe.run(t)).unwrap()
    };
    let mut solves: Vec<_> = starts.iter().map(|&x0| make(x0)).collect();
    let mut replies: Vec<Option<Reply>> = vec![None; solves.len()];
    let mut live: Vec<bool> = vec![true; solves.len()];
    let mut rounds = 0;
    let mut scratch = Trace::default();
    while live.iter().any(|&l| l) {
        rounds += 1;
        // Advance every live solve to its next request...
        let mut reqs = Vec::new();
        for (i, s) in solves.iter_mut().enumerate() {
            if !live[i] {
                continue;
            }
            match s.advance(replies[i].take()).unwrap() {
                Some(r) => reqs.push((i, r.clone())),
                None => live[i] = false,
            }
        }
        // ...then answer the whole round (one batched call, in a real driver).
        for (i, r) in reqs {
            replies[i] = Some(answer(&Rosenbrock, &r, &mut scratch));
        }
    }
    for (k, &x0) in starts.iter().enumerate() {
        let mut solo = make(x0);
        let mut reply = None;
        while let Some(r) = solo.advance(reply.take()).unwrap() {
            let r = r.clone();
            reply = Some(answer(&Rosenbrock, &r, &mut scratch));
        }
        let a = solves[k].solution().unwrap();
        let b = solo.solution().unwrap();
        assert_eq!(bits(&a.x), bits(&b.x), "start {k}");
        assert_eq!(
            solves[k].outcome().unwrap().statistics.iteration_count,
            solo.outcome().unwrap().statistics.iteration_count
        );
    }
    assert!(rounds > 1);
}

// ── offered values and the live iterate ─────────────────────────────

/// What a configurable resumable run observed.
struct Observed {
    out: PipelineOutcome,
    final_x: Vec<u64>,
    final_lambda: Vec<u64>,
    /// Requests the driver had to answer (evaluations only).
    eval_requests: usize,
    offer_hits: usize,
    /// One entry per regular-mode iteration request that carried an iterate.
    snapshots: Vec<(Index, Vec<u64>)>,
}

/// Answer every evaluation kind the model has at `x`, as offers.
fn offer_everything(model: &dyn Model, solve: &mut ResumableSolve<PipelineOutcome>, x: &[Number]) {
    let m = solve.spec().m;
    let as_reply = |v: Option<Vec<Number>>| v.map_or(Reply::Failed, Reply::Vector);
    solve
        .offer(
            EvalKind::F,
            x,
            model.f(x).map_or(Reply::Failed, Reply::Scalar),
        )
        .unwrap();
    solve
        .offer(EvalKind::GradF, x, as_reply(model.grad(x)))
        .unwrap();
    if m > 0 {
        solve
            .offer(EvalKind::G, x, Reply::Vector(model.g(x)))
            .unwrap();
        solve
            .offer(EvalKind::JacG, x, Reply::Vector(model.jac(x)))
            .unwrap();
    }
}

fn run_configured(
    model: &'static dyn Model,
    cfg: ResumableConfig,
    offer_all: bool,
    mut on_iteration: impl FnMut(&IterationInfo),
) -> Observed {
    let spec = model.spec();
    let pipe = StandardPipeline::new(&quiet(), spec.hess.is_some()).unwrap();
    let mut solve = ResumableSolve::new(spec, cfg, move |t| pipe.run(t)).unwrap();
    let mut scratch = Trace::default();
    let (mut eval_requests, mut snapshots) = (0, Vec::new());
    let mut reply = None;
    loop {
        let req = match solve.advance(reply.take()).unwrap() {
            Some(r) => r.clone(),
            None => break,
        };
        // The caller sees no callback window while every solve is suspended.
        assert!(
            !pounce_algorithm::intermediate::is_active(),
            "window leaked to the caller"
        );
        reply = Some(match &req {
            Request::Iteration(info) => {
                if let Some(it) = &info.iterate {
                    snapshots.push((info.iter, bits(&it.x)));
                }
                on_iteration(info);
                Reply::Continue(true)
            }
            other => {
                eval_requests += 1;
                if offer_all {
                    offer_everything(model, &mut solve, other.x().unwrap());
                }
                answer(model, other, &mut scratch)
            }
        });
    }
    let sol = solve.solution().unwrap();
    Observed {
        final_x: bits(&sol.x),
        final_lambda: bits(&sol.lambda),
        eval_requests,
        offer_hits: solve.offer_hits(),
        snapshots,
        out: solve.into_outcome().unwrap(),
    }
}

fn models() -> Vec<(&'static str, &'static dyn Model)> {
    vec![
        ("hs071_exact", &Hs071 { exact: true }),
        ("hs071_lbfgs", &Hs071 { exact: false }),
        ("rosenbrock", &Rosenbrock),
        ("infeasible", &Infeasible),
        ("log_domain", &LogDomain),
    ]
}

/// Offering every kind at every request changes nothing the solve computes
/// and removes requests: whatever was served from an offer is exactly what a
/// request would have returned.
#[test]
fn offers_change_requests_not_results() {
    for (name, model) in models() {
        let (direct, td) = run_direct(model, None);
        let o = run_configured(model, ResumableConfig::default(), true, |_| {});
        assert_eq!(o.out.status, direct.status, "{name}");
        assert_eq!(
            o.out.statistics.iteration_count, direct.statistics.iteration_count,
            "{name}"
        );
        assert_eq!(o.final_x, td.final_x, "{name}");
        assert_eq!(o.final_lambda, td.final_lambda, "{name}");
        // Every evaluation the direct run made was either asked or served.
        assert_eq!(o.eval_requests + o.offer_hits, td.evals.len(), "{name}");
        assert!(o.offer_hits > 0, "{name}: offers must be taken");
    }
}

/// An offer is used only at exactly its point.
#[test]
fn offer_at_another_point_is_ignored() {
    let mut s = hs071_solve(ResumableConfig::default());
    let model = Hs071 { exact: true };
    let mut t = Trace::default();
    let first = s.advance(None).unwrap().unwrap().clone();
    let mut nudged = first.x().unwrap().to_vec();
    nudged[0] = f64::from_bits(nudged[0].to_bits() + 1);
    // A deliberately wrong value at a neighbouring point.
    s.offer(EvalKind::F, &nudged, Reply::Scalar(-1e300))
        .unwrap();
    s.offer(EvalKind::G, &nudged, Reply::Vector(vec![0.0, 0.0]))
        .unwrap();
    let mut reply = Some(answer(&model, &first, &mut t));
    while let Some(r) = s.advance(reply.take()).unwrap() {
        let r = r.clone();
        reply = Some(answer(&model, &r, &mut t));
    }
    assert_eq!(s.offer_hits(), 0);
    assert_eq!(
        s.outcome().unwrap().status,
        ApplicationReturnStatus::SolveSucceeded
    );
    assert!(
        s.offer(EvalKind::G, &[1.0], Reply::Vector(vec![0.0, 0.0]))
            .is_err()
    );
    assert!(
        s.offer(EvalKind::G, &nudged, Reply::Vector(vec![0.0]))
            .is_err()
    );
}

/// Asking for the live iterate costs no evaluation and moves nothing, and
/// the last snapshot is the point the solve reports.
#[test]
fn iterate_snapshots_are_free_and_end_at_the_solution() {
    let cfg = ResumableConfig {
        yield_iterations: true,
        iterate_in_iterations: true,
        ..ResumableConfig::default()
    };
    for (name, model) in models() {
        let (direct, td) = run_direct(model, None);
        let o = run_configured(model, cfg.clone(), false, |_| {});
        assert_eq!(o.out.status, direct.status, "{name}");
        assert_eq!(
            o.eval_requests,
            td.evals.len(),
            "{name}: no extra evaluations"
        );
        assert_eq!(o.final_x, td.final_x, "{name}");
        assert!(!o.snapshots.is_empty(), "{name}");
        if direct.status == ApplicationReturnStatus::SolveSucceeded {
            assert_eq!(
                o.snapshots.last().unwrap().1,
                td.final_x,
                "{name}: last snapshot"
            );
        }
    }
}

/// Several solves suspended *inside* their iteration callbacks at once, on
/// one thread: each sees its own iterate at every iteration (the snapshots
/// match the solve run alone), and none leaks its callback window to the
/// caller or to another solve.
#[test]
fn interleaved_callback_windows_stay_separate() {
    let cfg = ResumableConfig {
        yield_iterations: true,
        iterate_in_iterations: true,
        ..ResumableConfig::default()
    };
    let starts = [[-1.2, 1.0], [0.0, 0.0], [2.0, -1.0]];
    let make = |x0: [Number; 2]| {
        let mut spec = Rosenbrock.spec();
        spec.x0 = x0.to_vec();
        let pipe = StandardPipeline::new(&quiet(), true).unwrap();
        ResumableSolve::new(spec, cfg.clone(), move |t| pipe.run(t)).unwrap()
    };
    let snapshots_of = |solve: &mut ResumableSolve<PipelineOutcome>,
                        reply: &mut Option<Reply>,
                        log: &mut Vec<(Index, Vec<u64>)>|
     -> bool {
        let mut t = Trace::default();
        match solve.advance(reply.take()).unwrap() {
            None => false,
            Some(r) => {
                let r = r.clone();
                *reply = Some(match &r {
                    Request::Iteration(info) => {
                        if let Some(it) = &info.iterate {
                            log.push((info.iter, bits(&it.x)));
                        }
                        Reply::Continue(true)
                    }
                    other => answer(&Rosenbrock, other, &mut t),
                });
                true
            }
        }
    };
    let mut solves: Vec<_> = starts.iter().map(|&x0| make(x0)).collect();
    let mut replies = vec![None; solves.len()];
    let mut logs = vec![Vec::new(); solves.len()];
    let mut live = vec![true; solves.len()];
    while live.iter().any(|&l| l) {
        for i in 0..solves.len() {
            if live[i] {
                live[i] = snapshots_of(&mut solves[i], &mut replies[i], &mut logs[i]);
                assert!(!pounce_algorithm::intermediate::is_active());
                assert!(pounce_nlp::live_iterate::current_user_iterate().is_none());
            }
        }
    }
    for (k, &x0) in starts.iter().enumerate() {
        let mut solo = make(x0);
        let (mut reply, mut log) = (None, Vec::new());
        while snapshots_of(&mut solo, &mut reply, &mut log) {}
        assert_eq!(logs[k], log, "start {k}");
        assert!(log.len() > 5);
    }
}

/// Dropping a solve suspended inside its callback leaves the caller's
/// window as it was.
#[test]
fn drop_inside_callback_keeps_the_callers_window_clean() {
    let cfg = ResumableConfig {
        yield_iterations: true,
        iterate_in_iterations: true,
        ..ResumableConfig::default()
    };
    let mut s = hs071_solve(cfg);
    let model = Hs071 { exact: true };
    let mut t = Trace::default();
    let mut reply = None;
    loop {
        let r = s.advance(reply.take()).unwrap().unwrap().clone();
        if let Request::Iteration(info) = &r
            && info.iter == 2
        {
            break;
        }
        reply = Some(match &r {
            Request::Iteration(_) => Reply::Continue(true),
            other => answer(&model, other, &mut t),
        });
    }
    drop(s);
    assert!(!pounce_algorithm::intermediate::is_active());
    assert!(pounce_nlp::live_iterate::current_user_iterate().is_none());
}

#[test]
fn iterate_without_iterations_is_rejected() {
    let cfg = ResumableConfig {
        iterate_in_iterations: true,
        ..ResumableConfig::default()
    };
    let r = ResumableSolve::new(Rosenbrock.spec(), cfg, |_t| ());
    assert!(matches!(r, Err(ResumableError::InvalidSpec(_))));
}
