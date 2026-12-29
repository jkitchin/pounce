//! A `LinearSolverProvider` that also supplies the QP solver of the
//! active-set phases (gh#1483). Checks that the solver
//!
//! * gets every step QP of `algorithm=active-set-sqp`, of crossover and of an
//!   IPM→SQP handover, one solver per solve or attempt, with the KKT layout
//!   and integer metadata of that solve;
//! * is told how a presolved QP maps to the model's, and is given the
//!   unreduced QP when it declines one;
//! * changes nothing when the provider has none;
//! * is never replaced by POUNCE's own when it cannot be built or misbehaves.
//!
//! The provider wraps `ParametricActiveSetSolver`, so what is under test is
//! the plumbing, not a second QP algorithm. What it does is set by its own
//! registered options, which reach it through the context.

use pounce_algorithm::application::IpoptApplication;
use pounce_algorithm::crossover::CrossoverPhase;
use pounce_algorithm::kkt::AugSystemSolver;
use pounce_algorithm::linear_solver_provider::{
    AugSolverContext, LinearSolverProvider, QpSolverContext, register_linear_solver_provider,
};
use pounce_common::exception::SolverException;
use pounce_common::reg_options::RegisteredOptions;
use pounce_common::types::{Index, Number};
use pounce_nlp::return_codes::ApplicationReturnStatus;
use pounce_nlp::tnlp::{
    BoundsInfo, IndexStyle, IpoptCq, IpoptData, MetaData, NlpInfo, Solution, SparsityRequest,
    StartingPoint, TNLP,
};
use pounce_qp::{
    ParametricActiveSetSolver, QpError, QpOptions, QpProblem, QpReduction, QpSolution, QpSolver,
    QpStatus, QpWarmStart, WorkingSet,
};
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::OnceLock;

/// HS071, optionally with `x₀` duplicated: `x₄ = x₀`, both in `[1, 5]`, with
/// `x₄` in place of `x₀` in the product row. The solution has `x₀ = 1`, so
/// both copies' bounds are active and LICQ fails, which is what
/// `sqp_qp_presolve` removes.
struct Hs071 {
    copy: bool,
    start: [Number; 4],
    x: Vec<Number>,
    obj: Option<Number>,
}

impl Hs071 {
    fn new(copy: bool) -> Self {
        Self {
            copy,
            start: [1.0, 5.0, 5.0, 1.0],
            x: Vec::new(),
            obj: None,
        }
    }
    fn n(&self) -> usize {
        4 + usize::from(self.copy)
    }
    /// The column standing for `x₀` in the product row.
    fn c(&self) -> usize {
        if self.copy { 4 } else { 0 }
    }
}

impl TNLP for Hs071 {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        let n = self.n();
        Some(NlpInfo {
            n: n as Index,
            m: 2 + Index::from(self.copy),
            nnz_jac_g: 8 + 2 * Index::from(self.copy),
            nnz_h_lag: (n * (n + 1) / 2) as Index,
            index_style: IndexStyle::C,
        })
    }
    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        b.x_l.fill(1.0);
        b.x_u.fill(5.0);
        // The product row is an inequality and comes first, so the KKT order
        // (equalities first) is not the model's.
        b.g_l.fill(0.0);
        b.g_u.fill(0.0);
        b.g_l[..2].copy_from_slice(&[25.0, 40.0]);
        b.g_u[..2].copy_from_slice(&[2.0e19, 40.0]);
        true
    }
    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        sp.x[..4].copy_from_slice(&self.start);
        if self.copy {
            sp.x[4] = self.start[0];
        }
        true
    }
    fn eval_f(&mut self, x: &[Number], _new: bool) -> Option<Number> {
        Some(x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2])
    }
    fn eval_grad_f(&mut self, x: &[Number], _new: bool, g: &mut [Number]) -> bool {
        g.fill(0.0);
        g[0] = x[3] * (2.0 * x[0] + x[1] + x[2]);
        g[1] = x[0] * x[3];
        g[2] = x[0] * x[3] + 1.0;
        g[3] = x[0] * (x[0] + x[1] + x[2]);
        true
    }
    fn eval_g(&mut self, x: &[Number], _new: bool, g: &mut [Number]) -> bool {
        g[0] = x[self.c()] * x[1] * x[2] * x[3];
        g[1] = x[..4].iter().map(|v| v * v).sum();
        if self.copy {
            g[2] = x[0] - x[4];
        }
        true
    }
    fn eval_jac_g(&mut self, x: Option<&[Number]>, _new: bool, mode: SparsityRequest<'_>) -> bool {
        let c = self.c();
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                irow[..8].copy_from_slice(&[0, 0, 0, 0, 1, 1, 1, 1]);
                jcol[..8].copy_from_slice(&[c as Index, 1, 2, 3, 0, 1, 2, 3]);
                if self.copy {
                    irow[8..].copy_from_slice(&[2, 2]);
                    jcol[8..].copy_from_slice(&[0, 4]);
                }
            }
            SparsityRequest::Values { values } => {
                let x = x.unwrap();
                values[0] = x[1] * x[2] * x[3];
                values[1] = x[c] * x[2] * x[3];
                values[2] = x[c] * x[1] * x[3];
                values[3] = x[c] * x[1] * x[2];
                for j in 0..4 {
                    values[4 + j] = 2.0 * x[j];
                }
                if self.copy {
                    values[8..].copy_from_slice(&[1.0, -1.0]);
                }
            }
        }
        true
    }
    fn eval_h(
        &mut self,
        x: Option<&[Number]>,
        _new: bool,
        of: Number,
        lambda: Option<&[Number]>,
        _new_lambda: bool,
        mode: SparsityRequest<'_>,
    ) -> bool {
        // The dense lower triangle, by rows.
        let at = |i: usize, j: usize| {
            let (i, j) = (i.max(j), i.min(j));
            i * (i + 1) / 2 + j
        };
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                for i in 0..self.n() {
                    for j in 0..=i {
                        irow[at(i, j)] = i as Index;
                        jcol[at(i, j)] = j as Index;
                    }
                }
            }
            SparsityRequest::Values { values } => {
                let (x, l, c) = (x.unwrap(), lambda.unwrap(), self.c());
                values.fill(0.0);
                values[at(0, 0)] += of * 2.0 * x[3];
                values[at(1, 0)] += of * x[3];
                values[at(2, 0)] += of * x[3];
                values[at(3, 0)] += of * (2.0 * x[0] + x[1] + x[2]);
                values[at(3, 1)] += of * x[0];
                values[at(3, 2)] += of * x[0];
                values[at(c, 1)] += l[0] * x[2] * x[3];
                values[at(c, 2)] += l[0] * x[1] * x[3];
                values[at(c, 3)] += l[0] * x[1] * x[2];
                values[at(2, 1)] += l[0] * x[c] * x[3];
                values[at(3, 1)] += l[0] * x[c] * x[2];
                values[at(3, 2)] += l[0] * x[c] * x[1];
                for j in 0..4 {
                    values[at(j, j)] += l[1] * 2.0;
                }
            }
        }
        true
    }
    fn get_var_con_metadata(&mut self, var: &mut MetaData, con: &mut MetaData) -> bool {
        let n = self.n();
        var.integers
            .insert("block".into(), (10..10 + n as Index).collect());
        con.integers
            .insert("block".into(), (20..22 + Index::from(self.copy)).collect());
        true
    }
    fn finalize_solution(&mut self, sol: Solution<'_>, _d: &IpoptData, _q: &IpoptCq) {
        self.x = sol.x.to_vec();
        self.obj = Some(sol.obj_value);
    }
}

// ---------------------------------------------------------------------------
// The provider
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum Event {
    /// `qp_solver` was called: `[n_x, n_s, n_c, n_d]` and the `block` labels.
    Build {
        layout: Option<[Index; 4]>,
        labels: Option<Vec<Index>>,
    },
    /// A QP of these dimensions came to `solver`, warm or cold.
    Solve {
        solver: usize,
        n: usize,
        m: usize,
        warm: bool,
    },
    Begin {
        groups: Vec<Vec<usize>>,
        survivors: Vec<usize>,
        kept_rows: Vec<usize>,
        n_rows: usize,
        taken: bool,
    },
    End,
    Forget,
}

thread_local! {
    /// A test runs on one thread, and so do its solves.
    static LOG: RefCell<Vec<Event>> = const { RefCell::new(Vec::new()) };
}

fn log(e: Event) {
    LOG.with(|l| l.borrow_mut().push(e));
}

fn take_log() -> Vec<Event> {
    LOG.with(|l| std::mem::take(&mut *l.borrow_mut()))
}

struct Provider;

impl LinearSolverProvider for Provider {
    fn name(&self) -> &'static str {
        "qp_rec"
    }
    fn register_options(&self, r: &RegisteredOptions) -> Result<(), SolverException> {
        r.add_string_option(
            "qp_rec_solver",
            "What the provider's qp_solver returns.",
            "wrap",
            &[
                ("wrap", "a recording solver"),
                ("none", "no solver"),
                ("fail", "an error"),
                ("misfit", "a solver whose solutions are one variable short"),
                ("error", "a solver that fails every QP"),
                ("infeasible", "a solver that calls every QP infeasible"),
            ],
            "",
        )?;
        r.add_bool_option(
            "qp_rec_presolve",
            "Whether the solver takes presolved QPs.",
            true,
            "",
        )?;
        Ok(())
    }
    fn aug_system_solver(
        &self,
        ctx: &AugSolverContext<'_>,
    ) -> Result<Box<dyn AugSystemSolver>, String> {
        Ok(ctx.standard(ctx.default_backend()))
    }
    fn qp_solver(&self, ctx: &QpSolverContext<'_>) -> Result<Option<Box<dyn QpSolver>>, String> {
        let (kind, _) = ctx
            .options
            .get_string_value("qp_rec_solver", ctx.prefix)
            .map_err(|e| e.to_string())?;
        let (presolve, _) = ctx
            .options
            .get_bool_value("qp_rec_presolve", ctx.prefix)
            .map_err(|e| e.to_string())?;
        let meta = ctx.metadata.lock().unwrap().clone();
        log(Event::Build {
            layout: meta.as_ref().map(|m| [m.n_x, m.n_s, m.n_c, m.n_d]),
            labels: meta.and_then(|m| m.integers.get("block").cloned()),
        });
        let id = LOG.with(|l| {
            let builds = |e: &&Event| matches!(e, Event::Build { .. });
            l.borrow().iter().filter(builds).count()
        });
        match kind.as_str() {
            "none" => Ok(None),
            // Worded like a factorization the SQP would try to recover from.
            "fail" => Err("the inertia is singular".into()),
            _ => Ok(Some(Box::new(Recorder {
                id,
                presolve,
                misfit: kind == "misfit",
                error: kind == "error",
                infeasible: kind == "infeasible",
                inner: ParametricActiveSetSolver::new(ctx.default_backend()),
            }))),
        }
    }
}

struct Recorder {
    id: usize,
    presolve: bool,
    misfit: bool,
    error: bool,
    infeasible: bool,
    inner: ParametricActiveSetSolver,
}

impl Recorder {
    fn log(&self, qp: &QpProblem, warm: bool) {
        log(Event::Solve {
            solver: self.id,
            n: qp.n,
            m: qp.m,
            warm,
        });
    }
    fn answer(&self, mut sol: QpSolution) -> Result<QpSolution, QpError> {
        if self.error {
            return Err(QpError::LinearSolverFailure("out of memory".into()));
        }
        if self.infeasible {
            sol.status = QpStatus::Infeasible;
            sol.x.fill(0.0);
        }
        if self.misfit {
            sol.x.pop();
        }
        Ok(sol)
    }
}

// Only the required methods and the hooks this test is about: the other
// defaults must do for a solver written outside POUNCE.
impl QpSolver for Recorder {
    fn solve(
        &mut self,
        qp: &QpProblem,
        ws: Option<&QpWarmStart>,
        opts: &QpOptions,
    ) -> Result<QpSolution, QpError> {
        self.log(qp, ws.is_some());
        self.inner.solve(qp, ws, opts).and_then(|s| self.answer(s))
    }
    fn solve_parametric(
        &mut self,
        _qp_prev: &QpProblem,
        _sol_prev: &QpSolution,
        _qp_new: &QpProblem,
        _opts: &QpOptions,
    ) -> Result<QpSolution, QpError> {
        unreachable!("the SQP does not trace QPs parametrically")
    }
    fn solve_with_working_set(
        &mut self,
        qp: &QpProblem,
        working: &WorkingSet,
        opts: &QpOptions,
    ) -> Result<QpSolution, QpError> {
        self.log(qp, true);
        self.inner
            .solve_with_working_set(qp, working, opts)
            .and_then(|s| self.answer(s))
    }
    fn begin_presolved(&mut self, r: &QpReduction<'_>) -> bool {
        log(Event::Begin {
            groups: r.var_groups(),
            survivors: r.survivors.to_vec(),
            kept_rows: r.kept_rows.to_vec(),
            n_rows: r.n_rows,
            taken: self.presolve,
        });
        self.presolve
    }
    fn end_presolved(&mut self) {
        log(Event::End);
    }
    fn forget_matrices(&mut self) {
        log(Event::Forget);
        self.inner.forget_matrices();
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn app(options: &[(&str, &str)]) -> IpoptApplication {
    static PROVIDER: Provider = Provider;
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| register_linear_solver_provider(&PROVIDER).unwrap());
    take_log();
    let mut app = IpoptApplication::new();
    app.initialize().unwrap();
    app.options_mut()
        .set_integer_value("print_level", 0, true, false)
        .unwrap();
    set(&mut app, "linear_solver", "qp_rec");
    for (k, v) in options {
        set(&mut app, k, v);
    }
    app
}

fn set(app: &mut IpoptApplication, key: &str, value: &str) {
    let o = app.options_mut();
    let ok = if let Ok(v) = value.parse::<Number>() {
        o.set_numeric_value(key, v, true, false)
    } else {
        o.set_string_value(key, value, true, false)
    };
    assert!(ok.unwrap(), "{key}={value}");
}

fn solve(app: &mut IpoptApplication, model: Hs071) -> (ApplicationReturnStatus, Hs071) {
    let tnlp = Rc::new(RefCell::new(model));
    let status = app.optimize_tnlp(Rc::clone(&tnlp) as Rc<RefCell<dyn TNLP>>);
    let model = std::mem::replace(&mut *tnlp.borrow_mut(), Hs071::new(false));
    (status, model)
}

fn assert_optimum(status: ApplicationReturnStatus, model: &Hs071) {
    assert_eq!(status, ApplicationReturnStatus::SolveSucceeded);
    let f = model.obj.expect("no objective");
    assert!((f - 17.014_017_3).abs() < 1e-5, "f = {f}");
}

/// The dimensions of every QP in `log`, and the solvers they went to.
fn solves(log: &[Event]) -> Vec<(usize, usize, usize)> {
    log.iter()
        .filter_map(|e| match *e {
            Event::Solve { solver, n, m, .. } => Some((solver, n, m)),
            _ => None,
        })
        .collect()
}

fn builds(log: &[Event]) -> usize {
    let is_build = |e: &&Event| matches!(e, Event::Build { .. });
    log.iter().filter(is_build).count()
}

const SQP: (&str, &str) = ("algorithm", "active-set-sqp");

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// Every step QP of the SQP goes to the one solver the provider built, and
/// it was built knowing the layout and the labels: `x` rows, slacks,
/// equality rows, inequality rows.
#[test]
fn the_sqp_solves_its_step_qps_on_the_providers_solver() {
    let mut app = app(&[SQP]);
    let (status, model) = solve(&mut app, Hs071::new(false));
    assert_optimum(status, &model);
    let log = take_log();
    assert_eq!(
        log[0],
        Event::Build {
            layout: Some([4, 1, 1, 1]),
            labels: Some(vec![10, 11, 12, 13, 20, 21, 20]),
        }
    );
    assert_eq!(builds(&log), 1);
    let s = solves(&log);
    assert!(s.iter().all(|&q| q == (1, 4, 2)), "{s:?}");
    assert!(s.len() as Index >= app.statistics().sqp_qp_solves);
    // The first QP is cold and later ones are warm-started.
    assert!(matches!(log[1], Event::Solve { warm: false, .. }));
    assert!(matches!(log.last(), Some(Event::Solve { warm: true, .. })));
}

/// The metadata is the current model's, on a re-solve of another one too,
/// and is that of the interior point's solve before it.
#[test]
fn a_second_solve_gets_the_second_models_metadata() {
    let mut app = app(&[SQP]);
    for copy in [false, true, false] {
        let (status, model) = solve(&mut app, Hs071::new(copy));
        assert_optimum(status, &model);
        let Event::Build { layout, labels } = take_log().swap_remove(0) else {
            panic!("no build");
        };
        if copy {
            assert_eq!(layout, Some([5, 1, 2, 1]));
            assert_eq!(labels, Some(vec![10, 11, 12, 13, 14, 20, 21, 22, 20]));
        } else {
            assert_eq!(layout, Some([4, 1, 1, 1]));
        }
        set(&mut app, "algorithm", "interior-point");
        let (status, model) = solve(&mut app, Hs071::new(!copy));
        assert_optimum(status, &model);
        assert!(take_log().is_empty(), "no active-set phase ran");
        set(&mut app, "algorithm", "active-set-sqp");
    }
}

/// `Ok(None)` leaves the step QPs on POUNCE's solver and FERAL: the same
/// solve, bit for bit, as `linear_solver=feral`, in every active-set phase.
#[test]
fn a_provider_without_a_qp_solver_changes_nothing() {
    for phase in [
        &[SQP][..],
        &[("crossover", "yes")],
        &[("ipm_sqp_handover", "yes"), ("ipm_sqp_handover_tol", "0.1")],
    ] {
        let run = |solver: &str| {
            let mut app = app(phase);
            set(&mut app, "qp_rec_solver", "none");
            set(&mut app, "linear_solver", solver);
            let (status, model) = solve(&mut app, Hs071::new(true));
            assert_optimum(status, &model);
            let log = take_log();
            assert!(solves(&log).is_empty());
            (model.x, app.statistics().iteration_count, builds(&log))
        };
        let (x, iters, asked) = run("qp_rec");
        assert!(asked > 0, "{phase:?}: the provider was not asked");
        let (x_feral, iters_feral, _) = run("feral");
        assert_eq!((x, iters), (x_feral, iters_feral), "{phase:?}");
    }
}

/// Crossover, on the branch that ends with its one step-3 QP.
#[test]
fn crossover_solves_its_qp_on_the_providers_solver() {
    let mut app = app(&[("crossover", "yes")]);
    let (status, model) = solve(&mut app, Hs071::new(false));
    assert_optimum(status, &model);
    let report = app.crossover_report().expect("crossover ran");
    assert_eq!(report.phase, Some(CrossoverPhase::EqpStep), "{report:?}");
    let log = take_log();
    assert_eq!(
        log[0],
        Event::Build {
            layout: Some([4, 1, 1, 1]),
            labels: Some(vec![10, 11, 12, 13, 20, 21, 20]),
        }
    );
    assert_eq!(builds(&log), 1);
    assert_eq!(solves(&log), vec![(1, 4, 2)]);
    // On the bound, which the interior point leaves it a barrier term from.
    assert_eq!(model.x[0], 1.0);
}

/// An early handover, on the branch where one QP is not enough and the SQP
/// continues: it does so on the same solver, which is told that the first
/// QP's matrices are gone.
#[test]
fn a_handover_keeps_one_solver_for_the_whole_attempt() {
    let mut app = app(&[("ipm_sqp_handover", "yes"), ("ipm_sqp_handover_tol", "1")]);
    let (status, model) = solve(&mut app, Hs071::new(false));
    assert_optimum(status, &model);
    let report = app.handover_report().expect("a handover was attempted");
    assert!(report.accepted_at_iter.is_some(), "{report:?}");
    let last = report.last.as_ref().unwrap();
    assert_eq!(last.phase, Some(CrossoverPhase::ActiveSet), "{last:?}");
    let attempts = report.attempts as usize;
    let log = take_log();
    assert_eq!(builds(&log), attempts, "one solver per attempt");
    let of_last: Vec<_> = solves(&log)
        .into_iter()
        .filter(|s| s.0 == attempts)
        .collect();
    assert!(of_last.len() > 1, "{log:?}");
    let forget = log.iter().rposition(|e| *e == Event::Forget).unwrap();
    assert_eq!(solves(&log[..forget]).last(), Some(&(attempts, 4, 2)));
    assert_eq!(solves(&log[forget..]).len(), of_last.len() - 1);
}

/// `sqp_qp_presolve=yes`, in the SQP and in crossover. The solver that takes
/// reduced QPs is told the map before each and that it is over after; the
/// one that declines them is never given one. Both end at the optimum.
#[test]
fn a_presolved_qp_comes_with_its_map_or_not_at_all() {
    for phase in [SQP, ("crossover", "yes")] {
        for takes in ["yes", "no"] {
            let mut app = app(&[
                phase,
                ("sqp_qp_presolve", "yes"),
                ("qp_rec_presolve", takes),
            ]);
            let (status, model) = solve(&mut app, Hs071::new(true));
            assert_optimum(status, &model);
            assert!((model.x[0] - model.x[4]).abs() < 1e-8);
            let log = take_log();
            // `x₄ = x₀` is the second equality, QP row 1 of
            // [sphere, copy, product].
            let maps: Vec<&Event> = log
                .iter()
                .filter(|e| matches!(e, Event::Begin { .. }))
                .collect();
            assert!(!maps.is_empty(), "{phase:?}: nothing was presolved");
            for map in maps {
                let Event::Begin {
                    groups,
                    survivors,
                    kept_rows,
                    n_rows,
                    taken,
                } = map
                else {
                    unreachable!()
                };
                assert_eq!(*taken, takes == "yes");
                assert_eq!((kept_rows.as_slice(), *n_rows), (&[0, 2][..], 3));
                assert_eq!(groups.len(), 4);
                assert!(groups.contains(&vec![0, 4]), "{groups:?}");
                for (g, s) in groups.iter().zip(survivors) {
                    assert!(g.contains(s), "{groups:?} {survivors:?}");
                }
            }
            // Reduced QPs come between a taken map and its end, unreduced
            // ones outside.
            let mut inside = false;
            for e in &log {
                match e {
                    Event::Begin { taken, .. } => {
                        assert!(!inside);
                        inside = *taken;
                    }
                    Event::End => {
                        assert!(inside, "ended a reduction that was not taken");
                        inside = false;
                    }
                    Event::Solve { n, m, .. } => {
                        assert_eq!((*n, *m), if inside { (4, 2) } else { (5, 3) });
                    }
                    _ => {}
                }
            }
            assert!(!inside);
            let reduced = solves(&log).iter().any(|s| s.1 == 4);
            assert_eq!(reduced, takes == "yes", "{phase:?}");
        }
    }
}

/// A provider that cannot build its solver, or whose solver returns a
/// solution of the wrong size, fails the SQP. POUNCE's solver does not
/// answer for it, and nothing panics.
#[test]
fn a_broken_qp_solver_fails_the_sqp() {
    for broken in ["fail", "misfit"] {
        let mut app = app(&[SQP, ("qp_rec_solver", broken)]);
        let (status, _) = solve(&mut app, Hs071::new(false));
        assert_eq!(status, ApplicationReturnStatus::InternalError, "{broken}");
    }
}

/// In crossover and handover the same solver declines the attempt, and the
/// interior point's answer stands. So does one that solves no QP: from the
/// converged point step 4 passes its first KKT test and would be accepted.
#[test]
fn a_broken_qp_solver_declines_crossover_and_handover() {
    for broken in ["fail", "misfit", "error", "infeasible"] {
        let mut app = app(&[
            ("crossover", "yes"),
            ("ipm_sqp_handover", "yes"),
            ("ipm_sqp_handover_tol", "0.1"),
            ("qp_rec_solver", broken),
        ]);
        let (status, model) = solve(&mut app, Hs071::new(false));
        assert_optimum(status, &model);
        assert!(!app.crossover_report().unwrap().accepted(), "{broken}");
        let handover = app.handover_report().unwrap();
        assert!(handover.attempts > 0, "{broken}");
        assert_eq!(handover.accepted_at_iter, None, "{broken}");
    }
}
