//! gh#1277: two linear equalities that contradict each other.
//!
//! ```text
//! minimize    (x0 - 2)² + x1²
//! subject to  x0 + x1 = 1
//!             s·x0 + s·x1 = c·s
//!             -10 ≤ x0, x1 ≤ 10,   start (0.5, 0.2)
//! ```
//!
//! With `c = 2` the model is infeasible, and bound propagation cannot see it:
//! over the box each row alone is satisfiable. On `06b014f` the base solve
//! spent 249 iterations reaching `Infeasible_Problem_Detected` and the
//! second-opinion ladder 5,035 more confirming it.
//!
//! The rule branches three ways (parallel and inconsistent, parallel and
//! consistent, not parallel), and the inconsistent branch is reached two ways
//! (through `presolve=yes`, and through the ladder's probe on a run without
//! presolve). One test per branch, the inconsistent ones at more than one
//! row scale, and one for a gap small enough that the solver accepts a point
//! (#380: that must not be called proved infeasible).

// Test code: a panicking unwrap/expect is the test failing, as intended.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::cell::RefCell;
use std::rc::Rc;

use pounce_algorithm::application::IpoptApplication;
use pounce_common::types::Number;
use pounce_nlp::return_codes::ApplicationReturnStatus;
use pounce_nlp::tnlp::{
    BoundsInfo, IndexStyle, InfeasibilityProof, IpoptCq, IpoptData, Linearity, NlpInfo, Solution,
    SparsityRequest, StartingPoint, TNLP,
};
use pounce_restoration::second_opinion_driver::{SecondOpinionOutcome, run_second_opinion_ladder};

/// Row 0 is `x0 + x1 = 1`; row 1 is `a·x = rhs` with `a = (a0, a1)`.
struct TwoRows {
    a: [Number; 2],
    rhs: Number,
    x: Option<[Number; 2]>,
}

impl TwoRows {
    fn parallel(s: Number, c: Number) -> Self {
        Self {
            a: [s, s],
            rhs: c * s,
            x: None,
        }
    }
}

impl TNLP for TwoRows {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        Some(NlpInfo {
            n: 2,
            m: 2,
            nnz_jac_g: 4,
            nnz_h_lag: 2,
            index_style: IndexStyle::C,
        })
    }
    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        b.x_l.fill(-10.0);
        b.x_u.fill(10.0);
        b.g_l.copy_from_slice(&[1.0, self.rhs]);
        b.g_u.copy_from_slice(&[1.0, self.rhs]);
        true
    }
    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        if sp.init_x {
            sp.x.copy_from_slice(&[0.5, 0.2]);
        }
        true
    }
    fn eval_f(&mut self, x: &[Number], _n: bool) -> Option<Number> {
        Some((x[0] - 2.0).powi(2) + x[1] * x[1])
    }
    fn eval_grad_f(&mut self, x: &[Number], _n: bool, g: &mut [Number]) -> bool {
        g[0] = 2.0 * (x[0] - 2.0);
        g[1] = 2.0 * x[1];
        true
    }
    fn eval_g(&mut self, x: &[Number], _n: bool, g: &mut [Number]) -> bool {
        g[0] = x[0] + x[1];
        g[1] = self.a[0] * x[0] + self.a[1] * x[1];
        true
    }
    fn eval_jac_g(&mut self, _x: Option<&[Number]>, _n: bool, mode: SparsityRequest<'_>) -> bool {
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                irow.copy_from_slice(&[0, 0, 1, 1]);
                jcol.copy_from_slice(&[0, 1, 0, 1]);
            }
            SparsityRequest::Values { values } => {
                values.copy_from_slice(&[1.0, 1.0, self.a[0], self.a[1]]);
            }
        }
        true
    }
    fn eval_h(
        &mut self,
        _x: Option<&[Number]>,
        _n: bool,
        obj: Number,
        _lambda: Option<&[Number]>,
        _nl: bool,
        mode: SparsityRequest<'_>,
    ) -> bool {
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                irow.copy_from_slice(&[0, 1]);
                jcol.copy_from_slice(&[0, 1]);
            }
            SparsityRequest::Values { values } => values.fill(2.0 * obj),
        }
        true
    }
    fn get_constraints_linearity(&mut self, types: &mut [Linearity]) -> bool {
        types.fill(Linearity::Linear);
        true
    }
    fn finalize_solution(&mut self, s: Solution<'_>, _d: &IpoptData, _c: &IpoptCq) {
        self.x = Some([s.x[0], s.x[1]]);
    }
}

fn quiet_app(presolve: bool, extra: &[(&str, &str)]) -> IpoptApplication {
    let mut app = IpoptApplication::new();
    let opts = app.options_mut();
    opts.set_integer_value("print_level", 0, true, false)
        .unwrap();
    opts.set_string_value("sb", "yes", true, false).unwrap();
    opts.set_string_value("presolve", if presolve { "yes" } else { "no" }, true, false)
        .unwrap();
    for (k, v) in extra {
        opts.set_string_value(k, v, true, false).unwrap();
    }
    app.initialize().unwrap();
    app
}

/// Solve as the frontends do: presolve wrapped outside the application when
/// it is on, then the ladder on whatever the base solve returned.
fn solve(
    model: TwoRows,
    presolve: bool,
) -> (
    ApplicationReturnStatus,
    i32,
    SecondOpinionOutcome,
    Vec<String>,
    Rc<RefCell<TwoRows>>,
) {
    solve_with(model, presolve, &[])
}

fn solve_with(
    model: TwoRows,
    presolve: bool,
    extra: &[(&str, &str)],
) -> (
    ApplicationReturnStatus,
    i32,
    SecondOpinionOutcome,
    Vec<String>,
    Rc<RefCell<TwoRows>>,
) {
    let mut app = quiet_app(presolve, extra);
    let user = Rc::new(RefCell::new(model));
    let inner: Rc<RefCell<dyn TNLP>> = user.clone();
    let tnlp = pounce_presolve::wrap_from_options(inner, app.options()).unwrap();
    let status = app.optimize_tnlp(Rc::clone(&tnlp));
    let stats = app.statistics();
    let base_iters = stats.spent_iteration_count();
    let mut lines = Vec::new();
    let outcome = run_second_opinion_ladder(&mut app, tnlp, status, stats, &mut |l| {
        lines.push(l.to_string())
    });
    (status, base_iters, outcome, lines, user)
}

const PROOF: Option<InfeasibilityProof> = Some(InfeasibilityProof::ParallelRows {
    first: 0,
    second: 1,
});

/// The issue's run: no presolve. The base solve still runs, but the ladder
/// sees the proof before its first rung and runs none of them, and the proof
/// settles the verdict: the run ships `Infeasible_Problem_Detected` whatever
/// the base solve ended on.
#[test]
fn without_presolve_the_ladder_runs_no_rung_on_a_proved_model() {
    let (status, _, outcome, lines, _) = solve(TwoRows::parallel(1.0, 2.0), false);
    // This bare application (no restoration provider wired, unlike the
    // frontends and the issue's probe, which saw `Infeasible_Problem_Detected`)
    // ends the base solve `Restoration_Failed`. That is the branch this test
    // needs: a proof must promote a verdict that is not already infeasible
    // (review of gh#1278: the `.sol` reported 500 under a proved model).
    assert_eq!(
        status,
        ApplicationReturnStatus::RestorationFailed,
        "the fixture no longer reaches the promotion branch"
    );
    assert!(outcome.tried.is_empty(), "ran {:?}", outcome.tried);
    assert_eq!(
        outcome.status,
        ApplicationReturnStatus::InfeasibleProblemDetected,
        "a proof settles the verdict"
    );
    assert_eq!(
        outcome.base_status, status,
        "the base solve's own verdict is kept"
    );
    assert_eq!(outcome.proved_infeasible, PROOF);
    assert!(
        lines
            .iter()
            .any(|l| l.contains("presolve proves the model infeasible")
                && l.contains("linear constraints 0 and 1")),
        "{lines:#?}"
    );
}

/// With presolve on, the proof ends the run before any iteration, at row
/// scales across four orders and either sign. (Below `|s| ≈ 1e-2`, the
/// default `acceptable_constr_viol_tol`, the scaled row's gap is one the
/// solver's acceptable exit could close, and no proof is issued;
/// `pounce_presolve::parallel_rows` tests that boundary.)
#[test]
fn with_presolve_the_proof_ends_the_run_before_any_iteration() {
    for s in [1.0, 0.1, 1e3, -7.5] {
        let (status, base_iters, outcome, _, _) = solve(TwoRows::parallel(s, 2.0), true);
        assert_eq!(
            status,
            ApplicationReturnStatus::InfeasibleProblemDetected,
            "s = {s}"
        );
        assert_eq!(base_iters, 0, "s = {s}: the solve must not run");
        assert!(outcome.tried.is_empty(), "s = {s}: ran {:?}", outcome.tried);
        assert_eq!(outcome.proved_infeasible, PROOF, "s = {s}");
    }
}

/// The consistent branch: the same pair with `c = 1` is the one-row model
/// written twice. Nothing is proved, and with or without presolve the solve
/// reaches that model's optimum `(1.5, -0.5)`.
#[test]
fn a_consistent_parallel_pair_solves_to_the_single_row_optimum() {
    for presolve in [false, true] {
        for s in [1.0, 1e-3, 1e3] {
            let (_, _, outcome, _, user) = solve(TwoRows::parallel(s, 1.0), presolve);
            assert_eq!(
                outcome.status,
                ApplicationReturnStatus::SolveSucceeded,
                "presolve={presolve} s={s}"
            );
            assert_eq!(outcome.proved_infeasible, None);
            let x = user.borrow().x.expect("finalize_solution ran");
            assert!(
                (x[0] - 1.5).abs() < 1e-6 && (x[1] + 0.5).abs() < 1e-6,
                "presolve={presolve} s={s}: x = {x:?}"
            );
        }
    }
}

/// The non-parallel branch: `x0 + x1 = 1` and `x0 - x1 = 2` share a pattern
/// but meet at `(1.5, -0.5)`. Nothing is proved and the solve succeeds.
#[test]
fn non_parallel_rows_on_one_pattern_are_not_proved() {
    for presolve in [false, true] {
        let model = TwoRows {
            a: [1.0, -1.0],
            rhs: 2.0,
            x: None,
        };
        let (_, _, outcome, _, user) = solve(model, presolve);
        assert_eq!(outcome.status, ApplicationReturnStatus::SolveSucceeded);
        assert_eq!(outcome.proved_infeasible, None);
        let x = user.borrow().x.expect("finalize_solution ran");
        assert!(
            (x[0] - 1.5).abs() < 1e-6 && (x[1] + 0.5).abs() < 1e-6,
            "{x:?}"
        );
    }
}

/// #380, measured while fixing gh#1277: at `x0 + x1 = 1 + 1e-6` the solve
/// without presolve ends `Solved_To_Acceptable_Level`. A first version of the
/// pairwise proof certified the gap at `tol` and reported the same model
/// proved infeasible with `presolve=yes`. Certified only past
/// `acceptable_constr_viol_tol` across the pair, it now gets one answer
/// either way.
#[test]
fn a_gap_the_solver_accepts_gets_the_same_answer_with_and_without_presolve() {
    let model = || TwoRows {
        a: [1.0, 1.0],
        rhs: 1.0 + 1e-6,
        x: None,
    };
    let (_, _, plain, _, _) = solve(model(), false);
    let (_, _, presolved, _, _) = solve(model(), true);
    assert_eq!(plain.proved_infeasible, None);
    assert_eq!(presolved.proved_infeasible, None);
    assert_ne!(
        plain.status,
        ApplicationReturnStatus::InfeasibleProblemDetected,
        "the solver accepts a point here; the fixture no longer tests #380"
    );
    assert_eq!(plain.status, presolved.status);
}

/// `second_opinion=off` (gh#1274) turns the ladder off, and the probe with
/// it: with no rung to run there is nothing for a proof to save, so the run
/// reports exactly what it did before gh#1277, with no proof and no
/// `second_opinion` block.
#[test]
fn second_opinion_off_runs_no_probe() {
    let mut app = IpoptApplication::new();
    let opts = app.options_mut();
    opts.set_integer_value("print_level", 0, true, false)
        .unwrap();
    opts.set_string_value("sb", "yes", true, false).unwrap();
    opts.set_string_value("second_opinion", "off", true, false)
        .unwrap();
    app.initialize().unwrap();
    let tnlp: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(TwoRows::parallel(1.0, 2.0)));
    let status = app.optimize_tnlp(Rc::clone(&tnlp));
    let stats = app.statistics();
    let mut lines = Vec::new();
    let outcome = run_second_opinion_ladder(&mut app, tnlp, status, stats, &mut |l| {
        lines.push(l.to_string())
    });
    assert_eq!(outcome.proved_infeasible, None, "{lines:#?}");
    assert!(outcome.tried.is_empty());
    assert!(!outcome.reportable());
    assert!(
        !lines.iter().any(|l| l.contains("presolve proves")),
        "{lines:#?}"
    );
}

/// `infeasibility_presolve_retry=no` keeps presolve off the run, probe
/// included (review of gh#1278): the probe is rung 6's presolve, and a
/// caller who disabled that rung may have done it because presolve
/// misbehaves on their model. The ladder then runs its other rungs as it did
/// before gh#1277, and nothing is proved.
#[test]
fn infeasibility_presolve_retry_no_runs_no_probe() {
    let (_, _, outcome, lines, _) = solve_with(
        TwoRows::parallel(1.0, 2.0),
        false,
        &[("infeasibility_presolve_retry", "no")],
    );
    assert_eq!(outcome.proved_infeasible, None, "{lines:#?}");
    assert!(!outcome.tried.is_empty(), "the other rungs still run");
    assert!(
        !outcome.tried.contains(&"presolve=yes"),
        "{:?}",
        outcome.tried
    );
    assert!(
        !lines.iter().any(|l| l.contains("presolve proves")),
        "{lines:#?}"
    );
}
