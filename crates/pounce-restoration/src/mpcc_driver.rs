//! Driver for models with declared complementarity pairs: runs the stages
//! [`pounce_algorithm::mpcc`] prescribes on a [`MpccTnlp`] — the Scholtes
//! continuation and the exact product both, keeping the strongly stationary
//! answer with the lower objective; the ℓ₁ penalty only if neither answers —
//! and reports what it found ([`Reported`]).
//!
//! The policy — stage order, the relaxation schedule, the warm-start
//! options, what counts as an answer — lives in `pounce_algorithm::mpcc`.
//! This module runs the solves, the split the second-opinion ladder uses.
//!
//! Three things a library driver has to get right:
//!
//! * **Only the reported answer reaches the caller's model.** The wrapper
//!   defers `finalize_solution`; every stage's result is captured from it,
//!   and the accepted one (or, if none is accepted, the exact-product stage's,
//!   which is what a plain solve of the lowered model would have reported —
//!   never a relaxed stage's, whose success is on the relaxation) is
//!   forwarded once, at the end.
//! * **Options are restored to set-ness.** Every option a stage writes is
//!   snapshotted before the first stage with `OptionsList::snapshot_entry`
//!   and restored after the last, so a knob the caller never set is unset
//!   again rather than written back as whatever it resolved to. That includes
//!   the [`SAFE_DEFAULTS`] every stage runs under (no bound relaxation),
//!   which apply only where the caller did not set the option.
//! * **The caller wires restoration.** No stage changes an option the
//!   restoration sub-solver is built from, so the provider the caller set is
//!   used as is.

use std::cell::RefCell;
use std::rc::Rc;

use pounce_algorithm::application::IpoptApplication;
use pounce_algorithm::mpcc::{
    BCheck, BCheckLimits, BVerdict, Certificate, CertificateInput, EXACT_STAGE_TAU,
    FINISH_BUDGET_FLOOR, MpccStage, POLISH_TRIGGER, RUNG_RETRY_FLOOR, Reported, SAFE_DEFAULTS,
    SCHOLTES_SCHEDULE, STAGES, StationarityClass, Strategy, TOUCHED_OPTIONS, accepts, answers,
    answers_agree, b_check_budget, branch_bounds, budgeted_max_iter, certify,
    check_b_stationarity_until, compared, complementarity_gap, converged, coupled_budget,
    exact_opinion_budget, finish_budget, finish_drifted, kept_if_nothing_better, largest_product,
    natural_residual, opinion_rung_budget, polish_class, polish_objective_ok, polish_tightened,
    relaxation_slack, replaces_answer, schedule_opinion_budget, skips_cold_solve,
    warm_rung_max_iter, warm_start_assignments,
};
use pounce_common::types::{Index, Number};
use pounce_nlp::SolveStatistics;
use pounce_nlp::alg_types::SolverReturn;
use pounce_nlp::mpcc::{ComplementarityPair, Lift, Lowering, MpccTnlp, StartOverride};
use pounce_nlp::return_codes::ApplicationReturnStatus;
use pounce_nlp::tnlp::{
    BoundsInfo, IndexStyle, IpoptCq, IpoptData, NlpInfo, SparsityRequest, StartingPoint, TNLP,
};
use pounce_nlp::units_tnlp::{Units, UnitsTnlp, index_offset, power_of_two};

/// One lowered solve.
#[derive(Debug, Clone)]
pub struct MpccSolveRecord {
    pub stage: MpccStage,
    /// `None` for an exact-product solve, `Some(τ)` for a relaxed one.
    pub tau: Option<Number>,
    pub status: ApplicationReturnStatus,
    /// The solve's iteration count: every attempt inside the call, a
    /// `mu_strategy_fallback` re-solve's, a gh#983 scale re-solve's and a
    /// gh#884 dual-divergence retry's included
    /// (`SolveStatistics::spent_iteration_count`).
    pub iterations: usize,
    /// What the driver's iteration budgets read
    /// (`SolveStatistics::budget_iteration_count`): `iterations` without a
    /// gh#983 or gh#884 re-solve's other attempt, the count they were
    /// measured and tuned against before `iterations` counted it. Kept apart
    /// so that reporting the true cost does not move a budget, and with it a
    /// trajectory.
    pub budget_iterations: usize,
    pub max_abs_product: Number,
    /// Wall-clock seconds of the whole `optimize_tnlp` call, retries and
    /// second opinions inside it included.
    pub seconds: Number,
    /// The declared model's objective at the solve's point, in the model's
    /// own sense (not the relaxation's or the penalty's); infinite when the
    /// solve returned no point or the model does not evaluate there. Which
    /// stage found the better branch is read off this column (gh#1481).
    pub objective: Number,
}

/// What the branch re-solve of a nearly biactive answer did
/// ([`natural_residual`]). Recorded whenever it ran.
#[derive(Debug, Clone)]
pub struct PolishRecord {
    /// The re-solved point replaced the answer.
    pub taken: bool,
    /// The answer's largest `min(|G|, |H|)` before the re-solve.
    pub residual_before: Number,
    /// The same at the re-solved point; `+inf` if it was not measured.
    pub residual_after: Number,
    /// Why the re-solved point was not taken; `None` when it was.
    pub reason: Option<String>,
}

/// What the driver reports.
#[derive(Debug, Clone)]
pub struct MpccOutcome {
    /// The status of the solve whose answer was forwarded to the model.
    pub status: ApplicationReturnStatus,
    /// Its statistics (iteration count of that solve alone; see
    /// [`Self::total_iterations`] for the whole run).
    pub statistics: SolveStatistics,
    /// The stage that produced an accepted (strongly stationary) answer, if
    /// any. `None` when the reported point is a fallback: see
    /// [`Self::reported`] and [`Self::fallback`].
    pub accepted_by: Option<MpccStage>,
    /// The stage whose weakly stationary point is reported when no stage
    /// answered, if that is what was reported.
    pub fallback: Option<MpccStage>,
    /// Which point was reported, and on what grounds.
    pub reported: Reported,
    /// The `complementarity_strategy` the run used.
    pub strategy: Strategy,
    /// Every lowered solve, in order.
    pub solves: Vec<MpccSolveRecord>,
    pub total_iterations: usize,
    /// The forwarded point and its complementarity violation (`|G·H|`, or the
    /// positive part on a mixed pair's rows). The violation is in the units the
    /// pairs were measured in, which are the model's unless a side is small in
    /// them (the run then says so).
    pub x: Vec<Number>,
    pub max_abs_product: Number,
    /// Which stationarity class the forwarded point satisfies
    /// ([`pounce_algorithm::mpcc::certify`]); `None` only if the model could
    /// not be evaluated there.
    pub certificate: Option<Certificate>,
    /// The B-stationarity check of the forwarded point
    /// ([`pounce_algorithm::mpcc::check_b_stationarity`]), run when the point
    /// is feasible and not certified S (S implies B). `None` when it did not
    /// run there.
    pub b_check: Option<BCheck>,
    /// Branch NLPs that moved the point off a non-B-stationary one.
    pub escapes: usize,
    /// Pairs whose row was lifted into a variable (`complementarity_lift`).
    pub lifted: usize,
    /// The forwarded point's largest `min(|G|, |H|)` over its pairs
    /// ([`natural_residual`]): how complementary it is, in the units of the
    /// pair sides as [`Self::max_abs_product`] has them. `None` when the model
    /// could not be evaluated there.
    pub natural_residual: Option<Number>,
    /// The branch re-solve, when it ran.
    pub polish: Option<PolishRecord>,
    /// The `natural_residual` above which the branch re-solve runs
    /// (`POLISH_TRIGGER · tol`), so a reader can tell a residual the driver
    /// left alone on purpose from one it failed to tighten.
    pub polish_threshold: Number,
}

impl MpccOutcome {
    /// The solve report's `complementarity` block. One conversion, shared by
    /// the CLI's `--json-output` and Python's `report_path`, so the two
    /// frontends cannot describe the same run differently.
    pub fn report_info(&self) -> pounce_solve_report::ComplementarityInfo {
        use pounce_algorithm::mpcc::StationarityClass;
        use pounce_solve_report::{
            ComplementarityBStationarityInfo, ComplementarityCertificateInfo, ComplementarityInfo,
            ComplementarityPolishInfo, ComplementaritySolveInfo,
        };
        // JSON has no infinity; a quantity that was not measured is `null`.
        let finite = |v: Number| v.is_finite().then_some(v);
        ComplementarityInfo {
            strategy: self.strategy.name().to_string(),
            accepted_by: self.accepted_by.map(|s| s.label().to_string()),
            fallback: self.fallback.map(|s| s.label().to_string()),
            reported: match self.reported {
                Reported::Answer(_) => "answer",
                Reported::WeakFallback(_) => "weak_fallback",
                Reported::FeasibleUncertified(_) => "feasible_uncertified",
                Reported::Verdict => "verdict",
            }
            .to_string(),
            summary: pounce_algorithm::mpcc::describe_outcome(
                self.reported,
                self.solves.len(),
                self.total_iterations,
                self.max_abs_product,
                self.certificate.as_ref(),
            ),
            solves: self
                .solves
                .iter()
                .map(|r| ComplementaritySolveInfo {
                    stage: r.stage.label().to_string(),
                    tau: r.tau,
                    status: r.status.upstream_name().to_string(),
                    iterations: r.iterations,
                    max_abs_product: finite(r.max_abs_product),
                    seconds: finite(r.seconds),
                    objective: finite(r.objective),
                })
                .collect(),
            total_iterations: self.total_iterations,
            max_abs_product: finite(self.max_abs_product),
            certificate: self
                .certificate
                .as_ref()
                .map(|c| ComplementarityCertificateInfo {
                    class: match c.class {
                        StationarityClass::S => "S",
                        StationarityClass::W => "W",
                        StationarityClass::None => "none",
                        StationarityClass::NotSearched => "not_searched",
                    }
                    .to_string(),
                    n_pairs: c.n_pairs,
                    n_biactive: c.n_biactive,
                    n_neither: c.n_neither,
                    multipliers_unique: c.multipliers_unique,
                    residual: finite(c.residual),
                    resid_tol: finite(c.resid_tol),
                    tight: c.tight,
                    primal_violation: finite(c.primal_violation),
                    feasible: c.feasible,
                }),
            b_stationarity: self.b_check.as_ref().map(|bc| {
                use pounce_algorithm::mpcc::BVerdict;
                let (verdict, reason) = match &bc.verdict {
                    BVerdict::B => ("B", None),
                    BVerdict::NotB { .. } => ("not_B", None),
                    BVerdict::NotChecked(why) => ("not_checked", Some(why.to_string())),
                };
                ComplementarityBStationarityInfo {
                    verdict: verdict.to_string(),
                    reason,
                    n_biactive: bc.n_biactive,
                    branches_solved: bc.branches_solved,
                    enumerated: bc.enumerated,
                }
            }),
            escapes: self.escapes,
            lifted: self.lifted,
            natural_residual: self.natural_residual.and_then(finite),
            polish: self.polish.as_ref().map(|p| ComplementarityPolishInfo {
                taken: p.taken,
                residual_before: finite(p.residual_before),
                residual_after: finite(p.residual_after),
                reason: p.reason.clone(),
            }),
            polish_threshold: finite(self.polish_threshold),
        }
    }
}

#[derive(Clone)]
struct Captured {
    status: ApplicationReturnStatus,
    solver_return: SolverReturn,
    statistics: SolveStatistics,
    x: Vec<Number>,
    z_l: Vec<Number>,
    z_u: Vec<Number>,
    lambda: Vec<Number>,
    max_abs_product: Number,
    /// What a relaxed point's product slack buys, to first order
    /// ([`relaxation_slack`]): the margin a relaxed point is allowed over a
    /// finish. `0` for an exact-product point (`Eq`/`Ineq`): its products
    /// are residuals within `constr_viol_tol`, not slack it was granted, and
    /// at a point where MFCQ fails their multipliers can be large enough
    /// that `|λ|·p` would let two different branches agree. `+inf` with no
    /// point.
    slack: Number,
    /// The point's [`complementarity_gap`] in the inner model: how far above
    /// its branch's optimum stopping at tolerance can leave it. `+inf` with
    /// no point, or when the model declines an evaluation.
    gap: Number,
    /// Whether the point came from an exact-product solve (`Eq`/`Ineq`),
    /// not a relaxation: a continuation whose finish did not converge keeps
    /// its last relaxed point, which is an answer but not a solution of the
    /// exact product.
    exact_lowering: bool,
}

impl Captured {
    fn warm(&self) -> StartOverride {
        StartOverride {
            x: self.x.clone(),
            z_l: self.z_l.clone(),
            z_u: self.z_u.clone(),
            lambda: self.lambda.clone(),
        }
    }
}

/// The coupled continuation's law, `τ = max(floor, COUPLED_TAU_PER_MU · μ)`,
/// never cut by more than a factor [`COUPLED_MAX_CUT`] per `μ` update.
/// CCOpt's proportional relaxation update uses the same ratio; the cap keeps a
/// sharp `μ` drop from collapsing the relaxation in one step.
const COUPLED_TAU_PER_MU: Number = 1.0;
/// See [`COUPLED_TAU_PER_MU`].
const COUPLED_MAX_CUT: Number = 0.1;

/// Whether finish attempt `a` came closer than `b`: one that returned a
/// point beats one that did not, a converged one beats one that did not, and
/// otherwise the smaller product violation wins.
fn closer_finish(a: Option<&Captured>, b: Option<&Captured>) -> bool {
    let rank = |c: &Captured| (!c.x.is_empty(), converged(c.status));
    match (a, b) {
        (None, _) => false,
        (Some(_), None) => true,
        (Some(a), Some(b)) => {
            let (ra, rb) = (rank(a), rank(b));
            ra > rb || (ra == rb && a.max_abs_product < b.max_abs_product)
        }
    }
}

/// How an exact finish is started from a relaxed point.
#[derive(Debug, Clone, Copy, PartialEq)]
enum FinishStart {
    /// The relaxed point and its duals, the barrier where it ended.
    Warm,
    /// The same, with the barrier restarted at this `μ`.
    WarmAtMu(Number),
    /// The relaxed point alone: fresh duals, the default barrier start.
    Primal,
}

/// The coupled continuation's finish attempts, in order (measured on
/// `relu_nn`: no one of them converges on every model, and each converges
/// where some other fails).
const COUPLED_FINISH_STARTS: [FinishStart; 3] = [
    FinishStart::WarmAtMu(1e-6),
    FinishStart::Warm,
    FinishStart::Primal,
];

/// Each coupled finish attempt's iteration budget. A finish that converges
/// from the coupled endpoint takes a few dozen iterations; one that does not
/// runs to its limit.
const COUPLED_FINISH_BUDGET: usize = 100;

/// What the finish on a relaxed point's branch came to.
enum BranchFinish {
    /// Kept: a tight answer on the branch, every product zero.
    Answered(Box<Captured>),
    /// It ran out of its budget. The exact product, the harder problem from
    /// the same point, then converges on few models and only on its first
    /// start: on 91 NOSBENCH models, 2 of 14, none on the second or third.
    OutOfBudget,
    /// It failed quickly, or its point is no tight answer: the relaxed
    /// point's smaller sides do not name the branch, and the exact product,
    /// which leaves it open, is worth its full set of starts.
    Refused,
    /// The relaxed point is not itself a tight answer, or the run halted.
    NotTried,
}

/// The narration of a continuation whose first relaxation did not solve.
fn first_rung_failed(stage: MpccStage, status: ApplicationReturnStatus) -> String {
    format!(
        "pounce: complementarity: {} did not solve its first relaxation (τ = {:.0e}, {status:?}); \
         trying the next formulation.",
        stage.label(),
        SCHOLTES_SCHEDULE[0],
    )
}

/// Iterations of the attempt that produced `c`'s point.
fn point_iterations(c: &Captured) -> usize {
    c.statistics.iteration_count.max(0) as usize
}

/// The start of a branch solve warm from `c`: the whole point, with the
/// product rows' multipliers zeroed. Those come from whichever lowering
/// produced the point (an exact product's can take either sign), and on the
/// branch, with one side of each pair held at zero, the rows are inactive and
/// their multiplier is 0. `m_inner` is the row the products start at.
///
/// Warm rather than from `x` alone: the branch can be nonconvex, and from `x`
/// the solve is pushed `bound_push` off its bounds and may settle in another
/// well (a capacity best response from CapacityEquilibriaBenchmarks.jl moved
/// 5.5e-5 above its global optimum to remove a residual of 1.6e-8).
fn branch_start(c: &Captured, m_inner: usize) -> StartOverride {
    let mut start = c.warm();
    if let Some(rows) = start.lambda.get_mut(m_inner..) {
        rows.fill(0.0);
    }
    start
}

/// Solve `inner` with `pairs` declared complementary; see the module docs.
/// `report` receives one line per stage transition (what the console shows
/// at `print_level > 0`). Errors only if the pairs cannot be lowered — the
/// reason is the [`MpccTnlp::new`] refusal.
///
/// The caller's `max_wall_time` / `max_cpu_time` bound the whole run, not
/// each lowered solve (gh#1279, the rule gh#1176 set for the second-opinion
/// ladder): the run clock starts here and is held until the driver returns,
/// so every lowered solve spends what is left of it, written as that solve's
/// own limit too, for an arm that measures from its own start. A solve that
/// runs out ends the ladder, as a stop from the intermediate callback does.
pub fn solve_mpcc(
    app: &mut IpoptApplication,
    inner: Rc<RefCell<dyn TNLP>>,
    pairs: Vec<ComplementarityPair>,
    report: &mut dyn FnMut(&str),
) -> Result<MpccOutcome, String> {
    // An outer driver that holds the clock already owns the run; otherwise
    // the run starts here. The hold is put back on every exit, a panic's
    // included: the CLI's FFI guard and the Python frontend keep the
    // application after catching one, and a stuck hold would charge every
    // later solve on it to this run.
    let outer_hold = app.run_clock_held();
    let wall0 = pounce_common::utils::wallclock_time();
    // The run starts here, and so does its trajectory count (gh#1291): each
    // lowered solve below is one more trajectory of it. Restored on every exit.
    let _trajectory_run = (!outer_hold).then(pounce_nlp::trajectory::start_run);
    if !outer_hold {
        app.set_run_clock((wall0, pounce_common::utils::cpu_time()));
        app.hold_run_clock(true);
        // gh#1373: the run's evaluation tally starts with its clock.
        app.start_run_eval_count();
    }
    // gh#1373: the certificate and polish checks evaluate the inner model
    // directly, between the lowered solves; count them into the run too.
    let inner = app.count_run_evals(inner);
    // Each lowered solve is charged what is left of the run as its own
    // `max_wall_time` / `max_cpu_time` and restarts the clock's origin; the
    // caller's entries and this run's origin are put back here too, on every
    // exit, so a panicking solve cannot leave them shrunk (review of #1280).
    let saved = (
        app.options().snapshot_entry("max_wall_time"),
        app.options().snapshot_entry("max_cpu_time"),
        app.run_clock(),
    );
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        solve_in_pair_units(app, inner, pairs, report)
    }));
    let (wall, cpu, origin) = saved;
    app.options_mut().restore_entry("max_wall_time", wall);
    app.options_mut().restore_entry("max_cpu_time", cpu);
    app.set_run_clock(origin);
    app.hold_run_clock(outer_hold);
    let mut out = result.unwrap_or_else(|p| std::panic::resume_unwind(p));
    // gh#1373: every stage's evaluations and every direct check's, not the
    // last stage's alone.
    if let Ok(o) = out.as_mut() {
        app.write_run_eval_counts(&mut o.statistics);
    }
    if let Ok(o) = out.as_mut()
        && !outer_hold
    {
        // A held clock records no per-solve run time; the run is this call.
        o.statistics.run_wallclock_time_secs = pounce_common::utils::wallclock_time() - wall0;
    }
    out
}

/// Hands the model the answer a run ended with.
type Forward = Box<dyn FnOnce()>;

/// The run as the model states it, and where its answer is not complementary and
/// strongly stationary in units of the model's own sizes ([`pair_units`]) another
/// one in those.
///
/// The second needs a reason because a size is often a guess: a start near zero
/// is the usual one for the side that ends there. Where the pairs are of ordinary
/// size ([`PairUnits::small`] is false) it also needs sizes that are known, and
/// its answer has to hold as the model states it too.
fn solve_in_pair_units(
    app: &mut IpoptApplication,
    inner: Rc<RefCell<dyn TNLP>>,
    pairs: Vec<ComplementarityPair>,
    report: &mut dyn FnMut(&str),
) -> Result<MpccOutcome, String> {
    let sizes = pair_units(&inner, &pairs);
    let (given, forward) = solve_mpcc_on_run_clock(app, Rc::clone(&inner), pairs.clone(), report)?;
    let sense = app
        .options()
        .get_numeric_value("obj_scaling_factor", "")
        .map_or(1.0, |(v, _)| if v < 0.0 { -1.0 } else { 1.0 });
    let halted = matches!(
        given.status,
        ApplicationReturnStatus::UserRequestedStop
            | ApplicationReturnStatus::MaximumCpuTimeExceeded
            | ApplicationReturnStatus::MaximumWallTimeExceeded
    );
    let grounds = |out: &MpccOutcome| match out.reported {
        Reported::Answer(_) => 3,
        Reported::WeakFallback(_) => 2,
        Reported::FeasibleUncertified(_) => 1,
        Reported::Verdict => 0,
    };
    let Some(sizes) = sizes
        .filter(|s| !halted && given.x.len() == s.start.len())
        .filter(|s| s.small || (s.known && grounds(&given) > 0))
        .and_then(|s| s.with_objective(&inner, &given.x))
    else {
        forward();
        return Ok(given);
    };
    let units = &sizes.units;
    let scaled: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(UnitsTnlp::new(
        Rc::clone(&inner),
        units.clone(),
        &sizes.info,
    )));
    // The grounds the certificate gives at `x`, and the largest product.
    let judged = |model: &Rc<RefCell<dyn TNLP>>, x: &[Number]| {
        let Some(at) = model_at(model, x, sense) else {
            return (0, Number::NAN);
        };
        let at = at.input(&pairs, 1e-8, 1e-4);
        let most = match certify(&at).class {
            StationarityClass::S | StationarityClass::NotSearched => 3,
            StationarityClass::W => 2,
            StationarityClass::None => 1,
        };
        (most, largest_product(&at))
    };
    // The grounds that are left when the answer is judged in units of the sizes.
    let stands = match judged(&scaled, &units.enter(&given.x)) {
        (most, product) if product <= PAIR_PRODUCT => grounds(&given).min(most),
        _ => 0,
    };
    let enough = if sizes.small { 3 } else { grounds(&given) };
    // A solve that failed, unlike one that ended off the pairs, says nothing
    // about units. It takes sizes that are known.
    if stands >= enough || (!sizes.known && grounds(&given) == 0) {
        forward();
        return Ok(given);
    }
    let objective = match units.f {
        1.0 => String::new(),
        f => format!(" Objective values from here on are {f:e} times the model's."),
    };
    report(&format!(
        "pounce: complementarity: the sizes of the model's variables, rows and objective are far \
         from 1, and the answer is not complementary and strongly stationary in units of those \
         sizes; solving again in them.{objective}",
    ));
    // An answer that is none in these units gives way to a failure found in them.
    let misled = sizes.small && stands == 0 && grounds(&given) > 0;
    // With sizes that are guesses, one whose pairs hold in them is a point of the
    // model all the same, and is not given up for one with a worse objective.
    let a_point = !sizes.known
        && model_at(&scaled, &units.enter(&given.x), sense)
            .and_then(|at| natural_residual(&at.input(&pairs, 1e-8, 1e-4)))
            .is_some_and(|(residual, _)| residual <= PAIR_RESIDUAL);
    let worse = |own: &MpccOutcome| {
        let own_f = sense * units.objective(own.statistics.final_objective);
        let given_f = sense * given.statistics.final_objective;
        own_f > given_f + 1e-6 * given_f.abs().max(1.0)
    };
    let better = |own: &MpccOutcome| {
        if grounds(own) <= stands || sizes.small {
            return grounds(own) > stands;
        }
        // Where one side is far smaller than another the model's units can read a
        // pair as biactive that is not, and the answer as weakly stationary.
        let holds = judged(&inner, &units.leave(&own.x)).0;
        let own_f = units.objective(own.statistics.final_objective);
        let lower = sense * own_f < sense * given.statistics.final_objective;
        holds >= grounds(&given) || (holds == 2 && lower)
    };
    let (mut out, forward) = match solve_mpcc_on_run_clock(app, scaled, pairs.clone(), report) {
        Ok((mut own, own_forward)) if (misled || better(&own)) && !(a_point && worse(&own)) => {
            leave_units(&mut own, units, &inner);
            own.solves.splice(0..0, given.solves);
            (own, own_forward)
        }
        Ok((own, _)) => {
            report(&format!(
                "pounce: complementarity: the answer in those units is no better ({:?}, {:?}); \
                 keeping the first one.",
                own.status, own.reported,
            ));
            let mut given = given;
            given.solves.extend(own.solves);
            (given, forward)
        }
        Err(_) => (given, forward),
    };
    out.total_iterations = out.solves.iter().map(|s| s.iterations).sum();
    forward();
    Ok(out)
}

/// The smallest size of a pair's product, and of either of its sides, that is
/// left alone ([`pair_units`]).
const PAIR_PRODUCT_MIN: Number = 1e-2;
const PAIR_SIDE_MIN: Number = 1e-3;
/// A start this far below the largest one is a zero that a sum of terms of that
/// size came to, not a size. Capacity models start a side at `4.4e-16` beside
/// others near `10`; in units of that, an answer of `-322.5` with products of
/// `1.6e-10` was not complementary, and gave way to one of `0`.
const START_ROUNDING: Number = 64.0 * Number::EPSILON;
/// The largest product an answer may have in units of the pairs' sides: ten
/// times the last `τ`.
const PAIR_PRODUCT: Number = 1e-7;

/// How far from zero the smaller side of a pair may be, in units of its size,
/// for the pair to hold.
const PAIR_RESIDUAL: Number = 1e-4;

/// Units this near to 1, in powers of two, say nothing the caller's do not.
const NEAR_ONE: Number = 7.0;

/// What a model's variables and rows are measured in ([`pair_units`]).
struct PairUnits {
    units: Units,
    info: NlpInfo,
    /// The product of a pair is small because of what its two sides are measured
    /// in.
    small: bool,
    /// Every size of a side came from a box.
    known: bool,
    /// The start, in the model's units.
    start: Vec<Number>,
}

impl PairUnits {
    /// The same with a unit for the objective: the largest it changes by over the
    /// size of one variable, at the start or at `x`. `None` if every unit is near
    /// 1 and the pairs are not small.
    ///
    /// The certificate reads its residual against the largest entry of the whole
    /// model, but no less than 1. An objective of `1e-4` on lengths in
    /// millimetres passed as strongly stationary away from any stationary point.
    fn with_objective(mut self, inner: &Rc<RefCell<dyn TNLP>>, x: &[Number]) -> Option<Self> {
        let mut most = 0.0_f64;
        for at in [&self.start[..], x] {
            if let Some(m) = model_at(inner, at, 1.0) {
                most = (m.grad_f.iter().zip(&self.units.x))
                    .map(|(g, u)| (g * u).abs())
                    .filter(|t| t.is_finite())
                    .fold(most, Number::max);
            }
        }
        if most > 0.0 {
            self.units.f = power_of_two(1.0 / most);
        }
        let units = &self.units;
        let far = |v: &Number| v.log2().abs() > NEAR_ONE;
        let any = units.x.iter().any(far) || units.g.iter().any(far) || far(&units.f);
        (self.small || any).then_some(self)
    }
}

/// Units for every variable and row, a side of a pair or not: which of them are
/// at a bound is decided by absolute numbers too.
///
/// Whether a pair is complementary is decided by its product against absolute
/// numbers (the last `τ` is `1e-8`), and whether it is nearly biactive by the
/// smaller of its sides. A length in metres and a force in kilonewtons, both
/// near `1e-3`, passed with a product of `1e-9` at a point where each side was
/// a tenth of its size.
///
/// A variable is sized by its box, else by its start; a row by its terms at the
/// start. One that shows no size there keeps the caller's unit, and so does one
/// whose start is what rounding leaves of a zero ([`START_ROUNDING`]).
fn pair_units(inner: &Rc<RefCell<dyn TNLP>>, pairs: &[ComplementarityPair]) -> Option<PairUnits> {
    let mut t = inner.borrow_mut();
    let info = t.get_nlp_info()?;
    let (n, m, nnz) = (info.n as usize, info.m as usize, info.nnz_jac_g as usize);
    let (mut x_l, mut x_u, mut g_l, mut g_u) =
        (vec![0.0; n], vec![0.0; n], vec![0.0; m], vec![0.0; m]);
    if !t.get_bounds_info(BoundsInfo {
        x_l: &mut x_l,
        x_u: &mut x_u,
        g_l: &mut g_l,
        g_u: &mut g_u,
    }) {
        return None;
    }
    let mut x = vec![0.0; n];
    let (mut z_l, mut z_u, mut lambda) = (vec![0.0; n], vec![0.0; n], vec![0.0; m]);
    if !t.get_starting_point(StartingPoint {
        init_x: true,
        x: &mut x,
        init_z: false,
        z_l: &mut z_l,
        z_u: &mut z_u,
        init_lambda: false,
        lambda: &mut lambda,
    }) {
        return None;
    }
    const NONE: Number = 1e19;
    let known = |v: Number| if v > 0.0 && v.is_finite() { v } else { 1.0 };
    let boxed = |j: usize| x_l[j] > -NONE && x_u[j] < NONE;
    let rounding = START_ROUNDING * x.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let size: Vec<Number> = (0..n)
        .map(|j| match boxed(j) {
            true => known(x_u[j] - x_l[j]),
            false if x[j].abs() <= rounding => 1.0,
            false => known(x[j].abs()),
        })
        .collect();
    let (mut ir, mut jc, mut v) = (vec![0 as Index; nnz], vec![0 as Index; nnz], vec![0.0; nnz]);
    if !t.eval_jac_g(
        None,
        false,
        SparsityRequest::Structure {
            irow: &mut ir,
            jcol: &mut jc,
        },
    ) || !t.eval_jac_g(Some(&x), true, SparsityRequest::Values { values: &mut v })
    {
        return None;
    }
    let off = index_offset(&info);
    let mut row = vec![0.0_f64; m];
    for ((i, j), v) in ir.iter().zip(&jc).zip(&v) {
        let term = &mut row[*i as usize - off];
        *term = term.max((v * size[*j as usize - off]).abs());
    }
    let units = Units {
        x: size.iter().map(|v| power_of_two(*v)).collect(),
        f: 1.0,
        g: row.iter().map(|v| power_of_two(1.0 / known(*v))).collect(),
    };
    let mut ordinary = true;
    for p in pairs {
        if p.var >= n || p.row >= m {
            return None;
        }
        let (g, h) = (size[p.var], known(row[p.row]));
        ordinary &= g * h >= PAIR_PRODUCT_MIN && g.min(h) >= PAIR_SIDE_MIN;
    }
    let mut paired = vec![false; m];
    for p in pairs {
        paired[p.row] = true;
    }
    let known = pairs.iter().all(|p| boxed(p.var))
        && (ir.iter().zip(&jc))
            .all(|(i, j)| !paired[*i as usize - off] || boxed(*j as usize - off));
    Some(PairUnits {
        units,
        info,
        small: !ordinary,
        known,
        start: x,
    })
}

/// The outcome of a run in `units` as one of `model`: the point, the objective,
/// the multipliers and the violations. The products, the natural residual and
/// the optimality errors stay in the units they were judged in.
fn leave_units(out: &mut MpccOutcome, units: &Units, model: &Rc<RefCell<dyn TNLP>>) {
    out.x = units.leave(&out.x);
    let s = &mut out.statistics;
    s.final_objective = units.objective(s.final_objective);
    s.final_obj_scaling_factor *= units.f;
    s.final_total_obj_scaling_factor *= units.f;
    if let Some(mm) = out
        .certificate
        .as_mut()
        .and_then(|c| c.multipliers.as_mut())
    {
        mm.lambda = units.lambda(&mm.lambda);
        mm.z_l = units.bound_duals(&mm.z_l);
        mm.z_u = units.bound_duals(&mm.z_u);
    }
    if let Some(at) = model_at(model, &out.x, 1.0) {
        let beyond = |v: &[Number], l: &[Number], u: &[Number]| {
            (v.iter().zip(l).zip(u)).fold(0.0_f64, |a, ((v, l), u)| a.max(l - v).max(v - u))
        };
        out.statistics.final_unscaled_constr_viol = beyond(&at.g, &at.g_l, &at.g_u);
        out.statistics.final_declared_box_viol = beyond(&at.x, &at.x_l, &at.x_u);
    }
}

fn solve_mpcc_on_run_clock(
    app: &mut IpoptApplication,
    inner: Rc<RefCell<dyn TNLP>>,
    pairs: Vec<ComplementarityPair>,
    report: &mut dyn FnMut(&str),
) -> Result<(MpccOutcome, Forward), String> {
    let lift = match app
        .options()
        .get_string_value("complementarity_lift", "")
        .map(|(v, _)| v)
        .as_deref()
    {
        Ok("yes") => Lift::Yes,
        Ok("no") => Lift::No,
        // `auto` lifts on the exact-Hessian path only. Under limited memory
        // it lost two answers of the 30 MacMPEC models it lifts
        // (design-cent-3: no answer, against S unlifted; pack-comp2p-32: the
        // weak fallback, against S) and took 27% more iterations on the rest
        // (68,524 against 53,746), where the exact path gains. The Python
        // frontend and the CasADi plugin select limited memory on their own
        // when there is no exact Hessian, so this is not a rare path.
        _ if app
            .options()
            .get_string_value("hessian_approximation", "")
            .is_ok_and(|(v, _)| v == "limited-memory") =>
        {
            Lift::No
        }
        _ => Lift::Auto,
    };
    let wrapper = Rc::new(RefCell::new(MpccTnlp::with_lift(
        Rc::clone(&inner),
        pairs,
        Lowering::Eq,
        lift,
    )?));
    wrapper.borrow_mut().set_defer_inner_finalize(true);
    let n_lifted = wrapper.borrow().n_lifted();
    if n_lifted > 0 {
        report(&format!(
            "pounce: complementarity: {n_lifted} of {} pairs lifted (complementarity_lift).",
            wrapper.borrow().pairs().len()
        ));
    }
    let lowered: Rc<RefCell<dyn TNLP>> = wrapper.clone();

    let tol = app
        .options()
        .get_numeric_value("constr_viol_tol", "")
        .map(|(v, _)| v)
        .unwrap_or(1e-4);
    let snapshot: Vec<_> = TOUCHED_OPTIONS
        .iter()
        .map(|&k| (k, app.options().snapshot_entry(k)))
        .collect();
    let restore = |app: &mut IpoptApplication| {
        for (k, s) in &snapshot {
            app.options_mut().restore_entry(k, s.clone());
        }
    };
    // The caller's options plus the safe defaults it did not set itself:
    // what every stage starts from.
    let user_set: Vec<&str> = SAFE_DEFAULTS
        .iter()
        .map(|(k, _)| *k)
        .filter(|k| app.options().names().any(|n| n.eq_ignore_ascii_case(k)))
        .collect();
    let baseline = |app: &mut IpoptApplication| {
        restore(app);
        for (k, v) in SAFE_DEFAULTS {
            if !user_set.contains(&k) {
                let _ = app.options_mut().read_from_str(&format!("{k} {v}\n"), true);
            }
        }
    };

    // The caller's own iteration limit: a budgeted stage never exceeds it.
    let caller_max_iter = app
        .options()
        .get_integer_value("max_iter", "")
        .map(|(v, _)| v)
        .unwrap_or(3000);
    // A budget is the driver's own decision to stop, so a budgeted solve
    // that reaches it runs without `mu_strategy_fallback`, which would
    // otherwise treat the cap as a stall and spend a second budget on a
    // flipped-schedule re-solve. Unless the caller set the option: then it
    // is theirs. Unbudgeted solves (the continuation's rungs) keep it.
    let caller_set_fallback = matches!(
        app.options().get_bool_value("mu_strategy_fallback", ""),
        Ok((_, true))
    );
    let set_budget = |app: &mut IpoptApplication, budget: usize| {
        let it = budgeted_max_iter(budget, caller_max_iter);
        let _ = app
            .options_mut()
            .read_from_str(&format!("max_iter {it}\n"), true);
        if !caller_set_fallback {
            let _ = app
                .options_mut()
                .read_from_str("mu_strategy_fallback no\n", true);
        }
    };

    let mut solves: Vec<MpccSolveRecord> = Vec::new();
    // The exact-product stage's result: what a plain solve of the lowered
    // model says, and so the verdict reported when no stage answers. A
    // relaxed solve's "success" is a success on the relaxation, never on the
    // model.
    let mut exact: Option<Captured> = None;
    // The first stage that returned a point, standing in for `exact` if
    // that stage was refused before iteration 0.
    let mut first: Option<Captured> = None;
    // A lowered solve the caller's intermediate callback stopped: the
    // ladder ends there and that solve is reported. Set by `run` itself, so
    // no solve can stop unnoticed; every caller of `run` leaves on it
    // (`halted()`) before starting another.
    let stopped: RefCell<Option<Captured>> = RefCell::new(None);
    // A lowered solve that spent the caller's `max_wall_time` /
    // `max_cpu_time`, which cover the whole run (gh#1279). No solve starts
    // after it (`halted()`); it is reported as `stopped` is unless the ladder
    // already holds an answer, which a later stage's running out of time
    // does not take back.
    let timed_out: RefCell<Option<Captured>> = RefCell::new(None);
    // The best S answer so far, with the model's objective there.
    let mut accepted: Option<(MpccStage, Captured, Option<Certificate>, Number)> = None;
    // The first stage that certified only W: the answer if no later stage
    // certifies S.
    let mut weak: Option<(MpccStage, Captured, Option<Certificate>)> = None;
    // The best S answer whose residual is only inside the `sqrt(tol)` band
    // (not `tight`): an answer if no formulation produces a tight one, but it
    // does not end the ladder -- a later stage may land on the same point
    // more accurately (CALIPSO ball-in-cup: the continuation's acceptable-
    // level point, residual 5e-5, against the penalty's 7e-8).
    let mut loose: Option<(MpccStage, Captured, Option<Certificate>, Number)> = None;
    // The first stage that converged with every product in tolerance but
    // did not certify as stationary: reported only if nothing certifies.
    let mut physical: Option<(MpccStage, Captured, Option<Certificate>)> = None;
    let solver_tol = app
        .options()
        .get_numeric_value("tol", "")
        .map(|(v, _)| v)
        .unwrap_or(1e-8);
    // `obj_scaling_factor < 0` is upstream's spelling of "maximize": the
    // stage comparison and the certificate work on the minimized `σ·f`.
    let sense = app
        .options()
        .get_numeric_value("obj_scaling_factor", "")
        .map_or(1.0, |(v, _)| if v < 0.0 { -1.0 } else { 1.0 });
    let pairs = wrapper.borrow().pairs().to_vec();
    let strategy = app
        .options()
        .get_string_value("complementarity_strategy", "")
        .ok()
        .and_then(|(v, _)| Strategy::parse(&v))
        .unwrap_or(Strategy::Both);
    // The coupling rides the interior-point loop's μ updates
    // (`TNLP::update_with_barrier`); under another engine (`algorithm =
    // active-set-sqp`) τ would never move, and the coupled solve would only
    // spend its budget before the schedule took over.
    let interior_point = app
        .options()
        .get_string_value("algorithm", "")
        .map_or(true, |(v, _)| v == "interior-point");
    let route = app
        .options()
        .get_string_value("complementarity_continuation", "")
        .map_or_else(|_| "both".to_string(), |(v, _)| v);
    let coupled = interior_point && route != "schedule";
    let both_routes = coupled && route == "both";

    // One lowered solve: options already set by the caller of `run`.
    let run = |app: &mut IpoptApplication,
               stage: MpccStage,
               lowering: Lowering,
               start: Option<StartOverride>,
               solves: &mut Vec<MpccSolveRecord>|
     -> Captured {
        {
            let mut w = wrapper.borrow_mut();
            // The l1 penalty stage solves the model unlifted. The penalty
            // makes every equality row elastic and keeps inequalities hard,
            // so on the lifted model it would soften each lifted row
            // `g - s_H w = c`, the paired row's own feasibility, hard when
            // unlifted, and add two elastic variables per lifted pair: a
            // different, larger subproblem. Measured on MacMPEC
            // pack-comp1p-32 / pack-comp2p-32 (492 pairs lifted): the penalty
            // went from 255 / 310 iterations (3 s) to max_iter (3000, 220 s).
            // Every other stage solves the model as `complementarity_lift`
            // set it; a no-op when nothing was lifted.
            w.set_lift(stage != MpccStage::Penalty);
            // A solve refused before iteration 0 never reaches
            // `finalize_solution`, so without this it would report the
            // previous stage's point and products under its own status.
            w.clear_capture();
            w.set_lowering(lowering);
            w.set_start_override(start);
        }
        // Timed here, around the whole call: the statistics' wall clock
        // describes the last attempt inside it, and a retry or second
        // opinion within the call resets it (ieee300_reserve_q98: 2.9 s of
        // 20 s by the statistics).
        // What is left of the run, written as this solve's own limit as
        // well (review of #1280): the interior point and the active-set SQP
        // measure their deadline from the held run clock, but an arm that
        // reads `max_wall_time` from its own start would otherwise get the
        // caller's whole limit again. `RunBudget::charge_rung` does the same
        // for the second-opinion ladder. The caller's entries and the run's
        // origin are put back after the solve.
        let charged = {
            let (wall_left, cpu_left) = app.run_time_left();
            (wall_left.is_some() || cpu_left.is_some()).then(|| {
                let saved = (
                    app.options().snapshot_entry("max_wall_time"),
                    app.options().snapshot_entry("max_cpu_time"),
                    app.run_clock(),
                );
                // Both options are bounded below by 0, exclusive: a spent
                // limit is written as the smallest one, so the solve stops
                // at its first check with the time-limit status.
                let floor = |t: Number| t.max(1e-9);
                app.charge_next_solve_to_run(wall_left.map(floor), cpu_left.map(floor));
                saved
            })
        };
        let t0 = std::time::Instant::now();
        let status = app.optimize_tnlp(Rc::clone(&lowered));
        let seconds = t0.elapsed().as_secs_f64();
        if let Some((wall, cpu, origin)) = charged {
            app.options_mut().restore_entry("max_wall_time", wall);
            app.options_mut().restore_entry("max_cpu_time", cpu);
            app.set_run_clock(origin);
        }
        let statistics = app.statistics();
        let w = wrapper.borrow();
        // Complementarity violation: `|G·H|` for one-sided pairs, the positive
        // part for a mixed pair's rows; `+inf` when the solve returned no point.
        let max_abs_product = w.last_violation();
        let lam = w.last_lambda();
        let m_inner = w.m_inner();
        let slack = match lowering {
            _ if w.last_x().is_empty() => Number::INFINITY,
            Lowering::Relaxed(_) | Lowering::Coupled { .. } => {
                relaxation_slack(w.last_products(), lam.get(m_inner..).unwrap_or(&[]))
            }
            _ => 0.0,
        };
        let gap = if w.last_x().is_empty() {
            Number::INFINITY
        } else {
            gap_at(
                &inner,
                w.last_x(),
                w.last_z_l(),
                w.last_z_u(),
                lam.get(..m_inner).unwrap_or(&[]),
            )
        };
        let cap = Captured {
            status,
            solver_return: w.last_status().unwrap_or(SolverReturn::InternalError),
            statistics: statistics.clone(),
            x: w.last_x().to_vec(),
            z_l: w.last_z_l().to_vec(),
            z_u: w.last_z_u().to_vec(),
            lambda: w.last_lambda().to_vec(),
            max_abs_product,
            slack,
            gap,
            exact_lowering: matches!(lowering, Lowering::Eq | Lowering::Ineq),
        };
        let objective = if cap.x.is_empty() {
            Number::INFINITY
        } else {
            objective_at(&inner, &cap.x)
        };
        solves.push(MpccSolveRecord {
            stage,
            // The `τ` the solve ended at: a coupled solve's last.
            tau: w.current_tau(),
            status,
            iterations: statistics.spent_iteration_count().max(0) as usize,
            budget_iterations: statistics.budget_iteration_count().max(0) as usize,
            max_abs_product: cap.max_abs_product,
            seconds,
            objective,
        });
        match status {
            ApplicationReturnStatus::UserRequestedStop => {
                stopped.borrow_mut().get_or_insert_with(|| cap.clone());
            }
            ApplicationReturnStatus::MaximumWallTimeExceeded
            | ApplicationReturnStatus::MaximumCpuTimeExceeded => {
                timed_out.borrow_mut().get_or_insert_with(|| cap.clone());
            }
            _ => {}
        }
        cap
    };
    let halted = || stopped.borrow().is_some() || timed_out.borrow().is_some();
    // The caller's own stop. It ends the run where it lands, with nothing
    // handed over; a time limit instead ends the *stage*, which still offers
    // the converged points it holds: a point the ladder accepts when the
    // solve after it fails is no worse when that solve runs out of time
    // (gh#1482: on a 500-bus security-constrained OPF the coupled solve
    // converged to products of 1e-8 in 17 s, the limit landed in one of the
    // 74 s of finishes after it, and the run reported no answer).
    let user_stopped = || stopped.borrow().is_some();

    // The finish: one exact-product solve warm-started at a relaxed answer
    // (`G·H <= 0` where the equality would over-determine the model -- same
    // feasible set), on `budget` iterations. `None` only if a stop arrived
    // before it ran.
    let finish_from = |app: &mut IpoptApplication,
                       stage: MpccStage,
                       relaxed: &Captured,
                       budget: usize,
                       start: FinishStart,
                       solves: &mut Vec<MpccSolveRecord>|
     -> Option<Captured> {
        let mut finish = None;
        for lowering in [Lowering::Eq, Lowering::Ineq] {
            baseline(app);
            for a in warm_start_assignments(relaxed.statistics.final_mu) {
                let _ = app.options_mut().read_from_str(&a, true);
            }
            set_budget(app, budget);
            if let FinishStart::WarmAtMu(mu) = start {
                let _ = app
                    .options_mut()
                    .read_from_str(&format!("mu_init {mu:e}\n"), true);
            }
            let point = if start == FinishStart::Primal {
                // The override carries no duals; asking for them would refuse it.
                let _ = app
                    .options_mut()
                    .read_from_str("warm_start_init_point no\n", true);
                StartOverride {
                    x: relaxed.x.clone(),
                    ..Default::default()
                }
            } else {
                relaxed.warm()
            };
            let c = run(app, stage, lowering, Some(point), solves);
            if halted() {
                return Some(c);
            }
            // Refused before iteration 0, whatever the status: the
            // inequality form.
            let over_determined =
                c.status == ApplicationReturnStatus::NotEnoughDegreesOfFreedom || c.x.is_empty();
            finish = Some(c);
            if !over_determined {
                break;
            }
        }
        finish
    };

    // The minimized objective at a captured point (`+inf` if it does not
    // evaluate), as the stage comparison reads it.
    let min_obj = |c: &Captured| -> Number {
        match sense * objective_at(&inner, &c.x) {
            f if f.is_finite() && !c.x.is_empty() => f,
            _ => Number::INFINITY,
        }
    };
    // Item: a finish replaces the relaxed point it started from only if it
    // converged with every product in tolerance *and* did not drift to a
    // worse objective ([`finish_drifted`]); otherwise the relaxed point,
    // which satisfies every product to its `τ`, is the candidate.
    let keep_finish = |finish: Option<Captured>,
                       relaxed: Captured,
                       label: &str,
                       report: &mut dyn FnMut(&str)|
     -> Captured {
        match finish {
            Some(f) if accepts(f.status, f.max_abs_product, tol) => {
                let (ff, fr) = (min_obj(&f), min_obj(&relaxed));
                if finish_drifted(ff, fr, relaxed.slack) {
                    report(&format!(
                        "pounce: complementarity: {label}'s exact finish drifted to a worse \
                         point (minimized objective {ff:.6e} against {fr:.6e} at the last \
                         relaxation, whose products are worth {:.1e}); keeping the relaxed \
                         point.",
                        relaxed.slack
                    ));
                    relaxed
                } else {
                    f
                }
            }
            _ => relaxed,
        }
    };

    // The certificate of a point, computed once per point: the coupled
    // continuation certifies its candidate to decide whether to keep it, and
    // the acceptance loop below certifies the same candidate again (review of
    // #1135, item 8: on MacMPEC's 961-pair models that is not free).
    let cert_cache: RefCell<Vec<(Vec<Number>, Option<Certificate>)>> = RefCell::new(Vec::new());
    let certify_cached = |x: &[Number]| -> Option<Certificate> {
        if let Some((_, c)) = cert_cache.borrow().iter().find(|(p, _)| p.as_slice() == x) {
            return c.clone();
        }
        let c = certify_at(&inner, &pairs, x, solver_tol, tol, sense);
        cert_cache.borrow_mut().push((x.to_vec(), c.clone()));
        c
    };
    // One branch NLP: `bounds` pinned, `stage` recorded, every option back to
    // the caller's afterwards. The exact finish, the polish and the B-escape
    // all run through it, so a change to how a branch solve is set up is made
    // once.
    let branch_solve = |app: &mut IpoptApplication,
                        stage: MpccStage,
                        bounds,
                        start: StartOverride,
                        warm: Option<(Number, usize)>,
                        solves: &mut Vec<MpccSolveRecord>|
     -> Captured {
        wrapper.borrow_mut().set_branch(Some(bounds));
        baseline(app);
        if let Some((final_mu, budget)) = warm {
            for a in warm_start_assignments(final_mu) {
                let _ = app.options_mut().read_from_str(&a, true);
            }
            set_budget(app, budget);
        }
        let c = run(app, stage, Lowering::Ineq, Some(start), solves);
        wrapper.borrow_mut().set_branch(None);
        restore(app);
        c
    };

    // The finish of a relaxed point, tried first on its branch: each pair's
    // smaller side pinned at zero, warm from the point.
    //
    // The exact product `G·H = 0` (or `<= 0`) has no interior and its rows'
    // gradients vanish or align with an active bound at every feasible point,
    // so its multipliers are unbounded and an interior-point solve of it can
    // crawl from a point that is already the answer to 1e-8. The branch is an
    // ordinary NLP. On a 500-bus security-constrained OPF the three exact
    // attempts took 300 iterations and 36 s from the coupled endpoint without
    // converging; the branch took 10 iterations and 0.7 s (gh#1482). Over 91
    // NOSBENCH models, 13 random ReLU networks and 15 volt-var OPFs, 188 of 225
    // such finishes were kept.
    //
    // Kept only if it converged with every product in tolerance, tightened the
    // residual and certifies as a tight answer; `keep_finish` then applies the
    // objective test every finish passes. One that test would drop is refused
    // here, so that the exact product still gets its turn (MacMPEC
    // `bem-milanc30-s`: the branch ends 0.3% worse, the exact product does
    // not), unless the two agree within the relaxed point's own gap: near a
    // zero objective that is noise, and no reason for another solve. Tried only
    // from a point that is itself a tight answer: at a weakly stationary one
    // the smaller side is no evidence of the right branch.
    let branch_finish = |app: &mut IpoptApplication,
                         stage: MpccStage,
                         relaxed: &Captured,
                         solves: &mut Vec<MpccSolveRecord>|
     -> BranchFinish {
        let tight = |x: &[Number]| {
            certify_cached(x).is_some_and(|ct| ct.feasible && answers(ct.class) && ct.tight)
        };
        let residual = |x: &[Number]| {
            let mp = model_at(&inner, x, sense)?;
            let inp = mp.input(&pairs, solver_tol, tol);
            natural_residual(&inp).map(|(r, held)| (r, branch_bounds(&inp, &held)))
        };
        if !accepts(relaxed.status, relaxed.max_abs_product, tol) || !tight(&relaxed.x) {
            return BranchFinish::NotTried;
        }
        let Some((r_old, bounds)) = residual(&relaxed.x) else {
            return BranchFinish::NotTried;
        };
        let warm = Some((relaxed.statistics.final_mu, COUPLED_FINISH_BUDGET));
        let start = branch_start(relaxed, wrapper.borrow().m_inner());
        let c = branch_solve(app, stage, bounds, start, warm, solves);
        if halted() {
            return BranchFinish::NotTried;
        }
        let worse = |c: &Captured| {
            let (f, f_relaxed) = (min_obj(c), min_obj(relaxed));
            finish_drifted(f, f_relaxed, relaxed.slack)
                && !answers_agree(f, f_relaxed, relaxed.slack, relaxed.gap)
        };
        if accepts(c.status, c.max_abs_product, tol)
            && residual(&c.x).is_some_and(|(r, _)| polish_tightened(r, r_old, solver_tol))
            && tight(&c.x)
            && !worse(&c)
        {
            BranchFinish::Answered(Box::new(c))
        } else if c.status == ApplicationReturnStatus::MaximumIterationsExceeded {
            BranchFinish::OutOfBudget
        } else {
            BranchFinish::Refused
        }
    };

    // The exact finish of a converged relaxed point: on its branch, and where
    // that does not answer, the exact product from each of `starts` in turn, on
    // `budget` iterations each, until one converges. `None` if nothing ran.
    let finish_relaxed = |app: &mut IpoptApplication,
                          stage: MpccStage,
                          relaxed: &Captured,
                          budget: usize,
                          starts: &[FinishStart],
                          solves: &mut Vec<MpccSolveRecord>|
     -> Option<Captured> {
        // A finish's own multipliers can diverge: the exact product's are
        // unbounded, and a branch whose rows are dependent leaves them free (a
        // NOSBENCH cart returned a certified point with a gap of 2e22, which
        // read as agreeing with any objective). The relaxed point's are
        // bounded, and the finish refines that point, so its gap is no larger.
        let bounded = |mut c: Captured| {
            c.gap = c.gap.min(relaxed.gap);
            c
        };
        let starts = match branch_finish(app, stage, relaxed, solves) {
            BranchFinish::Answered(c) => return Some(bounded(*c)),
            BranchFinish::OutOfBudget => &starts[..starts.len().min(1)],
            BranchFinish::Refused | BranchFinish::NotTried => starts,
        };
        let mut fin: Option<Captured> = None;
        for &start in starts {
            if halted() {
                break;
            }
            let f = finish_from(app, stage, relaxed, budget, start, solves);
            let done = f
                .as_ref()
                .is_some_and(|f| accepts(f.status, f.max_abs_product, tol));
            // Kept: the attempt that came closest, not the last one (it
            // becomes the verdict when nothing answers under `strategy =
            // continuation`).
            if done || closer_finish(f.as_ref(), fin.as_ref()) {
                fin = f;
            }
            if done {
                break;
            }
        }
        fin.map(bounded)
    };

    // The Scholtes schedule from `from` down: one solve per `τ` below `from`'s,
    // each warm from the last, ending at the first that does not converge.
    // Returns the last converged rung and its `τ` (`from` itself if none did).
    //
    // `cap` is the iteration limit of a second opinion, over all its rungs
    // together; `None` when the schedule is the continuation's own route.
    let schedule = |app: &mut IpoptApplication,
                    stage: MpccStage,
                    from: Option<(Captured, Number)>,
                    cap: Option<usize>,
                    solves: &mut Vec<MpccSolveRecord>|
     -> Option<(Captured, Number)> {
        let begun = solves.len();
        // What a second opinion may spend on its next solve
        // ([`opinion_rung_budget`]), and whether it is over: out of budget, or
        // its last solve took all that one may.
        let allowance = |solves: &[MpccSolveRecord]| {
            let spent: usize = solves[begun..].iter().map(|s| s.iterations).sum();
            cap.map(|c| c.saturating_sub(spent).min(opinion_rung_budget(c)))
        };
        let over = |solves: &[MpccSolveRecord]| {
            allowance(solves) == Some(0)
                || cap.is_some_and(|c| {
                    let last = solves[begun..].last();
                    last.is_some_and(|s| s.iterations >= opinion_rung_budget(c))
                })
        };
        // Iterations of the last converged rung (its retry budget), and of the
        // attempt that produced its point, not of every attempt in its call
        // ([`warm_rung_max_iter`]).
        let mut last_point_its = from.as_ref().map_or(0, |(c, _)| point_iterations(c));
        let mut last_its = last_point_its;
        let above = from.as_ref().map_or(Number::INFINITY, |&(_, t)| t);
        let mut last = from;
        for &tau in SCHOLTES_SCHEDULE
            .iter()
            .filter(|&&t| t < above * (1.0 - 1e-12))
        {
            if over(solves) {
                break;
            }
            baseline(app);
            // Read after `baseline`: a budget is set only while the fallback
            // that rescues a capped rung will run.
            let fallback_live = app.is_mu_strategy_fallback_enabled();
            let warm = last.as_ref().map(|(c, _)| {
                for a in warm_start_assignments(c.statistics.final_mu) {
                    let _ = app.options_mut().read_from_str(&a, true);
                }
                // `max_iter` only: unlike a finish's budget, this keeps
                // `mu_strategy_fallback` live, which re-solves a crawling rung
                // cold and is what rescued the q98 rung. A second opinion has
                // its own limit, set below.
                if cap.is_none()
                    && let Some(it) =
                        warm_rung_max_iter(fallback_live, last_point_its, caller_max_iter)
                {
                    let _ = app
                        .options_mut()
                        .read_from_str(&format!("max_iter {it}\n"), true);
                }
                c.warm()
            });
            if let Some(b) = allowance(solves) {
                set_budget(app, b);
            }
            let mut c = run(app, stage, Lowering::Relaxed(tau), warm, solves);
            if halted() {
                break;
            }
            if !converged(c.status) {
                let Some((prev, _)) = &last else { break };
                if over(solves) {
                    break;
                }
                // One weaker rung before giving up on the schedule: the
                // previous stage's x only, no dual warm start, but the barrier
                // where that stage left it rather than back at `mu_init`'s 0.1,
                // and a budget of twice what that stage took (MacMPEC
                // `siouxfls`: the cold retry of its failed `1e-7` rung cost 727
                // iterations). Skipping straight to the finish instead was
                // measured and dropped: on CALIPSO's rocket the later rungs
                // reach a better branch (1531.73 against 1533.81) that the skip
                // loses.
                baseline(app);
                // The override carries no duals; a caller's
                // `warm_start_init_point yes` would ask for them and refuse the
                // start.
                let _ = app
                    .options_mut()
                    .read_from_str("warm_start_init_point no\n", true);
                if let Some(mu) = warm_start_assignments(prev.statistics.final_mu)
                    .into_iter()
                    .find(|a| a.starts_with("mu_init"))
                {
                    let _ = app.options_mut().read_from_str(&mu, true);
                }
                let retry = (2 * last_its).max(RUNG_RETRY_FLOOR);
                set_budget(app, allowance(solves).map_or(retry, |b| b.min(retry)));
                let primal = StartOverride {
                    x: prev.x.clone(),
                    ..Default::default()
                };
                c = run(app, stage, Lowering::Relaxed(tau), Some(primal), solves);
                if halted() || !converged(c.status) {
                    break;
                }
            }
            last_its = solves.last().map_or(0, |s| s.budget_iterations);
            last_point_its = point_iterations(&c);
            last = Some((c, tau));
        }
        last
    };

    let mut stages_run = 0;
    // What the continuation spent on the answer it holds, the second opinion
    // apart: what the exact stage's budgets are proportional to.
    let mut continuation_spent = 0;
    // Whether the coupled continuation supplied the continuation's answer.
    let mut coupled_kept = false;
    // Whether the continuation reached the last `τ` by both its routes.
    let mut two_routes = false;
    'ladder: for &stage in STAGES.iter() {
        // An answer from a compared stage ends the ladder before the first
        // stage that is not compared (the penalty).
        if (accepted.is_some() && !compared(stage)) || halted() {
            break;
        }
        if !strategy.runs(stage) {
            continue;
        }
        if stages_run > 0 {
            app.set_in_retry_sequence(true);
        }
        stages_run += 1;
        baseline(app);
        let candidates: Vec<Captured> = match stage {
            MpccStage::Exact => 'exact_stage: {
                // Two second opinions, both from the model's own start, both
                // compared like any other candidate (lower objective wins):
                //
                // * A relaxed path: `G·H <= EXACT_STAGE_TAU`, one warm step to
                //   the continuation's last `τ`, then the exact finish. A
                //   relaxation keeps an interior; the exact product has none
                //   (every product row is parallel to its pair's active
                //   bound), so this path converges where the cold solve
                //   stalls, and it reaches branches the cold solve misses
                //   (MacMPEC `dempe`, `ex9.2.5`, both past their published
                //   values).
                // * The exact product solved cold, `G·H = 0`. The path least
                //   like the continuation's, and on some models the only one
                //   that reaches the better branch (MacMPEC `water-net`: 927,
                //   where both relaxed paths settle on 953 and 964).
                //
                // Neither dominates on MacMPEC or CALIPSO, so both run -- the
                // cold solve only until the continuation and the relaxed path
                // both hold an exact answer (below). With an answer already in hand
                // (the continuation's, or a converged relaxed path's), the cold
                // solve is a second opinion and runs on a budget proportional
                // to what the stages before it spent ([`EXACT_BUDGET_FACTOR`]);
                // the relaxed path is budgeted only on the continuation's
                // answer.
                let mut cands: Vec<Captured> = Vec::new();
                // The budgets are proportional to what the continuation
                // spent, and the coupled continuation spends a fraction of
                // what the schedule does: floored at the finish's own floor
                // then, or the relaxed path is cut short of answers the
                // schedule's budget allowed (`relu_nn` digits_128x3: 285
                // iterations needed, 200 given).
                let exp_floor: usize = if coupled_kept { FINISH_BUDGET_FLOOR } else { 0 };
                let budget = exact_opinion_budget(
                    two_routes,
                    accepted.is_some(),
                    continuation_spent,
                    exp_floor,
                );
                if let Some(b) = budget {
                    set_budget(app, b);
                }
                let relaxed = run(
                    app,
                    stage,
                    Lowering::Relaxed(EXACT_STAGE_TAU),
                    None,
                    &mut solves,
                );
                if halted() {
                    break 'ladder;
                }
                // The relaxed path's verdict, if it has one: an exact-product
                // solve (its finish), or the relaxation's own infeasibility
                // (see [`exact_stage_verdict`] for how it ranks).
                let mut path_verdict: Option<Captured> = None;
                if converged(relaxed.status) && !relaxed.x.is_empty() {
                    // One warm step down to the continuation's last `τ`
                    // before the finish: an exact finish from `1e-6` is the
                    // degenerate solve again (`incid-set2-32`: 679 iterations
                    // to `max_iter`). Kept only if it converges.
                    baseline(app);
                    for a in warm_start_assignments(relaxed.statistics.final_mu) {
                        let _ = app.options_mut().read_from_str(&a, true);
                    }
                    if let Some(b) = budget {
                        set_budget(app, b);
                    }
                    let tight = run(
                        app,
                        stage,
                        Lowering::Relaxed(SCHOLTES_SCHEDULE[SCHOLTES_SCHEDULE.len() - 1]),
                        Some(relaxed.warm()),
                        &mut solves,
                    );
                    if user_stopped() {
                        break 'ladder;
                    }
                    if halted() {
                        break 'exact_stage vec![relaxed];
                    }
                    let relaxed = if converged(tight.status) {
                        tight
                    } else {
                        relaxed
                    };
                    let fb = finish_budget(iterations_of(&solves, MpccStage::Exact));
                    let warm = [FinishStart::Warm];
                    let finish = finish_relaxed(app, stage, &relaxed, fb, &warm, &mut solves);
                    if user_stopped() {
                        break 'ladder;
                    }
                    path_verdict = finish.clone();
                    cands.push(keep_finish(finish, relaxed, stage.label(), report));
                    if halted() {
                        break 'exact_stage cands;
                    }
                } else if relaxed.status == ApplicationReturnStatus::InfeasibleProblemDetected
                    && !relaxed.x.is_empty()
                {
                    // The relaxation contains the model, so a relaxation with
                    // no feasible point means the model has none either; the
                    // solver's verdict is local, so the cold solve's own still
                    // ranks first ([`exact_stage_verdict`]).
                    path_verdict = Some(relaxed.clone());
                    cands.push(relaxed);
                }
                // The cold exact product: `G·H = 0`, then `G·H <= 0` (same
                // feasible set) unless the equality converged. That covers
                // an equality that would over-determine the model, one
                // refused before iteration 0 (no point) whatever its status
                // -- the degrees-of-freedom gate can refuse an
                // over-determined model with a proven verdict
                // (`Infeasible_Problem_Detected`) rather than
                // `Not_Enough_Degrees_Of_Freedom` -- and, since gh#776, one
                // that ran and failed (see the loop below).
                // Skipped once two exact answers are in hand: the
                // continuation's certified answer and the relaxed path's, each
                // from an exact-product solve (its finish converged). Whether
                // they agree ([`answers_agree`]: one point reached twice) or
                // not (two branches, of which the comparison below keeps the
                // better), a third route to the same exact problem is a third
                // opinion. It used to run whenever the two disagreed. Skipping
                // it here changed no outcome on MacMPEC (178 models, every
                // status and objective identical to 1e-9; solve time 1595 s ->
                // 1149 s), mpcc_nl, CALIPSO, the OPF, capacity and transmission
                // suites, or `relu_nn` (42; 178 s -> 88 s, where the relaxed
                // path won all 12 problems the exact stage improved). It still
                // runs when either answer is only a
                // relaxed point: CALIPSO bunny-hop seed 1, whose continuation
                // finish fails (`RestorationFailed`) and leaves the `τ = 1e-8`
                // point, is the one case where the cold solve wins (462.605
                // against 463.195, in 58 iterations).
                let path_answer = cands
                    .first()
                    .filter(|c| accepts(c.status, c.max_abs_product, tol));
                if let (Some((_, cont, _, f_cont)), Some(p)) = (&accepted, path_answer) {
                    let f_path = min_obj(p);
                    let agree =
                        answers_agree(*f_cont, f_path, cont.slack + p.slack, cont.gap + p.gap);
                    if skips_cold_solve(agree, cont.exact_lowering, p.exact_lowering) {
                        let how = if agree {
                            "agree"
                        } else {
                            "both reached the exact product"
                        };
                        report(&format!(
                            "pounce: complementarity: the continuation and the exact stage's \
                             relaxed path {how} (minimized objective {f_cont:.6e} and \
                             {f_path:.6e}); skipping the cold exact product."
                        ));
                        exact = exact_stage_verdict(path_verdict, None);
                        break 'exact_stage cands;
                    }
                }
                // Two opinions as well: both of the continuation's routes
                // reached the last `τ` and the better answer is exact. The
                // relaxed path not answering takes nothing from them (on
                // NOSBENCH it often reports the relaxation infeasible from the
                // model's own start, after hundreds of iterations).
                if two_routes
                    && accepted
                        .as_ref()
                        .is_some_and(|(_, c, _, _)| c.exact_lowering)
                {
                    report(
                        "pounce: complementarity: both routes of the continuation are behind an \
                         exact answer; skipping the cold exact product.",
                    );
                    exact = exact_stage_verdict(path_verdict, None);
                    break 'exact_stage cands;
                }
                let answered = accepted.is_some() || path_answer.is_some();
                let cold_budget = exact_opinion_budget(
                    two_routes,
                    answered,
                    continuation_spent + iterations_of(&solves, MpccStage::Exact),
                    exp_floor,
                );
                // `G·H <= 0` also runs when the equality solve fails, not
                // only when it is refused: the two have the same feasible
                // set, but the equality makes every product row an equality
                // whose gradient vanishes at a biactive pair, and on gh#776's
                // reflux column it fails where the inequality converges
                // (the lifted NCP: 2910 iterations, violation 0.022, as
                // `= 0`; 125, verified, as `<= 0`). The equality's verdict
                // stands only when the inequality does no better.
                let mut cold: Vec<Captured> = Vec::new();
                for lowering in [Lowering::Eq, Lowering::Ineq] {
                    baseline(app);
                    if let Some(b) = cold_budget {
                        set_budget(app, b);
                    }
                    let r = run(app, stage, lowering, None, &mut solves);
                    if halted() {
                        break;
                    }
                    let refused = r.status == ApplicationReturnStatus::NotEnoughDegreesOfFreedom
                        || r.x.is_empty();
                    let done = !refused && converged(r.status);
                    cold.push(r);
                    if done {
                        break;
                    }
                }
                if user_stopped() {
                    break 'ladder;
                }
                if halted() {
                    break 'exact_stage cands;
                }
                let c = cold_verdict(&cold);
                exact = exact_stage_verdict(path_verdict, c);
                cands.extend(cold);
                cands
            }
            MpccStage::Continuation => 'continuation: {
                // The coupled continuation (`complementarity_continuation`
                // `both` or `coupled`): the first rung as an ordinary
                // relaxation, then one solve with τ tied to μ
                // ([`Lowering::Coupled`]) from the second τ to the last, then
                // the exact finish. Kept if it is a tight answer; otherwise the
                // schedule takes over at its second rung, warm from the first.
                //
                // The first rung stays ordinary on purpose: solving the
                // smoothest relaxation fully is what reaches the better
                // basin (MacMPEC `bilevel1`: 0 where coupling from the start
                // settles on 5), and the rungs after it are where the
                // schedule spends (on `relu_nn`, τ = 0.1 and 0.01 alone are
                // 60% of its iterations).
                let last_tau = SCHOLTES_SCHEDULE[SCHOLTES_SCHEDULE.len() - 1];
                let mut from: Option<(Captured, Number)> = None;
                if coupled {
                    let (factor, max_cut) = (COUPLED_TAU_PER_MU, COUPLED_MAX_CUT);
                    baseline(app);
                    let first = run(
                        app,
                        stage,
                        Lowering::Relaxed(SCHOLTES_SCHEDULE[0]),
                        None,
                        &mut solves,
                    );
                    if halted() {
                        break 'ladder;
                    }
                    if !converged(first.status) {
                        // The schedule stops at a first rung that does not
                        // converge (no earlier rung to retry from), so this
                        // does too, rather than solving it again.
                        report(&first_rung_failed(stage, first.status));
                        break 'continuation Vec::new();
                    }
                    baseline(app);
                    for a in warm_start_assignments(first.statistics.final_mu) {
                        let _ = app.options_mut().read_from_str(&a, true);
                    }
                    // The barrier restarts where τ = factor·μ puts it:
                    // warm at the first rung's tiny μ, the coupled solve
                    // crawls (digits_128x3: 251 iterations against 66).
                    let mu0 = (SCHOLTES_SCHEDULE[1] / factor).clamp(1e-9, 1e-1);
                    let _ = app
                        .options_mut()
                        .read_from_str(&format!("mu_init {mu0:e}\n"), true);
                    // On a budget: where the coupled solve crawls (IEEE 300
                    // transmission cases: 3100 iterations to the floor,
                    // against 900 for the whole schedule) the schedule is
                    // the cheaper route, and it takes over from here.
                    set_budget(app, coupled_budget(point_iterations(&first), both_routes));
                    let c = run(
                        app,
                        stage,
                        Lowering::Coupled {
                            tau0: SCHOLTES_SCHEDULE[1],
                            floor: last_tau,
                            factor,
                            max_cut,
                        },
                        Some(first.warm()),
                        &mut solves,
                    );
                    if user_stopped() {
                        break 'ladder;
                    }
                    let at_floor = wrapper
                        .borrow()
                        .current_tau()
                        .is_some_and(|t| t <= last_tau * (1.0 + 1e-9));
                    if halted() {
                        // Out of time: the stage offers the tightest relaxation
                        // that converged, and nothing else starts.
                        let held = if converged(c.status) { c } else { first };
                        break 'continuation vec![held];
                    }
                    if converged(c.status) && at_floor {
                        // Where the branch does not answer, which start
                        // converges on the exact product from the coupled
                        // endpoint differs by model: three, each on a short
                        // budget, the first that converges kept.
                        let finish = finish_relaxed(
                            app,
                            stage,
                            &c,
                            COUPLED_FINISH_BUDGET,
                            &COUPLED_FINISH_STARTS,
                            &mut solves,
                        );
                        if user_stopped() {
                            break 'ladder;
                        }
                        // Kept if the candidate (the finish, or the relaxed
                        // point it falls back to) converged with every product
                        // in tolerance and certifies as a tight answer.
                        let held = keep_finish(finish.clone(), c, stage.label(), report);
                        let tight = accepts(held.status, held.max_abs_product, tol)
                            && certify_cached(&held.x)
                                .is_some_and(|ct| answers(ct.class) && ct.tight);
                        if tight || halted() {
                            coupled_kept = true;
                            continuation_spent = iterations_of(&solves, stage);
                            // With the exact stage not run, the finish -- an
                            // exact solve -- is the verdict when nothing
                            // answers, never the relaxed solve.
                            if !strategy.runs(MpccStage::Exact) {
                                exact = finish;
                            }
                            let mut cands = vec![held];
                            if !both_routes || halted() {
                                break 'continuation cands;
                            }
                            // The second opinion: the schedule, resumed from
                            // the first rung. Solving each relaxation in full
                            // before tightening it lets a pair change sides
                            // that the coupled solve, tightening on every
                            // barrier update, has already committed: the
                            // schedule was better on 41 of 91 NOSBENCH models
                            // and worse on none (gh#1481). On 13 random ReLU
                            // networks it was better on 1 and worse on 6, and
                            // its second and third rungs cost several times the
                            // whole coupled route, so it runs on a budget
                            // ([`schedule_opinion_budget`],
                            // [`opinion_rung_budget`]).
                            let cap = schedule_opinion_budget(
                                solves
                                    .iter()
                                    .filter(|s| s.stage == stage)
                                    .map(|s| s.iterations)
                                    .sum(),
                            );
                            let begun = solves.len();
                            let from = Some((first, SCHOLTES_SCHEDULE[0]));
                            let second = schedule(app, stage, from, Some(cap), &mut solves);
                            if user_stopped() {
                                break 'ladder;
                            }
                            let spent: usize = solves[begun..].iter().map(|s| s.iterations).sum();
                            let Some((b, _)) = second.filter(|&(_, t)| t <= last_tau) else {
                                report(&format!(
                                    "pounce: complementarity: the schedule, run as a second \
                                     opinion on the coupled continuation, did not reach τ = \
                                     {last_tau:.0e} ({spent} iterations of {cap}); keeping the \
                                     coupled answer."
                                ));
                                break 'continuation cands;
                            };
                            two_routes = true;
                            let (f_a, f_b) = (min_obj(&cands[0]), min_obj(&b));
                            let a = &cands[0];
                            let same = answers_agree(f_a, f_b, a.slack + b.slack, a.gap + b.gap);
                            report(&format!(
                                "pounce: complementarity: the schedule, run as a second opinion \
                                 on the coupled continuation, {} (minimized objective {f_b:.6e} \
                                 against {f_a:.6e}, {spent} iterations).",
                                if same {
                                    "agrees"
                                } else if f_b < f_a {
                                    "found a better point"
                                } else {
                                    "found no better point"
                                }
                            ));
                            // Only a better point is worth its exact finish.
                            if !same && f_b < f_a {
                                let warm = [FinishStart::Warm];
                                let finish = finish_relaxed(
                                    app,
                                    stage,
                                    &b,
                                    COUPLED_FINISH_BUDGET,
                                    &warm,
                                    &mut solves,
                                );
                                if user_stopped() {
                                    break 'ladder;
                                }
                                cands.push(keep_finish(finish, b, stage.label(), report));
                            }
                            break 'continuation cands;
                        }
                    }
                    report(&format!(
                        "pounce: complementarity: the coupled continuation did not reach an \
                         exact answer; resuming the schedule at τ = {:.0e}.",
                        SCHOLTES_SCHEDULE[1]
                    ));
                    from = Some((first, SCHOLTES_SCHEDULE[0]));
                }
                let last = schedule(app, stage, from, None, &mut solves);
                if user_stopped() {
                    break 'ladder;
                }
                let Some((relaxed, _)) = last else {
                    if halted() {
                        break 'ladder;
                    }
                    if let Some(s) = solves.last() {
                        report(&first_rung_failed(stage, s.status));
                    }
                    break 'continuation Vec::new();
                };
                // The finish. On a budget ([`FINISH_BUDGET_FLOOR`], or what the
                // schedule spent if more): one that has not converged by then
                // leaves the schedule's own answer, which satisfies every
                // product to the last τ; accepted on the same test.
                let finish = (!halted())
                    .then(|| {
                        let budget = finish_budget(iterations_of(&solves, stage));
                        let warm = [FinishStart::Warm];
                        finish_relaxed(app, stage, &relaxed, budget, &warm, &mut solves)
                    })
                    .flatten();
                if user_stopped() {
                    break 'ladder;
                }
                continuation_spent = iterations_of(&solves, stage);
                if !strategy.runs(MpccStage::Exact) {
                    exact = finish.clone();
                }
                vec![keep_finish(finish, relaxed, stage.label(), report)]
            }
            // Not in STAGES: run only from a reported point, below.
            MpccStage::Branch | MpccStage::Polish => Vec::new(),
            MpccStage::Penalty => {
                let _ = app
                    .options_mut()
                    .read_from_str("l1_exact_penalty_barrier yes\n", true);
                let c = run(app, stage, Lowering::Eq, None, &mut solves);
                if halted() {
                    break;
                }
                vec![c]
            }
        };
        for c in &candidates {
            if first
                .as_ref()
                .is_none_or(|f| f.x.is_empty() && !c.x.is_empty())
            {
                first = Some(c.clone());
            }
        }
        // What the narration says comes next.
        let next = if halted() {
            "out of time"
        } else {
            "trying the next formulation"
        };
        for c in candidates {
            if accepts(c.status, c.max_abs_product, tol) {
                // Converged and physical; the certificate decides whether it
                // is an answer. A lowered solve can stall short of a biactive
                // pair and still exit "acceptable" with every product at 0.
                let cert = certify_cached(&c.x);
                if cert.as_ref().is_none_or(|ct| answers(ct.class)) {
                    let f = match sense * objective_at(&inner, &c.x) {
                        f if f.is_finite() => f,
                        _ => Number::INFINITY,
                    };
                    if cert.as_ref().is_some_and(|ct| !ct.tight) {
                        report(&format!(
                            "pounce: complementarity: {} converged ({:?}) to a strongly \
                             stationary point within the sqrt(tol) band only (residual {:.1e}); \
                             kept, {next} for a tighter one.",
                            stage.label(),
                            c.status,
                            cert.as_ref().map_or(Number::NAN, |ct| ct.residual),
                        ));
                        let better = loose.as_ref().is_none_or(|(_, held, _, g)| {
                            f.is_finite() && replaces_answer(f, c.status, *g, held.status)
                        });
                        if better {
                            loose = Some((stage, c, cert, f));
                        }
                        continue;
                    }
                    report(&format!(
                        "pounce: complementarity: {} solved the model ({:?}, violation = {:.1e}, \
                         minimized objective {:.6e}).",
                        stage.label(),
                        c.status,
                        c.max_abs_product,
                        f
                    ));
                    // Lower objective wins; a tie (relative 1e-9) goes to the
                    // stronger status, and otherwise keeps the earlier
                    // stage's answer (gh#1341).
                    let better = accepted.as_ref().is_none_or(|(_, held, _, g)| {
                        f.is_finite() && replaces_answer(f, c.status, *g, held.status)
                    });
                    if better {
                        accepted = Some((stage, c, cert, f));
                    }
                    if !compared(stage) {
                        break 'ladder;
                    }
                    continue;
                }
                if cert
                    .as_ref()
                    .is_some_and(|ct| kept_if_nothing_better(ct.class))
                {
                    report(&format!(
                        "pounce: complementarity: {} converged ({:?}) to a weakly stationary \
                         point only; kept, {next} for a strongly stationary one.",
                        stage.label(),
                        c.status,
                    ));
                    if weak.is_none() {
                        weak = Some((stage, c, cert));
                    }
                    continue;
                }
                report(&format!(
                    "pounce: complementarity: {} converged ({:?}) to a point that is not \
                     stationary (residual {:.1e}); {next}.",
                    stage.label(),
                    c.status,
                    cert.as_ref().map_or(Number::NAN, |ct| ct.residual),
                ));
                if physical.is_none() {
                    physical = Some((stage, c, cert));
                }
                continue;
            }
            report(&format!(
                "pounce: complementarity: {} did not ({:?}, violation = {:.1e}); {next}.",
                stage.label(),
                c.status,
                c.max_abs_product
            ));
        }
    }
    app.set_in_retry_sequence(false);
    restore(app);

    // With no S answer, the first W one; with neither, the first physical
    // one (converged, products in tolerance, not stationary) with its
    // certificate; failing that, the exact-product stage's verdict (or, if
    // it was refused with no point, the first stage that has one).
    let verdict = verdict_of(exact, first);
    // With no tight answer, the best S point inside the band is the answer.
    let accepted = accepted.or(loose);
    let mut selection = match (accepted, weak, physical, verdict) {
        (Some((s, c, cert, _)), _, _, _) => Some((Reported::Answer(s), c, Some(cert))),
        (None, Some((s, c, cert)), _, _) => Some((Reported::WeakFallback(s), c, Some(cert))),
        // Feasible, but the certificate says not stationary: the lowered
        // solve's success is not the declared model's, so it is reported
        // at the acceptable level rather than as `Solve_Succeeded`.
        (None, None, Some((s, c, cert)), _) => {
            Some((Reported::FeasibleUncertified(s), acceptable(c), Some(cert)))
        }
        (None, None, None, Some(c)) => Some((Reported::Verdict, c, None)),
        (None, None, None, None) => None,
    };
    // Out of time with no answer in hand: the ladder did not finish, so no
    // fallback or verdict it reached stands for the run. Report the solve
    // the limit stopped, with its status.
    if !matches!(selection, Some((Reported::Answer(_), _, _)))
        && stopped.borrow().is_none()
        && let Some(c) = timed_out.borrow().clone()
    {
        *stopped.borrow_mut() = Some(c);
    }

    // The polish ([`natural_residual`]). Every stage stops at a product near
    // the last `τ`, so a pair nearly biactive at the answer keeps both sides
    // near `sqrt(τ)`. A reported point whose largest `min(|G|, |H|)` exceeds
    // [`POLISH_TRIGGER`]` · tol` is re-solved once on the branch holding each
    // pair's smaller side at zero. The re-solved point replaces it if it
    // converged, tightened the residual ([`polish_tightened`]), did not raise
    // the objective by more than removing the residual can cost
    // ([`polish_objective_ok`]), and certifies as the ladder accepts; an S
    // answer is demoted to W only where no branch descends from the new
    // point. Otherwise the point is kept as it was.
    // A B-check the polish already ran at the point it reported (see below).
    let mut seeded_check: Option<BCheck> = None;
    let mut polish: Option<PolishRecord> = None;
    if let Some((reported, chosen, known_cert)) = selection.as_mut() {
        let feasible = matches!(known_cert, Some(Some(ct)) if ct.feasible);
        let found = (feasible && !halted() && accepts(chosen.status, chosen.max_abs_product, tol))
            .then(|| model_at(&inner, &chosen.x, sense))
            .flatten()
            .and_then(|mp| {
                let inp = mp.input(&pairs, solver_tol, tol);
                natural_residual(&inp).map(|(r, held)| (r, branch_bounds(&inp, &held)))
            });
        if let Some((r_old, bounds)) = found.filter(|(r, _)| *r > POLISH_TRIGGER * solver_tol) {
            // Warm from the whole point at the barrier it ended on, as a
            // finish is ([`branch_start`]).
            let start = branch_start(chosen, wrapper.borrow().m_inner());
            let budget = finish_budget(converged_iterations(solves.iter()));
            app.set_in_retry_sequence(true);
            let c = branch_solve(
                app,
                MpccStage::Polish,
                bounds,
                start,
                Some((chosen.statistics.final_mu, budget)),
                &mut solves,
            );
            app.set_in_retry_sequence(false);
            if !halted() {
                let f_old = sense * objective_at(&inner, &chosen.x);
                let f_new = sense * objective_at(&inner, &c.x);
                let mp = model_at(&inner, &c.x, sense);
                let inp = mp.as_ref().map(|mp| mp.input(&pairs, solver_tol, tol));
                let cert = inp.as_ref().map(certify);
                let r_new = inp
                    .as_ref()
                    .and_then(natural_residual)
                    .map_or(Number::INFINITY, |(r, _)| r);
                let class = cert.as_ref().filter(|ct| ct.feasible).map(|ct| ct.class);
                let stage = match *reported {
                    Reported::Answer(s)
                    | Reported::WeakFallback(s)
                    | Reported::FeasibleUncertified(s) => Some(s),
                    Reported::Verdict => None,
                };
                let was_answer = matches!(*reported, Reported::Answer(_));
                // The demotion's B-check, kept: if the polished point is
                // taken it is the check the B-escape step would run first at
                // the same `x`, so it seeds that step instead of being run
                // again (up to 1024 branch LPs on MacMPEC `qpec2`).
                let mut demotion_check: Option<BCheck> = None;
                // Cheapest and most basic first: the class check can run a
                // B-check (branch LPs), and a re-solve that did not converge
                // should say so rather than describe its point's class.
                let next = if !accepts(c.status, c.max_abs_product, tol) {
                    Err(format!(
                        "the re-solve returned {}",
                        c.status.upstream_name()
                    ))
                } else if !polish_tightened(r_new, r_old, solver_tol) {
                    Err(format!(
                        "its pairs are still complementary only to {r_new:.1e}"
                    ))
                } else if !polish_objective_ok(f_old, f_new, r_old) {
                    Err(format!(
                        "the minimized objective rose from {f_old:.6e} to {f_new:.6e}, more \
                         than removing {r_old:.1e} can cost"
                    ))
                } else {
                    match stage {
                        Some(s) => polish_class(was_answer, class, || {
                            let bc = inp.as_ref().map(|i| bounded_b_check(app, i));
                            let b = bc
                                .as_ref()
                                .is_some_and(|bc| matches!(bc.verdict, BVerdict::B));
                            demotion_check = bc;
                            b
                        })
                        .map(|answer| {
                            if answer {
                                Reported::Answer(s)
                            } else {
                                Reported::WeakFallback(s)
                            }
                        }),
                        None => Err("the reported point is a verdict, not an answer".into()),
                    }
                };
                polish = Some(PolishRecord {
                    taken: next.is_ok(),
                    residual_before: r_old,
                    residual_after: r_new,
                    reason: next.as_ref().err().cloned(),
                });
                match next {
                    Ok(next) => {
                        report(&format!(
                            "pounce: complementarity: the answer's pairs were complementary only \
                             to {r_old:.1e} (min(|G|,|H|)); re-solved on its branch with each \
                             pair's smaller side held at zero: {r_new:.1e}, minimized objective \
                             {f_old:.6e} -> {f_new:.6e}."
                        ));
                        *reported = next;
                        *chosen = c;
                        *known_cert = Some(cert);
                        seeded_check = demotion_check;
                    }
                    Err(why) => report(&format!(
                        "pounce: complementarity: the answer's pairs are complementary only to \
                         {r_old:.1e} (min(|G|,|H|)), and the branch re-solve did not tighten it \
                         ({why}); keeping it."
                    )),
                }
            }
        }
    }

    // A feasible reported point the certificate does not call S may still be
    // B-stationary (ralph1's origin is), or may sit where a branch descends.
    // Check, and while a branch descends, re-solve it from the point: an
    // ordinary NLP with each pair's held side pinned. Bounded by
    // MAX_BRANCH_ESCAPES; each accepted escape is feasible and strictly lower.
    let mut b_check: Option<BCheck> = None;
    let mut escapes = 0;
    if let Some((reported, chosen, known_cert)) = selection.as_mut() {
        let eligible = |cert: &Option<Option<Certificate>>, c: &Captured| {
            matches!(cert, Some(Some(ct)) if ct.feasible && ct.class != StationarityClass::S)
                && accepts(c.status, c.max_abs_product, tol)
        };
        // The polish's demotion check is at this very point and read B, the
        // loop's first verdict: report it, and the loop has nothing to do.
        if let Some(bc) = seeded_check.filter(|_| eligible(known_cert, chosen)) {
            report(&describe_b_check(&bc));
            b_check = Some(bc);
        }
        while b_check.is_none()
            && !halted()
            && escapes < MAX_BRANCH_ESCAPES
            && eligible(known_cert, chosen)
        {
            let Some(mp) = model_at(&inner, &chosen.x, sense) else {
                break;
            };
            let inp = mp.input(&pairs, solver_tol, tol);
            let bc = bounded_b_check(app, &inp);
            report(&describe_b_check(&bc));
            let BVerdict::NotB { held, .. } = &bc.verdict else {
                b_check = Some(bc);
                break;
            };
            let bounds = branch_bounds(&inp, held);
            let start = StartOverride {
                x: chosen.x.clone(),
                ..Default::default()
            };
            app.set_in_retry_sequence(true);
            let c = branch_solve(app, MpccStage::Branch, bounds, start, None, &mut solves);
            app.set_in_retry_sequence(false);
            b_check = Some(bc);
            if halted() {
                break;
            }
            let f_old = sense * objective_at(&inner, &chosen.x);
            let f_new = sense * objective_at(&inner, &c.x);
            let cert = certify_at(&inner, &pairs, &c.x, solver_tol, tol, sense);
            let lower = f_new < f_old - 1e-9 * f_old.abs().max(1.0);
            if !(accepts(c.status, c.max_abs_product, tol)
                && lower
                && cert.as_ref().is_some_and(|ct| ct.feasible))
            {
                report(&format!(
                    "pounce: complementarity: the branch NLP did not improve the point ({:?}, \
                     minimized objective {f_new:.6e} against {f_old:.6e}); keeping it.",
                    c.status
                ));
                break;
            }
            report(&format!(
                "pounce: complementarity: the branch NLP moved the point off the non-B-stationary \
                 one: minimized objective {f_old:.6e} -> {f_new:.6e}."
            ));
            escapes += 1;
            b_check = None; // a check describes the point it ran at
            let class = cert.as_ref().map(|ct| ct.class);
            (*reported, *chosen) = match class {
                Some(StationarityClass::S) => (Reported::Answer(MpccStage::Branch), c),
                Some(StationarityClass::W) => (Reported::WeakFallback(MpccStage::Branch), c),
                _ => (
                    Reported::FeasibleUncertified(MpccStage::Branch),
                    acceptable(c),
                ),
            };
            *known_cert = Some(cert);
        }
    }

    if let Some(c) = stopped.into_inner() {
        // The caller asked to stop, or the run's time ran out before an
        // answer: report the stopped solve, nothing else.
        let total_iterations = solves.iter().map(|s| s.iterations).sum();
        let out = MpccOutcome {
            status: c.status,
            statistics: c.statistics.clone(),
            accepted_by: None,
            fallback: None,
            reported: Reported::Verdict,
            strategy,
            solves,
            total_iterations,
            x: c.x.clone(),
            max_abs_product: c.max_abs_product,
            certificate: None,
            b_check: None,
            escapes,
            lifted: n_lifted,
            natural_residual: None,
            polish,
            polish_threshold: POLISH_TRIGGER * solver_tol,
        };
        return Ok((out, forward_later(wrapper, c, None)));
    }
    let (reported, chosen, known_cert) =
        selection.ok_or_else(|| "no exact-product stage ran".to_string())?;
    let accepted_by = match reported {
        Reported::Answer(s) => Some(s),
        _ => None,
    };
    let fallback = match reported {
        Reported::WeakFallback(s) => Some(s),
        _ => None,
    };
    // Certified before forwarding: when the declared model's multipliers at
    // the point are unique, the certificate's fit is what the caller
    // receives (`MpccTnlp::forward_finalize`).
    let certificate = match known_cert {
        Some(c) => c,
        None => certify_at(&inner, &pairs, &chosen.x, solver_tol, tol, sense),
    };
    // The certificate fits the minimized `σ·f`; the caller's model
    // receives multipliers for `f` itself, as a solve without pairs
    // reports them (upstream un-scales duals by the objective scaling).
    let model_duals = certificate
        .as_ref()
        .and_then(|c| c.multipliers.as_ref())
        .map(|mm| {
            let s = |v: &[Number]| v.iter().map(|x| sense * x).collect::<Vec<Number>>();
            (s(&mm.lambda), s(&mm.z_l), s(&mm.z_u))
        });
    let total_iterations = solves.iter().map(|s| s.iterations).sum();
    let nat_res = model_at(&inner, &chosen.x, sense)
        .and_then(|mp| natural_residual(&mp.input(&pairs, solver_tol, tol)).map(|(r, _)| r));
    let out = MpccOutcome {
        status: chosen.status,
        statistics: chosen.statistics.clone(),
        accepted_by,
        fallback,
        reported,
        strategy,
        solves,
        total_iterations,
        x: chosen.x.clone(),
        max_abs_product: chosen.max_abs_product,
        certificate,
        b_check,
        escapes,
        lifted: n_lifted,
        natural_residual: nat_res,
        polish,
        polish_threshold: POLISH_TRIGGER * solver_tol,
    };
    Ok((out, forward_later(wrapper, chosen, model_duals)))
}

/// Multipliers `(lambda, z_l, z_u)` of the declared model.
type ModelDuals = (Vec<Number>, Vec<Number>, Vec<Number>);

/// Hands the declared model the solve `c`, once called.
fn forward_later(
    wrapper: Rc<RefCell<MpccTnlp>>,
    c: Captured,
    model_duals: Option<ModelDuals>,
) -> Forward {
    Box::new(move || {
        let mut w = wrapper.borrow_mut();
        w.set_start_override(None);
        w.forward_finalize(
            c.solver_return,
            &c.x,
            &c.z_l,
            &c.z_u,
            &c.lambda,
            (model_duals.as_ref()).map(|(l, zl, zu)| (&l[..], &zl[..], &zu[..])),
            &IpoptData::default(),
            &IpoptCq::default(),
        );
    })
}

/// What the run has left for a B-stationarity check (gh#1279): up to
/// `2^MAX_ENUMERATED_BIACTIVE` branch LPs over the whole model, outside any
/// solve's own time check, so it spends the caller's `max_wall_time` /
/// `max_cpu_time` like a lowered solve. `None` when the caller set neither.
fn b_check_deadline(app: &IpoptApplication) -> Option<pounce_common::timing::Deadline> {
    let (wall_left, cpu_left) = app.run_time_left();
    (wall_left.is_some() || cpu_left.is_some()).then(|| {
        pounce_common::timing::Deadline::new(
            wall_left.unwrap_or(Number::INFINITY),
            cpu_left.unwrap_or(Number::INFINITY),
        )
    })
}

/// A B-check bounded by the run's time limit and by
/// [`b_check_budget`] of the run's wall time so far, measured
/// from the run clock `solve_mpcc` holds.
fn bounded_b_check(app: &IpoptApplication, inp: &CertificateInput<'_>) -> BCheck {
    let deadline = b_check_deadline(app);
    let run_secs = pounce_common::utils::wallclock_time() - app.run_clock().0;
    check_b_stationarity_until(
        inp,
        BCheckLimits {
            deadline: deadline.as_ref(),
            budget_secs: b_check_budget(run_secs),
        },
    )
}

/// Iterations the converged solves of `stage` have spent so far: what the
/// stage's budgets are proportional to.
///
/// Only converged solves count. A budget scales a later solve to the work
/// that produced the point it starts from or competes with, and a solve that
/// stopped at its cap or failed produced none: counted, its `max_iter` set
/// the next budget to `max_iter` again, so one stall paid for the next.
/// Measured on gh#776's methanol-water startup column (323 and 425 pairs),
/// where it compounded: a cold exact product, an exact finish and a polish
/// each ran 2,800-3,000 iterations to no effect, 46% of one run's
/// iterations after its S answer was in hand. This is the rule the warm
/// rungs already follow ([`warm_rung_max_iter`]: "the attempt that produced
/// the previous rung's point").
fn iterations_of(solves: &[MpccSolveRecord], stage: MpccStage) -> usize {
    converged_iterations(solves.iter().filter(|s| s.stage == stage))
}

/// [`MpccSolveRecord::budget_iterations`] summed over the converged solves.
fn converged_iterations<'a>(solves: impl Iterator<Item = &'a MpccSolveRecord>) -> usize {
    solves
        .filter(|s| converged(s.status))
        .map(|s| s.budget_iterations)
        .sum()
}

/// A converged point whose certificate does not say stationary, reported at
/// the acceptable level: the lowered solve's success is not the model's.
fn acceptable(c: Captured) -> Captured {
    Captured {
        status: ApplicationReturnStatus::SolvedToAcceptableLevel,
        solver_return: SolverReturn::StopAtAcceptablePoint,
        ..c
    }
}

/// At most this many branch NLPs from one reported point.
const MAX_BRANCH_ESCAPES: usize = 3;

/// The console line for a B-stationarity check.
fn describe_b_check(bc: &BCheck) -> String {
    let how = if bc.enumerated {
        format!(
            "{} biactive pair{}, {} branch LP{}",
            bc.n_biactive,
            if bc.n_biactive == 1 { "" } else { "s" },
            bc.branches_solved,
            if bc.branches_solved == 1 { "" } else { "s" }
        )
    } else if bc.enumeration_too_slow {
        format!(
            "{} biactive pair{}, too slow to enumerate (first branch LP timed); heuristic \
             branch",
            bc.n_biactive,
            if bc.n_biactive == 1 { "" } else { "s" },
        )
    } else {
        format!(
            "{} biactive pairs, too many to enumerate; heuristic branch",
            bc.n_biactive
        )
    };
    match &bc.verdict {
        BVerdict::B => format!(
            "pounce: complementarity: B-stationarity ({how}): B-stationary -- no branch descends."
        ),
        BVerdict::NotB { decrease, .. } => format!(
            "pounce: complementarity: B-stationarity ({how}): not B-stationary -- a branch \
             descends (∇f·d = {decrease:.2e}); re-solving that branch."
        ),
        BVerdict::NotChecked(why) => {
            format!("pounce: complementarity: B-stationarity ({how}): not decided ({why}).")
        }
    }
}

/// The *inner* model's objective at `x`; `+inf` if it cannot be evaluated,
/// so an unevaluable answer never wins the comparison.
fn objective_at(inner: &Rc<RefCell<dyn TNLP>>, x: &[Number]) -> Number {
    inner
        .borrow_mut()
        .eval_f(x, true)
        .filter(|f| f.is_finite())
        .unwrap_or(Number::INFINITY)
}

/// The cold exact product's verdict from its solves in order (`= 0`, then
/// `<= 0` when the equality was refused or failed): the inequality's when it
/// converged or when the equality was refused (no point, or too few degrees
/// of freedom), the equality's otherwise — so a model where both fail
/// reports what it did before the inequality ran after a failure.
fn cold_verdict(cold: &[Captured]) -> Option<Captured> {
    match cold {
        [] => None,
        [only] => Some(only.clone()),
        [eq, ineq, ..] => {
            let eq_refused =
                eq.status == ApplicationReturnStatus::NotEnoughDegreesOfFreedom || eq.x.is_empty();
            if eq_refused || converged(ineq.status) {
                Some(ineq.clone())
            } else {
                Some(eq.clone())
            }
        }
    }
}

/// The exact stage's verdict -- what is reported when nothing answers -- from
/// its two solves: the cold exact product's own whenever it returned a point
/// (it is the plain lowered model), else the relaxed path's (its finish, or
/// its relaxation's infeasibility), else the cold solve's refusal.
///
/// The relaxed path does not override a cold solve that has a point, even
/// when the relaxation reports infeasible. The relaxation contains the
/// model, so a relaxation that truly has no feasible point means the model
/// has none either; but an interior-point `Infeasible_Problem_Detected` is
/// local (a stationary point of the infeasibility measure from one start),
/// not a proof, and preferring it would turn a cold solve's "out of
/// iterations" into a stronger claim than either solve established (review of
/// #1121).
fn exact_stage_verdict(path: Option<Captured>, cold: Option<Captured>) -> Option<Captured> {
    match (path, cold) {
        (_, Some(c)) if !c.x.is_empty() => Some(c),
        (Some(p), c) => Some(p).or(c),
        (None, c) => c,
    }
}

/// The point and status reported when no stage answered: the exact-product
/// stage's. If that stage has no point (refused before iteration 0), the
/// point is borrowed from the first stage that has one — but the status stays
/// the exact stage's. A relaxed solve's `Solve_Succeeded` is a success on the
/// relaxation; carried over whole, it reported success for a model the exact
/// stage had proved infeasible (PR review of #1103).
fn verdict_of(exact: Option<Captured>, first: Option<Captured>) -> Option<Captured> {
    match (exact, first) {
        (Some(e), _) if !e.x.is_empty() => Some(e),
        (Some(e), Some(f)) => Some(Captured {
            status: e.status,
            solver_return: e.solver_return,
            statistics: e.statistics,
            ..f
        }),
        (e, f) => e.or(f),
    }
}

/// The *inner* model's data at a point, as the certificate and the
/// B-stationarity check read it.
struct ModelPoint {
    x: Vec<Number>,
    grad_f: Vec<Number>,
    g: Vec<Number>,
    jac: Vec<(usize, usize, Number)>,
    x_l: Vec<Number>,
    x_u: Vec<Number>,
    g_l: Vec<Number>,
    g_u: Vec<Number>,
}

impl ModelPoint {
    fn input<'a>(
        &'a self,
        pairs: &'a [ComplementarityPair],
        solver_tol: Number,
        feas_tol: Number,
    ) -> CertificateInput<'a> {
        CertificateInput {
            x: &self.x,
            grad_f: &self.grad_f,
            g: &self.g,
            jac: &self.jac,
            x_l: &self.x_l,
            x_u: &self.x_u,
            g_l: &self.g_l,
            g_u: &self.g_u,
            pairs,
            solver_tol,
            feas_tol,
        }
    }
}

/// Evaluate the *inner* model at `x`, the objective gradient in the
/// minimized sense. `None` if any callback declines.
fn model_at(inner: &Rc<RefCell<dyn TNLP>>, x: &[Number], sense: Number) -> Option<ModelPoint> {
    let mut m = inner.borrow_mut();
    let info = m.get_nlp_info()?;
    let (n, mm, nnz) = (info.n as usize, info.m as usize, info.nnz_jac_g as usize);
    if x.len() != n {
        return None;
    }
    let off = match info.index_style {
        IndexStyle::C => 0,
        IndexStyle::Fortran => 1,
    };
    let (mut x_l, mut x_u, mut g_l, mut g_u) =
        (vec![0.0; n], vec![0.0; n], vec![0.0; mm], vec![0.0; mm]);
    if !m.get_bounds_info(BoundsInfo {
        x_l: &mut x_l,
        x_u: &mut x_u,
        g_l: &mut g_l,
        g_u: &mut g_u,
    }) {
        return None;
    }
    let mut grad_f = vec![0.0; n];
    let mut g = vec![0.0; mm];
    if !m.eval_grad_f(x, true, &mut grad_f) || !m.eval_g(x, false, &mut g) {
        return None;
    }
    grad_f.iter_mut().for_each(|d| *d *= sense);
    let (mut ir, mut jc, mut v) = (vec![0 as Index; nnz], vec![0 as Index; nnz], vec![0.0; nnz]);
    if !m.eval_jac_g(
        None,
        false,
        SparsityRequest::Structure {
            irow: &mut ir,
            jcol: &mut jc,
        },
    ) || !m.eval_jac_g(Some(x), false, SparsityRequest::Values { values: &mut v })
    {
        return None;
    }
    let jac = (0..nnz)
        .map(|k| ((ir[k] - off) as usize, (jc[k] - off) as usize, v[k]))
        .collect();
    Some(ModelPoint {
        x: x.to_vec(),
        grad_f,
        g,
        jac,
        x_l,
        x_u,
        g_l,
        g_u,
    })
}

/// The [`complementarity_gap`] of a captured point in the inner model, its
/// bounds and constraint values read back from the model. `+inf` if a
/// callback declines.
fn gap_at(
    inner: &Rc<RefCell<dyn TNLP>>,
    x: &[Number],
    z_l: &[Number],
    z_u: &[Number],
    lambda: &[Number],
) -> Number {
    let mut m = inner.borrow_mut();
    let Some(info) = m.get_nlp_info() else {
        return Number::INFINITY;
    };
    let (n, mm) = (info.n as usize, info.m as usize);
    if x.len() != n {
        return Number::INFINITY;
    }
    let (mut x_l, mut x_u, mut g_l, mut g_u) =
        (vec![0.0; n], vec![0.0; n], vec![0.0; mm], vec![0.0; mm]);
    let mut g = vec![0.0; mm];
    if !m.get_bounds_info(BoundsInfo {
        x_l: &mut x_l,
        x_u: &mut x_u,
        g_l: &mut g_l,
        g_u: &mut g_u,
    }) || !m.eval_g(x, true, &mut g)
    {
        return Number::INFINITY;
    }
    complementarity_gap(x, z_l, z_u, &x_l, &x_u, &g, lambda, &g_l, &g_u)
}

/// Evaluate the *inner* model at `x` and certify it. `None` if any callback
/// declines.
fn certify_at(
    inner: &Rc<RefCell<dyn TNLP>>,
    pairs: &[ComplementarityPair],
    x: &[Number],
    solver_tol: Number,
    feas_tol: Number,
    sense: Number,
) -> Option<Certificate> {
    let mp = model_at(inner, x, sense)?;
    Some(certify(&mp.input(pairs, solver_tol, feas_tol)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cap(status: ApplicationReturnStatus, x: Vec<Number>) -> Captured {
        Captured {
            status,
            solver_return: SolverReturn::InternalError,
            statistics: SolveStatistics::default(),
            max_abs_product: if x.is_empty() { Number::INFINITY } else { 0.25 },
            slack: if x.is_empty() { Number::INFINITY } else { 0.0 },
            gap: if x.is_empty() { Number::INFINITY } else { 0.0 },
            exact_lowering: true,
            x,
            z_l: Vec::new(),
            z_u: Vec::new(),
            lambda: Vec::new(),
        }
    }

    fn rec(stage: MpccStage, status: ApplicationReturnStatus, its: usize) -> MpccSolveRecord {
        MpccSolveRecord {
            stage,
            tau: None,
            status,
            iterations: its,
            budget_iterations: its,
            max_abs_product: 0.0,
            seconds: 0.0,
            objective: 0.0,
        }
    }

    /// A budget reads only converged solves: a stall at `max_iter` produced
    /// no point, and counting it handed the next solve `max_iter` again.
    /// Both branches: a converged solve counts, a capped or failed one does
    /// not, and another stage's never does.
    #[test]
    fn budgets_count_converged_solves_only() {
        use ApplicationReturnStatus as S;
        let solves = vec![
            rec(MpccStage::Continuation, S::SolveSucceeded, 164),
            rec(MpccStage::Continuation, S::MaximumIterationsExceeded, 3000),
            rec(MpccStage::Continuation, S::SolvedToAcceptableLevel, 29),
            rec(MpccStage::Continuation, S::InfeasibleProblemDetected, 2777),
            rec(MpccStage::Exact, S::SolveSucceeded, 111),
            rec(MpccStage::Exact, S::RestorationFailed, 2020),
        ];
        assert_eq!(iterations_of(&solves, MpccStage::Continuation), 164 + 29);
        assert_eq!(iterations_of(&solves, MpccStage::Exact), 111);
        assert_eq!(iterations_of(&solves, MpccStage::Penalty), 0);
        assert_eq!(converged_iterations(solves.iter()), 164 + 29 + 111);
    }

    /// gh#776: the cold exact product's verdict, every branch of
    /// [`cold_verdict`]. The equality alone when it converged; the
    /// inequality when it converged after the equality failed, or after the
    /// equality was refused; the equality's when both failed, as before the
    /// inequality ran after a failure.
    #[test]
    fn the_cold_verdict_prefers_a_converged_inequality() {
        use ApplicationReturnStatus as S;
        let st = |c: Option<Captured>| c.map(|c| (c.status, c.x.len()));
        let eq_ok = cap(S::SolveSucceeded, vec![1.0]);
        assert_eq!(st(cold_verdict(&[eq_ok])), Some((S::SolveSucceeded, 1)));
        let eq_fail = cap(S::InfeasibleProblemDetected, vec![1.0]);
        let ineq_ok = cap(S::SolveSucceeded, vec![1.0, 2.0]);
        assert_eq!(
            st(cold_verdict(&[eq_fail.clone(), ineq_ok])),
            Some((S::SolveSucceeded, 2))
        );
        let ineq_fail = cap(S::MaximumIterationsExceeded, vec![1.0, 2.0]);
        assert_eq!(
            st(cold_verdict(&[eq_fail, ineq_fail.clone()])),
            Some((S::InfeasibleProblemDetected, 1))
        );
        let eq_refused = cap(S::NotEnoughDegreesOfFreedom, Vec::new());
        assert_eq!(
            st(cold_verdict(&[eq_refused, ineq_fail])),
            Some((S::MaximumIterationsExceeded, 2))
        );
        assert!(cold_verdict(&[]).is_none());
    }

    /// The exact stage refused before iteration 0 with a proven verdict and
    /// no point, after a relaxed solve that "succeeded": the reported status
    /// is the exact stage's, never the relaxed success; only the point is
    /// borrowed.
    #[test]
    fn a_refused_exact_stage_keeps_its_own_verdict() {
        let exact = cap(
            ApplicationReturnStatus::InfeasibleProblemDetected,
            Vec::new(),
        );
        let first = cap(ApplicationReturnStatus::SolveSucceeded, vec![0.5, 0.5]);
        let v = verdict_of(Some(exact), Some(first)).unwrap();
        assert_eq!(v.status, ApplicationReturnStatus::InfeasibleProblemDetected);
        assert_eq!(v.x, vec![0.5, 0.5]);
    }

    /// Every branch of [`exact_stage_verdict`]: a cold solve with a point is
    /// the verdict even over a relaxed infeasibility (it has a point but did
    /// not converge here); a refused cold solve defers to the relaxed path;
    /// with neither, the refusal stands.
    #[test]
    fn the_cold_solve_with_a_point_is_the_exact_stages_verdict() {
        use ApplicationReturnStatus as S;
        let relaxed_infeasible = || cap(S::InfeasibleProblemDetected, vec![0.5, 0.5]);
        let cold_out_of_iterations = cap(S::MaximumIterationsExceeded, vec![1.0, 0.0]);
        let refused = || cap(S::NotEnoughDegreesOfFreedom, vec![]);

        let v = exact_stage_verdict(Some(relaxed_infeasible()), Some(cold_out_of_iterations));
        assert_eq!(v.map(|v| v.status), Some(S::MaximumIterationsExceeded));

        let v = exact_stage_verdict(Some(relaxed_infeasible()), Some(refused())).unwrap();
        assert_eq!(v.status, S::InfeasibleProblemDetected);
        assert_eq!(v.x, vec![0.5, 0.5]);

        let v = exact_stage_verdict(None, Some(refused()));
        assert_eq!(v.map(|v| v.status), Some(S::NotEnoughDegreesOfFreedom));

        assert!(exact_stage_verdict(None, None).is_none());
    }

    #[test]
    fn an_exact_stage_with_a_point_is_the_verdict() {
        let exact = cap(
            ApplicationReturnStatus::InfeasibleProblemDetected,
            vec![1.0, 0.0],
        );
        let first = cap(ApplicationReturnStatus::SolveSucceeded, vec![0.5, 0.5]);
        let v = verdict_of(Some(exact), Some(first)).unwrap();
        assert_eq!(v.status, ApplicationReturnStatus::InfeasibleProblemDetected);
        assert_eq!(v.x, vec![1.0, 0.0]);
    }
}
