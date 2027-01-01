//! Active-set QP driver — the [`pounce_qp`] parametric active-set engine
//! wired directly into the convex path, as a peer of [`crate::ipm`].
//!
//! # Why this module exists
//!
//! `solver_selection=qp-active-set` used to reach the active-set engine the
//! long way round: the CLI rewrote it to `algorithm=active-set-sqp` and ran
//! the **full SQP outer loop** over the QP, treating it as a general NLP.
//!
//! That is not mathematically wrong. With an exact Hessian and constraints
//! that are already linear, the first SQP subproblem *is* the original QP, so
//! a healthy run converges in one outer iteration (and did — successful solves
//! reported `n_iter = 1`). But it is an architectural mismatch that forfeits
//! everything the convex path already has, and pays for machinery a QP does
//! not need:
//!
//! * **No presolve.** The SQP path never touches [`crate::presolve`], so the
//!   engine faced every redundant row, fixed variable, and singleton the
//!   IPM never sees. This matters far more for an active-set method than for
//!   an IPM: interior-point iteration counts are nearly problem-size
//!   independent, whereas an active-set pivot count is *combinatorial* in the
//!   size of the active set. Presolve is the difference between a shrunk
//!   problem and one that exhausts its iteration budget.
//! * **No scaling.** No Ruiz equilibration, and `nlp_scaling` is not threaded
//!   through the SQP residuals at all.
//! * **No timing, and misleading statuses**, both of which routed through the
//!   NLP report path rather than the convex one.
//! * **Pointless overhead**: AMPL evaluation callbacks, BFGS storage, and a
//!   filter/line-search globalization, none of which do anything for a
//!   problem whose linearization is exact.
//!
//! This module is the direct route. It hands the QP straight to
//! [`ParametricActiveSetSolver`], inside the same presolve → solve → postsolve
//! wrapper the IPM runs under, so the engine inherits the convex driver's
//! problem reduction, reporting, and status vocabulary.
//!
//! The SQP route is untouched and remains correct for genuine NLPs
//! (`algorithm=active-set-sqp`), where the outer loop is doing real work.
//!
//! # Translation
//!
//! The convex → `pounce-qp` translation (and, critically, the **dual sign
//! transform** on the way back) is the same one [`crate::crossover`] performs;
//! see that module's docs for the derivation. The differences here are:
//!
//! * The Hessian is carried through. Crossover is gated to pure LPs and builds
//!   an empty `H`; a QP driver must translate `p_lower`. Both sides store the
//!   **lower triangle once, 1-based for `pounce-qp` and 0-based for the convex
//!   form**, mirroring off-diagonals implicitly — see
//!   [`QpProblem::p_mul_add`](crate::qp::QpProblem::p_mul_add) against
//!   `pounce_qp`'s `SymTMatrixSpace`, which agree exactly, so the map is a
//!   straight `+1` on both indices with no triangle fixup.
//! * The starting point comes from a **simplex phase-1 feasible vertex**
//!   rather than an IPM iterate (there is no prior iterate here to hint from).
//!   That seed is what makes this path work at all: `pounce-qp`'s own
//!   l1-elastic phase-1 does not terminate on the degenerate netlib-derived
//!   QPs in the Maros-Mészáros set, and handing `solve` a feasible primal
//!   routes it straight to phase-2, which is the part of the method that is
//!   strong. See `crate::simplex::simplex_seed`.
//! * Every terminal status is mapped, not just `Optimal` — this is the primary
//!   driver, so it must report `MaxIter` / `NumericalError` / `Infeasible` /
//!   `Unbounded` honestly rather than falling back to a previous solution.
//!
//! The translation itself is [`ActiveSetQp`], owned rather than built in
//! locals, and the read-back is `back_translate`. Both are shared with
//! [`ActiveSetSession`](crate::active_set_session::ActiveSetSession), the
//! persistent form of this driver: it keeps the `(problem, solution)` pair in
//! the engine's coordinates so a *family* of QPs can be traced parametrically
//! instead of solved cold one at a time (gh #769). Everything below is reached
//! by that session rather than restated in it, so a session solve that reuses
//! nothing is this driver, unchanged.

use pounce_common::types::{NLP_LOWER_BOUND_INF, NLP_UPPER_BOUND_INF};
use pounce_linalg::triplet::{GenTMatrix, GenTMatrixSpace, SymTMatrix, SymTMatrixSpace};
use pounce_linsol::SparseSymLinearSolverInterface;
// `ActiveSetOverrides` is `pounce-qp`'s: it overlays the `sqp_qp_*` family
// onto a `QpOptions` base, which the SQP subproblem path in
// `pounce-algorithm` needs too, and `pounce-qp` is the only crate both of
// them depend on. Re-exported from this crate's root, so the public path
// callers already use is unchanged.
use pounce_qp::{
    ActiveSetOverrides, BoundStatus, ConsStatus, HessianInertia, ParametricActiveSetSolver,
    QpOptions as ActiveSetOptions, QpProblem as ActiveSetProblem, QpSolver,
    QpStatus as ActiveSetStatus, QpWarmStart, SecondOrderVerdict, WorkingSet,
};

use crate::ipm::{FARKAS_RESID_TOL, QpOptions, dot, finite_or_failed, inf_norm};
use crate::qp::{
    BOUND_INF, BoxScreen, QpProblem, QpSolution, QpStatus, Triplet, reduced_accuracy_band,
    screen_variable_box,
};

/// Clamp a convex lower-bound value to pounce-qp's `±1e19` free convention.
fn to_qp_lower(lb: f64) -> f64 {
    if lb <= NLP_LOWER_BOUND_INF {
        NLP_LOWER_BOUND_INF
    } else {
        lb
    }
}

/// Clamp a convex upper-bound value to pounce-qp's `±1e19` free convention.
fn to_qp_upper(ub: f64) -> f64 {
    if ub >= NLP_UPPER_BOUND_INF {
        NLP_UPPER_BOUND_INF
    } else {
        ub
    }
}

/// A solution carrying no information, returned when the engine reports a
/// status for which no iterate is meaningful. `x` is zero-filled rather than
/// left empty so downstream residual/objective code has the right lengths.
pub(crate) fn empty_solution(n: usize, m_eq: usize, m_ineq: usize, status: QpStatus) -> QpSolution {
    QpSolution {
        status,
        x: vec![0.0; n],
        y: vec![0.0; m_eq],
        z: vec![0.0; m_ineq],
        z_lb: vec![0.0; n],
        z_ub: vec![0.0; n],
        obj: 0.0,
        iters: 0,
        iterates: Vec::new(),
    }
}

/// Solve a **convex** QP with the [`pounce_qp`] parametric active-set engine.
///
/// Signature-compatible with [`crate::ipm::solve_qp_ipm`] so the CLI driver
/// can select between them without restructuring, including the
/// `make_backend` factory (the active-set engine may need more than one
/// backend instance over a solve).
///
/// The caller vouches that `prob.p_lower` is positive semidefinite — that is
/// what [`HessianInertia::Psd`] *claims* to the engine. Use
/// [`solve_qp_active_set_inertia`] for a Hessian that is (or may be)
/// indefinite; claiming PSD for one understates the curvature the engine has
/// to control, and two of the settings this driver picks are chosen on that
/// claim (see there for which).
pub fn solve_qp_active_set<F>(
    prob: &QpProblem,
    opts: &QpOptions,
    engine: &ActiveSetOverrides,
    make_backend: &mut F,
) -> QpSolution
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    solve_qp_active_set_inertia(prob, opts, engine, HessianInertia::Psd, make_backend)
}

/// [`solve_qp_active_set`], with the caller's claim about the inertia of `P`
/// made explicit — the entry point for a **nonconvex** (indefinite-Hessian) QP.
///
/// The active-set engine handles indefinite Hessians by construction: §4.5
/// inertia control shifts the H block until the reduced KKT factor has the
/// right inertia, so phase-2 descends on a locally convex model and the point
/// it reaches satisfies the first-order conditions of the *original* QP.
///
/// **First-order conditions are not local optimality**, and this doc comment
/// used to say they were — "what it returns for an indefinite `P` is therefore
/// a local solution, exactly as the NLP filter-IPM's `optimal` is local on a
/// nonconvex NLP". The analogy does not hold, and the gap is the whole of
/// gh #848: on an indefinite `P` a **saddle point** satisfies the first-order
/// conditions exactly — vanishing projected gradient, sign-admissible
/// multipliers — and the inertia shift is what walks *to* one rather than what
/// prevents it. Shifting `H` to `H + δI` makes the model locally convex; it
/// does not make the model's stationary point a minimizer of `H`. The engine
/// reported `Optimal` at objective `0` on `min ½xᵀ[[1,5],[5,1]]x` over
/// `[−1,1]²`, whose minimum is `−4`. Begun at `x0 = [0.99, −0.99]`
/// (`f = −3.92`) it still returned `f ≈ 0`, so it moved **uphill** and
/// certified the result.
///
/// Two guards now stand between that and an `Optimal`, and they are not
/// redundant — each covers a class the other cannot see.
///
/// * **Certification, in the engine** (`pounce-qp`'s `negcurv`). At a
///   first-order point it asks whether `ZᵀHZ` is positive definite on
///   `null(A_W)`, and answers with a witness: `d` with `A_W d = 0` checked
///   explicitly and `dᵀHd < 0` evaluated against `H`. It is the guard that can
///   *improve* the answer — the engine escapes along the witness, re-solves,
///   and returns the better point. A witness it cannot get off downgrades the
///   status; a probe that cannot conclude leaves the first-order verdict
///   standing, never claiming a certificate it does not hold.
///   [`verify_status`] is handed the finding through `QpStats::second_order`,
///   because it cannot re-derive it: the returned point is first-order clean
///   by construction. `certify_second_order` turns it off, and it costs
///   nothing under [`HessianInertia::Psd`], where it never runs.
///
/// * **Refutation by exhibition, here** ([`refute_indefinite_optimum`]). This
///   one searches the free set and then unrestrictedly, so it is *not* limited
///   to the working set's null space — and it demotes only after walking the
///   direction and evaluating a strictly better feasible point, so no false
///   demotion is available to it. Where the direction is a feasible recession
///   one it returns the unboundedness certificate instead.
///
/// The second exists because the first has a blind spot with a name: negative
/// curvature behind a **degenerate active bound**. A bound whose multiplier is
/// exactly zero stays in the working set — the drop rule needs a multiplier
/// that violates its sign condition by more than `opt_tol` — and the null space
/// the certification searches is then too small. `pounce-qp`'s `negcurv`
/// module carries the worked example.
///
/// What neither gives is a **global** solution, and seeing past every working
/// set is the NP-hard part of nonconvex QP, which a status check must not
/// pretend to do.
///
/// Two things this driver does for the convex case change under
/// [`HessianInertia::Indefinite`]:
///
/// * **Schur updates are turned off** (as a default — an explicit
///   `sqp_qp_use_schur_updates=yes` still wins). The rank-2 SMW update in
///   `SchurState::apply_change` does not re-check inertia, so a DROP can
///   enlarge the active-set null space and expose negative curvature that the
///   cached factor will not regularize until the next reset. That gap is
///   documented on `pounce_qp::solver` as latent *for indefinite inputs*, and
///   it is latent precisely because nothing had ever fed this driver one. The
///   refactor path runs `factorize_with_inertia_control` every iteration and
///   has no such window. [`engine_options`] applies this, so an external
///   driver assembling the solve out of [`ActiveSetQp`] gets it too.
/// * **`hessian_inertia` stops claiming PSD**, so the l1-elastic
///   reformulation marks its augmented problem indefinite rather than
///   collapsing it to PSD.
///
/// The unboundedness certificate ([`ray_certifies_unbounded`]) needed no
/// switch: it accepts a feasible recession direction of *negative curvature*,
/// which is unreachable for a PSD `P` and is the way a nonconvex QP runs off
/// to `−∞`. Until the second-order test existed, though, nothing ever handed
/// it such a ray — every `Unbounded` the engine produced came from the
/// zero-curvature branch, so the negative-curvature one was written and
/// unreachable (gh #791). The escape is its producer:
/// `crates/pounce-convex/tests/issue848_saddle_not_optimal.rs` reaches it on
/// `min ½(x₀² − x₁²)` with both variables free.
///
/// Not offered on [`ActiveSetSession`](crate::active_set_session::ActiveSetSession):
/// that surface warm-starts one problem from the last, and the homotopy it
/// traces is a predictor built for the convex case. A nonconvex sequence wants
/// its own measurement before it gets an entry point.
pub fn solve_qp_active_set_inertia<F>(
    prob: &QpProblem,
    opts: &QpOptions,
    engine: &ActiveSetOverrides,
    inertia: HessianInertia,
    make_backend: &mut F,
) -> QpSolution
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    crate::deadline::with_deadline(opts.time_limit, || {
        crate::ipm::in_natural_units(prob, &[], opts, |prob, opts, _| {
            solve_qp_active_set_attempt(prob, opts, engine, inertia, make_backend).sol
        })
    })
}

/// [`solve_qp_active_set`], keeping the `pounce-qp`-side pair the winning
/// attempt produced.
///
/// Exists for [`ActiveSetSession`](crate::active_set_session::ActiveSetSession),
/// which needs `(qp_prev, sol_prev)` in the engine's own coordinates to trace
/// the next problem parametrically from this one (gh #769). The free function
/// above discards it, so a caller that does not warm-start pays nothing beyond
/// the translated problem it was going to build anyway.
pub(crate) fn solve_qp_active_set_attempt<F>(
    prob: &QpProblem,
    opts: &QpOptions,
    engine: &ActiveSetOverrides,
    inertia: HessianInertia,
    make_backend: &mut F,
) -> Attempt
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    crate::deadline::with_deadline(opts.time_limit, || {
        if crate::deadline::expired() {
            return Attempt::opaque(empty_solution(
                prob.n,
                prob.m_eq(),
                prob.m_ineq(),
                QpStatus::TimeLimit,
            ));
        }
        let mut att = solve_qp_active_set_inner(prob, opts, engine, inertia, make_backend);
        // One gate over every exit of the body below — see [`finite_or_failed`].
        att.sol = finite_or_failed(prob, att.sol);
        att.sol = settle_feasibility(prob, opts, engine, att.sol, make_backend);
        att.sol = crate::ipm::settle_unbounded(
            prob,
            &[],
            opts,
            att.sol,
            make_backend,
            |prob, opts, backend| {
                let att =
                    solve_qp_active_set_inner(prob, opts, engine, HessianInertia::Psd, backend);
                finite_or_failed(prob, att.sol)
            },
        );
        // gh#1318: a `PrimalInfeasible` here is certified on `(y, z)` against
        // the box (`certifies_primal_infeasible`), and the bound multipliers
        // that go with it were never formed: they came back zero (the
        // feasibility probe drops them) or as an optimality iterate's. The
        // ones that complete the ray are determined by `(y, z)`.
        if att.sol.status == QpStatus::PrimalInfeasible {
            (att.sol.z_lb, att.sol.z_ub) =
                crate::certificate::farkas_bound_multipliers(prob, &att.sol.y, &att.sol.z);
        }
        if crate::deadline::expired() {
            // Shared policy with the IPM path: a deadline crossing observed
            // *after* the inner solve returned relabels a give-up status, but
            // never overwrites a verdict. See [`crate::ipm::mark_timed_out`].
            att.sol = crate::ipm::mark_timed_out(att.sol);
        }
        att
    })
}

/// Settle whether a `DualInfeasible` answer's problem has a feasible point at
/// all. Any other status is returned unchanged.
///
/// A recession direction proves unboundedness only if some point is feasible
/// (gh#1410). The engine reaches this verdict from an infeasible iterate as
/// readily as from a feasible one, so an infeasible QP with a ray read as
/// unbounded (gh#1425). The objective-free twin has the same feasible set and
/// cannot be unbounded, whatever the inertia of `P`, so the whole ladder is run
/// on it: its simplex seed's phase 1 is what most often yields the Farkas pair.
/// The pair is certified against the twin's rows and box, which are `prob`'s.
/// A twin that proves nothing leaves the verdict standing.
///
/// Costs a second solve, only on this verdict; its iterations are added.
pub(crate) fn settle_feasibility<F>(
    prob: &QpProblem,
    opts: &QpOptions,
    engine: &ActiveSetOverrides,
    mut sol: QpSolution,
    make_backend: &mut F,
) -> QpSolution
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    if sol.status != QpStatus::DualInfeasible || crate::deadline::expired() {
        return sol;
    }
    let twin = crate::presolve::objective_free_twin(prob);
    let probe =
        solve_qp_active_set_inner(&twin, opts, engine, HessianInertia::Psd, make_backend).sol;
    let probe = finite_or_failed(&twin, probe);
    sol.iters += probe.iters;
    if probe.status == QpStatus::PrimalInfeasible {
        debug_trace(|| "DualInfeasible -> PrimalInfeasible: no feasible point (gh#1425)".into());
        sol.status = QpStatus::PrimalInfeasible;
        (sol.z_lb, sol.z_ub) =
            crate::certificate::farkas_bound_multipliers(prob, &probe.y, &probe.z);
        sol.y = probe.y;
        sol.z = probe.z;
    }
    sol
}

/// One trip through the engine: the convex-space answer, and — when the caller
/// is a session that may warm-start from it — the `pounce-qp`-space pair it
/// came from.
///
/// `native` is `None` whenever the pair would be a *lie* about the reported
/// answer: a hard engine error (there is no solution), and the equilibrated
/// retry (whose pair describes the scaled problem, not the one the caller
/// posed). It is deliberately **not** cleared when the solve merely failed —
/// deciding which verdicts are worth tracing from belongs to the session, and
/// it applies that rule in one place
/// ([`ActiveSetSession::remember`](crate::active_set_session::ActiveSetSession)),
/// where the *reported* status is also in hand. The `finite_or_failed` gate
/// above can replace `sol` outright without touching `native`; that same rule
/// is what keeps the mismatch from ever being warm-started from, because a
/// replaced solution never carries a solved status.
pub(crate) struct Attempt {
    pub(crate) sol: QpSolution,
    pub(crate) native: Option<NativeSolve>,
}

impl Attempt {
    /// An answer with no engine pair behind it.
    pub(crate) fn opaque(sol: QpSolution) -> Self {
        Attempt { sol, native: None }
    }
}

/// A `pounce-qp` problem and the solution the engine returned for it — the two
/// arguments [`QpSolver::solve_parametric`] takes as `(qp_prev, sol_prev)`.
pub(crate) struct NativeSolve {
    pub(crate) qp: ActiveSetQp,
    pub(crate) sol: pounce_qp::QpSolution,
}

fn solve_qp_active_set_inner<F>(
    prob: &QpProblem,
    opts: &QpOptions,
    engine: &ActiveSetOverrides,
    inertia: HessianInertia,
    make_backend: &mut F,
) -> Attempt
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    // ---- Screen the variable box before anything else (gh #295, gh #491) ----
    //
    // Peer to the screen [`crate::ipm`] runs at each of its own entry points;
    // see [`screen_variable_box`] for why an empty box must not be left to the
    // engine (on this path it panicked) and why a hairline crossing is repaired
    // rather than rejected.
    let snapped;
    let prob = match screen_variable_box(prob) {
        BoxScreen::Feasible => prob,
        BoxScreen::Empty => {
            return Attempt::opaque(empty_solution(
                prob.n,
                prob.m_eq(),
                prob.m_ineq(),
                QpStatus::PrimalInfeasible,
            ));
        }
        BoxScreen::Snapped(p) => {
            snapped = p;
            &snapped
        }
    };

    // Ruiz equilibration is applied as a **retry after failure**, not
    // unconditionally, because for this engine it is a genuine trade rather
    // than an improvement. Measured on Maros-Mészáros:
    //
    // | problem  | unscaled            | Ruiz-equilibrated   |
    // |----------|---------------------|---------------------|
    // | LOTSCHD  | MaxIter (2.36)      | **Optimal (2398.4)**|
    // | CVXQP1_S | **Optimal (11590.7)**| MaxIter (17220)    |
    // | CVXQP2_S | **Optimal (8120.9)** | MaxIter (9965)     |
    //
    // Scaling rescues the badly-scaled netlib-derived instances and breaks the
    // well-scaled CVXQP family, so *neither* fixed choice dominates. Solving
    // unscaled first and equilibrating only when that fails takes both columns'
    // wins and cannot regress: we reach the retry only after the first attempt
    // already failed to produce a verified KKT point. This mirrors the IPM's
    // own HSDE-then-Ruiz fallback (`solve_qp_ipm_core`) and its reasoning
    // — "there is nothing left to regress".
    let unscaled_opts = QpOptions {
        equilibrate: false,
        ..*opts
    };

    // ---- An LP takes the simplex seed first (gh#974) ----
    //
    // For an LP the seeded route below — a simplex phase-1 vertex, then
    // active-set phase-2 from it — *is* the simplex method, and it is the
    // attempt this engine is good at. The homotopy is the wrong start for one:
    // its `t = 0` problem is the box relaxation, which for an LP is either
    // unbounded or made bounded by an artificial `δ` far from anything the
    // rows allow. On NETLIB `DEGEN2` (`lp_degen2`, n = 473) the path took 60 s
    // to hand over a point 10.6 infeasible, and every recovery after it —
    // phase-2 to `MaxIter`, l1-elastic from cold, the feasibility passes —
    // spent the full 8530-iteration budget; the first attempt alone ran past
    // 1100 s. The seeded attempt solves it in 7.8 s. That route used to look
    // cheap only because a hard error ended it at the handoff (the gh#974
    // defect itself).
    //
    // Why only an LP: the ordering note on the last-resort stage below is
    // about QPs (`QPCBOEI1`, where a seeded first attempt consumed the budget
    // the Ruiz retry needed), and a QP's homotopy starts from a genuine
    // box-relaxed minimizer. Nothing about a QP's route changes here.
    let lp_seeded_first =
        prob.p_lower.iter().all(|t| t.val == 0.0) && engine.use_homotopy != Some(false);
    // Every attempt below is work this call did, whichever one is returned:
    // the returned `iters` is their sum, the rule the IPM's warm/cold pair
    // already follows ([`crate::ipm`]'s `merge_warm_cold`, gh #988). Charged
    // through [`charged`] at each exit; nothing here reads `iters` to choose
    // between attempts — [`outranks`] and [`is_final`] look at the status
    // only (gh#1042: Maros-Meszaros `QSCFXM1` ran two attempts and reported
    // the second's alone).
    let mut spent: usize = 0;
    let mut lp_seeded = None;
    if lp_seeded_first {
        let seeded_engine = ActiveSetOverrides {
            use_homotopy: Some(false),
            ..*engine
        };
        let seeded = solve_translated(
            prob,
            &unscaled_opts,
            &seeded_engine,
            inertia,
            make_backend,
            FeasibilityProbe::Allowed,
        );
        spent += seeded.sol.iters;
        if is_final(seeded.sol.status) {
            return charged(seeded, spent);
        }
        if crate::deadline::expired() {
            return charged(timed_out(seeded), spent);
        }
        lp_seeded = Some(seeded);
    }

    let att = solve_translated(
        prob,
        &unscaled_opts,
        engine,
        inertia,
        make_backend,
        FeasibilityProbe::Allowed,
    );
    spent += att.sol.iters;
    let mut best = match lp_seeded {
        Some(seeded) if outranks(&seeded.sol, &att.sol) => seeded,
        _ => att,
    };
    if is_final(best.sol.status) {
        return charged(best, spent);
    }
    if crate::deadline::expired() {
        return charged(timed_out(best), spent);
    }

    if opts.equilibrate {
        let (scaled, scaling) = crate::equilibrate::equilibrate(prob);
        let mut retry = solve_translated(
            &scaled,
            &unscaled_opts,
            engine,
            inertia,
            make_backend,
            FeasibilityProbe::Allowed,
        );
        // The pair belongs to the *scaled* problem, so it is not a `(qp_prev,
        // sol_prev)` for anything the caller will pose next; drop it rather
        // than let a session trace a path from coordinates it never asked for.
        retry.native = None;
        scaling.unscale_solution(prob, &mut retry.sol);
        // Re-verify against the ORIGINAL problem: the verdict reached inside the
        // scaled solve certifies a KKT point of the *scaled* QP, and unscaling
        // moves the residuals, so it has to be re-earned here rather than carried
        // over on the strength of the wrong problem's numbers.
        retry.sol.status =
            reverify_after_unscale(retry.sol.status, &mut retry.sol, prob, opts, make_backend);
        // The same last test as an unscaled attempt's verdict (see
        // [`ray_survives_cleaning`]), against the original problem.
        if retry.sol.status == QpStatus::DualInfeasible
            && unclean_ray_verdict(prob, &retry.sol.x, None, make_backend)
        {
            retry.sol.status = withdrawn_verdict_status();
        }
        spent += retry.sol.iters;
        // Keep the original failure when the retry also fails, so the reported
        // status describes the attempt made on the problem as the user posed it.
        // `PrimalInfeasible` and `DualInfeasible` count as wins here because
        // `reverify_after_unscale` just re-earned each against the *original*
        // problem — the Farkas pair from the multipliers, the recession ray from
        // the unscaled iterate's direction (gh#1034). Before that, a retry's
        // `DualInfeasible` could not win: the engine's ray never leaves
        // `solve_translated`, so there was nothing to re-check, and a verdict the
        // retry had reached correctly was discarded for the first attempt's
        // `NumericalFailure`.
        if outranks(&retry.sol, &best.sol) {
            best = retry;
        }
        if is_final(best.sol.status) {
            return charged(best, spent);
        }
        if crate::deadline::expired() {
            return charged(timed_out(best), spent);
        }
    }

    // ---- Last resort: the simplex seed the homotopy displaced (#413) ----
    //
    // Turning the homotopy on also turned the simplex phase-1 vertex seed *off*
    // (see the `seed` binding in `solve_translated`), on the stated premise that
    // the homotopy "is feasible along the whole path" and so is itself the
    // cold-start mechanism. That premise is false — see the path-feasibility
    // guard in `pounce_qp::homotopy` — and when it fails the engine is left with
    // *neither* mechanism: no usable path, and no seed, so it cold-starts the
    // l1-elastic phase-1 that this module's own header records as not
    // terminating on the degenerate netlib-derived QPs in Maros-Mészáros.
    //
    // That is the #413 timeout mode, and it is not a slow corrector. On
    // `QSHARE2B` the seedless route spends its entire iteration budget to return
    // `4854` against a published `11703.7`, still carrying a constraint
    // violation of 20; the seeded route solves it in 52 iterations / 0.03 s.
    //
    // Ordering is load-bearing. This runs *after* the Ruiz retry, not before:
    // both earlier attempts are then bit-identical to what they were, so nothing
    // that used to solve can be displaced — including by the clock, which is the
    // way an added stage can regress a benchmark even when its logic cannot.
    // (Measured: with this stage first, `QPCBOEI1` went from 0.68 s to a 60 s
    // timeout, because the seeded attempt consumed the budget the Ruiz retry
    // needed.) When the caller already asked for `use_homotopy=no`, the first
    // attempt was seeded and there is nothing new to try.
    if engine.use_homotopy != Some(false) && !lp_seeded_first {
        if crate::deadline::expired() {
            return charged(timed_out(best), spent);
        }
        let seeded_engine = ActiveSetOverrides {
            use_homotopy: Some(false),
            ..*engine
        };
        let seeded = solve_translated(
            prob,
            &unscaled_opts,
            &seeded_engine,
            inertia,
            make_backend,
            FeasibilityProbe::Allowed,
        );
        spent += seeded.sol.iters;
        if outranks(&seeded.sol, &best.sol) {
            return charged(seeded, spent);
        }
    }

    charged(best, spent)
}

/// `att`, reporting `spent` — the iterations of every attempt the driver ran,
/// the returned one included — as its own. Reporting only: the solution, its
/// status and its engine pair are untouched (gh#1042).
fn charged(mut att: Attempt, spent: usize) -> Attempt {
    att.sol.iters = spent;
    att
}

/// Is this attempt's verdict one no later rung could improve on? Every
/// [`is_conclusive`] verdict except `OptimalInaccurate`: that one is a usable
/// answer, kept as the fallback, but the next rung can still certify the same
/// point cleanly (gh#974 — on gh#958's QP at objective scale 100 the unscaled
/// attempt ended inaccurate and the Ruiz retry, never reached, is `Optimal`).
pub(crate) fn is_final(s: QpStatus) -> bool {
    is_conclusive(s) && s != QpStatus::OptimalInaccurate
}

/// Does a later attempt's `new` replace the best-so-far `old`? The rule each
/// rung used before — a solve or a certified `PrimalInfeasible` wins over a
/// failure — plus `Optimal` over `OptimalInaccurate`, so an inaccurate best is
/// only displaced by a strictly better verdict. A `DualInfeasible` is one: its
/// ray was checked against the problem and survived cleaning, and an unbounded
/// problem has no optimum to be near. The inaccurate point it displaces is a
/// runaway that stopped early (`‖x‖ ~ 4e8` with a dual residual of `1.9`, which
/// is small only beside `‖x‖`; gh#1034), the case the interior-point driver
/// settles the same way (gh#1351).
fn outranks(new: &QpSolution, old: &QpSolution) -> bool {
    let wins = is_solved(new.status)
        || matches!(
            new.status,
            QpStatus::PrimalInfeasible | QpStatus::DualInfeasible
        );
    match old.status {
        QpStatus::OptimalInaccurate => {
            matches!(new.status, QpStatus::Optimal | QpStatus::DualInfeasible)
        }
        _ => wins,
    }
}

/// [`crate::ipm::mark_timed_out`] over an [`Attempt`].
fn timed_out(mut att: Attempt) -> Attempt {
    att.sol = crate::ipm::mark_timed_out(att.sol);
    att
}

/// Did the solve produce a usable, verified KKT point?
pub(crate) fn is_solved(s: QpStatus) -> bool {
    matches!(s, QpStatus::Optimal | QpStatus::OptimalInaccurate)
}

/// Is this verdict final — nothing a second attempt could improve on?
///
/// Either a verified KKT point or a *verified certificate*. Both are earned
/// against the original problem (`verify_status` / `reverify_after_unscale`
/// re-derive every certificate there), so there is no weaker claim here than
/// [`is_solved`] makes: an equilibrated retry cannot overturn a proof, and
/// running one anyway would only burn a second solve before falling back to
/// this same answer.
///
/// A retry's `DualInfeasible` is re-earned after unscaling from the iterate's
/// direction (`reverify_after_unscale`, gh#1034), since the engine's own ray
/// only exists inside `solve_translated`; one that does not stand up there is
/// demoted to `NumericalFailure` before it reaches this test.
pub(crate) fn is_conclusive(s: QpStatus) -> bool {
    is_solved(s)
        || matches!(
            s,
            QpStatus::PrimalInfeasible | QpStatus::DualInfeasible | QpStatus::TimeLimit
        )
}

/// May this attempt spend a second solve on the objective-free feasibility twin
/// to turn an uncertified infeasibility claim into a certified one?
///
/// Exists only to make the recursion finite: the probe re-enters
/// [`solve_translated`] on a problem whose own probe would be the identical
/// solve, so the inner call is handed [`Self::Forbidden`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FeasibilityProbe {
    Allowed,
    Forbidden,
}

/// The `pounce-qp` form of a convex [`QpProblem`], owning its storage.
///
/// [`pounce_qp::QpProblem`] borrows every array it is handed — the engine
/// never copies a matrix — so a translation cannot simply *return* one:
/// something has to hold the Hessian, the Jacobian and the four bound vectors
/// for as long as the solve runs. That something used to be a run of locals
/// inside `solve_translated`, which is why the translation was unreachable
/// from outside this module and every frontend wanting the active-set engine
/// over a convex `QpProblem` had to restate it (gh #769). It is also what a
/// *parametric* reuse needs to keep: [`QpSolver::solve_parametric`] takes the
/// previous problem as well as the previous solution, and the previous problem
/// is exactly this.
///
/// The map itself is documented in this module's header — the `+1` on both
/// index arrays with no triangle fixup, the `[A_eq ; G]` row stacking, and the
/// `±1e19` free-bound convention. [`ActiveSetSession`] is the supported way to
/// reach the engine; this type is public so that a caller doing something the
/// session does not cover translates rather than re-derives.
///
/// Translating is only half of it, and shipping only that half was the first
/// review finding on gh #769: a caller who can build the native problem but
/// cannot read its answer back still restates the dual sign transform, the
/// objective reconstruction and the verification gate — the three parts of
/// this that go wrong silently. So the return leg is public too:
/// [`engine_options`] for the settings this path was measured under, and
/// [`back_translate_verified`] (or [`back_translate`] plus [`verify_status`])
/// for the answer.
///
/// [`ActiveSetSession`]: crate::active_set_session::ActiveSetSession
pub struct ActiveSetQp {
    n: usize,
    m: usize,
    h: SymTMatrix,
    g: Vec<f64>,
    a: GenTMatrix,
    bl: Vec<f64>,
    bu: Vec<f64>,
    xl: Vec<f64>,
    xu: Vec<f64>,
    hessian_inertia: HessianInertia,
}

impl ActiveSetQp {
    /// Translate a convex QP into the engine's form.
    ///
    /// Total: every convex problem has a `pounce-qp` image, so this cannot
    /// fail. What it does *not* do is screen the problem — see
    /// [`screen_variable_box`], which the drivers run first because an empty
    /// variable box panicked the engine (gh #295).
    ///
    /// **An external caller runs it too.** The full recipe, which is what
    /// [`solve_qp_active_set`] and [`ActiveSetSession`] do internally:
    ///
    /// 1. [`screen_variable_box`] — `Empty` is a certified `PrimalInfeasible`
    ///    with no solve; `Snapped` replaces the problem with the repaired copy;
    ///    `Feasible` passes through. Skipping this turns an empty box into a
    ///    hard `Err`, and an *impossible* bound into a wrong `Optimal`.
    /// 2. `from_convex` on whatever step 1 handed back, then
    ///    [`engine_options`] and a solve of [`Self::problem`].
    /// 3. [`back_translate_verified`] for the answer.
    ///
    /// [`screen_variable_box`]: crate::screen_variable_box
    /// [`ActiveSetSession`]: crate::active_set_session::ActiveSetSession
    pub fn from_convex(prob: &QpProblem) -> Self {
        let n = prob.n;
        let m_eq = prob.m_eq();
        let m_ineq = prob.m_ineq();
        let m = m_eq + m_ineq;

        // ---- Hessian: lower triangle, 0-based -> 1-based (no triangle fixup) ----
        let mut h_irow = Vec::with_capacity(prob.p_lower.len());
        let mut h_jcol = Vec::with_capacity(prob.p_lower.len());
        let mut h_val = Vec::with_capacity(prob.p_lower.len());
        for t in &prob.p_lower {
            // Defensive: the convex form documents `row >= col`, but a caller
            // that supplied the upper triangle would otherwise be silently
            // transposed into a different matrix. Normalizing costs nothing and
            // makes the translation total.
            let (r, c) = if t.row >= t.col {
                (t.row, t.col)
            } else {
                (t.col, t.row)
            };
            h_irow.push((r + 1) as i32);
            h_jcol.push((c + 1) as i32);
            h_val.push(t.val);
        }
        let h_space = SymTMatrixSpace::new(n as i32, h_irow, h_jcol);
        let mut h = SymTMatrix::new(h_space);
        h.set_values(&h_val);

        // ---- Jacobian A_qp = [A_eq ; G], 1-based ----
        let nnz = prob.a.len() + prob.g.len();
        let mut irows = Vec::with_capacity(nnz);
        let mut jcols = Vec::with_capacity(nnz);
        let mut vals = Vec::with_capacity(nnz);
        for t in &prob.a {
            irows.push((t.row + 1) as i32);
            jcols.push((t.col + 1) as i32);
            vals.push(t.val);
        }
        for t in &prob.g {
            irows.push((m_eq + t.row + 1) as i32);
            jcols.push((t.col + 1) as i32);
            vals.push(t.val);
        }
        let mut a_qp = GenTMatrix::new(GenTMatrixSpace::new(m as i32, n as i32, irows, jcols));
        a_qp.set_values(&vals);

        // ---- Row bounds: eq rows bl=bu=b; ineq rows bl=-inf, bu=h ----
        let mut bl = Vec::with_capacity(m);
        let mut bu = Vec::with_capacity(m);
        for &bk in &prob.b {
            bl.push(bk);
            bu.push(bk);
        }
        for &hi in &prob.h {
            bl.push(NLP_LOWER_BOUND_INF);
            bu.push(to_qp_upper(hi));
        }

        // ---- Variable bounds ----
        let mut xl = Vec::with_capacity(n);
        let mut xu = Vec::with_capacity(n);
        for i in 0..n {
            xl.push(to_qp_lower(prob.lb_of(i)));
            xu.push(to_qp_upper(prob.ub_of(i)));
        }

        Self {
            n,
            m,
            h,
            g: prob.c.clone(),
            a: a_qp,
            bl,
            bu,
            xl,
            xu,
            // The convex claim, which is what every caller of this translation
            // made implicitly before there was a way to say otherwise.
            // [`Self::with_hessian_inertia`] is how a nonconvex QP says so.
            hessian_inertia: HessianInertia::Psd,
        }
    }

    /// Replace the PSD claim [`Self::from_convex`] attaches.
    ///
    /// The claim is not decoration: [`engine_options`] reads it too, and
    /// [`HessianInertia::Indefinite`] turns off the Schur updates whose SMW
    /// path does not re-check inertia. An external driver assembling the solve
    /// out of these pieces must therefore set it here *and* pass the same
    /// value to `engine_options` — which is why that function takes it rather
    /// than defaulting (gh #786). See [`solve_qp_active_set_inertia`] for the
    /// whole argument.
    pub fn with_hessian_inertia(mut self, inertia: HessianInertia) -> Self {
        self.hessian_inertia = inertia;
        self
    }

    /// Borrow the translated data as the engine's problem type.
    ///
    /// Cheap — no copying — so a caller re-borrows per solve rather than
    /// holding one of these across calls and fighting the lifetime.
    pub fn problem(&self) -> ActiveSetProblem<'_> {
        ActiveSetProblem {
            n: self.n,
            m: self.m,
            h: &self.h,
            g: &self.g,
            a: &self.a,
            bl: &self.bl,
            bu: &self.bu,
            xl: &self.xl,
            xu: &self.xu,
            // The caller's claim, carried through rather than asserted here.
            // It was a hard-coded `Psd` on the reasoning that "the convex path
            // only accepts problems the class detector has already ruled
            // convex" — true until `solve_qp_active_set_inertia` gave a
            // nonconvex QP a way in (gh #786), and a false PSD claim is exactly
            // what makes the elastic reformulation solve a differently-shaped
            // problem than the one it was handed.
            hessian_inertia: self.hessian_inertia,
        }
    }

    /// Variables in the translated problem.
    pub fn n(&self) -> usize {
        self.n
    }

    /// Rows in the translated problem — `m_eq + m_ineq` of the convex form,
    /// stacked in that order.
    pub fn m(&self) -> usize {
        self.m
    }

    /// The working set a simplex basis `vertex` induces on this problem: every
    /// nonbasic structural on its bound, every inequality whose logical is
    /// nonbasic at its bound, and every equality row (`m_eq` of them, first)
    /// active.
    ///
    /// It comes from the **basis**, not from tolerance-snapping the point:
    /// exactly `n` nonbasic variables, each on a bound, linearly independent
    /// because the basis matrix is nonsingular. [`solve_qp_active_set`] seeds
    /// the engine with it at the simplex's point; [`crate::crossover`] pins it
    /// for a primal of its own.
    pub(crate) fn basis_working_set(
        &self,
        vertex: &crate::simplex::FeasibleVertex,
        m_eq: usize,
    ) -> WorkingSet {
        use crate::simplex::AtBound;
        let mut working = WorkingSet::cold(self.n, self.m);
        for (i, st) in working.bounds.iter_mut().enumerate() {
            // A variable fixed by equal bounds is `Fixed` regardless of which
            // side the basis parked it on.
            let (l, u) = (self.xl[i], self.xu[i]);
            let fixed = l > NLP_LOWER_BOUND_INF && u < NLP_UPPER_BOUND_INF && l == u;
            *st = match (fixed, vertex.struct_at[i]) {
                (true, _) => BoundStatus::Fixed,
                (false, AtBound::Lower) => BoundStatus::AtLower,
                (false, AtBound::Upper) => BoundStatus::AtUpper,
                (false, AtBound::Free) => BoundStatus::Inactive,
            };
        }
        // Row order matches: [`Self::from_convex`] stacks `[A_eq ; G]` in the
        // same order the simplex builds its rows, so index `i` is the same row.
        for (i, st) in working.constraints.iter_mut().enumerate() {
            // Equality rows are ALWAYS active — they are equations, not
            // one-sided constraints that may or may not bind.
            //
            // Deriving their activity from the basis instead (leaving a row
            // inactive when its logical is basic) is tempting: it makes the
            // active count come out at exactly `n` and so avoids the
            // `KKT inertia mismatch: expected 105 …, got 102` that `CVXQP3_S`
            // otherwise hits. But the premise is false. An equality's logical
            // is boxed to `[0, 0]`; a *basic* one is simply a degenerate basic
            // variable sitting at zero, which says nothing about whether the row
            // is a linear combination of the others. Dropping such a row drops a
            // real constraint — the ratio test skips `bl == bu` rows, so it
            // never comes back — and the engine is then free to move in a
            // direction that violates it. On NETLIB `afiro` that produced a
            // phantom `Unbounded` verdict on an LP with a finite optimum of
            // −464.75 (issue #133's regression test caught it).
            //
            // More active rows than variables *is* legitimate at a degenerate
            // vertex; the dependence among them is a rank problem, and
            // `schur_reset_rank_repaired` in `pounce-qp` is what resolves it —
            // by pruning to a maximal independent subset with the algebra to
            // justify each drop, rather than guessing from basis status here.
            *st = if i < m_eq {
                ConsStatus::Equality
            } else {
                match vertex.row_at[i] {
                    // Slack `s = h − Gx` nonbasic at its lower bound 0 means
                    // `Gx = h`: the row sits at its upper bound `bu = h`.
                    AtBound::Lower | AtBound::Upper => ConsStatus::AtUpper,
                    AtBound::Free => ConsStatus::Inactive,
                }
            };
        }
        working
    }
}

/// The engine settings this driver runs under, before and after the caller's
/// own `sqp_qp_*` overrides.
///
/// Split out of `solve_translated` so the warm parametric path in
/// [`ActiveSetSession`](crate::active_set_session::ActiveSetSession) runs on
/// the *same* configuration as the cold one (gh #769) — a session whose warm
/// and cold legs disagreed about `max_iter` or the Schur updates would be
/// reporting on two different solvers. Public for the third caller the issue
/// is about: an external driver solving [`ActiveSetQp::problem`] directly gets
/// the iteration budget, the Schur-update choice and the homotopy setting this
/// path was measured under, rather than `ActiveSetOptions::default()`.
///
/// `inertia` is the same claim [`ActiveSetQp::with_hessian_inertia`] carries,
/// and it is a parameter rather than a default because one of the settings
/// below turns on it (gh #786). Pass [`HessianInertia::Psd`] for a convex QP —
/// what every caller meant before there was anything else to say.
pub fn engine_options(
    opts: &QpOptions,
    engine: &ActiveSetOverrides,
    n: usize,
    m: usize,
    inertia: HessianInertia,
) -> ActiveSetOptions {
    let qopts = ActiveSetOptions {
        time_limit: crate::deadline::remaining(),
        max_iter: active_set_iter_budget(opts, n, m),
        // Absorb working-set changes as rank-2 Schur updates against a cached
        // factor instead of assembling and factoring a fresh active-set KKT
        // every iteration. This is the lever the wall-clock problem needs: a
        // cold convex-QP solve here runs thousands of iterations (budget
        // `10·(n+m)`), and a per-iteration refactorization is what turns that
        // into a timeout — `QSCTAP1` goes from a 60s timeout to ~2s.
        //
        // Enabling it required fixing two real defects in that path first
        // (`pounce-qp`: singular-Schur recovery, and iterative refinement in
        // `SchurState::solve`); before those it silently lost ~1e-6 of
        // accuracy and aborted outright on singular Schur blocks. See
        // `pounce-qp/tests/schur_vs_refactor.rs`.
        // Off for an indefinite Hessian: `SchurState::apply_change`'s rank-2
        // SMW update does not re-check inertia, so a DROP can enlarge the
        // active-set null space and expose negative curvature the cached
        // factor does not regularize until the next reset. `pounce_qp::solver`
        // documents that gap as latent for indefinite inputs; it was latent
        // because nothing fed this driver one (gh #786). The refactor path
        // runs `factorize_with_inertia_control` every iteration and has no
        // such window.
        use_schur_updates: inertia != HessianInertia::Indefinite,
        // Trace the §4.2 parametric homotopy rather than the conventional
        // phase-1/phase-2 scheme. Measured on the full Maros-Mészáros set at a
        // 120 s cap, same binary: 71/138 correct against 58/138 for the
        // conventional path, with zero solved-but-wrong in both.
        //
        // The trade is not uniform — 20 problems gained, 7 lost, and six of the
        // losses are large instances that previously solved and now hit the
        // cap (AUG2D, AUG2DC, CONT-050, CONT-100, DTOC3, STADAT3): the homotopy
        // is slower there, not wrong. `sqp_qp_use_homotopy=no` restores the old
        // behaviour for such a workload.
        //
        // Set here rather than in `QpOptions::default()` on purpose: that
        // default is read by every `pounce-qp` consumer including the SQP outer
        // loop's inner subproblems, which this benchmark does not cover.
        use_homotopy: true,
        ..ActiveSetOptions::default()
    };
    // Applied last: the two settings this driver picks for itself (the
    // size-scaled `max_iter` and `use_schur_updates`) are defaults, not
    // mandates, so an explicit user request overrides them.
    let mut qopts = qopts;
    engine.apply(&mut qopts);
    qopts
}

/// Translate to `pounce-qp` form, solve, and verify — one attempt, no scaling
/// decisions. `opts.equilibrate` is ignored here; the caller owns that choice.
fn solve_translated<F>(
    prob: &QpProblem,
    opts: &QpOptions,
    engine: &ActiveSetOverrides,
    inertia: HessianInertia,
    make_backend: &mut F,
    probe: FeasibilityProbe,
) -> Attempt
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    let n = prob.n;
    let m_eq = prob.m_eq();
    let m_ineq = prob.m_ineq();
    let m = m_eq + m_ineq;

    let native = ActiveSetQp::from_convex(prob).with_hessian_inertia(inertia);
    let qopts = engine_options(opts, engine, n, m, inertia);

    // Seed from a simplex phase-1 feasible **vertex**, when one is available.
    //
    // `QpSolver::solve` routes a warm start whose primal is feasible directly
    // into phase-2 and never enters l1-elastic mode — which is the point, since
    // that phase-1 does not terminate on the degenerate netlib-derived QPs here
    // (see `simplex::simplex_seed`). Phase-2 from a feasible vertex
    // is the part of this method that works well.
    //
    // The working set must come from the simplex **basis**, not from
    // tolerance-snapping the point. `solve_general` trusts the working set it
    // is handed and steps with a zero-RHS active-set system, so:
    //   * a *cold* working set claims nothing is active, and on these low-rank
    //     `P` instances the reduced Hessian is then singular and the engine
    //     certifies a spurious zero-curvature ray (measured: `QSHARE2B`
    //     `-1.2e10`, `QSCAGR7` `-9.9e14`, both `DivergingIterates`);
    //   * snapping every tight row instead names *more than* `n` binding rows
    //     at a degenerate vertex, and no H-block shift repairs a rank-deficient
    //     constraint block (the failure `crossover` documents on the GEN family).
    // The basis avoids both: exactly `n` nonbasic variables, each on a bound,
    // linearly independent because the basis matrix is nonsingular.
    // Skipped entirely when the homotopy is on: the seed exists *because* the
    // parametric homotopy was missing, and the homotopy is itself the cold-start
    // mechanism (it starts from the box relaxation and is feasible along the
    // whole path). Computing one anyway would both pay for a phase-1 solve that
    // is no longer needed and suppress the homotopy, whose hook in
    // `QpSolver::solve` only fires on a genuinely cold call.
    //
    // A phase-1 that stops infeasible is not a missing seed but an answer
    // (gh#1031): its multipliers are a Farkas candidate, and once
    // [`certifies_primal_infeasible`] has checked them against `prob` the solve
    // is over. Falling through to a cold engine instead is what this used to
    // do, and the engine's l1-elastic phase-1 never proves infeasibility on
    // these problems — fac2 node LPs ran to `iteration_limit` after 2,422 and
    // 4,280 iterations, or to the time limit, where the IPM needs 21. A
    // candidate that fails the check is dropped and the solve proceeds as
    // before, so nothing that used to solve can change.
    let vertex = if qopts.use_homotopy {
        None
    } else {
        match crate::simplex::simplex_seed(prob) {
            crate::simplex::SeedOutcome::Vertex(v) => Some(v),
            crate::simplex::SeedOutcome::Infeasible { y, z } => {
                let certified = certifies_primal_infeasible(prob, &y, &z, opts);
                debug_trace(|| {
                    format!("simplex phase-1 stopped infeasible; certified={certified}")
                });
                if certified {
                    let mut sol = empty_solution(n, m_eq, m_ineq, QpStatus::PrimalInfeasible);
                    sol.y = y;
                    sol.z = z;
                    return Attempt::opaque(sol);
                }
                None
            }
            crate::simplex::SeedOutcome::NoSeed => None,
        }
    };
    // An LP whose simplex phase 2 finished is solved: return the vertex and
    // its basis duals once they pass the same status verification as an
    // active-set answer (gh#1061). Certifying it with the active-set engine
    // instead is what failed: on Mészáros `aircraft` (n = 7 517, 3 754
    // equalities) the engine, started on the optimal vertex, wandered to its
    // iteration cap 35.5 infeasible. A vertex that does not verify is still a
    // feasible seed, and the active-set solve below takes it from there.
    let vertex = match vertex {
        Some(mut v) => match v.lp_optimum.take() {
            Some(opt) => {
                let mut candidate = QpSolution {
                    status: QpStatus::Optimal,
                    x: opt.x,
                    y: opt.y,
                    z: opt.z,
                    z_lb: opt.z_lb,
                    z_ub: opt.z_ub,
                    obj: opt.obj,
                    iters: opt.stats.pivots_phase1 + opt.stats.pivots_phase2,
                    iterates: Vec::new(),
                };
                candidate.status = verify_status(
                    ActiveSetStatus::Optimal,
                    None,
                    SecondOrderVerdict::NotChecked,
                    &candidate,
                    prob,
                    opts,
                );
                debug_trace(|| {
                    format!(
                        "LP simplex optimum -> {:?} kkt_err={:.3e}",
                        candidate.status,
                        candidate.kkt_residuals(prob).kkt_error()
                    )
                });
                // The pivots are this route's iterations, and the budget the
                // user set for them (`max_iter`, `sqp_qp_max_iter`) is the one
                // the engine would have spent: a phase 2 that needed more than
                // that reports the limit, as the engine does when it runs out,
                // rather than ignoring the cap.
                if candidate.status == QpStatus::Optimal
                    && candidate.iters > qopts.max_iter as usize
                {
                    candidate.status = QpStatus::IterationLimit;
                }
                if matches!(
                    candidate.status,
                    QpStatus::Optimal | QpStatus::IterationLimit
                ) {
                    return Attempt::opaque(candidate);
                }
                Some(v)
            }
            None => Some(v),
        },
        None => None,
    };
    let seed = vertex.map(|v| QpWarmStart {
        working: native.basis_working_set(&v, m_eq),
        x: v.x,
        lambda_g: vec![0.0; m],
        lambda_x: vec![0.0; n],
    });

    debug_trace(|| {
        format!(
            "n={n} m_eq={m_eq} m_ineq={m_ineq} seed={} budget={}",
            if seed.is_some() {
                "SIMPLEX-VERTEX"
            } else {
                "NONE (cold)"
            },
            qopts.max_iter,
        )
    });
    #[cfg(test)]
    std::thread::sleep(tests::AFTER_SEED_DELAY.with(std::cell::Cell::get));
    // The budget the active-set solve gets is what is left *now*, not what
    // was left before the simplex seed: `pounce-qp` starts its own clock at
    // `now + time_limit` when the solve begins, so the snapshot taken in
    // `engine_options` handed it the whole budget again after the seed had
    // spent its share. Measured on NETLIB `gen` (seed 83% of the run):
    // `max_wall_time = 30` stopped at 61 s, `= 300` at 496 s, and `gen4` at
    // 602 s against 300 (gh#1061).
    let qopts = ActiveSetOptions {
        time_limit: crate::deadline::remaining(),
        ..qopts
    };
    let mut solver = ParametricActiveSetSolver::new(make_backend());
    let qsol = match solver.solve(&native.problem(), seed.as_ref(), &qopts) {
        Ok(q) => q,
        // A hard `QpError` (singular factor, dimension mismatch) is a
        // numerical failure, not an infeasibility claim — never assert
        // infeasibility without a certificate.
        //
        // The error text is only surfaced under the debug env var, but it is
        // the *only* record of why the solve died: this arm discards the
        // engine's message and returns a zero-filled solution, so a caller
        // otherwise sees `NumericalFailure` with no cause. Two distinct causes
        // hide here on Maros-Mészáros — `KKT matrix is singular (LICQ
        // violation …)`, the documented rank-detection limitation, and
        // `KKT inertia mismatch`, which was a rank-deficient seed working set.
        Err(e) => {
            debug_trace(|| format!("solver.solve HARD ERROR: {e}"));
            return Attempt::opaque(empty_solution(n, m_eq, m_ineq, QpStatus::NumericalFailure));
        }
    };

    let mut sol = back_translate(prob, &qsol);
    sol.status = verify_status(
        qsol.status,
        qsol.unbounded_ray.as_deref(),
        qsol.stats.second_order,
        &sol,
        prob,
        opts,
    );
    // `verify_status` already tried the iterate's direction as it stands; a
    // failed attempt may also spend a factorization projecting it, and the
    // engine's ray, onto `null(P)` (gh#1034 — see [`recession_rescue`]).
    if matches!(
        sol.status,
        QpStatus::NumericalFailure | QpStatus::IterationLimit
    ) && qsol.stats.second_order != SecondOrderVerdict::NegativeCurvature
        && let Some(d) = recession_rescue(prob, &sol.x, qsol.unbounded_ray.as_deref(), make_backend)
    {
        debug_trace(|| {
            format!(
                "{:?} -> DualInfeasible by projected ray (gh#1034)",
                sol.status
            )
        });
        sol.status = QpStatus::DualInfeasible;
        sol.x = d;
    } else if sol.status == QpStatus::DualInfeasible && !recession_ray_certifies(prob, &sol.x) {
        // gh#1318: `verify_status` certified the engine's ray, but `x` is still
        // the point the engine stopped at — `(1, 0)` on `min −x1 − x2`,
        // `x1 − x2 ≤ 1`, which leaves the row. A `DualInfeasible` solution
        // carries its recession direction in `x` (every reader of the ray
        // takes it from there), so the ray that earned the verdict goes there.
        if let Some(d) = qsol
            .unbounded_ray
            .as_deref()
            .filter(|d| d.len() == n && recession_ray_certifies(prob, d))
        {
            sol.x = d.to_vec();
        }
    }
    // Two second-order guards, and they cover different classes (gh #848).
    //
    // The engine's own certification is upstream of here and is the one that
    // can *improve* the answer: it works on `null(A_W)` for the working set it
    // stopped at, and where it finds a witness it escapes along it and returns
    // the better point rather than a verdict about the worse one. Its finding
    // arrives through `qsol.stats.second_order`, which `verify_status` cannot
    // re-derive -- the point it is handed is first-order clean by construction.
    //
    // What that check cannot see is negative curvature hidden behind a
    // degenerate active bound: a bound whose multiplier is exactly zero stays
    // in the working set, and the null space searched is then too small
    // (`pounce-qp`'s `negcurv` module carries the worked example). This screen
    // is not restricted to that null space -- it searches the free set and then
    // unrestrictedly -- so that class is exactly what it reaches.
    //
    // It is safe to stack because it never demotes on a *direction*: it walks
    // the direction and evaluates, and demotes only having exhibited a strictly
    // better feasible point. A `Certified` verdict it disagrees with is one
    // where it holds the counterexample.
    if inertia == HessianInertia::Indefinite && sol.status == QpStatus::Optimal {
        if let Some(demoted) = refute_indefinite_optimum(prob, &sol, opts) {
            debug_trace(|| format!("indefinite optimum refuted by exhibition -> {demoted:?}"));
            sol.status = demoted;
        }
    }
    // The engine says infeasible and its own multipliers could not prove it.
    // Before demoting that to "the solver broke", spend one more solve on the
    // objective-free twin, whose multipliers *can* — see [`feasibility_probe`].
    if qsol.status == ActiveSetStatus::Infeasible
        && sol.status == QpStatus::NumericalFailure
        && probe == FeasibilityProbe::Allowed
        && let Some((y, z)) = feasibility_probe(prob, opts, engine, make_backend, &mut sol.iters)
    {
        // Carry the *certifying* multipliers out, replacing the
        // objective-carrying ones that proved nothing. This keeps the invariant
        // every consumer of a `PrimalInfeasible` here relies on — the returned
        // `(y, z)` verify the status attached to them — which is what lets
        // `reverify_after_unscale` re-earn the verdict against the original
        // problem after an equilibrated retry. Without it that re-check tested
        // the wrong vectors and threw away a proof the driver had just made.
        // The bound duals are dropped rather than left mismatched: the
        // certificate is a statement about `(y, z)` and the box, and stale
        // `z_lb`/`z_ub` from a different multiplier set say nothing about it.
        sol.y = y;
        sol.z = z;
        sol.z_lb = vec![0.0; n];
        sol.z_ub = vec![0.0; n];
        sol.status = QpStatus::PrimalInfeasible;
    }
    // Every `DualInfeasible` this attempt reports carries its ray in `x`, and
    // the ray has to survive cleaning: a direction that only fits inside the
    // certificate's slack is not a ray (see [`ray_survives_cleaning`]).
    if sol.status == QpStatus::DualInfeasible
        && unclean_ray_verdict(prob, &sol.x, qsol.unbounded_ray.as_deref(), make_backend)
    {
        sol.status = withdrawn_verdict_status();
        debug_trace(|| {
            format!(
                "DualInfeasible ray does not survive cleaning -> {:?}",
                sol.status
            )
        });
    }
    debug_trace(|| {
        format!(
            "engine={:?} -> reported={:?} kkt_err={:.3e} [{:?}] p1={} obj={:.6e} engine_iters={}",
            qsol.status,
            sol.status,
            sol.kkt_residuals(prob).kkt_error(),
            sol.kkt_residuals(prob),
            qsol.stats.used_phase1,
            sol.obj,
            // This attempt's own engine count, before any feasibility probe
            // is added to it: summed over every `[as]` line it is the work
            // the driver did (gh#1042's accounting test reads it).
            qsol.stats.n_working_set_changes,
        )
    });
    Attempt {
        sol,
        native: Some(NativeSolve {
            qp: native,
            sol: qsol,
        }),
    }
}

/// Read a `pounce-qp` solution back into convex coordinates — the **dual sign
/// transform** included.
///
/// Split out of `solve_translated` so the warm parametric path reads its
/// answer with the identical code (gh #769), and public for the same reason
/// the forward translation is: the sign transform is the part of this
/// translation that is easy to get subtly wrong and impossible to see
/// afterwards, since a flipped multiplier still looks like a multiplier. An
/// external caller that can build [`ActiveSetQp`] but not read its answer back
/// has to restate exactly that (raised in review of gh #769 by @GermanHeim).
///
/// The returned status is a placeholder — [`verify_status`] decides the
/// verdict, and no caller of this function may skip it, with one exception:
/// LP crossover, whose never-regress gate (`crossover::never_regresses`)
/// accepts the translated point only when it is finite and its KKT error
/// against the original problem is no worse than the interior iterate's.
/// [`back_translate_verified`] is the composition that cannot be
/// half-applied, and is what most callers want.
///
/// The engine's own `obj` is deliberately **not** carried over: the objective
/// is recomputed here in convex coordinates (`½xᵀPx + cᵀx`) so the two forms
/// cannot silently drift apart.
pub fn back_translate(prob: &QpProblem, qsol: &pounce_qp::QpSolution) -> QpSolution {
    let n = prob.n;
    let m_eq = prob.m_eq();
    let m_ineq = prob.m_ineq();

    // ---- Back-translate (sign transform — see crate::crossover docs) ----
    let mut y = vec![0.0; m_eq];
    if qsol.lambda_g.len() >= m_eq {
        y.copy_from_slice(&qsol.lambda_g[..m_eq]);
    }
    let mut z = vec![0.0; m_ineq];
    for i in 0..m_ineq {
        if let Some(&l) = qsol.lambda_g.get(m_eq + i) {
            z[i] = l.max(0.0);
        }
    }
    let mut z_lb = vec![0.0; n];
    let mut z_ub = vec![0.0; n];
    for i in 0..n {
        if let Some(&l) = qsol.lambda_x.get(i) {
            // One of the wrong sign stays in the stationarity residual where it
            // has no bound to belong to: on an infinite one it hid a gradient
            // of `1e-9` along which the problem was unbounded.
            z_lb[i] = if prob.lb_of(i) > -BOUND_INF {
                l.max(0.0)
            } else {
                0.0
            };
            z_ub[i] = if prob.ub_of(i) < BOUND_INF {
                (-l).max(0.0)
            } else {
                0.0
            };
        }
    }

    // Objective recomputed in convex coordinates (½xᵀPx + cᵀx) rather than
    // taken from the engine, so the two forms cannot silently drift apart.
    let mut px = vec![0.0; n];
    prob.p_mul(&qsol.x, &mut px);
    let obj = (0..n).map(|i| (0.5 * px[i] + prob.c[i]) * qsol.x[i]).sum();

    QpSolution {
        // Provisional — `verify_status` decides the final verdict.
        status: QpStatus::Optimal,
        x: qsol.x.clone(),
        y,
        z,
        z_lb,
        z_ub,
        obj,
        // The active-set engine counts active-set changes rather than
        // interior-point iterations; that is its analogue of "iterations"
        // and the quantity a user tuning `max_iter` is actually spending.
        iters: qsol.stats.n_working_set_changes as usize,
        iterates: Vec::new(),
    }
}

/// Read a `pounce-qp` solution back into convex coordinates **and decide the
/// verdict** — [`back_translate`] followed by [`verify_status`], plus the two
/// gates every driver here applies afterwards.
///
/// This is the whole of what a caller outside this crate needs after solving
/// [`ActiveSetQp::problem`] itself, and the reason it exists as one call is
/// that the ordering is not optional. `back_translate` returns a *provisional*
/// `Optimal`; a caller who stops there has propagated the engine's claim
/// unchecked, which is the failure `verify_status` documents at length
/// (`QSC205` returns `Optimal` at the wrong objective, `DUALC1` certifies a
/// feasible QP infeasible). Two composed calls with a rule about their order
/// is an API that reads as complete when it is half-applied — so the composition
/// is the supported entry point and the pieces are exported for callers doing
/// something in between.
///
/// The two gates after verification are the driver's, not the engine's:
/// non-finite fields are replaced by an honest failure rather than shipped as
/// numbers, and a deadline crossing observed after the solve returned relabels
/// a give-up status (never a verdict).
///
/// What this does **not** include is the cold driver's second rung on a
/// rejected infeasibility claim — the objective-free `feasibility_probe`, which
/// needs a backend and another solve. A caller wanting that behaviour wants
/// [`solve_qp_active_set`] or [`ActiveSetSession`], which run it.
///
/// [`ActiveSetSession`]: crate::active_set_session::ActiveSetSession
pub fn back_translate_verified(
    prob: &QpProblem,
    qsol: &pounce_qp::QpSolution,
    opts: &QpOptions,
) -> QpSolution {
    back_translate_verified_inertia(prob, qsol, opts, HessianInertia::Psd)
}

/// [`back_translate_verified`] for a caller that knows what it claimed about
/// `P` — and the only form that applies the indefinite-optimum screen.
///
/// The screen ([`refute_indefinite_optimum`]) is the third guard in the gh #848
/// stack and it runs only under [`HessianInertia::Indefinite`], which is a fact
/// about the *caller's claim*, not about the solution: nothing in a
/// `pounce_qp::QpSolution` records it, so `back_translate_verified` — which has
/// only the solution — could not apply it and silently did not (gh #871). An
/// external caller that built [`ActiveSetQp`] itself, claimed `Indefinite`, and
/// read the answer back through the supported entry point therefore got the two
/// first-order guards and not the second-order one, which is the guard the
/// nonconvex claim is *about*.
///
/// `back_translate_verified` keeps its signature and its behaviour — a `Psd`
/// claim, under which the screen never runs. That is not merely
/// backwards-compatibility: the screen costs a power iteration per candidate,
/// and on the convex path it can only ever return `None`, so making it
/// unconditional would buy nothing and be paid for on every session solve.
pub fn back_translate_verified_inertia(
    prob: &QpProblem,
    qsol: &pounce_qp::QpSolution,
    opts: &QpOptions,
    inertia: HessianInertia,
) -> QpSolution {
    let mut sol = back_translate(prob, qsol);
    sol.status = verify_status(
        qsol.status,
        qsol.unbounded_ray.as_deref(),
        qsol.stats.second_order,
        &sol,
        prob,
        opts,
    );
    if inertia == HessianInertia::Indefinite
        && sol.status == QpStatus::Optimal
        && let Some(demoted) = refute_indefinite_optimum(prob, &sol, opts)
    {
        debug_trace(|| format!("indefinite optimum refuted by exhibition -> {demoted:?}"));
        sol.status = demoted;
    }
    let sol = finite_or_failed(prob, sol);
    if crate::deadline::expired() {
        crate::ipm::mark_timed_out(sol)
    } else {
        sol
    }
}

/// Re-solve the **objective-free twin** of `prob` — same `A, b, G, h` and the
/// same box, but `P = 0` and `c = 0` — and return *its* multipliers `(y, z)`
/// when they prove the constraint system has no solution.
///
/// # Why a second solve is the right answer here
///
/// [`certifies_primal_infeasible`] fails on an unbounded variable for a
/// structural reason, not a tolerance one: the elastic phase-1 multipliers carry
/// a residual `Aᵀy + Gᵀz = −(Px + c)` left behind by the original objective, and
/// with no finite bound on that variable there is nothing to bound its
/// contribution with. Deleting the objective deletes the residual at the source:
/// the twin's phase-1 minimizes violation *alone*, so its stationarity is
/// `Aᵀy + Gᵀz = 0` to machine precision — a textbook Farkas pair. Measured on
/// the gh #415 LP with its bounds removed: `q = (0, 0)` exactly against
/// `q = (−1, −1)` from the objective-carrying solve.
///
/// The twin has the *same feasible set* as `prob`, so a certificate for it is a
/// certificate for `prob` — which is why the check below is run against `prob`
/// itself and needs no translation back.
///
/// This costs a whole extra solve, so it is deliberately last: only after the
/// engine has already claimed infeasibility *and* the free check on its own
/// multipliers came up empty. A feasible problem reaches it only via a false
/// `Infeasible` claim (the `DUALC1` hazard), and then the twin solve finds the
/// feasible set is non-empty and certifies nothing — the claim stays demoted.
///
/// The twin solve's iterations are added to `iters`, the attempt's count,
/// whether or not it certifies (gh#1042).
fn feasibility_probe<F>(
    prob: &QpProblem,
    opts: &QpOptions,
    engine: &ActiveSetOverrides,
    make_backend: &mut F,
    iters: &mut usize,
) -> Option<(Vec<f64>, Vec<f64>)>
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    let twin = QpProblem {
        p_lower: Vec::new(),
        c: vec![0.0; prob.n],
        ..prob.clone()
    };
    // The twin drops `P` entirely, so its Hessian is the empty (trivially
    // PSD) one whatever the caller claimed about the original's — `Psd` here
    // is a fact about the problem being solved, not a claim carried over.
    let sol = solve_translated(
        &twin,
        opts,
        engine,
        HessianInertia::Psd,
        make_backend,
        FeasibilityProbe::Forbidden,
    )
    .sol;
    *iters += sol.iters;
    certifies_primal_infeasible(prob, &sol.y, &sol.z, opts).then_some((sol.y, sol.z))
}

/// Emit a diagnostic line when `POUNCE_AS_DEBUG` is set in the environment.
///
/// This path makes three decisions that are invisible in the reported status —
/// whether a simplex seed was obtained, what iteration budget was chosen, and
/// what the engine's own verdict was before verification either accepted or
/// demoted it. Reconstructing those from the outside is guesswork, and the
/// guesses were wrong twice while this driver was being built. The closure
/// defers formatting so an unset var costs one `env::var` and no allocation.
fn debug_trace(msg: impl FnOnce() -> String) {
    if std::env::var("POUNCE_AS_DEBUG").is_ok() {
        eprintln!("[as] {}", msg());
    }
}

/// Re-earn a status against the original problem after unscaling.
///
/// A success carried out of the scaled solve is only evidence about the scaled
/// QP. Rather than trust it, re-measure: keep a clean verdict only if the
/// unscaled point still earns it, and let a solve that lands in the acceptable
/// band say so. Non-success statuses pass through — they made no claim to
/// re-check.
///
/// A `PrimalInfeasible` carried out of the scaled solve is a claim too, and one
/// with the same problem: equilibration is a diagonal congruence, so it
/// preserves *whether* the QP is infeasible but not the certificate's numbers,
/// which `unscale_solution` has moved. So the Farkas certificate is re-derived
/// here against the original data rather than inherited on the strength of the
/// scaled problem's arithmetic.
fn reverify_after_unscale<F>(
    scaled_status: QpStatus,
    sol: &mut QpSolution,
    prob: &QpProblem,
    opts: &QpOptions,
    make_backend: &mut F,
) -> QpStatus
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    if scaled_status == QpStatus::PrimalInfeasible {
        return if certifies_primal_infeasible(prob, &sol.y, &sol.z, opts) {
            QpStatus::PrimalInfeasible
        } else {
            QpStatus::NumericalFailure
        };
    }
    // The scaled solve's ray is gone by now, but the iterate it ran off along is
    // not: `unscale_solution` maps `x` back, and a runaway's direction is a
    // candidate ray of the original problem. Re-earn the verdict from it, or
    // say honestly that it did not stand up (gh#1034).
    if scaled_status == QpStatus::DualInfeasible {
        // gh#1318: the direction that re-earned the verdict (possibly the
        // `null(P)` projection) is the one reported in `x`.
        return match recession_rescue(prob, &sol.x, None, make_backend) {
            Some(d) => {
                sol.x = d;
                QpStatus::DualInfeasible
            }
            None => QpStatus::NumericalFailure,
        };
    }
    if !matches!(
        scaled_status,
        QpStatus::Optimal | QpStatus::OptimalInaccurate
    ) {
        if matches!(
            scaled_status,
            QpStatus::NumericalFailure | QpStatus::IterationLimit
        ) && let Some(d) = recession_rescue(prob, &sol.x, None, make_backend)
        {
            sol.x = d;
            return QpStatus::DualInfeasible;
        }
        return scaled_status;
    }
    let status = solved_band(
        adjudicated_kkt_error(prob, sol, opts.tol, opts.obj_constant),
        opts.tol,
    )
    .unwrap_or(QpStatus::NumericalFailure);
    if runaway_overrides(status, &sol.x, prob) {
        return QpStatus::DualInfeasible;
    }
    status
}

/// Band a KKT error into the reported success statuses: within `tol` is a clean
/// [`QpStatus::Optimal`], within [`reduced_accuracy_band`] the "solved to
/// acceptable level" tier, anything worse (or non-finite) is not a solve and the
/// caller decides which failure status to report.
fn solved_band(err: f64, tol: f64) -> Option<QpStatus> {
    if !err.is_finite() {
        None
    } else if err <= tol {
        Some(QpStatus::Optimal)
    } else if err <= reduced_accuracy_band(tol) {
        Some(QpStatus::OptimalInaccurate)
    } else {
        None
    }
}

/// The natural scale of `prob` at the point `sol` — the largest of the term
/// magnitudes that compose the three KKT residuals, and hence the size the
/// finite-precision floor on an *absolute* residual is proportional to.
///
/// The matrix-vector terms are measured as `|P||x|`, `|A|ᵀ|y|`, `|G|ᵀ|z|` —
/// the standard error bound on the product — and **not** as `‖Px‖`, `‖Aᵀy‖`,
/// `‖Gᵀz‖`. The distinction is the whole point of this function. What the
/// floor is proportional to is the size of the terms that were *summed*, not
/// the size of what survived the summation, and the two part company exactly
/// when the sum cancels. On gh#958's QP — `P = L Lᵀ` of rank 2 with
/// `‖P‖ ≈ 2.4e8`, whose optimum sits near `null(P)` — `‖Px‖` reads `23.3`
/// while `|P||x|` reads `7.6e8`, eight orders apart, so the products' norm
/// shut the relative arm on a solve whose stationarity residual (`2.0e-8`) was
/// *below* its own cancellation floor (`|P||x|·ε ≈ 1.7e-7`). The engine then
/// reported `OptimalInaccurate` for a point accurate to every digit double
/// precision has — the same mislabelling gh#641 fixed one level up, reached
/// through a rank-deficient `P` instead of a large one.
///
/// A rank-deficient `P` is not a corner case here: it is what a QP with a
/// non-unique optimum looks like (gh#948), and `‖Px‖` is small on every one
/// of them whose solution lies along a flat direction.
///
/// `‖Px‖ ≤ ‖|P||x|‖` always, so this only ever *widens* the set of problems on
/// which [`adjudicated_kkt_error`] consults its relative arm — and that arm is
/// an `err.min(..)`, which can only lower the error. So the direction of this
/// change is bounded: a solve that used to be reported as solved cannot start
/// failing because of it. What it can do is let a badly wrong point through
/// the relative test on a problem that previously never reached it, which is
/// gh#414's failure mode — the reason the relative parts are measured in the
/// **equilibrated** metric rather than by global ∞-norms, and the reason
/// `issue414_cost_normalized_false_optimal.rs` and `illconditioned_huge_scale.rs`
/// are the tests to run beside this one.
fn natural_scale(prob: &QpProblem, sol: &QpSolution) -> f64 {
    // `|P| |x|`: accumulate over the stored lower triangle, mirroring the
    // implicit upper half exactly as `p_mul_add` does, with absolute values.
    let mut px = vec![0.0; prob.n];
    for t in &prob.p_lower {
        px[t.row] += t.val.abs() * sol.x[t.col].abs();
        if t.row != t.col {
            px[t.col] += t.val.abs() * sol.x[t.row].abs();
        }
    }
    // `|A|ᵀ |y|` and `|G|ᵀ |z|`.
    let mut aty = vec![0.0; prob.n];
    for t in &prob.a {
        aty[t.col] += t.val.abs() * sol.y[t.row].abs();
    }
    let mut gtz = vec![0.0; prob.n];
    for t in &prob.g {
        gtz[t.col] += t.val.abs() * sol.z[t.row].abs();
    }
    inf_norm(&px)
        .max(inf_norm(&prob.c))
        .max(inf_norm(&aty))
        .max(inf_norm(&gtz))
        .max(inf_norm(&sol.z_lb))
        .max(inf_norm(&sol.z_ub))
        .max(inf_norm(&prob.b))
        .max(inf_norm(&prob.h))
        .max(sol.obj.abs())
}

/// Largest `ε·`[`multiplier_gradient_ratio`] at which a point's stationarity
/// residual can still certify it: at least two decimal digits of the gradient
/// above the rounding floor of the multiplier terms (see
/// [`adjudicated_kkt_error`], gh#1347).
const GRADIENT_RESOLUTION: f64 = 1e-2;

/// How far the multiplier terms of `sol` outweigh the gradient they balance,
/// in the Ruiz-equilibrated metric:
/// `‖ |Â|ᵀ|ŷ| + |Ĝ|ᵀ|ẑ| + ẑ_lb + ẑ_ub ‖∞ / max(‖ |ĉ| + |P̂||x̂| ‖∞, 1)`.
///
/// Both sides are column sums of absolute terms, so the ratio reads the
/// magnitudes that are *summed* in the stationarity row, not what survives
/// the sum: that is what the residual's rounding floor is proportional to.
/// Equilibrated, because a row scale moves a multiplier without moving the
/// conditioning (`1e-12·x ≤ 1` has `y = 1e12·c` and is perfectly well
/// posed), and the cost scale `σ` cancels in the quotient. The `1` floors the
/// gradient in the metric where the data's entries are `O(1)`: with no
/// objective (`ĉ = 0`, `P̂ = 0`) any multipliers in `null(Âᵀ)` are valid, and
/// they are refused only at `1/ε`-size, where they carry nothing.
fn multiplier_gradient_ratio(prob: &QpProblem, sol: &QpSolution) -> f64 {
    let (scaled, scaling) = crate::equilibrate::equilibrate(prob);
    let ssol = scaling.scale_solution(sol);
    let n = scaled.n;
    let mut grad: Vec<f64> = scaled.c.iter().map(|c| c.abs()).collect();
    for t in &scaled.p_lower {
        grad[t.row] += t.val.abs() * ssol.x[t.col].abs();
        if t.row != t.col {
            grad[t.col] += t.val.abs() * ssol.x[t.row].abs();
        }
    }
    let mut mult = vec![0.0; n];
    for t in &scaled.a {
        mult[t.col] += t.val.abs() * ssol.y[t.row].abs();
    }
    for t in &scaled.g {
        mult[t.col] += t.val.abs() * ssol.z[t.row].abs();
    }
    for (j, m) in mult.iter_mut().enumerate() {
        *m += ssol.z_lb.get(j).map_or(0.0, |z| z.abs()) + ssol.z_ub.get(j).map_or(0.0, |z| z.abs());
    }
    inf_norm(&mult) / inf_norm(&grad).max(1.0)
}

/// The KKT error the status bands are measured against: the **absolute**
/// residual in the original coordinates, with the *stationarity* and
/// *complementarity* terms relaxed to their scale-relative counterparts where
/// the absolute test is unreachable in double precision (gh #641).
///
/// # The defect
///
/// [`QpResiduals::kkt_error`](crate::qp::QpResiduals::kkt_error) is unnormalized
/// — in particular its complementarity term `max|zᵢsᵢ|` carries the magnitude of
/// the problem data twice over. On a QP that is merely *large* rather than
/// ill-conditioned, `sᵢ = hᵢ − gᵢᵀx` cannot be computed to better than
/// `‖data‖·ε` even at an exactly optimal point, so `zᵢsᵢ` floors at
/// `‖z‖·‖data‖·ε`; stationarity floors at `‖P‖·‖x‖·ε` the same way. For
/// `‖data‖ ≳ 1e9` both sit above the default `tol = 1e-8`. Comparing that floor
/// to `tol` labelled a machine-precision-exact solution `OptimalInaccurate` (or
/// `NumericalFailure` at a tightened `tol`) while the convex IPM — the *less*
/// accurate engine on the same instance — reported a clean `Optimal`. That is
/// the active-set analogue of gh #336, whose fix (#337) made the non-symmetric
/// HSDE driver's post-loop adjudication scale-relative and never reached here.
///
/// # Why primal feasibility stays absolute
///
/// The relaxation is deliberately confined to the two dual-side terms. A primal
/// residual is a violation of the user's own constraints, in the user's own
/// units, and it is what the solve report prints as "Constraint violation" —
/// there is no metric in which reporting `Optimal` beside a visible violation is
/// honest. It also does not have the same finite-precision floor: on the
/// reported instance primal infeasibility is `2.2e−16` while complementarity is
/// `1.1e−7`, five decades of daylight, because `‖G‖` is `O(1)` even when `‖P‖`
/// is `1e9`.
///
/// This is not hypothetical. Relaxing the primal term as well — via the same
/// equilibrated normalizer — regressed the `scaled_feasible_a` CLI fixture from
/// an exact solve to `Optimal` at a constraint violation of `7.8e−3`: a row with
/// huge coefficients makes that violation look like `1e−9` *relative to the
/// row*, and the driver then accepted the unscaled attempt instead of falling
/// through to the equilibrated retry that actually solves it. Keeping the primal
/// term absolute leaves that fixture bit-identical.
///
/// # Why it cannot loosen anything else
///
/// * The `err <= tol` short-circuit means every solve that already passes the
///   tight absolute test is untouched, and pays nothing for this check.
/// * [`relative_stop_permitted`](crate::hsde::relative_stop_permitted) — the
///   same gate, and the same crossover `max_scale·ε > tol`, the HSDE stopping
///   test uses — keeps the relative arm shut for well- and moderately-scaled
///   problems, where a `tol`-accurate answer is reachable and demanding it is
///   right. At the default `tol` the crossover is `‖data‖ ≈ 4.5e7`, matching the
///   reported threshold (`K = 1e8` still certifies absolutely, `K = 1e9` does not).
/// * `err.min(..)` means the relative arm can only lower the error, never raise
///   it, so no solve that used to be reported as solved can start failing.
///
/// The relative terms come from
/// [`equilibrated_kkt_rel_parts`](crate::ipm::equilibrated_kkt_rel_parts): each
/// residual over the magnitude of its own terms, measured in the
/// Ruiz-equilibrated metric. The metric is load-bearing rather than incidental —
/// normalizing by *global* ∞-norms in the original coordinates is blind to a
/// spread in the **variable** scales, and gh #414 is a family of QPs where that
/// blindness certifies a badly wrong point as optimal. Equilibration is the
/// diagonal change of variables that removes the spread, so no column can mask
/// another's violation.
///
/// # A residual blind to the gradient certifies nothing (gh#1347)
///
/// Both arms above read a residual, and a residual can be satisfied by
/// multipliers that never balanced the gradient at all. A working set whose
/// normals are dependent factors with a round-off pivot and returns
/// multipliers of size `‖g‖/ε`; their terms then cancel among themselves to
/// within one ulp, and the gradient, a single ulp below them, is absorbed.
/// gh#1347's LP came back with `y = (2⁵³, 2⁵³)` on `c₂ = −1`: the absolute
/// residual read exactly `0` (it is `−1`), and on its sibling a residual of
/// `12` read `1e-15` against multiplier terms of `4e16`. Both are below the
/// rounding floor of those terms, so no residual test, however tight, can
/// refute them, and both models are unbounded.
///
/// What does tell is the size of the multiplier terms against the gradient
/// they are supposed to balance, measured in the equilibrated metric so that a
/// row or column scale cannot pass for it: [`multiplier_gradient_ratio`]. A
/// working set of condition `κ` gives a ratio of about `κ`, and its
/// multipliers carry about `−log₁₀(κε)` correct digits. The point is not
/// certifiable once fewer than two digits of the gradient stand above the
/// terms' rounding floor, `ratio·ε > 1e-2` ([`GRADIENT_RESOLUTION`]); the error
/// is then reported as non-finite, which every caller reads as "not solved".
/// The two points above sit at `ratio·ε = 9.8` and `4.0`. A legitimately
/// ill-conditioned vertex keeps its verdict up to `κ ≈ 4.5e13`: measured, the
/// largest ratio on an accepted solve was `2.5e4` across the
/// `pounce-convex` and `pounce-qp` suites (1434 verifications) and `3.8e5`
/// (`YAO`) over 129 Maros-Mészáros QPs (106 verifications). The only ratios
/// above the cutoff there were four timed-out iterates whose KKT error was
/// already `1e14` to `1e21` (`QBANDM`, `QBORE3D`, `QGROW15`, `QSHIP12L`).
fn adjudicated_kkt_error(prob: &QpProblem, sol: &QpSolution, tol: f64, obj_constant: f64) -> f64 {
    if multiplier_gradient_ratio(prob, sol) * f64::EPSILON > GRADIENT_RESOLUTION {
        return f64::INFINITY;
    }
    let res = sol.kkt_residuals(prob);
    let err = res.kkt_error();
    if !err.is_finite() || err <= tol {
        return err;
    }
    if !crate::hsde::relative_stop_permitted(natural_scale(prob, sol), tol) {
        return err;
    }
    let rel = crate::ipm::equilibrated_kkt_rel_parts(prob, sol, obj_constant);
    // Primal stays in the user's units (see above) but is read above the
    // rounding floor of evaluating each row, the per-row measure the IPM's
    // verdict applies (`QpSolution::kkt_residuals_above_floor`). A row whose
    // terms reach `6e8` is quantized at `1.2e-7`: gh#1023's LP, solved here to
    // its exact optimum, read `1.19e-7` on such a row and was reported
    // `OptimalInaccurate`, which also sent the driver into two cold retries.
    // The floor is `~1e-13` per unit of row magnitude, so `scaled_feasible_a`'s
    // `7.8e-3` is untouched.
    let primal = sol.kkt_residuals_above_floor(prob).primal_infeasibility;
    err.min(primal.max(rel.dual_infeasibility).max(rel.complementarity))
}

/// Decide the reported status from the engine's verdict **and** the measured
/// KKT residuals of the point it returned.
///
/// The engine's own status is never propagated unchecked, for two reasons the
/// Maros-Mészáros set demonstrates directly:
///
/// * **A claimed `Optimal` can be wrong.** `QSC205` returns `Optimal` with
///   objective `0.0` against a true optimum of `−5.81e−3`. Routed through the
///   SQP outer loop this was caught downstream — the outer loop re-tested the
///   NLP KKT conditions and refused to converge, reporting an iteration limit.
///   Solving directly removes that accidental safety net, so the check has to
///   be made deliberately here. A *silently wrong* answer is the one failure
///   mode worse than not solving: the baseline active-set column had zero
///   solved-but-wrong across all 138 problems, and that property must survive
///   this refactor.
/// * **A claimed `Infeasible` can be wrong.** `DUALC1` is feasible with a
///   published optimum of `6155.25`, and the phase-1 elastic mode certifies it
///   infeasible. An infeasibility verdict is a *proof obligation*: the IPM
///   only reports one behind a verified Farkas certificate, and the SQP path
///   deliberately refuses to assert infeasibility it cannot back (#282). So the
///   claim is not propagated on the engine's word — it is re-derived here from
///   the phase-1 multipliers ([`certifies_primal_infeasible`], with
///   [`feasibility_probe`] as a second attempt) and only reported when it holds.
///   A claim that cannot be backed is downgraded to an honest "did not solve".
/// * **A KKT-clean point can still not be a minimum.** The residual this
///   function bands is a *first-order* one, and on an indefinite `P` a saddle
///   point satisfies the first-order conditions exactly — vanishing projected
///   gradient, sign-admissible multipliers, zero complementarity. So the
///   verification above, applied on its own to
///   [`solve_qp_active_set_inertia`]'s inputs, does not merely fail to catch
///   the saddle: it *promotes* it, overriding whatever non-`Optimal` status
///   the engine assigned after refuting it. That is gh #848, and the reason
///   this function needs `second_order` — the engine's finding cannot be
///   re-derived from the returned point, because the returned point is
///   first-order clean by construction.
///
/// The `Optimal` / `OptimalInaccurate` / fail banding mirrors the IPM's
/// post-loop verdict (`hsde.rs`): within `tol` is clean, within
/// [`reduced_accuracy_band`] is the "acceptable level" tier, anything worse is
/// not a solve. What is banded is
/// [`adjudicated_kkt_error`] rather than the raw `kkt_error()` — see there for
/// why an unnormalized residual cannot be compared to an absolute `tol` on a
/// large-data QP (gh #641).
pub fn verify_status(
    engine: ActiveSetStatus,
    ray: Option<&[f64]>,
    second_order: SecondOrderVerdict,
    sol: &QpSolution,
    prob: &QpProblem,
    opts: &QpOptions,
) -> QpStatus {
    let err = adjudicated_kkt_error(prob, sol, opts.tol, opts.obj_constant);
    debug_trace(|| {
        format!(
            "verify engine={engine:?} err={err:.3e} mult/grad={:.3e}",
            multiplier_gradient_ratio(prob, sol)
        )
    });
    // A refuted point is never salvaged by its residual, on any arm.
    //
    // Every promotion in this function runs through `solved_to`, and every one
    // of them reads the *first-order* KKT residual. That residual is exactly
    // what a saddle point of an indefinite `P` satisfies — the engine's own
    // `QpStatus::Optimal` at the saddle was the gh #848 defect, and re-deriving
    // the same conditions here reproduces it rather than catching it. So when
    // the engine hands back a witness direction of negative curvature, the band
    // is closed: `solved_to` returns `None` and each arm falls to its own
    // honest non-verdict (`MaxIter` -> `IterationLimit`, `TimeLimit` ->
    // `TimeLimit`, the rest -> `NumericalFailure`).
    //
    // The `Unbounded` arm's certificate check is deliberately *upstream* of
    // this: a ray that stands up is a proof about the model, and negative
    // curvature along a recession direction is the very thing it proves
    // (`ray_certifies_unbounded`'s `dᵀPd < 0` branch, gh #791). Refusing that
    // one would discard the strongest verdict available.
    let refuted = second_order == SecondOrderVerdict::NegativeCurvature;
    if refuted {
        note_second_order_refusal();
    }
    let solved_to = |e: f64| {
        if refuted {
            None
        } else {
            solved_band(e, opts.tol)
        }
    };

    let status = match engine {
        // Trust, but verify.
        ActiveSetStatus::Optimal => solved_to(err).unwrap_or(QpStatus::NumericalFailure),
        // Unboundedness is a proof obligation too, and the engine's claim does
        // not survive contact with this benchmark: `QSCSD1` (published optimum
        // 8.667, plainly bounded) is reported `Unbounded`. Propagating that
        // unchecked produced "Problem is unbounded (dual infeasible)" on a
        // bounded QP — a *wrong verdict about the user's model*, which is worse
        // than any failure status. So re-derive the certificate here from the
        // returned ray, exactly as the `Infeasible` case is re-derived.
        //
        // Held to the IPM's curvature floor as well as to the ray conditions
        // (gh#1034): the engine's zero-curvature test is `‖Hd‖ ≤ 1e-10·‖H‖`,
        // which a strictly convex `P` with `λ_min = 1e-10·‖P‖` passes, and so
        // does `ray_certifies_unbounded`'s absolute `‖Pd‖` slack. Measured
        // with the engine's test widened to its unshifted solves (an
        // alternative fix for gh#1034, rejected for this), 28 of 228 bounded
        // `P + εI` draws came back `DualInfeasible`; the floor rejects them.
        ActiveSetStatus::Unbounded => match ray {
            Some(d) if recession_ray_certifies(prob, d) => QpStatus::DualInfeasible,
            // No ray, or a ray that does not stand up: fall back on the point.
            _ => solved_to(err).unwrap_or(QpStatus::NumericalFailure),
        },
        // Infeasibility is a proof obligation, so the claim is re-derived from
        // the phase-1 multipliers exactly as the `Unbounded` claim is re-derived
        // from the ray. A certificate that stands up is the *right* verdict about
        // the user's model and must be reported as such (gh #415: without this,
        // a two-row LP whose contradiction is visible by inspection came back as
        // `InternalError` / `solve_result_num=500` — "the solver broke, retry" —
        // where every other engine said `200`, "your model is infeasible").
        // A claim that does not stand up is still downgraded: if the returned
        // point satisfies the KKT conditions anyway, report that; otherwise say
        // honestly that we did not solve it.
        ActiveSetStatus::Infeasible => {
            if certifies_primal_infeasible(prob, &sol.y, &sol.z, opts) {
                QpStatus::PrimalInfeasible
            } else {
                solved_to(err).unwrap_or(QpStatus::NumericalFailure)
            }
        }
        // Budget or breakdown: the point may still be good enough to report at
        // the acceptable tier (the IPM salvages solves this way), but it is
        // never promoted to a clean `Optimal`.
        ActiveSetStatus::MaxIter => solved_to(err).unwrap_or(QpStatus::IterationLimit),
        // The wall clock is a budget like the iteration cap, and is salvaged the
        // same way: `solved_to` re-derives the KKT error against the original
        // problem, so a cancelled solve that had in fact already reached the
        // answer reports it. Discarding the point because of *when* the engine
        // stopped — while keeping the identical point when it stopped for
        // running out of iterations — is the same verdict erasure
        // [`crate::ipm::mark_timed_out`] exists to prevent, one layer down.
        ActiveSetStatus::TimeLimit => solved_to(err).unwrap_or(QpStatus::TimeLimit),
        ActiveSetStatus::NumericalError => solved_to(err).unwrap_or(QpStatus::NumericalFailure),
    };
    if !refuted && runaway_overrides(status, &sol.x, prob) {
        debug_trace(|| format!("{status:?} at a runaway iterate -> DualInfeasible (gh#1034)"));
        return QpStatus::DualInfeasible;
    }
    status
}

/// Does the iterate the engine stopped at prove the problem unbounded, and may
/// that proof replace `status`?
///
/// # Why the iterate, and not the engine's ray (gh#1034)
///
/// On a convex QP whose `P` is *exactly* singular — integer `P = RᵀR` of rank
/// `n − 1` is the adversary's family — the smallest eigenvalue does not come out
/// of a factorization as zero but as round-off, `±1e-15`. The backend takes it
/// as a pivot, the inertia reads correct, no §4.5 shift fires, and the engine's
/// recession-ray certificates, which all key on that shift, stay silent. The
/// engine then runs off along the ray anyway: measured over 129 misreported
/// instances (no rows, equality rows, inequality rows, one-sided bounds, and
/// their mixes), the returned `x` had `‖x‖∞` from 1e8 to 1e31 and pointed
/// along the true recession direction to cosine 1.000 in all but two. What came
/// back was `NumericalFailure`, `IterationLimit` — the latter telling a
/// modelling layer to raise a limit that can never help — and three times
/// `Optimal` at objectives near `−1e15`, a wrong verdict about the model.
///
/// Which engine path ran off, and why, varies; the iterate's direction does
/// not. So the certificate is taken from it here, once, for every path, and it
/// is re-derived against `prob` exactly as an engine ray would be — the
/// witness is only a candidate, and [`recession_ray_certifies`] is the proof.
///
/// # Which statuses it may replace
///
/// Any non-verdict (`NumericalFailure`, `IterationLimit`). A solved status only
/// when the iterate is a genuine runaway — beyond [`RUNAWAY_FACTOR`] times
/// every number in the model — because at an ordinary optimum the direction
/// `x/‖x‖` means nothing, and an LP vertex whose direction happens to be a
/// feasible recession one is still optimal if the descent there is within the
/// certificate's slack. `PrimalInfeasible` and `TimeLimit` are never touched.
fn runaway_overrides(status: QpStatus, x: &[f64], prob: &QpProblem) -> bool {
    match status {
        QpStatus::NumericalFailure | QpStatus::IterationLimit => recession_ray_certifies(prob, x),
        QpStatus::Optimal | QpStatus::OptimalInaccurate => {
            inf_norm(x) > RUNAWAY_FACTOR * data_scale(prob)
                && !stationary_along_own_direction(prob, x)
                && recession_ray_certifies(prob, x)
        }
        _ => false,
    }
}

/// How far past every number in the model an iterate must be before its
/// direction may overturn a *solved* status. `1e12` leaves four orders between
/// it and the `1e8` a bounded QP's soft mode can legitimately push an optimum
/// out to, and the runaways [`runaway_overrides`] exists for sit at `1e14` and
/// beyond (measured, gh#1034).
const RUNAWAY_FACTOR: f64 = 1e12;

/// Largest magnitude among the model's right-hand sides, finite bounds, and
/// each row's `|rhs_j|/‖row_j‖∞`, at least 1 — the scale a solved iterate is
/// compared to in [`runaway_overrides`].
///
/// The per-row ratio is where that row's boundary sits along its own normal,
/// and it is what a right-hand side alone misses: `1e-12·x₁ ≤ 1` has `h = 1`
/// and an optimum at `x₁ = 1e12`, which without it read as a runaway (found in
/// review of gh#1034).
fn data_scale(prob: &QpProblem) -> f64 {
    let finite = |v: &f64| v.is_finite() && v.abs() < 1e19;
    let row_reach = |rows: &[Triplet], rhs: &[f64]| -> Vec<f64> {
        let norms = row_inf_norms(rows, rhs.len());
        rhs.iter()
            .zip(&norms)
            .filter(|(r, nrm)| **nrm > 0.0 && finite(r))
            .map(|(r, nrm)| r.abs() / nrm)
            .filter(|v| v.is_finite())
            .collect()
    };
    let reach_a = row_reach(&prob.a, &prob.b);
    let reach_g = row_reach(&prob.g, &prob.h);
    prob.b
        .iter()
        .chain(&prob.h)
        .chain(prob.lb.iter().filter(|v| finite(v)))
        .chain(prob.ub.iter().filter(|v| finite(v)))
        .chain(&reach_a)
        .chain(&reach_g)
        .fold(1.0_f64, |a, v| a.max(v.abs()))
}

/// `‖row_j‖∞` for each of `m` rows of a triplet matrix.
pub(crate) fn row_inf_norms(rows: &[Triplet], m: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; m];
    for t in rows {
        if t.row < m {
            out[t.row] = out[t.row].max(t.val.abs());
        }
    }
    out
}

/// Is a solved iterate `x` the minimizer of the objective along its own
/// direction `u = x/‖x‖∞`, to within the factor a runaway cannot reach?
///
/// Along `u` the objective is `f(tu) = t·cᵀu + ½t²·uᵀPu`, so with descent
/// `cᵀu < 0` and curvature `κ = uᵀPu > 0` its minimizer is `t* = |cᵀu|/κ`.
/// A genuine runaway stopped nowhere near that: its `κ` is round-off, and
/// `κ·‖x‖∞ ≪ |cᵀu|`. A bounded problem whose optimum is simply far out —
/// `P = diag(1, 1e-22)`, `c = (0, −1)`, optimum at `1e22` — has
/// `κ·‖x‖∞ ≈ |cᵀu|`, and its solved status stands even though `κ` is under
/// the `1e-20` floor (found in review of gh#1034). The `1e-6` leaves six orders
/// of room on the runaway side; the measured runaways sit at `κ·‖x‖ ≈ 1e-17`.
fn stationary_along_own_direction(prob: &QpProblem, x: &[f64]) -> bool {
    let xn = inf_norm(x);
    if !xn.is_finite() || xn == 0.0 || x.len() != prob.n {
        return false;
    }
    let u: Vec<f64> = x.iter().map(|v| v / xn).collect();
    let pu = crate::ipm::p_mul_add_compensated(prob, &u, vec![0.0; prob.n]);
    let kappa = crate::ipm::dot_compensated(&u, &pu);
    let slope = crate::ipm::dot_compensated(&prob.c, &u);
    kappa > 0.0 && kappa * xn >= 1e-6 * slope.abs()
}

/// Is the direction of `x` a certified recession ray of `prob`?
///
/// The one test every `DualInfeasible` this driver reports has to pass — the
/// engine's own ray and a runaway iterate's direction alike.
///
/// `u = x/‖x‖∞` (an overflowed entry counts as `±1`, the rest as `0` — the
/// direction it overflowed in) must pass two independent tests:
///
/// * **no positive curvature**, `uᵀPu/‖u‖² ≤ 1e-20` — the IPM's own recession floor,
///   `RECESSION_CURV_TOL`, with its gh #293 reasoning intact: a bounded
///   problem floors this at its smallest real directional eigenvalue, and
///   `1e-20` sits below every one that has to be rejected. It is what makes
///   the test safe where [`ray_certifies_unbounded`]'s absolute `‖Pd‖` slack
///   alone is not — `P = diag(1, 1e-10)` with an optimum at `1e10` has
///   `‖Pu‖ = 1e-10` and would pass that, but has curvature `1e-10` here. A
///   runaway's own offset from the ray contributes only `O(1/‖x‖²)`.
/// * [`ray_certifies_unbounded`] itself — `Au ≈ 0`, `Gu ≤ 0`, the box
///   respected directionally, and either `Pu ≈ 0` with `cᵀu < 0` or
///   negative curvature beyond round-off. A negative quotient passes the
///   floor on purpose: on an indefinite `P` that is how a nonconvex QP runs off
///   to `−∞` (gh #791), and `ray_certifies_unbounded` decides it.
pub(crate) fn recession_ray_certifies(prob: &QpProblem, x: &[f64]) -> bool {
    recession_ray_certifies_within(prob, x, 0.0)
}

/// [`recession_ray_certifies`], with curvature up to `ulps` rounding errors in
/// the entries of `P` read as none.
///
/// A rank-deficient `P = LLᵀ` has its products rounded, which moves a zero
/// eigenvalue to about `ε‖P‖`, four orders above the floor. What rounding can
/// have added to `uᵀPu` is `ε Σ |P_ij u_i u_j|`, entry by entry, so the small
/// eigenvalue of `P = diag(1e6, 1e-12)`, which no other entry touches, is
/// curvature here too.
///
/// For a ray that was solved for ([`crate::ipm::settle_unbounded`]) and not read
/// off a run that diverged, whose direction is not exact enough to say this
/// much about `P`.
pub(crate) fn recession_ray_certifies_within(prob: &QpProblem, x: &[f64], ulps: f64) -> bool {
    unit_direction(prob, x)
        .is_some_and(|u| flat(prob, &u, ulps) && ray_certifies_unbounded(prob, &u))
}

/// The curvature half of [`recession_ray_certifies_within`], for a problem
/// whose rows are not an orthant's.
pub(crate) fn flat_within(prob: &QpProblem, x: &[f64], ulps: f64) -> bool {
    unit_direction(prob, x).is_some_and(|u| flat(prob, &u, ulps))
}

/// The direction of `x` at unit length, in which an entry that overflowed is
/// `±1` and the others then `0`.
fn unit_direction(prob: &QpProblem, x: &[f64]) -> Option<Vec<f64>> {
    if x.len() != prob.n || x.iter().any(|v| v.is_nan()) {
        return None;
    }
    if x.iter().any(|v| v.is_infinite()) {
        return Some(
            x.iter()
                .map(|&v| if v.is_infinite() { v.signum() } else { 0.0 })
                .collect(),
        );
    }
    let xn = inf_norm(x);
    (xn > 0.0).then(|| x.iter().map(|v| v / xn).collect())
}

/// Whether `P` has no curvature along `u`, up to `ulps` rounding errors in its
/// entries.
fn flat(prob: &QpProblem, u: &[f64], ulps: f64) -> bool {
    // Compensated, not `p_mul` + `dot`: on a runaway `u` is the ray plus an
    // `O(ε)` remainder, so the true `uᵀPu` is `O(ε²‖P‖)` while an ordinary sum
    // returns its own cancellation noise, `O(ε‖P‖)` — measured `7.4e-17` on a
    // genuine ray, four orders *above* the floor. Loosening the floor to that
    // noise would readmit gh #293's `P = diag(1e6, 1e-12)`; resolving the
    // quantity does not.
    let pu = crate::ipm::p_mul_add_compensated(prob, u, vec![0.0; prob.n]);
    let curvature = crate::ipm::dot_compensated(u, &pu) / dot(u, u);
    let rounding: f64 = (prob.p_lower.iter())
        .map(|t| {
            let twice = if t.row == t.col { 1.0 } else { 2.0 };
            twice * (t.val * u[t.row] * u[t.col]).abs()
        })
        .sum();
    curvature <= RECESSION_CURV_TOL.max(ulps * f64::EPSILON * rounding / dot(u, u))
}

/// The IPM's `RECESSION_CURV_TOL`, restated for [`recession_ray_certifies`].
const RECESSION_CURV_TOL: f64 = 1e-20;

/// [`recession_ray_certifies`] on the engine's ray and on the direction of `x`,
/// each tried as returned and then projected onto `null(P)` — the version of the
/// gh#1034 rescue that may spend a factorization, run only on an attempt that
/// has already failed.
///
/// # Why a projection
///
/// When the engine *does* notice the singular block, it is through the §4.5
/// shift, and what it hands back is a `δ`-proximal object: the null component
/// of the step grows like `1/δ` while the range component stays `O(1)`, so at
/// the first shift (`δ = 1e-8`) the iterate sits near `1e8` and its direction
/// carries an `O(δ)` range remainder. That remainder is real curvature,
/// `O(δ²)·‖P‖ ≈ 1e-16`, four orders above the floor, and no amount of exact
/// arithmetic removes it. Measured: every one of the seven instances the
/// unprojected direction could not certify was this shape (`‖x‖∞` from 1.4e8
/// to 3.7e10), with the engine reporting `Unbounded` (its ray then failing
/// the driver's check), `Optimal` at the proximal point, or `MaxIter`.
///
/// `w = u − (P + δI)⁻¹Pu` keeps `u`'s component in `null(P)` exactly and
/// multiplies each range eigencomponent by `δ/(λ + δ)`; two passes on one
/// factor take a `1e-8` remainder to round-off. It is a candidate generator,
/// nothing more — `w` must pass the same certificate any other ray does, so
/// a projection that lands somewhere useless costs a factorization and changes
/// no verdict.
///
/// # And then onto the constraints too (gh#1034, reopened)
///
/// The `null(P)` projection fixes the curvature and leaves everything in
/// `null(P)` alone, including its round-off. `(P + δI)⁻¹` multiplies a
/// null-space component by `1/δ`, so the `O(ε‖P‖)` rounding in `Pw` comes back
/// as an `O(ε‖P‖/δ) ≈ 1e-7` drift *within* `null(P)`. Where `null(P)` has more
/// than one dimension, that drift can sit on a column with a bound, or move a
/// row, and the row and box slacks of [`ray_certifies_unbounded`] are `1e-7`.
/// The nightly adversary's instances failed exactly so, each with an engine
/// ray that was right to within `1e-8`:
///
/// * `P` of rank 2 in `n = 4`, `x₂ ≤ 0`: the engine's ray `(0.6, −1, 0, −0.6)`
///   projected to `w₂ = +1.4e-7`, past the bound's slack;
/// * `P = vvᵀ`, `n = 3`, an equality row: projected, the row read `2e-6`;
/// * `P = 0.01·vvᵀ`, `n = 7`, rows and boxes: `w₃`, `w₆ = 1.3e-7` on boxed
///   columns.
///
/// So when the `null(P)` projection does not certify, each candidate is also
/// projected onto `null(P)` and the rows and bounds it holds
/// ([`constrained_recession_rescue`]), which pins those components at zero.
/// That stage also serves an LP, which has no `P` to project out, and the
/// offset of a runaway iterate that stopped short (gh#1351). Like the first,
/// it only proposes `w`, and the certificate decides.
pub(crate) fn recession_rescue<F>(
    prob: &QpProblem,
    x: &[f64],
    engine_ray: Option<&[f64]>,
    make_backend: &mut F,
) -> Option<Vec<f64>>
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    let candidates: Vec<&[f64]> = engine_ray
        .filter(|r| r.len() == prob.n && r.iter().all(|v| v.is_finite()))
        .into_iter()
        .chain(std::iter::once(x).filter(|x| x.iter().all(|v| v.is_finite())))
        .collect();
    if candidates.is_empty() {
        return None;
    }
    if let Some(d) = candidates.iter().find(|d| recession_ray_certifies(prob, d)) {
        return Some(d.to_vec());
    }
    null_p_projection_rescue(prob, &candidates, make_backend).or_else(|| {
        candidates
            .iter()
            .find_map(|d| constrained_recession_rescue(prob, d, make_backend))
    })
}

/// [`recession_rescue`]'s first projection: each candidate onto `null(P)`
/// alone, through one factorization of `P + δI`.
pub(crate) fn null_p_projection_rescue<F>(
    prob: &QpProblem,
    candidates: &[&[f64]],
    make_backend: &mut F,
) -> Option<Vec<f64>>
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    let p_scale = p_inf_scale(prob);
    if p_scale == 0.0 || crate::deadline::expired() {
        // An LP has no range of `P` to project out.
        return None;
    }
    let mut fact = shifted_p_factor(prob, 1e-10 * p_scale, make_backend)?;
    candidates.iter().find_map(|&d| {
        let xn = inf_norm(d);
        if xn == 0.0 {
            return None;
        }
        let mut w: Vec<f64> = d.iter().map(|v| v / xn).collect();
        for _ in 0..2 {
            let mut pw = vec![0.0; prob.n];
            prob.p_mul(&w, &mut pw);
            if fact.solve_one(&mut pw).is_err() {
                return None;
            }
            for (wi, ci) in w.iter_mut().zip(&pw) {
                *wi -= ci;
            }
            if recession_ray_certifies(prob, &w) {
                return Some(w);
            }
        }
        None
    })
}

/// [`recession_ray_certifies`] on the direction of `x` projected onto the
/// null space of `P` **and** of the constraints a ray must keep: the version
/// of [`recession_rescue`] that also removes the feasible point's offset
/// (gh#1351 review).
///
/// # Why the rows too
///
/// `u = x/‖x‖∞` is the ray plus `x_feasible/‖x‖∞`. When the solver stopped at
/// `‖x‖ ~ 1e6` rather than `1e8`, that offset is `~1e-6` of the ray, and on a
/// column `P` does not touch it is invisible to the `null(P)` projection: the
/// adversary's model with `x₃ + x₄ = 1, x₃, x₄ ∈ [0, 10]` had
/// `u₃ = u₄ ≈ 7e-7`, so `Au ≈ 1.4e-6` against a row slack of `1e-7`, and the
/// ray went uncertified while `rhs = 0` (no offset) certified.
///
/// So `w` solves `min ½(w − u)ᵀ(P/δ + I)(w − u)`-like damping with `Cw = 0`,
/// one factorization of `[[P + δI, Cᵀ], [C, −εI]]`, where `C` stacks
///
/// * every equality row (a ray has `Ad = 0`);
/// * every inequality row `u` does not clearly leave (`(Gu)ᵢ > −τ‖Gᵢ‖∞`),
///   which a ray must hold at `≤ 0` and the offset may push above it;
/// * a unit row for every column with a finite bound that `u` does not
///   clearly move away from (`u_j < τ` against a lower bound, `u_j > −τ`
///   against an upper), which covers boxed columns, where a ray is `0`.
///
/// `τ = 1e-4`: an offset is `O(data/‖x‖)`, far below it at any runaway this
/// is reached on, and a genuine ray component that small is only zeroed,
/// which the certificate then judges. `ε` keeps dependent rows factorable, and
/// how large it has to be depends on them: eliminating the first block leaves
/// a round-off of `O(1e-16·‖C‖²/δ)` where an exactly duplicated equality row
/// should leave `0`, which swamps the smallest `ε` (gh#1034: the
/// factorization failed outright and a ray right to `4e-8` went uncertified).
/// So `ε` climbs [`RESCUE_EPS`] until a direction certifies. Its cost is
/// small even at the top: the right-hand side carries `δ`, so the rows are
/// missed by `O(ε·δ)`. Like [`recession_rescue`], this is a
/// candidate generator only: `w` must pass the same certificate.
pub(crate) fn constrained_recession_rescue<F>(
    prob: &QpProblem,
    x: &[f64],
    make_backend: &mut F,
) -> Option<Vec<f64>>
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    use pounce_common::types::Index;
    const TAU: f64 = 1e-4;
    let n = prob.n;
    if x.len() != n || x.iter().any(|v| !v.is_finite()) || crate::deadline::expired() {
        return None;
    }
    let xn = inf_norm(x);
    if xn == 0.0 {
        return None;
    }
    let u: Vec<f64> = x.iter().map(|v| v / xn).collect();

    // Constraint rows `C`, as (row, col, val) triplets over the `n` columns.
    let mut c_rows: Vec<Triplet> = Vec::new();
    let mut m = 0usize;
    let mut a_rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); prob.m_eq()];
    for t in &prob.a {
        a_rows[t.row].push((t.col, t.val));
    }
    for row in a_rows.into_iter().filter(|r| !r.is_empty()) {
        c_rows.extend(row.into_iter().map(|(j, v)| Triplet::new(m, j, v)));
        m += 1;
    }
    let mut g_rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); prob.m_ineq()];
    for t in &prob.g {
        g_rows[t.row].push((t.col, t.val));
    }
    for row in g_rows.into_iter().filter(|r| !r.is_empty()) {
        let gu: f64 = row.iter().map(|&(j, v)| v * u[j]).sum();
        let gn = row.iter().fold(0.0_f64, |a, &(_, v)| a.max(v.abs()));
        if gu > -TAU * gn {
            c_rows.extend(row.into_iter().map(|(j, v)| Triplet::new(m, j, v)));
            m += 1;
        }
    }
    for (j, &uj) in u.iter().enumerate() {
        let held_lb = prob.lb_of(j) > crate::qp::NEG_INF && uj < TAU;
        let held_ub = prob.ub_of(j) < crate::qp::POS_INF && uj > -TAU;
        if held_lb || held_ub {
            c_rows.push(Triplet::new(m, j, 1.0));
            m += 1;
        }
    }
    if m == 0 {
        // Nothing to add to `recession_rescue`'s projection.
        return None;
    }

    let p_scale = p_inf_scale(prob);
    let delta = 1e-10 * p_scale.max(1.0);
    let mut entries: std::collections::BTreeMap<(usize, usize), f64> =
        (0..n).map(|i| ((i, i), delta)).collect();
    for t in &prob.p_lower {
        let key = if t.row >= t.col {
            (t.row, t.col)
        } else {
            (t.col, t.row)
        };
        *entries.entry(key).or_insert(0.0) += t.val;
    }
    for t in &c_rows {
        *entries.entry((n + t.row, t.col)).or_insert(0.0) += t.val;
    }
    let dim = n + m;
    RESCUE_EPS.into_iter().find_map(|rel_eps| {
        if crate::deadline::expired() {
            return None;
        }
        for i in 0..m {
            entries.insert((n + i, n + i), -rel_eps / delta);
        }
        let (mut airn, mut ajcn, mut vals) = (vec![], vec![], vec![]);
        for (&(r, c), &v) in &entries {
            airn.push((r + 1) as Index);
            ajcn.push((c + 1) as Index);
            vals.push(v);
        }
        let mut fact =
            pounce_linsol::Factorization::new(dim as Index, airn, ajcn, vals, make_backend())
                .ok()?;
        // `(P + δI)w + Cᵀλ = δ·w_prev, Cw = ελ`: each pass keeps `w_prev`'s
        // component in `null(P) ∩ null(C)` and damps the rest; two passes, as
        // in `recession_rescue`.
        let mut w = u.clone();
        for _ in 0..2 {
            let mut rhs = vec![0.0; dim];
            for (r, wi) in rhs.iter_mut().zip(&w) {
                *r = delta * wi;
            }
            if fact.solve_one(&mut rhs).is_err() || rhs[..n].iter().any(|v| !v.is_finite()) {
                return None;
            }
            let wn = inf_norm(&rhs[..n]);
            if wn == 0.0 {
                return None;
            }
            w = rhs[..n].iter().map(|v| v / wn).collect();
            if recession_ray_certifies(prob, &w) {
                return Some(w);
            }
        }
        None
    })
}

/// `ε·δ` for each rung of [`constrained_recession_rescue`].
const RESCUE_EPS: [f64; 4] = [1e-32, 1e-24, 1e-16, 1e-12];

/// Solve `prob` itself when the active-set solve of its **presolved** form
/// ended in `NumericalFailure`, and keep that answer if it is a verdict.
/// `sol` is the postsolved answer and `spent` the time already charged to it.
///
/// Presolve's arithmetic rounds, and the active set's unboundedness test is
/// exact on purpose: a ray needs curvature below `1e-20`, the floor that keeps
/// gh #293's tiny but real curvatures bounded. Aggregating a column rounds
/// `P`, and a `P` that was exactly singular is then strictly convex as stored.
/// On the gh#1034 model `min ½(5x₀ − 6x₁ + 9x₂)² + 5x₀ − 4x₁ − 5x₂`,
/// `−9x₀ − 7x₁ = 26`, `x₀ ≤ 3`, `x₂ ≥ 5`, substituting `x₀` leaves curvature
/// `1.6e-15` along the true ray, so no test on the reduced problem can certify
/// it, and loosening the floor to that size would call bounded problems
/// unbounded. The caller's own data settles it.
///
/// Only a convex solve is retried: on an indefinite `P` a `NumericalFailure`
/// is also how a saddle point is refused (gh #848), which a second solve has
/// no reason to change. The retry spends what is left of `max_iter` and
/// `time_limit`, not a fresh budget, and the iterations of both count.
pub fn resolve_presolved_failure<S>(
    prob: &QpProblem,
    opts: &QpOptions,
    inertia: HessianInertia,
    sol: QpSolution,
    spent: std::time::Duration,
    solve: S,
) -> QpSolution
where
    S: FnOnce(&QpProblem, &QpOptions) -> QpSolution,
{
    let max_iter = opts.max_iter.saturating_sub(sol.iters);
    let time_limit = opts.time_limit.map(|l| l.saturating_sub(spent));
    if sol.status != QpStatus::NumericalFailure
        || inertia != HessianInertia::Psd
        || max_iter == 0
        || time_limit.is_some_and(|l| l.is_zero())
        || crate::deadline::expired()
        || crate::debug_stop::requested()
    {
        return sol;
    }
    let retry = solve(
        prob,
        &QpOptions {
            max_iter,
            time_limit,
            ..*opts
        },
    );
    let iters = sol.iters + retry.iters;
    match retry.status {
        QpStatus::Optimal | QpStatus::PrimalInfeasible | QpStatus::DualInfeasible => {
            QpSolution { iters, ..retry }
        }
        _ => QpSolution { iters, ..sol },
    }
}

/// Does the ray `d` that earned a `DualInfeasible` verdict survive being
/// cleaned of noise? The last test every unboundedness verdict this crate
/// reports passes (both engines).
///
/// # Why the slack test is not enough
///
/// [`ray_certifies_unbounded`] holds `Ad`, `Gd` and the bounds to a slack of
/// `1e-7·‖d‖∞`, because the rays it judges come out of finite-precision
/// computations and carry noise about that size in every component. Within
/// that slack a direction that leaves the feasible set *slowly* looks the same
/// as a noisy ray. On the LP `min −x₀` with `x₁ + ε·x₀ ≤ h`, `x ≥ 0` (bounded:
/// `x₀* = h/ε`), `d = (1, 0)` gives `Gd = ε`, inside the slack for every
/// `ε ≤ 1e-7`, so the IPM reported it unbounded at default options for
/// `ε = 1e-8, h = 1`, whose optimum is `x₀ = 1e8`, and the active set did at
/// `ε = 1e-9`. No rule that only compares against a slack can separate the
/// two: the error a noisy ray's components make in a row depends on all of
/// the row's coefficients, so the wedge's `ε·d₀` is within it.
///
/// # The test
///
/// What separates them is whether a *true* ray lies within the noise of `d`.
/// A ray needs only `Ad = 0`, `Gd ≤ 0` and to stay on the open side of each
/// finite bound, so a constraint `u = d/‖d‖∞` satisfies, even barely,
/// constrains nothing, and one it *leaves*, however slightly, must hold with
/// equality. So `u` is projected onto `null(C)`, `C` the equality rows plus
/// every inequality row and bound `u` leaves (above round-off: `1e-15` of the
/// terms summed into the row, any negative value at a bound), each row scaled
/// to unit size. Holding one constraint can push the projection across
/// another (the wedge's row, held alone, tilts `w` below `x₁ ≥ 0`), so what
/// the projection newly leaves is added and it is projected again, until
/// nothing new is left ([`CLEAN_ROUNDS`] at most). For a zero-curvature ray
/// the projection also removes `range(P)`; for a negative-curvature ray it
/// does not, since that ray is not meant to lie in `null(P)`.
///
/// A noisy genuine ray moves by about its noise, `~1e-7`. The wedge's `C`
/// ends up holding the row and the bound on `x₁`, whose only common null
/// vector is `0`, so `u` moves by `1`. The mirror case `x₁ − ε·x₀ ≤ h` is
/// unbounded along `(1, 0)`, which satisfies the row strictly (`Gd = −ε`):
/// nothing is held and the verdict stands at every `ε`. The verdict stands
/// only when `u` moved by at most [`CLEAN_MOVE_TOL`] and the cleaned
/// direction passes [`ray_certifies_unbounded`] itself.
///
/// The cost is a factorization of size `n + |C|` per round, paid only on a
/// `DualInfeasible` verdict. A direction is judged *not* clean when the
/// factorization fails or the rounds run out, so the failure mode is a
/// missing verdict, never a wrong one.
pub(crate) fn ray_survives_cleaning<F>(prob: &QpProblem, d: &[f64], make_backend: &mut F) -> bool
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    use pounce_common::types::Index;
    let n = prob.n;
    if d.len() != n || d.iter().any(|v| !v.is_finite()) {
        return false;
    }
    let dn = inf_norm(d);
    if dn == 0.0 {
        return false;
    }
    let u: Vec<f64> = d.iter().map(|v| v / dn).collect();
    if !ray_certifies_unbounded(prob, &u) {
        return false;
    }

    let mut a_rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); prob.m_eq()];
    for t in &prob.a {
        a_rows[t.row].push((t.col, t.val));
    }
    let mut g_rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); prob.m_ineq()];
    for t in &prob.g {
        g_rows[t.row].push((t.col, t.val));
    }
    let has_lb: Vec<bool> = (0..n).map(|j| prob.lb_of(j) > crate::qp::NEG_INF).collect();
    let has_ub: Vec<bool> = (0..n).map(|j| prob.ub_of(j) < crate::qp::POS_INF).collect();

    let mut pu = vec![0.0; n];
    prob.p_mul(&u, &mut pu);
    let curvature: f64 = u.iter().zip(&pu).map(|(a, b)| a * b).sum();
    let p_scale = p_inf_scale(prob);
    let use_p = curvature >= -1e-8 * p_scale && p_scale > 0.0;
    let delta = 1e-10 * p_scale.max(1.0);
    // Round-off floor for "leaves", relative to the terms summed into the row:
    // that is what a dot product's rounding error scales with. Relative to the
    // row's *norm* it would hide the wedge again, whose `(ε, 1)·(1, 0) = ε` is
    // exact however small `ε` is. Holding a constraint that only read positive
    // by rounding is harmless (the projection then makes it exactly `0`), so
    // the floor errs low; a bound is left at any strictly negative value.
    const LEAVE_TOL: f64 = 1e-15;

    // Which inequality rows and bounds `w` leaves, however slightly. A ray
    // needs only `Gw ≤ 0` and to stay on the open side of each finite bound,
    // so a constraint it satisfies, even barely, constrains nothing; one it
    // leaves is held at equality.
    let leaves = |w: &[f64], held_g: &mut [bool], held_b: &mut [bool]| -> bool {
        let mut grew = false;
        for (i, row) in g_rows.iter().enumerate() {
            let (gw, terms) = row.iter().fold((0.0, 0.0), |(s, t), &(j, v)| {
                (s + v * w[j], t + (v * w[j]).abs())
            });
            if !held_g[i] && gw > LEAVE_TOL * terms {
                held_g[i] = true;
                grew = true;
            }
        }
        for j in 0..n {
            if !held_b[j] && ((has_lb[j] && w[j] < 0.0) || (has_ub[j] && w[j] > 0.0)) {
                held_b[j] = true;
                grew = true;
            }
        }
        grew
    };

    // `[[I + P/δ, Cᵀ], [C, −ρI]]`, `C` the equality rows and the held rows
    // and bounds, each scaled to unit infinity norm: the projection in the
    // metric `I + P/δ`, which damps `range(P)` by `δ/(λ + δ)` per solve and
    // keeps `null(P)`. `ρ` has to sit below the squared singular values of
    // `C` that carry the answer: the wedge's held row `(ε, 1)` and bound
    // `(0, 1)` are independent only at `σ² ≈ ε²`, and a `ρ` above that
    // projects onto the wrong space. Rows that are exactly dependent (a bound
    // and a row that say the same thing) make the matrix singular at `ρ → 0`,
    // so the smallest `ρ` whose solve measures as a projection is used.
    let project = |held_g: &[bool], held_b: &[bool], make_backend: &mut F| -> Option<Vec<f64>> {
        let mut c_rows: Vec<Triplet> = Vec::new();
        let mut m = 0usize;
        let mut push_row = |row: &[(usize, f64)]| {
            let nrm = row.iter().fold(0.0_f64, |a, &(_, v)| a.max(v.abs()));
            if nrm > 0.0 {
                c_rows.extend(row.iter().map(|&(j, v)| Triplet::new(m, j, v / nrm)));
                m += 1;
            }
        };
        for row in &a_rows {
            push_row(row);
        }
        for (row, &h) in g_rows.iter().zip(held_g) {
            if h {
                push_row(row);
            }
        }
        for (j, &h) in held_b.iter().enumerate() {
            if h {
                push_row(&[(j, 1.0)]);
            }
        }
        if m == 0 && !use_p {
            return Some(u.clone());
        }
        let dim = n + m;
        let factor = |rho: f64, make_backend: &mut F| {
            let mut entries: std::collections::BTreeMap<(usize, usize), f64> =
                (0..n).map(|i| ((i, i), 1.0)).collect();
            if use_p {
                for t in &prob.p_lower {
                    let key = if t.row >= t.col {
                        (t.row, t.col)
                    } else {
                        (t.col, t.row)
                    };
                    *entries.entry(key).or_insert(0.0) += t.val / delta;
                }
            }
            for t in &c_rows {
                *entries.entry((n + t.row, t.col)).or_insert(0.0) += t.val;
            }
            for i in 0..m {
                entries.insert((n + i, n + i), -rho);
            }
            let (mut airn, mut ajcn, mut vals) = (vec![], vec![], vec![]);
            for ((r, c), v) in entries {
                airn.push((r + 1) as Index);
                ajcn.push((c + 1) as Index);
                vals.push(v);
            }
            pounce_linsol::Factorization::new(dim as Index, airn, ajcn, vals, make_backend()).ok()
        };
        // `(I + P/δ)w + Cᵀμ = w_prev, Cw = ρμ`, twice, as in
        // `constrained_recession_rescue`. Each answer is checked before it is
        // used (gh#1386): a factorization that succeeds is not a projection.
        // With dependent rows in `C` the last pivot is `−ρ` plus round-off, so
        // at a `ρ` below round-off it is noise, and the solve returned `w ~ 0`
        // or a `w` off by `1e-3` for a ray that was exact to `1e-11`. What
        // makes `w` the projection of `w_prev` is `Cw = 0` and
        // `w_prev − (I + P/δ)w ∈ range(Cᵀ)`, and both are measured here.
        //
        // `Cw = 0` is required, to round-off: it is what a wedge fails, whose
        // rows are separated from dependent ones only by their `ε`. The
        // stationarity residual `r` is returned instead. The projection is
        // nonexpansive, so `w` is within `‖r‖` of it and a small `r` settles
        // which `ρ` to believe, but a larger one does not condemn `w`: `P/δ`
        // reaches `1e10`, and its round-off alone puts `r` at `1e-5` on a
        // dense 250-variable QP whose `w` is good.
        let solve = |fact: &mut pounce_linsol::Factorization| -> Option<(Vec<f64>, f64)> {
            let mut w = u.clone();
            let mut worst = 0.0_f64;
            for _ in 0..2 {
                let mut rhs = vec![0.0; dim];
                rhs[..n].copy_from_slice(&w);
                if fact.solve_one(&mut rhs).is_err() || rhs.iter().any(|v| !v.is_finite()) {
                    return None;
                }
                let (next, mu) = rhs.split_at(n);
                let mut stat: Vec<f64> = next.iter().zip(&w).map(|(a, b)| a - b).collect();
                if use_p {
                    let mut pw = vec![0.0; n];
                    prob.p_mul(next, &mut pw);
                    for (r, v) in stat.iter_mut().zip(&pw) {
                        *r += v / delta;
                    }
                }
                let mut cw = vec![0.0; m];
                let mut cw_terms = vec![0.0; m];
                for t in &c_rows {
                    stat[t.col] += t.val * mu[t.row];
                    cw[t.row] += t.val * next[t.col];
                    cw_terms[t.row] += (t.val * next[t.col]).abs();
                }
                if cw
                    .iter()
                    .zip(&cw_terms)
                    .any(|(v, t)| v.abs() > PROJECTION_ROW_TOL * t.max(1.0))
                {
                    return None;
                }
                worst = worst.max(inf_norm(&stat));
                w = next.to_vec();
            }
            Some((w, worst))
        };
        // The first `ρ` whose residual is small, else the one with the least.
        let mut best: Option<(Vec<f64>, f64)> = None;
        for rho in [1e-32, 1e-24, 1e-16, 1e-12] {
            let Some((w, stat)) = factor(rho, make_backend).and_then(|mut f| solve(&mut f)) else {
                continue;
            };
            if best.as_ref().is_none_or(|(_, least)| stat < *least) {
                best = Some((w, stat));
            }
            if stat <= PROJECTION_STAT_TOL {
                break;
            }
        }
        best.map(|(w, _)| w)
    };

    // Hold what `u` leaves, project, and repeat with whatever the projection
    // newly leaves: holding one row can push `w` across another (the wedge's
    // row, held alone, tilts `w` below the bound on `x₁`). The held set only
    // grows, so this ends; a ray still leaving something after
    // [`CLEAN_ROUNDS`] is not judged clean (a missing verdict, not a wrong one).
    let mut held_g = vec![false; prob.m_ineq()];
    let mut held_b = vec![false; n];
    leaves(&u, &mut held_g, &mut held_b);
    let mut w = u.clone();
    let mut settled = false;
    for round in 0..CLEAN_ROUNDS {
        // Each round factors a KKT of size `n + |C|` (up to four times, on
        // the ρ ladder). The first round always runs, so a ray that needs
        // one, as a genuine ray does, is judged however late it arrives:
        // a deadline must not erase a verdict (`ipm::mark_timed_out`). A
        // ray still being cleaned past the deadline is not judged clean,
        // and the caller reports `TimeLimit` ([`withdrawn_verdict_status`]):
        // a missing verdict, never a wrong one.
        if round > 0 && crate::deadline::expired() {
            return false;
        }
        let Some(next) = project(&held_g, &held_b, make_backend) else {
            return false;
        };
        w = next;
        if !leaves(&w, &mut held_g, &mut held_b) {
            settled = true;
            break;
        }
    }
    let moved = w
        .iter()
        .zip(&u)
        .fold(0.0_f64, |a, (wi, ui)| a.max((wi - ui).abs()));
    settled && moved <= CLEAN_MOVE_TOL && ray_certifies_unbounded(prob, &w)
}

/// Is a `DualInfeasible` verdict resting on a ray that does not survive
/// cleaning? Judged on the directions the verdict can be resting on, `x` (where
/// a verdict carries its ray, gh#1318) and the engine's own ray: `true` when
/// one of them passes [`ray_certifies_unbounded`] as it stands and none
/// survives [`ray_survives_cleaning`]. A verdict reached without either, by
/// the negative-curvature screens that certify a direction they do not store,
/// has nothing here to judge and is left alone.
pub(crate) fn unclean_ray_verdict<F>(
    prob: &QpProblem,
    x: &[f64],
    engine_ray: Option<&[f64]>,
    make_backend: &mut F,
) -> bool
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    let candidates: Vec<&[f64]> = std::iter::once(x)
        .chain(engine_ray)
        .filter(|d| {
            d.len() == prob.n && d.iter().all(|v| v.is_finite()) && {
                let dn = inf_norm(d);
                dn > 0.0
                    && ray_certifies_unbounded(prob, &d.iter().map(|v| v / dn).collect::<Vec<_>>())
            }
        })
        .collect();
    !candidates.is_empty()
        && !candidates
            .iter()
            .any(|d| ray_survives_cleaning(prob, d, make_backend))
}

/// How far cleaning may move a unit ray before its verdict is withdrawn (see
/// [`ray_survives_cleaning`]). A noisy genuine ray moves by about its noise,
/// `1e-7`; a direction that only looked like a ray within the slack is
/// projected to (near) `0` and moves by about `1`.
const CLEAN_MOVE_TOL: f64 = 1e-4;

/// Stationarity residual at which [`ray_survives_cleaning`] stops looking for a
/// better-conditioned projection: a tenth of [`CLEAN_MOVE_TOL`], so the error
/// left in the move that is judged cannot decide it.
const PROJECTION_STAT_TOL: f64 = 1e-5;

/// Round-off allowed in a held row of the projected direction, relative to the
/// larger of its terms and the unit ray.
const PROJECTION_ROW_TOL: f64 = 1e-15;

/// Most projections [`ray_survives_cleaning`] makes before giving up on a ray
/// whose projection keeps leaving another constraint.
const CLEAN_ROUNDS: usize = 20;

/// The status a `DualInfeasible` takes when its ray does not survive cleaning:
/// `NumericalFailure`, or `TimeLimit` when the deadline has passed, because
/// cleaning stops judging there after its first round
/// ([`ray_survives_cleaning`]) and an unfinished check is a give-up, not a
/// finding about the ray.
pub(crate) fn withdrawn_verdict_status() -> QpStatus {
    if crate::deadline::expired() {
        QpStatus::TimeLimit
    } else {
        QpStatus::NumericalFailure
    }
}

/// A factorization of `P + δI` (stored lower triangle, 1-based, the
/// convention [`Factorization`](pounce_linsol::Factorization) takes).
fn shifted_p_factor<F>(
    prob: &QpProblem,
    delta: f64,
    make_backend: &mut F,
) -> Option<pounce_linsol::Factorization>
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    use pounce_common::types::Index;
    let mut entries: std::collections::BTreeMap<(usize, usize), f64> =
        (0..prob.n).map(|i| ((i, i), delta)).collect();
    for t in &prob.p_lower {
        let key = if t.row >= t.col {
            (t.row, t.col)
        } else {
            (t.col, t.row)
        };
        *entries.entry(key).or_insert(0.0) += t.val;
    }
    let (mut airn, mut ajcn, mut vals) = (vec![], vec![], vec![]);
    for ((r, c), v) in entries {
        airn.push((r + 1) as Index);
        ajcn.push((c + 1) as Index);
        vals.push(v);
    }
    pounce_linsol::Factorization::new(prob.n as Index, airn, ajcn, vals, make_backend()).ok()
}

thread_local! {
    static SECOND_ORDER_REFUSED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the last active-set solve on this thread refused its first-order
/// verdict on **second-order** grounds — the engine's own witness of negative
/// curvature, or [`refute_indefinite_optimum`] exhibiting a locally better
/// point — and clear the record.
///
/// The CLI's gh #848 note says exactly that ("not a local minimum … a feasible
/// direction of negative curvature"), and it used to be printed on any failed
/// indefinite solve, so a `NumericalFailure` from anywhere else carried a
/// second-order explanation nothing had established (gh #997). Same
/// thread-local pattern as [`crate::crossover::take_report`].
pub fn take_second_order_refusal() -> bool {
    SECOND_ORDER_REFUSED.with(|c| c.replace(false))
}

fn note_second_order_refusal() {
    SECOND_ORDER_REFUSED.with(|c| c.set(true));
}

/// Does `d` actually certify that `prob` is unbounded below?
///
/// `d` must first be a direction the feasible set recedes along — all three of:
///
/// * **equalities preserved**, `Ad ≈ 0`;
/// * **inequalities non-increasing**, `Gd ≤ 0`, so no row is eventually violated;
/// * **box respected directionally** — a component may only move toward an
///   *infinite* bound;
///
/// so that `x + td` stays feasible for every `t ≥ 0`. Along such a `d`,
/// `f(x + td) = f(x) + t·(Px + c)ᵀd + ½t²·dᵀPd`, and the objective decreases
/// without bound in exactly two cases:
///
/// * **negative curvature**, `dᵀPd < 0` — the `t²` term dominates whatever the
///   slope is. Unreachable for a PSD `P`, so this branch belongs to the
///   indefinite Hessians [`solve_qp_active_set_inertia`] admits (gh #786);
/// * **zero curvature and strict descent**, `Pd ≈ 0` with `(Px + c)ᵀd < 0`,
///   which reduces to `cᵀd < 0` independently of `x`. Zero curvature is a
///   requirement of *this* branch, not of the test as a whole: a direction the
///   objective curves up along turns back up however steep its slope.
///
/// Anything less is not a certificate.
///
/// Tolerances are relative to `‖d‖∞` because the ray is not normalized; the
/// curvature test normalizes by `‖d‖∞²` instead, so it can be compared against
/// the scale of `P`.
/// Second-order screen on a claimed optimum of an **indefinite** QP, by
/// **exhibiting a strictly better feasible point** (gh #848).
///
/// # What the engine actually proves
///
/// [`verify_status`] re-derives *first-order* KKT residuals. For a convex QP
/// first-order KKT is equivalent to global optimality, so that guard was sound
/// for every input the engine had ever been given. gh #786 then admitted
/// indefinite Hessians on the premise that the engine returns "a local
/// optimum, the same guarantee the NLP filter-IPM gives on a nonconvex NLP".
/// For an indefinite `P` first-order KKT is necessary and **not sufficient**,
/// no second-order test was added, and the result was a confident wrong
/// answer where `v0.10.0` had refused the class outright:
///
/// ```text
///   P = [[1, 5], [5, 1]], c = 0, box [-1, 1]^2,  eig(P) = [-4, 6]
///   qp-active-set -> Optimal, x = [0, 0], f = 0
///   but x = [1, -1] is feasible with f = -4
/// ```
///
/// The start point was ignored entirely — begun at `x0 = [0.99, -0.99]`
/// (`f = -3.92`) the engine still returned `f ≈ 0` and certified it, so it
/// moved **uphill** and reported success. Across 40 random indefinite box QPs,
/// 30 returned a point beaten by an explicitly exhibited feasible point and 23
/// were not even local minima.
///
/// The engine's inertia control is not the missing test and must not be read
/// as it: it shifts the KKT diagonal so the *factorization* has the right
/// inertia, which makes the linear algebra work at each iteration. It says
/// nothing about the curvature of `P` on the feasible directions at the point
/// finally returned.
///
/// # Why this refutes by exhibition rather than by a cone argument
///
/// The second-order necessary condition lives on the *critical cone*, and
/// deciding copositivity on a cone is not something to attempt inside a status
/// check. So this does not try. It looks for a direction of negative curvature,
/// then **walks along it and evaluates the objective**: a feasible point with a
/// strictly lower objective is a refutation that needs no theory at all, and is
/// the first of the four oracles the issue offers.
///
/// It is a refutation of the *local* claim only when the walk is downhill from
/// its first step — `gᵀd ≤ 0` at `x`, to tolerance — and the walk checks that
/// before it evaluates (gh #997). Without it this was a test of **global**
/// optimality: on `min −x² + 0.3x` over `[−1, 2]` the strict local minimum
/// `x = −1` was refused because the walk along `+1`, which leaves the bound
/// uphill at slope `2.3`, ended at the global minimum `x = 2`. A better point
/// in another basin is not a counterexample to a local claim.
///
/// The consequence that makes this design safe is the important one: the search
/// for a direction can be as heuristic as it likes. A direction it misses
/// leaves the verdict where it already was; a direction it finds is only ever
/// acted on after the walk has *proved* the point beatable. **There is no false
/// demotion available to it.** That is why the free-set restriction below is
/// allowed to ignore the general rows — the step length accounts for every
/// bound and every row, so a direction that leaves the feasible region
/// immediately yields a zero step and no refutation.
///
/// # The two verdicts
///
/// A negative-curvature direction that is also a feasible **recession**
/// direction is not merely a better point, it is a certificate of
/// unboundedness, and [`ray_certifies_unbounded`] already knows how to say so.
/// That branch existed and could never fire: its only call site is the
/// `Unbounded` arm of [`verify_status`], and on `min −x₀² + ½x₁², x₀ ≥ 0` the
/// engine claims `Optimal` (`obj = 0`, `iters = 0`), so the arm that would
/// consult it is never reached. Its unit tests call it directly and stayed
/// green throughout. Reaching it from the `Optimal` side is what turns that
/// model from `Solve_Succeeded` into the `Diverging_Iterates` the NLP arm
/// reports on the same binary.
///
/// Anything else beatable is demoted to [`QpStatus::NumericalFailure`] — the
/// same "we did not solve it" this function's neighbours already use when a
/// claim does not survive re-derivation. It is not a satisfying verdict, but a
/// point the solver can itself prove is not optimal must not go out labelled
/// `Optimal`.
///
/// Returns `None` when nothing was refuted, which leaves the first-order
/// verdict standing.
fn refute_indefinite_optimum(
    prob: &QpProblem,
    sol: &QpSolution,
    opts: &QpOptions,
) -> Option<QpStatus> {
    let n = prob.n;
    if n == 0 || sol.x.len() != n || !sol.x.iter().all(|v| v.is_finite()) {
        return None;
    }
    // `P`'s own scale, with no absolute floor under it. The `.max(1.0)` this
    // carried was gh#872's third stacked floor, and on a small-scale `P` it did
    // more than widen a tolerance: it is also the Gershgorin `shift` floor in
    // `most_negative_curvature_direction`, where flooring at `1` on a `P` whose
    // entries are `~1e-10` makes `sigma*I - P` numerically a multiple of the
    // identity and the shifted power iteration cannot separate anything.
    let p_scale = p_inf_scale(prob);
    if p_scale <= 0.0 {
        // No `P` entries at all: an LP has no curvature to refute.
        return None;
    }

    // Two restrictions of the curvature search, and both are needed.
    //
    // The *interior* one -- coordinates strictly inside their bounds -- finds
    // the curvature a saddle in the middle of the box carries, which is the
    // reported `P = [[1, 5], [5, 1]]` case.
    //
    // The *unrestricted* one is what reaches a coordinate sitting **on** a
    // bound that it may still leave. On `min −x₀² + ½x₁², x₀ ≥ 0` the engine
    // returns `x = 0` with `iters = 0`; `x₀` is at its bound, so the interior
    // search sees only `P₁₁ = 1 > 0` and finds nothing, while the whole defect
    // lives along `+x₀`. The bound is *weakly* active there (the gradient
    // vanishes, so its multiplier is zero) and the direction leaves it into
    // the feasible region.
    //
    // Widening the search cannot widen what is *accepted*: a direction that
    // points out of an active bound gets a zero step from
    // [`max_feasible_step`] and refutes nothing, and both signs are tried, so
    // the inward half of a one-sided cone is always among the candidates.
    let margin = |v: f64| 1e-9 * (1.0 + v.abs());
    let free: Vec<bool> = (0..n)
        .map(|i| {
            let (lo, hi) = (prob.lb_of(i), prob.ub_of(i));
            sol.x[i] > lo + margin(lo) && sol.x[i] < hi - margin(hi)
        })
        .collect();
    let all = vec![true; n];

    let f_at = |x: &[f64]| {
        let mut px = vec![0.0; n];
        prob.p_mul(x, &mut px);
        0.5 * (0..n).map(|i| x[i] * px[i]).sum::<f64>()
            + (0..n).map(|i| prob.c[i] * x[i]).sum::<f64>()
    };
    let f_cur = f_at(&sol.x);
    if !f_cur.is_finite() {
        return None;
    }
    // The gradient at the claimed optimum, for the *local* gate on the walk
    // below (gh #997). Exhibiting a better point is a refutation of
    // **global** optimality; the engine's claim on an indefinite `P` is only
    // ever local, so what has to be exhibited is a better point *arbitrarily
    // close* to `x`. Along `x + t d` the objective is
    // `f + t gᵀd + ½t² dᵀPd`: with `dᵀPd < 0` (every candidate here) and
    // `gᵀd ≤ 0` it decreases on all of `(0, alpha]`, so the far point being
    // better proves the near ones are. With `gᵀd > 0` it first *rises* and only
    // turns down past `t = 2gᵀd / |dᵀPd|` — the direction leaves a strictly
    // active bound uphill, and whatever it reaches beyond that is another
    // basin. On `min −x² + 0.3x` over `[−1, 2]` the engine stops at the strict
    // local minimum `x = −1` (`gᵀd = 2.3` along `+1`); the walk to `x = 2`
    // finds `f = −3.4 < −1.3` and used to demote it, where the Python
    // `solve_qp(method="active-set")` reported `optimal` on the same point.
    let grad: Vec<f64> = {
        let mut px = vec![0.0; n];
        prob.p_mul(&sol.x, &mut px);
        (0..n).map(|i| px[i] + prob.c[i]).collect()
    };
    let g_scale = 1.0 + inf_norm(&grad);
    let locally_descending = |dir: &[f64]| {
        let slope: f64 = (0..n).map(|i| grad[i] * dir[i]).sum();
        slope.is_finite() && slope <= opts.tol * g_scale * inf_norm(dir)
    };

    // The working-set walk (gh #871).
    //
    // A direction of negative curvature that a bound stops dead is not a dead
    // end, it is the ordinary active-set situation: the bound that stopped it
    // belongs in the working set, and the search runs again inside the smaller
    // null space. On `min −x₀², x₀+x₁+x₂ = 0` over `[0,1]×[−1,1]²` at the
    // vertex `(0, −1, 1)`, the most negative direction in `null(A)` is
    // `(2, −1, −1)`, which `x₁ ≥ −1` blocks at `alpha = 0`; pin that row and
    // the next search returns `(1, 0, −1)`, curvature `−1`, which walks to
    // `(1, −1, 0)` and the true optimum `−1`. One round of pinning is the
    // difference between refuting that model and certifying it.
    //
    // Breadth-first over pinned sets, with a node budget, because the blockers
    // of `+d` and of `−d` are different rows and pinning their union is
    // usually the empty subspace. Cutting the budget only costs directions —
    // this whole screen is a heuristic that demotes solely by exhibiting a
    // strictly better feasible point, so a node it never expands leaves the
    // verdict exactly where it already was.
    let budget = if n > 4096 { 4 } else { 16 };
    let mut queue: std::collections::VecDeque<PinnedRows> =
        std::collections::VecDeque::from([PinnedRows::default()]);
    let mut expanded = 0usize;
    // Pinned sets already queued, as the sorted key of what they pin. Cheap
    // and exact enough: the rows are only ever added, never combined.
    let mut seen: Vec<Vec<(bool, usize)>> = vec![Vec::new()];
    let mut key_of: Vec<Vec<(bool, usize)>> = vec![Vec::new()];

    while let Some(pinned) = queue.pop_front() {
        let key = key_of.remove(0);
        if expanded >= budget {
            break;
        }
        expanded += 1;

        let mut candidates: Vec<Vec<f64>> = Vec::with_capacity(3);
        // The two restrictions of the *unprojected* search are only meaningful
        // at the root: once rows are pinned the direction has to come out of
        // the projected iteration or it will not respect them.
        if pinned.count == 0 {
            if free.iter().any(|&f| f) {
                candidates.extend(most_negative_curvature_direction(
                    prob, &free, p_scale, &pinned, false,
                ));
            }
            if !free.iter().all(|&f| f) {
                candidates.extend(most_negative_curvature_direction(
                    prob, &all, p_scale, &pinned, false,
                ));
            }
        }
        // The reduced search. `P` restricted to `null([A; W])` is the operator
        // this screen is really about once there is anything to respect, and
        // its most negative eigenvector need not be anywhere near `P`'s own:
        // the two searches above look at `P`, so on a model whose negative
        // direction is *not* already in the null space they hand back a
        // direction `max_feasible_step` must reject. Projecting their answers
        // (below) recovers most of it; this recovers the rest.
        if prob.m_eq() + pinned.count > 0 {
            candidates.extend(most_negative_curvature_direction(
                prob, &all, p_scale, &pinned, true,
            ));
        }
        if candidates.is_empty() {
            continue;
        }

        // Derived variants. Each base candidate carries negative curvature
        // already (that is what `most_negative_curvature_direction` returns),
        // and each derived one is re-checked before it is used, so this can
        // only *widen* what is offered to the walk — the base direction is
        // always tried first and unchanged, which is why nothing that refutes
        // today can stop doing so.
        //
        // Two transforms, one per branch that used to defeat the screen:
        //
        // * **Projection onto the null space.** `max_feasible_step` opens with
        //   a hard `return None` on any direction with an equality component,
        //   and every `QpProblem` in the gh #848 corpus had `a: vec![]`, so
        //   that statement was executed by no fixture — the gh #756 pattern.
        //   On the model above the direction found is `e₀`, `A e₀ = 1`, and
        //   the screen declined a model whose true optimum is `−1`.
        // * **Dust pruning.** The power iteration leaves `O(1e-8)` relative
        //   noise in coordinates the direction is not about.
        //   `max_feasible_step`'s slack is `1e-9 ‖d‖∞`, *below* that noise
        //   floor, so a dust component in a coordinate sitting on a bound
        //   reads as a real move out of it and drives `alpha` to zero. Zeroing
        //   what is demonstrably noise — and then re-deriving the curvature,
        //   so a prune that mattered is discarded — costs nothing and unblocks
        //   the walk.
        let base: Vec<Vec<f64>> = candidates;
        let mut candidates: Vec<Vec<f64>> = Vec::with_capacity(base.len() * 4);
        for d in base {
            let mut derived: Vec<Vec<f64>> = Vec::with_capacity(3);
            let pruned = prune_direction_dust(&d);
            if let Some(p) = pruned.clone() {
                derived.push(p);
            }
            if prob.m_eq() + pinned.count > 0 {
                for seed in std::iter::once(d.clone()).chain(pruned) {
                    let mut q = seed;
                    if project_onto_null_a(prob, &pinned, &mut q) {
                        derived.push(q);
                    }
                }
            }
            // The base direction is tried unchanged and first.
            candidates.push(d);
            for v in derived {
                if curvature_quotient(prob, &v).is_some_and(|q| q < -1e-8 * p_scale) {
                    candidates.push(v);
                }
            }
        }

        for (d, sign) in candidates.iter().flat_map(|d| [(d, 1.0_f64), (d, -1.0)]) {
            let dir: Vec<f64> = d.iter().map(|v| sign * v).collect();
            // A feasible recession direction of negative curvature is the
            // unboundedness certificate, not merely a better point.
            if ray_certifies_unbounded(prob, &dir) {
                return Some(QpStatus::DualInfeasible);
            }
            let Some(alpha) = max_feasible_step(prob, &sol.x, &dir) else {
                continue;
            };
            if alpha > 0.0 {
                // Not a direction along which `x` fails to be a *local*
                // minimum (see `locally_descending`). Neither a refutation nor
                // a blocker to pin: it was not blocked, it is uphill.
                if !locally_descending(&dir) {
                    continue;
                }
                let trial: Vec<f64> = (0..n).map(|i| sol.x[i] + alpha * dir[i]).collect();
                let f_new = f_at(&trial);
                // Strictly better by more than the solve's own tolerance,
                // measured relative to the objective's own scale so this
                // cannot fire on rounding at a genuine optimum.
                if f_new.is_finite() && f_new < f_cur - opts.tol * (1.0 + f_cur.abs()) {
                    note_second_order_refusal();
                    return Some(QpStatus::NumericalFailure);
                }
                continue;
            }
            // Blocked at zero. Pin what blocked it and try again inside the
            // smaller null space.
            let blockers = blocking_rows(prob, &sol.x, &dir);
            if blockers.is_empty() || queue.len() + expanded >= budget {
                continue;
            }
            let mut child_key = key.clone();
            child_key.extend(blockers.iter().copied());
            child_key.sort_unstable();
            child_key.dedup();
            if child_key.len() == key.len() || seen.contains(&child_key) {
                continue;
            }
            let mut child = PinnedRows::default();
            for &(is_row, idx) in &child_key {
                if is_row {
                    child.pin_ineq(prob, idx);
                } else {
                    child.pin_coord(idx);
                }
            }
            seen.push(child_key.clone());
            key_of.push(child_key);
            queue.push_back(child);
        }
    }
    None
}

/// The rows that stopped a walk along `d` dead — the ones giving `alpha = 0` in
/// [`max_feasible_step`].
///
/// `(false, i)` is the bound on variable `i`; `(true, j)` is general inequality
/// row `j`. These are exactly the rows an active-set method would add to the
/// working set on a blocked step, and that is what the caller does with them.
fn blocking_rows(prob: &QpProblem, x: &[f64], d: &[f64]) -> Vec<(bool, usize)> {
    let n = prob.n;
    let dn = inf_norm(d);
    if !(dn > 0.0) || !dn.is_finite() {
        return Vec::new();
    }
    let slack = 1e-9 * dn;
    let mut out = Vec::new();
    for i in 0..n {
        let (lo, hi) = (prob.lb_of(i), prob.ub_of(i));
        if d[i] > slack && hi < crate::qp::POS_INF && hi - x[i] <= 0.0 {
            out.push((false, i));
        }
        if d[i] < -slack && lo > crate::qp::NEG_INF && lo - x[i] >= 0.0 {
            out.push((false, i));
        }
    }
    let mut gx = vec![0.0; prob.m_ineq()];
    let mut gd = vec![0.0; prob.m_ineq()];
    prob.g_mul(x, &mut gx);
    for t in &prob.g {
        gd[t.row] += t.val * d[t.col];
    }
    for j in 0..prob.m_ineq() {
        if gd[j] > slack && prob.h[j] - gx[j] <= 0.0 {
            out.push((true, j));
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Largest magnitude of any stored `P` entry -- the scale every curvature
/// tolerance in this module is measured against.
///
/// Deliberately **not** floored at `1.0`. A curvature threshold is in the units
/// of `P`, so an absolute floor turns it into a threshold on a scale-dependent
/// quantity: a pure change of variable units rescales `P` and nothing else, and
/// past `||P|| ~ 1e-8` every one of this module's tests stops firing (gh#872).
/// Zero means an `H`-free model, which the callers screen for.
fn p_inf_scale(prob: &QpProblem) -> f64 {
    prob.p_lower.iter().fold(0.0_f64, |a, t| a.max(t.val.abs()))
}

/// A direction of negative curvature for `P` restricted to the free
/// coordinates, or `None` if none was found.
///
/// Shifted power iteration: the dominant eigenvector of `(σI − P_F)` with
/// `σ` a Gershgorin upper bound on `λ_max(P_F)` is the eigenvector of
/// `λ_min(P_F)`. Matrix-free — one `p_mul` per iteration — so this costs
/// `O(nnz)` per step and carries no dimension ceiling, which matters:
/// a ceiling that silently skips the check is the shape of the companion
/// defect on `check_psd`.
///
/// Heuristic on purpose. It can miss a direction, and missing leaves the
/// verdict exactly where it was; it cannot cause a wrong demotion, because
/// [`refute_indefinite_optimum`] acts only after walking the direction and
/// finding a strictly better feasible point.
///
/// With `project` set, the iteration runs on `ΠPΠ` rather than `P`, where `Π`
/// is the orthogonal projector onto `null(A)`: the start vector and every
/// update are put through [`project_onto_null_a`], so the direction returned
/// respects the equality rows by construction. That is the operator the screen
/// actually wants once `A` is non-empty — see the call site — and it is
/// separate from projecting a direction found on `P`, because a projection can
/// annihilate the very curvature it was found for.
fn most_negative_curvature_direction(
    prob: &QpProblem,
    free: &[bool],
    p_scale: f64,
    pinned: &PinnedRows,
    project: bool,
) -> Option<Vec<f64>> {
    let n = prob.n;
    // Gershgorin bound over the free block. `p_lower` stores the lower
    // triangle, so an off-diagonal entry contributes to both of its rows.
    let mut diag = vec![0.0; n];
    let mut off = vec![0.0; n];
    for t in &prob.p_lower {
        if !free[t.row] || !free[t.col] {
            continue;
        }
        if t.row == t.col {
            diag[t.row] += t.val;
        } else {
            off[t.row] += t.val.abs();
            off[t.col] += t.val.abs();
        }
    }
    let shift = (0..n)
        .filter(|&i| free[i])
        .fold(0.0_f64, |a, i| a.max(diag[i] + off[i]))
        .max(p_scale);

    // Deterministic start: no `rand` dependency, and a fixed vector makes the
    // verdict reproducible run to run. Mixed signs so it is not orthogonal to
    // the eigenvector on a symmetric fixture -- `[1, 1, ...]` is exactly the
    // wrong choice for `P = [[1, 5], [5, 1]]`, whose negative eigenvector is
    // `[1, -1]`.
    let mut v: Vec<f64> = (0..n)
        .map(|i| {
            if free[i] {
                let k = (i % 7) as f64;
                (1.0 + k) * if i % 2 == 0 { 1.0 } else { -1.0 }
            } else {
                0.0
            }
        })
        .collect();
    if project && !project_onto_null_a(prob, pinned, &mut v) {
        return None;
    }
    let mut pv = vec![0.0; n];
    let mut best: Option<(f64, Vec<f64>)> = None;
    // The projected variant costs a small least-squares solve per step, so it
    // is given a shorter run. It is a heuristic either way, and a direction it
    // misses leaves the verdict where it already was.
    let sweeps = if project { 32 } else { 64 };
    for _ in 0..sweeps {
        let nrm = v.iter().fold(0.0_f64, |a, x| a + x * x).sqrt();
        if !(nrm > 0.0) || !nrm.is_finite() {
            break;
        }
        for x in v.iter_mut() {
            *x /= nrm;
        }
        pv.iter_mut().for_each(|x| *x = 0.0);
        prob.p_mul(&v, &mut pv);
        let q: f64 = (0..n).filter(|&i| free[i]).map(|i| v[i] * pv[i]).sum();
        if best.as_ref().is_none_or(|(bq, _)| q < *bq) {
            best = Some((q, v.clone()));
        }
        // v <- (shift I - P_F) v, kept inside the free block.
        for i in 0..n {
            v[i] = if free[i] { shift * v[i] - pv[i] } else { 0.0 };
        }
        if project && !project_onto_null_a(prob, pinned, &mut v) {
            break;
        }
    }
    let (q, vec) = best?;
    // Comparable to `P`'s own scale, and far above the rounding floor of a
    // genuinely zero curvature -- the same shape `ray_certifies_unbounded`
    // uses for its own curvature test.
    (q < -1e-8 * p_scale).then_some(vec)
}

/// The rows a direction must respect: the model's equality rows, plus whatever
/// the blocker loop has pinned.
///
/// A pinned row is a row of `A_W` in the ordinary active-set sense — a bound or
/// a general row that stopped the previous walk dead and therefore belongs in
/// the working set the next search runs inside. `rows` holds them in the same
/// triplet form as `QpProblem::a`, numbered from `prob.m_eq()` up.
#[derive(Clone, Default)]
struct PinnedRows {
    rows: Vec<Triplet>,
    count: usize,
}

impl PinnedRows {
    /// A bound on `x_i`: the row `e_iᵀ d = 0`.
    fn pin_coord(&mut self, i: usize) {
        self.rows.push(Triplet::new(self.count, i, 1.0));
        self.count += 1;
    }

    /// A general inequality row `j`: the row `g_jᵀ d = 0`.
    fn pin_ineq(&mut self, prob: &QpProblem, j: usize) {
        let row = self.count;
        for t in &prob.g {
            if t.row == j {
                self.rows.push(Triplet::new(row, t.col, t.val));
            }
        }
        self.count += 1;
    }
}

/// `out = [A; W] d`, length `prob.m_eq() + pinned.count`.
fn a_mul(prob: &QpProblem, pinned: &PinnedRows, d: &[f64], out: &mut [f64]) {
    out.iter_mut().for_each(|x| *x = 0.0);
    for t in &prob.a {
        out[t.row] += t.val * d[t.col];
    }
    let off = prob.m_eq();
    for t in &pinned.rows {
        out[off + t.row] += t.val * d[t.col];
    }
}

/// `out = [A; W]ᵀ y`.
fn at_mul(prob: &QpProblem, pinned: &PinnedRows, y: &[f64], out: &mut [f64]) {
    out.iter_mut().for_each(|x| *x = 0.0);
    for t in &prob.a {
        out[t.col] += t.val * y[t.row];
    }
    let off = prob.m_eq();
    for t in &pinned.rows {
        out[t.col] += t.val * y[off + t.row];
    }
}

/// `dᵀPd / dᵀd`, or `None` when `d` is zero or the quotient is not finite.
///
/// This is the quantity [`most_negative_curvature_direction`] returns a
/// direction *for*, re-derived. Every direction the refutation screen builds
/// by transforming another one is re-checked through here before it is walked:
/// pruning and projection are both linear maps that can destroy the curvature
/// they were applied to, and a direction with no negative curvature left has
/// nothing to refute with.
fn curvature_quotient(prob: &QpProblem, d: &[f64]) -> Option<f64> {
    let nrm2 = dot(d, d);
    if !(nrm2 > 0.0) || !nrm2.is_finite() {
        return None;
    }
    let mut pd = vec![0.0; prob.n];
    prob.p_mul(d, &mut pd);
    let q = dot(d, &pd) / nrm2;
    q.is_finite().then_some(q)
}

/// Zero the components of `d` that are demonstrably power-iteration noise,
/// or `None` when there are none.
///
/// The threshold is relative to `‖d‖∞` and sits two decades above
/// `max_feasible_step`'s `1e-9 ‖d‖∞` slack, which is the whole point: a
/// component below it cannot be a real part of the direction, but it is large
/// enough to read as one to the step test and zero the step. Anything this
/// removes that mattered shows up as a lost curvature quotient at the call
/// site, and the pruned variant is dropped there.
fn prune_direction_dust(d: &[f64]) -> Option<Vec<f64>> {
    let dn = inf_norm(d);
    if !(dn > 0.0) || !dn.is_finite() {
        return None;
    }
    let floor = 1e-7 * dn;
    let out: Vec<f64> = d
        .iter()
        .map(|v| if v.abs() <= floor { 0.0 } else { *v })
        .collect();
    (out != d).then_some(out)
}

/// Conjugate gradients on the normal equations `A Aᵀ y = rhs`.
///
/// Matrix-free — two triplet passes per iteration and no factorization — so
/// this inherits [`most_negative_curvature_direction`]'s property of carrying
/// no dimension ceiling. `A` may be rank deficient: `rhs` is `A d`, hence in
/// `range(A) = range(A Aᵀ)`, so the system stays consistent and CG converges
/// to a solution of it (not the least-norm one, which does not matter — only
/// `Aᵀ y` is used, and that is unique).
fn cg_normal_equations(prob: &QpProblem, pinned: &PinnedRows, rhs: &[f64]) -> Vec<f64> {
    let m = prob.m_eq() + pinned.count;
    let n = prob.n;
    let mut y = vec![0.0; m];
    let mut r = rhs.to_vec();
    let mut p = r.clone();
    let mut rs = dot(&r, &r);
    let rs0 = rs;
    if !(rs0 > 0.0) || !rs0.is_finite() {
        return y;
    }
    let mut tmp = vec![0.0; n];
    let mut ap = vec![0.0; m];
    let max_it = (4 * m).clamp(50, 2000);
    for _ in 0..max_it {
        at_mul(prob, pinned, &p, &mut tmp);
        a_mul(prob, pinned, &tmp, &mut ap);
        let pap = dot(&p, &ap);
        // Non-positive curvature on a positive semidefinite operator means `p`
        // has run into `null(Aᵀ)` — a rank-deficient `A`. There is nothing left
        // to remove along it.
        if !(pap > 0.0) || !pap.is_finite() {
            break;
        }
        let alpha = rs / pap;
        for i in 0..m {
            y[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        let rs_new = dot(&r, &r);
        if !rs_new.is_finite() {
            break;
        }
        // Relative 1e-12 in the residual norm. The refinement loop in
        // [`project_onto_null_a`] takes it the rest of the way.
        if rs_new <= 1e-24 * rs0 {
            break;
        }
        let beta = rs_new / rs;
        for i in 0..m {
            p[i] = r[i] + beta * p[i];
        }
        rs = rs_new;
    }
    y
}

/// Project `d` onto `null(A)` in place. `false` means the projection did not
/// reach machine level, and the caller must not use `d`.
///
/// `d ← d − Aᵀ(A Aᵀ)⁺ A d`, applied repeatedly. One round is a projection up
/// to the CG solve's own error; re-projecting the *updated* `d` squares that
/// error down, so two or three rounds take a 1e-12 solve to the `1e-14 ‖d‖∞`
/// this returns `true` on. The accuracy is not decorative:
/// [`max_feasible_step`] rejects any direction with `‖A d‖∞ > 1e-9 ‖d‖∞`, so a
/// projection that stops one decade short is worth exactly as much as no
/// projection at all.
///
/// A `true` here is not a claim that the direction is useful, only that it is
/// on the affine set. The curvature it carries is re-derived separately.
fn project_onto_null_a(prob: &QpProblem, pinned: &PinnedRows, d: &mut [f64]) -> bool {
    let m = prob.m_eq() + pinned.count;
    if m == 0 {
        return true;
    }
    let n = prob.n;
    if d.len() != n || !d.iter().all(|v| v.is_finite()) {
        return false;
    }
    let mut r = vec![0.0; m];
    let mut atv = vec![0.0; n];
    for _ in 0..3 {
        let dn = inf_norm(d);
        if !(dn > 0.0) || !dn.is_finite() {
            return false;
        }
        a_mul(prob, pinned, d, &mut r);
        if r.iter().all(|v| v.abs() <= 1e-14 * dn) {
            return true;
        }
        let y = cg_normal_equations(prob, pinned, &r);
        at_mul(prob, pinned, &y, &mut atv);
        for i in 0..n {
            d[i] -= atv[i];
        }
        if !d.iter().all(|v| v.is_finite()) {
            return false;
        }
    }
    let dn = inf_norm(d);
    if !(dn > 0.0) || !dn.is_finite() {
        return false;
    }
    a_mul(prob, pinned, d, &mut r);
    r.iter().all(|v| v.abs() <= 1e-14 * dn)
}

/// How far `x` can move along `d` before leaving the feasible region, or
/// `None` when it cannot move at all (an equality row the direction does not
/// respect, or a row already tight that the direction points out of).
///
/// `Some(f64::INFINITY)` means nothing blocks the direction.
fn max_feasible_step(prob: &QpProblem, x: &[f64], d: &[f64]) -> Option<f64> {
    let n = prob.n;
    let dn = inf_norm(d);
    if !(dn > 0.0) || !dn.is_finite() {
        return None;
    }
    let slack = 1e-9 * dn;
    // Equalities must be respected exactly; there is no step along a direction
    // that moves off the affine set.
    let mut ad = vec![0.0; prob.m_eq()];
    for t in &prob.a {
        ad[t.row] += t.val * d[t.col];
    }
    if ad.iter().any(|v| v.abs() > slack) {
        return None;
    }

    let mut alpha = f64::INFINITY;
    for i in 0..n {
        let (lo, hi) = (prob.lb_of(i), prob.ub_of(i));
        if d[i] > slack && hi < crate::qp::POS_INF {
            alpha = alpha.min(((hi - x[i]) / d[i]).max(0.0));
        }
        if d[i] < -slack && lo > crate::qp::NEG_INF {
            alpha = alpha.min(((lo - x[i]) / d[i]).max(0.0));
        }
    }
    let mut gx = vec![0.0; prob.m_ineq()];
    let mut gd = vec![0.0; prob.m_ineq()];
    prob.g_mul(x, &mut gx);
    for t in &prob.g {
        gd[t.row] += t.val * d[t.col];
    }
    for j in 0..prob.m_ineq() {
        if gd[j] > slack {
            alpha = alpha.min(((prob.h[j] - gx[j]) / gd[j]).max(0.0));
        }
    }
    Some(alpha)
}

/// How far a ray `d`, `‖d‖∞ = 1`, may leave the rows and bounds, and by how much
/// at least the objective must fall along it.
pub(crate) const RAY_SLACK: f64 = 1e-7;

pub(crate) fn ray_certifies_unbounded(prob: &QpProblem, d: &[f64]) -> bool {
    if d.len() != prob.n {
        return false;
    }
    let dn = inf_norm(d);
    if !dn.is_finite() || dn == 0.0 {
        return false;
    }
    // Scale-relative slack. Deliberately looser than `tol`: the ray comes out of
    // a finite-precision null-space computation, so demanding `tol` here would
    // reject genuine certificates.
    let slack = RAY_SLACK * dn;
    // Each row's slack is additionally scaled by that row's own size when it is
    // below 1. An absolute slack makes a row with coefficients under `1e-7`
    // invisible: `1e-12·x₁ ≤ 1` passed `u = (0, 1)` as a recession direction,
    // and the bounded QP behind it was reported unbounded (found in review of
    // gh#1034). Rows of norm ≥ 1 keep the slack they had, so this only ever
    // rejects a certificate the old test accepted.
    let row_slack = |nrm: f64| slack * nrm.min(1.0);

    let mut pd = vec![0.0; prob.n];
    prob.p_mul(d, &mut pd);

    let mut ad = vec![0.0; prob.m_eq()];
    for t in &prob.a {
        ad[t.row] += t.val * d[t.col];
    }
    let a_norms = row_inf_norms(&prob.a, prob.m_eq());
    if ad
        .iter()
        .zip(&a_norms)
        .any(|(v, &nrm)| v.abs() > row_slack(nrm))
    {
        return false;
    }

    let mut gd = vec![0.0; prob.m_ineq()];
    for t in &prob.g {
        gd[t.row] += t.val * d[t.col];
    }
    let g_norms = row_inf_norms(&prob.g, prob.m_ineq());
    if gd.iter().zip(&g_norms).any(|(&v, &nrm)| v > row_slack(nrm)) {
        return false;
    }

    for (i, &di) in d.iter().enumerate() {
        if di < -slack && prob.lb_of(i) > crate::qp::NEG_INF {
            return false;
        }
        if di > slack && prob.ub_of(i) < crate::qp::POS_INF {
            return false;
        }
    }

    // `d` is a feasible recession direction. Along it,
    // `f(x + td) = f(x) + t·(Px + c)ᵀd + ½t²·dᵀPd`, so it certifies
    // unboundedness in exactly two ways.
    //
    // **Negative curvature** — `dᵀPd < 0` — sends the `t²` term to `−∞` on its
    // own, whatever the slope does. This is unreachable for a PSD `P` (and the
    // threshold below is far above the rounding floor of one), so it fires only
    // on the indefinite Hessians `solve_qp_active_set_inertia` admits; it is
    // how a nonconvex QP runs off to `−∞`, and the branch is why that entry
    // point needed no separate certificate. Measured on the *normalized* `u =
    // d/‖d‖∞` so the quantity carries the units of `P` and can be compared
    // against `P`'s own scale — the same shape as the frontend's `check_psd`
    // tolerance.
    let curvature: f64 = (0..prob.n).map(|i| d[i] * pd[i]).sum::<f64>() / (dn * dn);
    let p_scale = p_inf_scale(prob);
    if curvature < -1e-8 * p_scale {
        return true;
    }

    // **Strict descent along a zero-curvature direction.** Here the `t²` term
    // must vanish — a direction the objective curves *up* along turns back up
    // however steep its slope — so `Pd ≈ 0` is a requirement of this branch,
    // not a precondition of the whole test. With it, the directional derivative
    // `(Px + c)ᵀd` reduces to `cᵀd` independently of `x`.
    if pd.iter().any(|v| v.abs() > slack) {
        return false;
    }
    let slope: f64 = (0..prob.n).map(|i| prob.c[i] * d[i]).sum();
    slope < -slack
}

/// Do the multipliers `(y, z ≥ 0)` prove that `prob` has **no** feasible point?
///
/// # Why not the textbook Farkas test
///
/// The classic certificate for `{x : Ax = b, Gx ≤ h}` is `(y, z ≥ 0)` with
/// `Aᵀy + Gᵀz = 0` and `bᵀy + hᵀz < 0`, and that is what the IPM checks
/// ([`crate::ipm::detect_infeasibility`]). Applied to *these* multipliers it
/// rejects every genuine certificate the active-set engine produces, because of
/// where they come from: the l1-elastic phase-1 minimizes
/// `½xᵀPx + cᵀx + γ·(violation)`, so its stationarity condition is
/// `Px + c + Aᵀy + Gᵀz = 0` — the original objective is still in there, and
/// `q := Aᵀy + Gᵀz` settles at `−(Px + c)`, not at `0`. That residual does not
/// shrink as phase-1 converges; it only shrinks *relative to* `‖(y,z)‖ ∝ γ`.
/// On the two-row LP of gh #415 the relative residual is `1e-6` against a
/// `FARKAS_RESID_TOL` of `1e-10`, so the certificate — which is real — reads as
/// noise, and the engine's correct `Infeasible` verdict was thrown away as a
/// numerical failure.
///
/// # The test used instead
///
/// For **any** feasible `x` and any `(y, z ≥ 0)`, `yᵀ(Ax − b) = 0` and
/// `zᵀ(Gx − h) ≤ 0`, so
///
/// ```text
///     qᵀx  ≤  bᵀy + hᵀz  =:  v          where q := Aᵀy + Gᵀz
/// ```
///
/// A feasible `x` also lies in the box, so `qᵀx ≥ L := min_{lb ≤ x ≤ ub} qᵀx`,
/// which is separable: `L = Σᵢ min(qᵢ·lbᵢ, qᵢ·ubᵢ)`. Therefore
///
/// ```text
///     L > v   ⟹   no feasible point exists.
/// ```
///
/// This is a strict generalization of the Farkas test — with no finite bounds
/// it *is* the Farkas test (`L` is finite only if `q ≡ 0`, and then `L = 0 > v`
/// is exactly `v < 0`) — but on a boxed problem it does not merely *tolerate*
/// the `−(Px + c)` residual, it accounts for it exactly. The bound multipliers
/// `z_lb`/`z_ub` are deliberately not used: minimizing over the box is the same
/// deduction done optimally, and it cannot be thrown off by a phase-1 iterate's
/// noisy bound duals.
///
/// A variable whose *binding* side is infinite makes `L = −∞` and there is
/// nothing to deduce — unless its `qᵢ` is negligible, which is the one place
/// this falls back on [`FARKAS_RESID_TOL`]'s tolerance argument rather than an
/// exact bound — and then also on the data-relative exclusion-radius floor of
/// [`crate::ipm::FarkasMargin`], because an absolute residual tolerance alone
/// certified `1e-12·x ≤ −1` (feasible at `x = −1e12`).
///
/// Soundness is the property that matters here: a false positive is a wrong
/// verdict about the user's model, which is worse than any failure status (the
/// `DUALC1` hazard this module's docs describe). Every step above is an
/// inequality that holds for *every* feasible point, so a pass is a proof up to
/// floating point, and the `ctol` margin covers that.
fn certifies_primal_infeasible(prob: &QpProblem, y: &[f64], z: &[f64], opts: &QpOptions) -> bool {
    if y.len() != prob.m_eq() || z.len() != prob.m_ineq() {
        return false;
    }
    let dual_norm = inf_norm(y).max(inf_norm(z));
    if !dual_norm.is_finite() || dual_norm == 0.0 {
        return false;
    }
    // `z ≥ 0` is what makes `zᵀ(Gx − h) ≤ 0`; without it there is no deduction.
    let ctol = opts.infeas_tol;
    if z.iter().any(|&zi| zi < -ctol * dual_norm) {
        return false;
    }

    let mut q = vec![0.0; prob.n]; // q = Aᵀy + Gᵀz
    prob.at_mul(y, &mut q);
    prob.gt_mul(z, &mut q);
    let v = dot(&prob.b, y) + dot(&prob.h, z); // v = bᵀy + hᵀz
    if !v.is_finite() {
        return false;
    }

    // L = min over the box of qᵀx, separably.
    let resid_slack = FARKAS_RESID_TOL * dual_norm;
    let mut l = 0.0_f64;
    // Largest `|qᵢ|` waved through on an unbounded side, and `Σ|qᵢ·boundᵢ|`
    // over the bounded terms of `L` (for the margin test below).
    let mut skipped = 0.0_f64;
    let mut l_abs = 0.0_f64;
    for (i, &qi) in q.iter().enumerate() {
        if !qi.is_finite() {
            return false;
        }
        if qi == 0.0 {
            continue;
        }
        // The minimizing corner: push `xᵢ` to its lower bound when `qᵢ > 0`, to
        // its upper bound when `qᵢ < 0`.
        let bound = if qi > 0.0 {
            prob.lb_of(i)
        } else {
            prob.ub_of(i)
        };
        if bound > crate::qp::NEG_INF && bound < crate::qp::POS_INF {
            l += qi * bound;
            l_abs += (qi * bound).abs();
        } else if qi.abs() > resid_slack {
            return false; // qᵀx is unbounded below on the box — no deduction
        } else {
            skipped = skipped.max(qi.abs());
        }
    }
    if !l.is_finite() {
        return false;
    }

    // Margin against floating-point noise, relative to the magnitudes actually
    // compared. Scaling by `dual_norm` as well keeps a certificate whose two
    // sides are both ~0 next to huge multipliers from passing on rounding.
    let mag = dual_norm.max(v.abs()).max(l.abs());
    if l - v <= ctol * mag {
        return false;
    }

    // The waved-through `qᵢ` are where this stops being exact: a feasible `x`
    // needs `Σ_free qᵢxᵢ ≤ v − L < 0`, i.e. `‖x_free‖₁ ≥ (L − v)/skipped` —
    // which excludes feasible points only out to that radius, and an absolute
    // `FARKAS_RESID_TOL` puts no data-relative floor under it. `1e-12·x ≤ −1`
    // (feasible at `x = −1e12`) passed here off the simplex phase-1's `z = 1`.
    // Hold the radius to the same data-relative floor as the IPM's Farkas
    // test ([`crate::ipm::FarkasMargin`]); with no box, `L = 0` and this *is*
    // that test.
    if skipped > 0.0 {
        let margin = crate::ipm::FarkasMargin::new(
            l - v,
            crate::ipm::farkas_rhs_magnitude(prob, y, z) + l_abs,
            skipped,
            inf_norm(&crate::ipm::farkas_column_magnitudes(prob, y, z)),
        );
        if !margin.decisive() {
            return false;
        }
    }
    true
}

/// Iteration budget for the active-set engine.
///
/// The engine's own default is a flat 200, which is the IPM's budget and the
/// wrong shape for this method: an interior-point iteration count is nearly
/// independent of problem size, whereas an active-set method needs roughly one
/// iteration per active-set change, so its count grows with `n + m`. On the
/// Maros-Mészáros set the flat cap was the single largest failure class —
/// `DUALC1` (n = 9, m = 215) exhausts it and then solves *exactly*, in one
/// outer iteration, once the budget is raised.
///
/// An explicit user `max_iter` always wins; otherwise scale with the problem
/// and keep 200 as a floor for tiny instances.
fn active_set_iter_budget(opts: &QpOptions, n: usize, m: usize) -> u32 {
    const PER_DIM: usize = 10;
    if opts.max_iter != crate::ipm::DEFAULT_MAX_ITER {
        // User set it explicitly — respect it.
        return opts.max_iter.min(u32::MAX as usize) as u32;
    }
    let scaled = n.saturating_add(m).saturating_mul(PER_DIM);
    scaled.clamp(200, 200_000) as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ipm::solve_qp_ipm;
    use crate::qp::CROSSED_BOX_TOL;
    use crate::qp::{POS_INF, Triplet};
    use pounce_feral::FeralSolverInterface;

    fn backend() -> Box<dyn SparseSymLinearSolverInterface> {
        Box::new(FeralSolverInterface::new())
    }

    /// `min (x₀−3)² + (x₁−2)²  s.t.  x₀ + x₁ ≤ 4`, written in `½xᵀPx + cᵀx`
    /// form (`P = 2I`, `c = (−6, −4)`, constant 13 dropped).
    ///
    /// Unconstrained optimum `(3, 2)` violates the row, so it binds and the
    /// solution is the projection onto `x₀ + x₁ = 4`: `x* = (2.5, 1.5)`,
    /// objective `−12.5`. Stationarity `Px + c + Gᵀz = 0` gives
    /// `(−1, −1) + z(1, 1) = 0 ⇒ z = 1`, which pins the **dual sign**: a
    /// flipped transform would clamp `z` to 0.
    thread_local! {
        /// Test-only: how long `solve_translated` sleeps between building
        /// the simplex seed and starting the active-set solve, standing in
        /// for a seed that spends part of the budget.
        pub(super) static AFTER_SEED_DELAY: std::cell::Cell<std::time::Duration> =
            const { std::cell::Cell::new(std::time::Duration::ZERO) };
    }

    /// A FERAL backend that sleeps on every solve, so a QP that is handed
    /// time keeps using it.
    struct Slow(pounce_feral::FeralSolverInterface);

    impl SparseSymLinearSolverInterface for Slow {
        fn initialize_structure(
            &mut self,
            dim: pounce_common::types::Index,
            nonzeros: pounce_common::types::Index,
            ia: &[pounce_common::types::Index],
            ja: &[pounce_common::types::Index],
        ) -> pounce_linsol::ESymSolverStatus {
            self.0.initialize_structure(dim, nonzeros, ia, ja)
        }
        fn values_array_mut(&mut self) -> &mut [f64] {
            self.0.values_array_mut()
        }
        #[allow(clippy::too_many_arguments)]
        fn multi_solve(
            &mut self,
            new_matrix: bool,
            ia: &[pounce_common::types::Index],
            ja: &[pounce_common::types::Index],
            nrhs: pounce_common::types::Index,
            rhs_vals: &mut [f64],
            check_neg_evals: bool,
            number_of_neg_evals: pounce_common::types::Index,
        ) -> pounce_linsol::ESymSolverStatus {
            std::thread::sleep(std::time::Duration::from_millis(15));
            self.0.multi_solve(
                new_matrix,
                ia,
                ja,
                nrhs,
                rhs_vals,
                check_neg_evals,
                number_of_neg_evals,
            )
        }
        fn number_of_neg_evals(&self) -> pounce_common::types::Index {
            self.0.number_of_neg_evals()
        }
        fn increase_quality(&mut self) -> bool {
            self.0.increase_quality()
        }
        fn provides_inertia(&self) -> bool {
            self.0.provides_inertia()
        }
        fn matrix_format(&self) -> pounce_linsol::EMatrixFormat {
            self.0.matrix_format()
        }
    }

    /// gh#1061: `max_wall_time` covers the simplex seed *and* the
    /// active-set solve after it. The solve's budget was snapshotted before
    /// the seed ran, and `pounce-qp` starts its own clock when the solve
    /// begins, so it got the whole budget again — NETLIB `gen` stopped at 61
    /// s for a 30 s limit. Here the "seed" spends the entire 200 ms budget,
    /// so the solve must stop at once; before the fix it ran a fresh 200 ms
    /// on a backend that needs far more (15 ms a solve).
    #[test]
    fn the_active_set_solve_gets_what_the_seed_left_of_the_budget() {
        let n = 30;
        let rows = 60;
        let mut g = Vec::new();
        for i in 0..rows {
            for j in 0..n {
                let v = (((i * 31 + j * 17) % 23) as f64 - 11.0) / 11.0;
                if v.abs() > 0.3 {
                    g.push(Triplet::new(i, j, v));
                }
            }
        }
        let prob = QpProblem {
            n,
            p_lower: (0..n).map(|j| Triplet::new(j, j, 1.0)).collect(),
            c: (0..n).map(|j| -(((j * 13) % 7) as f64) - 1.0).collect(),
            a: vec![],
            b: vec![],
            g,
            h: (0..rows).map(|i| 1.0 + (i % 3) as f64).collect(),
            lb: vec![-10.0; n],
            ub: vec![10.0; n],
        };
        let budget = std::time::Duration::from_millis(200);
        let opts = QpOptions {
            time_limit: Some(budget),
            ..QpOptions::default()
        };
        AFTER_SEED_DELAY.with(|d| d.set(budget));
        let started = std::time::Instant::now();
        let sol = solve_qp_active_set(
            &prob,
            &opts,
            &ActiveSetOverrides::default(),
            &mut || -> Box<dyn SparseSymLinearSolverInterface> {
                Box::new(Slow(pounce_feral::FeralSolverInterface::new()))
            },
        );
        let elapsed = started.elapsed();
        AFTER_SEED_DELAY.with(|d| d.set(std::time::Duration::ZERO));
        assert_eq!(sol.status, QpStatus::TimeLimit);
        // The fixed path is the 200 ms "seed" plus a solve that stops at its
        // first deadline check; the old one is the seed plus a fresh 200 ms.
        assert!(
            elapsed < budget.mul_f64(1.6),
            "a {budget:?} budget took {elapsed:?}"
        );
    }

    fn projection_qp() -> QpProblem {
        QpProblem {
            n: 2,
            p_lower: vec![Triplet::new(0, 0, 2.0), Triplet::new(1, 1, 2.0)],
            c: vec![-6.0, -4.0],
            a: vec![],
            b: vec![],
            g: vec![Triplet::new(0, 0, 1.0), Triplet::new(0, 1, 1.0)],
            h: vec![4.0],
            lb: vec![],
            ub: vec![],
        }
    }

    // ---- gh #786: indefinite Hessians on `solve_qp_active_set_inertia` ----

    /// `min ½xᵀPx + cᵀx` over `[−1, 1]²` with `P = diag(−2, 1)`,
    /// `c = (0.5, −0.5)` — separable, so the exact answer is arithmetic.
    ///
    /// * `x₀`: `−x₀² + 0.5x₀` is **concave**, so its minimum over `[−1, 1]` is
    ///   at an endpoint — `−1.5` at `x₀ = −1`, against `−0.5` at `x₀ = +1`.
    ///   Both are local minima; only the first is global.
    /// * `x₁`: `0.5x₁² − 0.5x₁` is convex with an interior minimum
    ///   `−0.125` at `x₁ = 0.5`.
    ///
    /// So `f* = −1.625` at `(−1, 0.5)`, and the *other* local minimum is
    /// `−0.625` at `(1, 0.5)`. Asserting the global value is what makes this a
    /// test rather than a smoke check: a solver that treats the concave
    /// coordinate's interior stationary point `x₀ = 0.25` as an answer reports
    /// `−0.0625 − 0.125`, and one that simply lands on the nearer bound
    /// reports `−0.625`.
    fn indefinite_box_qp() -> QpProblem {
        QpProblem {
            n: 2,
            p_lower: vec![Triplet::new(0, 0, -2.0), Triplet::new(1, 1, 1.0)],
            c: vec![0.5, -0.5],
            a: vec![],
            b: vec![],
            g: vec![],
            h: vec![],
            lb: vec![-1.0, -1.0],
            ub: vec![1.0, 1.0],
        }
    }

    #[test]
    fn indefinite_hessian_solves_on_the_inertia_entry_point() {
        let prob = indefinite_box_qp();
        let mut mk = backend;
        let sol = solve_qp_active_set_inertia(
            &prob,
            &QpOptions::default(),
            &ActiveSetOverrides::default(),
            HessianInertia::Indefinite,
            &mut mk,
        );
        assert_eq!(sol.status, QpStatus::Optimal, "x = {:?}", sol.x);
        assert!(
            (sol.obj - (-1.625)).abs() < 1e-8,
            "expected the global optimum −1.625, got {} at {:?}",
            sol.obj,
            sol.x
        );
        assert!((sol.x[0] - (-1.0)).abs() < 1e-8, "x = {:?}", sol.x);
        assert!((sol.x[1] - 0.5).abs() < 1e-8, "x = {:?}", sol.x);
    }

    /// The claim the caller makes is the *only* difference between the two
    /// entry points on the same data, and `solve_qp_active_set` is documented
    /// to be the convex one. Pinned so the delegation cannot quietly become a
    /// pass-through of something else.
    #[test]
    fn the_plain_entry_point_is_the_psd_claim() {
        let prob = projection_qp();
        let (mut mk_a, mut mk_b) = (backend, backend);
        let plain = solve_qp_active_set(
            &prob,
            &QpOptions::default(),
            &ActiveSetOverrides::default(),
            &mut mk_a,
        );
        let claimed = solve_qp_active_set_inertia(
            &prob,
            &QpOptions::default(),
            &ActiveSetOverrides::default(),
            HessianInertia::Psd,
            &mut mk_b,
        );
        assert_eq!(plain.status, claimed.status);
        assert_eq!(plain.iters, claimed.iters);
        assert_eq!(plain.x, claimed.x);
    }

    /// A nonconvex QP that really is unbounded below, and the *only* reason it
    /// is: `min −x₀²` over `x₀ ≥ 0` has no descent at the origin (`c = 0`, so
    /// `cᵀd = 0`), it has negative curvature. The pre-gh#786 certificate
    /// required `Pd ≈ 0` before it would look at anything else, so this ray was
    /// rejected and the verdict fell back to the point.
    #[test]
    fn negative_curvature_certifies_unboundedness() {
        let prob = QpProblem {
            n: 1,
            p_lower: vec![Triplet::new(0, 0, -2.0)],
            c: vec![0.0],
            a: vec![],
            b: vec![],
            g: vec![],
            h: vec![],
            lb: vec![0.0],
            ub: vec![POS_INF],
        };
        assert!(
            ray_certifies_unbounded(&prob, &[1.0]),
            "a feasible recession direction of negative curvature is a proof"
        );
        // …and the branch does not fire without the recession half: `d = −1`
        // walks straight out of the box.
        assert!(!ray_certifies_unbounded(&prob, &[-1.0]));
    }

    /// The negative-curvature branch must stay unreachable on a PSD `P`, or it
    /// would hand a *convex* QP a false unboundedness verdict — the failure
    /// mode `verify_status` re-derives every certificate to avoid. `d = (1, 0)`
    /// here is a genuine recession direction of the feasible set (`x₀` is
    /// unbounded above) with zero slope and **positive** curvature: the
    /// objective turns back up along it.
    #[test]
    fn positive_curvature_along_a_recession_direction_is_not_a_proof() {
        let prob = QpProblem {
            n: 2,
            p_lower: vec![Triplet::new(0, 0, 2.0), Triplet::new(1, 1, 2.0)],
            c: vec![0.0, 0.0],
            a: vec![],
            b: vec![],
            g: vec![],
            h: vec![],
            lb: vec![0.0, 0.0],
            ub: vec![POS_INF, POS_INF],
        };
        assert!(!ray_certifies_unbounded(&prob, &[1.0, 0.0]));
        // The zero-curvature/strict-descent branch is untouched: drop the
        // curvature in `x₀` and give the objective a downhill slope there.
        let flat = QpProblem {
            p_lower: vec![Triplet::new(1, 1, 2.0)],
            c: vec![-1.0, 0.0],
            ..prob.clone()
        };
        assert!(ray_certifies_unbounded(&flat, &[1.0, 0.0]));
    }

    #[test]
    fn analytic_qp_primal_dual_and_sign() {
        let prob = projection_qp();
        let mut mk = backend;
        let sol = solve_qp_active_set(
            &prob,
            &QpOptions::default(),
            &ActiveSetOverrides::default(),
            &mut mk,
        );

        assert_eq!(sol.status, QpStatus::Optimal, "status");
        assert!((sol.x[0] - 2.5).abs() < 1e-8, "x0 = {}", sol.x[0]);
        assert!((sol.x[1] - 1.5).abs() < 1e-8, "x1 = {}", sol.x[1]);
        assert!((sol.obj + 12.5).abs() < 1e-8, "obj = {}", sol.obj);
        // The sign check: z must be +1, not 0 and not −1.
        assert!(sol.z[0] >= -1e-12, "z must be >= 0: {}", sol.z[0]);
        assert!((sol.z[0] - 1.0).abs() < 1e-7, "z0 = {} (sign!)", sol.z[0]);
    }

    /// The Hessian **off-diagonal** path: `p_lower` stores each pair once and
    /// both forms mirror it implicitly, so a translation that dropped or
    /// double-counted the mirror would change the matrix. Cross-checked
    /// against the IPM on the same problem — the two engines must agree.
    ///
    /// `P = [[2, 1], [1, 2]]`, `c = (−4, −5)`, `x₀ + x₁ ≤ 3`. Stationarity
    /// `Px = −c` gives `x* = (1, 2)` exactly, with `xᵀPx = 14` and
    /// `cᵀx = −14`, so `obj = 7 − 14 = −7`. Getting the mirror wrong changes
    /// `P` and moves `x*` well outside these tolerances.
    ///
    /// Note the optimum sits *exactly on* `x₀ + x₁ = 3`. That is deliberate —
    /// it is the degenerate boundary case — but it means the IPM, which
    /// approaches from the interior, stops a few `1e−5` short while the
    /// active-set engine lands on the vertex exactly. So the analytic values
    /// are asserted tightly and the IPM cross-check is only asked to agree to
    /// interior-point accuracy.
    #[test]
    fn off_diagonal_hessian_matches_ipm() {
        let prob = QpProblem {
            n: 2,
            p_lower: vec![
                Triplet::new(0, 0, 2.0),
                Triplet::new(1, 0, 1.0), // the off-diagonal, stored once
                Triplet::new(1, 1, 2.0),
            ],
            c: vec![-4.0, -5.0],
            a: vec![],
            b: vec![],
            g: vec![Triplet::new(0, 0, 1.0), Triplet::new(0, 1, 1.0)],
            h: vec![3.0],
            lb: vec![],
            ub: vec![],
        };
        let mut mk = backend;
        let asol = solve_qp_active_set(
            &prob,
            &QpOptions::default(),
            &ActiveSetOverrides::default(),
            &mut mk,
        );
        let isol = solve_qp_ipm(&prob, &QpOptions::default(), backend);

        assert_eq!(asol.status, QpStatus::Optimal);
        assert_eq!(isol.status, QpStatus::Optimal);

        // Analytic optimum — tight, and the real test of the mirror.
        assert!((asol.x[0] - 1.0).abs() < 1e-9, "x0 = {}", asol.x[0]);
        assert!((asol.x[1] - 2.0).abs() < 1e-9, "x1 = {}", asol.x[1]);
        assert!((asol.obj + 7.0).abs() < 1e-9, "obj = {}", asol.obj);

        // Cross-check: the IPM must land on the same point, to its own accuracy.
        for i in 0..2 {
            assert!(
                (asol.x[i] - isol.x[i]).abs() < 1e-4,
                "x{i}: active-set {} vs ipm {}",
                asol.x[i],
                isol.x[i]
            );
        }
        assert!(
            (asol.obj - isol.obj).abs() < 1e-6,
            "obj: active-set {} vs ipm {}",
            asol.obj,
            isol.obj
        );
    }

    /// Equality rows and variable bounds both translate, and the bound
    /// multipliers land in the right sign slot.
    /// `min ½(x₀² + x₁²)  s.t.  x₀ + x₁ = 2,  x₀ ≥ 1.5`.
    /// Optimum `(1.5, 0.5)` — the bound binds.
    #[test]
    fn equality_and_bounds_match_ipm() {
        let prob = QpProblem {
            n: 2,
            p_lower: vec![Triplet::new(0, 0, 1.0), Triplet::new(1, 1, 1.0)],
            c: vec![0.0, 0.0],
            a: vec![Triplet::new(0, 0, 1.0), Triplet::new(0, 1, 1.0)],
            b: vec![2.0],
            g: vec![],
            h: vec![],
            lb: vec![1.5, crate::qp::NEG_INF],
            ub: vec![],
        };
        let mut mk = backend;
        let asol = solve_qp_active_set(
            &prob,
            &QpOptions::default(),
            &ActiveSetOverrides::default(),
            &mut mk,
        );

        assert_eq!(asol.status, QpStatus::Optimal, "status");
        assert!((asol.x[0] - 1.5).abs() < 1e-7, "x0 = {}", asol.x[0]);
        assert!((asol.x[1] - 0.5).abs() < 1e-7, "x1 = {}", asol.x[1]);
        // Lower bound binds ⇒ its multiplier is the positive one.
        assert!(asol.z_lb[0] >= -1e-12, "z_lb must be >= 0");
        assert!(asol.z_ub[0] >= -1e-12, "z_ub must be >= 0");

        let isol = solve_qp_ipm(&prob, &QpOptions::default(), backend);
        assert!(
            (asol.obj - isol.obj).abs() < 1e-6,
            "obj: active-set {} vs ipm {}",
            asol.obj,
            isol.obj
        );
    }

    /// One row `−x ≤ −rhs` (i.e. `x ≥ rhs`) on a single variable in `[0, 10]`.
    /// Infeasible exactly when `rhs > 10`, and infeasible *because of the box* —
    /// the row alone is satisfiable, so the classic zero-residual Farkas test
    /// has nothing to say here and only the box minimization can decide it.
    fn one_row_vs_box(rhs: f64) -> QpProblem {
        QpProblem {
            n: 1,
            p_lower: vec![],
            c: vec![1.0],
            a: vec![],
            b: vec![],
            g: vec![Triplet::new(0, 0, -1.0)],
            h: vec![-rhs],
            lb: vec![0.0],
            ub: vec![10.0],
        }
    }

    /// The box minimization must be evaluated at the corner that *minimizes*
    /// `qᵀx`, and getting that backwards certifies feasible problems as
    /// infeasible. `x ≥ 5` with `x ≤ 10` is plainly satisfiable; the multiplier
    /// `z = 1` gives `q = (−1)` and `v = −5`, so the true bound
    /// `L = q·ub = −10` correctly fails `L > v`, whereas the wrong corner
    /// (`q·lb = 0`) would "prove" a feasible problem empty.
    #[test]
    fn box_minimum_is_taken_at_the_minimizing_corner() {
        assert!(
            !certifies_primal_infeasible(&one_row_vs_box(5.0), &[], &[1.0], &QpOptions::default()),
            "x ≥ 5, x ≤ 10 is feasible — no certificate may be accepted"
        );
    }

    /// The same shape pushed past the box: `x ≥ 15` with `x ≤ 10` is empty, and
    /// `L = −10 > v = −15` proves it.
    #[test]
    fn box_only_infeasibility_is_certified() {
        assert!(certifies_primal_infeasible(
            &one_row_vs_box(15.0),
            &[],
            &[1.0],
            &QpOptions::default()
        ));
    }

    /// A feasible QP whose feasible set is the single point `{0}` — every row
    /// active, no interior, multipliers wildly non-unique (the #282 hazard in
    /// miniature). Elastic-scale multipliers on it produce `q = 0` and `v = 0`:
    /// no strict descent, so no certificate. A false positive here would be a
    /// wrong statement about the user's model.
    #[test]
    fn spurious_certificate_on_feasible_qp_is_rejected() {
        let prob = QpProblem {
            n: 2,
            p_lower: vec![Triplet::new(0, 0, 1.0), Triplet::new(1, 1, 1.0)],
            c: vec![-1.0, -1.0],
            a: vec![],
            b: vec![],
            g: vec![
                Triplet::new(0, 0, 1.0),
                Triplet::new(1, 0, -1.0),
                Triplet::new(2, 1, 1.0),
                Triplet::new(3, 1, -1.0),
            ],
            h: vec![0.0; 4],
            lb: vec![],
            ub: vec![],
        };
        assert!(!certifies_primal_infeasible(
            &prob,
            &[],
            &[1e6, 1e6, 1e6, 1e6],
            &QpOptions::default()
        ));
    }

    /// gh #415's multipliers, verbatim from the engine: `z = (999999, 1e6)` on
    /// `x₀ + x₁ ≤ 1` / `x₀ + x₁ ≥ 3`. They leave `q = (−1, −1) = −c`, a
    /// *relative* residual of `1e−6` against a `FARKAS_RESID_TOL` of `1e−10`,
    /// so the textbook Farkas test rejects them — which is how a certified
    /// infeasibility became `NumericalFailure`. With the box `[0, 10]²` the
    /// residual is accounted for exactly (`L = −20 > v = −2000001`).
    ///
    /// Delete the box and the same multipliers must stop being a proof: that is
    /// not a regression but the reason [`feasibility_probe`] exists.
    #[test]
    fn box_accounts_for_the_objective_residual_the_farkas_test_rejects() {
        let boxed = QpProblem {
            n: 2,
            p_lower: vec![],
            c: vec![1.0, 1.0],
            a: vec![],
            b: vec![],
            g: vec![
                Triplet::new(0, 0, 1.0),
                Triplet::new(0, 1, 1.0),
                Triplet::new(1, 0, -1.0),
                Triplet::new(1, 1, -1.0),
            ],
            h: vec![1.0, -3.0],
            lb: vec![0.0, 0.0],
            ub: vec![10.0, 10.0],
        };
        let z = [999_999.0, 1_000_000.0];
        assert!(
            certifies_primal_infeasible(&boxed, &[], &z, &QpOptions::default()),
            "the box makes these multipliers a proof"
        );

        let free = QpProblem {
            lb: vec![],
            ub: vec![],
            ..boxed
        };
        assert!(
            !certifies_primal_infeasible(&free, &[], &z, &QpOptions::default()),
            "without a box the residual is unaccounted for — must not be trusted"
        );
    }

    /// A free column's residual below `FARKAS_RESID_TOL` used to be waved
    /// through unconditionally, so `1e-12·x ≤ −1` — feasible at `x = −1e12` —
    /// was certified off the simplex phase-1's `z = 1` (`q = 1e-12`,
    /// `v = −1`). Its exclusion radius is `1×` the data scale; it must not
    /// pass. On the infeasible `x0 + x1 ≤ −1`, `−x0 − x1 ≤ 0` the exact ray
    /// (`q = 0`, nothing skipped) and a slightly inexact one
    /// (`z = (1, 1−1e-11)`: skipped `|q| = 1e-11`, radius `2e11`) must.
    #[test]
    fn skipped_free_residual_needs_a_data_relative_margin() {
        let opts = QpOptions::default();
        let one_row = QpProblem {
            n: 1,
            p_lower: vec![],
            c: vec![0.0],
            a: vec![],
            b: vec![],
            g: vec![Triplet::new(0, 0, 1e-12)],
            h: vec![-1.0],
            lb: vec![],
            ub: vec![],
        };
        assert!(!certifies_primal_infeasible(&one_row, &[], &[1.0], &opts));

        let two_row = |eps: f64| QpProblem {
            n: 2,
            p_lower: vec![],
            c: vec![0.0, 0.0],
            a: vec![],
            b: vec![],
            g: vec![
                Triplet::new(0, 0, 1.0),
                Triplet::new(0, 1, 1.0),
                Triplet::new(1, 0, -1.0),
                Triplet::new(1, 1, -(1.0 - eps)),
            ],
            h: vec![-1.0, 0.0],
            lb: vec![],
            ub: vec![],
        };
        assert!(certifies_primal_infeasible(
            &two_row(0.0),
            &[],
            &[1.0, 1.0],
            &opts
        ));
        assert!(certifies_primal_infeasible(
            &two_row(0.0),
            &[],
            &[1.0, 1.0 - 1e-11],
            &opts
        ));
        // The reproducer's regime: skipped residual 1e-11 against column
        // magnitude 2e-8 is radius 2e3 < 1e4.
        let scaled = QpProblem {
            g: two_row(5e-4)
                .g
                .into_iter()
                .map(|t| Triplet::new(t.row, t.col, t.val * 2e-8))
                .collect(),
            ..two_row(5e-4)
        };
        assert!(!certifies_primal_infeasible(
            &scaled,
            &[],
            &[1.0, 1.0],
            &opts
        ));
    }

    /// The budget scales with `n + m` instead of sitting at the IPM's flat
    /// 200, and an explicit user setting still wins.
    #[test]
    fn iteration_budget_scales_and_respects_user() {
        let d = QpOptions::default();
        assert_eq!(d.max_iter, 200, "test assumes the IPM default is 200");
        // Tiny problem keeps the floor.
        assert_eq!(active_set_iter_budget(&d, 2, 1), 200);
        // DUALC1's shape (n=9, m=215) must clear the flat 200 that broke it.
        assert!(
            active_set_iter_budget(&d, 9, 215) > 200,
            "budget must scale past the flat cap for DUALC1's shape"
        );
        // Explicit user value wins.
        let u = QpOptions {
            max_iter: 37,
            ..QpOptions::default()
        };
        assert_eq!(active_set_iter_budget(&u, 9, 215), 37);
    }

    /// **Singular Hessian with general inequality rows** — the geometry that
    /// exposed the seeding contract. `P = diag(0, 1)` has no curvature along
    /// `x₀`, so the reduced Hessian is singular unless the working set pins
    /// that direction. Handed a feasible point with a *cold* working set the
    /// engine sees no active rows, finds zero curvature along a feasible
    /// descent direction, and certifies a spurious unbounded ray; the working
    /// set has to come from the simplex basis for this to solve.
    ///
    /// `min ½x₁² − 2x₀ − x₁  s.t.  x₀ + x₁ ≤ 2,  x₀ ≤ 1.5,  x ≥ 0`.
    /// Both rows bind at `x* = (1.5, 0.5)`: stationarity
    /// `(−2, x₁−1) + z₀(1,1) + z₁(1,0) = 0` gives `z₀ = 0.5, z₁ = 1.5 ≥ 0`,
    /// and `obj = 0.125 − 3 − 0.5 = −3.375`.
    #[test]
    fn singular_hessian_with_inequalities_solves() {
        let prob = QpProblem {
            n: 2,
            p_lower: vec![Triplet::new(1, 1, 1.0)], // P = diag(0, 1)
            c: vec![-2.0, -1.0],
            a: vec![],
            b: vec![],
            g: vec![
                Triplet::new(0, 0, 1.0),
                Triplet::new(0, 1, 1.0),
                Triplet::new(1, 0, 1.0),
            ],
            h: vec![2.0, 1.5],
            lb: vec![0.0, 0.0],
            ub: vec![],
        };
        let mut mk = backend;
        let sol = solve_qp_active_set(
            &prob,
            &QpOptions::default(),
            &ActiveSetOverrides::default(),
            &mut mk,
        );

        assert_eq!(sol.status, QpStatus::Optimal, "status");
        assert!((sol.x[0] - 1.5).abs() < 1e-7, "x0 = {}", sol.x[0]);
        assert!((sol.x[1] - 0.5).abs() < 1e-7, "x1 = {}", sol.x[1]);
        assert!((sol.obj + 3.375).abs() < 1e-7, "obj = {}", sol.obj);

        let isol = solve_qp_ipm(&prob, &QpOptions::default(), backend);
        assert!(
            (sol.obj - isol.obj).abs() < 1e-6,
            "obj: active-set {} vs ipm {}",
            sol.obj,
            isol.obj
        );
    }

    /// `min ½x² s.t. lb ≤ x ≤ ub`, solved by both engines. Returns
    /// `(active-set, ipm)` so the two can be held to the same answer.
    fn boxed_scalar(lb: f64, ub: f64) -> (QpSolution, QpSolution) {
        let prob = QpProblem {
            n: 1,
            p_lower: vec![Triplet::new(0, 0, 1.0)],
            c: vec![0.0],
            a: vec![],
            b: vec![],
            g: vec![],
            h: vec![],
            lb: vec![lb],
            ub: vec![ub],
        };
        let mut mk = backend;
        let asol = solve_qp_active_set(
            &prob,
            &QpOptions::default(),
            &ActiveSetOverrides::default(),
            &mut mk,
        );
        let isol = solve_qp_ipm(&prob, &QpOptions::default(), backend);
        (asol, isol)
    }

    /// gh #491: a **reversed** box (`lb > ub`) is `PrimalInfeasible`, not a
    /// panic — and the two engines must agree on it.
    ///
    /// Before the fix the engine's `validate` rejected `xl > xu` outright, so
    /// both the first attempt and the Ruiz retry returned `NumericalFailure`
    /// and the last-resort simplex-seeded attempt ran — where the seed was
    /// clamped into the inverted interval and `f64::clamp` panicked with
    /// `min > max`. Through the Python bindings that became an uncatchable
    /// `pyo3_runtime.PanicException`, so this test would have *aborted* the
    /// test binary rather than failed an assertion.
    #[test]
    fn reversed_box_is_primal_infeasible_not_a_panic() {
        for (lb, ub) in [
            (1.0, 0.0),
            (5.0, 3.0),
            (0.0, -1e-6),
            (-1.0, -1e3),
            // The band the IPM used to resolve neither way, returning
            // `NumericalFailure` at a `NaN` iterate: wider than the tolerated
            // crossing, narrower than what its arithmetic could certify.
            (0.0, -1e-8),
            (0.0, -1e-7),
        ] {
            let (asol, isol) = boxed_scalar(lb, ub);
            assert_eq!(
                asol.status,
                QpStatus::PrimalInfeasible,
                "active-set on lb={lb} ub={ub}"
            );
            assert_eq!(
                isol.status,
                QpStatus::PrimalInfeasible,
                "ipm on lb={lb} ub={ub}"
            );
        }
    }

    /// The screen must not swallow the adjacent well-formed boxes: `lb == ub`
    /// is a fixed variable, and `±∞` on the absent side is the ordinary
    /// one-sided encoding. Both are feasible and must still solve.
    #[test]
    fn well_formed_boxes_are_untouched_by_the_screen() {
        let (asol, isol) = boxed_scalar(2.0, 2.0);
        assert_eq!(asol.status, QpStatus::Optimal, "active-set on lb == ub");
        assert_eq!(isol.status, QpStatus::Optimal, "ipm on lb == ub");
        assert!((asol.x[0] - 2.0).abs() < 1e-8, "x = {}", asol.x[0]);

        let (asol, isol) = boxed_scalar(f64::NEG_INFINITY, f64::INFINITY);
        assert_eq!(asol.status, QpStatus::Optimal, "active-set on a free var");
        assert_eq!(isol.status, QpStatus::Optimal, "ipm on a free var");
        assert!(asol.x[0].abs() < 1e-8, "x = {}", asol.x[0]);
    }

    /// A crossing no wider than [`crate::qp::CROSSED_BOX_TOL`] is a tolerance
    /// artifact — presolve's bound tightening can hand a driver a reduced
    /// problem carrying one, having already ruled it tolerable — so it is
    /// repaired to a fixed variable at the box midpoint rather than called
    /// infeasible.
    ///
    /// That is also where the IPM's own iteration landed on this input before
    /// the screen existed (it converged to the midpoint and reported
    /// `Optimal`), so the repair preserves its answer rather than replacing
    /// it. Both engines are checked: the property a user comparing `method=`
    /// observes is that they agree.
    #[test]
    fn hairline_crossing_is_repaired_not_rejected() {
        for gap in [1e-14, 1e-12, 1e-10, CROSSED_BOX_TOL] {
            let (asol, isol) = boxed_scalar(0.0, -gap);
            assert_eq!(asol.status, QpStatus::Optimal, "active-set on gap={gap:e}");
            assert_eq!(isol.status, QpStatus::Optimal, "ipm on gap={gap:e}");
            // Midpoint of the crossed box, to well inside the crossing itself.
            assert!(
                (asol.x[0] + 0.5 * gap).abs() <= gap,
                "x = {} for gap={gap:e}",
                asol.x[0]
            );
        }
    }

    /// The reversed box reached through an `n > 1` problem with real
    /// constraints, so the screen is exercised where the engine would otherwise
    /// have work to do. Only one variable is reversed; the rest of the box is
    /// ordinary.
    #[test]
    fn reversed_box_on_one_variable_of_many() {
        let prob = QpProblem {
            lb: vec![0.0, 1.0],
            ub: vec![10.0, 0.0], // variable 1 is reversed
            ..projection_qp()
        };
        let mut mk = backend;
        let sol = solve_qp_active_set(
            &prob,
            &QpOptions::default(),
            &ActiveSetOverrides::default(),
            &mut mk,
        );
        assert_eq!(sol.status, QpStatus::PrimalInfeasible);
        assert_eq!(sol.x.len(), prob.n, "x is returned at full length");
    }

    /// The impossible-bound class (gh #295) reaches the same verdict on this
    /// path. The IPM screens it at every entry point; before this the
    /// active-set driver screened it nowhere, so the raw Rust caller and the
    /// CLI's `qp-active-set` route got whatever the engine happened to do.
    #[test]
    fn impossible_bounds_are_primal_infeasible_on_the_active_set_path() {
        for (lb, ub) in [
            (f64::INFINITY, f64::INFINITY),
            (f64::NEG_INFINITY, f64::NEG_INFINITY),
        ] {
            let (asol, isol) = boxed_scalar(lb, ub);
            assert_eq!(
                asol.status,
                QpStatus::PrimalInfeasible,
                "active-set on lb={lb} ub={ub}"
            );
            assert_eq!(isol.status, QpStatus::PrimalInfeasible, "ipm");
        }
    }

    /// The exact optimum of [`projection_qp`], as a solution the engine could
    /// have been holding when it stopped.
    fn projection_optimum() -> QpSolution {
        QpSolution {
            status: QpStatus::Optimal,
            x: vec![2.5, 1.5],
            y: vec![],
            z: vec![1.0],
            z_lb: vec![0.0; 2],
            z_ub: vec![0.0; 2],
            obj: -12.5,
            iters: 0,
            iterates: Vec::new(),
        }
    }

    /// A cancelled solve is verified, not discarded.
    ///
    /// `verify_status` re-derives the KKT error against the original problem
    /// for every engine status, so the point an engine happens to be holding
    /// when it stops decides the verdict. Before this, `TimeLimit` alone
    /// skipped that check: the identical point was reported `Optimal` when the
    /// engine ran out of *iterations* and thrown away when it ran out of
    /// *seconds*. Which budget expired is not a fact about the user's problem.
    #[test]
    fn a_cancelled_solve_still_gets_its_kkt_point_verified() {
        let prob = projection_qp();
        let opts = QpOptions::default();
        let sol = projection_optimum();

        assert_eq!(
            verify_status(
                ActiveSetStatus::TimeLimit,
                None,
                SecondOrderVerdict::NotChecked,
                &sol,
                &prob,
                &opts
            ),
            QpStatus::Optimal,
            "an optimal point does not stop being optimal because the clock ran out"
        );
        // The iteration cap has always been salvaged this way; the two budgets
        // must now reach the same verdict on the same point.
        assert_eq!(
            verify_status(
                ActiveSetStatus::MaxIter,
                None,
                SecondOrderVerdict::NotChecked,
                &sol,
                &prob,
                &opts
            ),
            verify_status(
                ActiveSetStatus::TimeLimit,
                None,
                SecondOrderVerdict::NotChecked,
                &sol,
                &prob,
                &opts
            ),
            "the two budgets must agree on an identical point"
        );
    }

    /// The other half: salvage is earned, not assumed. A cancelled solve that
    /// really was nowhere near the answer still reports `TimeLimit`.
    #[test]
    fn a_cancelled_solve_far_from_optimal_is_still_a_time_limit() {
        let prob = projection_qp();
        let opts = QpOptions::default();
        let sol = QpSolution {
            x: vec![0.0, 0.0],
            z: vec![0.0],
            obj: 0.0,
            ..projection_optimum()
        };

        assert_eq!(
            verify_status(
                ActiveSetStatus::TimeLimit,
                None,
                SecondOrderVerdict::NotChecked,
                &sol,
                &prob,
                &opts
            ),
            QpStatus::TimeLimit
        );
    }

    /// `min ½K‖x‖² − K(x₀+x₁)  s.t.  x₀ + x₁ ≤ 1` — the gh #641 minimal case.
    /// The row binds, so by symmetry `x* = (½, ½)`, `obj* = −0.75K`, and
    /// stationarity `Kx − K + z(1,1) = 0` gives `z = K/2`.
    fn scaled_projection_qp(k: f64) -> QpProblem {
        QpProblem {
            n: 2,
            p_lower: vec![Triplet::new(0, 0, k), Triplet::new(1, 1, k)],
            c: vec![-k, -k],
            a: vec![],
            b: vec![],
            g: vec![Triplet::new(0, 0, 1.0), Triplet::new(0, 1, 1.0)],
            h: vec![1.0],
            lb: vec![],
            ub: vec![],
        }
    }

    fn scaled_projection_point(k: f64, x: [f64; 2]) -> QpSolution {
        let obj = 0.5 * k * (x[0] * x[0] + x[1] * x[1]) - k * (x[0] + x[1]);
        QpSolution {
            status: QpStatus::Optimal,
            x: x.to_vec(),
            y: vec![],
            z: vec![k / 2.0],
            z_lb: vec![0.0; 2],
            z_ub: vec![0.0; 2],
            obj,
            iters: 0,
            iterates: Vec::new(),
        }
    }

    /// gh #641: the scale-relative arm only ever *relaxes*, and only where the
    /// absolute test is unreachable. Below the crossover the tight absolute test
    /// must still govern, so a point whose residual sits between `tol` and
    /// `1e3·tol` on a moderately-scaled QP stays `OptimalInaccurate` — the arm
    /// must not quietly promote every near-miss to a clean `Optimal`.
    #[test]
    fn moderate_scale_keeps_the_absolute_test() {
        let prob = projection_qp();
        let opts = QpOptions::default();
        // Perturb `x` off the optimum by enough to put the KKT error inside the
        // reduced-accuracy band (‖P‖ = 2, so the stationarity residual is 2δ).
        let sol = QpSolution {
            x: vec![2.5 + 5e-8, 1.5],
            ..projection_optimum()
        };
        let err = sol.kkt_residuals(&prob).kkt_error();
        assert!(
            err > opts.tol && err <= reduced_accuracy_band(opts.tol),
            "test setup: {err:.3e} must land in the acceptable band"
        );
        assert_eq!(
            adjudicated_kkt_error(&prob, &sol, opts.tol, opts.obj_constant),
            err,
            "below the crossover the absolute residual must be used unchanged"
        );
        assert_eq!(
            verify_status(
                ActiveSetStatus::Optimal,
                None,
                SecondOrderVerdict::NotChecked,
                &sol,
                &prob,
                &opts
            ),
            QpStatus::OptimalInaccurate
        );
    }

    /// gh #641: above the crossover the arm opens, and an *exactly* optimal
    /// point — whose absolute residual cannot go below the `‖z‖·‖data‖·ε`
    /// complementarity floor — is certified `Optimal` rather than demoted.
    ///
    /// The point is the exact optimum's nearest representable neighbour (one ulp
    /// out in `x₀`), which is what the engine actually returns: `0.5` itself is
    /// representable and lands the residual at a clean zero, so testing that
    /// would test nothing. One ulp of `x` is `K·ε` of stationarity — `1.1e−4`
    /// here — which is the whole defect: no iterate can do better, and the
    /// absolute test rejects all of them.
    #[test]
    fn large_scale_exact_optimum_is_certified_optimal() {
        let k = 1e12;
        let prob = scaled_projection_qp(k);
        let opts = QpOptions::default();
        let sol = scaled_projection_point(k, [0.5 + f64::EPSILON / 2.0, 0.5]);
        assert!(
            sol.kkt_residuals(&prob).kkt_error() > reduced_accuracy_band(opts.tol),
            "test setup: the absolute residual must be outside every band"
        );
        assert_eq!(
            verify_status(
                ActiveSetStatus::Optimal,
                None,
                SecondOrderVerdict::NotChecked,
                &sol,
                &prob,
                &opts
            ),
            QpStatus::Optimal
        );
    }

    /// The safety half of gh #641: relaxing the *measure* must not relax the
    /// *verdict*. A point that is genuinely not optimal — here one that violates
    /// the binding row outright — is rejected at the same scale where the arm is
    /// open, so the fix cannot manufacture a success out of a wrong answer.
    #[test]
    fn large_scale_wrong_point_is_still_rejected() {
        let k = 1e10;
        let prob = scaled_projection_qp(k);
        let opts = QpOptions::default();
        // Both components at 1: primal-infeasible (x₀+x₁ = 2 > 1) and far from
        // stationary. Its *relative* residual is O(1), not merely above `tol`.
        let sol = scaled_projection_point(k, [1.0, 1.0]);
        assert!(
            adjudicated_kkt_error(&prob, &sol, opts.tol, opts.obj_constant)
                > reduced_accuracy_band(opts.tol),
            "a non-optimal point must not be rescued by the scale-relative arm"
        );
        assert_eq!(
            verify_status(
                ActiveSetStatus::Optimal,
                None,
                SecondOrderVerdict::NotChecked,
                &sol,
                &prob,
                &opts
            ),
            QpStatus::NumericalFailure
        );
    }

    /// gh #641, the sharp edge of the fix: primal feasibility is **not** relaxed
    /// to the relative measure, however large the problem.
    ///
    /// The point below is stationary and exactly complementary — its only defect
    /// is that it violates a constraint row by `7.8e−3`. Because that row's
    /// coefficients are `1e6`, the violation is a mere `7.8e−9` *relative to the
    /// row*, so an equilibrated relative primal residual waves it through. That
    /// is not a hypothetical: an earlier draft of this fix normalized all three
    /// terms and turned the `scaled_feasible_a` CLI fixture from an exact solve
    /// into `Optimal` printed beside a visible constraint violation, because
    /// accepting the unscaled attempt skipped the equilibrated retry that
    /// actually solves it.
    #[test]
    fn primal_feasibility_is_never_relaxed() {
        const K: f64 = 1e10; // objective scale — opens the relative arm
        const R: f64 = 1e6; // row scale — hides the violation if normalized
        const GAP: f64 = 7.8e-9; // x₀'s true distance from the candidate point

        // `min ½K‖x‖² − K(x₀+x₁)  s.t.  R·x₀ ≤ R(1 − GAP)`. The unconstrained
        // minimizer is `(1, 1)`; the row binds just short of it.
        let prob = QpProblem {
            n: 2,
            p_lower: vec![Triplet::new(0, 0, K), Triplet::new(1, 1, K)],
            c: vec![-K, -K],
            a: vec![],
            b: vec![],
            g: vec![Triplet::new(0, 0, R)],
            h: vec![R * (1.0 - GAP)],
            lb: vec![],
            ub: vec![],
        };
        // The *unconstrained* minimizer, offered with a zero multiplier: exactly
        // stationary, exactly complementary, and infeasible.
        let sol = QpSolution {
            status: QpStatus::Optimal,
            x: vec![1.0, 1.0],
            y: vec![],
            z: vec![0.0],
            z_lb: vec![0.0; 2],
            z_ub: vec![0.0; 2],
            obj: -K,
            iters: 0,
            iterates: Vec::new(),
        };

        let res = sol.kkt_residuals(&prob);
        let opts = QpOptions::default();
        assert!(
            res.dual_infeasibility <= opts.tol && res.complementarity <= opts.tol,
            "test setup: only the primal term may be at fault ({res:?})"
        );
        assert!(
            res.primal_infeasibility > reduced_accuracy_band(opts.tol),
            "test setup: the violation must be plainly outside every band"
        );
        // The trap: measured relatively, this violation looks converged.
        assert!(
            crate::ipm::equilibrated_kkt_rel_parts(&prob, &sol, opts.obj_constant)
                .primal_infeasibility
                <= opts.tol,
            "test setup: a relative primal residual would accept this point"
        );

        assert_eq!(
            verify_status(
                ActiveSetStatus::Optimal,
                None,
                SecondOrderVerdict::NotChecked,
                &sol,
                &prob,
                &opts
            ),
            QpStatus::NumericalFailure,
            "a constraint violation is a constraint violation at any scale"
        );
    }

    /// gh#1034 (review of the fix): the scaled retry's re-verification reaches
    /// the constrained projection too. `reverify_after_unscale` sees only the
    /// iterate the scaled solve ran off along; here that is the ray the engine
    /// stopped with on each adversary instance, captured from the driver
    /// (`(x, ray)` handed to `recession_rescue`). On each, the ray as it
    /// stands and its `null(P)` projection are both rejected, so only the
    /// constrained stage can re-earn the verdict; the boxed twin, which is
    /// bounded, must not get one.
    #[test]
    fn reverify_after_unscale_reaches_the_constrained_projection() {
        const INF: f64 = f64::INFINITY;
        fn lower(p: &[&[f64]]) -> Vec<Triplet> {
            let mut t = Vec::new();
            for (i, row) in p.iter().enumerate() {
                for (j, &v) in row.iter().enumerate().take(i + 1) {
                    if v != 0.0 {
                        t.push(Triplet::new(i, j, v));
                    }
                }
            }
            t
        }
        // Instance A of tests/issue1034_singular_qp_active_set_rows.rs.
        let a = QpProblem {
            n: 4,
            p_lower: lower(&[
                &[13., 9., 10., -2.],
                &[9., 9., 6., -6.],
                &[10., 6., 8., 0.],
                &[-2., -6., 0., 8.],
            ]),
            c: vec![1., 1., 0., 3.],
            a: vec![],
            b: vec![],
            g: vec![],
            h: vec![],
            lb: vec![-INF; 4],
            ub: vec![INF, INF, 0., INF],
        };
        let ray_a = vec![
            76744175.17646222,
            -127906958.93751454,
            0.0,
            -76744175.68809012,
        ];
        // Instance B: an equality row, an inequality row, `x₁ ≤ 4`.
        let b = QpProblem {
            n: 3,
            p_lower: lower(&[&[4., 6., -6.], &[6., 9., -9.], &[-6., -9., 9.]]),
            c: vec![4., 2., 0.],
            a: vec![
                Triplet::new(0, 0, 2.),
                Triplet::new(0, 1, -3.),
                Triplet::new(0, 2, 3.),
            ],
            b: vec![-14.],
            g: vec![
                Triplet::new(0, 0, -1.),
                Triplet::new(0, 1, 2.),
                Triplet::new(0, 2, 2.),
            ],
            h: vec![1.],
            lb: vec![-INF; 3],
            ub: vec![INF, 4., INF],
        };
        let ray_b = vec![0.031249985675963543, -99999991.60443582, -99999991.62526916];

        let opts = QpOptions::default();
        for (name, prob, x) in [("A", &a, &ray_a), ("B", &b, &ray_b)] {
            let mut mk = backend;
            assert!(
                !recession_ray_certifies(prob, x)
                    && null_p_projection_rescue(prob, &[x.as_slice()], &mut mk).is_none(),
                "{name}: an earlier stage reaches this input, so it does not test stage 2"
            );
            for scaled in [
                QpStatus::NumericalFailure,
                QpStatus::IterationLimit,
                QpStatus::DualInfeasible,
            ] {
                let mut sol = empty_solution(prob.n, prob.m_eq(), prob.m_ineq(), scaled);
                sol.x = x.clone();
                let st = reverify_after_unscale(scaled, &mut sol, prob, &opts, &mut mk);
                assert_eq!(st, QpStatus::DualInfeasible, "{name}, scaled {scaled:?}");
                assert!(
                    recession_ray_certifies(prob, &sol.x),
                    "{name}, scaled {scaled:?}: reported x is not a certified ray: {:?}",
                    sol.x
                );
            }

            // The bounded twin: every variable boxed at 10.
            let mut boxed = prob.clone();
            boxed.lb = vec![-10.0; prob.n];
            boxed.ub = prob.ub.iter().map(|&u| u.min(10.0)).collect();
            for scaled in [QpStatus::NumericalFailure, QpStatus::DualInfeasible] {
                let mut sol = empty_solution(boxed.n, boxed.m_eq(), boxed.m_ineq(), scaled);
                sol.x = x.clone();
                let st = reverify_after_unscale(scaled, &mut sol, &boxed, &opts, &mut mk);
                assert_ne!(
                    st,
                    QpStatus::DualInfeasible,
                    "{name} boxed, scaled {scaled:?}: a ray was invented for a bounded QP"
                );
            }
        }
    }

    /// Review of PR #1363: a deadline must not erase a verdict
    /// (`ipm::mark_timed_out`), so cleaning past the deadline still judges
    /// its first round. The genuine ray (the mirror cone `x₁ − ε·x₀ ≤ 1`,
    /// which leaves nothing) survives with the deadline already passed. The
    /// wedge's ray (`x₁ + ε·x₀ ≤ 1`), which needs a second round once the row
    /// is held and `x₁` is pushed below its bound, is not judged clean,
    /// with or without a deadline.
    #[test]
    fn cleaning_past_the_deadline_keeps_a_genuine_ray_and_drops_the_wedge() {
        let lp = |sign: f64| QpProblem {
            n: 2,
            p_lower: vec![],
            c: vec![-1.0, 0.0],
            a: vec![],
            b: vec![],
            g: vec![Triplet::new(0, 1, 1.0), Triplet::new(0, 0, sign * 1e-8)],
            h: vec![1.0],
            lb: vec![0.0, 0.0],
            ub: vec![POS_INF, POS_INF],
        };
        let d = [1.0, 0.0];
        let mut mk = backend;
        let past = |f: &mut dyn FnMut() -> bool| {
            crate::deadline::with_deadline(Some(std::time::Duration::ZERO), || {
                assert!(crate::deadline::expired());
                f()
            })
        };
        assert!(ray_survives_cleaning(&lp(-1.0), &d, &mut mk));
        assert!(
            past(&mut || ray_survives_cleaning(&lp(-1.0), &d, &mut mk)),
            "a genuine ray lost its verdict to the deadline"
        );
        assert!(!ray_survives_cleaning(&lp(1.0), &d, &mut mk));
        assert!(!past(&mut || ray_survives_cleaning(&lp(1.0), &d, &mut mk)));
    }
}
