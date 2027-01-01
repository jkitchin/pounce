//! Primal-dual interior-point driver for convex QP.
//!
//! Infeasible-start primal-dual path-following with **Mehrotra
//! predictor-corrector** (adaptive centering σ = (μ_aff/μ)³ plus the
//! second-order `Δs∘Δz` term) and fraction-to-boundary step control.
//! Predictor and corrector share one factorization per iteration. The
//! homogeneous self-dual embedding (for clean infeasibility detection
//! and a self-starting iterate) is the remaining Phase 3 piece and slots
//! into this same scaffolding.
//!
//! On bound/inequality-constrained convex QPs this reaches the solution
//! in materially fewer interior-point iterations than routing the same
//! problem through the NLP filter-IPM — see
//! `crates/pounce-cli/tests/qp_vs_nlp_iterations.rs` (≈41% fewer at
//! n=50), the check behind the plan's 30–50% claim.
//!
//! ## Method
//!
//! For the standard-form QP (see [`crate::qp`]) with slacks `s ≥ 0` on
//! the inequalities (`Gx + s = h`) and multipliers `y` (equality),
//! `z ≥ 0` (inequality), the KKT conditions are
//!
//! ```text
//!   P x + c + Aᵀ y + Gᵀ z = 0      (stationarity, r_d)
//!   A x − b              = 0       (r_p)
//!   G x + s − h          = 0       (r_g)
//!   s ∘ z                = 0       (complementarity)
//! ```
//!
//! Each iteration solves the symmetric indefinite Newton system
//!
//! ```text
//!   ⎡ P+δI   Aᵀ      Gᵀ        ⎤ ⎡dx⎤   ⎡ −r_d            ⎤
//!   ⎢ A      −δI     0         ⎥ ⎢dy⎥ = ⎢ −r_p            ⎥
//!   ⎣ G      0    −(S⊘Z)−δI    ⎦ ⎣dz⎦   ⎣ −r_g + r_c ⊘ z  ⎦
//! ```
//!
//! (with `ds` recovered from `dz`) through the shared
//! [`pounce_linsol::Factorization`]. The tiny static regularization `δ`
//! makes the system quasi-definite so the LDLᵀ has a well-defined
//! inertia; because convergence is tested on the *unregularized*
//! residuals, the fixed point is the true QP solution — `δ` only
//! perturbs the search direction.
//!
//! The cone-specific pieces (`μ`, the `S⊘Z` scaling diagonal, the
//! complementarity residual, `ds` recovery, and the fraction-to-boundary
//! step) all route through the [`Cone`](crate::cones::Cone) trait so
//! that Phases 4–6 extend rather than rewrite this driver.

use crate::cones::{CompositeCone, Cone, ConeBlock, ConeSpec};
use crate::correctors;
use crate::debug::{ConvexDebugState, fire};
use crate::qp::{
    BoxScreen, QpIterate, QpProblem, QpResiduals, QpSolution, QpStatus, screen_variable_box,
};
use crate::units::{NOTHING, Units};
use pounce_common::debug::{Checkpoint, DebugAction, DebugHook};
use pounce_common::types::{Index, Number};
use pounce_linsol::{Factorization, SparseSymLinearSolverInterface};
use std::collections::BTreeMap;
use std::time::Duration;

/// Tolerance on the **residual** of an infeasibility/unboundedness
/// certificate's defining equation (`‖Aᵀy+Gᵀz‖` for a Farkas pair,
/// `‖Px‖,‖Ax‖,‖Gx‖` for a recession ray), relative to the certificate's own
/// magnitude. Deliberately far tighter than [`QpOptions::infeas_tol`] (the
/// certificate-*value*/cone-membership tolerance): a genuine certificate
/// drives this residual to ~machine precision, whereas a *feasible* problem's
/// best approximate certificate floors at `∝ 1/‖x*‖` and must be rejected.
/// See [`detect_infeasibility_with`] for the full derivation (regression: a
/// feasible large-`‖x*‖` QP — POWELL20 — was declared primal-infeasible when
/// this shared `infeas_tol`).
pub(crate) const FARKAS_RESID_TOL: f64 = 1e-10;

/// Tolerance on the **normalized directional curvature** `dᵀPd / ‖d‖²` of a
/// candidate recession ray `d`. A convex QP recedes along `d` (objective
/// `−∞`) iff the curvature along `d` is exactly zero *and* `cᵀd < 0`; the
/// dual-infeasibility certificate accepts `d` only when the per-unit curvature
/// `dᵀPd/‖d‖²` (an eigenvalue-scale, `‖d‖`-invariant quantity — a diverging
/// iterate cannot inflate it) is below this floor.
///
/// The floor separates two regimes that a genuine unbounded solve and a bounded
/// tiny-curvature solve fall cleanly on either side of. A **bounded** problem
/// floors the normalized curvature at its smallest genuine directional
/// eigenvalue: `1e-12` for `P = diag(1e6, 1e-12)` (gh #293), `1e-16` for the
/// gh #273 unit case `P = 1e-16`. A **genuine recession** drives it toward zero
/// — exactly `0` for an LP or an axis-aligned null block, and, for a singular
/// `P` whose curved variable is pinned to a bound as the null variable
/// diverges, `~1e-140` and shrinking (the curved component decays like the
/// barrier parameter while `‖d‖` grows). The threshold sits many orders below
/// every real eigenvalue that must be rejected (`< 1e-16`) yet enormously above
/// the vanishing curvature of a true recession, so the two never collide.
/// Deliberately below machine epsilon: any direction this flat is
/// indistinguishable from `null(P)` at double precision, and — per gh #293 P0 —
/// a missed certification degrades to a safe `IterationLimit`, never a wrong
/// `DualInfeasible` on a bounded problem. See [`detect_infeasibility_with`].
const RECESSION_CURV_TOL: f64 = 1e-20;

/// Hard ceiling on any fraction-to-boundary parameter the adaptive rule
/// produces (see [`QpOptions::tau_max`]), and the default of that option.
/// Strictly below 1 so an accepted step always leaves the iterate in the
/// *open* cone: at τ = 1 exactly, a blocking component lands on `sᵢ = 0` /
/// `zᵢ = 0`, and the next iteration's `sᵢ/zᵢ` scaling and `ds` recovery
/// divide by it. The gap is far below any tolerance the solve converges to,
/// so this costs nothing in progress.
const TAU_CEIL: f64 = 1.0 - 1e-12;

/// The corrector's fraction-to-boundary parameter for **orthant** blocks:
/// the Mehrotra tail `τ = clamp(1 − μ, tau, tau_max)`.
///
/// As μ → 0 this approaches 1 and the corrector takes essentially the full
/// Newton step, which is what makes a warm start pay off in Newton steps
/// rather than in a logarithm of the perturbation (gh #417). Far from the
/// solution (μ ≥ 1 − `tau`, and on badly-scaled data where μ is large) it
/// reduces to the static `opts.tau`, so early iterations are unchanged.
fn adaptive_tau(mu: f64, opts: &QpOptions) -> f64 {
    // `tau` wins if a caller sets an inverted pair (`tau_max < tau`), which is
    // how the static behaviour is requested (`tau_max == tau`).
    let hi = opts.tau_max.min(TAU_CEIL).max(opts.tau);
    (1.0 - mu).clamp(opts.tau, hi)
}

/// Options for the QP interior-point solve.
#[derive(Debug, Clone, Copy)]
pub struct QpOptions {
    /// Solve-wide wall-clock budget. Retries, fallback engines, and crossover
    /// share one monotonic deadline. An in-flight backend factorization is not
    /// interrupted, so expiration may overshoot by one such operation.
    pub time_limit: Option<Duration>,
    /// Convergence tolerance on the max KKT residual and duality measure.
    pub tol: f64,
    /// Maximum iterations.
    pub max_iter: usize,
    /// Fraction-to-boundary parameter τ ∈ (0, 1) — the **floor** of the
    /// adaptive rule described on [`Self::tau_max`], and the flat value used
    /// everywhere that rule does not apply (the predictor step, every
    /// non-orthant cone block, and the HSDE driver). (The centering parameter
    /// σ is computed adaptively by the Mehrotra predictor; it is not an
    /// option.)
    pub tau: f64,
    /// Ceiling of the **adaptive** fraction-to-boundary rule
    /// `τ = clamp(1 − μ, tau, tau_max)`, applied by the direct (non-HSDE)
    /// driver to the corrector step on nonnegative-orthant blocks only.
    ///
    /// A static τ caps every step at a fixed fraction of the distance to the
    /// boundary, so μ and the residuals fall by a fixed factor per iteration
    /// (~20× at τ = 0.95) *regardless of how good the starting point is*. The
    /// iteration count is then `log₁/₍₁₋τ₎(μ₀/tol)` and a warm start can only
    /// lower μ₀ — it buys a logarithm of the perturbation rather than the one
    /// or two Newton steps a nearby problem deserves. Letting τ → 1 as μ → 0
    /// (the standard Mehrotra tail) restores the near-full step: on the
    /// warm-start QP families this cuts warm iterations 35–60% (gh #417) with
    /// cold counts untouched, since cold solves run HSDE.
    ///
    /// Scoped deliberately:
    /// * **orthant blocks only** — τ → 1 on a second-order or PSD block drives
    ///   the iterate onto a curved boundary its NT scaling cannot survive, and
    ///   costs the direct driver ~60% of the SOC instances it solves. See
    ///   [`CompositeCone::max_step_split`].
    /// * **corrector only** — the predictor's step lengths feed Mehrotra's
    ///   σ = (μ_aff/μ)³ heuristic, which is calibrated against a static τ.
    /// * **direct driver only** — the HSDE loop's step is also limited by the
    ///   τ/κ ray, so the same idea needs its own study there.
    ///
    /// Default `1 − 1e-12`: effectively "τ → 1" while keeping the iterate
    /// strictly inside the cone, so a block can never land exactly on the
    /// boundary and produce a division by a zero `zᵢ`. Set `tau_max == tau` to
    /// restore the old static-τ behaviour exactly.
    pub tau_max: f64,
    /// Static KKT regularization δ. Added on the (block) diagonal to make
    /// the reduced KKT system quasi-definite, so the LDLᵀ has a stable,
    /// well-defined inertia. Because convergence is tested on the
    /// *unregularized* residuals, δ only perturbs the search direction — but
    /// with a full Newton step it also floors the achievable primal residual
    /// at `δ·‖dy‖`. On badly-scaled NETLIB LPs the equality multipliers grow
    /// large (`adlittle`: `‖dy‖ ≈ 4e8`), so a too-large δ freezes `inf_pr`
    /// above the tolerance and the IPM stalls to its iteration cap. The
    /// default is sized small enough to clear that floor on such instances
    /// while still keeping the factorization quasi-definite (see [`Default`]).
    pub reg: f64,
    /// Relative tolerance for the *value* and cone-membership parts of an
    /// infeasibility/unboundedness certificate (`bᵀy+hᵀz < 0`, `z ∈ K*`),
    /// taken relative to the certificate's own magnitude. The certificate's
    /// *residual* (its defining equation `Aᵀy+Gᵀz = 0`, or `Px=Ax=Gx=0` for a
    /// recession ray) is held to the far tighter [`FARKAS_RESID_TOL`] instead:
    /// a genuine certificate drives the residual to ~machine precision, while
    /// a feasible problem's best approximate certificate only reaches a floor
    /// `∝ 1/‖x*‖`. Splitting the two is what keeps a status backed by a real
    /// proof — `IterationLimit` is the fallback when no certificate verifies.
    pub infeas_tol: f64,
    /// Use the homogeneous self-dual embedding driver ([`crate::hsde`]) rather
    /// than the infeasible-start primal–dual method. HSDE self-starts, produces
    /// infeasibility/unboundedness certificates natively, and stays stable on
    /// badly-conditioned problems where the infeasible-start method diverges
    /// (its duality measure blows up — e.g. NETLIB `nl`, where the direct path
    /// runs `mu` to ~1e11 and trips a spurious `NumericalFailure`, while HSDE
    /// converges). It is also the substrate for the non-symmetric cones
    /// (exp/power). This matches Clarabel/ECOS/SCS, which embed precisely for
    /// that robustness. **Default `true`.**
    ///
    /// HSDE does not (yet) exploit warm starts or reuse an external
    /// factorization, so the advanced performance paths — [`QpWarmStart`] and
    /// the build-once [`QpFactorization`] handle — set this `false` to opt back
    /// into the direct solver, which they require. Their callers are doing
    /// *nearby reoptimization* (a known-solvable neighborhood), where the
    /// direct path's fragility is not a concern.
    ///
    /// With `false` on a PSD-carrying problem, [`solve_socp_ipm`] retries a
    /// direct solve that ends without a full answer through HSDE once (gh
    /// #226) — the direct driver is known-weak on boundary-degenerate PSD
    /// optima, where the embedding stays well-conditioned.
    pub use_hsde: bool,
    /// Collect a per-iteration convergence trace into
    /// [`crate::QpSolution::iterates`]. Off by default so a normal solve has
    /// no recording overhead; turn on when a solve report or benchmark
    /// harness wants the per-iteration history. Default `false`.
    pub collect_iterates: bool,
    /// Ruiz-equilibrate the problem data before solving (see
    /// [`crate::equilibrate`]). A conditioning aid for the **direct**
    /// infeasible-start IPM, which factorizes the raw KKT system and is fragile
    /// on badly-scaled data. It is applied only when [`Self::use_hsde`] is
    /// `false` (the direct one-shot path and the warm-start path); the default
    /// HSDE driver skips it, conditioning the system internally through its
    /// per-cone NT scaling. Applied only on the LP/QP orthant entry points
    /// ([`solve_qp_ipm`] / [`solve_qp_ipm_warm`]), where per-row scaling
    /// preserves the cone; the SOCP/conic driver never equilibrates, since
    /// per-row scaling is unsound for non-orthant cones. Default `true`.
    pub equilibrate: bool,
    /// A constant added to `½xᵀPx + cᵀx` to obtain the objective the **caller**
    /// reports. Default `0.0`.
    ///
    /// [`QpProblem`] models the quadratic form only, so a model whose objective
    /// carries a degree-0 term hands the solver an objective displaced by that
    /// term. Least-squares objectives — `Σ(xᵢ − aᵢ)²`, constant `Σaᵢ²` — are the
    /// common case, and the displacement is unbounded: on the
    /// `scaled_feasible_a` fixture the caller's optimum is `0` while the
    /// solver's is `−5.0e11`.
    ///
    /// That matters because the scale-relative stopping test
    /// ([`crate::hsde::relative_stop_permitted`]) normalizes the duality gap by
    /// the objective *magnitude*, the standard convention. Under a large
    /// displacement that magnitude is a property of the constant and not of the
    /// solution, so `tol`-relative becomes a blanket `tol·|constant|` absolute
    /// slack on the gap: HSDE certified `Optimal` on `scaled_feasible_a` at a
    /// caller-visible objective of `236.85` — `4.7e-10` relative in *its* metric
    /// and 100% wrong in the caller's (gh #689). Told the constant, the same
    /// solve normalizes by the objective the caller actually reads and runs on
    /// to the true optimum.
    ///
    /// **Purely a convergence-test normalizer.** It never enters the KKT
    /// system, the search direction, the duals, or [`QpSolution::obj`] (which
    /// stays the quadratic form's own value, as before — the caller adds the
    /// constant back exactly as it always did). A wrong or missing value can
    /// therefore only make the gap test tighter or looser, never unsound; `0.0`
    /// — the default, and what every caller that does not set it gets — is the
    /// tightest choice and reproduces the historical test whenever the true
    /// constant is small next to the objective.
    pub obj_constant: f64,
    /// Run the LP-crossover phase ([`crate::crossover`]) after the interior-
    /// point solve. For a **pure LP** (`P = 0`), crossover pivots the near-
    /// optimal interior iterate to an *exact* optimal vertex basis — with the
    /// revised simplex (`crate::simplex`) first, and the active-set engine
    /// ([`pounce_qp`]) as a bridge when the simplex breaks down or its vertex
    /// is declined. This closes the gap on degenerate LPs (NETLIB GEN family),
    /// where strict complementarity fails, the fraction-to-boundary step
    /// collapses, and a pure IPM cannot certify the vertex to `tol` — exactly
    /// the IPM-then-crossover pairing every commercial LP solver uses
    /// (Andersen & Ye 1996). It is a strict, **never-regress** refinement: the
    /// purified vertex is returned only when it is feasible and its KKT error
    /// does not exceed the interior iterate's. A no-op for genuine QPs
    /// (`P ≠ 0`) and for the warm-start / debug entry points.
    ///
    /// **Default `false` — opt-in.** Most crossovers settle in the simplex in
    /// milliseconds. One whose vertex the gate declines goes on to the bridge,
    /// which may make up to 1000 working-set changes per solve before keeping
    /// the interior answer — about 2 s on NETLIB SHARE1B. The LP suite has not
    /// been re-measured with crossover on since the simplex engine replaced
    /// the bridge as the primary path, so it stays an explicit choice — CLI
    /// `qp_crossover=yes`, or this field.
    pub crossover: bool,
    /// Maximum Gondzio multiple centrality correctors per iteration, on
    /// **nonnegative-orthant** blocks only (see [`crate::correctors`]). `0`
    /// disables them.
    ///
    /// Each corrector is one extra back-solve through the factorization the
    /// iteration already paid for — never a refactorization — and is kept only
    /// if it lengthens the fraction-to-boundary step. It is the standard answer
    /// to an iterate whose steps are *accepted but short*: the products `sᵢzᵢ`
    /// have spread out, the blocking component stops the step far from the
    /// boundary, and re-centering the spread-out products buys back the step
    /// length that poor centrality took away.
    ///
    /// Both symmetric drivers honour this: the HSDE loop, which has had the
    /// scheme since the NETLIB GEN degenerate-face work, and the direct
    /// `run_ipm`, which gained it in gh #588. Default 3 — Gondzio's own
    /// recommendation and the value the HSDE driver has always used, so the
    /// default leaves that driver bit-for-bit unchanged.
    pub gondzio_max_corr: usize,
    /// Eliminate the single-column rows of nonnegative-orthant blocks —
    /// every expanded variable bound, and any singleton inequality — from
    /// the factored KKT, carrying each as a diagonal term on its column
    /// instead (gh#1243). Exact: the Newton step and the inertia verdict are
    /// those of the full system, and refinement residuals are still measured
    /// on it. What changes is the matrix handed to the factorization, which
    /// on a bounded LP loses one row per finite bound. Default `true`;
    /// `false` factors the full augmented system, as before gh#1243.
    ///
    /// Read by the drivers that use the shared KKT assembly: the symmetric
    /// HSDE and the direct interior-point loop. The nonsymmetric-cone HSDE
    /// assembles its own KKT and does not eliminate. The reusable
    /// [`QpFactorization`] ignores this and always factors the full system;
    /// see its docs for why.
    pub kkt_row_elim: bool,
    /// Eliminate the columns of `x` as well, and factor the normal equations
    /// `A H⁻¹ Aᵀ` on the rows (gh#1407). See [`KktColElim`]. Read by the
    /// symmetric HSDE only.
    pub kkt_col_elim: KktColElim,
}

/// Whether the HSDE factors its KKT system on the rows alone
/// ([`QpOptions::kkt_col_elim`]).
///
/// The step and the inertia test are the augmented system's in every mode,
/// and a solve on which the smaller system breaks down goes back to the
/// augmented one for the rest of its iterations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KktColElim {
    /// When the model has many more columns than rows and the smaller
    /// matrix is estimated to be cheaper.
    #[default]
    Auto,
    /// Whenever some column can be eliminated, short of the work cap. For
    /// testing.
    Yes,
    /// Never: factor the augmented system.
    No,
}

/// `max_iter` unless the caller sets it.
pub(crate) const DEFAULT_MAX_ITER: usize = 200;

impl QpOptions {
    /// `max_iter` for another solve of the same problem after `spent`
    /// iterations, `None` if there is none left. One the caller set is for all
    /// solves together; the default is for each of them.
    pub(crate) fn iterations_left(&self, spent: usize) -> Option<usize> {
        match self.max_iter {
            DEFAULT_MAX_ITER => Some(DEFAULT_MAX_ITER),
            set => set.checked_sub(spent).filter(|left| *left > 0),
        }
    }
}

impl Default for QpOptions {
    fn default() -> Self {
        QpOptions {
            time_limit: None,
            tol: 1e-8,
            max_iter: DEFAULT_MAX_ITER,
            tau: 0.95,
            tau_max: TAU_CEIL,
            // δ = 1e-10: small enough that the primal-residual floor δ·‖dy‖
            // clears `tol` even when the equality duals are large (badly
            // scaled NETLIB LPs such as `adlittle`, which stalls at the cap
            // with δ = 1e-8 but converges in ~57 iters here), yet still
            // strictly positive so the reduced KKT stays quasi-definite for a
            // stable LDLᵀ inertia. The whole 1e-9‥1e-11 band converges the
            // LP/QP benchmark suites; 1e-10 is centered in it.
            reg: 1e-10,
            infeas_tol: 1e-7,
            use_hsde: true,
            collect_iterates: false,
            equilibrate: true,
            obj_constant: 0.0,
            // Opt-in: off by default. See the field doc — correct but slow on
            // the LPs it targets, and does not yet reach Optimal on GEN (#133).
            crossover: false,
            gondzio_max_corr: crate::correctors::MAX_CORR,
            kkt_row_elim: true,
            kkt_col_elim: KktColElim::Auto,
        }
    }
}

/// Solve a convex QP, honoring any per-variable bounds (`lb`/`ub`).
///
/// Variable bounds are a first-class part of [`QpProblem`] so presolve
/// can reason about boxes; the solver itself expands the *finite* bounds
/// into internal inequality rows, runs the bounds-agnostic Mehrotra core
/// ([`solve_qp_core`]), and splits the returned inequality multipliers
/// back into the original `z` and the bound multipliers `z_lb`/`z_ub`.
/// The iteration math is unchanged by the presence of bounds.
pub fn solve_qp_ipm<F>(prob: &QpProblem, opts: &QpOptions, make_backend: F) -> QpSolution
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    crate::deadline::with_deadline(opts.time_limit, || {
        solve_qp_ipm_scoped(prob, opts, make_backend, None)
    })
}

/// The body of [`solve_qp_ipm`], with an optional [`DebugHook`] threaded to
/// the *primary* solve.
///
/// `hook` is what makes [`solve_qp_ipm_debug`] the same function as
/// [`solve_qp_ipm`] rather than a parallel one (gh #892). It is handed to the
/// first driver invocation only; the recovery re-solves below (the
/// equilibrated retry, the reverify, the infeasibility twin) run unhooked, so
/// the debugger observes the solve the caller asked for and every fallback
/// still runs exactly as it does without a debugger attached. The *answer* is
/// therefore identical with and without the hook.
fn solve_qp_ipm_scoped<F>(
    prob: &QpProblem,
    opts: &QpOptions,
    mut make_backend: F,
    mut hook: Option<&mut dyn DebugHook>,
) -> QpSolution
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    in_natural_units(prob, &[], opts, |prob, opts, _| {
        solve_qp_ipm_as_given(prob, opts, &mut make_backend, hook.take())
    })
}

/// Solve `prob` so that the answer does not depend on the units it is stated in
/// (see [`crate::units`]). The inequality rows are in the product of `cones`,
/// and in the orthant beyond them.
///
/// `prob` is solved as given, and the answer is read in the problem's natural
/// units. If it holds there it is returned, so a problem that `tol` means
/// something for takes the path it always took. Otherwise `prob` is solved again
/// in those units. An objective so small that the solve as given would run to its
/// iteration limit has a unit of its own in that solve
/// ([`Units::objective_only`]); in a conic program it starts with them all, unless
/// some of the rows may be rounding ([`Units::doubtful_rows`]).
///
/// Units read off data that is partly noise can be off. An LP or QP has others
/// that cannot, those that a point gives it ([`Units::at_point`]):
///
/// * An optimum of the solve as given that holds in them is returned.
/// * One found in natural units that does not is looked for once more, in them.
/// * "Infeasible" found in natural units gives way to a point of the solve as
///   given where the rows are apart by no more than `1e-8` of their terms.
///
/// `solve` gets the problem and options to use and the units they are in, if
/// they are not the caller's. A debugger's hook belongs to the first call only.
/// The second solve is within [`QpOptions::iterations_left`].
pub(crate) fn in_natural_units(
    prob: &QpProblem,
    cones: &[ConeSpec],
    opts: &QpOptions,
    solve: impl FnMut(&QpProblem, &QpOptions, Option<&Units>) -> QpSolution,
) -> QpSolution {
    in_units(prob, cones, opts, false, solve)
}

/// [`in_natural_units`], where `chosen` says that the units `prob` comes in were
/// picked for it: a verdict reached in them stands.
fn in_units(
    prob: &QpProblem,
    cones: &[ConeSpec],
    opts: &QpOptions,
    chosen: bool,
    mut solve: impl FnMut(&QpProblem, &QpOptions, Option<&Units>) -> QpSolution,
) -> QpSolution {
    let cleared = crate::units::without_rows_left_over(prob, cones);
    let prob = cleared.as_ref().unwrap_or(prob);
    // The screen's tolerance is a width in the caller's units, so it comes
    // before any scaling (`solve` repeats it, at no cost, on what is left).
    let snapped;
    let screened = match screen_variable_box(prob) {
        BoxScreen::Feasible => prob,
        BoxScreen::Empty => return solve(prob, opts, None),
        BoxScreen::Snapped(p) => {
            snapped = p;
            &snapped
        }
    };
    let Some(mut units) = Units::of(screened, cones) else {
        return solve(prob, opts, None);
    };
    let orthant = cones.iter().all(|c| matches!(c, ConeSpec::Nonneg(_)));
    let definite = |s: &QpSolution| {
        matches!(
            s.status,
            QpStatus::Optimal | QpStatus::PrimalInfeasible | QpStatus::DualInfeasible
        )
    };
    // Whether an answer is one by the sizes that it gives the model itself. These
    // are never thrown off by a constant, as `units` can be.
    let holds_at_its_point = |s: &QpSolution| {
        orthant
            && Units::at_point(screened, &s.x)
                .is_some_and(|at| at.error_at_point(screened, s) <= natural_kkt_tol(opts.tol))
    };
    let holds = |s: &QpSolution| match s.status {
        _ if chosen => definite(s),
        QpStatus::Optimal if holds_at_its_point(s) => true,
        QpStatus::Optimal => {
            // The direct driver can take a point on its way to infinity for one.
            let far = |s| {
                orthant
                    && !opts.use_hsde
                    && units.raw_kkt_error(screened, s) > natural_kkt_tol(opts.tol)
            };
            (orthant && units.ordinary(screened))
                || units.kkt_error(screened, cones, s) <= natural_kkt_tol(opts.tol) && !far(s)
        }
        // A point this good with a doubt on it is ill-conditioned, not a
        // matter of units. So is one that is only as far off as rounding, where
        // `tol` asks for more.
        QpStatus::OptimalInaccurate | QpStatus::IterationLimit
            if orthant && units.ordinary(screened) =>
        {
            let bar = match s.status {
                QpStatus::OptimalInaccurate => natural_kkt_tol(opts.tol),
                _ => 0.0,
            };
            units.kkt_error(screened, cones, s) <= bar.max(ROUNDING_KKT)
        }
        // What fails as given may be a matter of units well within the
        // ordinary. Whether rows that may be rounding can hold is best left to
        // the units they come in.
        //
        // A conic ray that proves its verdict in natural units leaves nothing
        // for a solve in them to settle, and that solve can come back with a ray
        // that proves nothing. One of an unbounded problem has to: a row it
        // leaves by `1e-8` of its largest coefficient may be one that it leaves
        // by half of what the row comes to, where a column that it does not move
        // along is `1e6` times the others.
        QpStatus::DualInfeasible if !orthant => units.certifies(screened, cones, s),
        _ => {
            definite(s) && units.ordinary(screened)
                || units.doubtful_rows() && s.status == QpStatus::PrimalInfeasible
                || !orthant && units.certifies(screened, cones, s)
        }
    };
    let stop = || crate::deadline::expired() || crate::debug_stop::requested();

    let mut given = None;
    let mut given_demoted = false;
    let mut max_iter = opts.max_iter;
    if orthant || chosen || units.doubtful_rows() || !units.small_objective(screened) {
        let small = orthant && !chosen && units.small_objective(screened);
        let sol = match small.then(|| units.objective_only(screened)).flatten() {
            Some(to) => {
                let inner = QpOptions {
                    obj_constant: to.scale_objective(opts.obj_constant),
                    ..*opts
                };
                let mut sol = to.restore(solve(&to.scale(screened), &inner, Some(&to)));
                let error = sol.kkt_residuals_above_floor(screened).kkt_error();
                if sol.status == QpStatus::Optimal && error > opts.tol {
                    sol.status = QpStatus::OptimalInaccurate;
                }
                sol
            }
            None => solve(prob, opts, None),
        };
        given_demoted = crate::sigma_verdict::take_last_sigma_demotion();
        crate::sigma_verdict::note_demotion(given_demoted);
        // With the objective's unit guessed from its coefficients, only a point as
        // good as a solve in natural units gives, a few times `tol`, is an answer.
        // Such a solve does much better than a loose `tol`.
        let guessed = small && !units.near_one_but_for_objective(screened);
        let few = 3.0 * opts.tol.min(1e-4);
        let close = |s: &QpSolution| {
            !guessed
                || s.status != QpStatus::Optimal
                || units.raw_kkt_error(screened, s) <= few
                || Units::at_point(screened, &s.x)
                    .is_some_and(|at| at.error_at_point(screened, s) <= few)
        };
        match opts.iterations_left(sol.iters) {
            Some(left) if !(holds(&sol) && close(&sol)) && !stop() => max_iter = left,
            _ => return sol,
        }
        // Nothing made this solve heed the rows that may be rounding. If its
        // point keeps to them in units of their own, they are data.
        if units.doubtful_rows()
            && matches!(sol.status, QpStatus::Optimal | QpStatus::OptimalInaccurate)
            && let Some(all) = Units::of_every_row(screened, cones)
            && all.primal_error(screened, cones, &sol) <= opts.tol.sqrt()
        {
            units = all;
        }
        given = Some(sol);
    }
    tracing::debug!(?units, "convex: solving in the problem's own units");
    let inner = QpOptions {
        obj_constant: units.scale_objective(opts.obj_constant),
        max_iter,
        ..*opts
    };
    let scaled = units.scale(screened);
    let caller_error = |s: &QpSolution| {
        if orthant {
            s.kkt_residuals_above_floor(screened).kkt_error()
        } else {
            s.kkt_residuals_conic(screened, cones).kkt_error()
        }
    };
    // The answer and whether its `x` is resolved, to `tol` in these units.
    let mut to = |tol: f64, max_iter: usize| {
        let inner = QpOptions {
            tol,
            max_iter,
            ..inner
        };
        let sol = solve(&scaled, &inner, Some(&units));
        let clear = units.resolve(&sol.x, opts.reg);
        let mut sol = units.restore(sol);
        // What stops short of a tighter `tol` need not be short of the caller's.
        if sol.status == QpStatus::OptimalInaccurate
            && tol < opts.tol
            && units.kkt_error(screened, cones, &sol) <= opts.tol
        {
            sol.status = QpStatus::Optimal;
            crate::sigma_verdict::note_demotion(false);
        }
        (sol, clear)
    };
    // An answer to `tol` in these units can miss it in the caller's, by the
    // ratio of the two.
    let first = if orthant {
        (opts.tol / units.largest()).clamp(CLOSE_TOL.min(opts.tol), opts.tol)
    } else {
        opts.tol
    };
    let (mut own, mut resolved) = to(first, max_iter);
    let next = if own.status == QpStatus::Optimal {
        // What a given row needs is told by the error left in it.
        let reached = units.kkt_error(screened, cones, &own).min(first);
        (orthant && caller_error(&own) > opts.tol)
            .then(|| (0.1 * reached * opts.tol / caller_error(&own)).max(ROUNDING_KKT))
    } else {
        (!definite(&own) && first < opts.tol).then_some(opts.tol)
    };
    let before = given.as_ref().map_or(0, |s| s.iters);
    if let Some(tol) = next
        && let Some(max_iter) = opts.iterations_left(before + own.iters)
        && !stop()
    {
        let demoted = crate::sigma_verdict::take_last_sigma_demotion();
        let (closer, clear) = to(tol, max_iter);
        let iters = own.iters + closer.iters;
        if definite(&closer) && (!definite(&own) || caller_error(&closer) < caller_error(&own)) {
            (own, resolved) = (closer, clear);
        } else {
            crate::sigma_verdict::note_demotion(demoted);
        }
        own.iters = iters;
    }
    // An optimum that is none by the sizes it gives the model itself was found in
    // units that are off. Those sizes are better ones.
    if !chosen
        && own.status == QpStatus::Optimal
        && !holds_at_its_point(&own)
        && let Some(at) = Units::at_point(screened, &own.x).filter(|_| orthant)
        && let Some(max_iter) = opts.iterations_left(before + own.iters)
        && !stop()
    {
        let inner = QpOptions {
            obj_constant: at.scale_objective(opts.obj_constant),
            max_iter,
            ..*opts
        };
        let demoted = crate::sigma_verdict::take_last_sigma_demotion();
        let again = solve(&at.scale(screened), &inner, Some(&at));
        let clear = at.resolve(&again.x, opts.reg);
        let again = at.restore(again);
        let iters = own.iters + again.iters;
        if again.status == QpStatus::Optimal && holds_at_its_point(&again) {
            (own, resolved, units) = (again, clear, at);
        } else {
            crate::sigma_verdict::note_demotion(demoted);
        }
        own.iters = iters;
    }
    // The solve allows for rounding in the largest number it sees. With a box
    // of `2e19` for "none", that let a row pass that was off by half its size.
    let own_error = units.kkt_error(screened, cones, &own);
    let mut settled = definite(&own)
        && (own.status != QpStatus::Optimal || (resolved && own_error <= opts.tol.sqrt()));
    // Units read off data that is mostly rounding can be off by `1e17`, and an
    // error in them says nothing. A point that is better in both units is not
    // replaced. An optimum of the same value confirms it. (An orthant has the
    // check below.)
    if !orthant
        && own.status == QpStatus::Optimal
        && let Some(s) = &mut given
        && matches!(s.status, QpStatus::Optimal | QpStatus::OptimalInaccurate)
        && units.kkt_error(screened, cones, s) <= own_error
        && caller_error(s) <= caller_error(&own)
    {
        let same = same_value(screened, &s.x, &own.x, opts.tol.sqrt());
        if settled && same && own_error <= natural_kkt_tol(opts.tol) {
            s.status = QpStatus::Optimal;
            given_demoted = false;
        }
        settled = false;
    }
    // `Optimal` is a claim about the error reported in the caller's units
    // (gh#984 item 3), and a failure is not replaced by a point that does not
    // meet `tol` there.
    if orthant && own.status == QpStatus::Optimal && caller_error(&own) > opts.tol {
        own.status = QpStatus::OptimalInaccurate;
        settled &= given
            .as_ref()
            .is_some_and(|s| matches!(s.status, QpStatus::Optimal | QpStatus::OptimalInaccurate));
    }
    // A ray can leave a bound by its slack here and by more in the caller's
    // units. The solve in those may have found one that does not.
    let certifies = |s: &QpSolution| {
        s.status == QpStatus::DualInfeasible
            && crate::active_set::ray_certifies_unbounded(screened, &s.x)
    };
    let clean = own.status != QpStatus::DualInfeasible || !orthant || certifies(&own);
    // Units that are off make a contradiction of what is less than rounding in
    // the rows' own terms. A solve as given that found a point there is right.
    let doubted = orthant && !chosen && own.status == QpStatus::PrimalInfeasible;
    let slight = |s: &QpSolution| {
        let point = matches!(s.status, QpStatus::Optimal | QpStatus::OptimalInaccurate)
            || holds_at_its_point(s);
        (doubted && point)
            && Units::at_point(screened, &s.x)
                .is_some_and(|at| at.contradiction(screened, &s.x, (&own.y, &own.z)) <= NOTHING)
    };
    let stands = match &given {
        Some(s) => !slight(s) && (clean || !certifies(s)),
        None => true,
    };
    if settled && stands || (given.is_none() && stop()) {
        own.iters += given.map_or(0, |s| s.iters);
        return own;
    }
    let mut given = match (given, opts.iterations_left(own.iters)) {
        (Some(sol), _) => {
            // The note is about the point that is returned.
            crate::sigma_verdict::note_demotion(given_demoted);
            sol
        }
        (None, Some(max_iter)) => solve(prob, &QpOptions { max_iter, ..*opts }, None),
        (None, None) => return own,
    };
    // Far out along a ray the error of a point is within the allowance for
    // rounding, so an optimum there says nothing against the ray. Nor does a
    // contradiction found in units it is not trusted in.
    let outranks = match (own.status, given.status) {
        (QpStatus::DualInfeasible, QpStatus::PrimalInfeasible) => {
            units.ordinary(screened) || units.doubtful_rows()
        }
        (QpStatus::DualInfeasible, QpStatus::Optimal) => {
            units.raw_kkt_error(screened, &given) <= natural_kkt_tol(opts.tol)
        }
        (QpStatus::PrimalInfeasible, _) if doubted => slight(&given),
        _ => definite(&given),
    };
    if settled && !outranks {
        own.iters += given.iters;
        return own;
    }
    given.iters += own.iters;
    given
}

/// Whether the objective is the same at `x` and `other`, to `rel` of the sum of
/// its terms at `x`.
fn same_value(prob: &QpProblem, x: &[f64], other: &[f64], rel: f64) -> bool {
    let value = |x: &[f64]| {
        let quadratic = prob.p_lower.iter().map(|t| {
            let half = if t.row == t.col { 0.5 } else { 1.0 };
            half * t.val * x[t.row] * x[t.col]
        });
        let linear = prob.c.iter().zip(x).map(|(c, x)| c * x);
        quadratic
            .chain(linear)
            .fold((0.0, 0.0), |(v, size), t: f64| (v + t, size + t.abs()))
    };
    let ((v, size), (w, _)) = (value(x), value(other));
    (v - w).abs() <= rel * size
}

/// Whether the answer to a presolved problem, lifted to `prob`, is one in its
/// natural units, where its KKT error may be up to `bar`.
pub(crate) fn lifted_answer_holds(
    prob: &QpProblem,
    cones: &[ConeSpec],
    bar: f64,
    sol: &QpSolution,
) -> bool {
    let Some(units) = Units::of(prob, cones) else {
        return true;
    };
    if cones.iter().all(|c| matches!(c, ConeSpec::Nonneg(_))) && units.ordinary(prob) {
        return true;
    }
    match sol.status {
        QpStatus::Optimal | QpStatus::OptimalInaccurate => units.kkt_error(prob, cones, sol) <= bar,
        QpStatus::DualInfeasible => units.certifies(prob, cones, sol),
        _ => true,
    }
}

/// The `tol` a problem is at most held to in its natural units for the sake of
/// the caller's. Most solves reach it, one or two iterations later.
const CLOSE_TOL: f64 = 1e-12;

/// The KKT error in natural units that is no more than rounding.
const ROUNDING_KKT: f64 = 1e-13;

/// The KKT error in a problem's natural units up to which an answer found in the
/// caller's stands. A solve in units near them ends within a few times `tol`.
pub(crate) fn natural_kkt_tol(tol: f64) -> f64 {
    (1e2 * tol).min(tol.sqrt())
}

fn solve_qp_ipm_as_given<F>(
    prob: &QpProblem,
    opts: &QpOptions,
    make_backend: F,
    hook: Option<&mut dyn DebugHook>,
) -> QpSolution
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    let mut make_backend = make_backend;
    if crate::deadline::expired() {
        return timed_out_solution(prob);
    }
    // Screen the variable box before bound expansion (gh #295, gh #491):
    // `expand_bounds` is sign-agnostic, so a *present* `+∞` lower / `−∞` upper
    // bound would be mishandled as an *absent* one and a violating point
    // reported `Optimal`; and a box crossed by more than a tolerance is empty,
    // which the iteration resolved only for wide crossings — in between it
    // returned `NumericalFailure` at a `NaN` iterate. A hairline crossing is
    // repaired to the midpoint the iteration converged to anyway. See
    // [`screen_variable_box`].
    let snapped;
    let prob = match screen_variable_box(prob) {
        BoxScreen::Feasible => prob,
        BoxScreen::Empty => return trivial_primal_infeasible_solution(prob),
        BoxScreen::Snapped(p) => {
            snapped = p;
            &snapped
        }
    };
    // gh#1138: a row with no `x` in it that its constant violates.
    if let Some(sol) = constant_row_certificate(prob, None) {
        return sol;
    }
    // Interior-point solve in the original problem's coordinates (the core
    // already unscales any internal Ruiz equilibration before returning).
    let (sol, sigma_uncertified) =
        crate::sigma_verdict::tracking(|| solve_qp_ipm_core(prob, opts, &mut make_backend, hook));
    if crate::deadline::expired() {
        return mark_timed_out(sol);
    }
    // LP-crossover refinement: for a pure LP, purify the interior iterate to an
    // exact optimal vertex via the active-set engine. Gated to pure LPs and
    // never-regressing — a no-op for QPs and whenever the vertex is not a
    // strict improvement. Runs against the same un-equilibrated `prob` so the
    // `z`/`s` conventions line up. See [`crate::crossover`].
    // gh#880 follow-up: the `σ` verdict below is about the point the cascade
    // returned. Crossover can replace that point without re-entering the
    // solver, and `sigma_verdict`'s own module doc says a consumer sensitive
    // to *which* of the two points the bit describes "needs to re-record
    // after crossover rather than assume". gh#888 created exactly such a
    // consumer one merge earlier: the CLI reroutes `ProblemClass::Lp` on
    // `OptimalInaccurate`, so a stale demotion no longer just labels the
    // answer, it throws it away and re-solves on the NLP arm — discarding a
    // crossover-purified *exact vertex* on a verdict about the interior
    // iterate that vertex replaced.
    //
    // Kept as a re-record rather than a blanket clear. "Crossover fired, so
    // the demotion cannot apply" would be an argument from crossover's
    // never-regressing gate; asking the estimator again is a measurement of
    // the point actually being returned, and it is the same estimator with
    // the same cut, so the two sites cannot drift.
    //
    // The clone is taken only when there is a verdict to re-record, so the
    // ordinary path pays nothing. See `sigma_verdict_after_crossover` for the
    // measured reachability of each half — the crossover half is the majority
    // case once `qp_crossover=yes`, the uncertified half was not reproducible.
    let pre_crossover_x = sigma_uncertified.then(|| sol.x.clone());
    let sol = if crate::debug_stop::requested() {
        sol
    } else {
        crate::crossover::maybe_crossover(prob, sol, opts, &mut make_backend)
    };
    let sigma_uncertified = sigma_verdict_after_crossover(
        prob,
        &sol,
        pre_crossover_x.as_deref(),
        opts.tol,
        sigma_uncertified,
    );
    // Crossover declines rather than restamps when the budget runs out mid-
    // refinement, so account for a deadline crossed in there here — where
    // `mark_timed_out`'s verdict rule applies and an `Optimal` cannot be lost.
    let sol = if crate::deadline::expired() {
        mark_timed_out(sol)
    } else {
        sol
    };
    let sol = demote_uncertified_sigma_optimum(sol, sigma_uncertified);
    let sol = demote_optimum_above_tol(prob, finite_or_failed(prob, sol), opts);
    let settled = sol.status == QpStatus::DualInfeasible;
    let mut sol = inaccurate_runaway_is_unbounded(prob, sol, opts.tol, &mut make_backend);
    if !settled {
        sol = settle_ray(prob, opts, sol, &mut make_backend);
    }
    let sol = unclean_ray_resolved(prob, sol, opts, &mut make_backend);
    settle_unbounded(
        prob,
        &[],
        opts,
        sol,
        &mut make_backend,
        |prob, opts, backend| {
            let (sol, sigma_uncertified) =
                crate::sigma_verdict::tracking(|| solve_qp_ipm_core(prob, opts, backend, None));
            demote_uncertified_sigma_optimum(sol, sigma_uncertified)
        },
    )
}

/// The last test on a `DualInfeasible` verdict: its ray must survive cleaning
/// ([`crate::active_set::ray_survives_cleaning`]).
///
/// The recession test inside the iteration holds `Gd` to a slack of
/// `1e-7·‖d‖`, so a direction that leaves the feasible set slowly passes it:
/// `min −x₀` with `x₁ + 1e-8·x₀ ≤ 1`, `x ≥ 0` (optimum `x₀ = 1e8`) came back
/// `DualInfeasible` at default options, and so did every `ε ≤ 1e-7` of that
/// family. Such a verdict is withdrawn and the question asked again of the
/// direct driver on the equilibrated problem, where Ruiz scaling lifts the
/// tiny coefficient that hid the row (the gh #293 cross-check, which was gated
/// to `P ≠ 0` on the reasoning that an LP's unboundedness is exact; this
/// family is the counterexample). Its answer passes the same post-solve checks
/// as the first, and a `DualInfeasible` among them the same last test: one
/// that fails it is reported as `NumericalFailure`, never as unbounded. A
/// re-solve that times out or breaks down to a non-finite point returns the
/// first solve's point instead, as `NumericalFailure` (`TimeLimit` past the
/// deadline). Costs up to [`CLEAN_ROUNDS`] rounds of
/// projection on every `DualInfeasible`, and a re-solve only on one that
/// fails.
///
/// [`CLEAN_ROUNDS`]: crate::active_set::ray_survives_cleaning
fn unclean_ray_resolved<F>(
    prob: &QpProblem,
    sol: QpSolution,
    opts: &QpOptions,
    make_backend: &mut F,
) -> QpSolution
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    if sol.status != QpStatus::DualInfeasible
        || crate::debug_stop::requested()
        || !crate::active_set::unclean_ray_verdict(prob, &sol.x, None, make_backend)
    {
        return sol;
    }
    if crate::deadline::expired() {
        return QpSolution {
            status: crate::active_set::withdrawn_verdict_status(),
            ..sol
        };
    }
    let pre_verify = crate::hsde_scalars::peek();
    let (verify, verify_scalars) = crate::hsde_scalars::tracked(|| {
        equilibrated_solve(prob, opts, /* use_hsde */ false, make_backend, None)
    });
    let verify = if crate::deadline::expired() {
        mark_timed_out(verify)
    } else {
        verify
    };
    let finite = |v: &[f64]| v.iter().all(|x| x.is_finite());
    if verify.status == QpStatus::TimeLimit || !verify.obj.is_finite() || !finite(&verify.x) {
        // The re-solve ran out of budget, or broke down to a non-finite point,
        // and has no better point to offer: the first solve's, without its
        // verdict.
        crate::hsde_scalars::set(pre_verify);
        return QpSolution {
            status: crate::active_set::withdrawn_verdict_status(),
            ..sol
        };
    }
    // Otherwise its answer stands, through the checks the first solve's went
    // through before this gate (gh#984: never `Optimal` beside a KKT error
    // above `tol`; gh#1351: an inaccurate runaway is a ray), and with its own
    // ray held to the same last test. A re-solve that stops short keeps its
    // own point and status: on `x₁ + 1e-8·x₀ ≤ 1` it stops at `x₀ ≈ 1e8`
    // where the first solve's point was at `2.5e6`.
    let mut verify = demote_optimum_above_tol(prob, finite_or_failed(prob, verify), opts);
    verify = inaccurate_runaway_is_unbounded(prob, verify, opts.tol, make_backend);
    if verify.status == QpStatus::DualInfeasible
        && crate::active_set::unclean_ray_verdict(prob, &verify.x, None, make_backend)
    {
        verify.status = crate::active_set::withdrawn_verdict_status();
    }
    let verify = settle_ray(prob, opts, verify, make_backend);
    crate::hsde_scalars::set(verify_scalars);
    verify
}

/// gh#1351: an `OptimalInaccurate` that is really a recession ray.
///
/// On an unbounded convex QP whose `P` is exactly singular and large (the
/// adversary's `s·[[1,-1,0],[-1,1,0],[0,0,1]]` with `s >= 300`, small integer
/// `c` and bounds), the HSDE runs off along `null(P)` and stops at `x ~ 3e8`,
/// where every residual *relative to the iterate's own size* is within
/// `1e3·tol`. The unscaled dual residual there is `0.5` against `‖c‖∞ = 3`:
/// the run never approached an optimum, it ran out of room to tell. The
/// `τ/κ` certificate stays silent because along the ray `κ` grows only
/// linearly while the cut `‖Pd‖` is round-off times `s`, not zero.
///
/// So a reduced-accuracy optimum is asked the active-set driver's gh#1034
/// question: is the iterate's direction, projected onto `null(P)`, a
/// certified recession ray ([`crate::active_set::recession_rescue`])? Failing
/// that, the same direction projected onto `null(P)` and the rows and bounds a
/// ray must keep ([`crate::active_set::constrained_recession_rescue`]): at
/// `s >= 1e4` the solve stops nearer `‖x‖ ~ 1e6`, where the feasible point's
/// offset on columns `P` does not touch (a nonzero-rhs equality row) breaks
/// the row slack and survives the `null(P)` projection (PR #1352 review). The
/// certificate needs `uᵀPu/‖u‖² <= 1e-20` and strict descent `cᵀu < 0` along
/// a direction the rows and box admit, which a bounded problem cannot supply,
/// so a genuine inaccurate optimum keeps its status. An `Optimal` is asked only
/// where it is one by the allowance for rounding, which at `x ~ 1e8` is above
/// `tol`: with a dual residual within `tol`, a feasible zero-curvature
/// direction already has `cᵀu >= -tol`. The
/// direction that earned the verdict is reported in `x`, as the active-set
/// driver does (gh#1318). Costs at most two factorizations (`P + δI`, then the
/// constrained KKT matrix), and only on such a QP that the cheap unprojected
/// test did not settle, or an LP whose multipliers do not rule a ray out
/// ([`multipliers_rule_out_a_ray`]).
fn inaccurate_runaway_is_unbounded<F>(
    prob: &QpProblem,
    sol: QpSolution,
    tol: f64,
    make_backend: &mut F,
) -> QpSolution
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    let doubtful = match sol.status {
        QpStatus::OptimalInaccurate => true,
        QpStatus::Optimal => sol.kkt_residuals(prob).dual_infeasibility > tol,
        _ => false,
    };
    if !doubtful || crate::deadline::expired() {
        return sol;
    }
    if sol.status == QpStatus::Optimal && multipliers_rule_out_a_ray(prob, &sol) {
        return sol;
    }
    // Both projections: `recession_rescue` runs the constrained one itself
    // when the `null(P)` one does not certify (gh#1034).
    match crate::active_set::recession_rescue(prob, &sol.x, None, make_backend) {
        Some(d) => QpSolution {
            status: QpStatus::DualInfeasible,
            x: d,
            ..sol
        },
        None => sol,
    }
}

/// Whether the multipliers of `sol` show that no ray of the LP `prob` lets the
/// objective fall by as much as
/// [`ray_certifies_unbounded`](crate::active_set::ray_certifies_unbounded) asks
/// for. `false` says nothing, and is all that is said of a QP.
///
/// With any `y` and any `z ≥ 0` let `r = c + Aᵀy + Gᵀz`. A ray `d`, `‖d‖∞ = 1`,
/// has `Ad = 0` and `Gd ≤ 0`, so `cᵀd ≥ rᵀd`, and `d_j` moves away from a finite
/// bound only. The part of `r_j` of the sign that lets `rᵀd` fall, summed over
/// the columns, bounds the fall. Any multipliers will do, so those of `sol` are
/// first improved by a few passes over the rows, each of which takes out of that
/// part what it can.
///
/// The search this saves factors a matrix of its own, up to twice. On `nsir2`
/// (5717 variables) that took 8 s after a solve of 2.5 s, and this under 1 ms.
fn multipliers_rule_out_a_ray(prob: &QpProblem, sol: &QpSolution) -> bool {
    const PASSES: usize = 20;
    if prob.p_lower.iter().any(|t| t.val != 0.0)
        || (sol.y.len(), sol.z.len()) != (prob.m_eq(), prob.m_ineq())
    {
        return false;
    }
    let me = prob.m_eq();
    let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); me + prob.m_ineq()];
    for (first, ts) in [(0, &prob.a), (me, &prob.g)] {
        for t in ts {
            rows[first + t.row].push((t.col, t.val));
        }
    }
    let mut multipliers: Vec<f64> = (sol.y.iter().copied())
        .chain(sol.z.iter().map(|z| z.max(0.0)))
        .collect();
    let falls = |j: usize, r: f64| {
        let down = prob.lb_of(j) == crate::qp::NEG_INF;
        let up = prob.ub_of(j) == crate::qp::POS_INF;
        if (r > 0.0 && down) || (r < 0.0 && up) {
            r
        } else {
            0.0
        }
    };
    let residual = |multipliers: &[f64]| {
        let mut r = prob.c.clone();
        for (row, m) in rows.iter().zip(multipliers) {
            for (j, v) in row {
                r[*j] += v * m;
            }
        }
        r
    };
    for _ in 0..PASSES {
        // Afresh each time, so that no rounding builds up in it.
        let mut r = residual(&multipliers);
        let fall: f64 = r.iter().enumerate().map(|(j, r)| falls(j, *r).abs()).sum();
        if fall <= crate::active_set::RAY_SLACK {
            return true;
        }
        if !fall.is_finite() || crate::deadline::expired() {
            return false;
        }
        for (i, row) in rows.iter().enumerate() {
            let size: f64 = row.iter().map(|(_, v)| v * v).sum();
            if size == 0.0 {
                continue;
            }
            let along: f64 = row.iter().map(|(j, v)| v * falls(*j, r[*j])).sum();
            let mut to = multipliers[i] - along / size;
            if i >= me {
                to = to.max(0.0);
            }
            let by = to - multipliers[i];
            multipliers[i] = to;
            for (j, v) in row {
                r[*j] += v * by;
            }
        }
    }
    false
}

/// gh#984 item 3: never hand back `Optimal` beside a KKT error above `tol`.
///
/// The verdict is judged on [`QpSolution::kkt_residuals_above_floor`] -- the
/// returned point's own residuals, each read above the rounding error of
/// evaluating it -- which is also what the Python `residuals["kkt_error"]` and
/// the CLI report, so the status and the number printed beside it are one
/// measurement. A well-scaled solve is untouched (its floors are `~1e-14`); a
/// point the scale-relative arm stopped on whose residual is *genuinely* above
/// both `tol` and its floor becomes [`QpStatus::OptimalInaccurate`], a usable
/// answer at reduced accuracy that does not claim what it did not reach.
///
/// Last in the pipeline, so no retry or repair path reads the demoted status.
/// Orthant/box problems only: the conic entry points judge cone membership
/// with their own residuals.
///
/// The warm-start entry applies it too, gated on the *caller's* `use_hsde`
/// (gh#984 review: the Python docstring's "optimal only if `kkt_error <= tol`"
/// was false on the warm path). The warm leg runs the direct driver whatever
/// the caller asked for; a caller who chose the direct driver
/// (`use_hsde = false`) keeps its equilibrated-metric verdict, cold or warm.
fn demote_optimum_above_tol(prob: &QpProblem, sol: QpSolution, opts: &QpOptions) -> QpSolution {
    let tol = opts.tol;
    if !opts.use_hsde
        || sol.status != QpStatus::Optimal
        || sol.kkt_residuals_above_floor(prob).kkt_error() <= tol
    {
        return sol;
    }
    QpSolution {
        status: QpStatus::OptimalInaccurate,
        ..sol
    }
}

/// Strip `Optimal` from a `σ`-path answer the cascade could not certify.
///
/// gh #880. When [`hsde_cost_scale`] rescales the objective, the cascade tries
/// three drivers and asks [`normalized_optimum_is_genuine`] of each; if none
/// passes it returns the closest to optimality in the caller's own
/// coordinates. That point is the right one to keep — on the 72-instance
/// coupled census it beats the un-normalized re-solve on seven of nine
/// failures, by 6x to 15416x — but it went back under a bare `Optimal`, and on
/// three instances that `Optimal` sat on an `x` further from the optimum than
/// f64 permits at that conditioning (`3.06e-04` against a `kappa*eps` floor of
/// `2.20e-04`).
///
/// The census numbers this PR quotes — instances above their floor 3 -> 0,
/// worst forward error `3.06e-04` -> `5.62e-05`, iterations 443 -> 404 — are
/// the *change's*, not this function's. It is a pure relabel at the outermost
/// layer, after every retry has run; it cannot move a forward error and
/// certainly cannot move an iteration count. Those belong to the compensated
/// estimator and the cut, which reroute which candidate the cascade accepts,
/// and to the CLI reroute the new status enables.
///
/// **Applied at the outermost layer, not where the pick is made.** Demoting
/// inside the cascade looks equivalent and is not: `OptimalInaccurate` is one
/// of the statuses [`solve_qp_ipm_core`] reads as the badly-scaled pathology
/// worth a Ruiz-equilibrated retry, and that retry is accepted whenever it
/// converges to a clean `Optimal` — its status outranking the better answer.
/// Measured, demoting there takes the census's worst forward error from
/// `3.06e-04` to `3.93e+01`. By this point every retry has run, so the verdict
/// cannot re-enter the solver.
///
/// What is recorded is the **scale-free half** of the cascade's verdict and a
/// margin, not "nothing was certified" — see the recording site in
/// [`solve_qp_core`] for why the mixture is not reportable and the margin is
/// the estimator's own uncertainty rather than a knob.
fn demote_uncertified_sigma_optimum(sol: QpSolution, sigma_uncertified: bool) -> QpSolution {
    let demote = sigma_uncertified && sol.status == QpStatus::Optimal;
    // Published for callers that must tell this demotion from the others
    // (`take_last_sigma_demotion`). Written on every call, so a nested
    // entry's value is overwritten by the outer frame's, which runs last.
    crate::sigma_verdict::note_demotion(demote);
    if !demote {
        return sol;
    }
    QpSolution {
        status: QpStatus::OptimalInaccurate,
        ..sol
    }
}

/// The interior-point solve (the historical [`solve_qp_ipm`] body): bounds-aware
/// orthant solve with optional Ruiz equilibration, returning a solution in the
/// original problem's coordinates. Factored out so [`solve_qp_ipm`] can layer
/// the LP-crossover refinement on top.
fn solve_qp_ipm_core<F>(
    prob: &QpProblem,
    opts: &QpOptions,
    make_backend: F,
    hook: Option<&mut dyn DebugHook>,
) -> QpSolution
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    // Ruiz-equilibrate the data first — but only for the *direct* driver.
    // Solving the scaled problem and unscaling the result keeps the direct
    // infeasible-start IPM well-conditioned without changing the recovered KKT
    // point. The HSDE driver does NOT need (and must not get) this: the
    // self-dual embedding conditions the system internally through its per-cone
    // NT scaling — exactly as Clarabel/ECOS do, neither of which Ruiz-pre-scales
    // — so it solves even badly-scaled data (NETLIB `nl`, ‖c‖~1e6) directly.
    // Layering Ruiz on top is not only redundant for HSDE, it composes badly
    // with presolve: presolve's reductions plus Ruiz's σ=1/‖c‖ cost scaling
    // over-condition the reduced KKT system and trip the factorization near the
    // boundary (a `NumericalFailure` that neither transform produces alone).
    // See `crate::equilibrate`.
    let mut make_backend = make_backend;
    if opts.equilibrate && !opts.use_hsde {
        let sol = equilibrated_solve(
            prob,
            opts,
            /* use_hsde */ false,
            &mut make_backend,
            hook,
        );
        return settle_ray(prob, opts, sol, &mut make_backend);
    }
    // gh#990: which HSDE run (if any) produced the answer this function
    // returns. Every recovery solve below can overwrite the thread-local
    // `tau`/`kappa` slot; when its candidate is discarded, or the answer comes
    // from the direct driver, the slot is put back to describe the answer.
    let (sol, sol_scalars) =
        crate::hsde_scalars::tracked(|| solve_qp_ipm_unscaled(prob, opts, &mut make_backend, hook));
    // HSDE robustness fallback. The self-dual driver normally conditions itself
    // through its per-cone NT scaling and so deliberately skips Ruiz pre-scaling
    // (see the comment above). But on a *severely* ill-scaled system — e.g. the
    // spatial-B&B relaxation LPs whose McCormick/division columns and ln/√
    // envelope tangents span `|G| ∈ [1e-7, 1e6]` — the embedded KKT
    // factorization can still break down (`NumericalFailure`), discarding an
    // otherwise-correct iterate and leaving the B&B node with no lower bound.
    // When that happens, retry once *with* Ruiz equilibration. This is sound and
    // does not contradict the "Ruiz composes badly with HSDE" note: we only get
    // here because the un-equilibrated solve already failed, so there is nothing
    // left to regress — equilibration can only recover a usable solve or fail
    // the same way (in which case we keep the original result).
    //
    // gh #293: the same retry also rescues an HSDE solve that failed to reach a
    // clean `Optimal` on a badly-scaled QP whose Hessian curvature is tiny. The
    // canonical case is a uniformly tiny Hessian — `P = diag(1e-12, 1e-12)`,
    // optimum at `‖x*‖ ≈ 1e12` — where HSDE's per-cone NT scaling never sees the
    // objective curvature (the `P` block is 12 orders below O(1)), so the
    // iterates crawl and the budget is exhausted short of the optimum. Ruiz
    // pre-scaling lifts `P̂` to O(1) and the same driver then converges. The same
    // pathology surfaces through either non-converged status depending on the
    // geometry: as `IterationLimit` when the optimum is unconstrained (the
    // iterates never arrive), and as `OptimalInaccurate` when a constraint binds
    // near it (a usable-but-loose iterate is returned at the cap). Both are keyed
    // on the same retry, so the fix covers the *regime*, not one status symbol.
    // This does not contradict the "Ruiz composes badly with HSDE" note either:
    // we only reach here because the un-equilibrated solve did not cleanly
    // converge, so there is nothing left to regress. Unlike the
    // `NumericalFailure` case (where any non-failing status is an improvement),
    // `IterationLimit` and `OptimalInaccurate` are *honest* statuses, so the
    // equilibrated retry is accepted **only when it converges to a clean
    // `Optimal`** — never when it merely returns a different non-converged or
    // certificate status. A genuinely hard problem thus keeps its truthful
    // status, and no infeasibility/unboundedness verdict can be introduced by
    // the retry. (Cone-carrying problems never reach this branch: exp/power/SOC
    // solve through `solve_socp_ipm`, and Ruiz — an orthant-only row scaling —
    // is confined to this LP/QP entry point.)
    let retry_on = matches!(
        sol.status,
        QpStatus::NumericalFailure | QpStatus::IterationLimit | QpStatus::OptimalInaccurate
    );
    // `!debug_stop::requested()` guards every recovery re-solve in this
    // function and its neighbours (gh #892): each of them re-solves unhooked,
    // so after a debugger `quit` they would run to completion and hand back a
    // verdict for a solve the user deliberately halted. Declining to start one
    // leaves the halted run's own status standing, which is the honest answer
    // and the one the debug path returned before it shared this code. The
    // predicate is `false` whenever no debugger is attached, so the ordinary
    // path is bit-for-bit unchanged.
    if opts.use_hsde && opts.equilibrate && retry_on && !crate::debug_stop::requested() {
        if crate::deadline::expired() {
            return mark_timed_out(sol);
        }
        // Budget the retry on a *pure LP*, where its premise does not apply.
        //
        // Everything above justifies this retry by Hessian curvature that NT
        // scaling cannot see: `P = diag(1e-12)` with the optimum at `‖x*‖ ~
        // 1e12`, where Ruiz lifts `P̂` to O(1) and the same driver then
        // converges. That is a QP story. A pure LP has `P = 0` — there is no
        // curvature term for equilibration to surface — so an LP retry is only
        // ever fixing row/column scaling, and when that works, it works fast.
        //
        // Measured over the LP, QP and lpopt corpora (513 problems, 24 retries):
        // every *accepted* LP retry converged by iteration 78 (24, 30, 32, 32,
        // 33, 34, 34, 34, 46, 78), while every LP retry that ran to the cap was
        // discarded — `gen`, `gen1`, `complex`, `df2177`, `dsbmip`, `pilot.ja`,
        // `de063155`, `irish-electricity`, all 199 iterations, all rejected, all
        // paying a second full budget to learn nothing. `gen` and `gen1` alone
        // are 347 s of that corpus and end up on the NLP arm regardless, which
        // solves them in ~1 s. The `P = 0` gate is why this is not applied
        // globally: `QSCFXM1/2/3` and `Q25FV47` are accepted at 131–168
        // iterations, and a flat cap would demote four clean `Optimal` results.
        //
        // Half the first solve's budget clears the longest observed LP success
        // by 22 iterations and scales with a user-set `max_iter`. If an unseen
        // LP needs more, the failure mode is soft: the retry is rejected, the
        // first solve's honest non-converged status stands, and under
        // `solver_selection=auto` gh #535 routes it to the NLP arm — where
        // these LPs were already going.
        //
        // Gated to the two statuses whose acceptance below demands a *certified*
        // `Optimal`. That restriction is load-bearing, not tidiness: a
        // first-solve `NumericalFailure` accepts any non-failing retry status as
        // an improvement on a breakdown, so capping the budget there lets the
        // cap *manufacture* an `IterationLimit` and have it accepted — reporting
        // "Maximum iterations exceeded", with the capped retry's iterate, where
        // the honest answer is "Numerical failure". `lp_afiro` at `qp_tau=0.99`
        // does exactly this; `issue_535_lp_falls_back_to_nlp` pins it. Under
        // `IterationLimit`/`OptimalInaccurate` a capped retry can only fail to
        // certify and be discarded — which is the outcome the cap wants sooner.
        let mut retry_opts = opts.clone();
        retry_opts.max_iter = equilibrated_retry_budget(prob, sol.status, opts.max_iter);
        let (retry, retry_scalars) = crate::hsde_scalars::tracked(|| {
            equilibrated_solve(
                prob,
                &retry_opts,
                /* use_hsde */ true,
                &mut make_backend,
                None,
            )
        });
        // An `Optimal` from this retry has to earn the same way the one in
        // [`verify_or_repair_optimum`] does (gh #712). This retry runs *inside*
        // the equilibrated metric, so its own absolute convergence test is
        // applied to the Ruiz-scaled problem and says nothing about the point's
        // accuracy in the caller's coordinates — exactly the gap gh #414 opened
        // this check for. Until gh #712 this was the one `Optimal` in this
        // function that reached a caller unchecked, and on `scaled_feasible_a`
        // it returned a point whose absolute KKT error is `2.3e3` as
        // `SolveSucceeded`. A retry that cannot certify leaves the original
        // status standing, which is the honest answer: the loop really did run
        // out of iterations.
        let retry_optimal_genuine = retry.status == QpStatus::Optimal
            && optimum_is_genuine(prob, &retry, opts.tol, opts.obj_constant);
        let accept = match sol.status {
            // Any non-failing status is an improvement on a breakdown — except
            // a false `Optimal`, which is worse than an honest failure.
            QpStatus::NumericalFailure => {
                retry.status != QpStatus::NumericalFailure
                    && (retry.status != QpStatus::Optimal || retry_optimal_genuine)
            }
            QpStatus::IterationLimit | QpStatus::OptimalInaccurate => retry_optimal_genuine,
            _ => false,
        };
        if accept {
            crate::hsde_scalars::set(retry_scalars);
            return retry;
        }
        crate::hsde_scalars::set(sol_scalars);
    }
    // gh #414: the mirror image of the retry above — an HSDE solve that believes
    // it converged but did not. See [`verify_or_repair_optimum`]. Touches only
    // an `Optimal` verdict, so it composes with (and cannot disturb) the
    // certificate handling below.
    let sol = if crate::debug_stop::requested() {
        sol
    } else {
        verify_or_repair_optimum(prob, opts, sol, &mut make_backend)
    };
    // gh #293 (extreme tail): refute a *spurious* unboundedness certificate on a
    // QP with genuine curvature. A `DualInfeasible` verdict rests on finding a
    // recession ray whose normalized curvature `dᵀPd/‖d‖²` is below
    // [`RECESSION_CURV_TOL`]. When the Hessian is so tiny that a bounded descent
    // direction's curvature sinks to that floor (`P ≈ 1e-20`, at the edge of
    // double precision), the raw HSDE solve can read a bounded ray as a
    // recession and wrongly certify the problem unbounded — the exact failure
    // #290/#309 fixed for `1e-12`, resurfacing only in the machine-epsilon tail.
    // A *genuine* recession lies in `null(P)` and survives equilibration, so
    // re-solving the Ruiz-scaled problem with the direct driver (which lifts
    // `P̂` to O(1), making the true curvature visible) is a decisive cross-check:
    // if it returns a clean, finite `Optimal`, the problem was bounded and the
    // certificate was a scaling artifact, so return the verified optimum;
    // otherwise keep the original verdict. Gated to `P ≠ 0` — a pure LP's
    // unboundedness is exact, never a curvature artifact — so genuine unbounded
    // LPs never pay for the reverify.
    if opts.use_hsde
        && opts.equilibrate
        && sol.status == QpStatus::DualInfeasible
        && prob.p_lower.iter().any(|t| t.val != 0.0)
        && !crate::debug_stop::requested()
    {
        if crate::deadline::expired() {
            return mark_timed_out(sol);
        }
        let pre_verify = crate::hsde_scalars::peek();
        let (verify, verify_scalars) = crate::hsde_scalars::tracked(|| {
            equilibrated_solve(
                prob,
                opts,
                /* use_hsde */ false,
                &mut make_backend,
                None,
            )
        });
        if verify.status == QpStatus::Optimal {
            // The direct driver's answer: the discarded HSDE run's
            // `tau`/`kappa` must not be reported beside it (gh#990).
            crate::hsde_scalars::set(verify_scalars);
            return verify;
        }
        crate::hsde_scalars::set(pre_verify);
    }
    // An unboundedness verdict on a problem that has no feasible point at all.
    //
    // `DualInfeasible` rests on a recession direction `d` with `Pd ≈ 0, Ad ≈ 0,
    // −Gd ∈ K, cᵀd < 0`. That certificate is about the *dual*, and it is
    // perfectly valid on an infeasible primal — the recession direction of an
    // empty feasible set still exists — so a problem can be, and often is, both
    // primal- and dual-infeasible at once. When it is, both verdicts are true
    // and the choice between them is a reporting decision. `PrimalInfeasible`
    // is the one to give: it is what pounce's own active-set engine and every
    // external oracle (HiGHS, Gurobi) report on such a model, and the one a
    // caller can act on — AMPL `solve_result_num=200`, "the model is
    // infeasible, fix it", rather than `300` (`DivergingIterates`).
    //
    // The two certificates cannot be separated inside the iteration: they are
    // residual races against the same iterate, and which gate clears first is
    // arbitrary. Measured on `w·x ≤ 1` with `w·x ≥ 3` (HiGHS: infeasible), the
    // Farkas value held at `−1.72` with `z ∈ K*` while its residual fell
    // `1.9e-3 → 9.5e-5 → 4.7e-6 → 2.4e-7` toward an `8.6e-11` gate — and the
    // recession gate opened with three orders still to go. Deciding it *inside*
    // the loop means picking a tolerance: tried, and a rule loose enough to
    // catch this case also suppressed 11 of 200 genuine unbounded verdicts,
    // trading one wrong answer for more missing ones.
    //
    // So decide it out here, where the question can be *asked directly* instead
    // of inferred: re-solve the objective-free twin (`P = 0, c = 0`), which has
    // the same feasible set and, having no objective, cannot be unbounded — its
    // only possible answers are "here is a feasible point" and "there is none".
    // A `PrimalInfeasible` twin means the recession direction was never about
    // unboundedness, and the verdict is corrected. Anything else leaves the
    // original verdict untouched, so a genuinely unbounded problem keeps it.
    //
    // Costs one extra solve, and only on a `DualInfeasible` verdict. The twin
    // cannot re-enter this branch: with `c = 0` no direction has `cᵀd < 0`, so
    // `DualInfeasible` is unreachable for it.
    let sol = settle_ray(prob, opts, sol, &mut make_backend);
    repair_farkas_ray(prob, opts, sol, &mut make_backend)
}

/// [`settle_feasibility`] for an LP or QP, not charging the twin's iterations.
fn settle_ray<F>(
    prob: &QpProblem,
    opts: &QpOptions,
    sol: QpSolution,
    make_backend: &mut F,
) -> QpSolution
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    settle_feasibility(prob, sol, |twin| {
        solve_feasibility_twin(twin, opts, make_backend)
    })
    .0
}

/// Solve an objective-free twin. Where the direct driver, which has no
/// certificate of infeasibility, ends on it without an answer, the embedding
/// is asked.
fn solve_feasibility_twin<F>(twin: &QpProblem, opts: &QpOptions, make_backend: &mut F) -> QpSolution
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    let sol = solve_qp_ipm_unscaled(twin, opts, &mut *make_backend, None);
    let failed = matches!(
        sol.status,
        QpStatus::NumericalFailure | QpStatus::IterationLimit | QpStatus::OptimalInaccurate
    );
    let Some(max_iter) = opts.iterations_left(sol.iters) else {
        return sol;
    };
    if opts.use_hsde || !failed || crate::deadline::expired() || crate::debug_stop::requested() {
        return sol;
    }
    let opts = QpOptions {
        use_hsde: true,
        max_iter,
        ..*opts
    };
    // `tau`/`kappa` stay those of the driver the caller chose: none.
    let before = crate::hsde_scalars::peek();
    let mut asked = solve_qp_ipm_unscaled(twin, &opts, make_backend, None);
    crate::hsde_scalars::set(before);
    asked.iters += sol.iters;
    asked
}

/// Settle whether a `DualInfeasible` answer's problem has a feasible point at
/// all, by solving its objective-free twin with `solve_twin`. A recession
/// direction proves unboundedness only if one exists (gh#1410). Any other
/// status is returned unchanged.
///
/// Every interior-point entry ends here: the cold QP path (see the end of
/// [`solve_qp_ipm_core`] for why this is asked after the solve and not inside
/// the loop), the warm one, whose direct driver stops on a recession direction
/// just the same (gh#1427), the conic ones, and [`QpFactorization`]. Also
/// returns the iterations the twin spent, for the entries that charge them.
fn settle_feasibility(
    prob: &QpProblem,
    sol: QpSolution,
    solve_twin: impl FnOnce(&QpProblem) -> QpSolution,
) -> (QpSolution, usize) {
    if sol.status != QpStatus::DualInfeasible || crate::debug_stop::requested() {
        return (sol, 0);
    }
    if crate::deadline::expired() {
        return (mark_timed_out(sol), 0);
    }
    let pre_twin = crate::hsde_scalars::peek();
    let twin = solve_twin(&crate::presolve::objective_free_twin(prob));
    let spent = twin.iters;
    if twin.status != QpStatus::PrimalInfeasible {
        crate::hsde_scalars::set(pre_twin);
        return (sol, spent);
    }
    // The verdict is the twin's, so the ray is too (gh#1411). `sol` stopped on
    // a recession direction and its multipliers prove nothing about
    // feasibility; the twin has the same rows and bounds, so its `(y, z)` is a
    // Farkas ray of `prob`. The slot keeps the twin's `tau`/`kappa`, which
    // describe that ray. `x`, `obj` and the iteration record stay `sol`'s: no
    // point is feasible, and the trajectory reported is the one that ran.
    let sol = QpSolution {
        status: QpStatus::PrimalInfeasible,
        y: twin.y,
        z: twin.z,
        z_lb: twin.z_lb,
        z_ub: twin.z_ub,
        ..sol
    };
    (sol, spent)
}

/// Settle whether a problem that ended without a verdict is unbounded. `cones`
/// is empty for an LP or QP.
///
/// An unbounded problem is recognized from the direction its iterates run off
/// in, and a run that breaks down first shows none. The direction is then
/// looked for itself: the point of the recession cone nearest to `-c`
/// ([`recession_system`]) is one of steepest descent, or zero if none descends.
/// It has to pass the tests every other ray does, and the problem has to have
/// a feasible point. A verdict is returned unchanged.
///
/// The direction looked for has `Pd = 0`. Where `P = LLᵀ` was rounded that can
/// leave `d = 0` alone, its zero eigenvalue being `1e-17` by then, and a run goes
/// on to `1e16` with no ray to show. Its own direction is the candidate there,
/// under the same tests. An `Optimal` of such a run ([`optimum_runs_off`]) is
/// asked about it too.
///
/// Where there is no ray and the direct driver failed, the embedding is asked
/// whether a feasible point exists: that driver has no certificate that none
/// does.
///
/// `solve` runs the engine that failed. Costs one solve, and a second if a ray is
/// found or the direct driver failed, both only on a failure of a problem with a variable free to run off,
/// and within [`QpOptions::iterations_left`].
pub(crate) fn settle_unbounded<F>(
    prob: &QpProblem,
    cones: &[ConeSpec],
    opts: &QpOptions,
    mut sol: QpSolution,
    make_backend: &mut F,
    mut solve: impl FnMut(&QpProblem, &QpOptions, &mut F) -> QpSolution,
) -> QpSolution
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    let stop = || crate::debug_stop::requested() || crate::deadline::expired();
    let boxed = |j: usize| prob.lb_of(j).abs().max(prob.ub_of(j).abs()) < crate::qp::BOUND_INF;
    let orthant = !cones.iter().any(|c| !matches!(c, ConeSpec::Nonneg(_)));
    let ran_off = orthant && optimum_runs_off(prob, &sol, opts.tol);
    if !ran_off
        && !matches!(
            sol.status,
            QpStatus::NumericalFailure | QpStatus::IterationLimit | QpStatus::OptimalInaccurate
        )
        || stop()
        || (0..prob.n).all(boxed)
    {
        return sol;
    }
    let ask_embedding =
        !opts.use_hsde && !matches!(sol.status, QpStatus::OptimalInaccurate | QpStatus::Optimal);
    let Some(max_iter) = opts.iterations_left(sol.iters) else {
        return sol;
    };
    let before = crate::hsde_scalars::peek();
    let demoted = crate::sigma_verdict::take_last_sigma_demotion();
    let caller = opts;
    let mut opts = QpOptions {
        obj_constant: 0.0,
        crossover: false,
        max_iter,
        ..*opts
    };
    let verified = |d: &[f64]| {
        crate::certificate::recession_certificate(prob, cones, d).is_some_and(|c| c.verified)
    };
    let certifies =
        |d: &[f64]| crate::active_set::recession_ray_certifies_within(prob, d, RAY_ULPS);
    let clean = |d: &[f64], make_backend: &mut F| {
        verified(d) && !crate::active_set::unclean_ray_verdict(prob, d, None, make_backend)
    };
    let mut ray = None;
    if !ran_off {
        let found = solve(&recession_system(prob), &opts, make_backend);
        sol.iters += found.iters;
        ray = if !orthant {
            // The rest is for an orthant, where the ray of a run that diverged is
            // cleaned up. This one was solved for.
            Some(found.x)
                .filter(|d| crate::active_set::flat_within(prob, d, RAY_ULPS) && verified(d))
        } else if certifies(&found.x) {
            Some(found.x)
        } else {
            crate::active_set::recession_rescue(prob, &found.x, None, make_backend)
        };
    }
    if orthant {
        ray = ray
            .filter(|d| clean(d, make_backend))
            .or_else(|| Some(sol.x.clone()).filter(|d| certifies(d) && clean(d, make_backend)));
    }
    tracing::debug!(status = ?sol.status, found = ray.is_some(), "convex: looked for a ray");
    if (ray.is_some() || ask_embedding)
        && !stop()
        && let Some(max_iter) = caller.iterations_left(sol.iters)
    {
        opts.max_iter = max_iter;
        opts.use_hsde |= ray.is_none();
        let twin = crate::presolve::objective_free_twin(prob);
        let twin = solve(&twin, &opts, make_backend);
        sol.iters += twin.iters;
        match twin.status {
            QpStatus::Optimal => {
                if let Some(ray) = ray {
                    sol.status = QpStatus::DualInfeasible;
                    sol.x = ray;
                }
            }
            QpStatus::PrimalInfeasible => {
                sol.status = QpStatus::PrimalInfeasible;
                (sol.y, sol.z, sol.z_lb, sol.z_ub) = (twin.y, twin.z, twin.z_lb, twin.z_ub);
            }
            _ => {}
        }
    }
    // `tau`/`kappa` describe the iterate the first solve ended on (gh#990), and
    // so does the note.
    crate::hsde_scalars::set(before);
    crate::sigma_verdict::note_demotion(demoted && sol.status == QpStatus::OptimalInaccurate);
    sol
}

/// Whether `sol` is an `Optimal` only because its point is so far out that its
/// residual is all rounding, in a direction that is a ray by the tests of one.
///
/// [`demote_optimum_above_tol`] reads a residual above the rounding error of
/// evaluating it. At `x ~ 1e16` that error is larger than `c` itself, so
/// `Px + c ≈ 0` holds of any point there.
fn optimum_runs_off(prob: &QpProblem, sol: &QpSolution, tol: f64) -> bool {
    sol.status == QpStatus::Optimal
        && crate::active_set::recession_ray_certifies_within(prob, &sol.x, RAY_ULPS)
        && sol.kkt_residuals(prob).dual_infeasibility > tol
        && !multipliers_rule_out_a_ray(prob, sol)
}

/// Rounding errors per entry of `P` that a ray's curvature may be made of. An
/// entry of `LLᵀ` is a sum with a few of them.
const RAY_ULPS: f64 = 4.0;

/// The projection of `-c` onto the recession cone of `prob`:
///
/// ```text
/// min ½‖d‖² + cᵀd   s.t.  Pd = 0,  Ad = 0,  −Gd ∈ K,
///                         d_j ≥ 0 if x_j has a lower bound, ≤ 0 if an upper
/// ```
fn recession_system(prob: &QpProblem) -> QpProblem {
    use crate::qp::{BOUND_INF, Triplet};
    let (n, m_eq) = (prob.n, prob.m_eq());
    let mut a = prob.a.clone();
    // `Pd` is zero in any unit, and is held to an absolute tolerance.
    let size = prob.p_lower.iter().fold(0.0_f64, |m, t| m.max(t.val.abs()));
    for t in prob.p_lower.iter().filter(|t| t.val != 0.0) {
        a.push(Triplet::new(m_eq + t.row, t.col, t.val / size));
        if t.row != t.col {
            a.push(Triplet::new(m_eq + t.col, t.row, t.val / size));
        }
    }
    let side = |finite: bool, open: f64| if finite { 0.0 } else { open };
    let curved = if prob.p_lower.is_empty() { 0 } else { n };
    QpProblem {
        n,
        p_lower: (0..n).map(|j| Triplet::new(j, j, 1.0)).collect(),
        c: prob.c.clone(),
        a,
        b: vec![0.0; m_eq + curved],
        g: prob.g.clone(),
        h: prob
            .h
            .iter()
            .map(|h| side(h.abs() < BOUND_INF, *h))
            .collect(),
        lb: (0..n)
            .map(|j| side(prob.lb_of(j).abs() < BOUND_INF, f64::NEG_INFINITY))
            .collect(),
        ub: (0..n)
            .map(|j| side(prob.ub_of(j).abs() < BOUND_INF, f64::INFINITY))
            .collect(),
    }
}

/// Replace the ray of a `PrimalInfeasible` answer that does not pass
/// [`crate::certificate::farkas_certificate`] by one that does (gh#1411).
///
/// The HSDE carries the variable box as rows and accepts a ray on the margin
/// it has *there*. The certificate re-derives the box multipliers from
/// `(y, z)`, so what the box rows absorbed on a column without that bound
/// becomes residual, and a ray stopped a few iterations early can miss the
/// certificate's margin on a model that is plainly infeasible. On
/// `min −x − y  s.t.  2x + 2y ≤ −3, −y ≤ −3, x ≥ 0` (`y` free) the margin was
/// `352` against the required `1e4`.
///
/// The Farkas system itself is then solved as a QP ([`farkas_system`]): a
/// feasible, strictly convex problem whose solution tolerance *is* the ray's
/// residual. Its ray is taken only if it verifies on `prob`; the verdict, the
/// point and the iteration record never change here, so a failed attempt
/// costs time only.
fn repair_farkas_ray<F>(
    prob: &QpProblem,
    opts: &QpOptions,
    sol: QpSolution,
    make_backend: &mut F,
) -> QpSolution
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    let verifies = |y: &[f64], z: &[f64]| {
        crate::certificate::farkas_certificate(prob, &[], y, z).is_some_and(|c| c.verified)
    };
    if !opts.use_hsde
        || sol.status != QpStatus::PrimalInfeasible
        || crate::debug_stop::requested()
        || crate::deadline::expired()
        || verifies(&sol.y, &sol.z)
    {
        return sol;
    }
    let before = crate::hsde_scalars::peek();
    let ray_opts = QpOptions {
        obj_constant: 0.0,
        crossover: false,
        ..*opts
    };
    let system = farkas_system(prob);
    let sol_of_system = solve_qp_ipm_unscaled(&system, &ray_opts, make_backend, None);
    let (m_eq, m_ineq) = (prob.m_eq(), prob.m_ineq());
    let y = sol_of_system.x[..m_eq].to_vec();
    let z: Vec<f64> = sol_of_system.x[m_eq..m_eq + m_ineq]
        .iter()
        .map(|v| v.max(0.0))
        .collect();
    if !verifies(&y, &z) {
        crate::hsde_scalars::set(before);
        return sol;
    }
    // `tau`/`kappa` describe the returned ray (gh#990). This one is the primal
    // point of another problem, so there is no pair to report.
    crate::hsde_scalars::clear();
    let (z_lb, z_ub) = crate::certificate::farkas_bound_multipliers(prob, &y, &z);
    QpSolution {
        y,
        z,
        z_lb,
        z_ub,
        ..sol
    }
}

/// The least-norm Farkas ray of `prob` as a QP over `(y, z, z_lb, z_ub)`:
///
/// ```text
/// min ½‖(y, z, z_lb, z_ub)‖²
/// s.t. Aᵀy + Gᵀz − z_lb + z_ub = 0
///      bᵀy + hᵀz − lbᵀz_lb + ubᵀz_ub = −1,   z, z_lb, z_ub ≥ 0
/// ```
///
/// with one bound multiplier per *finite* bound. It is feasible exactly when
/// the rows and box of `prob` admit no point.
fn farkas_system(prob: &QpProblem) -> QpProblem {
    use crate::qp::{BOUND_INF, Triplet};
    let (n, m_eq, m_ineq) = (prob.n, prob.m_eq(), prob.m_ineq());
    let mut a = Vec::with_capacity(prob.a.len() + prob.g.len() + m_eq + m_ineq);
    a.extend(prob.a.iter().map(|t| Triplet::new(t.col, t.row, t.val)));
    a.extend(
        prob.g
            .iter()
            .map(|t| Triplet::new(t.col, m_eq + t.row, t.val)),
    );
    let rhs = prob.b.iter().chain(&prob.h).enumerate();
    a.extend(
        rhs.filter(|(_, v)| **v != 0.0)
            .map(|(k, v)| Triplet::new(n, k, *v)),
    );
    let mut nv = m_eq + m_ineq;
    for j in 0..n {
        for (sign, bound) in [(-1.0, prob.lb_of(j)), (1.0, prob.ub_of(j))] {
            if bound.abs() < BOUND_INF {
                a.push(Triplet::new(j, nv, sign));
                if bound != 0.0 {
                    a.push(Triplet::new(n, nv, sign * bound));
                }
                nv += 1;
            }
        }
    }
    let mut b = vec![0.0; n + 1];
    b[n] = -1.0;
    let mut lb = vec![0.0; nv];
    lb[..m_eq].fill(f64::NEG_INFINITY);
    QpProblem {
        n: nv,
        p_lower: (0..nv).map(|k| Triplet::new(k, k, 1.0)).collect(),
        c: vec![0.0; nv],
        a,
        b,
        g: Vec::new(),
        h: Vec::new(),
        lb,
        ub: vec![f64::INFINITY; nv],
    }
}

/// Iteration budget for the gh #293 equilibrated retry — `max_iter` in
/// general, half that for a pure LP whose first solve merely failed to
/// converge. See the call site in [`solve_qp_ipm_core`] for the full rationale
/// and the corpus measurements behind the halving.
fn equilibrated_retry_budget(prob: &QpProblem, first: QpStatus, max_iter: usize) -> usize {
    let is_lp = prob.p_lower.iter().all(|t| t.val == 0.0);
    let certify_or_reject = matches!(
        first,
        QpStatus::IterationLimit | QpStatus::OptimalInaccurate
    );
    if is_lp && certify_or_reject {
        max_iter / 2
    } else {
        max_iter
    }
}

/// Run an equilibrated solve: Ruiz-scale `prob`, solve the scaled problem with
/// the driver selected by `use_hsde`, and unscale the result back to the
/// original problem's coordinates. Shared by the HSDE convergence fallback
/// (`use_hsde = true`) and the dual-infeasibility reverify guard
/// (`use_hsde = false`, the direct driver, which exposes the true curvature of
/// a tiny Hessian to the recession test).
fn equilibrated_solve<F>(
    prob: &QpProblem,
    opts: &QpOptions,
    use_hsde: bool,
    make_backend: &mut F,
    hook: Option<&mut dyn DebugHook>,
) -> QpSolution
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    let (scaled, scaling) = crate::equilibrate::equilibrate(prob);
    let inner = QpOptions {
        equilibrate: false,
        use_hsde,
        // The equilibrated objective is `σ` times the original's, so the
        // objective constant travels with it (`σ = 1` for a QP; only a pure
        // LP's cost normalization makes this anything else).
        obj_constant: opts.obj_constant * scaling.sigma(),
        ..*opts
    };
    // A hook rides into the *scaled* problem: this is the driver the caller's
    // solve actually runs, so it is the one a debugger has to watch, and the
    // blocks it sees are the Ruiz-scaled ones (the returned solution is
    // unscaled below, as always).
    let mut sol = solve_qp_ipm_unscaled(&scaled, &inner, &mut *make_backend, hook);
    scaling.unscale_solution(prob, &mut sol);
    if use_hsde {
        return sol;
    }
    let claimed_optimal = sol.status == QpStatus::Optimal;
    let sol = demote_false_equilibrated_optimum(prob, sol, opts.tol);
    // gh#1429: the gate is right to refuse the point, but the model may still
    // be solvable, and two things in the *scaled* solve can stop it short:
    //
    // * The static regularization. Ruiz brings the smallest eigenvalue of an
    //   ill-conditioned `P` below `reg` (`1e-12` against `1e-10`), and a step
    //   then covers only `λ/(λ + reg)` of the distance along it. The solve
    //   crawls, and stops on a scaled residual that is no longer small in the
    //   caller's units. Without `reg` the same model takes one step.
    // * A loose `tol`, which stops a step before the caller's units need.
    //
    // So solve again at `TIGHT_RETRY_TOL`, first without `reg` and then with
    // it, for a model whose KKT matrix needs it to factor. Each result goes
    // through the same gate, so nothing is accepted that it would refuse.
    if !claimed_optimal || sol.status == QpStatus::Optimal {
        return sol;
    }
    let tol = opts.tol.min(TIGHT_RETRY_TOL);
    let mut spent = sol.iters;
    // Never repeat a solve that was already refused.
    let mut tried = vec![(opts.reg, opts.tol)];
    for reg in [0.0, opts.reg] {
        if tried.contains(&(reg, tol)) {
            continue;
        }
        tried.push((reg, tol));
        let left = opts.max_iter.saturating_sub(spent);
        if left == 0 || crate::deadline::expired() {
            break;
        }
        let tight = QpOptions {
            tol,
            reg,
            max_iter: left,
            ..inner
        };
        let mut retry = solve_qp_ipm_unscaled(&scaled, &tight, &mut *make_backend, None);
        scaling.unscale_solution(prob, &mut retry);
        let mut retry = demote_false_equilibrated_optimum(prob, retry, opts.tol);
        spent += retry.iters;
        if retry.status == QpStatus::Optimal {
            // Every run was spent on this answer.
            retry.iters = spent;
            return retry;
        }
    }
    QpSolution {
        iters: spent,
        ..sol
    }
}

/// The tolerance [`equilibrated_solve`] finishes at when the point a looser
/// `tol` stopped on is refused in the caller's units (gh#1429). It is the
/// default `tol`; a solve at the default or tighter keeps its own.
const TIGHT_RETRY_TOL: f64 = 1e-8;

/// Re-check a direct-driver `Optimal` **in the caller's own coordinates**, and
/// demote it when it does not survive the trip back out of the Ruiz metric.
///
/// The direct driver's convergence test — absolute or scale-relative — is
/// applied to the *equilibrated* problem, and that is not the same statement as
/// optimality of the point the caller receives. Ruiz is a diagonal change of
/// variables `x = Dc x̂` whose dual map divides by `Dc`, so a `Dc` spanning many
/// decades multiplies the recovered dual residual by up to `1/min Dc`. On
/// `feasible_x0_sentinel_bound` (coefficients from `1e-320` to `1e30`, so
/// `min Dc ≈ 6e-16`) the returned iterate reads `‖r_d‖ = 2.3e-9` in the scaled
/// metric — comfortably converged — and `2.3` in the user's, at an objective of
/// `1.30` against a true `0`. That is the same class of false success gh #414
/// caught on the HSDE side, arriving through the opposite door: there the
/// unscaled test was blind and the equilibrated one decisive, here it is the
/// equilibrated test that is blind. So neither metric is trusted alone — a
/// point has to look optimal in *both* to keep the verdict.
///
/// Costs nothing on a solve that converged outright: a point whose *absolute*
/// KKT error in the user's coordinates is already within `tol` needs no
/// argument at all and short-circuits before any extra work.
///
/// Demotes to [`QpStatus::NumericalFailure`] rather than
/// [`QpStatus::OptimalInaccurate`], for the reason [`verify_or_repair_optimum`]
/// gives: "usable at reduced accuracy" still reports `ok` / exit 0 through the
/// CLI, which a point this far out is not.
fn demote_false_equilibrated_optimum(prob: &QpProblem, sol: QpSolution, tol: f64) -> QpSolution {
    if sol.status != QpStatus::Optimal
        || sol.kkt_residuals(prob).kkt_error() <= tol
        || normalized_optimum_is_genuine_relative(prob, &sol)
    {
        return sol;
    }
    QpSolution {
        status: QpStatus::NumericalFailure,
        ..sol
    }
}

/// The relative-KKT cut separating a genuine optimum from a scaling artifact,
/// shared by [`equilibrated_kkt_rel`] (gh #414) and
/// [`normalized_optimum_is_genuine_relative`] (gh #324). It is also the ceiling
/// on [`sigma_path_rel_tol`], so the `σ` path is never *looser* than this.
///
/// Measured on the #414 family, the false optima land in `2e-2‥1.2e2` and the
/// repaired optima of the very same problems in `1e-12‥1e-9`; the #286
/// huge-magnitude solves — genuine optima that only the *relative* arm can
/// certify, the regime most at risk of being rejected here — sit at `4e-10` and
/// `1.5e-8`. The cut therefore has better than an order of margin above every
/// genuine solve and four below every observed failure.
const FALSE_OPTIMUM_REL_TOL: f64 = 1e-3;

/// `sol`'s KKT residual relative to the scale of its own terms, measured **in
/// the Ruiz-equilibrated metric** — the scale-invariant answer to "is this
/// actually a KKT point of `prob`?".
///
/// Each residual is normalized by the natural magnitude of its own terms, the
/// same shape as HSDE's in-loop relative test (`crate::hsde`): stationarity by
/// the gradient scale `‖P̂x̂‖ ∨ ‖ĉ‖ ∨ ‖Ĝᵀẑ‖ ∨ ‖Âᵀŷ‖ ∨ ‖ẑ_lb‖ ∨ ‖ẑ_ub‖`, primal
/// by the rhs scale, and complementarity by the **objective** magnitude (its
/// terms `ŝᵢẑᵢ` are the duality gap's, and the gap's scale is the objective's,
/// not the gradient's — normalizing complementarity by a gradient scale that
/// Ruiz has pulled down to `O(1)` while `ŝᵀẑ` stays invariant would reject the
/// #286 huge-magnitude optima).
///
/// What makes it work where the *unscaled* relative test
/// ([`normalized_optimum_is_genuine`]) does not is the metric, not the formula.
/// Normalizing by a *global* ∞-norm in the original coordinates is blind to a
/// spread in the **variable** scales: one badly-scaled column makes `‖Px‖∞`
/// enormous, and dividing every component's residual by it grants a blanket
/// relaxation to the well-scaled components, where the real violation lives. On
/// the #414 family — `x_i ~ 1e-6‥1e6`, `cond(P) ~ 1e24`, trivially
/// well-conditioned after `z = x/s` — the returned point's unscaled relative
/// residual reads `2e-4`, inside any sane cut, while its true error is `O(1e3)`.
/// Ruiz equilibration is exactly the diagonal change of variables that removes
/// that spread, so in the scaled problem every variable and every row carries an
/// `O(1)` scale and no column can mask another: measured there, the same point
/// reads `1.2e2` against `2.9e-10` for the true optimum.
///
/// Orthant/box only: Ruiz is a per-row scaling, which is unsound for a
/// non-orthant cone (see [`crate::equilibrate`]), so callers must gate on the
/// cones being nonnegative.
fn equilibrated_kkt_rel(prob: &QpProblem, sol: &QpSolution, obj_constant: f64) -> f64 {
    equilibrated_kkt_rel_parts(prob, sol, obj_constant).kkt_error()
}

/// The three components [`equilibrated_kkt_rel`] takes the max of, each already
/// divided by its own normalizer — a [`QpResiduals`] holding *relative* numbers
/// rather than absolute ones.
///
/// Exposed because the active-set driver's post-loop adjudication (gh #641)
/// needs them separately: it relaxes only the stationarity and complementarity
/// terms to the relative measure and keeps primal feasibility absolute, in the
/// user's own coordinates. See `crate::active_set::adjudicated_kkt_error` for
/// why that split is the whole safety property. That path is orthant/box by
/// construction, satisfying the cone restriction above.
pub(crate) fn equilibrated_kkt_rel_parts(
    prob: &QpProblem,
    sol: &QpSolution,
    obj_constant: f64,
) -> QpResiduals {
    let (scaled, scaling) = crate::equilibrate::equilibrate(prob);
    let ssol = scaling.scale_solution(sol);
    let res = ssol.kkt_residuals(&scaled);
    let mut px = vec![0.0; scaled.n];
    scaled.p_mul(&ssol.x, &mut px);
    let mut gtz = vec![0.0; scaled.n];
    scaled.gt_mul(&ssol.z, &mut gtz);
    let mut aty = vec![0.0; scaled.n];
    scaled.at_mul(&ssol.y, &mut aty);
    let mut gx = vec![0.0; scaled.m_ineq()];
    scaled.g_mul(&ssol.x, &mut gx);
    let mut ax = vec![0.0; scaled.m_eq()];
    scaled.a_mul(&ssol.x, &mut ax);
    let gscale = inf_norm(&px)
        .max(inf_norm(&scaled.c))
        .max(inf_norm(&gtz))
        .max(inf_norm(&aty))
        .max(inf_norm(&ssol.z_lb))
        .max(inf_norm(&ssol.z_ub))
        .max(1.0);
    let pscale = inf_norm(&scaled.b)
        .max(inf_norm(&scaled.h))
        .max(inf_norm(&gx))
        .max(inf_norm(&ax))
        .max(1.0);
    // The objective of the *scaled* problem, not `sol.obj`. Every other
    // quantity here is measured in the equilibrated metric, and for a pure LP
    // the equilibration carries a cost scaling σ = 1/max|ĉ| that multiplies
    // `ĉ`, `ẑ` and hence both the dual residual and `ŝᵀẑ`. Dividing a
    // σ-scaled complementarity by an unscaled objective would leave the ratio
    // off by σ — up to `1e8` either way, a false accept on a large-cost LP and
    // a false *reject* on a tiny-cost one. Recomputing here keeps numerator
    // and denominator in one metric, and `σ` cancels exactly. (A QP keeps
    // σ = 1, so this is a no-op there.)
    // ...plus the caller's degree-0 objective term (`QpOptions::obj_constant`,
    // gh #689), in that same metric — the equilibration multiplies the
    // objective by `σ`, so the constant does too. `QpProblem` models
    // `½xᵀPx + cᵀx` only, so on a model whose objective carries a constant the
    // sum above is the caller's objective *displaced* by it, and normalizing by
    // the displaced value is what gh #712 was: `scaled_feasible_a` minimizes
    // `Σ(xᵢ−aᵢ)²` with `Σaᵢ² ≈ 5e11`, so a point whose absolute KKT error is
    // `2.3e3` read `4.6e-9` here and was certified. Told the constant, the
    // normalizer measures the objective the caller actually reads (`~0` at that
    // point, so the `max(1.0)` floor governs) and the same point reads `2.3e3`.
    // `0.0` — the default, and every library caller that does not set it — is
    // the tightest choice and leaves this bit-for-bit unchanged, which is what
    // keeps the gh #286 huge-magnitude optima (genuine large objectives, no
    // constant) certified by the only arm that can certify them.
    //
    // Note what the correction does on a least-squares model *at* its optimum:
    // the quadratic form and the constant are equal and opposite, their sum is
    // `~0`, the `max(1.0)` floor governs, and this arm silently becomes an
    // absolute test. That is right — the caller's objective really is `O(1)`
    // there — but it means the numerator can no longer be a product that only
    // large data made large, which is why the complementarity it divides is
    // [`resolvable_complementarity`] and not the raw residual.
    let cscale = (ssol
        .x
        .iter()
        .zip(&px)
        .zip(&scaled.c)
        .map(|((&xi, &pxi), &ci)| 0.5 * xi * pxi + ci * xi)
        .sum::<f64>()
        + obj_constant * scaling.sigma())
    .abs()
    .max(1.0);
    QpResiduals {
        primal_infeasibility: res.primal_infeasibility / pscale,
        // The box term rides the same primal normalizer as the aggregate it is
        // part of; no caller of this function reads it (the adjudication looks
        // at the three aggregates), but leaving it unnormalized would make it
        // incomparable with the `primal_infeasibility` beside it.
        bound_violation: res.bound_violation / pscale,
        dual_infeasibility: res.dual_infeasibility / gscale,
        complementarity: resolvable_complementarity(&scaled, &ssol) / cscale,
    }
}

/// The slack `a − b` is a difference of two computed quantities, so it is
/// quantised in units of `ε · max(|a|, |b|)`: no iterate can place it strictly
/// between `0` and that quantum, and which side of the quantum it lands on is
/// arithmetic luck rather than a statement about the point. `κ` covers the
/// accumulation over a row's nonzeros and the linear solve's conditioning on
/// top of the single subtraction — the same reading of "numerically zero", and
/// the same constant, the NLP-side primal residual uses
/// (`pounce_algorithm`'s `ROW_NOISE_KAPPA` / `primal_noise_floor_kappa`,
/// gh #446, gh #528).
const SLACK_NOISE_KAPPA: f64 = 64.0;

/// Whether a slack of `slack` between two quantities of size `magnitude` is
/// distinguishable from zero at all. See [`SLACK_NOISE_KAPPA`].
fn slack_is_resolvable(slack: f64, magnitude: f64) -> bool {
    slack.abs() > SLACK_NOISE_KAPPA * f64::EPSILON * magnitude
}

/// `max_i |sᵢ zᵢ|` over the complementarity pairs whose **slack is resolvable**
/// — the pairs where a nonzero product is evidence of anything (gh #712).
///
/// A pair whose slack sits under its own rounding quantum is complementary as
/// far as double precision can tell: the iterate is *at* that bound, and the
/// product it forms with a large multiplier measures the quantum, not a
/// violation. Counting it turns the scale-relative test into a floor on the
/// **data** scale — on `feasible_x0_wide_scale` the bound presolve derives for
/// `x₁` is `1.4e-8` wide next to `|x₁| ≈ 7.1e5` (`46` ulps), the converged
/// iterate sits `7e-9` inside it, and against a multiplier of `1.8e7` that is
/// a product of `0.13` on a point that matches the NLP oracle to 13 digits.
///
/// It does not soften a real violation: on `scaled_feasible_a`, the model this
/// measure exists to reject, the offending slack is `5e-6` against a quantum of
/// `8.5e-12` — six orders resolvable, and counted.
///
/// Only the *relative* measure abstains. The absolute residual
/// ([`QpSolution::kkt_residuals`]) is untouched, and it is what
/// [`optimum_is_genuine`] consults first.
fn resolvable_complementarity(prob: &QpProblem, sol: &QpSolution) -> f64 {
    let mut gx = vec![0.0; prob.m_ineq()];
    prob.g_mul(&sol.x, &mut gx);
    let mut comp = 0.0_f64;
    for ((&hi, &gxi), &zi) in prob.h.iter().zip(&gx).zip(&sol.z) {
        let s = hi - gxi;
        if slack_is_resolvable(s, hi.abs().max(gxi.abs())) {
            comp = comp.max((s * zi).abs());
        }
    }
    for i in 0..prob.n {
        let (lb, ub, xi) = (prob.lb_of(i), prob.ub_of(i), sol.x[i]);
        if lb > -1e19 && slack_is_resolvable(xi - lb, xi.abs().max(lb.abs())) {
            comp = comp.max(((xi - lb) * sol.z_lb[i]).abs());
        }
        if ub < 1e19 && slack_is_resolvable(ub - xi, xi.abs().max(ub.abs())) {
            comp = comp.max(((ub - xi) * sol.z_ub[i]).abs());
        }
    }
    comp
}

/// Whether an `Optimal` verdict is backed by a point that really is one.
///
/// Short-circuits on the *absolute* KKT residual: a point already accurate to
/// `tol` in the original coordinates is unimpeachable, needs no metric
/// argument, and pays nothing for this check — which is every well- and
/// moderately-scaled solve. Only a solve that reached `Optimal` through HSDE's
/// scale-*relative* convergence arm (`crate::hsde::relative_stop_permitted`,
/// the arm that opens once absolute `tol` accuracy is below the
/// finite-precision floor) is measured in the equilibrated metric.
fn optimum_is_genuine(prob: &QpProblem, sol: &QpSolution, tol: f64, obj_constant: f64) -> bool {
    sol.kkt_residuals(prob).kkt_error() <= tol
        || equilibrated_kkt_rel(prob, sol, obj_constant) <= FALSE_OPTIMUM_REL_TOL
}

/// Re-check an HSDE `Optimal` and, when it is a scaling artifact, repair or
/// demote it — never let a false success out (gh #414).
///
/// HSDE certifies convergence on *scale-relative* residuals once the problem's
/// natural scale puts absolute `tol` accuracy below the finite-precision floor
/// (`hsde::relative_stop_permitted`). Those normalizers are global ∞-norms, so
/// on a QP whose **variables** span many decades they are dominated by the
/// worst-scaled column and the test stops bounding the error in every other
/// direction: the embedding reports `Optimal` at a point whose own
/// `kkt_error` is `8.3e3` and whose objective is `67.13` against a true
/// `-3.96`. Downstream this is a success everywhere — `success=True` from
/// `solve_qp`, `SolveSucceeded` / `solve_result_num=0` / exit 0 from the
/// AMPL/Pyomo/GAMS drivers — so the wrong point is consumed as an answer.
///
/// The instance is not hard: it is well-conditioned after a diagonal rescaling,
/// which is precisely what Ruiz equilibration finds. So when the verdict fails
/// [`optimum_is_genuine`], re-solve equilibrated — the same repair gh #293
/// already applies to a *non*-converged HSDE solve, extended to the case where
/// the driver wrongly believes it converged. On the reported instance that
/// retry returns the oracle's `-3.958501808`.
///
/// If the retry cannot certify a genuine optimum either, the original verdict
/// is demoted to [`QpStatus::NumericalFailure`] rather than upgraded: the
/// solver has no certified answer, and saying so is the floor this function
/// guarantees. `OptimalInaccurate` would be the wrong demotion — it means
/// "usable at reduced accuracy" and still reports `ok` / exit 0 through the CLI,
/// which a relative residual of `1e-3` or worse is not.
///
/// A no-op unless the solve is HSDE-with-equilibration-allowed and ended
/// `Optimal`; the direct driver already runs *inside* the equilibrated metric
/// (its absolute test is applied to the Ruiz-scaled problem), so it cannot
/// reach this failure.
fn verify_or_repair_optimum<F>(
    prob: &QpProblem,
    opts: &QpOptions,
    sol: QpSolution,
    make_backend: &mut F,
) -> QpSolution
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    if !(opts.use_hsde && opts.equilibrate)
        || sol.status != QpStatus::Optimal
        || optimum_is_genuine(prob, &sol, opts.tol, opts.obj_constant)
    {
        return sol;
    }
    let sol_scalars = crate::hsde_scalars::peek();
    let (retry, retry_scalars) = crate::hsde_scalars::tracked(|| {
        equilibrated_solve(prob, opts, /* use_hsde */ true, make_backend, None)
    });
    let genuine = |c: &QpSolution| {
        c.status == QpStatus::Optimal && optimum_is_genuine(prob, c, opts.tol, opts.obj_constant)
    };
    let err = |c: &QpSolution| c.kkt_residuals(prob).kkt_error();
    // A retry accurate to `tol` in the caller's own coordinates is
    // unimpeachable -- this function's own first test says so -- so stop here
    // and pay nothing more. This is the common repair.
    if genuine(&retry) && err(&retry) <= opts.tol {
        crate::hsde_scalars::set(retry_scalars);
        return retry;
    }
    // gh #846: otherwise the equilibrated *embedding* is not obviously the
    // best answer available, and on an ill-conditioned box QP it measurably is
    // not. Measured on a 9-variable diagonal box QP with `eig = [1e7 .. 1e13]`,
    // where the closed form is `clamp(t, -1, 1)` and needs no solver:
    //
    // | candidate                  | kkt_error | equil. rel | genuine | ‖x−x*‖∞ |
    // |----------------------------|-----------|------------|---------|---------|
    // | the point handed in        | 1.30e2    | 4.77e-3    | no      | 9.5e-7  |
    // | equilibrated HSDE retry    | 1.26e2    | 1.96e-10   | yes     | 1.1e-5  |
    // | equilibrated DIRECT driver | 1.22e-4   | 7.58e-24   | yes     | 1.1e-16 |
    //
    // The retry is genuine, so it used to be returned unconditionally -- and
    // it is *twelve times worse in x* than the point it replaced, while a
    // third candidate that is better on every measure at once (six orders of
    // absolute KKT, fourteen of equilibrated relative, eleven of `x`) was
    // never asked for. The embedding's stopping test normalizes its gap by the
    // objective's magnitude, which on data of this scale buys slack the direct
    // driver's absolute test does not.
    //
    // So both are asked, and the choice is made on **absolute `kkt_error` in
    // the caller's own coordinates** -- the caller's own definition of the
    // thing, and a ranking rather than another threshold to calibrate. Only
    // genuine candidates are eligible, so this cannot promote a point gh #414
    // exists to reject; it only stops that guard from settling for the first
    // acceptable answer when a better one is one solve away.
    //
    // The extra solve is on the repair path only, which is reached solely when
    // a claimed optimum has already failed [`optimum_is_genuine`].
    // `equilibrated_solve(.., use_hsde = false, ..)` is the same call this
    // function's neighbour already makes to refute a spurious unboundedness
    // certificate, on the same LP/QP-only entry point, so it carries no new
    // exposure to cone-carrying problems.
    let (direct, direct_scalars) = crate::hsde_scalars::tracked(|| {
        equilibrated_solve(prob, opts, /* use_hsde */ false, make_backend, None)
    });
    // gh#990: report the `tau`/`kappa` of whichever candidate is returned —
    // `None` for a pure direct-driver answer, never the discarded run's.
    let best = [(retry, retry_scalars), (direct, direct_scalars)]
        .into_iter()
        .filter(|(c, _)| genuine(c))
        .min_by(|(a, _), (b, _)| err(a).total_cmp(&err(b)));
    match best {
        Some((c, sc)) => {
            crate::hsde_scalars::set(sc);
            c
        }
        // Neither could certify. The original verdict is demoted rather than
        // upgraded: the solver has no certified answer, and saying so is the
        // floor this function guarantees.
        None => {
            crate::hsde_scalars::set(sol_scalars);
            QpSolution {
                status: QpStatus::NumericalFailure,
                ..sol
            }
        }
    }
}

/// The bounds-aware orthant solve without equilibration (the historical
/// [`solve_qp_ipm`] body). Factored out so [`solve_qp_ipm`] can wrap it with
/// Ruiz scaling.
fn solve_qp_ipm_unscaled<F>(
    prob: &QpProblem,
    opts: &QpOptions,
    make_backend: F,
    hook: Option<&mut dyn DebugHook>,
) -> QpSolution
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    if !prob.has_bounds() {
        let cone = CompositeCone::single_nonneg(prob.m_ineq());
        return solve_qp_core(prob, &cone, opts, None, make_backend, hook);
    }
    let (expanded, bound_rows) = expand_bounds(prob);
    let cone = CompositeCone::single_nonneg(expanded.m_ineq());
    let sol = solve_qp_core(&expanded, &cone, opts, None, make_backend, hook);
    split_bound_duals(prob, &bound_rows, sol)
}

/// Solve a convex LP / QP with an interactive [`DebugHook`] attached: the
/// hook is fired at each interior-point checkpoint (iteration start, after
/// the Newton step, after the step is applied, and at termination) so a
/// debugger can step, inspect, and break on the solve.
///
/// **This is [`solve_qp_ipm`] with a hook, not a parallel implementation.**
/// It is the same function body, reached with `hook = Some(..)`, so driver
/// selection (`use_hsde`), Ruiz equilibration, the `σ` cost normalization,
/// every verify-and-retry guard and the LP crossover all run exactly as they
/// do without a debugger attached, and the returned solution is unchanged.
/// That identity is the point (gh #892): a debugger that substitutes a
/// different algorithm is debugging a run the user never shipped.
///
/// The hook rides the *primary* solve. The recovery re-solves — the
/// equilibrated retry, the `σ` re-solve, the reverify, the infeasibility twin
/// — run unhooked, so what the debugger observes is the solve proper. Which
/// blocks it sees follows from the driver that solve actually uses: the HSDE
/// drivers expose the embedding (with `tau`/`kappa`), the direct driver the
/// user's variables; finite bounds are expanded into a trailing nonnegative
/// block either way and surface in `s`/`z`.
pub fn solve_qp_ipm_debug<F>(
    prob: &QpProblem,
    opts: &QpOptions,
    hook: &mut dyn DebugHook,
    make_backend: F,
) -> QpSolution
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    crate::deadline::with_deadline(opts.time_limit, || {
        // gh #880: see `solve_socp_ipm`. Outside `debug_stop::with_scope` so
        // the frame spans everything the scoped body may retry.
        let (sol, sigma_uncertified) = crate::sigma_verdict::tracking(|| {
            crate::debug_stop::with_scope(|| {
                solve_qp_ipm_scoped(prob, opts, make_backend, Some(hook))
            })
        });
        demote_uncertified_sigma_optimum(sol, sigma_uncertified)
    })
}

thread_local! {
    /// Set while a warm leg with a cold fallback behind it is running, the
    /// only context in which [`PrimalStall`] may end the direct driver early
    /// (gh #988 review). A scoped flag rather than a [`QpOptions`] field: it is
    /// a property of the call path, not something a caller should set.
    static STALL_EXIT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The warm (direct-driver) leg alone: pinned columns snapped onto their pin,
/// the inner solve, and the gates every exit passes through. No fallback.
fn solve_qp_ipm_warm_leg<F>(
    prob: &QpProblem,
    opts: &QpOptions,
    warm: &QpWarmStart,
    make_backend: &mut F,
) -> QpSolution
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    // gh #988: columns with `lb == ub` are removed by the cold path's
    // fixed-variable handling, so a warm point off the pin only
    // pushes the direct method away from the only feasible value.
    let pinned;
    let warm = if (0..prob.n).any(|i| {
        prob.lb_of(i) == prob.ub_of(i) && warm.x.get(i).is_some_and(|&x| x != prob.lb_of(i))
    }) {
        let mut w = warm.clone();
        for i in 0..prob.n {
            if prob.lb_of(i) == prob.ub_of(i) && i < w.x.len() {
                w.x[i] = prob.lb_of(i);
            }
        }
        pinned = w;
        &pinned
    } else {
        warm
    };
    let prev = STALL_EXIT.with(|c| c.replace(true));
    let (inner, sigma_uncertified) = crate::sigma_verdict::tracking(|| {
        solve_qp_ipm_warm_inner(prob, opts, warm, &mut *make_backend)
    });
    STALL_EXIT.with(|c| c.set(prev));
    // One gate over every exit of the body below — see [`finite_or_failed`].
    // A warm `Optimal` above `tol` in the verdict measure is demoted *here*,
    // so the cold leg gets its chance at a clean answer (gh#984 review).
    demote_optimum_above_tol(
        prob,
        finite_or_failed(
            prob,
            demote_uncertified_sigma_optimum(inner, sigma_uncertified),
        ),
        opts,
    )
}

/// Does a warm leg's result need the cold leg behind it? A clean verdict
/// (optimal, or a certified infeasibility) does not, though a `DualInfeasible`
/// still goes through [`settle_feasibility`].
fn warm_needs_cold(sol: &QpSolution) -> bool {
    !crate::deadline::expired()
        && matches!(
            sol.status,
            QpStatus::NumericalFailure | QpStatus::IterationLimit | QpStatus::OptimalInaccurate
        )
}

/// Pick between a warm leg and the cold leg run behind it, charging **both**
/// legs' iterations to whichever is returned (gh #988 review: an inaccurate
/// warm result that was kept used to report only its own count, hiding the
/// cold solve that was spent deciding to keep it).
///
/// The cold result wins when it is a clean verdict, or when the warm leg did
/// not even reach reduced accuracy. Otherwise the warm `OptimalInaccurate` is
/// the better of two unclean answers and is kept.
fn merge_warm_cold(warm: QpSolution, cold: QpSolution) -> QpSolution {
    let total = warm.iters + cold.iters;
    let cold_clean = matches!(
        cold.status,
        QpStatus::Optimal | QpStatus::PrimalInfeasible | QpStatus::DualInfeasible
    );
    let mut out = if cold_clean || warm.status != QpStatus::OptimalInaccurate {
        cold
    } else {
        warm
    };
    out.iters = total;
    out
}

/// The warm solve plus its cold fallback on `prob` as given (no fixed-column
/// elimination, no deadline frame — both applied by [`solve_qp_ipm_warm`]).
///
/// gh #988: a warm start that cannot help must degrade to the cold path. The
/// warm leg runs the direct infeasible-start method, which on an infeasible
/// neighbour or a stiff fixed-column model ends in `NumericalFailure` /
/// `IterationLimit` where the cold HSDE solve certifies or converges.
fn solve_qp_ipm_warm_with_fallback<F>(
    prob: &QpProblem,
    opts: &QpOptions,
    warm: &QpWarmStart,
    make_backend: &mut F,
) -> QpSolution
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    let sol = solve_qp_ipm_warm_leg(prob, opts, warm, make_backend);
    let ran_off = !crate::deadline::expired() && optimum_runs_off(prob, &sol, opts.tol);
    if warm_needs_cold(&sol) || ran_off {
        let cold = solve_qp_ipm(prob, opts, &mut *make_backend);
        merge_warm_cold(sol, cold)
    } else {
        // gh#1427: the cold leg settles its own `DualInfeasible`, so only a
        // kept warm one still needs it.
        let was_ray = sol.status == QpStatus::DualInfeasible;
        let (mut sol, spent) = settle_feasibility(prob, sol, |twin| {
            solve_feasibility_twin(twin, opts, make_backend)
        });
        if was_ray {
            sol = repair_farkas_ray(prob, opts, sol, make_backend);
        }
        let iters = sol.iters + spent;
        finite_or_failed(prob, QpSolution { iters, ..sol })
    }
}

/// Solve a convex QP starting from a warm point (typically a previous
/// solution of a nearby problem). See [`QpWarmStart`] for the centering
/// strategy and when warm starting helps.
///
/// Identical to [`solve_qp_ipm`] except the interior-point iteration is
/// seeded from `warm` instead of the cold default. The *solution* is
/// independent of the start (the IPM converges to the same KKT point); a
/// good warm start only reduces the iteration count.
///
/// **Work and `iters`.** The call runs at most one warm (direct-driver) leg
/// and, when that leg ends without a clean verdict, one cold HSDE leg behind
/// it — each capped at `opts.max_iter`. When `prob` has pinned columns both
/// legs run on the pin-eliminated problem and the result is lifted; only if a
/// certificate found there does not verify on the full problem is a cold solve
/// of the full problem added. A warm `DualInfeasible` adds one solve of the
/// objective-free problem, which settles whether any point is feasible
/// (gh#1427). `iters` is the **total** number of interior-point
/// iterations every leg that ran spent, whichever leg's answer is returned.
pub fn solve_qp_ipm_warm<F>(
    prob: &QpProblem,
    opts: &QpOptions,
    warm: &QpWarmStart,
    make_backend: F,
) -> QpSolution
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    let mut make_backend = make_backend;
    crate::deadline::with_deadline(opts.time_limit, || {
        if crate::deadline::expired() {
            return timed_out_solution(prob);
        }
        in_natural_units(prob, &[], opts, |prob, opts, units| {
            let scaled = units.map(|u| u.scale_warm_start(warm));
            solve_qp_ipm_warm_scoped(
                prob,
                opts,
                scaled.as_ref().unwrap_or(warm),
                &mut make_backend,
            )
        })
    })
}

/// The body of [`solve_qp_ipm_warm`].
fn solve_qp_ipm_warm_scoped<F>(
    prob: &QpProblem,
    opts: &QpOptions,
    warm: &QpWarmStart,
    make_backend: &mut F,
) -> QpSolution
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    // gh #880: see `solve_socp_ipm`. This entry forces a non-HSDE
    // options struct today, so it cannot reach `record` — but the
    // invariant the `record` assertion states is "every entry installs
    // the frame", and leaving the one exception to be rediscovered is
    // how F8 happened.
    // The lifted reduced answer is judged again on the full problem.
    let framed = |sol: QpSolution| {
        let sol = demote_optimum_above_tol(prob, sol, opts);
        if crate::deadline::expired() {
            mark_timed_out(sol)
        } else {
            sol
        }
    };
    // gh #988 (second pass): columns with `lb == ub` are *eliminated*
    // before the direct method runs. Expanded to rows they read
    // `x <= v` and `-x <= -v`, a pair with no interior: the slack
    // pair is forced to zero and the infeasible-start iteration
    // stalls (the multi-week production LP with the first weeks
    // pinned: iteration_limit at 199 where the cold HSDE solve
    // takes 32). Substituting the pin out leaves a well-posed
    // problem whose warm start behaves like any other.
    //
    // gh #988 (review): the cold fallback runs on the *reduced* problem
    // too, and its verdict is lifted rather than re-derived. The second
    // pass chained reduced-warm, reduced-cold, full-warm and full-cold,
    // up to four `max_iter` budgets for one call. The reduction is exact
    // (`x_F = v` substituted, the dropped rows hold), so a reduced optimum
    // is a full optimum and a reduced certificate lifts to a full one --
    // which is checked, not assumed, before it is returned.
    if let Some(red) = FixedColumns::eliminate(prob, opts.tol) {
        let w = red.project_warm(warm);
        let red_opts = QpOptions {
            obj_constant: opts.obj_constant + red.obj_shift,
            ..*opts
        };
        let rsol = solve_qp_ipm_warm_with_fallback(&red.prob, &red_opts, &w, &mut *make_backend);
        return match rsol.status {
            QpStatus::PrimalInfeasible | QpStatus::DualInfeasible => {
                let spent = rsol.iters;
                match red.lift_certificate(prob, rsol, opts) {
                    Some(sol) => framed(sol),
                    None => {
                        let mut sol = solve_qp_ipm(prob, opts, &mut *make_backend);
                        sol.iters += spent;
                        framed(sol)
                    }
                }
            }
            _ => framed(red.lift(prob, rsol, opts.obj_constant)),
        };
    }
    framed(solve_qp_ipm_warm_with_fallback(
        prob,
        opts,
        warm,
        &mut *make_backend,
    ))
}

fn solve_qp_ipm_warm_inner<F>(
    prob: &QpProblem,
    opts: &QpOptions,
    warm: &QpWarmStart,
    make_backend: F,
) -> QpSolution
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    // Warm-starting requires the direct infeasible-start solver: HSDE
    // self-starts and ignores a warm point (see `QpOptions::use_hsde`). So this
    // path always runs the direct method, independent of the (HSDE) default —
    // otherwise the warm start would silently do nothing. A caller that
    // warm-starts is doing nearby reoptimization (a known-solvable
    // neighborhood), where the direct path's fragility is not a concern.
    // Screen the variable box before equilibration and bound expansion
    // (gh #295, gh #491). Equilibration is a diagonal congruence and scales
    // the bounds with the variables, so a crossing survives it — but only the
    // *unscaled* widths are comparable to `CROSSED_BOX_TOL`, which is why the
    // screen runs here and not after.
    let snapped;
    let prob = match screen_variable_box(prob) {
        BoxScreen::Feasible => prob,
        BoxScreen::Empty => return trivial_primal_infeasible_solution(prob),
        BoxScreen::Snapped(p) => {
            snapped = p;
            &snapped
        }
    };
    // gh#1138: a row with no `x` in it that its constant violates.
    if let Some(sol) = constant_row_certificate(prob, None) {
        return sol;
    }
    let direct = QpOptions {
        use_hsde: false,
        equilibrate: false,
        ..*opts
    };
    // (`direct.obj_constant` is fixed up below for the equilibrated branch,
    // whose scaled objective carries the cost scaling `σ`.)
    // Equilibrate (default on) just as the cold path does, mapping the
    // warm-start point into the scaled coordinates so the warm benefit is
    // preserved and the two paths run on identically-conditioned data.
    if opts.equilibrate {
        let (scaled, scaling) = crate::equilibrate::equilibrate(prob);
        let scaled_warm = scaling.scale_warm_start(warm);
        let direct = QpOptions {
            obj_constant: direct.obj_constant * scaling.sigma(),
            ..direct
        };
        let mut sol = solve_qp_ipm_warm_inner(&scaled, &direct, &scaled_warm, make_backend);
        scaling.unscale_solution(prob, &mut sol);
        // Same re-check the cold equilibrated path applies: a verdict reached
        // inside the Ruiz metric is not yet a statement about the point the
        // caller receives. See [`demote_false_equilibrated_optimum`].
        return demote_false_equilibrated_optimum(prob, sol, opts.tol);
    }
    if !prob.has_bounds() {
        let w = WarmStart {
            x: warm.x.clone(),
            y: warm.y.clone(),
            z: warm.z.clone(),
        };
        let cone = CompositeCone::single_nonneg(prob.m_ineq());
        return solve_qp_core(prob, &cone, &direct, Some(&w), make_backend, None);
    }
    let (expanded, bound_rows) = expand_bounds(prob);
    let w = WarmStart {
        x: warm.x.clone(),
        y: warm.y.clone(),
        z: merge_bound_duals(prob, &bound_rows, warm),
    };
    let cone = CompositeCone::single_nonneg(expanded.m_ineq());
    let sol = solve_qp_core(&expanded, &cone, &direct, Some(&w), make_backend, None);
    split_bound_duals(prob, &bound_rows, sol)
}

/// Solve a standard-form **SOCP** (or mixed LP/QP + second-order cones):
/// `min ½xᵀPx+cᵀx s.t. Ax=b, Gx ⪯_K h`, where the inequality block `Gx ≤ h`
/// is partitioned into the cones `K` described by `cones` (in row order;
/// each `s = h − Gx` block must lie in its cone). `cones` must cover the
/// `m_ineq` rows. Variable bounds (`lb`/`ub`) are appended as a trailing
/// nonnegative block.
pub fn solve_socp_ipm<F>(
    prob: &QpProblem,
    cones: &[ConeSpec],
    opts: &QpOptions,
    make_backend: F,
) -> QpSolution
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    solve_socp_ipm_in(prob, cones, opts, false, make_backend)
}

/// [`solve_socp_ipm`] for a problem whose units were chosen for it. They are
/// left only if the solve in them fails.
pub(crate) fn solve_socp_ipm_as_scaled<F>(
    prob: &QpProblem,
    cones: &[ConeSpec],
    opts: &QpOptions,
    make_backend: F,
) -> QpSolution
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    solve_socp_ipm_in(prob, cones, opts, true, make_backend)
}

fn solve_socp_ipm_in<F>(
    prob: &QpProblem,
    cones: &[ConeSpec],
    opts: &QpOptions,
    chosen: bool,
    mut make_backend: F,
) -> QpSolution
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    crate::deadline::with_deadline(opts.time_limit, || {
        // gh #880: install the verdict frame at every entry that can reach the
        // cascade, not only the ones a corpus happens to exercise.
        // `solve_socp_ipm` passes the caller's `opts` through
        // `solve_socp_symmetric` unchanged, and `use_hsde` defaults to true,
        // so an all-nonneg (or empty) cone reaches `record` here — unlike
        // `solve_qp_ipm_warm_inner`, which forces a non-HSDE struct and
        // cannot. Before this, `solve_socp_ipm` returned the uncertified pick
        // as a clean `Optimal` on the same model `solve_qp_ipm` demotes.
        let solve = |prob: &QpProblem, opts: &QpOptions, backend: &mut F| {
            in_units(prob, cones, opts, chosen, |prob, opts, _| {
                let (sol, sigma_uncertified) = crate::sigma_verdict::tracking(|| {
                    solve_socp_ipm_scoped(prob, cones, opts, &mut *backend, None)
                });
                demote_uncertified_sigma_optimum(sol, sigma_uncertified)
            })
        };
        let mut sol = solve(prob, opts, &mut make_backend);
        if cones.iter().all(|c| matches!(c, ConeSpec::Nonneg(_))) {
            sol = unclean_ray_resolved(prob, sol, opts, &mut make_backend);
        }
        settle_unbounded(prob, cones, opts, sol, &mut make_backend, solve)
    })
}

/// The body of [`solve_socp_ipm`], with an optional [`DebugHook`] threaded to
/// the primary solve. See [`solve_socp_ipm_debug`] for why the debugger enters
/// here rather than through a path of its own (gh #892).
fn solve_socp_ipm_scoped<F>(
    prob: &QpProblem,
    cones: &[ConeSpec],
    opts: &QpOptions,
    mut make_backend: F,
    hook: Option<&mut dyn DebugHook>,
) -> QpSolution
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    if crate::deadline::expired() {
        return timed_out_solution(prob);
    }
    let sol = solve_socp_ipm_inner(prob, cones, opts, &mut make_backend, hook);
    let (sol, _) = settle_feasibility(prob, sol, |twin| {
        solve_socp_ipm_inner(twin, cones, opts, &mut make_backend, None)
    });
    // One gate over every exit of the body above — see [`finite_or_failed`].
    let sol = finite_or_failed(prob, sol);
    if crate::deadline::expired() {
        mark_timed_out(sol)
    } else {
        sol
    }
}

fn solve_socp_ipm_inner<F>(
    prob: &QpProblem,
    cones: &[ConeSpec],
    opts: &QpOptions,
    make_backend: F,
    hook: Option<&mut dyn DebugHook>,
) -> QpSolution
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    // Screen the variable box before bound expansion (gh #295, gh #491);
    // `expand_bounds` is sign-agnostic. The screen reads only `lb`/`ub`, which
    // this path appends as a trailing nonnegative block exactly as the QP path
    // does, so the cones are unaffected by it either way.
    let snapped;
    let prob = match screen_variable_box(prob) {
        BoxScreen::Feasible => prob,
        BoxScreen::Empty => return trivial_primal_infeasible_solution(prob),
        BoxScreen::Snapped(p) => {
            snapped = p;
            &snapped
        }
    };
    // The cones must partition the inequality rows exactly; otherwise the
    // cone vectors and the `m_ineq` slack disagree and the driver would read
    // out of bounds (an exp/power cone is always 3 rows). Fail cleanly here.
    if !cone_dims_cover(cones, prob.m_ineq()) {
        return failed_solution(
            prob,
            vec![0.0; prob.n],
            vec![0.0; prob.m_eq()],
            vec![0.0; prob.m_ineq()],
            0,
        );
    }
    // gh#1138: a row with no `x` in it that its cone forbids.
    if let Some(sol) = constant_row_certificate(prob, Some(cones)) {
        return sol;
    }
    // A product with a non-symmetric cone (exponential / power) routes to the
    // dedicated HSDE driver, whatever else is in it; one of self-scaled cones
    // only (orthant / SOC / PSD) stays on the symmetric path below.
    if has_nonsym(cones) {
        return solve_nonsym(prob, cones, opts, make_backend, hook);
    }
    let has_psd = cones.iter().any(|c| matches!(c, ConeSpec::Psd(_)));
    // Sparsity: split any block-diagonal PSD cone into independent smaller
    // cones (one dense O(m²) KKT block → several small ones, exploited by the
    // sparse factorization). The transform is solution-equivalent; the dual
    // `z` is scattered back to the original row layout afterward.
    if has_psd {
        // First the cheap block-diagonal split (disjoint blocks → no new
        // variables); then chordal range-space decomposition of any still
        // connected-but-sparse PSD cone (introduces clique blocks + overlap
        // consistency equalities). Reconstruct the dual through both layers.
        let mut make_backend = make_backend;
        let (prob1, cones1, row_map) = decompose_psd(prob, cones);
        let (prob2, cones2, recon) = chordal_decompose(&prob1, &cones1);
        let run = |o: &QpOptions, mk: &mut F, hook: Option<&mut dyn DebugHook>| {
            let sol2 = solve_socp_symmetric(&prob2, &cones2, o, mk, hook);
            let sol1 = chordal_reconstruct(sol2, &recon);
            remap_decomposed_z(sol1, &row_map, prob.m_ineq())
        };
        let sol = run(opts, &mut make_backend, hook);
        // gh #226: the direct symmetric driver is known-weak on PSD programs
        // whose optimum sits on the cone boundary (a rank-deficient slack,
        // where the NT scaling's condition number blows up) — a small
        // fraction of well-posed instances stall or break down there while
        // the HSDE embedding solves them cleanly. When a caller opted out of
        // HSDE and the direct solve ended without a full answer, retry once
        // with the embedding, mirroring the reverse-direction fallback in
        // `solve_qp_ipm_core`. Sound for the same reason: the direct solve
        // already failed, so there is nothing left to regress — the retry is
        // kept only when it is a strict upgrade. Verified infeasibility /
        // unboundedness certificates are proofs, not failures, and are never
        // second-guessed.
        if !opts.use_hsde
            && matches!(
                sol.status,
                QpStatus::NumericalFailure | QpStatus::IterationLimit | QpStatus::OptimalInaccurate
            )
            && !crate::debug_stop::requested()
        {
            let hsde_opts = QpOptions {
                use_hsde: true,
                ..*opts
            };
            let retry = run(&hsde_opts, &mut make_backend, None);
            if hsde_retry_is_upgrade(sol.status, retry.status) {
                return retry;
            }
        }
        return sol;
    }
    let mut make_backend = make_backend;
    let sol = solve_socp_symmetric(prob, cones, opts, &mut make_backend, hook);
    // gh #414: a cone program whose cones are *all* nonnegative is an LP/QP
    // wearing the conic entry point's clothes (`solver_selection=socp` on a
    // box-constrained QP lands here), and it inherits the same false `Optimal`
    // under a variable-scale spread. Ruiz equilibration — which the repair
    // rests on — is a per-row scaling and stays sound exactly on the orthant,
    // so the check is gated on that and every genuine cone program is
    // untouched. See [`verify_or_repair_optimum`].
    if cones.iter().all(|c| matches!(c, ConeSpec::Nonneg(_))) && !crate::debug_stop::requested() {
        return verify_or_repair_optimum(prob, opts, sol, &mut make_backend);
    }
    sol
}

/// Debug-enabled [`solve_socp_ipm`]: fires the interactive [`DebugHook`] at
/// each interior-point checkpoint.
///
/// **This is [`solve_socp_ipm`] with a hook, not a parallel implementation.**
/// It enters the same body with `hook = Some(..)`, so cone routing, driver
/// selection (`use_hsde`), the `σ` cost normalization, the PSD chordal
/// decomposition and every verify-and-retry guard run exactly as they do
/// without a debugger, and the returned solution is unchanged.
///
/// gh #892 is why that identity is spelled out. This entry point used to
/// build its own factorization and call the core loop directly for symmetric
/// cones, which never consulted `use_hsde` — so attaching the debugger
/// silently substituted the *direct* IPM for the default HSDE embedding, and
/// with it dropped the `σ` normalization and the equilibrate-and-verify
/// guards. On a 5-variable convex QCQP that turned an `Optimal` agreeing with
/// Clarabel to `1.3e-10` into `NumericalFailure`; the iteration count moved on
/// every instance tried. A debugger that changes the trajectory is debugging a
/// run the user never shipped.
///
/// The hook rides the *primary* solve; the recovery re-solves (the HSDE retry
/// on a failed PSD solve, the `σ` re-solves, [`verify_or_repair_optimum`]) run
/// unhooked. Which blocks the hook sees therefore follows from the driver that
/// solve actually uses — the HSDE drivers expose the embedding, with
/// `tau`/`kappa`; the direct driver (`qp_hsde=no`) exposes the user's
/// variables — and a decomposed PSD cone is debugged in its clique blocks.
pub fn solve_socp_ipm_debug<F>(
    prob: &QpProblem,
    cones: &[ConeSpec],
    opts: &QpOptions,
    hook: &mut dyn DebugHook,
    mut make_backend: F,
) -> QpSolution
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    crate::deadline::with_deadline(opts.time_limit, || {
        // gh #880: see `solve_socp_ipm`.
        let mut hook = Some(hook);
        crate::debug_stop::with_scope(|| {
            in_natural_units(prob, cones, opts, |prob, opts, _| {
                let hook = hook.take().map(|h| h as &mut dyn DebugHook);
                let (sol, sigma_uncertified) = crate::sigma_verdict::tracking(|| {
                    solve_socp_ipm_scoped(prob, cones, opts, &mut make_backend, hook)
                });
                demote_uncertified_sigma_optimum(sol, sigma_uncertified)
            })
        })
    })
}

/// The symmetric-cone solve (orthant / SOC / PSD): expand finite bounds into
/// a trailing orthant block, run the Mehrotra core, and split the bound
/// duals back out. Shared by [`solve_socp_ipm`] and the PSD-decomposed path.
fn solve_socp_symmetric<F>(
    prob: &QpProblem,
    cones: &[ConeSpec],
    opts: &QpOptions,
    make_backend: F,
    hook: Option<&mut dyn DebugHook>,
) -> QpSolution
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    if !prob.has_bounds() {
        let cone = CompositeCone::from_specs(cones);
        return solve_qp_core(prob, &cone, opts, None, make_backend, hook);
    }
    // Bounds expand into a trailing nonnegative block after the user cones.
    let (expanded, bound_rows) = expand_bounds(prob);
    let mut specs = cones.to_vec();
    specs.push(ConeSpec::Nonneg(bound_rows.len()));
    let cone = CompositeCone::from_specs(&specs);
    let sol = solve_qp_core(&expanded, &cone, opts, None, make_backend, hook);
    split_bound_duals(prob, &bound_rows, sol)
}

/// Whether the product has an exponential or power cone, which only the
/// non-symmetric driver handles.
fn has_nonsym(cones: &[ConeSpec]) -> bool {
    cones
        .iter()
        .any(|c| matches!(c, ConeSpec::Exponential | ConeSpec::Power(_)))
}

/// Scatter the inequality dual `z` of a PSD-decomposed solve back to the
/// original inequality-row layout: new row `r` maps to `row_map[r]`, and the
/// dropped cross-block rows (structurally zero; their `G` rows are empty so
/// they carry no stationarity term) take dual `0`. Everything else
/// (`x`/`y`/bound duals/objective) is unchanged by the decomposition.
fn remap_decomposed_z(sol: QpSolution, row_map: &[usize], orig_m_ineq: usize) -> QpSolution {
    let mut z = vec![0.0; orig_m_ineq];
    for (new_r, &orig_r) in row_map.iter().enumerate() {
        z[orig_r] = sol.z[new_r];
    }
    QpSolution { z, ..sol }
}

/// Split each block-diagonal `Psd(n)` cone into independent PSD cones over
/// the connected components of its aggregate sparsity graph.
///
/// A `Psd(n)` cone occupies `n(n+1)/2` `svec` rows of `(G, h)`. Treating the
/// matrix indices `0..n` as graph vertices and adding an edge `(i,j)` for
/// every *structurally present* off-diagonal `svec` row (nonzero `h` or a
/// non-empty `G` row), the connected components partition the matrix into
/// diagonal blocks: cross-component entries are structurally zero, so
/// `smat(s)` is block-diagonal and `⪰ 0` iff each block is. The cone is then
/// replaced by one `Psd(|C|)` per component `C` (its lower triangle pulled
/// from the original rows, in `svec` order), and the cross-component rows are
/// dropped. Non-PSD cones and undecomposable PSD cones pass through unchanged.
///
/// Returns `(transformed problem, transformed cones, new→original ineq-row
/// map)`. This turns one dense `O((n(n+1)/2)²)` KKT block into several small
/// ones — the first (non-overlapping) rung of chordal sparsity for SDPs.
pub(crate) fn decompose_psd(
    prob: &QpProblem,
    cones: &[ConeSpec],
) -> (QpProblem, Vec<ConeSpec>, Vec<usize>) {
    use crate::qp::Triplet;
    let m_ineq = prob.m_ineq();
    let mut rows_of_g: Vec<Vec<Triplet>> = vec![Vec::new(); m_ineq];
    for t in &prob.g {
        rows_of_g[t.row].push(*t);
    }

    let mut new_g: Vec<Triplet> = Vec::new();
    let mut new_h: Vec<f64> = Vec::new();
    let mut new_cones: Vec<ConeSpec> = Vec::new();
    let mut row_map: Vec<usize> = Vec::new();

    // Copy original ineq row `r` to a fresh row at the end of `new_g`/`new_h`.
    let emit =
        |r: usize, new_g: &mut Vec<Triplet>, new_h: &mut Vec<f64>, row_map: &mut Vec<usize>| {
            let nr = new_h.len();
            for t in &rows_of_g[r] {
                new_g.push(Triplet::new(nr, t.col, t.val));
            }
            new_h.push(prob.h[r]);
            row_map.push(r);
        };

    let mut off = 0usize;
    for c in cones {
        let d = c.dim();
        match c {
            ConeSpec::Psd(n) => {
                let n = *n;
                // svec local order: (i,j) for j in 0..n, i in j..n.
                let mut kij: Vec<(usize, usize)> = Vec::with_capacity(d);
                for j in 0..n {
                    for i in j..n {
                        kij.push((i, j));
                    }
                }
                // Union-find over the matrix indices.
                let mut parent: Vec<usize> = (0..n).collect();
                fn find(parent: &mut [usize], x: usize) -> usize {
                    let mut r = x;
                    while parent[r] != r {
                        r = parent[r];
                    }
                    let mut cur = x;
                    while parent[cur] != r {
                        let nxt = parent[cur];
                        parent[cur] = r;
                        cur = nxt;
                    }
                    r
                }
                for (k, &(i, j)) in kij.iter().enumerate() {
                    if i != j {
                        let r = off + k;
                        let present = prob.h[r] != 0.0 || !rows_of_g[r].is_empty();
                        if present {
                            let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
                            if ri != rj {
                                parent[ri] = rj;
                            }
                        }
                    }
                }
                // Components, in ascending-vertex order.
                let mut comps: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
                for v in 0..n {
                    let root = find(&mut parent, v);
                    comps.entry(root).or_default().push(v);
                }
                if comps.len() <= 1 {
                    // Nothing to split: copy the cone's rows through unchanged.
                    for k in 0..d {
                        emit(off + k, &mut new_g, &mut new_h, &mut row_map);
                    }
                    new_cones.push(ConeSpec::Psd(n));
                } else {
                    // Global (i,j) → local svec index `k`.
                    let mut idx = std::collections::HashMap::with_capacity(d);
                    for (k, &(i, j)) in kij.iter().enumerate() {
                        idx.insert((i, j), k);
                    }
                    for comp in comps.values() {
                        let cn = comp.len();
                        // Each component's own lower triangle, in svec order.
                        for jj in 0..cn {
                            for ii in jj..cn {
                                // comp is ascending, so comp[ii] ≥ comp[jj].
                                let k = idx[&(comp[ii], comp[jj])];
                                emit(off + k, &mut new_g, &mut new_h, &mut row_map);
                            }
                        }
                        new_cones.push(ConeSpec::Psd(cn));
                    }
                    // Cross-component rows are structurally zero → dropped.
                }
            }
            _ => {
                for k in 0..d {
                    emit(off + k, &mut new_g, &mut new_h, &mut row_map);
                }
                new_cones.push(*c);
            }
        }
        off += d;
    }

    let new_prob = QpProblem {
        g: new_g,
        h: new_h,
        ..prob.clone()
    };
    (new_prob, new_cones, row_map)
}

/// Where a (post-block-split) inequality row's dual comes from after the
/// chordal range-space reformulation.
enum ZSrc {
    /// A row copied verbatim — its dual is `z[aug_ineq_row]`.
    Ineq(usize),
    /// A PSD entry that became a consistency equality — its dual is the
    /// equality multiplier `y[aug_eq_row]`.
    Eq(usize),
    /// A dropped (out-of-pattern) entry: its slack is identically zero and its
    /// `G` row empty, so the solve says nothing about its dual, which comes from
    /// the PSD completion ([`Chordal::complete`](crate::cones::chordal::Chordal::complete)).
    Dropped,
}

/// Bookkeeping to map an augmented solve back to the pre-chordal layout.
pub(crate) struct ChordalRecon {
    orig_n: usize,
    orig_m_eq: usize,
    orig_m_ineq: usize,
    z_src: Vec<ZSrc>,
    /// Row offset and pattern of each decomposed cone.
    split: Vec<(usize, crate::cones::chordal::Chordal)>,
}

/// Range-space chordal decomposition of any connected-but-sparse PSD cone.
///
/// For a `Psd(n)` cone whose sparsity pattern is chordal with overlapping
/// maximal cliques `C₁…C_p`, the slack `s ⪰ 0` is rewritten as
/// `s = Σ_k Tᵀ_{C_k} S_k T_{C_k}` with each `S_k ⪰ 0` (Agler et al.). This
/// introduces clique matrix variables `w_k = svec(S_k)` (appended to `x`,
/// each constrained `⪰ 0` by a small `Psd(|C_k|)` cone), and one **consistency
/// equality** per clique-covered entry — `(h − Gx)ᵢⱼ = Σ_{k∋(i,j)} (S_k)ᵢⱼ` —
/// replacing the one dense `O(m²)` block with several small ones. Entries
/// outside every clique are structurally zero and dropped.
///
/// Dense or already-decomposed PSD cones (and all non-PSD cones) pass through
/// unchanged. Returns `(augmented problem, augmented cones, reconstruction)`.
pub(crate) fn chordal_decompose(
    prob: &QpProblem,
    cones: &[ConeSpec],
) -> (QpProblem, Vec<ConeSpec>, ChordalRecon) {
    use crate::cones::chordal;
    use crate::cones::psd::svec_index;
    use crate::qp::Triplet;
    use std::collections::HashMap;

    let orig_n = prob.n;
    let orig_m_eq = prob.m_eq();
    let orig_m_ineq = prob.m_ineq();

    let mut rows_of_g: Vec<Vec<Triplet>> = vec![Vec::new(); orig_m_ineq];
    for t in &prob.g {
        rows_of_g[t.row].push(*t);
    }

    let mut aug_g: Vec<Triplet> = Vec::new();
    let mut aug_h: Vec<f64> = Vec::new();
    let mut aug_cones: Vec<ConeSpec> = Vec::new();
    let mut aug_a: Vec<Triplet> = prob.a.clone();
    let mut aug_b: Vec<f64> = prob.b.clone();
    let mut z_src: Vec<ZSrc> = (0..orig_m_ineq).map(|_| ZSrc::Dropped).collect();
    let mut split = Vec::new();
    let mut aug_n = orig_n;
    let mut eq_row = orig_m_eq; // next augmented equality row index

    let mut off = 0usize;
    for c in cones {
        let d = c.dim();
        let decompose = match c {
            ConeSpec::Psd(n) if *n >= 2 => Some(*n),
            _ => None,
        };
        let cliques = decompose.and_then(|n| {
            let mut edges = Vec::new();
            for j in 0..n {
                for i in (j + 1)..n {
                    let r = off + svec_index(n, i, j);
                    if prob.h[r] != 0.0 || !rows_of_g[r].is_empty() {
                        edges.push((i, j));
                    }
                }
            }
            let ch = chordal::analyze(n, &edges);
            // Only worth it when it genuinely splits into >1 clique.
            (ch.cliques.len() > 1).then_some((n, ch))
        });

        match cliques {
            None => {
                // Copy this cone's rows verbatim.
                for k in 0..d {
                    let nr = aug_h.len();
                    for t in &rows_of_g[off + k] {
                        aug_g.push(Triplet::new(nr, t.col, t.val));
                    }
                    aug_h.push(prob.h[off + k]);
                    z_src[off + k] = ZSrc::Ineq(nr);
                }
                aug_cones.push(*c);
            }
            Some((n, ch)) => {
                let cl_list = &ch.cliques;
                // Allocate a clique block per maximal clique and a Psd cone
                // (s = w_k via G = −I) enforcing S_k ⪰ 0.
                let mut clique_cols: Vec<(Vec<usize>, usize)> = Vec::new();
                for cl in cl_list {
                    let cn = cl.len();
                    let wbase = aug_n;
                    aug_n += cn * (cn + 1) / 2;
                    for jj in 0..cn {
                        for ii in jj..cn {
                            let nr = aug_h.len();
                            aug_g.push(Triplet::new(nr, wbase + svec_index(cn, ii, jj), -1.0));
                            aug_h.push(0.0);
                        }
                    }
                    aug_cones.push(ConeSpec::Psd(cn));
                    clique_cols.push((cl.clone(), wbase));
                }
                // Position of each vertex within each clique.
                let pos: Vec<HashMap<usize, usize>> = cl_list
                    .iter()
                    .map(|cl| cl.iter().enumerate().map(|(p, &v)| (v, p)).collect())
                    .collect();
                // One consistency equality per clique-covered entry.
                for j in 0..n {
                    for i in j..n {
                        let k = svec_index(n, i, j);
                        let r = off + k;
                        // Cliques containing both i and j contribute (S_k)ᵢⱼ.
                        let mut w_terms: Vec<usize> = Vec::new();
                        for (ci, (cl, wbase)) in clique_cols.iter().enumerate() {
                            if let (Some(&pi), Some(&pj)) = (pos[ci].get(&i), pos[ci].get(&j)) {
                                let (a, b) = if pi >= pj { (pi, pj) } else { (pj, pi) };
                                let _ = cl;
                                w_terms.push(wbase + svec_index(cl.len(), a, b));
                            }
                        }
                        if w_terms.is_empty() {
                            continue; // out-of-pattern entry: dropped (s = 0)
                        }
                        // (h − Gx)_r = Σ w  ⇔  Gx + Σ w = h_r  (equality `eq_row`).
                        for t in &rows_of_g[r] {
                            aug_a.push(Triplet::new(eq_row, t.col, t.val));
                        }
                        for &wc in &w_terms {
                            aug_a.push(Triplet::new(eq_row, wc, 1.0));
                        }
                        aug_b.push(prob.h[r]);
                        z_src[r] = ZSrc::Eq(eq_row);
                        eq_row += 1;
                    }
                }
                split.push((off, ch));
            }
        }
        off += d;
    }

    // Augmented variable vector x' = (x, w): objective and Hessian carry no
    // `w` terms, bounds (if any) extend as free.
    let mut c_aug = prob.c.clone();
    c_aug.resize(aug_n, 0.0);
    let (lb, ub) = if prob.has_bounds() {
        let mut lb = prob.lb.clone();
        let mut ub = prob.ub.clone();
        lb.resize(aug_n, crate::qp::NEG_INF);
        ub.resize(aug_n, crate::qp::POS_INF);
        (lb, ub)
    } else {
        (Vec::new(), Vec::new())
    };
    let aug_prob = QpProblem {
        n: aug_n,
        p_lower: prob.p_lower.clone(),
        c: c_aug,
        a: aug_a,
        b: aug_b,
        g: aug_g,
        h: aug_h,
        lb,
        ub,
    };
    let recon = ChordalRecon {
        orig_n,
        orig_m_eq,
        orig_m_ineq,
        z_src,
        split,
    };
    (aug_prob, aug_cones, recon)
}

/// Map a solve of the chordal-augmented problem back to the pre-chordal
/// layout: the primal/objective are unchanged on the original variables, and
/// each PSD dual entry is recovered from its consistency-equality multiplier
/// (a clique-covered entry), a copied row's dual, or the PSD completion of the
/// others (a dropped entry). Zeros in the dropped entries satisfy stationarity
/// and complementarity just as well, but leave a `z` outside the dual cone.
fn chordal_reconstruct(sol: QpSolution, recon: &ChordalRecon) -> QpSolution {
    use crate::cones::psd::{smat, svec_index};
    let mut z = vec![0.0; recon.orig_m_ineq];
    for (r, src) in recon.z_src.iter().enumerate() {
        z[r] = match *src {
            ZSrc::Ineq(ar) => sol.z[ar],
            ZSrc::Eq(er) => sol.y[er],
            ZSrc::Dropped => 0.0,
        };
    }
    for (off, ch) in &recon.split {
        let n = ch.n;
        let block = &mut z[*off..off + n * (n + 1) / 2];
        let mut full = vec![0.0; n * n];
        smat(block, n, &mut full);
        ch.complete(&mut full);
        for j in 0..n {
            for i in j + 1..n {
                let k = svec_index(n, i, j);
                if matches!(recon.z_src[off + k], ZSrc::Dropped) {
                    block[k] = std::f64::consts::SQRT_2 * full[i * n + j];
                }
            }
        }
    }
    QpSolution {
        status: sol.status,
        x: sol.x[..recon.orig_n].to_vec(),
        y: sol.y[..recon.orig_m_eq].to_vec(),
        z,
        z_lb: sol.z_lb[..recon.orig_n].to_vec(),
        z_ub: sol.z_ub[..recon.orig_n].to_vec(),
        obj: sol.obj,
        iters: sol.iters,
        iterates: sol.iterates,
    }
}

/// Warm-started [`solve_socp_ipm`]: seed the iteration from `warm` (a nearby
/// SOCP's solution). The warm `(s, z)` are projected into each cone's
/// interior (orthant positivity / SOC `λ_min` floor); the solution is
/// start-independent, so warm starting is intended to reduce iterations when
/// compared with the same direct driver. The default cold solve uses HSDE,
/// however, while symmetric warm solves are forced onto the direct driver;
/// SOC-heavy problems can therefore take more iterations than cold HSDE and
/// may return `OptimalInaccurate`, a truthful reduced-accuracy KKT result with
/// the same objective contract.
/// Finite variable bounds are first-class and they are expanded into a trailing
/// nonnegative cone block and the returned bound multipliers are restored to
/// `z_lb`/`z_ub`.
///
/// Warm starts for symmetric cones always use the direct (non-HSDE) driver.
/// Non-symmetric exponential/power cones use their dedicated cold HSDE route
/// because that driver has no warm-start plumbing. When `opts.use_hsde` is
/// true, a cold HSDE solve is retried if a symmetric direct warm attempt fails
/// without producing a usable answer. `OptimalInaccurate` is usable and is
/// returned directly, preserving the benefit of the warm start.
pub fn solve_socp_ipm_warm<F>(
    prob: &QpProblem,
    cones: &[ConeSpec],
    warm: &QpWarmStart,
    opts: &QpOptions,
    mut make_backend: F,
) -> QpSolution
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    crate::deadline::with_deadline(opts.time_limit, || {
        if crate::deadline::expired() {
            timed_out_solution(prob)
        } else {
            // gh #880: see `solve_socp_ipm`. This entry also reaches the
            // cascade through its own HSDE fallback, which calls
            // `solve_socp_ipm_inner` directly rather than `solve_socp_ipm`,
            // so the frame has to be here rather than one layer in.
            let sol = in_natural_units(prob, cones, opts, |prob, opts, units| {
                let scaled = units.map(|u| u.scale_warm_start(warm));
                let warm = scaled.as_ref().unwrap_or(warm);
                let (inner, sigma_uncertified) = crate::sigma_verdict::tracking(|| {
                    let sol =
                        solve_socp_ipm_warm_scoped(prob, cones, warm, opts, &mut make_backend);
                    let (mut sol, spent) = settle_feasibility(prob, sol, |twin| {
                        solve_socp_ipm_inner(twin, cones, opts, &mut make_backend, None)
                    });
                    sol.iters += spent;
                    sol
                });
                finite_or_failed(
                    prob,
                    demote_uncertified_sigma_optimum(inner, sigma_uncertified),
                )
            });
            if crate::deadline::expired() {
                mark_timed_out(sol)
            } else {
                sol
            }
        }
    })
}

fn solve_socp_ipm_warm_scoped<F>(
    prob: &QpProblem,
    cones: &[ConeSpec],
    warm: &QpWarmStart,
    opts: &QpOptions,
    mut make_backend: F,
) -> QpSolution
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    if crate::deadline::expired() {
        return timed_out_solution(prob);
    }
    let snapped;
    let prob = match screen_variable_box(prob) {
        BoxScreen::Feasible => prob,
        BoxScreen::Empty => return trivial_primal_infeasible_solution(prob),
        BoxScreen::Snapped(p) => {
            snapped = p;
            &snapped
        }
    };
    if !cone_dims_cover(cones, prob.m_ineq()) {
        return failed_solution(
            prob,
            vec![0.0; prob.n],
            vec![0.0; prob.m_eq()],
            vec![0.0; prob.m_ineq()],
            0,
        );
    }
    // gh#1138: a row with no `x` in it that its cone forbids.
    if let Some(sol) = constant_row_certificate(prob, Some(cones)) {
        return sol;
    }

    // Non-symmetric cones have no warm-start plumbing yet, so use the same
    // cold HSDE route as `solve_socp_ipm` (the `use_hsde` flag is immaterial
    // to this dedicated driver).
    if has_nonsym(cones) {
        return solve_nonsym(prob, cones, opts, &mut make_backend, None);
    }
    let direct = {
        let direct_opts = QpOptions {
            use_hsde: false,
            ..*opts
        };
        let (expanded, bound_rows) = expand_bounds(prob);
        let mut specs = cones.to_vec();
        if !bound_rows.is_empty() {
            specs.push(ConeSpec::Nonneg(bound_rows.len()));
        }
        let cone = CompositeCone::from_specs(&specs);
        let w = WarmStart {
            x: warm.x.clone(),
            y: warm.y.clone(),
            z: merge_bound_duals(prob, &bound_rows, warm),
        };
        let sol = solve_qp_core(
            &expanded,
            &cone,
            &direct_opts,
            Some(&w),
            &mut make_backend,
            None,
        );
        split_bound_duals(prob, &bound_rows, sol)
    };

    // `use_hsde` is the fallback permission here, not the initial-driver
    // selector.
    if opts.use_hsde && warm_hsde_retry_needed(direct.status) && !crate::deadline::expired() {
        let hsde_opts = QpOptions {
            use_hsde: true,
            ..*opts
        };
        let retry = solve_socp_ipm_inner(prob, cones, &hsde_opts, &mut make_backend, None);
        if hsde_retry_is_upgrade(direct.status, retry.status) {
            return retry;
        }
    }
    direct
}

/// Whether a direct warm result has no usable answer and therefore warrants a
/// cold HSDE retry. `OptimalInaccurate` deliberately stays out of this set:
/// it is a usable, certified-to-reduced-accuracy result, and retrying would
/// discard the warm solve's iteration savings.
fn warm_hsde_retry_needed(status: QpStatus) -> bool {
    matches!(
        status,
        QpStatus::NumericalFailure | QpStatus::IterationLimit
    )
}

/// Whether a retry has strictly more useful status information than the
/// original solve. A clean optimum always wins; a failed solve can be
/// replaced by any usable verdict, while an inaccurate result is replaced
/// only by a clean optimum.
fn hsde_retry_is_upgrade(original: QpStatus, retry: QpStatus) -> bool {
    match (original, retry) {
        (_, QpStatus::Optimal) => true,
        (
            QpStatus::NumericalFailure | QpStatus::IterationLimit,
            QpStatus::OptimalInaccurate | QpStatus::PrimalInfeasible | QpStatus::DualInfeasible,
        ) => true,
        _ => false,
    }
}

#[cfg(test)]
mod warm_hsde_fallback_tests {
    use super::{hsde_retry_is_upgrade, warm_hsde_retry_needed};
    use crate::qp::QpStatus;

    #[test]
    fn reduced_accuracy_warm_result_is_not_retried() {
        assert!(!warm_hsde_retry_needed(QpStatus::OptimalInaccurate));
        assert!(warm_hsde_retry_needed(QpStatus::NumericalFailure));
        assert!(warm_hsde_retry_needed(QpStatus::IterationLimit));
    }

    #[test]
    fn retry_replaces_only_with_strictly_better_status() {
        assert!(hsde_retry_is_upgrade(
            QpStatus::NumericalFailure,
            QpStatus::OptimalInaccurate
        ));
        assert!(hsde_retry_is_upgrade(
            QpStatus::IterationLimit,
            QpStatus::PrimalInfeasible
        ));
        assert!(hsde_retry_is_upgrade(
            QpStatus::OptimalInaccurate,
            QpStatus::Optimal
        ));
        assert!(!hsde_retry_is_upgrade(
            QpStatus::OptimalInaccurate,
            QpStatus::PrimalInfeasible
        ));
    }
}

/// Route a problem whose cone product contains an **exponential** or **power**
/// cone to the non-symmetric HSDE driver ([`crate::hsde_nonsym`]), which takes
/// every other kind of block beside it (PSD ones since gh#1498). As on the
/// symmetric path, variable bounds expand into a trailing orthant block and a
/// block-diagonal PSD cone is split first ([`decompose_psd`]). A connected
/// sparse one stays whole here; the clique split ([`chordal_decompose`]) has not
/// been measured on this driver.
fn solve_nonsym<F>(
    prob: &QpProblem,
    cones: &[ConeSpec],
    opts: &QpOptions,
    make_backend: F,
    hook: Option<&mut dyn DebugHook>,
) -> QpSolution
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    if cones.iter().any(|c| matches!(c, ConeSpec::Psd(_))) {
        let (split, split_cones, row_map) = decompose_psd(prob, cones);
        let sol = solve_nonsym_split(&split, &split_cones, opts, make_backend, hook);
        return remap_decomposed_z(sol, &row_map, prob.m_ineq());
    }
    solve_nonsym_split(prob, cones, opts, make_backend, hook)
}

/// The body of [`solve_nonsym`], on a problem whose PSD cones are already split.
fn solve_nonsym_split<F>(
    prob: &QpProblem,
    cones: &[ConeSpec],
    opts: &QpOptions,
    make_backend: F,
    hook: Option<&mut dyn DebugHook>,
) -> QpSolution
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    use crate::hsde_nonsym::{NsBlock, solve_conic_hsde_nonsym, solve_conic_hsde_nonsym_debug};

    fn blocks_of(cones: &[ConeSpec], extra_orthant: usize) -> Vec<NsBlock> {
        let mut blocks = Vec::with_capacity(cones.len() + 1);
        for c in cones {
            match c {
                ConeSpec::Nonneg(n) => blocks.push(NsBlock::Orthant(*n)),
                ConeSpec::SecondOrder(m) => blocks.push(NsBlock::SecondOrder(*m)),
                ConeSpec::Exponential => blocks.push(NsBlock::exp()),
                ConeSpec::Power(a) => blocks.push(NsBlock::power(*a)),
                // A `1×1` matrix is a nonnegative number.
                ConeSpec::Psd(1) => blocks.push(NsBlock::Orthant(1)),
                ConeSpec::Psd(n) => blocks.push(NsBlock::Psd(*n)),
            }
        }
        if extra_orthant > 0 {
            blocks.push(NsBlock::Orthant(extra_orthant));
        }
        blocks
    }

    let mut make_backend = make_backend;
    // Exact cone-domain infeasibility screen (gh #283): a power/exp cone
    // coordinate pinned strictly outside its `≥ 0` domain proves primal
    // infeasibility, which the HSDE's residual-gated Farkas detector misses. The
    // screen propagates bounds and has no ray, so one is found in the linear
    // constraints that it read.
    let mut domain_empty = |prob: &QpProblem, blocks: &[NsBlock]| {
        if !crate::hsde_nonsym::detect_cone_domain_infeasible(prob, blocks) {
            return None;
        }
        let mut sol = trivial_primal_infeasible_solution(prob);
        let (lp, rows) = crate::hsde_nonsym::nonneg_slack_relaxation(prob, blocks);
        let inner = QpOptions {
            obj_constant: 0.0,
            crossover: false,
            use_hsde: true,
            collect_iterates: false,
            ..*opts
        };
        let ray = solve_qp_ipm(&lp, &inner, &mut make_backend);
        sol.iters = ray.iters;
        if ray.status == QpStatus::PrimalInfeasible {
            sol.y = ray.y;
            rows.iter().zip(&ray.z).for_each(|(&r, &z)| sol.z[r] = z);
        }
        Some(sol)
    };
    if !prob.has_bounds() {
        let blocks = blocks_of(cones, 0);
        if let Some(sol) = domain_empty(prob, &blocks) {
            return sol;
        }
        return match hook {
            Some(h) => solve_conic_hsde_nonsym_debug(prob, &blocks, opts, h, make_backend),
            None => solve_conic_hsde_nonsym(prob, &blocks, opts, make_backend),
        };
    }
    let (expanded, bound_rows) = expand_bounds(prob);
    let blocks = blocks_of(cones, bound_rows.len());
    if let Some(sol) = domain_empty(&expanded, &blocks) {
        return split_bound_duals(prob, &bound_rows, sol);
    }
    let sol = match hook {
        Some(h) => solve_conic_hsde_nonsym_debug(&expanded, &blocks, opts, h, make_backend),
        None => solve_conic_hsde_nonsym(&expanded, &blocks, opts, make_backend),
    };
    split_bound_duals(prob, &bound_rows, sol)
}

/// Expand a problem's finite variable bounds into extra `G` rows
/// (`x_i ≤ ub_i` and `−x_i ≤ −lb_i`), returning the bounds-free expanded
/// problem and the `(row, var, is_upper)` provenance of each appended row
/// so the bound multipliers can be split back out.
fn expand_bounds(prob: &QpProblem) -> (QpProblem, Vec<(usize, usize, bool)>) {
    let mut g = prob.g.clone();
    let mut h = prob.h.clone();
    let mut bound_rows: Vec<(usize, usize, bool)> = Vec::new();
    for i in 0..prob.n {
        let ub = prob.ub_of(i);
        if ub < crate::qp::BOUND_INF {
            let r = h.len();
            g.push(crate::qp::Triplet::new(r, i, 1.0));
            h.push(ub);
            bound_rows.push((r, i, true));
        }
        let lb = prob.lb_of(i);
        if lb > -crate::qp::BOUND_INF {
            let r = h.len();
            g.push(crate::qp::Triplet::new(r, i, -1.0));
            h.push(-lb);
            bound_rows.push((r, i, false));
        }
    }
    let expanded = QpProblem {
        n: prob.n,
        p_lower: prob.p_lower.clone(),
        c: prob.c.clone(),
        a: prob.a.clone(),
        b: prob.b.clone(),
        g,
        h,
        lb: Vec::new(),
        ub: Vec::new(),
    };
    (expanded, bound_rows)
}

/// Columns with `lb == ub` substituted out of a [`QpProblem`] (gh #988).
///
/// `x_F = v` is a constraint, not a variable: leaving it in as the row pair
/// `x <= v`, `-x <= -v` hands the direct infeasible-start method a barrier
/// with no interior. This is the exact change of variable the cold path's
/// presolve and HSDE embedding make unnecessary to think about, written out
/// once for the warm path.
struct FixedColumns {
    /// The reduced problem over the free columns.
    prob: QpProblem,
    /// Original index of each reduced column.
    keep: Vec<usize>,
    /// Original index of each surviving equality / inequality row.
    eq_rows: Vec<usize>,
    ineq_rows: Vec<usize>,
    /// Pinned value per original column (`None` for a free one).
    pin: Vec<Option<f64>>,
    /// `½ x_Fᵀ P_FF x_F + c_Fᵀ x_F`, the objective the pins contribute.
    obj_shift: f64,
}

impl FixedColumns {
    /// `None` when no column is pinned, when every column is, or when the
    /// substitution would leave a constraint row with no free column that the
    /// pins violate (a pure feasibility statement the caller's path should
    /// judge on the full problem).
    fn eliminate(prob: &QpProblem, tol: f64) -> Option<FixedColumns> {
        if prob.lb.is_empty() || prob.ub.is_empty() {
            return None;
        }
        let pin: Vec<Option<f64>> = (0..prob.n)
            .map(|i| {
                let (l, u) = (prob.lb_of(i), prob.ub_of(i));
                (l == u && l.is_finite() && l.abs() < crate::qp::BOUND_INF).then_some(l)
            })
            .collect();
        let n_pinned = pin.iter().filter(|p| p.is_some()).count();
        if n_pinned == 0 || n_pinned == prob.n {
            return None;
        }
        let mut new_idx = vec![usize::MAX; prob.n];
        let mut keep = Vec::with_capacity(prob.n - n_pinned);
        for (i, p) in pin.iter().enumerate() {
            if p.is_none() {
                new_idx[i] = keep.len();
                keep.push(i);
            }
        }
        let xf = |i: usize| pin[i].unwrap_or(0.0);
        let mut c: Vec<f64> = keep.iter().map(|&i| prob.c[i]).collect();
        let mut obj_shift: f64 = (0..prob.n)
            .filter(|&i| pin[i].is_some())
            .map(|i| prob.c[i] * xf(i))
            .sum();
        let mut p_lower = Vec::new();
        for t in &prob.p_lower {
            match (pin[t.row].is_some(), pin[t.col].is_some()) {
                (false, false) => p_lower.push(crate::qp::Triplet::new(
                    new_idx[t.row],
                    new_idx[t.col],
                    t.val,
                )),
                (false, true) => c[new_idx[t.row]] += t.val * xf(t.col),
                (true, false) => c[new_idx[t.col]] += t.val * xf(t.row),
                (true, true) => {
                    obj_shift += if t.row == t.col {
                        0.5 * t.val * xf(t.row) * xf(t.col)
                    } else {
                        t.val * xf(t.row) * xf(t.col)
                    }
                }
            }
        }
        // A row whose columns are all pinned is a constant statement
        // `0 = b'` / `0 <= h'`: judge it here, drop it if it holds, and let the
        // full-problem path own the verdict if it does not.
        //
        // gh#988 (review): "holds" is judged the way the solve would judge the
        // row had it stayed in -- its violation under `tol` -- or, for a row
        // whose terms are large, under the rounding error of evaluating it
        // (`64·ε·(|rhs| + Σ|a·v|)`). It was `1e-9·max(1, |rhs|)`: absolute for
        // a zero right-hand side however large the pinned terms, and tighter
        // than `tol` (so a row the full solve would accept sent the call down
        // the slow path).
        let reduce_rows = |trips: &[crate::qp::Triplet], rhs: &[f64], eq: bool| {
            let mut r = rhs.to_vec();
            let mut mag: Vec<f64> = rhs.iter().map(|v| v.abs()).collect();
            let mut free_in_row = vec![false; rhs.len()];
            for t in trips {
                match pin[t.col] {
                    Some(v) => {
                        r[t.row] -= t.val * v;
                        mag[t.row] += (t.val * v).abs();
                    }
                    None => free_in_row[t.row] = true,
                }
            }
            let mut kept_rows = Vec::new();
            let mut new_row = vec![usize::MAX; rhs.len()];
            for i in 0..rhs.len() {
                if free_in_row[i] {
                    new_row[i] = kept_rows.len();
                    kept_rows.push(i);
                } else {
                    let tol = tol.max(64.0 * f64::EPSILON * mag[i]);
                    let holds = if eq { r[i].abs() <= tol } else { r[i] >= -tol };
                    if !holds {
                        return None;
                    }
                }
            }
            let out: Vec<crate::qp::Triplet> = trips
                .iter()
                .filter(|t| pin[t.col].is_none())
                .map(|t| crate::qp::Triplet::new(new_row[t.row], new_idx[t.col], t.val))
                .collect();
            let rhs_kept: Vec<f64> = kept_rows.iter().map(|&i| r[i]).collect();
            Some((out, rhs_kept, kept_rows))
        };
        let (a, b, eq_rows) = reduce_rows(&prob.a, &prob.b, true)?;
        let (g, h, ineq_rows) = reduce_rows(&prob.g, &prob.h, false)?;
        let red = QpProblem {
            n: keep.len(),
            p_lower,
            c,
            a,
            b,
            g,
            h,
            lb: keep.iter().map(|&i| prob.lb_of(i)).collect(),
            ub: keep.iter().map(|&i| prob.ub_of(i)).collect(),
        };
        Some(FixedColumns {
            prob: red,
            keep,
            eq_rows,
            ineq_rows,
            pin,
            obj_shift,
        })
    }

    /// The warm point restricted to the free columns.
    fn project_warm(&self, warm: &QpWarmStart) -> QpWarmStart {
        let pick = |v: &[f64]| -> Vec<f64> {
            if v.len() == self.pin.len() {
                self.keep.iter().map(|&i| v[i]).collect()
            } else {
                v.to_vec()
            }
        };
        let rows = |v: &[f64], kept: &[usize]| -> Vec<f64> {
            if kept.iter().all(|&i| i < v.len()) {
                kept.iter().map(|&i| v[i]).collect()
            } else {
                v.to_vec()
            }
        };
        QpWarmStart {
            x: pick(&warm.x),
            y: rows(&warm.y, &self.eq_rows),
            z: rows(&warm.z, &self.ineq_rows),
            z_lb: pick(&warm.z_lb),
            z_ub: pick(&warm.z_ub),
        }
    }

    /// Lift a reduced infeasibility certificate to the full problem and
    /// **verify it there** (gh #988 review), so the reduced cold solve's
    /// verdict is reused instead of re-derived by a second full solve.
    ///
    /// * Primal infeasible: the Farkas pair `(y, z)` is mapped back (dropped
    ///   rows get a zero multiplier) and each pinned column's bound multipliers
    ///   absorb its component of `Aᵀy + Gᵀz`, i.e. `z_lb - z_ub = (Aᵀy+Gᵀz)_i`.
    ///   Then `bᵀy + hᵀz + ubᵀz_ub - lbᵀz_lb` equals the reduced certificate's
    ///   value exactly -- the pins' terms cancel against the shifted
    ///   right-hand sides.
    /// * Dual infeasible: a recession ray of the reduced problem with zero
    ///   pinned components is a ray of the full one.
    ///
    /// Either way the lifted certificate is re-checked by the same
    /// [`detect_infeasibility_cone`] test the drivers use, on the full problem
    /// with its bounds expanded. `None` when it does not verify; the caller
    /// then solves the full problem cold.
    fn lift_certificate(
        &self,
        prob: &QpProblem,
        red: QpSolution,
        opts: &QpOptions,
    ) -> Option<QpSolution> {
        let n = prob.n;
        let mut x = vec![0.0; n];
        let mut z_lb = vec![0.0; n];
        let mut z_ub = vec![0.0; n];
        for (k, &i) in self.keep.iter().enumerate() {
            x[i] = red.x.get(k).copied().unwrap_or(0.0);
            z_lb[i] = red.z_lb.get(k).copied().unwrap_or(0.0);
            z_ub[i] = red.z_ub.get(k).copied().unwrap_or(0.0);
        }
        let mut y = vec![0.0; prob.m_eq()];
        for (k, &i) in self.eq_rows.iter().enumerate() {
            y[i] = red.y.get(k).copied().unwrap_or(0.0);
        }
        let mut z = vec![0.0; prob.m_ineq()];
        for (k, &i) in self.ineq_rows.iter().enumerate() {
            z[i] = red.z.get(k).copied().unwrap_or(0.0);
        }
        let (expanded, bound_rows) = expand_bounds(prob);
        let cone = CompositeCone::single_nonneg(expanded.m_ineq());
        let verified = match red.status {
            QpStatus::PrimalInfeasible => {
                let mut r = vec![0.0; n];
                prob.at_mul(&y, &mut r);
                prob.gt_mul(&z, &mut r);
                for (i, p) in self.pin.iter().enumerate() {
                    if p.is_some() {
                        z_lb[i] = r[i].max(0.0);
                        z_ub[i] = (-r[i]).max(0.0);
                    }
                }
                let cert = QpWarmStart {
                    x: vec![0.0; n],
                    y: y.clone(),
                    z: z.clone(),
                    z_lb: z_lb.clone(),
                    z_ub: z_ub.clone(),
                };
                let z_exp = merge_bound_duals(prob, &bound_rows, &cert);
                detect_infeasibility_cone(&expanded, &cert.x, &y, &z_exp, opts, &cone)
                    == Some(QpStatus::PrimalInfeasible)
            }
            QpStatus::DualInfeasible => {
                // Pinned components of the ray are zero (already, from `x`'s
                // initialization); the multipliers carry nothing.
                let (zy, zz) = (vec![0.0; prob.m_eq()], vec![0.0; expanded.m_ineq()]);
                detect_infeasibility_cone(&expanded, &x, &zy, &zz, opts, &cone)
                    == Some(QpStatus::DualInfeasible)
            }
            _ => false,
        };
        if red.status == QpStatus::PrimalInfeasible {
            // `x` is no certificate here; report the pins at their values.
            for (i, p) in self.pin.iter().enumerate() {
                if let Some(v) = p {
                    x[i] = *v;
                }
            }
        }
        verified.then_some(QpSolution {
            x,
            y,
            z,
            z_lb,
            z_ub,
            ..red
        })
    }

    /// Map an optimal reduced solution back to the full problem: restore the
    /// pins and recover each pinned column's bound multiplier from
    /// stationarity, `z_lb - z_ub = (Px + c + Aᵀy + Gᵀz)_i`.
    fn lift(&self, prob: &QpProblem, red: QpSolution, obj_constant: f64) -> QpSolution {
        let n = prob.n;
        let mut x = vec![0.0; n];
        let mut z_lb = vec![0.0; n];
        let mut z_ub = vec![0.0; n];
        for (k, &i) in self.keep.iter().enumerate() {
            x[i] = red.x[k];
            z_lb[i] = red.z_lb.get(k).copied().unwrap_or(0.0);
            z_ub[i] = red.z_ub.get(k).copied().unwrap_or(0.0);
        }
        for (i, p) in self.pin.iter().enumerate() {
            if let Some(v) = p {
                x[i] = *v;
            }
        }
        // Multipliers of the rows that were dropped as constant are zero.
        let mut y = vec![0.0; prob.m_eq()];
        for (k, &i) in self.eq_rows.iter().enumerate() {
            y[i] = red.y[k];
        }
        let mut z = vec![0.0; prob.m_ineq()];
        for (k, &i) in self.ineq_rows.iter().enumerate() {
            z[i] = red.z[k];
        }
        let mut r = prob.c.clone();
        prob.p_mul_add_pub(&x, &mut r);
        prob.at_mul(&y, &mut r);
        prob.gt_mul(&z, &mut r);
        for (i, p) in self.pin.iter().enumerate() {
            if p.is_some() {
                z_lb[i] = r[i].max(0.0);
                z_ub[i] = (-r[i]).max(0.0);
            }
        }
        // Recomputed on the full problem rather than carried over: the reduced
        // solve's objective omits what the pins contribute, and which paths
        // fold `obj_constant` in is the solver's business, not this lift's.
        let mut px = vec![0.0; n];
        prob.p_mul_add_pub(&x, &mut px);
        let obj = obj_constant
            + (0..n)
                .map(|i| 0.5 * x[i] * px[i] + prob.c[i] * x[i])
                .sum::<f64>();
        QpSolution {
            x,
            y,
            z,
            z_lb,
            z_ub,
            obj,
            ..red
        }
    }
}

/// A warm-start iterate: a previous primal/dual solution to seed the
/// interior-point iteration for a *nearby* problem (same structure, mildly
/// perturbed `c`/`b`/`h`/bounds). Its fields mirror [`QpSolution`], so the
/// idiomatic use is to feed back the prior solve's solution.
///
/// ## Why warm starting an IPM needs care
///
/// Unlike active-set/simplex methods, a primal-dual interior-point method
/// converges *to* the complementarity boundary (`s∘z → 0`). A converged
/// warm point therefore lies essentially **on** that boundary — the worst
/// place to restart, since the IPM needs a well-centered interior iterate.
/// Seeding `(x, s, z)` verbatim typically stalls.
///
/// [`solve_qp_ipm_warm`] handles this with a Mehrotra-style recentering
/// ([`init_iterate`]): it keeps the warm primal `x` (whose slack pattern
/// `h − Gx` encodes the active set) but pushes the slacks `s` and
/// multipliers `z` back into the interior with a **scale-aware floor**, so
/// the start is genuinely interior and centered while still benefiting
/// from the warm `x`. The benefit is real but bounded — it is largest when
/// the active set is stable across the perturbation, and modest or absent
/// when it changes substantially (a known property of IPM warm starts).
#[derive(Debug, Clone)]
pub struct QpWarmStart {
    /// Primal iterate (length `n`).
    pub x: Vec<f64>,
    /// Equality multipliers (length `m_eq`).
    pub y: Vec<f64>,
    /// Inequality multipliers for the original `G` rows (length `m_ineq`).
    pub z: Vec<f64>,
    /// Lower-bound multipliers (length `n`).
    pub z_lb: Vec<f64>,
    /// Upper-bound multipliers (length `n`).
    pub z_ub: Vec<f64>,
}

impl QpWarmStart {
    /// Build a warm start from a previous [`QpSolution`].
    pub fn from_solution(sol: &QpSolution) -> Self {
        QpWarmStart {
            x: sol.x.clone(),
            y: sol.y.clone(),
            z: sol.z.clone(),
            z_lb: sol.z_lb.clone(),
            z_ub: sol.z_ub.clone(),
        }
    }
}

/// Internal warm start expressed in the *expanded* space (variable bounds
/// already folded into the inequality block, so `z` covers `G`-rows then
/// the appended bound rows).
struct WarmStart {
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
}

/// Build the expanded-space `z` for a warm start: the original `G`-row
/// multipliers followed by each appended bound row's `z_lb`/`z_ub` value,
/// in the same append order as [`expand_bounds`]. Inverse of
/// [`split_bound_duals`]'s `z` handling.
fn merge_bound_duals(
    prob: &QpProblem,
    bound_rows: &[(usize, usize, bool)],
    warm: &QpWarmStart,
) -> Vec<f64> {
    let base_m = prob.m_ineq();
    let mut z = vec![0.0; base_m + bound_rows.len()];
    let copy = base_m.min(warm.z.len());
    z[..copy].copy_from_slice(&warm.z[..copy]);
    for &(r, var, is_upper) in bound_rows {
        let v = if is_upper {
            warm.z_ub.get(var).copied().unwrap_or(0.0)
        } else {
            warm.z_lb.get(var).copied().unwrap_or(0.0)
        };
        if r < z.len() {
            z[r] = v;
        }
    }
    z
}

/// Move the appended bound rows' multipliers from the expanded solution's
/// `z` into `z_lb`/`z_ub`, and trim `z` back to the original rows.
fn split_bound_duals(
    prob: &QpProblem,
    bound_rows: &[(usize, usize, bool)],
    mut sol: QpSolution,
) -> QpSolution {
    let base_m = prob.m_ineq();
    let mut z = vec![0.0; base_m];
    z.copy_from_slice(&sol.z[..base_m]);
    let mut z_lb = vec![0.0; prob.n];
    let mut z_ub = vec![0.0; prob.n];
    for &(r, var, is_upper) in bound_rows {
        if is_upper {
            z_ub[var] = sol.z[r];
        } else {
            z_lb[var] = sol.z[r];
        }
    }
    // gh#1318: on a Farkas verdict the bound rows' multipliers are the
    // iterate's, and the detector never needed them to be exact: the bound
    // rows are singletons, so `farkas_box_proof` reads them as the box and
    // proves the ray against it directly. Reported as they stand they missed
    // `Aᵀy + Gᵀz − z_lb + z_ub = 0` by 0.17% of the ray, at any `tol`. The
    // multipliers that complete `(y, z)` on the box are determined by it, so
    // they are re-derived.
    if sol.status == QpStatus::PrimalInfeasible {
        (z_lb, z_ub) = crate::certificate::farkas_bound_multipliers(prob, &sol.y, &z);
    }
    sol.z = z;
    sol.z_lb = z_lb;
    sol.z_ub = z_ub;
    sol
}

/// The cost-normalized embedding solve, with the recovered duals and objective
/// mapped back out of the `σ` metric — the `σ ≠ 1` branch of [`solve_qp_core`]
/// with its verdict check removed.
///
/// Split out so the check can be tested against the point it actually judges.
/// The `σ` guard is now strict enough that no public entry point returns a
/// `σ`-manufactured false optimum (gh #414 reopened), which is the fix — but it
/// also means the guarantee tests behind that guard can no longer construct
/// their subject through a public door. They call this instead, so they keep
/// measuring a real escaped point rather than a hand-written one.
fn cost_normalized_hsde_solve<F>(
    scaled: &QpProblem,
    cone: &CompositeCone,
    inner: &QpOptions,
    sigma: f64,
    make_backend: &mut F,
    hook: Option<&mut dyn DebugHook>,
) -> QpSolution
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    let mut sol = crate::hsde::solve_conic_hsde(scaled, cone, inner, make_backend, hook);
    for v in sol.y.iter_mut().chain(sol.z.iter_mut()) {
        *v *= sigma;
    }
    sol.obj *= sigma;
    sol
}

/// Objective-normalization factor `σ ≥ 1` for the HSDE driver (see the call
/// site in [`solve_qp_core`]). Returns the magnitude of the objective data
/// `max(‖P‖∞, ‖c‖∞)`, rounded **up to a power of two** so that dividing the
/// data by `σ` and multiplying the recovered duals/objective back by `σ` is
/// exact in floating point — but only once that magnitude is large enough to
/// genuinely destabilize the embedding's `τ`. The threshold is the same
/// crossover the scale-relative stop uses (`σ·ε > tol`): below it, `tol`-level
/// *absolute* KKT accuracy is still reachable and the embedding is healthy, so
/// the wrapper returns `1.0` and the solve is byte-for-byte the historical one.
///
/// Crucially this keys on the objective **coefficient** magnitude, not the
/// objective *value* at the solution: the large-data QP cluster
/// (POWELL20/BOYD/QSHELL) owes its large objective to a large `‖x*‖` with
/// modest `(P, c)` coefficients, so `σ = 1` there and its finely-tuned
/// `τ`/`κ` iterates are untouched. Only data whose coefficients themselves are
/// astronomically large (gh #286: `‖P‖ ~ 1e21`) is rescaled.
fn hsde_cost_scale(prob: &QpProblem, tol: f64) -> f64 {
    let mag = prob
        .p_lower
        .iter()
        .map(|t| t.val.abs())
        .chain(prob.c.iter().map(|v| v.abs()))
        .fold(0.0_f64, f64::max);
    // Only normalize once the coefficient magnitude is large enough that a
    // `tol`-level absolute residual is below the finite-precision floor
    // (`mag·ε > tol`) — the regime where the embedding's `τ` collapses. Below
    // it the historical (un-normalized) solve is preserved exactly.
    if !(mag.is_finite() && mag * f64::EPSILON > tol) {
        return 1.0;
    }
    // Round up to a power of two: the scale/unscale round-trip is then exact.
    let e = mag.log2().ceil();
    let sigma = 2.0_f64.powf(e);
    if sigma.is_finite() && sigma >= 1.0 {
        sigma
    } else {
        1.0
    }
}

/// Whether a solution the cost-normalized HSDE path certified `Optimal` is a
/// *genuine* optimum of `prob` (the original, un-normalized problem), rather
/// than a false certificate manufactured by the objective scaling (gh #324, and
/// gh #414 reopened).
///
/// # What `σ` actually promises, and what it delivers
///
/// The embedding solves `(P/σ, c/σ)` and applies its **absolute** stopping test
/// there, so what it certifies is `‖r‖ ≤ tol` on the scaled data — `‖r‖ ≤ σ·tol`
/// in the caller's coordinates. That is a *relative* test wearing an absolute
/// one's clothes, and two things about it are wrong unless this function
/// corrects them:
///
/// 1. **It never passes the gate.** The driver's own relative arm is admissible
///    only once absolute `tol` accuracy is below the finite-precision floor
///    ([`crate::hsde::relative_stop_permitted`]). The `σ` route reaches the same
///    relaxation without ever asking that question, because inside the scaled
///    metric the data looks `O(1)` and the loop believes it is running the
///    strict test.
/// 2. **It is relative to the wrong thing.** `σ` is sized by the objective
///    **coefficient** magnitude `max(‖P‖∞, ‖c‖∞)`
///    ([`hsde_cost_scale`]), while a stationarity residual has to be small
///    against the **gradient** scale `‖Px*‖∞ ∨ ‖c‖∞`. The two differ by `‖x*‖`,
///    unboundedly: on `min (x₀−1)² + (10⁴x₁−1)²`, `σ = 2²⁸ ≈ 2.7e8` and the
///    gradient scale is `2e4`, so the embedding stopped at `‖Px+c‖∞ = 2.499` and
///    called it `Optimal` — `x` wrong by `2.5e-4` relative, on a problem
///    clarabel solves to `1.4e-16`. That is gh #414 reopened, and no amount of
///    conditioning explains it: the un-normalized embedding solves the same
///    instance in **one** iteration.
///
/// So the test is asked in two arms, in this order:
///
/// - **Absolute.** A point accurate to `tol` in the caller's own coordinates is
///   optimal by the definition the caller was given, whatever `σ` was. Every
///   well- and moderately-scaled solve leaves here for the price of one
///   residual evaluation.
/// - **Relative**, and only where [`crate::hsde::relative_stop_permitted`] says
///   a relative test is admissible **at the gradient scale that governs this
///   point** — the correction to (1) and (2) together — against
///   [`sigma_path_rel_tol`], which is the correction to a flat cut that did not
///   track `tol` (see there for the measured populations).
///
/// A `false` costs one un-normalized re-solve, which then faces this same test;
/// it never costs an answer. That is why this door can be strict where
/// [`normalized_optimum_is_genuine_relative`]'s cannot.
fn normalized_optimum_is_genuine(
    prob: &QpProblem,
    cone: &CompositeCone,
    sol: &QpSolution,
    tol: f64,
) -> bool {
    // Absolute arm, asked first and unconditionally: a point already accurate
    // to `tol` in the caller's own coordinates is optimal by the definition the
    // caller was given, whatever `σ` was. Every well- and moderately-scaled
    // solve leaves here, paying one residual evaluation.
    if cone_residuals(prob, cone, sol).kkt_error() <= tol {
        return true;
    }
    // Relative arm, admissible only where the embedding's own relative stop
    // would be — and asked at the scale that actually governs the caller's
    // residual. This gate is the gh #414-reopened fix; see the doc comment.
    let (gscale, pscale) = unscaled_residual_scales(prob, sol);
    let cut = sigma_path_rel_tol(tol);
    let (rstat, dscale) = stationarity_rows(prob, sol);
    crate::hsde::relative_stop_permitted(gscale.max(pscale), tol)
        && unscaled_relative_kkt(prob, Some(cone), sol) <= cut
        // ... and the same question asked one row at a time, because
        // `gscale` and `pscale` are aggregates and an aggregate cannot see a
        // flat direction (gh #846, gh #875). Strictly two further conjuncts:
        // they can only turn an accept into a reject, and a reject costs one
        // un-normalized re-solve.
        //
        // Both halves of the KKT system are asked, because an aggregate is
        // blind in both. Stationarity comes first: it is the only one of the
        // two that has rows to test on a problem with no inequality rows and
        // no bounds, which is the shape that left gh #875 open.
        && sigma_stationarity_is_genuine(&rstat, &dscale, tol, cut)
        && sigma_complementarity_is_genuine(prob, cone, sol, tol, cut, &dscale)
        // ... and then the same question asked as a *distance*, because both
        // of the above are per-row ratios and a per-row ratio cannot see a
        // coupled spectrum (gh #880). Also strictly a further conjunct.
        && sigma_forward_error_is_small_in(prob, Some(cone), sol, cut)
}

/// Row `i` of the stationarity equation, decomposed into the residual
/// `rᵢ = (Px + c + Aᵀy + Gᵀz − z_lb + z_ub)ᵢ` and `dᵢ`, the largest single
/// term that built it — the scale anything landing in that row has to be
/// significant against.
///
/// Both σ-path componentwise guards ask about these same six terms —
/// [`sigma_stationarity_is_genuine`] measures the row's own residual against
/// `dᵢ`, [`sigma_complementarity_is_genuine`] measures a multiplier's
/// contribution to the row against it — so the decomposition lives in one
/// place. Two copies that drifted apart would disagree about the same row.
fn stationarity_rows(prob: &QpProblem, sol: &QpSolution) -> (Vec<f64>, Vec<f64>) {
    let n = prob.n;
    let mut px = vec![0.0; n];
    prob.p_mul(&sol.x, &mut px);
    let mut aty = vec![0.0; n];
    prob.at_mul(&sol.y, &mut aty);
    let mut gtz = vec![0.0; n];
    prob.gt_mul(&sol.z, &mut gtz);
    (0..n)
        .map(|i| {
            let terms = [px[i], prob.c[i], -sol.z_lb[i], sol.z_ub[i], aty[i], gtz[i]];
            let r = terms.iter().sum::<f64>();
            let d = terms.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            (r, d)
        })
        .unzip()
}

/// The `σ` path's genuineness test asked of the **stationarity** rows, one row
/// at a time (gh #875) — the sibling of [`sigma_complementarity_is_genuine`],
/// and the arm that guard's doc comment used to say was unnecessary.
///
/// # Why it is not optional
///
/// [`sigma_complementarity_is_genuine`] loops over `prob.m_ineq()` and over
/// the finite entries of `lb`/`ub`. On a problem with **neither** — an
/// unconstrained QP — it returns `true` having executed no test at all, and
/// [`normalized_optimum_is_genuine`] then rests on the aggregate
/// `unscaled_relative_kkt <= cut` arm alone, which is the exact aggregate the
/// componentwise guards exist to stop trusting.
///
/// The reported instance is two variables and nothing else:
/// `min ½(x₀−3)² + ½·10¹²(x₁−½)²`, so `x* = (3, ½)` by identity. The `σ` path
/// returned `x₀ = 0.027` — wrong by `2.97` on a coordinate whose optimum is
/// `3` — in one iteration, and printed `Dual infeasibility 5.50e+01` on the
/// line above `EXIT: Optimal Solution Found.`; `qp_hsde=no` and Ipopt both
/// return `(3, ½)` exactly. Across the family the error is a clean function of
/// condition number and independent of coefficient magnitude — `3e-4` at
/// `cond = 1e6`, `1.5` at `1e10`, `3.0` (i.e. `x₀ ≈ 0`, 100% wrong) at `1e12`
/// — while the *relative objective* error stays at `1e-11 ‥ 1e-16` throughout,
/// which is the objective-parity blind spot CLAUDE.md names.
///
/// The aggregate cannot see it, and the printed norm does not even point at
/// the guilty row. At that returned point row 1 carries `|r₁| = 55.0` against
/// its own scale `5e11`, a relative `1.1e-10` and genuinely converged; row 0
/// carries `|r₀| = 2.97` against its own scale `3`, a relative `0.99` and
/// completely unconverged. The reported `‖r‖∞` is `55.0` — row **1**'s — and
/// over `gscale = 5e11` it reads `1.1e-10` and sails through. The row that is
/// wrong is invisible in the aggregate twice over: once because its residual
/// is not the largest, and once because its scale is not the largest.
///
/// # The test
///
/// Row `i`'s residual against the largest single term that built it
/// ([`stationarity_rows`]), after the same absolute arm the complementarity
/// guard asks first: a residual already `tol`-small in the caller's own
/// coordinates is stationary by the definition the caller was given. A
/// non-finite residual compares false at both gates and so rejects, rather
/// than being waved past as "small" — the gh #845 shape.
///
/// # What the old doc comment claimed
///
/// That the same spectrum "unconstrained, in a wide box it never reaches, and
/// under an equality row all come back exact to `3e-16`", so that "the failure
/// needs an **active bound**". Re-measured on that same `EIG`/`TGT` pair, two
/// of the three shapes it named are wrong: unconstrained returns
/// `|x−x*|∞ = 2.03e-02` via the `σ` path in one iteration, and only the
/// wide-box shape comes back at `2.22e-16` — and it does so by taking the
/// *direct* path, not the `σ` one. The claim that the arm below rejects
/// nothing this one does not was true of the fixtures it was measured on, and
/// those fixtures all had an active bound.
fn sigma_stationarity_is_genuine(rstat: &[f64], dscale: &[f64], tol: f64, cut: f64) -> bool {
    rstat
        .iter()
        .zip(dscale)
        .all(|(&r, &d)| r.abs() <= tol || r.abs() <= cut * d)
}

/// `a + b` and the exact rounding error it dropped, for `|a| ≥ |b|` or not.
///
/// Knuth's `two_sum`. The pair `(s, e)` satisfies `s + e == a + b` exactly in
/// real arithmetic, so carrying `e` alongside `s` costs six flops and buys the
/// error term back.
#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

/// `−(Px + c)` with the rounding error of the sum carried, not dropped.
///
/// Each product `P_ij·x_j` is split exactly into `p + e` by one FMA
/// (`f64::mul_add` is fused by contract, so `mul_add(a, b, -p)` is the exact
/// product error), and each accumulation into the running total is split by
/// [`two_sum`]. The dropped parts are summed separately and folded back at the
/// end, which is a two-term (double-double) accumulator: enough to make the
/// computed residual the exact residual to working precision.
///
/// Why it matters here rather than being a general nicety:
/// [`sigma_forward_error_is_small`] divides this residual by the Newton
/// operator, so any error in it is amplified by `‖M⁻¹‖`. In the ordinary sum
/// that error is `ε‖P‖‖x‖` and the amplification turns it into `ε·cond·‖x‖`,
/// which *is* the quantity being tested against. The guard was then reading
/// its own arithmetic noise. See gh #880 and
/// `tests/issue880_coupled_sigma_forward_error.rs`.
///
/// Mirrors [`QpProblem::p_mul_add`]'s traversal exactly, including the
/// off-diagonal mirroring of the stored lower triangle, so the two cannot
/// disagree about what `P` is.
fn residual_compensated(prob: &QpProblem, x: &[f64]) -> Vec<f64> {
    let mut start = prob.c.clone();
    start.resize(prob.n, 0.0);
    p_mul_add_compensated(prob, x, start)
        .into_iter()
        .map(|v| -v)
        .collect()
}

/// `start + Px` accumulated as [`residual_compensated`] describes: every
/// product split exactly by one FMA, every sum by [`two_sum`], the dropped
/// parts folded back at the end. Shared with the active-set driver's runaway
/// certificate, which evaluates `uᵀPu` on a direction whose true curvature
/// sits fifteen orders below what an ordinary sum can resolve (gh#1034).
pub(crate) fn p_mul_add_compensated(prob: &QpProblem, x: &[f64], start: Vec<f64>) -> Vec<f64> {
    // `hi` carries the running sum, `lo` the accumulated dropped bits.
    let mut hi = start;
    let mut lo = vec![0.0_f64; prob.n];
    let accumulate = |i: usize, a: f64, b: f64, hi: &mut [f64], lo: &mut [f64]| {
        let prod = a * b;
        // Exact product error; zero when the product is exact.
        let perr = a.mul_add(b, -prod);
        let (s, serr) = two_sum(hi[i], prod);
        hi[i] = s;
        lo[i] += serr + perr;
    };
    for t in &prob.p_lower {
        accumulate(t.row, t.val, x[t.col], &mut hi, &mut lo);
        if t.row != t.col {
            accumulate(t.col, t.val, x[t.row], &mut hi, &mut lo);
        }
    }
    hi.iter().zip(&lo).map(|(h, l)| h + l).collect()
}

/// `aᵀb` with the same two-term accumulator as [`p_mul_add_compensated`].
pub(crate) fn dot_compensated(a: &[f64], b: &[f64]) -> f64 {
    let (mut hi, mut lo) = (0.0_f64, 0.0_f64);
    for (&ai, &bi) in a.iter().zip(b) {
        let prod = ai * bi;
        let perr = ai.mul_add(bi, -prod);
        let (s, serr) = two_sum(hi, prod);
        hi = s;
        lo += serr + perr;
    }
    hi + lo
}

/// The `σ` path's genuineness test asked as a **forward error bound** — how far
/// the returned `x` can be from the true minimizer — instead of as a ratio
/// between a residual and a term of its own row (gh #880).
///
/// # Why the two componentwise arms are not enough
///
/// [`sigma_stationarity_is_genuine`] and [`sigma_complementarity_is_genuine`]
/// both hold row `i`'s residual against `dᵢ`, the largest single term that
/// built that row ([`stationarity_rows`]). That is a **directional** scale, not
/// a **reduced** one — the same distinction CLAUDE.md draws for the sensitivity
/// classifier (`reduced/diagonal`, gh #763) and for its constraint rows
/// (`reduced/directional`, gh #804), one crate over.
///
/// On a **diagonal** `P` the distinction does not bite: row `i`'s stationarity
/// residual is `eᵢ(xᵢ − x*ᵢ)` and `dᵢ` is of order `eᵢ|x*ᵢ|`, so the ratio *is*
/// the relative error in `xᵢ` and the test is exact. That is the entire
/// separable half of gh #875, and it is why that fix measured as total there.
/// Rotate the same spectrum and the stiff mode appears in **every** row: every
/// denominator becomes the stiff mode's contribution, all `n` of them collapse
/// back to one number, and the componentwise refinement buys nothing over the
/// aggregate it was introduced to replace. The guard is present, is evaluated,
/// and rejects nothing.
///
/// Measured on gh #880's 72-instance census (`cond 1e2 ‥ 1e12` × `mag
/// 1e-3 ‥ 1e3` × `n ∈ {2,5}` × rotated or not, with `P = Q diag(e) Qᵀ` and
/// `c = −P t`, so `x* = t` by construction): after gh #875 the separable half
/// is 0/36 wrong and the coupled half is **17/36 wrong, every one bit-identical
/// to the pre-#875 baseline** — same `x`, same iteration count, same reported
/// dual infeasibility. Over those 17 the componentwise stationarity ratio tops
/// out at `6.9e-9`, three orders *below* the `cut` it is compared against.
///
/// # The test
///
/// `x − x*` is not a per-row quantity, so no per-row denominator can bound it.
/// Solve for it instead. `Δ` is the **affine-scaling** Newton step — the step
/// the iteration itself would take toward `μ = 0` from the returned point:
///
/// ```text
///     (P + Gᵀ Σ_row G + Σ_bnd) Δ = −(Px + c)
/// ```
///
/// where `Σ` is the barrier diagonal implied by the returned multipliers and
/// their slacks (`zⱼ/sⱼ`), the same operator the interior-point iteration's
/// own Newton system carries, reducing to exactly `P` when nothing is active.
/// `‖Δ‖∞` over `max(1, ‖x‖∞)` is then a *relative distance to the optimum*,
/// which is basis-free by construction: it is a norm of a vector, not a ratio
/// of two coordinates, so rotating the problem rotates `Δ` and leaves `‖Δ‖`
/// alone. It is compared against the same `cut` the other arms use.
///
/// ## The right-hand side is `−(Px + c)`, not the stationarity residual
///
/// Eliminating `Δz` and `Δs` from the Newton system leaves
/// `(P + GᵀΣG)Δ = −r_d + Gᵀz − GᵀΣ r_p`, and `r_d = Px + c + Gᵀz`, so the
/// multiplier term cancels exactly: the right-hand side is `−(Px + c)`, with
/// `r_p ≡ 0` because the slack is recovered as `h − Gx` rather than read back.
/// The cancellation is not a simplification, it is the point. **The returned
/// multipliers are not trusted to be complementary, only to say how stiff each
/// row is.** Using `r_d` instead — the obvious choice, and the one this arm
/// shipped with first — makes the estimate agree with a point that is wrong in
/// `x` but self-consistent in its own multipliers, which is precisely the
/// shape the `σ` cascade's second candidate takes: measured on gh #880's
/// box-constrained coupled instance the un-normalized re-solve returns
/// `x = (2.064, −0.748)`, displaced 1.56 along the soft eigenvector, with
/// `O(1)` bound multipliers on bounds whose slack is `~10`. Those multipliers
/// absorb the whole gradient, `‖r_d‖ = 2e-6`, and an `r_d`-based estimate
/// reads `9.9e-8` and accepts an answer that is 31% wrong. The affine-scaling
/// form reads `1.1` and rejects.
///
/// The corollary is that an *active* bound must read as **stiff**: there
/// `−(Px + c)` is legitimately large and only `Σ → ∞` holds `Δ` down. See
/// [`barrier_ratio`], and `an_active_bound_is_stiff_not_free` in
/// `tests/issue880_coupled_sigma_forward_error.rs`.
///
/// On the census the estimate tracks the true error to a few percent across
/// nine orders of magnitude, and the two populations separate by **22×**:
/// the largest correct instance reads `6.4e-8` and the smallest wrong one
/// `1.4e-6`, with `cut = 1e-6` at the default `tol` sitting between them. The
/// threshold is therefore not tuned — `cut` is what the other two arms already
/// use, and the quantity it now gates is the one the census calls "wrong".
///
/// # Solved matrix-free, and why an under-solve is the safe direction
///
/// Conjugate gradients on `p_mul`/`g_mul` — the operator is positive definite
/// wherever `P` is PD, and PSD otherwise — capped at
/// [`FORWARD_ERROR_CG_ITERS`], with no factorization and no dimension ceiling
/// (the same shape as gh #871's null-space search). CG starts at `Δ = 0` and
/// builds `‖Δ_k‖` upward, so a cap that stops early, a `pᵀMp ≤ 0` breakout on a
/// singular `P`, and an LP's `P = 0` all **under**-estimate the error. An
/// under-estimate accepts, which is the status quo: this conjunct can only ever
/// turn an accept into a reject, never the reverse. What that costs is stated
/// in [`normalized_optimum_is_genuine`] — one un-normalized re-solve — and what
/// it buys is bounded by the same fact: on a large, viciously conditioned
/// problem CG will not have converged inside the cap and the guard quietly
/// stops working rather than misfiring.
///
/// # What it does not cover
///
/// **Equality rows.** `A` restricts motion exactly rather than through a
/// diagonal, so bounding `Δ` under equalities is the saddle system and not this
/// operator; using this operator anyway would over-estimate the error and
/// reject points that are fine. The guard declines on `m_eq() > 0` and the
/// other two arms stand there exactly as they did.
///
/// **`cond ≥ 1e12`.** Rejecting is only useful if there is somewhere correct to
/// route to, and at `cond = 1e12` the un-normalized path this rejects *into* is
/// itself wrong (gh #880 sub-problem 2, still open). Six of the census's 17
/// stay wrong after this fix, with a different wrong answer. That is not a
/// regression and not a fix; it is the guard doing its job into a destination
/// that cannot yet serve it.
///
/// **Cone blocks** (gh #1056). A second-order block's stiffness is not a
/// diagonal: it is `W⁻²`, the inverse of the Nesterov–Todd block the KKT
/// assembly uses, which is stiff along the boundary normal and carries the
/// cone's curvature (`≈ z₀/s₀`) tangentially. [`sigma_forward_error_is_small_in`]
/// takes the cone and applies it per block; this orthant entry point reads
/// every row as `zⱼ/sⱼ`, which on an SOC row is meaningless (a negative `zⱼ`
/// declines). PSD blocks still decline.
fn sigma_forward_error_is_small(prob: &QpProblem, sol: &QpSolution, cut: f64) -> bool {
    sigma_forward_error_is_small_in(prob, None, sol, cut)
}

/// [`sigma_forward_error_is_small`] with the inequality rows read in `cone`
/// (`None`: the orthant). On a pure orthant the two are the same computation.
fn sigma_forward_error_is_small_in(
    prob: &QpProblem,
    cone: Option<&CompositeCone>,
    sol: &QpSolution,
    cut: f64,
) -> bool {
    // Equalities need the saddle system, not a diagonal; see the doc comment.
    if prob.m_eq() > 0 {
        return true;
    }
    let n = prob.n;
    if n == 0 {
        return true;
    }
    // `−(Px + c)`: the affine-scaling right-hand side, which is the
    // stationarity residual with the inequality and bound multipliers taken
    // back out. See the doc comment — trusting them is what let a
    // non-complementary point read as converged.
    //
    // Accumulated in COMPENSATED arithmetic, and that is what makes the
    // verdict mean anything at high conditioning (gh #880). Formed the
    // ordinary way this sum carries an absolute error of order
    // `ε‖P‖‖x‖`, so `Δ = M⁻¹r` carries `‖P⁻¹‖ε‖P‖‖x‖ = ε·cond·‖x‖` — the
    // estimator cannot resolve a relative error below `ε·cond` and cannot
    // reject what it cannot see. That floor, not the cut, is what left nine
    // census instances returning a wrong `x` under `Optimal` at
    // `cond ≥ 1e10`, eight of them wrong by *less* than their own instance's
    // floor.
    //
    // `residual_compensated` removes the term: each product is split exactly
    // by FMA and each partial sum by `two_sum`, so the computed residual is
    // the exact one to working precision and `Δ` is limited by the solve
    // rather than by the right-hand side. Measured against a
    // `fractions.Fraction` reference on the census's own rotated spectra, it
    // agrees to every digit printed at `cond = 1e10` and `1e12` and at
    // injected errors from `5×` down to `0.02×` of the old floor, where the
    // plain sum reads between `0.29×` and `5.4×` of the truth — in both
    // directions, so the old estimator both accepted wrong answers and would
    // have rejected right ones.
    //
    // The gh #880 census does *not* discriminate this: swapped back to the
    // plain sum it demotes the same nine instances with the same errors,
    // because its forward errors sit orders away from the cutoff. The
    // estimator only decides anything within a few multiples of `tol`, which
    // that corpus does not populate. `compensated_residual_tests` is what
    // holds the claim instead, on rows whose exact value is known by
    // construction: `the_compensated_residual_survives_a_cancelling_row`
    // fails, reading `0.0` where the truth is `1.0`, if the plain sum is
    // restored.
    let rhs = residual_compensated(prob, &sol.x);
    if rhs.iter().any(|v| !v.is_finite()) {
        // Not "small", but it is the gh #845 shape and the stationarity arm
        // already rejects on it. Nothing to add here.
        return true;
    }
    // A `None` anywhere is "no usable stiffness", which declines; see
    // [`barrier_ratio`] for why that is the accepting direction here.
    let rows = match cone {
        Some(cone) if !cone.is_orthant() => barrier_rows_conic(prob, cone, sol),
        _ => barrier_diagonal_rows(prob, sol).map(RowStiffness::diagonal),
    };
    let (Some(sigma_bnd), Some(sigma_row)) = (barrier_diagonal_bounds(prob, sol), rows) else {
        return true;
    };
    let delta = match forward_error_step(prob, &rhs, &sigma_bnd, &sigma_row) {
        Some(d) => d,
        None => return true,
    };
    let dnorm = delta.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let xnorm = sol.x.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
    dnorm.is_finite() && dnorm <= cut * xnorm
}

/// Iterations of conjugate gradients [`sigma_forward_error_is_small`] spends
/// estimating the forward error. Sized so the guard is free on the small,
/// badly-scaled models the `σ` path actually sees (the census tops out at
/// `n = 5`, and CG is exact in `n` steps there) while staying bounded on a
/// large one. Stopping early under-estimates, which accepts; see the doc
/// comment on the caller.
const FORWARD_ERROR_CG_ITERS: usize = 64;

/// `zⱼ/sⱼ` for one block — the barrier stiffness the returned multiplier and
/// its slack imply — or `None` where they imply nothing usable.
///
/// **`None` is not zero, and the difference is the whole of the safe
/// direction.** [`sigma_forward_error_is_small`]'s right-hand side is
/// `−(Px + c)`, which at an *active* bound is large and is held down only by
/// that bound's `Σ`. So a `Σ` that reads too **small** inflates `‖Δ‖` and
/// rejects a correct answer, which is the one direction this guard may not err
/// in; a `Σ` that reads too large only shrinks `‖Δ‖`, accepts, and leaves the
/// status quo. Substituting `0` for an unusable ratio — the obvious
/// defensive-looking choice, and what the first draft of this arm did — is
/// therefore exactly backwards: it declares an active bound *free*. The arm
/// declines on `None` instead, which accepts.
///
/// Unusable means a non-positive or non-finite slack (an iterate at or past
/// its bound, where the diagonal model does not apply at all) or a ratio that
/// is not a finite non-negative number. A missing bound is not unusable: it
/// contributes `0` because it genuinely contributes nothing.
fn barrier_ratio(z: f64, slack: f64) -> Option<f64> {
    if !(slack > 0.0) || !slack.is_finite() {
        return None;
    }
    let s = z / slack;
    (s.is_finite() && s >= 0.0).then_some(s)
}

/// `Σ_bnd`, the barrier diagonal the returned bound multipliers imply:
/// `z_lb ᵢ/(xᵢ − lbᵢ) + z_ub ᵢ/(ubᵢ − xᵢ)`, with an absent bound contributing
/// nothing and any *present* bound whose ratio is unusable aborting the whole
/// estimate — see [`barrier_ratio`].
fn barrier_diagonal_bounds(prob: &QpProblem, sol: &QpSolution) -> Option<Vec<f64>> {
    (0..prob.n)
        .map(|i| {
            let mut s = 0.0;
            let lb = prob.lb_of(i);
            if lb > -crate::qp::BOUND_INF {
                s += barrier_ratio(sol.z_lb[i], sol.x[i] - lb)?;
            }
            let ub = prob.ub_of(i);
            if ub < crate::qp::BOUND_INF {
                s += barrier_ratio(sol.z_ub[i], ub - sol.x[i])?;
            }
            s.is_finite().then_some(s)
        })
        .collect()
}

/// `Σ_row`, the same quantity for the inequality rows: `zⱼ/sⱼ` with the slack
/// recovered as `sⱼ = hⱼ − (Gx)ⱼ` rather than read back, so the primal
/// residual of the eliminated Newton system is zero by construction.
fn barrier_diagonal_rows(prob: &QpProblem, sol: &QpSolution) -> Option<Vec<f64>> {
    let m = prob.m_ineq();
    if m == 0 {
        return Some(Vec::new());
    }
    let mut gx = vec![0.0; m];
    prob.g_mul(&sol.x, &mut gx);
    (0..m)
        .map(|j| barrier_ratio(sol.z[j], prob.h[j] - gx[j]))
        .collect()
}

/// `Σ_row` as an operator on the inequality rows: `zⱼ/sⱼ` per orthant row,
/// and `W⁻²` on each second-order block (gh #1056). A pure orthant has no
/// blocks and is exactly the historical diagonal.
struct RowStiffness {
    /// Per-row stiffness; `0` on rows a block below owns.
    diag: Vec<f64>,
    /// `(offset, η, w̄)` per second-order block — see
    /// [`crate::cones::soc::SecondOrderCone::stiffness`].
    soc: Vec<(usize, f64, Vec<f64>)>,
}

impl RowStiffness {
    fn diagonal(diag: Vec<f64>) -> Self {
        RowStiffness {
            diag,
            soc: Vec::new(),
        }
    }

    /// `v ← Σ_row v`.
    fn apply(&self, v: &mut [f64]) {
        let blocks: Vec<Vec<f64>> = self
            .soc
            .iter()
            .map(|(off, eta, w)| {
                let mut out = vec![0.0; w.len()];
                crate::cones::soc::SecondOrderCone::apply_stiffness(
                    *eta,
                    w,
                    &v[*off..off + w.len()],
                    &mut out,
                );
                out
            })
            .collect();
        for (vi, d) in v.iter_mut().zip(&self.diag) {
            *vi *= d;
        }
        for ((off, _, _), out) in self.soc.iter().zip(blocks) {
            v[*off..off + out.len()].copy_from_slice(&out);
        }
    }
}

/// [`barrier_diagonal_rows`] over a product cone: orthant rows as there,
/// each second-order block as its `W⁻²`. `None` — decline, which accepts —
/// on any block whose pair is unusable (see
/// [`crate::cones::soc::SecondOrderCone::stiffness`]) and on any PSD block,
/// for which nothing here builds a stiffness.
fn barrier_rows_conic(
    prob: &QpProblem,
    cone: &CompositeCone,
    sol: &QpSolution,
) -> Option<RowStiffness> {
    use crate::cones::ConeKind;
    let m = prob.m_ineq();
    let mut gx = vec![0.0; m];
    prob.g_mul(&sol.x, &mut gx);
    let slack: Vec<f64> = prob.h.iter().zip(&gx).map(|(h, g)| h - g).collect();
    let mut rows = RowStiffness::diagonal(vec![0.0; m]);
    for (off, kind) in cone.blocks() {
        let dim = kind.dim();
        let (sb, zb) = (&slack[*off..off + dim], &sol.z[*off..off + dim]);
        match kind {
            ConeKind::Nonneg(_) => {
                for (k, (&sj, &zj)) in sb.iter().zip(zb).enumerate() {
                    rows.diag[off + k] = barrier_ratio(zj, sj)?;
                }
            }
            ConeKind::SecondOrder(_) => {
                let (eta, w) = crate::cones::soc::SecondOrderCone::stiffness(sb, zb)?;
                rows.soc.push((*off, eta, w));
            }
            ConeKind::Psd(_) => return None,
        }
    }
    Some(rows)
}

/// Conjugate gradients on `(P + Gᵀ Σ_row G + Σ_bnd) Δ = r`, from `Δ = 0`.
///
/// Returns `None` when the operator is not usable as a positive-definite one
/// (a non-positive curvature sample, a non-finite intermediate) — the caller
/// reads that as "no evidence", which accepts. Every early exit is on the
/// under-estimating side; see [`sigma_forward_error_is_small`].
fn forward_error_step(
    prob: &QpProblem,
    r: &[f64],
    sigma_bnd: &[f64],
    sigma_row: &RowStiffness,
) -> Option<Vec<f64>> {
    let n = prob.n;
    let m = prob.m_ineq();
    let mut scratch_row = vec![0.0; m];
    let mut scratch_col = vec![0.0; n];
    // `y ← M v`, with `M = P + Gᵀ Σ_row G + diag(Σ_bnd)`.
    let apply =
        |v: &[f64], y: &mut [f64], scratch_row: &mut Vec<f64>, scratch_col: &mut Vec<f64>| {
            // `p_mul` is `y += P v`, not `y = P v`, and `y` is reused across CG
            // iterations — zero it first or the operator accumulates.
            y.iter_mut().for_each(|s| *s = 0.0);
            prob.p_mul(v, y);
            for (yi, (vi, si)) in y.iter_mut().zip(v.iter().zip(sigma_bnd)) {
                *yi += si * vi;
            }
            if m > 0 {
                scratch_row.iter_mut().for_each(|s| *s = 0.0);
                prob.g_mul(v, scratch_row);
                sigma_row.apply(scratch_row);
                scratch_col.iter_mut().for_each(|s| *s = 0.0);
                prob.gt_mul(scratch_row, scratch_col);
                for (yi, ci) in y.iter_mut().zip(scratch_col.iter()) {
                    *yi += ci;
                }
            }
        };

    let mut x = vec![0.0; n];
    let mut res = r.to_vec();
    let mut p = res.clone();
    let mut rs = res.iter().map(|v| v * v).sum::<f64>();
    if !rs.is_finite() {
        return None;
    }
    if rs == 0.0 {
        return Some(x);
    }
    let mut mp = vec![0.0; n];
    for _ in 0..FORWARD_ERROR_CG_ITERS.min(n.saturating_mul(4).max(1)) {
        apply(&p, &mut mp, &mut scratch_row, &mut scratch_col);
        let denom = p.iter().zip(&mp).map(|(a, b)| a * b).sum::<f64>();
        if !denom.is_finite() || denom <= 0.0 {
            // Singular or indefinite along `p`: stop with what we have, which
            // is an under-estimate. `x` is still a valid Krylov iterate.
            break;
        }
        let alpha = rs / denom;
        if !alpha.is_finite() {
            break;
        }
        for (xi, pi) in x.iter_mut().zip(&p) {
            *xi += alpha * pi;
        }
        for (ri, mpi) in res.iter_mut().zip(&mp) {
            *ri -= alpha * mpi;
        }
        let rs2 = res.iter().map(|v| v * v).sum::<f64>();
        if !rs2.is_finite() {
            break;
        }
        if rs2 <= 0.0 {
            break;
        }
        let beta = rs2 / rs;
        for (pi, ri) in p.iter_mut().zip(&res) {
            *pi = ri + beta * *pi;
        }
        rs = rs2;
    }
    if x.iter().all(|v| v.is_finite()) {
        Some(x)
    } else {
        None
    }
}

/// The `σ` path's genuineness test, asked **one orthant row at a time**
/// instead of over an aggregate scale (gh #846).
///
/// # Why an aggregate scale is not enough
///
/// [`normalized_optimum_is_genuine`]'s relative arm divides each residual by
/// one number for the whole problem — `gscale = ‖Px‖∞ ∨ ‖c‖∞` for
/// stationarity and complementarity, `pscale` for feasibility. On an
/// ill-conditioned separable QP that number belongs to the *stiffest*
/// coordinate, and it is then the denominator for every other one. The flat
/// directions — the ones whose optimum a solver is most likely to get wrong,
/// because moving them barely changes the objective — are measured against a
/// scale that has nothing to do with them.
///
/// The reported instance is a 6-variable diagonal box QP with
/// `eig = [1e3 ‥ 1e11]` on `[-1, 1]`, separable, so `x* = clamp(t, -1, 1)`
/// with no solver in the loop. At the default `tol = 1e-8` the `σ` path
/// returned `x₀ = 0.837` against a true `1.0` — off by `0.17` on a unit box.
/// The objective could not see it either: `-1.17834000816e10` against
/// `-1.17834002580e10`, a **relative objective error of 1.5e-8 for a 17%
/// error in x₀**, which is the objective-parity blind spot CLAUDE.md names,
/// one level down from the fixture corpus.
///
/// # This is the bound half, and it is not the whole guard
///
/// On gh #846's family what buys the slack is the embedding's
/// objective-relative gap test (`gap / (1 + |obj|)`), and a gap is spent on
/// the bound multipliers — so an active bound is where *that* failure lives,
/// and this is the arm that catches it. Removing this test turns four tests
/// red.
///
/// It is **not** sufficient on its own, and the version of this comment that
/// said so was wrong (gh #875). The loops below run over `prob.m_ineq()` and
/// over the finite entries of `lb`/`ub`; a problem with neither reaches the
/// end and returns `true` having tested nothing, which put an unconstrained
/// ill-conditioned QP back on the bare aggregate and returned `x₀ = 0.027`
/// for a true `3`. The stationarity arm this comment used to call redundant
/// is [`sigma_stationarity_is_genuine`], it runs as a conjunct ahead of this
/// one, and its doc comment carries the re-measurement.
///
/// # The test
///
/// Complementarity says one of the two factors is at zero, so it is asked as
/// exactly that, each factor against the scale it lives in:
///
/// - the slack is negligible — `|sⱼ| ≤ cut·max(|hⱼ|, |(Gx)ⱼ|)`, the largest
///   term that built it; **or**
/// - the multiplier is negligible — `|Gⱼᵢ·zⱼ| ≤ cut·dᵢ` at *every* variable
///   row `i` this row feeds, `dᵢ` being the largest term in that row's
///   stationarity equation. A multiplier that changes no stationarity row it
///   touches is a bound out of the active set, and its slack may then be
///   anything.
///
/// Neither factor needs a floor and neither is a product of unlike units,
/// which is what the aggregate `|zⱼsⱼ| / (gscale ∨ pscale)` was. On the
/// reported instance the un-normalized re-solve — the point a `σ` reject
/// routes to — comes back with `‖Px+c+Aᵀy+Gᵀz‖∞ = 7.6e-6`, genuinely small,
/// and `max |zⱼsⱼ| = 18.2`, which over `gscale = 4.0e10` reads `4.5e-10` and
/// sails through. Componentwise the two ratios are `2.9e-3` and `1.0`, so the
/// row is rejected — and `2.9e-3` is not an abstraction, it *is* the returned
/// `x`'s error, because `zs/z = s` is the distance from the bound.
///
/// **Nonnegative-orthant rows only, on purpose.** An orthant row is
/// complementary one row at a time; an SOC or PSD block is complementary as a
/// *block*, and reading its rows individually is pounce#209 — a feasible,
/// optimal QCQP made to look badly infeasible. Non-orthant blocks are skipped
/// and keep the aggregate test, which
/// [`QpSolution::kkt_residuals_conic`] already measures per block.
///
/// The variable-bound arrays are covered as well as `G`, because both shapes
/// reach here: [`solve_qp_ipm`] expands `lb`/`ub` into trailing orthant rows
/// before [`solve_qp_core`] ever sees them, but a caller that hands the core a
/// problem with bounds still in place gets the same test.
fn sigma_complementarity_is_genuine(
    prob: &QpProblem,
    cone: &CompositeCone,
    sol: &QpSolution,
    tol: f64,
    cut: f64,
    // Each variable row's stationarity denominator, the scale a multiplier
    // landing in it has to be significant against, from [`stationarity_rows`].
    dscale: &[f64],
) -> bool {
    let n = prob.n;
    // Which inequality rows are orthant rows, and what each one's `Gx` is.
    let mut orthant = vec![false; prob.m_ineq()];
    for (off, kind) in cone.blocks() {
        if let crate::cones::ConeKind::Nonneg(c) = kind {
            let dim = crate::cones::Cone::dim(c);
            for f in orthant.iter_mut().skip(*off).take(dim) {
                *f = true;
            }
        }
    }
    let mut gx = vec![0.0; prob.m_ineq()];
    prob.g_mul(&sol.x, &mut gx);
    // `max |Gⱼᵢ|`-weighted view of each row, built once: for row `j` the test
    // needs every `(i, Gⱼᵢ)` it touches.
    let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); prob.m_ineq()];
    for t in &prob.g {
        rows[t.row].push((t.col, t.val));
    }

    // The `max(1, ·)` floor is load-bearing, and its absence is a defect with
    // no lower bound on how wrong it gets. Without it the scale **collapses to
    // zero** exactly where the answer is most obviously right — a variable
    // resting on a bound of `0`, where `bound` and `x` are both `0` — and then
    // `|slack| <= cut·0` is false for every nonzero slack, however tiny. A
    // converged `1e-16` is rejected on that arithmetic. It is the same
    // convention `sigma_forward_error_is_small` uses for `‖x‖`, and for the
    // same reason: below a scale of 1 the only meaningful comparison is
    // absolute.
    //
    // gh #880 found this rather than fixing it: the cascade rejected an LP
    // whose relative KKT error was `9.5e-17` and whose `x` was the exact
    // vertex, and the `Optimal` it returned hid the rejection.
    //
    // **Measured inert on both corpora, not structurally inert** — the
    // distinction matters, and "it cannot produce a wrong answer" is the
    // argument CLAUDE.md names as the one that shipped gh #544. This guard
    // *is* the per-candidate verdict: accepting where it used to reject makes
    // `solve_qp_core` return the normalized solve rather than falling through
    // to the un-normalized re-solve, the direct driver and the `kkt_error`
    // pick, so a different candidate can come back and a demotion that would
    // have been recorded can be suppressed. It simply does not happen on
    // anything either corpus contains: identical census errors and iteration
    // counts, and no pre-existing fixture moves in the sweep.
    // `a_converged_slack_on_a_zero_bound_is_negligible` pins the guard
    // directly, which is the only evidence a corpus cannot give.
    let negligible = |v: f64, scale: f64| v.abs() <= cut * scale.max(1.0);
    for j in 0..prob.m_ineq() {
        if !orthant[j] {
            continue;
        }
        let (z, slack) = (sol.z[j], prob.h[j] - gx[j]);
        // Absolute, in the caller's own coordinates: a `tol`-small product is
        // complementary by the definition the caller was given. A non-finite
        // product compares false here and so falls through to the two ratio
        // tests rather than being waved past as "small" -- the gh #845 shape,
        // one crate over.
        let complementary_absolutely = (z * slack).abs() <= tol;
        if complementary_absolutely {
            continue;
        }
        if negligible(slack, prob.h[j].abs().max(gx[j].abs())) {
            continue;
        }
        if rows[j]
            .iter()
            .all(|&(i, gji)| negligible(gji * z, dscale[i]))
        {
            continue;
        }
        return false;
    }

    // The same two questions for bounds still carried on `prob` itself.
    for i in 0..n {
        let (lb, ub) = (prob.lb_of(i), prob.ub_of(i));
        for (z, slack, bound, finite) in [
            (sol.z_lb[i], sol.x[i] - lb, lb, lb > -1e19),
            (sol.z_ub[i], ub - sol.x[i], ub, ub < 1e19),
        ] {
            let complementary_absolutely = (z * slack).abs() <= tol;
            if !finite || complementary_absolutely {
                continue;
            }
            if negligible(slack, bound.abs().max(sol.x[i].abs())) || negligible(z, dscale[i]) {
                continue;
            }
            return false;
        }
    }
    true
}

/// The relative-KKT cut the `σ` path holds a claimed optimum to: `tol`-level
/// accuracy in the relative metric, with two orders of slack for the digits a
/// finite-precision solve cannot control — never looser than the flat
/// [`FALSE_OPTIMUM_REL_TOL`] a caller got before, so loosening `tol` cannot buy
/// more slack than the historical cut.
///
/// The flat cut alone is what left gh #414 open after the equilibrated repair.
/// It was calibrated against gh #324's *cold-start* certificate, which is
/// `O(1)`, so it separates that failure by three orders — and says nothing at
/// all about a point four orders inside it.
///
/// Measured on this crate's fixtures, as multiples of `tol` (which is what a
/// `tol`-tracking cut has to separate — the absolute numbers below are all at
/// the default `tol = 1e-8`):
///
/// | population | relative KKT | × `tol` |
/// |---|---|---|
/// | `issue414_cost_normalized_false_optimal`, the un-normalized re-solves this fix routes to | `5e-11 ‥ 1e-10` | `0.005 ‥ 0.01` |
/// | gh #324 cold-start family, after its re-solve | `6.9e-10 ‥ 2.0e-9` | `0.069 ‥ 0.20` |
/// | gh #286 huge-magnitude optima — genuine solves that only a relative arm can certify, so the population most at risk of a wrong reject | `6.9e-10 ‥ 3.2e-9` | `0.069 ‥ 0.32` |
/// | **worst genuine** | | **`0.32`** |
/// | **mildest false** | | **`625`** |
/// | `issue414_cost_normalized_false_optimal`, the `σ` points (`span` 3.7 ‥ 6.0) | `6.2e-6 ‥ 2.5e-3` | `625 ‥ 2.5e5` |
/// | `qcqp_columns_illcond`'s `σ` point (the one CLI fixture that reaches this path) | `9.6e-2` | `9.6e6` |
///
/// `100·tol` sits **313× above** the worst genuine solve and **6.25× below**
/// the mildest false one. The margin is deliberately lopsided toward the
/// genuine side: a wrong reject costs one un-normalized re-solve, a wrong
/// accept ships a wrong answer under `success=True`, and the genuine
/// population above is measured while the next one is not.
///
/// Two figures here correct gh #418's notes, which put the gh #286 optima at
/// `4e-10` and `1.5e-8` (`1.5·tol`) and the gh #414 false optima at
/// `2e-2 ‥ 1.2e2`. Re-measured on current `main` the gh #286 family reads
/// `6.9e-10 ‥ 3.2e-9`; the gh #414 original's `σ` point is not in the table at
/// all because it is rejected by the **absolute** arm, its relative residual
/// being inside even the flat cut — which is the fact
/// `the_false_optimum_is_invisible_unscaled_and_obvious_equilibrated` pins.
///
/// The tightening is affordable *here* and nowhere else in this file, for the
/// reason [`normalized_optimum_is_genuine_relative`] gives: a reject on this
/// path costs one un-normalized re-solve, which faces the same test again.
fn sigma_path_rel_tol(tol: f64) -> f64 {
    (100.0 * tol).min(FALSE_OPTIMUM_REL_TOL)
}

/// How much slack the `σ` demotion allows before calling a pick "far from
/// optimal" — see the table at the recording site in `solve_qp_core` for the
/// window this sits in, which is pinned from both sides by existing tests.
///
/// Module-scope rather than function-local because two sites ask the same
/// question of the same estimator: the cascade, about the pick it is
/// returning, and `solve_qp_ipm`, about the point `maybe_crossover` may have
/// replaced it with.
const SIGMA_DEMOTION_MARGIN: f64 = 10.0;

/// The `σ` demotion verdict, re-asked if [`crate::crossover::maybe_crossover`]
/// replaced the point it was recorded about.
///
/// gh#880 records the verdict inside `solve_qp_core`, about the candidate the
/// cascade returns. On a pure LP the crossover then purifies that interior
/// iterate to an **exact vertex** without re-entering the solver, so the
/// recorded bit describes a point that is no longer the answer.
/// `sigma_verdict`'s module doc names this and says a consumer sensitive to
/// which of the two points the bit describes "needs to re-record after
/// crossover rather than assume".
///
/// gh#888 created that consumer one merge earlier, and it is not a label: the
/// CLI reroutes `ProblemClass::Lp` on `OptimalInaccurate`, so a stale demotion
/// **discards the purified vertex** and re-solves on the NLP arm. The point
/// thrown away is the exact one.
///
/// Re-asking rather than clearing, deliberately. "Crossover fired, so the
/// demotion cannot apply" would be an argument from crossover's
/// never-regressing gate; this is a measurement of the point actually being
/// returned, through the same estimator with the same cut, so the two sites
/// cannot drift apart.
///
/// `before` is `None` when there was no verdict to re-record — the ordinary
/// path, which pays nothing, since the clone that produces it is taken only
/// when the cascade demoted something.
///
/// **Reachability, measured rather than assumed** (instrumented build, probes
/// on `hsde_cost_scale`, `sigma_verdict::record` and the crossover gate):
///
/// | | |
/// |---|---|
/// | crossover is on by default | **no** — `qp_crossover=yes` opts in |
/// | crossover *moves* `x` when enabled | **331 of 550** pure LPs |
/// | `σ` engages (`max(‖P‖∞,‖c‖∞)·ε > tol`) | 336 of those 550; 2 of 96 CLI fixtures |
/// | cascade records `uncertified` on a pure LP | **0 of 550** |
///
/// So the two halves have very different frequencies: the crossover half is
/// the *majority* case once the option is on, and the uncertified half is what
/// could not be produced. Note also that
/// [`sigma_forward_error_is_small`] returns early on `m_eq > 0`, so only a
/// model with **no equality rows** can be demoted at all — which is most of
/// why a netlib-shaped LP never is.
///
/// With the precondition forced, the effect is total and it is not cosmetic:
/// on the 182 LPs where crossover moves `x`, the stale verdict reroutes
/// **182 of 182** to the NLP arm, and scored against HiGHS on the 167 that
/// solve, keeping the crossover vertex is exact (median relative error `0`,
/// 167/167 within `1e-8`) while the reroute lands >10× further out on **43**
/// of them. The point being discarded is the exact one, which is the whole
/// argument for re-recording.
fn sigma_verdict_after_crossover(
    prob: &QpProblem,
    sol: &QpSolution,
    before: Option<&[f64]>,
    tol: f64,
    recorded: bool,
) -> bool {
    match before {
        // The status conjunct is part of the bit's definition at the
        // recording site — "this answer should be demoted", i.e. currently
        // labelled `Optimal` AND far from optimal — and that site's comment
        // says to widen the recording rather than the reader. Repeating it
        // here keeps the two writers of the same bit agreeing on what it
        // means. Unreachable today, since `demote_uncertified_sigma_optimum`
        // re-checks the status and crossover is never-regressing; it is
        // consistency, not behaviour (R5).
        Some(before) if before != sol.x.as_slice() => {
            sol.status == QpStatus::Optimal
                && !sigma_forward_error_is_small(
                    prob,
                    sol,
                    SIGMA_DEMOTION_MARGIN * sigma_path_rel_tol(tol),
                )
        }
        _ => recorded,
    }
}

/// The un-normalized KKT residuals of `sol`, each cone block measured as a
/// cone (gh #1056).
///
/// [`QpSolution::kkt_residuals`] reads every inequality row as an orthant row,
/// which on a second-order block is pounce#209: a converged SOC block has
/// rows with `Gx > h` and `zᵢsᵢ ≠ 0` — only `s₀ ≥ ‖s₁‖` and the *block*
/// product `⟨s, z⟩` are conditions. Asked that way, the `σ` verdict rejected
/// every normalized optimum a QCQP produced, since its per-row
/// "complementarity" is `O(‖z‖·‖s‖)` and `z` carries the full cost scale:
/// on `qcqp_ball` with cost `(1e14, 1e14)` the certified point read
/// `kkt_error ≈ 4.4e14`. The cascade then fell through to the un-normalized
/// embedding, which is exactly the solve `σ` exists to avoid, and from a cost
/// of `1e15` up that one fails — `IterationLimit` at an infeasible point, or
/// `NumericalFailure`.
///
/// On a pure orthant this is the orthant measure itself, so every QP and LP
/// that reaches the `σ` path is judged exactly as before.
fn cone_residuals(prob: &QpProblem, cone: &CompositeCone, sol: &QpSolution) -> QpResiduals {
    if cone.is_orthant() {
        sol.kkt_residuals(prob)
    } else {
        sol.kkt_residuals_conic(prob, &cone.specs())
    }
}

/// Each un-normalized KKT residual of `sol` over the natural magnitude of its
/// own terms — the ratio both `σ`-path cuts are applied to.
///
/// `cone` is the product cone the inequality rows live in; `None` is the
/// orthant, which is all the equilibrated-path caller ever sees. See
/// [`cone_residuals`] for why a cone-carrying caller must pass it.
fn unscaled_relative_kkt(prob: &QpProblem, cone: Option<&CompositeCone>, sol: &QpSolution) -> f64 {
    let res = match cone {
        Some(cone) => cone_residuals(prob, cone, sol),
        None => sol.kkt_residuals(prob),
    };
    let (gscale, pscale) = unscaled_residual_scales(prob, sol);
    (res.dual_infeasibility / gscale)
        .max(res.primal_infeasibility / pscale)
        .max(res.complementarity / gscale.max(pscale))
}

/// The natural magnitudes the un-normalized KKT residuals of `sol` are measured
/// against: the objective-gradient scale `‖Px‖∞ ∨ ‖c‖∞` for stationarity and
/// the rhs scale `‖b‖∞ ∨ ‖h‖∞` for primal feasibility, each floored at 1 so a
/// zero-scale block cannot divide by zero.
///
/// Both are evaluated **at the returned point**, not on the data alone: that is
/// the whole difference between this and `σ`, and the reason a residual `σ` was
/// willing to license can still be enormous relative to the gradient it has to
/// be small against.
fn unscaled_residual_scales(prob: &QpProblem, sol: &QpSolution) -> (f64, f64) {
    let mut px = vec![0.0; prob.n];
    prob.p_mul(&sol.x, &mut px);
    let gscale = inf_norm(&px).max(inf_norm(&prob.c)).max(1.0);
    let pscale = inf_norm(&prob.b).max(inf_norm(&prob.h)).max(1.0);
    (gscale, pscale)
}

/// The *relative* half of [`normalized_optimum_is_genuine`], ungated: each
/// residual over the natural magnitude of its own terms, against
/// [`FALSE_OPTIMUM_REL_TOL`].
///
/// Kept separate because the two callers can afford different strictness, and
/// the difference is what their failure branch does:
///
/// - [`normalized_optimum_is_genuine`] (the `σ` path) answers a question whose
///   "no" costs one un-normalized re-solve, which then faces the same test
///   again. It can afford the gate: a wrong "no" loses an iteration, never an
///   answer.
/// - [`demote_false_equilibrated_optimum`] answers a question whose "no" is a
///   demotion to [`QpStatus::NumericalFailure`], with no repair behind it. A
///   wrong "no" there destroys a correct answer, so it must reject only on
///   positive evidence that the point is bad — and "the stopping rule was not
///   entitled to a relative test at this scale" is not that evidence. It stays
///   ungated: `equilibrated_trace_objective_is_in_original_coordinates` is a
///   well-scaled LP (`‖c‖ = 1e3`) whose direct-driver point is correct at a
///   relative `1e-10` and an absolute residual just past `tol`; gating this
///   caller demotes it.
fn normalized_optimum_is_genuine_relative(prob: &QpProblem, sol: &QpSolution) -> bool {
    unscaled_relative_kkt(prob, None, sol) <= FALSE_OPTIMUM_REL_TOL
}

/// Solve `prob` the way `qp_hsde=no` would — the direct driver, Ruiz-
/// equilibrated — as the `σ` path's last resort (gh #846).
///
/// **Not generic, on purpose.** [`solve_qp_core`] cannot simply call itself or
/// [`equilibrated_solve`] with `use_hsde: false`: those are generic in the
/// backend factory, so a self-call monomorphizes `F`, `&mut F`, `&mut &mut F`,
/// … without end, and the compiler says so (`overflow evaluating the
/// requirement`). Taking `&mut dyn FnMut()` erases the parameter and the
/// instantiation graph closes.
///
/// It enters at [`solve_qp_ipm_core`] rather than [`solve_qp_direct`] because
/// the equilibration is the point. Measured on gh #846's family across
/// `mag = 1e7 ‥ 1e14`, the raw direct driver returns `NumericalFailure` at
/// `1e12` and `IterationLimit` at `1e13`, while the same driver behind Ruiz
/// returns `‖x − x*‖∞ ≤ 1e-6` at every magnitude. `prob` arrives with its
/// bounds already expanded into orthant rows, so `solve_qp_ipm_core` re-enters
/// [`solve_qp_core`] with `use_hsde` off and this branch is not reached again.
fn direct_driver_fallback(
    prob: &QpProblem,
    opts: &QpOptions,
    make_backend: &mut dyn FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
) -> QpSolution {
    let direct = QpOptions {
        use_hsde: false,
        ..*opts
    };
    solve_qp_ipm_core(prob, &direct, make_backend, None)
}

/// Bounds-agnostic Mehrotra predictor-corrector core. `prob.lb`/`ub` are
/// ignored here; the public [`solve_qp_ipm`] handles bound expansion.
fn solve_qp_core<F>(
    prob: &QpProblem,
    cone: &CompositeCone,
    opts: &QpOptions,
    warm: Option<&WarmStart>,
    mut make_backend: F,
    hook: Option<&mut dyn DebugHook>,
) -> QpSolution
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    if crate::deadline::expired() {
        return timed_out_solution(prob);
    }
    // gh #880: this attempt owns the `σ` verdict from here on. A retry that
    // re-enters must not inherit a verdict about the answer it is replacing.
    crate::sigma_verdict::clear();
    // Opt-in homogeneous self-dual embedding driver. It builds its own
    // factorization and self-starts, so it bypasses the warm-start /
    // factor-reuse plumbing below (warm is ignored — it cannot change the
    // solution, only the iteration count, which HSDE does not exploit yet).
    if opts.use_hsde {
        // Objective (cost) normalization for the embedding. HSDE deliberately
        // skips Ruiz row/column equilibration (its per-cone NT scaling
        // conditions the *constraint* system internally), but the NT scaling
        // does nothing about the sheer *magnitude* of the objective data
        // `(P, c)`. When those coefficients are enormous — e.g. a badly-scaled
        // QP with `‖P‖ ~ 1e21` (gh #286) — the homogeneous embedding's `τ`
        // collapses toward the `τ → 0` certificate boundary: the dual residual
        // scale swamps the `τ`-row, primal feasibility then crawls, and the
        // solve grinds to its iteration cap at a box-violating iterate even
        // though the dual/gap converged in a few dozen steps. Dividing the
        // objective by a scalar `σ ≥ 1` (argmin-invariant: the minimizer of
        // `½xᵀPx+cᵀx` and of `½xᵀ(P/σ)x+(c/σ)ᵀx` coincide) restores an O(1)
        // objective so `τ` stays healthy and the embedding converges in a
        // handful of iterations — the cost scaling Clarabel/OSQP apply as a
        // matter of course. The recovered dual multipliers and objective are
        // in the scaled metric and are mapped back below (`y,z ← σ·y,σ·z`,
        // `obj ← σ·obj`); the primal `x` needs no correction.
        //
        // Gated on `σ` being large enough to actually threaten the embedding
        // (see [`hsde_cost_scale`]) and rounded to a power of two, so ordinary
        // and moderately-scaled data — including the large-data QP cluster
        // whose magnitude lives in `‖x*‖`, not the coefficients — are left
        // **bit-for-bit unchanged** (`σ = 1`, the wrapper is a no-op).
        let sigma = hsde_cost_scale(prob, opts.tol);
        if sigma != 1.0 {
            let scaled = prob.scaled_objective(1.0 / sigma);
            // The normalized objective is the original divided by `σ`; the
            // caller's objective constant is in the original metric, so it is
            // divided too (see [`QpOptions::obj_constant`]).
            let inner = QpOptions {
                obj_constant: opts.obj_constant / sigma,
                ..*opts
            };
            let sol =
                cost_normalized_hsde_solve(&scaled, cone, &inner, sigma, &mut make_backend, hook);
            // gh #324: the cost normalization divides the objective by σ (sized
            // to ‖P‖∞). When ‖c‖ ≪ σ — a huge Hessian coefficient paired with a
            // modest gradient, e.g. `P = diag(1e-10, 1e10)`, `c = [-1, -1]` — the
            // *scaled* cold-start dual residual ‖c/σ‖ underflows below `tol`, so
            // the embedding certifies `Optimal` at the untouched start (x = 0),
            // nowhere near stationary in the original metric (kkt_error ≈ ‖c‖).
            // A normalized `Optimal` must therefore be re-checked against the
            // true, un-normalized *relative* KKT residual. When it is spurious
            // the un-normalized solve — well-conditioned whenever σ has not
            // actually collapsed τ, which is exactly the ‖c‖ ≪ σ regime — reaches
            // the real optimum; if that solve cannot converge either, its honest
            // non-`Optimal` status stands (never a false `Optimal`).
            // A debugger stop lands here as a non-`Optimal` status, and the
            // re-solves below run unhooked — so the halted run would be
            // replaced by one the debugger never saw (gh #892). Take the
            // stopped result as it stands.
            if sol.status != QpStatus::Optimal
                || crate::debug_stop::requested()
                || normalized_optimum_is_genuine(prob, cone, &sol, opts.tol)
            {
                tracing::debug!(
                    sigma,
                    status = ?sol.status,
                    "convex sigma: normalized solve accepted"
                );
                return sol;
            }
            tracing::debug!(
                sigma,
                kkt_error = cone_residuals(prob, cone, &sol).kkt_error(),
                "convex sigma: normalized optimum rejected, re-solving un-normalized"
            );
            let sol_scalars = crate::hsde_scalars::peek();
            let (plain, plain_scalars) = crate::hsde_scalars::tracked(|| {
                crate::hsde::solve_conic_hsde(prob, cone, opts, &mut make_backend, None)
            });
            if plain.status == QpStatus::Optimal
                && normalized_optimum_is_genuine(prob, cone, &plain, opts.tol)
            {
                tracing::debug!("convex sigma: un-normalized re-solve accepted");
                return plain;
            }
            // An infeasibility / unboundedness certificate is not this guard's
            // to overturn — it is positive evidence about the problem rather
            // than a claimed optimum, and the historical code returned it here
            // unconditionally. Only a *claimed optimum* (or a non-convergence,
            // which claims nothing) goes on to the third driver.
            if matches!(
                plain.status,
                QpStatus::PrimalInfeasible | QpStatus::DualInfeasible
            ) {
                return plain;
            }
            // gh #846: the un-normalized re-solve is still the *embedding*, and
            // the embedding's own stopping test normalizes the duality gap by
            // the objective's magnitude (`gap / (1 + |obj|)`, see
            // `hsde::solve_conic_hsde`). On data whose coefficients reach `1e11`
            // that licenses an absolute gap of `tol·|obj|`, which on the
            // flattest curvature in the spectrum is a large distance in `x`:
            // measured on the reported 6-variable box QP, `|obj| = 1.18e10` and
            // the returned `x₀` sits `2.9e-3` off its bound. So `σ` is an
            // amplifier here, not the origin, and rejecting its certificate
            // only moves the caller from `1.6e-1` wrong to `2.9e-3` wrong.
            //
            // The direct driver below applies its stopping test in the caller's
            // own coordinates and has no objective-relative gap arm, so it is
            // untouched by that. Measured across `mag = 1e7 ‥ 1e14` on the
            // reported family it returns `‖x − x*‖∞ ≤ 1e-6` at every magnitude
            // while the embedding degrades from `1e9` up. Its answer is taken
            // only when it passes the same test the two embedding answers just
            // failed, so this can substitute a *certified* point for an
            // uncertified one and nothing else.
            //
            // Reached only after two `Optimal` answers have both been judged
            // false, which on the corpora is never: 1 of 79 CLI fixtures
            // reaches `σ` at all and 0 of 138 Maros-Meszaros problems do.
            // The direct driver is an **orthant-only** entry point: Ruiz is a
            // row scaling and `solve_qp_ipm_core`'s own comment says
            // cone-carrying problems never reach it, since SOC/exp/power solve
            // through `solve_socp_ipm`. Handing it a QCQP silently drops the
            // cone structure and returns the answer to a different problem —
            // measured on `qcqp_columns_illcond`, `-210.53` against the
            // `-364.2102` that `solver_selection=nlp` and `qp_hsde=no` both
            // agree on. So on anything but a pure orthant this fallback does
            // not exist, and the un-normalized re-solve stands exactly as it
            // did before gh #846.
            //
            // gh #1056: what *does* exist on a second-order cone is the last
            // step below without the direct driver — return the closest claimed
            // optimum and let the forward-error arm decide its status. Before,
            // the un-normalized re-solve was returned whatever it was, and on
            // `qcqp_ball` with cost `(1e22, 1)` it is `NumericalFailure` while
            // the normalized solve sits `8.4e-11` from `x*`: rejected only
            // because row `x₁`'s scale (`c₁ = 1`) is 22 orders below `σ`, where
            // neither its stationarity nor its box multipliers can resolve.
            // The forward-error arm reads that point as `‖Δ‖ = 8.4e-11`, which
            // is its actual error in `x₀`. PSD blocks have no stiffness for that arm to read
            // (it would decline, i.e. accept everything), so they keep the
            // historical return.
            if !cone.is_orthant() {
                let has_psd = cone
                    .blocks()
                    .iter()
                    .any(|(_, k)| matches!(k, crate::cones::ConeKind::Psd(_)));
                if has_psd {
                    tracing::debug!("convex sigma: PSD cone, keeping the un-normalized re-solve");
                    return plain;
                }
                let mut candidates = vec![sol, plain];
                let pick = candidates
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| c.status == QpStatus::Optimal)
                    .min_by(|(_, a), (_, b)| {
                        cone_residuals(prob, cone, a)
                            .kkt_error()
                            .total_cmp(&cone_residuals(prob, cone, b).kkt_error())
                    })
                    .map_or(1, |(i, _)| i);
                crate::hsde_scalars::set([sol_scalars, plain_scalars][pick]);
                let far_from_optimal = !sigma_forward_error_is_small_in(
                    prob,
                    Some(cone),
                    &candidates[pick],
                    SIGMA_DEMOTION_MARGIN * sigma_path_rel_tol(opts.tol),
                );
                tracing::debug!(
                    pick,
                    far_from_optimal,
                    status = ?candidates[pick].status,
                    "convex sigma: cone program, nothing certified, returning \
                     the closest claimed optimum"
                );
                // The same narrow bit the orthant cascade records below.
                crate::sigma_verdict::record(
                    candidates[pick].status == QpStatus::Optimal && far_from_optimal,
                );
                return candidates.swap_remove(pick);
            }
            let (direct, direct_scalars) = crate::hsde_scalars::tracked(|| {
                direct_driver_fallback(prob, opts, &mut make_backend)
            });
            if direct.status == QpStatus::Optimal
                && normalized_optimum_is_genuine(prob, cone, &direct, opts.tol)
            {
                tracing::debug!("convex sigma: direct-driver fallback accepted");
                // gh#990: not the discarded embedding runs' `tau`/`kappa`.
                crate::hsde_scalars::set(direct_scalars);
                return direct;
            }
            // Nothing was certified. Rather than default to any one driver,
            // hand back whichever claimed optimum is closest to optimality in
            // the **caller's own coordinates** — `kkt_error` is absolute and
            // un-normalized, so this is the caller's own definition of the
            // thing, and it is a ranking rather than another threshold to
            // calibrate. It cannot promote a non-converged iterate over a
            // converged one: only `Optimal` candidates are eligible, and if
            // none is, the un-normalized re-solve's honest status stands as it
            // always did.
            //
            // Measured on gh #846's family this is what closes the last two
            // gaps. At `‖P‖ ~ 1e23` the embedding reaches its iteration cap
            // both times while the direct driver converges in 22 iterations to
            // `1e-17`; on a spectrum reaching down to `1e-2` no candidate is
            // certifiable at all, and the direct driver's `1.3e-5` is returned
            // instead of the embedding's `9.9e-1`.
            // Index 1 is the un-normalized re-solve, whose honest status is
            // what a caller got before this fallback existed and is therefore
            // the default when nothing claims an optimum at all.
            let mut candidates = vec![sol, plain, direct];
            let pick = candidates
                .iter()
                .enumerate()
                .filter(|(_, c)| c.status == QpStatus::Optimal)
                .min_by(|(_, a), (_, b)| {
                    cone_residuals(prob, cone, a)
                        .kkt_error()
                        .total_cmp(&cone_residuals(prob, cone, b).kkt_error())
                })
                .map_or(1, |(i, _)| i);
            // gh#990: the slot describes the candidate returned.
            crate::hsde_scalars::set([sol_scalars, plain_scalars, direct_scalars][pick]);
            tracing::debug!(
                pick,
                kkt_error = cone_residuals(prob, cone, &candidates[pick]).kkt_error(),
                status = ?candidates[pick].status,
                "convex sigma: nothing certified, returning the closest \
                 claimed optimum"
            );
            // gh #880: the point is the best available and stays, but the
            // cascade has now declined to certify it three times over and the
            // caller must not be handed it under a bare `Optimal`. Recorded
            // rather than applied here: `OptimalInaccurate` is one of the
            // statuses `solve_qp_ipm_core` reads as the badly-scaled pathology
            // worth a Ruiz-equilibrated retry, and that retry is accepted
            // whenever it converges to a clean `Optimal` — its status
            // outranking the better answer. Measured, demoting at this line
            // takes the gh #880 census's worst forward error from `3.06e-04`
            // to `3.93e+01`. `solve_qp_ipm` applies it once every retry has
            // run.
            // What gets recorded is **not** "the cascade certified nothing".
            // That verdict mixes two different questions: whether the residual
            // is small in *absolute* terms, which legitimately depends on the
            // objective's scale, and whether `x` is far from the optimum,
            // which does not. Recording the mixture makes the status flap
            // under an objective rescaling that leaves the argmin unchanged by
            // identity — measured over `k = 1e-2 ‥ 1e8` on a `cond = 1e10`
            // coupled model it oscillates Optimal/Inaccurate six times, which
            // is not a contract anyone can use, and is the same
            // scale-dependence gh #880 is about in the first place.
            //
            // The forward-error arm is the scale-free half. Unconstrained,
            // `Δ = −P⁻¹(Px + c)` is exactly invariant under
            // `(P, c) → k(P, c)`, and `‖Δ‖/max(1, ‖x‖)` is the basis-free
            // distance this issue added it to measure. It is the arm that
            // answers the question a status should answer.
            // ... and asked with a margin, because a status must not flip on
            // rounding noise. At `cond = 1e10` the realized forward error is
            // `1.47e-6` against a cut of `1e-6`: the model sits *on* the
            // decision boundary, and sweeping an inert objective rescaling
            // `k = 1e-2 ‥ 1e8` across it flips the verdict six times, since
            // each `k` reaches a slightly different iterate. That is
            // solve-to-solve variation, not summation noise. `cond = 1e12`
            // (`3.06e-04`, 300x the cut) is decisive at every `k`.
            //
            // **The constant is pinned from both sides by tests that already
            // exist**, which is a checkable claim rather than an asserted one:
            //
            // | margin | outcome |
            // |---|---|
            // | `<= 2` | `an_inert_objective_rescaling_stays_inert_on_the_coupled_arm` fails — the rescaling flaps |
            // | `5`, `10` | green |
            // | `>= 50` | `every_tolerance_is_correct_on_the_coupled_arm` fails — stops demoting where it must |
            // | `>= 200` | `a_bound_constrained_coupled_instance_is_solved` fails too |
            //
            // So the admissible window is `(2, 50)` and `10` is roughly its
            // geometric centre. (An earlier draft justified this by the plain
            // summation's `0.29x`–`5.4x` spread against a `Fraction`
            // reference; that is the noise of an estimator this same change
            // replaces with `residual_compensated`, so it cannot be the
            // reason.)
            let far_from_optimal = !sigma_forward_error_is_small(
                prob,
                &candidates[pick],
                SIGMA_DEMOTION_MARGIN * sigma_path_rel_tol(opts.tol),
            );
            // NOTE the bit recorded is narrower than the module's parameter
            // name suggests: it is "this answer should be demoted", i.e. the
            // pick is *currently* labelled `Optimal` **and** it is far from
            // optimal. An uncertified pick that already carries a non-`Optimal`
            // status records `false`, because there is nothing to demote. That
            // is exactly what `demote_uncertified_sigma_optimum` needs and the
            // two checks are deliberately redundant, but a second consumer —
            // a diagnostic, a log line, a sensitivity gate — would
            // under-report uncertified points if it read this bit as "the
            // cascade certified nothing". Widen the recording, not the reader.
            crate::sigma_verdict::record(
                candidates[pick].status == QpStatus::Optimal && far_from_optimal,
            );
            return candidates.swap_remove(pick);
        }
        return crate::hsde::solve_conic_hsde(prob, cone, opts, make_backend, hook);
    }

    // Build the fixed KKT pattern and an initial factorization, then run
    // the iteration. The pattern is constant across iterations (only the
    // cone scaling block changes), so the loop `refactor`s rather than
    // re-analyzing. Build-once / solve-many across *instances* with the
    // same pattern is exposed via [`QpFactorization`].
    let (kkt, mut fact) = match build_factorization(prob, cone, opts, &mut make_backend) {
        Ok(pair) => pair,
        Err(()) => {
            let n = prob.n;
            return failed_solution(
                prob,
                vec![0.0; n],
                vec![0.0; prob.m_eq()],
                vec![0.0; prob.m_ineq()],
                0,
            );
        }
    };
    if crate::deadline::expired() {
        return timed_out_solution(prob);
    }
    run_ipm(prob, cone, opts, &kkt, &mut fact, warm, hook)
}

/// Build the constant KKT pattern for `prob` and a `Factorization` over
/// it (seeded with the initial scaling). Shared by the single-shot path
/// and the reusable [`QpFactorization`] handle. `Err(())` ⇒ the initial
/// factorization failed.
pub(crate) fn build_factorization<F>(
    prob: &QpProblem,
    cone: &CompositeCone,
    opts: &QpOptions,
    make_backend: &mut F,
) -> Result<(KktStructure, Factorization), ()>
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    let (kkt, vals) = seed_kkt(prob, cone, opts);
    let fact = kkt.factorization(vals, make_backend()).map_err(|_| ())?;
    Ok((kkt, fact))
}

/// The KKT pattern for `prob` and the full-layout values that seed its
/// factorization.
pub(crate) fn seed_kkt(
    prob: &QpProblem,
    cone: &CompositeCone,
    opts: &QpOptions,
) -> (KktStructure, Vec<Number>) {
    // Seed the scaling at the cone identity (s = z = e ⇒ block = I).
    let mut e = vec![0.0; prob.m_ineq()];
    cone.identity(&mut e);

    let kkt = KktStructure::build(prob, cone, opts.reg, opts.kkt_row_elim);
    let mut kkt_vals = kkt.values.clone();
    kkt.update_blocks(cone, &e, &e, opts.reg, &mut kkt_vals);
    // gh#986 item 3: the seed factorization is numeric as well as symbolic,
    // and at `qp_reg = 0` a consistent duplicated equality row makes it
    // singular (a zero pivot on a variable only the dependent rows touch) —
    // the solve then died at iteration 0 as a `NumericalFailure`. The seed
    // values only feed the symbolic analysis (every iteration refactors with
    // its own regularization), so with *no* static regularization requested
    // the seed carries a token floor on the `(x, x)` and equality blocks.
    // Any `reg > 0` — the default included — seeds exactly as before.
    if opts.reg <= 0.0 {
        const SEED_REG_FLOOR: f64 = 1e-8;
        kkt.update_primal_reg(SEED_REG_FLOOR, &mut kkt_vals);
        kkt.update_eq_reg(SEED_REG_FLOOR, &mut kkt_vals);
    }
    (kkt, kkt_vals)
}

/// The **scale-relative** convergence arm of the direct driver: the primal and
/// dual residuals measured against the natural magnitude of their own terms,
/// and *permitted to conclude only* once `tol`-level absolute accuracy is below
/// the finite-precision floor ([`crate::hsde::relative_stop_permitted`], the
/// same gate and the same normalizers the HSDE loop already applies).
///
/// Without it the direct driver has no way to finish a solve whose data puts
/// the absolute test out of reach. `scaled_feasible_a` (gh #689) is the
/// canonical case: the Ruiz-equilibrated problem's optimum sits at `‖x̂‖ ≈ 5e9`
/// against `‖ĥ‖ ≈ 5e9`, so forming `Gx + s − h` cancels two `5e9` quantities
/// and the primal residual floors at `5e-6 ≈ 4 ulp` — a thousand times `tol` —
/// while the iterate is the *exact* optimum (its true KKT error reads `4e-25`).
/// The absolute test can never pass there, so the loop ran on past its own
/// answer until `s` and `z` underflowed into the denormals and the
/// factorization broke down: 175 iterations to a `NumericalFailure` sitting on
/// the optimum. With this arm the same solve stops at 27.
///
/// **Complementarity is deliberately left absolute.** The relaxation is
/// justified by *cancellation*, not by size: `Gx + s − h` and
/// `Px + c + Aᵀy + Gᵀz` are differences of like-magnitude terms, so their
/// achievable accuracy is `≈ scale·ε` and below that floor only a relative
/// statement is meaningful. `μ = ⟨s,z⟩/deg` is a **sum of products of
/// nonnegatives** — nothing cancels, and it converges to zero at any problem
/// scale — so there is no floor to excuse relaxing it, and relaxing it costs
/// real accuracy: normalizing `μ` by the objective magnitude (the shape
/// [`equilibrated_kkt_rel_parts`] and HSDE's `gap_rel` use) hands a QP whose
/// objective is dominated by a constant offset a blanket `|obj|`-sized
/// tolerance on the gap. On `scaled_feasible_a` that offset is `5e11`, so the
/// relative-gap form stops `~5e3` of objective early — the very
/// objective instability gh #689 reports on this fixture pair. Holding `μ`
/// absolute lands the same solve on the exact optimum.
///
/// The outer gate reads only `‖c‖, ‖b‖, ‖h‖, ‖s‖`, and decides which allowance
/// applies. When one of them is past the crossover, an entry whose own terms
/// are too is read relative to them, at `tol`. When none is, the primal rows
/// stay absolute, and a stationarity entry is excused only by its own
/// round-off floor, `REL_FLOOR_KAPPA·ε` times its terms (gh#1429): `P` can be
/// large while `c`, `b` and `h` are `O(1)`, and `Px + c + Aᵀy` then cancels
/// `1e9`-sized terms, so its floor sits above `tol` with nothing in the gate
/// to say so. That solve ran to `max_iter` on its own answer. The allowance is
/// the floor and not `tol·scale`, which on the same model would pass a dual
/// residual of about 10.
///
/// "Their own terms" is per row and per column (gh#988 review), not the
/// global `∞`-norms it once was: a residual is excused only by the magnitude
/// of the terms *it* is a difference of, so a row below the crossover keeps
/// the absolute test however large some other row is.
#[allow(clippy::too_many_arguments)]
fn scale_relative_stop(
    prob: &QpProblem,
    x: &[f64],
    y: &[f64],
    z: &[f64],
    s: &[f64],
    r_p: &[f64],
    r_g: &[f64],
    r_d: &[f64],
    mu: f64,
    unit_d: f64,
    tol: f64,
) -> bool {
    if !(mu < tol) {
        return false;
    }
    let norm_s = inf_norm(s);
    let cheap = inf_norm(&prob.c)
        .max(inf_norm(&prob.b))
        .max(inf_norm(&prob.h))
        .max(norm_s);
    let data_scaled = crate::hsde::relative_stop_permitted(cheap, tol);
    // gh#988 (review): each residual is excused only by the scale of *its own*
    // terms. The global `pinf / (1 + max(‖Ax‖, ‖b‖, ‖h‖, ‖s‖))` let one large
    // right-hand side loosen every row: rows `x0+x1 = 1` and `x0+x1 = 1.5`
    // beside an unrelated `x2 <= 1e8` stopped `Optimal` at `|Ax-b| = 0.25`.
    // A row whose own magnitude is below the crossover keeps the absolute
    // test; one above it is read relative to itself, which is the only thing
    // finite precision actually prevents.
    let allowed = |scale: f64, abs: f64| {
        if data_scaled && crate::hsde::relative_stop_permitted(scale, tol) {
            tol * (1.0 + scale)
        } else {
            abs
        }
    };
    let (n, m_eq, m_ineq) = (prob.n, prob.m_eq(), prob.m_ineq());
    // Row magnitudes `|rhs_i| + Σ_j |a_ij x_j|`.
    let mut eq_mag: Vec<f64> = prob.b.iter().map(|v| v.abs()).collect();
    for t in &prob.a {
        eq_mag[t.row] += (t.val * x[t.col]).abs();
    }
    if !(0..m_eq).all(|i| r_p[i].abs() < allowed(eq_mag[i], tol)) {
        return false;
    }
    let mut in_mag: Vec<f64> = (0..m_ineq)
        .map(|i| prob.h[i].abs().max(s[i].abs()))
        .collect();
    for t in &prob.g {
        in_mag[t.row] += (t.val * x[t.col]).abs();
    }
    if !(0..m_ineq).all(|i| r_g[i].abs() < allowed(in_mag[i], tol)) {
        return false;
    }
    // Column magnitudes of the stationarity terms `|c_j| + Σ|P_jk x_k| +
    // Σ|a_ij y_i| + Σ|g_ij z_i|`.
    let mut col_mag: Vec<f64> = prob.c.iter().map(|v| v.abs()).collect();
    for t in &prob.p_lower {
        col_mag[t.row] += (t.val * x[t.col]).abs();
        if t.row != t.col {
            col_mag[t.col] += (t.val * x[t.row]).abs();
        }
    }
    for t in &prob.a {
        col_mag[t.col] += (t.val * y[t.row]).abs();
    }
    for t in &prob.g {
        col_mag[t.col] += (t.val * z[t.row]).abs();
    }
    let floor = if data_scaled {
        0.0
    } else {
        crate::hsde::REL_FLOOR_KAPPA * f64::EPSILON
    };
    (0..n).all(|j| r_d[j].abs() < allowed(col_mag[j], (tol * unit_d).max(floor * col_mag[j])))
}

/// Detects a direct-driver solve that has **stalled short of feasibility**
/// (gh#988 review): the primal residual sits above `tol` and has stopped
/// falling.
///
/// The second pass read this signature as "converged to a finite-precision
/// floor" and accepted the iterate as `Optimal` whenever the residual was
/// under `tol` relative to `1 + ‖b‖∞, ‖h‖∞, ‖s‖∞`. Both halves of that were
/// wrong. The relative test is global, so a single large right-hand side
/// excused every row: `x0+x1 = 1`, `x0+x1 = 1.5` beside an unrelated
/// `x2 <= 1e8` came back `Optimal` with `|Ax-b| = 0.25` where the cold solve
/// certifies `primal_infeasible`. And on the production LP the floor was not
/// a floor at all: traced per iteration, `‖dy‖` equals `pinf/δ_c` exactly
/// (`4.78e-8 / 1e-10 = 478`) and `‖dx‖ → 1e-8` -- the regularization of the
/// equality block absorbs the whole residual, while a bound multiplier of
/// `6.7e3` on a shipment row violated by `5.5e-8` walks down by `478` per
/// iteration. The accepted point had complementarity `2.6e-4`.
///
/// So this detector never concludes anything, and runs only on a warm leg with
/// a cold fallback behind it (see [`STALL_EXIT`]). It ends the loop with a
/// non-verdict ([`QpStatus::NumericalFailure`]), which the final-verdict block
/// below classifies from the *true* KKT error of the point (`Optimal` under
/// `tol`, `OptimalInaccurate` under `reduced_accuracy_band`, otherwise unchanged), and which
/// the warm-start entry point answers with its cold HSDE fallback. The only
/// thing the detector buys is not spending the rest of `max_iter` on a stall:
/// `μ` under `tol` (complementarity is finished, the iterate sits on its
/// boundary), `pinf ≥ tol`, and the primal residual not halved over the last
/// [`Self::WINDOW`] iterations. A solve whose residual is still halving every
/// few iterations -- slow but real progress -- never trips it. Without `μ`
/// under `tol` the window is [`Self::LONG_WINDOW`]: the same MPC at 200 steps
/// and `T0 = -4` holds `pinf = 2.71e-2` with `μ` wandering at `1e-2` while
/// `‖y‖` climbs to `2e8`, and ran its warm leg to `max_iter` before the cold
/// certificate (219 iterations against 19; now 57). The dual residual is
/// deliberately not required: on an infeasible neighbour (the MPC
/// of gh #988 item 1) the drifting multipliers reach `‖y‖ ~ 1e9` and hold the
/// dual residual at their own rounding floor, `~1e-7`, so a `dinf < tol` gate
/// kept the stalled warm leg running to `max_iter` (133 iterations against a
/// cold certificate in 14).
#[derive(Default)]
struct PrimalStall {
    /// Primal residuals of the most recent iterations with `pinf ≥ tol`
    /// (oldest first, at most `LONG_WINDOW + 1`).
    hist: Vec<f64>,
}

impl PrimalStall {
    /// Window once `μ` is under `tol`.
    const WINDOW: usize = 5;
    /// Window regardless of `μ`.
    const LONG_WINDOW: usize = 15;

    fn observe(&mut self, pinf: f64, mu_scaled: f64, tol: f64) -> bool {
        if pinf < tol || !pinf.is_finite() {
            self.hist.clear();
            return false;
        }
        self.hist.push(pinf);
        if self.hist.len() > Self::LONG_WINDOW + 1 {
            self.hist.remove(0);
        }
        let not_halved =
            |w: usize| self.hist.len() > w && pinf > 0.5 * self.hist[self.hist.len() - 1 - w];
        (mu_scaled < tol && not_halved(Self::WINDOW)) || not_halved(Self::LONG_WINDOW)
    }
}

/// Build the starting iterate `(x, y, z, s)` for [`run_ipm`] by **Mehrotra-style
/// recentering** (Mehrotra 1992, §7) of a seed point — the warm start when one
/// is supplied, otherwise the origin `x = 0, y = 0, z = e`.
///
/// The cold seed goes through the same recentering as a warm one, which is what
/// sizes it to the problem's own data (gh #689). The historical cold start,
/// `s = z = e` regardless of the data, is *not* a starting point: it is a fixed
/// point of unit scale asserted over a problem whose slacks may live anywhere.
/// On `scaled_feasible_a` the Ruiz-equilibrated feasible set sits at
/// `‖h‖ ≈ 5e9`, so from `s = e` the very first Newton direction — a perfectly
/// good `‖dx‖ ≈ 2.9e9`, pointed at the optimum — was cut by
/// fraction-to-boundary to `α ≈ 8e-9`. The iterate could not move; the
/// corrector, dividing `σμ` by slacks pinned at `1`, then returned directions
/// of `1e18`, `z` blew up to `7e21`, and the solve diverged to the iteration
/// cap at `kkt_error 8e45`. Seeding `s` from the implied slacks instead makes
/// the same solve converge in 27 iterations. (This is the failure mode
/// [`QpOptions::use_hsde`] documents the direct driver for — NETLIB `nl`,
/// "`mu` to ~1e11" — with a measurement attached.)
///
/// The recentering, for either seed:
///
/// 1. Keep the seed primal `x` and equality multipliers `y`.
/// 2. Take the implied slacks `s̃ = h − Gx` (their signs encode which
///    inequalities the seed `x` makes active/violated) and the seed `z`.
///    From the origin this is `s̃ = h`, so the primal scale of the start is
///    the problem's own.
/// 3. Shift both into the strict interior by `δ = max(−1.5·min(·), floor)`.
///    The `floor` is **adaptive**: it is the seed point's KKT residual `ρ`
///    on *this* problem, clamped to `[1e-9·scale, 0.1·scale]` with
///    `scale = max(1, ‖s̃‖∞, ‖z‖∞)`. A converged warm point sits on the
///    complementarity boundary (`s̃ᵢ` or `zᵢ ≈ 0`), so a floor is required
///    to keep the restart interior — but a *fixed* floor overwrites the
///    warm dual structure and degrades to a primal-only warm start.
///    Sizing the floor to `ρ` keeps `s`/`z` near their warm (correctly
///    structured) values when the problem is nearby (small `ρ`), so the
///    IPM exploits the warm duals — and softens toward the conservative
///    `0.1·scale` when the active set has moved (large `ρ`). This both
///    deepens the benefit on nearby problems and keeps it from ever doing
///    worse than a centered start. From the cold seed the same rule reads
///    as "size the interior floor to the residual the origin leaves", which
///    is the scale the first Newton step has to work in.
/// 4. A final centering shift `½(s·z)/Σz`, `½(s·z)/Σs` balances `s` and
///    `z` (Mehrotra's second step).
///
/// The returned iterate always satisfies `s > 0, z > 0`. If `warm`'s
/// dimensions don't match the (expanded) problem it is ignored and the
/// cold seed is used, so a stale warm start can never corrupt a solve.
fn init_iterate(
    prob: &QpProblem,
    cone: &CompositeCone,
    n: usize,
    m_eq: usize,
    m_ineq: usize,
    warm: Option<&WarmStart>,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    // The seed point. A matching warm primal `x` is enough to warm start;
    // `y`/`z` fall back to the cold values when they don't match (so a
    // primal-only warm start — e.g. feeding back just the previous primal —
    // is supported). With no warm start the seed is the origin with the cone
    // identity duals — the historical cold start's `(x, y, z)`.
    //
    // Both seeds then go through the *same* Mehrotra recentering below, which
    // is what sizes the cold start to the problem's own data (gh #689). See
    // this function's doc comment for why `s = z = e` is not a starting point.
    let mut ident = vec![0.0; m_ineq];
    cone.identity(&mut ident);
    let (x, y, mut z) = match warm {
        Some(w) if w.x.len() == n => (
            w.x.clone(),
            if w.y.len() == m_eq {
                w.y.clone()
            } else {
                vec![0.0; m_eq]
            },
            if w.z.len() == m_ineq {
                w.z.clone()
            } else {
                ident.clone()
            },
        ),
        _ => (vec![0.0; n], vec![0.0; m_eq], ident.clone()),
    };

    // No cone: x/y are the whole iterate, s/z are empty.
    if m_ineq == 0 {
        return (x, y, z, Vec::new());
    }

    // Implied slacks s̃ = h − Gx.
    let mut gx = vec![0.0; m_ineq];
    prob.g_mul(&x, &mut gx);
    let mut s: Vec<f64> = (0..m_ineq).map(|i| prob.h[i] - gx[i]).collect();

    let scale = 1.0_f64.max(inf_norm(&s)).max(inf_norm(&z));

    // Adaptive interior floor sized to the seed point's KKT residual ρ on
    // *this* problem. ρ measures how far the seed is from satisfying the
    // KKT system: a small ρ (nearby problem, stable active set) lets the
    // slacks/multipliers stay near their warm — correctly structured —
    // values, so the IPM exploits the warm duals and needs few steps; a
    // large ρ (the active set moved, so the warm point is badly infeasible)
    // softens the floor toward the conservative `0.1·scale`. This
    // self-corrects: warm starting never does worse than a centered start,
    // and gains the most when it can. From the cold seed ρ is just the
    // residual the origin leaves, which is the scale the first Newton step
    // has to work in.
    let floor = {
        let mut rd = prob.c.clone();
        prob.p_mul_add(&x, &mut rd);
        prob.at_mul_add(&y, &mut rd);
        prob.gt_mul_add(&z, &mut rd);
        let mut rp: Vec<f64> = prob.b.iter().map(|b| -b).collect();
        prob.a_mul_add(&x, &mut rp);
        // Inequality infeasibility of the seed point: max(0, Gx − h) = −s̃.
        let viol = s.iter().fold(0.0_f64, |m, &si| m.max((-si).max(0.0)));
        let rho = inf_norm(&rd).max(inf_norm(&rp)).max(viol);
        rho.clamp(1e-9 * scale, 0.1 * scale)
    };
    // Project (s, z) into the strict interior of each cone block and
    // rebalance (orthant: positivity + Mehrotra; SOC: lift λ_min).
    cone.recenter_warm(&mut s, &mut z, floor);
    (x, y, z, s)
}

/// Run the Mehrotra predictor-corrector iteration for `prob` given an
/// already-built KKT pattern (`kkt`) and a live `Factorization` (`fact`)
/// over that pattern. The factorization is re-numeric-factored each
/// iteration (symbolic reuse); when `fact` is reused across instances
/// with the *same pattern*, the AMD ordering / symbolic factor is reused
/// across instances too.
fn run_ipm(
    prob: &QpProblem,
    cone: &CompositeCone,
    opts: &QpOptions,
    kkt: &KktStructure,
    fact: &mut Factorization,
    warm: Option<&WarmStart>,
    mut hook: Option<&mut dyn DebugHook>,
) -> QpSolution {
    let n = prob.n;
    let m_eq = prob.m_eq();
    let m_ineq = prob.m_ineq();

    let (mut x, mut y, mut z, mut s) = init_iterate(prob, cone, n, m_eq, m_ineq, warm);

    let mut r_d = vec![0.0; n];
    let mut r_p = vec![0.0; m_eq];
    let mut r_g = vec![0.0; m_ineq];
    let mut r_c = vec![0.0; m_ineq];
    let mut rhs_term = vec![0.0; m_ineq];
    // The KKT system carries one auxiliary variable per second-order cone;
    // the rhs is sized to it (auxiliary rows are zero).
    let mut rhs = vec![0.0; kkt.dim];
    let mut dx = vec![0.0; n];
    let mut dy = vec![0.0; m_eq];
    let mut dz = vec![0.0; m_ineq];
    let mut ds = vec![0.0; m_ineq];
    let mut ds_aff = vec![0.0; m_ineq];
    let mut dz_aff = vec![0.0; m_ineq];
    let mut kkt_vals = kkt.values.clone();

    // Gondzio centrality-corrector scratch: one extra direction plus the
    // trial combined step, and the zero linear residual a corrector solve
    // takes. Allocated only when correctors can actually fire — the scheme is
    // orthant-only (`crate::correctors`), so a SOCP/PSD solve pays nothing.
    let correcting = opts.gondzio_max_corr > 0 && m_ineq != 0 && cone.is_orthant();
    let scratch = |k: usize| vec![0.0; if correcting { k } else { 0 }];
    let (mut cdx, mut cdy, mut cdz, mut cds) =
        (scratch(n), scratch(m_eq), scratch(m_ineq), scratch(m_ineq));
    let (mut step_s, mut step_z) = (scratch(m_ineq), scratch(m_ineq));
    let (zeros_n, zeros_meq, zeros_m) = (scratch(n), scratch(m_eq), scratch(m_ineq));
    let mut tally = correctors::Tally::default();
    // gh#988 (review): stall detector, see [`PrimalStall`]. It ends the loop
    // with a non-verdict; it never declares `Optimal`.
    let mut stall = PrimalStall::default();

    let mut iters = 0;
    let mut status = QpStatus::IterationLimit;
    let mut iterates: Vec<QpIterate> = Vec::new();
    let (dir_unit_d, dir_unit_g) = crate::qp::objective_units(prob);

    for it in 0..opts.max_iter {
        iters = it;
        if crate::deadline::expired() {
            status = QpStatus::TimeLimit;
            break;
        }

        // --- residuals (unregularized; this is the convergence test) ---
        // r_d = P x + c + Aᵀ y + Gᵀ z
        r_d.iter_mut().zip(&prob.c).for_each(|(r, c)| *r = *c);
        prob.p_mul_add(&x, &mut r_d);
        prob.at_mul_add(&y, &mut r_d);
        prob.gt_mul_add(&z, &mut r_d);
        // r_p = A x − b
        r_p.iter_mut().zip(&prob.b).for_each(|(r, b)| *r = -*b);
        prob.a_mul_add(&x, &mut r_p);
        // r_g = G x + s − h
        for i in 0..m_ineq {
            r_g[i] = s[i] - prob.h[i];
        }
        prob.g_mul_add(&x, &mut r_g);

        let mu = cone.mu(&s, &z);
        let pinf = inf_norm(&r_p).max(inf_norm(&r_g));
        let dinf = inf_norm(&r_d);
        // gh#984: stationarity and `μ` are in the units of `(P, c)`, so an
        // absolute `tol` on them depends on the caller's choice of units
        // (`P·1e-9` stopped with the weights off by `1.6e-2`). Read against the
        // objective's own unit when it is below 1 -- the same rule the HSDE loop
        // applies (`hsde::solve_conic_hsde`), downward only: the direct driver
        // is already unit-invariant for an LP (equilibration normalizes `c`)
        // and a large unit is the scale-relative arm's.
        let res = (dinf / dir_unit_d).max(pinf).max(mu / dir_unit_g);
        // Per-iteration objective, needed for the trace and for the
        // debugger's `objective()` accessor.
        let obj_it = if opts.collect_iterates || hook.is_some() {
            let mut px = vec![0.0; n];
            prob.p_mul_add(&x, &mut px);
            (0..n).map(|i| 0.5 * x[i] * px[i] + prob.c[i] * x[i]).sum()
        } else {
            0.0
        };

        // Debugger checkpoint: top of iteration — residuals and the
        // accepted iterate from the previous step are in place; the
        // search direction (`dx`/…`) is the previous iteration's (zero on
        // the first), as on the NLP path.
        if hook.is_some() {
            let mut st = ConvexDebugState {
                cp: Checkpoint::IterStart,
                iter: it as i32,
                mu,
                pinf,
                dinf,
                res,
                obj: obj_it,
                alpha: (0.0, 0.0),
                x: &mut x,
                s: &mut s,
                y: &mut y,
                z: &mut z,
                dx: &dx,
                dy: &dy,
                dz: &dz,
                ds: &ds,
                tau: None,
                kappa: None,
                status: None,
            };
            if fire(&mut hook, &mut st) == DebugAction::Stop {
                break;
            }
        }

        // Breakdown: a non-finite iterate carries no information, and every
        // test below is a comparison against it. Stop and say so (gh #222).
        if !all_finite(&[&x, &s, &y, &z]) {
            status = QpStatus::NumericalFailure;
            break;
        }

        // Breakdown: the cones are self-dual, so `⟨s,z⟩ ≥ 0` for any iterate
        // genuinely inside them — a clearly negative μ means the iterate has
        // left the cone (a fraction-to-boundary failure) and every Newton
        // step from here is computed on meaningless data. Fail fast instead
        // of diverging to a non-finite iterate (gh #226). The threshold sits
        // orders of magnitude above the tiny negative values ordinary
        // round-off can produce as μ → 0 near convergence (|μ| ≲ ε·‖s‖‖z‖).
        if mu < -1e-10 * (1.0 + inf_norm(&s) * inf_norm(&z)) {
            status = QpStatus::NumericalFailure;
            break;
        }

        // gh#984 review: on an orthant the largest complementarity product,
        // not just their average `μ`, must be within the objective-unit `tol`
        // before the direct driver stops -- the rule the HSDE loop applies
        // (`comp_ok`, gh#984 item 3). The verdict measure reads `max sᵢzᵢ`, so
        // without it a warm solve stopped at `μ < tol` beside a product above
        // it and was then demoted, handing a converged point to the cold leg.
        let comp_ok = !cone.is_orthant()
            || s.iter()
                .zip(&z)
                .fold(0.0_f64, |m, (&si, &zi)| m.max((si * zi).abs()))
                <= opts.tol * dir_unit_g;
        if (res < opts.tol && comp_ok)
            || (comp_ok
                && scale_relative_stop(
                    prob, &x, &y, &z, &s, &r_p, &r_g, &r_d, mu, dir_unit_d, opts.tol,
                ))
        {
            status = QpStatus::Optimal;
            // Record the converged iterate so the trace *ends* at the
            // optimum, matching the NLP path's N+1 convention (a problem
            // solved in N steps logs N+1 records: the cold start through the
            // converged point). Every other record is pushed at the bottom of
            // the loop with the step that was taken *from* it; the converged
            // iterate takes no step, so its `alpha`s are zero. Without this a
            // solve that converges immediately (e.g. a tiny well-conditioned
            // QP in one step) would leave only the pre-step cold start in the
            // trace, and the trace's final objective would not be the optimum.
            if opts.collect_iterates {
                iterates.push(QpIterate {
                    iter: it,
                    objective: obj_it,
                    primal_infeasibility: pinf,
                    dual_infeasibility: dinf,
                    mu,
                    alpha_primal: 0.0,
                    alpha_dual: 0.0,
                });
            }
            break;
        }

        // Verified infeasibility / unboundedness detection. Checked
        // (not assumed), so a positive result is a proof and a false
        // positive is impossible; this is the HSDE benefit without the
        // homogeneous-embedding rewrite. Cheap (a few matvecs).
        if let Some(infeas) = detect_infeasibility_cone(prob, &x, &y, &z, opts, cone) {
            status = infeas;
            break;
        }
        // A stall short of feasibility ends a *warm* leg without a verdict;
        // the final-verdict block below judges the point on its true KKT
        // error and the warm entry point hands over to its cold HSDE leg. A
        // cold direct solve (`use_hsde = false`, or the HSDE driver's direct
        // fallback) has no such leg behind it and keeps iterating: on an
        // infeasible model the regularized drift of `y` the stall consists of
        // is the Farkas ray growing, and cutting it short traded a
        // `PrimalInfeasible` at iteration 20 for a `NumericalFailure` at 16.
        if warm.is_some()
            && STALL_EXIT.with(|c| c.get())
            && stall.observe(pinf, mu / dir_unit_g, opts.tol)
        {
            status = QpStatus::NumericalFailure;
            break;
        }

        // --- update the cone scaling block(s) and refactor (numeric-only;
        // the symbolic factor / ordering is reused). The one factorization
        // then backs both the predictor and corrector solves. ---
        kkt.update_blocks(cone, &s, &z, opts.reg, &mut kkt_vals);
        // Adaptive μ-scaled regularization on the equality block: bounds the
        // duals of a rank-deficient equality Jacobian so the primal residual
        // converges below `tol` (see `adaptive_eq_reg`). Reduces to the static
        // `opts.reg` at the tolerance, leaving already-converging LPs/QPs
        // unchanged at the optimum.
        let delta_c = adaptive_eq_reg(mu, opts.reg);
        kkt.update_eq_reg(delta_c, &mut kkt_vals);
        // gh#986 review item 13: a per-iteration rescue (raise δ_w, then δ_c,
        // and refactor) was added here for `qp_reg = 0` and is not reachable:
        // measured on the issue's 602-variable MPC with the duplicated row,
        // its 3-variable reduction (`issue_986_duplicate_equality_row.rs`)
        // and two further free-variable variants, at `qp_hsde=no` with and
        // without equilibration, no iteration's refactor ever failed -- the
        // adaptive equality regularization (`adaptive_eq_reg`) keeps every
        // per-iteration matrix factorable, and what failed was only the
        // *seed* factorization, which `build_factorization` floors. Removed
        // rather than kept untested.
        if kkt.refactor(fact, &mut kkt_vals).is_err() {
            status = QpStatus::NumericalFailure;
            break;
        }

        // === Predictor (affine-scaling) step: σ = 0 ===
        // r_c = s∘z (affine target).
        cone.comp_residual(&s, &z, 0.0, &mut r_c);
        cone.rhs_comp_term(&s, &z, &r_c, &mut rhs_term);
        build_rhs(&r_d, &r_p, &r_g, &rhs_term, n, m_eq, m_ineq, &mut rhs);
        if kkt.solve(fact, &kkt_vals, &mut rhs).is_err() {
            status = QpStatus::NumericalFailure;
            break;
        }
        split_step(&rhs, n, m_eq, m_ineq, &mut dx, &mut dy, &mut dz);
        cone.recover_ds(&s, &z, &r_c, &dz, &mut ds_aff);
        dz_aff.copy_from_slice(&dz);

        // Affine step lengths and the predicted duality measure μ_aff. Held at
        // the static τ: μ_aff feeds Mehrotra's σ = (μ_aff/μ)³ heuristic, whose
        // calibration assumes the predictor's own damping.
        let (alpha_p_aff, alpha_d_aff) =
            step_lengths(cone, &s, &ds_aff, &z, &dz_aff, (opts.tau, opts.tau), m_ineq);
        let sigma = if m_ineq == 0 {
            0.0
        } else {
            // μ_aff = ⟨s + αp ds_aff, z + αd dz_aff⟩ / m
            let mut dot = 0.0;
            for i in 0..m_ineq {
                dot += (s[i] + alpha_p_aff * ds_aff[i]) * (z[i] + alpha_d_aff * dz_aff[i]);
            }
            let mu_aff = dot / m_ineq as f64;
            // Mehrotra's heuristic centering parameter σ = (μ_aff/μ)³.
            (mu_aff / mu).powi(3)
        };

        // === Corrector step: centered target + second-order term ===
        // Compute the step direction (`dx`/`dy`/`dz`/`ds`) and the step
        // lengths taken this iteration, but defer *applying* it until after
        // the `AfterSearchDirection` checkpoint. With no cone the predictor
        // is already the full Newton step (`dz`/`ds` empty, full step).
        let (mut step_p, mut step_d) = (1.0_f64, 1.0_f64);
        if m_ineq != 0 {
            let sigma_mu = sigma * mu;
            cone.comp_residual_corrector(&s, &z, &ds_aff, &dz_aff, sigma_mu, &mut r_c);
            cone.rhs_comp_term(&s, &z, &r_c, &mut rhs_term);
            build_rhs(&r_d, &r_p, &r_g, &rhs_term, n, m_eq, m_ineq, &mut rhs);
            if kkt.solve(fact, &kkt_vals, &mut rhs).is_err() {
                status = QpStatus::NumericalFailure;
                break;
            }
            split_step(&rhs, n, m_eq, m_ineq, &mut dx, &mut dy, &mut dz);
            cone.recover_ds(&s, &z, &r_c, &dz, &mut ds);

            // The corrector step is the one that gets the Mehrotra tail
            // `τ → 1` on orthant blocks; non-orthant blocks keep `opts.tau`.
            let (alpha_p, alpha_d) = step_lengths(
                cone,
                &s,
                &ds,
                &z,
                &dz,
                (adaptive_tau(mu, opts), opts.tau),
                m_ineq,
            );
            step_p = alpha_p;
            step_d = alpha_d;

            // Breakdown: an exactly zero step (both lengths — the PSD
            // fraction-to-boundary returns 0 when the block has numerically
            // left the cone, gh #226) leaves the iterate bit-for-bit
            // unchanged, so every later pass recomputes the same direction
            // and the same zero step until the iteration cap. Stop now
            // instead; the final verdict below still salvages a near-optimal
            // iterate, and the PSD entry point falls back to HSDE on this
            // status. A *tiny but nonzero* step is deliberately not treated
            // as a stall: near a breakdown the direction can be huge, so
            // even a ~1e-15 step moves the iterate materially and some such
            // solves do recover.
            if step_p.max(step_d) <= 0.0 {
                status = QpStatus::NumericalFailure;
                break;
            }

            // === Gondzio multiple centrality correctors ===
            // The same scheme the HSDE driver runs (`crate::correctors` holds
            // the shared half), fitted to this driver's *split* primal/dual
            // step. Each pass enlarges each length by δ, projects the
            // complementarity products that trial step would produce into the
            // band `[β_lo·μ, β_hi·μ]`, and solves for the correction through
            // the factor already in hand — zero linear residual, complementarity
            // right-hand side only, so it costs one back-solve and no
            // refactorization.
            //
            // Accepted only when **both** lengths grow by at least γδ. Gondzio's
            // rule is stated per-length and a split step has two of them; taking
            // a corrector that lengthens one while shortening the other trades a
            // known gain for an unknown loss, and this driver's residuals are
            // not symmetric in the two, so the conservative conjunction is what
            // ships.
            // Gated on the Mehrotra step still being short: correcting an
            // already-long step trades the superlinear tail for at most 0.1 of
            // a step. See `correctors::ALPHA_MAX` for the measurement.
            if correcting && mu > 0.0 && correctors::worth_correcting((step_p, step_d)) {
                let band = correctors::Band::around(mu);
                let taus = (adaptive_tau(mu, opts), opts.tau);
                tally.iters += 1;
                for _ in 0..opts.gondzio_max_corr {
                    let trial = (
                        correctors::trial_step(step_p),
                        correctors::trial_step(step_d),
                    );
                    // r_c holds the deviation ṽ − t, so `recover_ds` yields a
                    // correction with z∘cds + s∘cdz = t − ṽ.
                    if !correctors::project_products(band, (&s, &ds), (&z, &dz), trial, &mut r_c) {
                        // Every product already centered: nothing to correct,
                        // and no back-solve spent finding that out.
                        break;
                    }
                    cone.rhs_comp_term(&s, &z, &r_c, &mut rhs_term);
                    build_rhs(
                        &zeros_n, &zeros_meq, &zeros_m, &rhs_term, n, m_eq, m_ineq, &mut rhs,
                    );
                    if kkt.solve(fact, &kkt_vals, &mut rhs).is_err() {
                        // A failed corrector is not a failed iteration: the
                        // Mehrotra direction in hand is still usable, so drop
                        // the correction and step with it.
                        break;
                    }
                    split_step(&rhs, n, m_eq, m_ineq, &mut cdx, &mut cdy, &mut cdz);
                    cone.recover_ds(&s, &z, &r_c, &cdz, &mut cds);
                    for i in 0..m_ineq {
                        step_s[i] = ds[i] + cds[i];
                        step_z[i] = dz[i] + cdz[i];
                    }
                    let (a_p, a_d) = step_lengths(cone, &s, &step_s, &z, &step_z, taus, m_ineq);
                    let keep = correctors::accepts(a_p, step_p) && correctors::accepts(a_d, step_d);
                    tally.record(keep, (a_p - step_p).min(a_d - step_d));
                    if !keep {
                        break;
                    }
                    for i in 0..n {
                        dx[i] += cdx[i];
                    }
                    for i in 0..m_eq {
                        dy[i] += cdy[i];
                    }
                    for i in 0..m_ineq {
                        dz[i] += cdz[i];
                        ds[i] += cds[i];
                    }
                    step_p = a_p;
                    step_d = a_d;
                }
            }
        }

        // Debugger checkpoint: the Newton step and its fraction-to-boundary
        // lengths are known but not yet applied.
        if hook.is_some() {
            let mut st = ConvexDebugState {
                cp: Checkpoint::AfterSearchDirection,
                iter: it as i32,
                mu,
                pinf,
                dinf,
                res,
                obj: obj_it,
                alpha: (step_p, step_d),
                x: &mut x,
                s: &mut s,
                y: &mut y,
                z: &mut z,
                dx: &dx,
                dy: &dy,
                dz: &dz,
                ds: &ds,
                tau: None,
                kappa: None,
                status: None,
            };
            if fire(&mut hook, &mut st) == DebugAction::Stop {
                break;
            }
        }

        // Apply the step (the no-cone full step is `step_p = step_d = 1`).
        for i in 0..n {
            x[i] += step_p * dx[i];
        }
        for i in 0..m_eq {
            y[i] += step_d * dy[i];
        }
        for i in 0..m_ineq {
            s[i] += step_p * ds[i];
            z[i] += step_d * dz[i];
        }
        if crate::deadline::expired() {
            status = QpStatus::TimeLimit;
            break;
        }

        // Debugger checkpoint: the new iterate is in place.
        if hook.is_some() {
            let mut st = ConvexDebugState {
                cp: Checkpoint::AfterStep,
                iter: it as i32,
                mu,
                pinf,
                dinf,
                res,
                obj: obj_it,
                alpha: (step_p, step_d),
                x: &mut x,
                s: &mut s,
                y: &mut y,
                z: &mut z,
                dx: &dx,
                dy: &dy,
                dz: &dz,
                ds: &ds,
                tau: None,
                kappa: None,
                status: None,
            };
            if fire(&mut hook, &mut st) == DebugAction::Stop {
                break;
            }
        }

        if opts.collect_iterates {
            iterates.push(QpIterate {
                iter: it,
                objective: obj_it,
                primal_infeasibility: pinf,
                dual_infeasibility: dinf,
                mu,
                alpha_primal: step_p,
                alpha_dual: step_d,
            });
        }

        // This iteration took its step; count it, so a run that exhausts
        // `max_iter` reports `max_iter` rather than `max_iter - 1` (gh#987).
        // Early exits (convergence, a verdict) break above, before here, and
        // keep `iters = it`: the number of steps taken before the test passed.
        iters = it + 1;
    }

    // `!is_verdict`: the loop breaks with `Optimal` the moment its convergence
    // test passes, and the deadline can cross in the residual/objective work
    // that follows. Stamping `TimeLimit` over that conclusion would throw away
    // an answer this solve *did* reach — see [`mark_timed_out`].
    if crate::deadline::expired() && !is_verdict(status) {
        status = QpStatus::TimeLimit;
    }

    // Final verdict from the true KKT error of the point being returned — the
    // same rule the HSDE driver applies (see `VERDICT` in `hsde.rs`), so the two
    // drivers cannot drift apart on whether a solve that ended without its own
    // verdict actually produced an answer. Strictly an upgrade.
    //
    // `TimeLimit` belongs in this set for the same reason `IterationLimit`
    // does: all three are "stopped without concluding", and a cancelled solve
    // whose last iterate happens to satisfy the KKT conditions to `tol` has an
    // answer sitting right there. Excluding it would report `TimeLimit` on a
    // point this very block is about to certify as optimal.
    if matches!(
        status,
        QpStatus::NumericalFailure | QpStatus::IterationLimit | QpStatus::TimeLimit
    ) {
        let candidate = QpSolution {
            status,
            x: x.clone(),
            y: y.clone(),
            z: z.clone(),
            z_lb: vec![0.0; n],
            z_ub: vec![0.0; n],
            obj: 0.0,
            iters,
            iterates: Vec::new(),
        };
        let in_dual_cone = cone.in_dual_cone(&z, 1e-9);
        let true_res = candidate
            .kkt_residuals_conic(prob, &cone.specs())
            .kkt_error();
        status = match true_res {
            e if in_dual_cone && e < opts.tol => QpStatus::Optimal,
            e if in_dual_cone && e < crate::qp::reduced_accuracy_band(opts.tol) => {
                QpStatus::OptimalInaccurate
            }
            _ => status,
        };
    }

    // Objective ½ xᵀP x + cᵀx.
    let mut px = vec![0.0; n];
    prob.p_mul_add(&x, &mut px);
    let mut obj = 0.0;
    for i in 0..n {
        obj += 0.5 * x[i] * px[i] + prob.c[i] * x[i];
    }

    // Debugger post-mortem at the final iterate (the returned action is
    // ignored — the solve is over).
    if hook.is_some() {
        let status_str = format!("{status:?}");
        let mut st = ConvexDebugState {
            cp: Checkpoint::Terminated,
            iter: iters as i32,
            mu: cone.mu(&s, &z),
            pinf: inf_norm(&r_p).max(inf_norm(&r_g)),
            dinf: inf_norm(&r_d),
            res: 0.0,
            obj,
            alpha: (0.0, 0.0),
            x: &mut x,
            s: &mut s,
            y: &mut y,
            z: &mut z,
            dx: &dx,
            dy: &dy,
            dz: &dz,
            ds: &ds,
            tau: None,
            kappa: None,
            status: Some(&status_str),
        };
        let _ = fire(&mut hook, &mut st);
    }

    let nn = n;
    tally.report("direct", iters);
    // Never hand back a success verdict without a usable solution (gh #222).
    let status = demote_unusable(status, &x, obj);
    QpSolution {
        status,
        x,
        y,
        z,
        z_lb: vec![0.0; nn],
        z_ub: vec![0.0; nn],
        obj,
        iters,
        iterates,
    }
}

/// A reusable convex-QP factorization: build the KKT symbolic factor
/// (AMD ordering) **once** for a fixed problem *structure*, then solve
/// many instances that share that structure, paying the symbolic
/// analysis only on construction. This is the build-once / solve-many
/// handle (cf. the JAX `JaxProblem` from pounce#75) at the convex-QP
/// level.
///
/// "Same structure" means: same `n`, same `A`/`G`/`P` sparsity pattern,
/// and the same *set* of finite variable bounds (so the bound-expanded
/// KKT pattern is identical). Only the numeric data — `c`, `b`, `h`, and
/// the bound *values* — may change between solves. A solve whose problem
/// does not match the captured structure returns
/// [`QpStatus::NumericalFailure`] rather than silently producing a wrong
/// answer; use the one-shot [`solve_qp_ipm`] for heterogeneous problems.
///
/// The captured factor serves the direct driver, which is fast on a
/// well-behaved instance and has none of [`solve_qp_ipm`]'s fallbacks. An
/// optimum whose KKT error is within `tol` and a proof of infeasibility stand.
/// Anything else is solved again by [`solve_qp_ipm`], from scratch, and `iters`
/// counts both solves: no verdict, an `Optimal` above `tol` (how the far-off
/// iterate of an unbounded problem looks), and `DualInfeasible`, whose ray the
/// direct driver does not test as hard as [`solve_qp_ipm`] does (a start far
/// out along an unbounded face of optima passes for one). So a start that does
/// not help costs time only.
///
/// The handle always factors the full bound-expanded system and ignores
/// [`QpOptions::kkt_row_elim`] (gh#1243). Which bound rows the elimination
/// folds depends on the bound *values*: a fixed or sub-tolerance box keeps
/// its rows. So a handle that eliminated would change its factored pattern
/// when a later solve fixed or released a bound, which the contract above
/// allows, and would then refuse that solve. Freezing the set chosen at
/// `build` instead would fold a box that later became fixed, the one case
/// the elimination leaves alone because it loses accuracy there.
pub struct QpFactorization {
    fact: Factorization,
    opts: QpOptions,
    /// The (orthant) inequality cone of the expanded problem; reused for
    /// the KKT pattern check and the per-solve scaling.
    cone: CompositeCone,
    /// Captured structure fingerprint for the per-solve compatibility
    /// check (same `n` and same expanded KKT pattern).
    n: usize,
    airn: Vec<Index>,
    ajcn: Vec<Index>,
    /// For the full solve behind an answer that does not hold.
    make_backend: Box<dyn FnMut() -> Box<dyn SparseSymLinearSolverInterface>>,
}

impl QpFactorization {
    /// Build the reusable factor from a representative `base` problem.
    /// Returns `None` if the initial factorization fails (e.g. a
    /// structurally singular KKT system).
    pub fn build<F>(base: &QpProblem, opts: &QpOptions, mut make_backend: F) -> Option<Self>
    where
        F: FnMut() -> Box<dyn SparseSymLinearSolverInterface> + 'static,
    {
        let expanded = if base.has_bounds() {
            expand_bounds(base).0
        } else {
            base.clone()
        };
        let cone = CompositeCone::single_nonneg(expanded.m_ineq());
        // The full system, whatever the caller asked for: see the type docs.
        let full = QpOptions {
            kkt_row_elim: false,
            ..*opts
        };
        let (kkt, fact) = build_factorization(&expanded, &cone, &full, &mut make_backend).ok()?;
        Some(QpFactorization {
            airn: kkt.airn,
            ajcn: kkt.ajcn,
            n: base.n,
            fact,
            cone,
            opts: *opts,
            make_backend: Box::new(make_backend),
        })
    }

    /// Solve `prob`, reusing the captured symbolic factor. `prob` must
    /// share the captured structure (see the type docs); otherwise a
    /// `NumericalFailure` solution is returned.
    pub fn solve(&mut self, prob: &QpProblem) -> QpSolution {
        self.solve_from(prob, None)
    }

    /// Solve `prob` reusing the captured symbolic factor **and** warm
    /// starting from `warm` (a nearby problem's solution). Combines the
    /// two reuse axes: the symbolic factorization is paid once at `build`,
    /// and the interior-point iteration is seeded from the warm point (see
    /// [`QpWarmStart`]). Same structure requirement as [`Self::solve`].
    pub fn solve_warm(&mut self, prob: &QpProblem, warm: &QpWarmStart) -> QpSolution {
        self.solve_from(prob, Some(warm))
    }

    fn solve_from(&mut self, prob: &QpProblem, warm: Option<&QpWarmStart>) -> QpSolution {
        let limit = self.opts.time_limit;
        crate::deadline::with_deadline(limit, || {
            let sol = match self.solve_on_factor(prob, warm) {
                Some(sol) => self.stand_behind(prob, sol),
                None => pattern_mismatch(prob),
            };
            if crate::deadline::expired() {
                mark_timed_out(sol)
            } else {
                sol
            }
        })
    }

    /// `sol` if it is a verdict the direct driver can be trusted with (see the
    /// type docs), else what [`solve_qp_ipm`] finds.
    fn stand_behind(&mut self, prob: &QpProblem, sol: QpSolution) -> QpSolution {
        // Judged whichever driver the caller prefers: the direct one is what
        // ran, and nothing was equilibrated.
        let judge = QpOptions {
            use_hsde: true,
            ..self.opts
        };
        let sol = demote_optimum_above_tol(prob, finite_or_failed(prob, sol), &judge);
        let stands = match sol.status {
            QpStatus::Optimal => !optimum_runs_off(prob, &sol, self.opts.tol),
            QpStatus::PrimalInfeasible => true,
            _ => false,
        };
        if stands || crate::deadline::expired() {
            return sol;
        }
        let full = solve_qp_ipm(prob, &self.opts, &mut *self.make_backend);
        merge_warm_cold(sol, full)
    }

    /// Solve in the problem's natural units, which leave its sparsity pattern
    /// alone. `None` when that pattern is not the captured one.
    fn solve_on_factor(
        &mut self,
        prob: &QpProblem,
        warm: Option<&QpWarmStart>,
    ) -> Option<QpSolution> {
        // The full system, whatever the caller asked for: see the type docs.
        let opts = QpOptions {
            kkt_row_elim: false,
            ..self.opts
        };
        let mut ran = false;
        let sol = in_natural_units(prob, &[], &opts, |prob, opts, units| {
            let warm = warm.map(|w| units.map_or_else(|| w.clone(), |u| u.scale_warm_start(w)));
            let warm = warm.map(|w| {
                let z = if prob.has_bounds() {
                    // `merge_bound_duals` needs the bound-row provenance.
                    merge_bound_duals(prob, &expand_bounds(prob).1, &w)
                } else {
                    w.z
                };
                WarmStart { x: w.x, y: w.y, z }
            });
            let sol = self.solve_inner(prob, opts, warm.as_ref());
            ran |= sol.is_some();
            sol.unwrap_or_else(|| pattern_mismatch(prob))
        });
        // Rows that hold nothing but rounding are cleared on the way in, so a
        // problem can have the captured pattern and not reach the factor.
        (ran || self.captured(prob)).then_some(sol)
    }

    /// The KKT structure of a bound-expanded problem, if its pattern is the
    /// captured one exactly (same nnz, same row/col indices).
    fn matching_kkt(&self, expanded: &QpProblem) -> Option<KktStructure> {
        // The pattern is built around the captured cone, one entry per row.
        if expanded.n != self.n || expanded.m_ineq() != self.cone.dim() {
            return None;
        }
        let kkt = KktStructure::build(expanded, &self.cone, self.opts.reg, false);
        (kkt.fact_dim as Index == self.fact.dim() && kkt.airn == self.airn && kkt.ajcn == self.ajcn)
            .then_some(kkt)
    }

    fn captured(&self, prob: &QpProblem) -> bool {
        let expanded = prob.has_bounds().then(|| expand_bounds(prob).0);
        self.matching_kkt(expanded.as_ref().unwrap_or(prob))
            .is_some()
    }

    fn solve_inner(
        &mut self,
        prob: &QpProblem,
        opts: &QpOptions,
        warm: Option<&WarmStart>,
    ) -> Option<QpSolution> {
        let (expanded, bound_rows) = if prob.has_bounds() {
            expand_bounds(prob)
        } else {
            (prob.clone(), Vec::new())
        };
        let kkt = self.matching_kkt(&expanded)?;
        // Reuse the live factorization (it carries the symbolic analysis;
        // `run_ipm` refactors numerically per iteration). The same factor
        // object is reused across solves, so the AMD ordering / symbolic
        // factor is paid once at `build`.
        let sol = run_ipm(
            &expanded,
            &self.cone,
            opts,
            &kkt,
            &mut self.fact,
            warm,
            None,
        );
        // The twin keeps `P`'s entries at zero, so it has the captured pattern
        // and runs on the same factor.
        let (mut sol, spent) = settle_feasibility(&expanded, sol, |twin| {
            let mut twin = twin.clone();
            twin.p_lower = expanded.p_lower.clone();
            twin.p_lower.iter_mut().for_each(|t| t.val = 0.0);
            let kkt = KktStructure::build(&twin, &self.cone, opts.reg, opts.kkt_row_elim);
            debug_assert!(kkt.airn == self.airn && kkt.ajcn == self.ajcn);
            run_ipm(&twin, &self.cone, opts, &kkt, &mut self.fact, None, None)
        });
        sol.iters += spent;
        Some(split_bound_duals(prob, &bound_rows, sol))
    }
}

/// What [`QpFactorization`] returns for a problem of another structure.
fn pattern_mismatch(prob: &QpProblem) -> QpSolution {
    let (y, z) = (vec![0.0; prob.m_eq()], vec![0.0; prob.m_ineq()]);
    failed_solution(prob, vec![0.0; prob.n], y, z, 0)
}

/// Whether the cone specs partition exactly `m_ineq` inequality rows — the
/// invariant the conic drivers assume (each `s = h − Gx` block sits in one
/// cone, with an exp/power cone occupying exactly 3 rows). A mismatch is a
/// caller error that would otherwise index past the slack vector.
fn cone_dims_cover(cones: &[ConeSpec], m_ineq: usize) -> bool {
    cones.iter().map(|c| c.dim()).sum::<usize>() == m_ineq
}

/// Build a `NumericalFailure` solution from the current iterate (used
/// when the *initial* factorization fails before the loop starts).
///
/// All failure call sites pass the trivial point `x = 0, y = 0, z = 0`.
/// The inequality dual `z` is **0**, not the cold-start identity `e`: a
/// failure carries no usable iterate, and `z = 0` (the cone apex) is the
/// one value valid in *every* dual cone — the orthant, but also SOC / PSD /
/// exponential / power, where the all-ones vector used previously is not
/// even a member (e.g. `(1,…,1)` violates an SOC of dimension ≥ 3). This
/// keeps the reported dual cone-feasible and consistent across all drivers
/// (cf. `hsde::failed`, `hsde_nonsym::failed`).
/// Last gate before a solution leaves the crate: a non-finite entry anywhere
/// in it is replaced by an honest zero-filled `NumericalFailure` (or a
/// zero-filled `TimeLimit` when the deadline is the authoritative verdict).
///
/// A `NaN` in the returned iterate is never information. It cannot be checked
/// against a bound, printed into a `.sol`, or fed to a warm start, and every
/// arithmetic it touches downstream returns `NaN` in turn — so it converts one
/// solver's failure into the caller's, several steps removed from the cause.
/// The status was already `NumericalFailure` in the case this was written for
/// (a `Gx ≤ h` system infeasible by about `1e-8`, where the iteration neither
/// converged nor certified), and `obj = NaN` still reached the CLI's own
/// summary line.
///
/// Deliberately a *guard*, not a repair: it does not attempt to salvage a
/// point, and it fires only on data no consumer could have used. A solve that
/// returns finite numbers passes through untouched, including one that failed.
///
/// Applied at the entry points a caller reaches — [`solve_qp_ipm`],
/// [`solve_qp_ipm_warm`], [`solve_socp_ipm`], and the active-set driver — and
/// deliberately **not** on the `*_debug` ones, where the raw iterate is the
/// thing being inspected and replacing it would hide what the hook was
/// attached to see.
pub(crate) fn finite_or_failed(prob: &QpProblem, sol: QpSolution) -> QpSolution {
    let finite = |v: &[f64]| v.iter().all(|x| x.is_finite());
    if finite(&sol.x)
        && finite(&sol.y)
        && finite(&sol.z)
        && finite(&sol.z_lb)
        && finite(&sol.z_ub)
        && sol.obj.is_finite()
    {
        return sol;
    }
    let iters = sol.iters;
    if sol.status == QpStatus::TimeLimit {
        let mut timed_out = timed_out_solution(prob);
        timed_out.iters = iters;
        return timed_out;
    }
    failed_solution(
        prob,
        vec![0.0; prob.n],
        vec![0.0; prob.m_eq()],
        vec![0.0; prob.m_ineq()],
        iters,
    )
}

fn failed_solution(
    prob: &QpProblem,
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
    iters: usize,
) -> QpSolution {
    let mut px = vec![0.0; prob.n];
    prob.p_mul_add(&x, &mut px);
    let mut obj = 0.0;
    for i in 0..prob.n {
        obj += 0.5 * x[i] * px[i] + prob.c[i] * x[i];
    }
    QpSolution {
        status: QpStatus::NumericalFailure,
        x,
        y,
        z,
        z_lb: vec![0.0; prob.n],
        z_ub: vec![0.0; prob.n],
        obj,
        iters,
        iterates: Vec::new(),
    }
}

pub(crate) fn timed_out_solution(prob: &QpProblem) -> QpSolution {
    QpSolution {
        status: QpStatus::TimeLimit,
        x: vec![0.0; prob.n],
        y: vec![0.0; prob.m_eq()],
        z: vec![0.0; prob.m_ineq()],
        z_lb: vec![0.0; prob.n],
        z_ub: vec![0.0; prob.n],
        obj: 0.0,
        iters: 0,
        iterates: Vec::new(),
    }
}

/// Label a *finished* solve as cancelled — but never at the cost of a verdict.
///
/// Every caller runs this after an inner solve has already returned, so `sol`
/// may well carry a real answer: the deadline crossing that brought us here can
/// land in the instant *between* convergence and the check. Overwriting an
/// `Optimal` (or a verified infeasible/unbounded certificate) with `TimeLimit`
/// there does not report a timeout, it discards a correct result — the user
/// whose problem solves in 1.001 s under `time_limit = 1` loses the optimum they
/// in fact computed, and every consumer downstream (the CLI's status mapping,
/// the SQP fallback) reads a non-answer.
///
/// So only a *non-verdict* status is relabelled. `IterationLimit` and
/// `NumericalFailure` describe a solve that stopped without concluding
/// anything, and for those "the clock ran out" is the more useful account of
/// why; `Optimal`, `OptimalInaccurate`, and the two certificates are
/// conclusions, and they stand.
pub(crate) fn mark_timed_out(mut sol: QpSolution) -> QpSolution {
    if !is_verdict(sol.status) {
        sol.status = QpStatus::TimeLimit;
    }
    sol
}

/// True when the status is a *conclusion about the problem* rather than a
/// record of the solver giving up — i.e. something a deadline crossing must not
/// erase. See [`mark_timed_out`].
pub(crate) fn is_verdict(status: QpStatus) -> bool {
    matches!(
        status,
        QpStatus::Optimal
            | QpStatus::OptimalInaccurate
            | QpStatus::PrimalInfeasible
            | QpStatus::DualInfeasible
    )
}

/// Build a `PrimalInfeasible` solution reported by a **setup-time** screen —
/// the cone-domain screen (gh #283) and the impossible-bound screen (gh #295,
/// a *present* `+∞` lower / `−∞` upper bound). Carries the trivial iterate; the
/// status is the certified result. `z = 0` (the cone apex) is dual-cone-feasible
/// in every cone.
fn trivial_primal_infeasible_solution(prob: &QpProblem) -> QpSolution {
    QpSolution {
        status: QpStatus::PrimalInfeasible,
        x: vec![0.0; prob.n],
        y: vec![0.0; prob.m_eq()],
        z: vec![0.0; prob.m_ineq()],
        z_lb: vec![0.0; prob.n],
        z_ub: vec![0.0; prob.n],
        obj: 0.0,
        iters: 0,
        iterates: Vec::new(),
    }
}

/// gh#1138: a constraint row with no dependence on `x` whose constant the cone
/// forbids, reported with its exact Farkas certificate before any iteration.
///
/// The IPM cannot certify these. The certificate's multiplier sits on a row
/// with no column coupling, so it enters the value `bᵀy + hᵀz` but never the
/// column magnitudes `|A|ᵀ|y| + |G|ᵀ|z|` that [`farkas_margin`] measures the
/// residual against. Every iterate's radius then reads about 1 against
/// [`FARKAS_MARGIN_MIN`], and the solve runs on until it breaks down: an SOC
/// with constant head `-1` (`‖x‖ ≤ -1`) ended `NumericalFailure` after 155
/// iterations for any nonzero `c`, as did an orthant row `0 ≤ -1`, through
/// `solve_socp` and `solve_qp` alike. Loosening the margin is not the fix: a
/// constant tail row of a feasible SOC can carry a negative `hᵢzᵢ`, so the
/// margin would then pass spurious rays. (A *near*-constant row, such as a
/// head `1e-14·x₁ − 1`, is not affected: measured, the iteration certifies it
/// in 3 to 6 iterations.)
///
/// Each case below is an exact proof: `Aᵀy + Gᵀz` is identically zero, and
/// the multiplier has unit `∞`-norm, the norm the HSDE's detector scales its
/// value margin by:
/// - an equality row with no `A` entry and `bᵢ ≠ 0`: `y = −sign(bᵢ) eᵢ`;
/// - an orthant row with no `G` entry and `hᵢ < 0`: `z = eᵢ`;
/// - an SOC whose head row has no `G` entry, with `C` the tail rows that have
///   none either: `‖h_C‖ > h₀` gives `z = (1, −h_C/‖h_C‖)` on `C`, zero on the
///   other tail rows, on the boundary of `K* = K`, and `hᵀz = h₀ − ‖h_C‖`.
///   With `C` empty that is `h₀ < 0` and `z = e₀`, since `s₀ = h₀` must be
///   `≥ ‖s₁‖ ≥ 0`; with every row constant it is `(h₀, h₁) ∉ K`;
/// - a PSD, exponential or power block:
///   [`crate::constant_block::separating_ray`].
///
/// "≠ 0" and "<" are taken to presolve's empty-row tolerance,
/// [`crate::presolve::EMPTY_ROW_TOL`] `× (1 + scale)`, with `scale` the size
/// of the constants involved, so a row presolve calls inconsistent is called
/// inconsistent here too. The certificate is exact at any magnitude; the
/// tolerance only keeps a constant at rounding level from being read as a
/// conflict. A block whose constants are not finite is left to the iteration
/// (and to its finiteness guard). `cones = None` reads every inequality row as
/// orthant, the QP entry points' layout. Returns `None` when no row is decisive.
fn constant_row_certificate(prob: &QpProblem, cones: Option<&[ConeSpec]>) -> Option<QpSolution> {
    use crate::presolve::EMPTY_ROW_TOL;
    let exceeds = |violation: f64, scale: f64| violation > EMPTY_ROW_TOL * (1.0 + scale);
    let (m_eq, m_ineq) = (prob.m_eq(), prob.m_ineq());
    let mut a_used = vec![false; m_eq];
    for t in prob.a.iter().filter(|t| t.val != 0.0) {
        a_used[t.row] = true;
    }
    let mut g_used = vec![false; m_ineq];
    for t in prob.g.iter().filter(|t| t.val != 0.0) {
        g_used[t.row] = true;
    }
    let infeasible = |y: Vec<f64>, z: Vec<f64>| QpSolution {
        y,
        z,
        ..trivial_primal_infeasible_solution(prob)
    };
    let decisive_eq = (0..m_eq).find(|&i| {
        let b = prob.b[i];
        !a_used[i] && b.is_finite() && exceeds(b.abs(), b.abs())
    });
    if let Some(i) = decisive_eq {
        let mut y = vec![0.0; m_eq];
        y[i] = -prob.b[i].signum();
        return Some(infeasible(y, vec![0.0; m_ineq]));
    }
    let orthant = [ConeSpec::Nonneg(m_ineq)];
    let mut r = 0;
    for spec in cones.unwrap_or(&orthant) {
        let d = spec.dim();
        match *spec {
            ConeSpec::Nonneg(_) => {
                let hit = (r..r + d).find(|&i| {
                    let h = prob.h[i];
                    !g_used[i] && h.is_finite() && exceeds(-h, h.abs())
                });
                if let Some(i) = hit {
                    let mut z = vec![0.0; m_ineq];
                    z[i] = 1.0;
                    return Some(infeasible(vec![0.0; m_eq], z));
                }
            }
            ConeSpec::SecondOrder(_) if d >= 1 && !g_used[r] => {
                let block = &prob.h[r..r + d];
                if block.iter().all(|v| v.is_finite()) {
                    let h0 = block[0];
                    let tail = (r + 1..r + d).filter(|&i| !g_used[i]);
                    // ‖h_C‖, scaled so that no square overflows.
                    let big = tail.clone().map(|i| prob.h[i].abs()).fold(0.0, f64::max);
                    let t = if big > 0.0 {
                        big * tail
                            .clone()
                            .map(|i| (prob.h[i] / big).powi(2))
                            .sum::<f64>()
                            .sqrt()
                    } else {
                        0.0
                    };
                    if t.is_finite() && exceeds(t - h0, t + h0.abs()) {
                        let mut z = vec![0.0; m_ineq];
                        z[r] = 1.0;
                        if t > 0.0 {
                            for i in tail {
                                z[i] = -prob.h[i] / t;
                            }
                        }
                        return Some(infeasible(vec![0.0; m_eq], z));
                    }
                }
            }
            ConeSpec::Psd(_) | ConeSpec::Exponential | ConeSpec::Power(_) => {
                let block = r..r + d;
                if let Some(ray) = crate::constant_block::separating_ray(
                    spec,
                    &prob.h[block.clone()],
                    &g_used[block.clone()],
                ) {
                    let mut z = vec![0.0; m_ineq];
                    z[block].copy_from_slice(&ray);
                    return Some(infeasible(vec![0.0; m_eq], z));
                }
            }
            _ => {}
        }
        r += d;
    }
    None
}

/// Build the Newton RHS `[−r_d; −r_p; −r_g + r_c ⊘ z]` for a given
/// complementarity residual `r_c` (predictor or corrector).
#[allow(clippy::too_many_arguments)]
/// Assemble the reduced KKT right-hand side `[-r_d; -r_p; -r_g + comp_term]`.
/// `comp_term` is the cone's contribution at the `(z)` rows (the orthant's
/// is `r_c ⊘ z`), computed by the caller via [`Cone::rhs_comp_term`] so the
/// block is cone-specific rather than baked in here.
pub(crate) fn build_rhs(
    r_d: &[f64],
    r_p: &[f64],
    r_g: &[f64],
    comp_term: &[f64],
    n: usize,
    m_eq: usize,
    m_ineq: usize,
    rhs: &mut [f64],
) {
    for i in 0..n {
        rhs[i] = -r_d[i];
    }
    for i in 0..m_eq {
        rhs[n + i] = -r_p[i];
    }
    for i in 0..m_ineq {
        rhs[n + m_eq + i] = -r_g[i] + comp_term[i];
    }
    // Auxiliary-variable rows (per second-order cone, appended after the
    // base rows) have zero right-hand side; re-zero them since `solve_one`
    // overwrote the buffer with the previous step.
    for v in rhs.iter_mut().skip(n + m_eq + m_ineq) {
        *v = 0.0;
    }
}

/// Copy the solved RHS into the (dx, dy, dz) step components.
pub(crate) fn split_step(
    rhs: &[f64],
    n: usize,
    m_eq: usize,
    m_ineq: usize,
    dx: &mut [f64],
    dy: &mut [f64],
    dz: &mut [f64],
) {
    dx.copy_from_slice(&rhs[0..n]);
    dy.copy_from_slice(&rhs[n..n + m_eq]);
    dz.copy_from_slice(&rhs[n + m_eq..n + m_eq + m_ineq]);
}

/// Separate fraction-to-boundary step lengths for the primal slack `s`
/// (via `ds`) and dual `z` (via `dz`). Returns `(alpha_primal,
/// alpha_dual)`; both are 1 when there is no cone.
///
/// `taus` is `(orthant, other)`: the first damps the nonnegative-orthant
/// blocks, the second every remaining cone kind. Passing the same value for
/// both is the plain [`Cone::max_step`]; only the corrector splits them — see
/// [`QpOptions::tau_max`].
fn step_lengths(
    cone: &CompositeCone,
    s: &[f64],
    ds: &[f64],
    z: &[f64],
    dz: &[f64],
    taus: (f64, f64),
    m_ineq: usize,
) -> (f64, f64) {
    if m_ineq == 0 {
        return (1.0, 1.0);
    }
    let (tau_orthant, tau_other) = taus;
    (
        cone.max_step_split(s, ds, tau_orthant, tau_other),
        cone.max_step_split(z, dz, tau_orthant, tau_other),
    )
}

/// Bench-only re-export of the KKT assembly so the `scaling` example can
/// time it in isolation. Not part of the public solving API.
#[doc(hidden)]
pub fn assemble_kkt_for_bench(
    prob: &QpProblem,
    scaling: &[f64],
    reg: f64,
    _dim: usize,
) -> (Vec<Index>, Vec<Index>, Vec<Number>) {
    let cone = CompositeCone::single_nonneg(prob.m_ineq());
    // The full augmented system, as the bench has always timed it.
    let kkt = KktStructure::build(prob, &cone, reg, false);
    let mut vals = kkt.values.clone();
    // Orthant block s/z = scaling at z = 1.
    let ones = vec![1.0; prob.m_ineq()];
    kkt.update_blocks(&cone, scaling, &ones, reg, &mut vals);
    (kkt.airn, kkt.ajcn, vals)
}

/// Fixed-pattern KKT structure for the QP augmented system.
///
/// The KKT *sparsity pattern* is identical across all IPM iterations —
/// only the `(z, z)` diagonal (the cone scaling block) changes from step
/// to step. This struct captures the pattern (`airn`/`ajcn`, 1-based
/// lower triangle) and the constant part of the values once, plus the
/// positions of the scaling-dependent diagonal entries, so each
/// iteration recomputes only `O(m_ineq)` values and the solver can
/// `refactor` (numeric-only, reusing the symbolic factor / fill-reducing
/// ordering) instead of rebuilding the factorization from scratch. This
/// is the constant-pattern symbolic reuse called for in
/// `dev-notes/performance-engineering.md`; without it the per-iteration
/// cost is dominated by repeated symbolic analysis on large sparse QPs.
/// Value-array positions of one cone's `(z, z)` scaling block, aligned with
/// the cone's [`CompositeCone::blocks`] order.
enum ZBlockPos {
    /// One value position per row (orthant diagonal).
    Diagonal(Vec<usize>),
    /// A second-order cone in **diagonal + rank-1** form, represented with
    /// one auxiliary variable `ξ`: the `(z,z)` diagonal entries, the
    /// coupling column `(z_i, ξ) = u_i`, and the `(ξ,ξ) = +1` entry. Its
    /// Schur complement reproduces the dense block `diag(d) + uuᵀ`, keeping
    /// the factorization sparse (ECOS/Clarabel sparse-SOC trick).
    DiagRank1 {
        diag_pos: Vec<usize>,
        u_pos: Vec<usize>,
        aux_pos: usize,
    },
    /// A fully dense symmetric block (the PSD cone's `W ⊗ₛ W`): the
    /// value-array positions of its lower triangle, row-major
    /// `[(0,0),(1,0),(1,1),…]`, aligned with [`ConeBlock::DenseLower`].
    Dense { pos: Vec<usize> },
}

/// How a cone block enters the `(z,z)` position of the KKT system.
#[derive(Clone, Copy, PartialEq)]
enum BlockShape {
    /// Orthant: one diagonal entry per row.
    Diagonal,
    /// Second-order cone: diagonal + rank-1 via an auxiliary variable.
    DiagRank1,
    /// PSD cone: a fully dense symmetric lower-triangle block.
    Dense,
}

pub(crate) struct KktStructure {
    pub(crate) airn: Vec<Index>,
    pub(crate) ajcn: Vec<Index>,
    /// Constant values (everything except the scaling block; the `(z, z)`
    /// diagonal entries hold their `-reg` term here).
    ///
    /// The first `airn.len()` entries are the factored pattern's. When rows
    /// are eliminated ([`RowElim`]) one more entry per eliminated row
    /// follows, holding that row's `(z, z)` diagonal value: the drivers write
    /// it through [`Self::update_blocks`] exactly as if it were still in the
    /// matrix, and [`Self::refactor`] folds it onto the `(x, x)` diagonal.
    pub(crate) values: Vec<Number>,
    /// Dimension of the **driver's** KKT layout `[x | y | z | aux]`: every
    /// right-hand side and solution vector has this length, whether or not
    /// rows are eliminated from the factored matrix.
    pub(crate) dim: usize,
    /// Dimension of the matrix actually factored: `dim` minus the
    /// eliminated rows. Equal to `dim` when nothing is eliminated.
    pub(crate) fact_dim: usize,
    n: usize,
    m_eq: usize,
    m_ineq: usize,
    /// Orthant rows eliminated from the factored matrix by an exact Schur
    /// complement onto the `(x, x)` diagonal (gh#1243). Empty when the
    /// build was asked not to eliminate, or no row qualified.
    elim: RowElim,
    /// Per-cone `(z, z)` block positions, in `cone.blocks()` order.
    z_blocks: Vec<ZBlockPos>,
    /// Value-array positions of the `(y, y)` equality-multiplier diagonal,
    /// one per equality row. Seeded with `-reg` in [`Self::build`] and
    /// overwritten each iteration with the adaptive, μ-scaled `-δ_c` by
    /// [`Self::update_eq_reg`] — the Jacobian regularization that lets a
    /// rank-deficient equality system (redundant rows, non-unique duals)
    /// converge below `tol` instead of flooring the primal residual at
    /// `δ·‖dy‖`. Empty when there are no equality rows.
    y_diag_pos: Vec<usize>,
    /// Value-array positions of the `(x, x)` diagonal, one per column, and
    /// the `P` diagonal that sits under the regularization. Seeded with
    /// `P + reg` in [`Self::build`] and overwritten each iteration with
    /// `P + δ_w` by [`Self::update_primal_reg`].
    ///
    /// For an LP `P = 0`, so this block *is* the regularization: at the
    /// 1e-10 static default the x-pivots sit at the roundoff floor and LDLᵀ
    /// loses their signs, which reads out as a wrong-inertia deficit that no
    /// amount of `δ_c` / `(z, z)` escalation can repair — those bumps are on
    /// the wrong blocks. Ipopt's Algorithm IC escalates exactly this δ_w for
    /// wrong inertia; `δ_c` answers a rank-deficient equality Jacobian.
    x_diag_pos: Vec<usize>,
    x_diag_base: Vec<f64>,
}

impl KktStructure {
    /// Build the pattern and constant values once for `prob`'s inequality
    /// cone `cone`. Each cone block contributes either a diagonal entry per
    /// row (orthant) or a dense lower-triangle block (SOC) at its `(z, z)`
    /// position; all seeded with `-reg` on the diagonal. The pattern is
    /// constant across iterations — only the scaling values change — so the
    /// solver `refactor`s rather than re-analyzing.
    ///
    /// With `eliminate`, every single-column row of a nonnegative-orthant
    /// block — each expanded variable bound among them — is taken out of the
    /// factored matrix and carried as a diagonal term instead; see
    /// [`RowElim`] for the algebra. The drivers see no difference in layout:
    /// they still write that row's scaling, and still pass and receive
    /// full-length vectors, through [`Self::refactor`], [`Self::solve`] and
    /// [`Self::matvec`].
    pub(crate) fn build(prob: &QpProblem, cone: &CompositeCone, reg: f64, eliminate: bool) -> Self {
        let n = prob.n;
        let m_eq = prob.m_eq();
        let m_ineq = prob.m_ineq();
        let elim = if eliminate {
            RowElim::detect(prob, cone)
        } else {
            RowElim::default()
        };
        // `zmap[i]`: row `i`'s index inside the factored `(z, z)` block, or
        // `usize::MAX` for an eliminated row. The identity when nothing is
        // eliminated, which keeps the pattern — and so every value — exactly
        // what it was before elimination existed.
        let mut zmap = vec![usize::MAX; m_ineq];
        let mut m_kept = 0usize;
        {
            let mut k = 0usize;
            for (i, slot) in zmap.iter_mut().enumerate() {
                if k < elim.zrow.len() && elim.zrow[k] == i {
                    k += 1;
                } else {
                    *slot = m_kept;
                    m_kept += 1;
                }
            }
        }
        let zr = |i: usize| n + m_eq + zmap[i];
        let mut entries: BTreeMap<(usize, usize), f64> = BTreeMap::new();
        let mut add = |r: usize, c: usize, v: f64| {
            let (r, c) = if r >= c { (r, c) } else { (c, r) };
            *entries.entry((r, c)).or_insert(0.0) += v;
        };

        // (x,x): P + δ_w I. The P diagonal is captured before the
        // regularization is folded in so `update_primal_reg` can rewrite δ_w
        // each iteration without losing P.
        let mut x_diag_base = vec![0.0f64; n];
        for t in &prob.p_lower {
            add(t.row, t.col, t.val);
            if t.row == t.col {
                x_diag_base[t.row] += t.val;
            }
        }
        for i in 0..n {
            add(i, i, reg);
        }
        // (y,x): A; (y,y): −δI.
        for t in &prob.a {
            add(n + t.row, t.col, t.val);
        }
        for i in 0..m_eq {
            add(n + i, n + i, -reg);
        }
        // (z,x): G. An eliminated row's entry is carried by `elim` instead.
        for t in &prob.g {
            if zmap[t.row] != usize::MAX {
                add(zr(t.row), t.col, t.val);
            }
        }
        // (z,z): per cone block, seeded with −δI. SOC blocks get an
        // auxiliary variable (appended after the base rows) carrying the
        // rank-1 term. The scaling values are written by `update_blocks`.
        let base_dim = n + m_eq + m_kept;
        let shapes = block_shapes(cone);
        let mut aux = base_dim; // next auxiliary-variable index
        for ((off, k), shape) in cone.blocks().iter().zip(&shapes) {
            let d = k.dim();
            for i in 0..d {
                // Diagonal (filled per iter); an eliminated row's lives in
                // its trailing value slot, seeded below.
                if zmap[off + i] != usize::MAX {
                    add(zr(off + i), zr(off + i), -reg);
                }
            }
            match shape {
                BlockShape::Diagonal => {}
                BlockShape::DiagRank1 => {
                    // Aux: coupling (z_i, ξ) = u_i and (ξ, ξ) = +1.
                    for i in 0..d {
                        add(aux, zr(off + i), 0.0);
                    }
                    add(aux, aux, 1.0);
                    aux += 1;
                }
                BlockShape::Dense => {
                    // Reserve the strict lower triangle of the (z,z) block;
                    // the diagonal was already added above.
                    for i in 0..d {
                        for j in 0..i {
                            add(zr(off + i), zr(off + j), 0.0);
                        }
                    }
                }
            }
        }
        let fact_dim = aux;
        let n_aux = aux - base_dim;
        let dim = n + m_eq + m_ineq + n_aux;

        let nnz = entries.len();
        let mut airn = Vec::with_capacity(nnz);
        let mut ajcn = Vec::with_capacity(nnz);
        let mut values = Vec::with_capacity(nnz + elim.zrow.len());
        let mut coord_to_pos: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        for (pos, ((r, c), v)) in entries.into_iter().enumerate() {
            airn.push((r + 1) as Index);
            ajcn.push((c + 1) as Index);
            values.push(v);
            coord_to_pos.insert((r, c), pos);
        }
        // One trailing slot per eliminated row: its `(z, z)` diagonal, seeded
        // `0.0 + (−reg)` exactly as the in-matrix entry was.
        values.extend(elim.zrow.iter().map(|_| 0.0 + -reg));
        // Trailing-slot index of each eliminated row, by row.
        let elim_slot =
            |row: usize| -> Option<usize> { elim.zrow.binary_search(&row).ok().map(|k| nnz + k) };

        // Record each cone block's positions in `blocks()` order.
        let mut z_blocks = Vec::with_capacity(cone.blocks().len());
        let mut aux = base_dim;
        for ((off, k), shape) in cone.blocks().iter().zip(&shapes) {
            let d = k.dim();
            match shape {
                BlockShape::Diagonal => {
                    let diag_pos = (0..d)
                        .map(|i| match elim_slot(off + i) {
                            Some(p) => p,
                            None => coord_to_pos[&(zr(off + i), zr(off + i))],
                        })
                        .collect();
                    z_blocks.push(ZBlockPos::Diagonal(diag_pos));
                }
                BlockShape::DiagRank1 => {
                    let diag_pos = (0..d)
                        .map(|i| coord_to_pos[&(zr(off + i), zr(off + i))])
                        .collect();
                    let u_pos = (0..d).map(|i| coord_to_pos[&(aux, zr(off + i))]).collect();
                    let aux_pos = coord_to_pos[&(aux, aux)];
                    z_blocks.push(ZBlockPos::DiagRank1 {
                        diag_pos,
                        u_pos,
                        aux_pos,
                    });
                    aux += 1;
                }
                BlockShape::Dense => {
                    // Lower triangle, row-major — matching ConeBlock::DenseLower.
                    let mut pos = Vec::with_capacity(d * (d + 1) / 2);
                    for i in 0..d {
                        for j in 0..=i {
                            pos.push(coord_to_pos[&(zr(off + i), zr(off + j))]);
                        }
                    }
                    z_blocks.push(ZBlockPos::Dense { pos });
                }
            }
        }

        // Positions of the (y,y) equality-multiplier diagonal, for the
        // per-iteration adaptive regularization. Built unconditionally; the
        // `-reg` seed is already in `values` from the loop above.
        let y_diag_pos: Vec<usize> = (0..m_eq).map(|i| coord_to_pos[&(n + i, n + i)]).collect();
        let x_diag_pos: Vec<usize> = (0..n).map(|i| coord_to_pos[&(i, i)]).collect();
        let mut elim = elim;
        elim.xpos = elim.col.iter().map(|&c| x_diag_pos[c]).collect();
        elim.vpos = nnz;
        elim.alloc_scratch(fact_dim);

        KktStructure {
            airn,
            ajcn,
            values,
            dim,
            fact_dim,
            n,
            m_eq,
            m_ineq,
            elim,
            z_blocks,
            y_diag_pos,
            x_diag_pos,
            x_diag_base,
        }
    }

    /// Write the per-iteration cone scaling into `out` (a copy of
    /// `self.values`): each block's `(z, z)` entries become `-(block) -
    /// reg·I`, from the cone's [`Cone::kkt_block`].
    pub(crate) fn update_blocks(
        &self,
        cone: &CompositeCone,
        s: &[f64],
        z: &[f64],
        reg: f64,
        out: &mut [Number],
    ) {
        for ((off, k), zb) in cone.blocks().iter().zip(&self.z_blocks) {
            let d = k.dim();
            let block = k.kkt_block(&s[*off..off + d], &z[*off..off + d]);
            match (zb, block) {
                (ZBlockPos::Diagonal(pos), ConeBlock::Diagonal(vals)) => {
                    for (i, &p) in pos.iter().enumerate() {
                        out[p] = -vals[i] - reg;
                    }
                }
                (
                    ZBlockPos::DiagRank1 {
                        diag_pos,
                        u_pos,
                        aux_pos,
                    },
                    ConeBlock::DiagPlusRank1 { diag, u },
                ) => {
                    // (z,z) block = −(diag(d) + uuᵀ) − reg, with the rank-1
                    // carried by the aux variable ξ: diagonal −dᵢ − reg, the
                    // coupling (z_i, ξ) = uᵢ, and (ξ, ξ) = +1. Its Schur
                    // complement is −diag(d) − reg − uuᵀ = −(W²) − reg.
                    for i in 0..d {
                        out[diag_pos[i]] = -diag[i] - reg;
                        out[u_pos[i]] = u[i];
                    }
                    out[*aux_pos] = 1.0;
                }
                (ZBlockPos::Dense { pos }, ConeBlock::DenseLower { dim: _, lower }) => {
                    // (z,z) block = −H − reg·I, H = W⊗ₛW dense. Lower triangle
                    // row-major; reg only on the diagonal (i == j).
                    let mut idx = 0;
                    for i in 0..d {
                        for j in 0..=i {
                            out[pos[idx]] = -lower[idx] - if i == j { reg } else { 0.0 };
                            idx += 1;
                        }
                    }
                }
                _ => unreachable!("cone block shape changed between build and update"),
            }
        }
    }

    /// Overwrite the `(y, y)` equality-multiplier diagonal with the adaptive
    /// regularization `-δ_c` for the current barrier parameter. Call once per
    /// iteration, after [`Self::update_blocks`], on the same `out` buffer.
    ///
    /// A no-op when there are no equality rows.
    pub(crate) fn update_eq_reg(&self, delta_c: f64, out: &mut [Number]) {
        for &p in &self.y_diag_pos {
            out[p] = -delta_c;
        }
    }

    /// Overwrite the `(x, x)` diagonal with `P + δ_w` for the current primal
    /// regularization. Call once per iteration, on the same `out` buffer as
    /// [`Self::update_blocks`] / [`Self::update_eq_reg`].
    pub(crate) fn update_primal_reg(&self, delta_w: f64, out: &mut [Number]) {
        for (&p, &base) in self.x_diag_pos.iter().zip(&self.x_diag_base) {
            out[p] = base + delta_w;
        }
    }

    /// Analyze and factor the augmented matrix with full-layout values
    /// `vals`.
    pub(crate) fn factorization(
        &self,
        vals: Vec<Number>,
        backend: Box<dyn SparseSymLinearSolverInterface>,
    ) -> Result<Factorization, pounce_linsol::FactorizationError> {
        // Borrowed, not cloned: a clone moved into `new` lived through the
        // first numeric factorization, the solve's memory peak (gh#1243).
        Factorization::with_pattern(
            self.fact_dim as Index, // factored rows + per-SOC auxiliaries
            &self.airn,
            &self.ajcn,
            self.factor_values(vals),
            backend,
        )
    }

    /// Columns of `x`: the leading coordinates of every layout.
    pub(crate) fn n_cols(&self) -> usize {
        self.n
    }

    /// Per column, whether its folded `(x, x)` diagonal holds more than the
    /// regularization: a positive `P` entry or a folded bound row.
    pub(crate) fn cols_with_own_diagonal(&self) -> Vec<bool> {
        let mut own: Vec<bool> = self.x_diag_base.iter().map(|&p| p > 0.0).collect();
        for (&c, &a) in self.elim.col.iter().zip(&self.elim.coef) {
            own[c] |= a != 0.0;
        }
        own
    }

    /// Rows taken out of the factored matrix. Each one removes exactly one
    /// negative eigenvalue from it (see [`RowElim`]), so an inertia test
    /// against the full KKT's count subtracts this.
    pub(crate) fn n_eliminated(&self) -> usize {
        self.elim.zrow.len()
    }

    /// Fold every eliminated row's `−a²/v` onto its column's `(x, x)` entry
    /// of `vals`, run `f` on the factored prefix, and put the `(x, x)`
    /// entries back exactly. The drivers' value array is therefore never
    /// left holding the folded matrix: later updates, and [`Self::matvec`],
    /// see the full KKT's own values.
    fn with_folded<R>(&self, vals: &mut [Number], f: impl FnOnce(&[Number]) -> R) -> R {
        let nnz = self.airn.len();
        if self.elim.zrow.is_empty() {
            return f(&vals[..nnz]);
        }
        let e = &self.elim;
        let mut saved = e.saved.borrow_mut();
        // Save every touched entry before folding any: a column with both a
        // lower and an upper bound is touched twice.
        for (sv, &p) in saved.iter_mut().zip(&e.xpos) {
            *sv = vals[p];
        }
        for k in 0..e.zrow.len() {
            let v = vals[e.vpos + k];
            vals[e.xpos[k]] -= e.coef[k] * e.coef[k] / v;
        }
        let out = f(&vals[..nnz]);
        for (&sv, &p) in saved.iter().zip(&e.xpos).rev() {
            vals[p] = sv;
        }
        out
    }

    /// The values to seed a [`Factorization`] with: the factored prefix of
    /// `vals`, with the eliminated rows folded in.
    pub(crate) fn factor_values(&self, mut vals: Vec<Number>) -> Vec<Number> {
        if self.elim.zrow.is_empty() {
            vals.truncate(self.airn.len());
            return vals;
        }
        self.with_folded(&mut vals, |v| v.to_vec())
    }

    /// Numeric refactorization of the KKT whose full values are `vals`
    /// (see [`Self::with_folded`]). Identical to `fact.refactor(vals)` when
    /// nothing is eliminated.
    ///
    /// The elimination divides by each eliminated row's `(z, z)` value `v`,
    /// which is `−(s/z) − δ < 0` for any interior iterate. If roundoff ever
    /// leaves one that is not a finite negative number — `δ = 0` with `s/z`
    /// underflowed, say — or makes a fold overflow, the reduced system is not
    /// a faithful Schur complement, so this reports the factorization
    /// singular instead of factoring it. The drivers already answer a
    /// singular factor. The HSDE's staged ladder raises `δ_w` first, which
    /// does not change any `v`. Only once `δ_w` saturates does it raise the
    /// `(z, z)` regularization, which moves every `v` further from zero, and
    /// if its retry budget runs out first it stops with `NumericalFailure`.
    /// The direct driver stops with `NumericalFailure` at once. With the
    /// default `qp_reg > 0` every `v ≤ −δ < 0`, so this is practically
    /// unreachable.
    pub(crate) fn refactor(
        &self,
        fact: &mut Factorization,
        vals: &mut [Number],
    ) -> Result<(), pounce_linsol::FactorizationError> {
        self.refactor_with(vals, |v| fact.refactor(v))
    }

    /// [`Self::refactor`] with the factorization of the folded values left
    /// to `refactor`.
    pub(crate) fn refactor_with(
        &self,
        vals: &mut [Number],
        refactor: impl FnOnce(&[Number]) -> Result<(), pounce_linsol::FactorizationError>,
    ) -> Result<(), pounce_linsol::FactorizationError> {
        let e = &self.elim;
        let faithful = (0..e.zrow.len()).all(|k| {
            let v = vals[e.vpos + k];
            v < 0.0 && v.is_finite() && (e.coef[k] * e.coef[k] / v).is_finite()
        });
        if !faithful {
            return Err(pounce_linsol::FactorizationError::Singular);
        }
        self.with_folded(vals, refactor)
    }

    /// Solve the **full** KKT system `K u = rhs` in place, through the
    /// factor of the reduced one. `vals` are the full values the factor was
    /// built from. Identical to `fact.solve_one(rhs)` when nothing is
    /// eliminated.
    ///
    /// For an eliminated row `i` with entry `a` in column `j` and diagonal
    /// `v`, the full system's two rows touching it are
    /// `(K_r)_{j·} u + a u_i = r_j` and `a u_j + v u_i = r_i`. Eliminating
    /// `u_i = (r_i − a u_j)/v` leaves the reduced system with `−a²/v` added
    /// to `(j, j)` (the fold) and `r_j − a r_i / v` on the right; `u_i` is
    /// recovered from `u_j` afterwards. Exact in exact arithmetic.
    pub(crate) fn solve(
        &self,
        fact: &mut Factorization,
        vals: &[Number],
        rhs: &mut [Number],
    ) -> Result<(), pounce_linsol::FactorizationError> {
        self.solve_with(vals, rhs, |v| fact.solve_one(v))
    }

    /// [`Self::solve`] with the solve of the factored system left to `solve`.
    pub(crate) fn solve_with(
        &self,
        vals: &[Number],
        rhs: &mut [Number],
        solve: impl FnOnce(&mut [Number]) -> Result<(), pounce_linsol::FactorizationError>,
    ) -> Result<(), pounce_linsol::FactorizationError> {
        if self.elim.zrow.is_empty() {
            return solve(rhs);
        }
        let e = &self.elim;
        let head = self.n + self.m_eq;
        let mut red = e.red_x.borrow_mut();
        self.compact(rhs, &mut red);
        for k in 0..e.zrow.len() {
            let v = vals[e.vpos + k];
            red[e.col[k]] -= e.coef[k] * rhs[head + e.zrow[k]] / v;
        }
        solve(&mut red)?;
        for k in 0..e.zrow.len() {
            let v = vals[e.vpos + k];
            let i = head + e.zrow[k];
            rhs[i] = (rhs[i] - e.coef[k] * red[e.col[k]]) / v;
        }
        self.expand(&red, rhs);
        Ok(())
    }

    /// `y ← K x` for the **full** KKT with values `vals` (lower-triangle
    /// pattern, symmetric product), as iterative refinement needs it: the
    /// residual is measured on the system the drivers are solving, not on
    /// the reduced one. Identical to the plain triplet matvec over
    /// `(airn, ajcn, vals)` when nothing is eliminated.
    pub(crate) fn matvec(&self, vals: &[Number], x: &[f64], y: &mut [f64]) {
        let nnz = self.airn.len();
        if self.elim.zrow.is_empty() {
            triplet_matvec(&self.airn, &self.ajcn, &vals[..nnz], x, y);
            return;
        }
        let e = &self.elim;
        let head = self.n + self.m_eq;
        let mut xr = e.red_x.borrow_mut();
        let mut yr = e.red_y.borrow_mut();
        self.compact(x, &mut xr);
        triplet_matvec(&self.airn, &self.ajcn, &vals[..nnz], &xr, &mut yr);
        for v in y.iter_mut() {
            *v = 0.0;
        }
        self.expand(&yr, y);
        for k in 0..e.zrow.len() {
            let i = head + e.zrow[k];
            let j = e.col[k];
            let a = e.coef[k];
            y[j] += a * x[i];
            y[i] = a * x[j] + vals[e.vpos + k] * x[i];
        }
    }

    /// Gather the factored coordinates of a full-layout vector.
    fn compact(&self, full: &[f64], red: &mut [f64]) {
        let head = self.n + self.m_eq;
        let zrow = &self.elim.zrow;
        red[..head].copy_from_slice(&full[..head]);
        let (mut k, mut j) = (0usize, head);
        for i in 0..self.m_ineq {
            if k < zrow.len() && zrow[k] == i {
                k += 1;
            } else {
                red[j] = full[head + i];
                j += 1;
            }
        }
        red[j..].copy_from_slice(&full[head + self.m_ineq..]);
    }

    /// Scatter a factored-coordinate vector into a full-layout one, leaving
    /// the eliminated rows' entries untouched.
    fn expand(&self, red: &[f64], full: &mut [f64]) {
        let head = self.n + self.m_eq;
        let zrow = &self.elim.zrow;
        full[..head].copy_from_slice(&red[..head]);
        let (mut k, mut j) = (0usize, head);
        for i in 0..self.m_ineq {
            if k < zrow.len() && zrow[k] == i {
                k += 1;
            } else {
                full[head + i] = red[j];
                j += 1;
            }
        }
        full[head + self.m_ineq..].copy_from_slice(&red[j..]);
    }
}

/// Symmetric matvec `y ← M x` for lower-triangle KKT triplets (`airn`/`ajcn`
/// 1-based with `row ≥ col`). Each strictly-lower entry contributes to both
/// `y[i]` and `y[j]`; the diagonal once.
pub(crate) fn triplet_matvec(
    airn: &[Index],
    ajcn: &[Index],
    vals: &[f64],
    x: &[f64],
    y: &mut [f64],
) {
    for v in y.iter_mut() {
        *v = 0.0;
    }
    for k in 0..vals.len() {
        let i = (airn[k] - 1) as usize;
        let j = (ajcn[k] - 1) as usize;
        let v = vals[k];
        y[i] += v * x[j];
        if i != j {
            y[j] += v * x[i];
        }
    }
}

/// Inequality rows of a nonnegative-orthant block that touch exactly one
/// column, eliminated from the factored KKT (gh#1243).
///
/// Every finite variable bound reaches the convex drivers as such a row
/// (`expand_bounds`: `x_j ≤ u` is `e_jᵀx + s = u`, `x_j ≥ l` is
/// `−e_jᵀx + s = −l`), and so does any singleton row the user wrote. Each
/// one enters the KKT as a column-`j` entry `a` and a `(z, z)` diagonal
/// `v = −(s_i/z_i) − δ < 0`. A `2×2` pivot on it is exact Gaussian
/// elimination: the reduced matrix gets `−a²/v = a²·z_i/(s_i + δ z_i) > 0`
/// on `(j, j)` — the bound's `Σ = z/s`, which is how Ipopt's augmented
/// system carries bounds — and the row leaves the factorization.
///
/// What that buys is size: on Mittelmann's `Primal2_1000` the bound rows
/// made the HSDE KKT 8.84 M rows and 19.3 M nonzeros against 3.86 M rows for
/// the same model on the NLP arm, and the factor's fill and every copy of
/// the matrix scaled with it.
///
/// Why it is exact, and why the drivers cannot tell:
///
/// * **The step.** In exact arithmetic the full and reduced systems have
///   the same solution ([`KktStructure::solve`] spells out the algebra).
/// * **Inertia.** By the Haynsworth inertia additivity formula the full
///   matrix's inertia is the reduced Schur complement's plus that of the
///   eliminated diagonal block, which is all negative (`v < 0` on the
///   orthant). So the reduced factor has exactly [`Self`]`.len()` fewer
///   negative eigenvalues and the same positives and zeros, and the HSDE's
///   wrong-inertia test subtracts that count.
/// * **Refinement.** Residuals are still formed against the full matrix
///   ([`KktStructure::matvec`]), so the refinement residual the HSDE's
///   dynamic regularization keys on measures the same quantity it always
///   did.
///
/// Only orthant rows qualify: their `(z, z)` block is diagonal and its sign
/// is known. Second-order, PSD and nonsymmetric-cone rows stay in the matrix.
#[derive(Default)]
struct RowElim {
    /// Inequality-row index of each eliminated row, ascending.
    zrow: Vec<usize>,
    /// The row's one column.
    col: Vec<usize>,
    /// Its coefficient, summed over duplicate triplets in input order as the
    /// in-matrix entry would have been.
    coef: Vec<f64>,
    /// Value-array position of `col`'s `(x, x)` diagonal.
    xpos: Vec<usize>,
    /// Value-array position of the first trailing `(z, z)` slot; row `k`'s is
    /// `vpos + k`.
    vpos: usize,
    /// Scratch: the `(x, x)` values [`KktStructure::with_folded`] restores.
    saved: std::cell::RefCell<Vec<f64>>,
    /// Scratch: factored-coordinate vectors for solve and matvec.
    red_x: std::cell::RefCell<Vec<f64>>,
    red_y: std::cell::RefCell<Vec<f64>>,
}

impl RowElim {
    fn detect(prob: &QpProblem, cone: &CompositeCone) -> Self {
        let m_ineq = prob.m_ineq();
        let mut in_orthant = vec![false; m_ineq];
        for (off, k) in cone.blocks() {
            if matches!(k, crate::cones::ConeKind::Nonneg(_)) {
                in_orthant[*off..off + k.dim()]
                    .iter_mut()
                    .for_each(|b| *b = true);
            }
        }
        const EMPTY: usize = usize::MAX;
        const MANY: usize = usize::MAX - 1;
        let mut rcol = vec![EMPTY; m_ineq];
        let mut rcoef = vec![0.0f64; m_ineq];
        for t in &prob.g {
            match rcol[t.row] {
                EMPTY => {
                    rcol[t.row] = t.col;
                    rcoef[t.row] = 0.0 + t.val;
                }
                c if c == t.col => rcoef[t.row] += t.val,
                MANY => {}
                _ => rcol[t.row] = MANY,
            }
        }
        // A column boxed from both sides with (next to) no width — `x_j ≤ u`
        // and `x_j ≥ l` with `u − l` at or below `NARROW_BOX` of the bounds'
        // scale: a fixed column the caller left in, or one boxed tighter than
        // any solve's tolerance — keeps its rows in the matrix. Both slacks
        // are driven to zero together (`s_u + s_l = u − l ≈ 0` at
        // feasibility), so the two folded terms `z/s` blow up in lockstep and
        // each `dz` is then recovered as a quotient of two vanishing numbers.
        // Measured on `lp_crossover_bridge_rescue`'s seed 311 (one fixed
        // column): folding it left the HSDE's final dual residual at 4.5e-8,
        // against 8.4e-11 with the rows in the matrix — where the LDLᵀ pivots
        // on them directly — and 3.1e-11 with every *other* bound folded. A
        // crossed box (`u < l`, infeasible) is kept for the same reason.
        const NARROW_BOX: f64 = 1e-8;
        let mut upper = vec![f64::INFINITY; prob.n];
        let mut lower = vec![f64::NEG_INFINITY; prob.n];
        for i in 0..m_ineq {
            if in_orthant[i] && rcol[i] < MANY && rcoef[i] != 0.0 {
                let bound = prob.h[i] / rcoef[i];
                if rcoef[i] > 0.0 {
                    upper[rcol[i]] = upper[rcol[i]].min(bound);
                } else {
                    lower[rcol[i]] = lower[rcol[i]].max(bound);
                }
            }
        }
        let mut e = RowElim::default();
        for i in 0..m_ineq {
            let narrow = |j: usize| {
                let (u, l) = (upper[j], lower[j]);
                // Both sides finite: with one side infinite the scale is
                // infinite too, and `∞ ≤ ∞` would call every one-sided
                // bound narrow.
                u.is_finite() && l.is_finite() && u - l <= NARROW_BOX * (1.0 + u.abs().max(l.abs()))
            };
            if in_orthant[i] && rcol[i] < MANY && !narrow(rcol[i]) {
                e.zrow.push(i);
                e.col.push(rcol[i]);
                e.coef.push(rcoef[i]);
            }
        }
        e
    }

    fn alloc_scratch(&mut self, fact_dim: usize) {
        if self.zrow.is_empty() {
            return;
        }
        self.saved = std::cell::RefCell::new(vec![0.0; self.zrow.len()]);
        self.red_x = std::cell::RefCell::new(vec![0.0; fact_dim]);
        self.red_y = std::cell::RefCell::new(vec![0.0; fact_dim]);
    }
}

/// Adaptive equality-Jacobian regularization `δ_c(μ)`, mirroring the NLP
/// path's primal-dual perturbation handler (`δ_cd_val · μ^δ_cd_exp`, Ipopt
/// defaults `1e-8 · μ^0.25`).
///
/// Floored at `reg` so it never drops below the static value the LP/QP
/// suites already converge with — at `μ = tol = 1e-8` the μ-term equals
/// exactly `1e-8 · (1e-8)^0.25 = 1e-10 = reg`, so a problem that already
/// reaches the optimum sees the *same* regularization there; the only change
/// is *extra* regularization in the earlier, larger-μ iterations. That extra
/// damping keeps the duals of a rank-deficient equality system (gen/gen1's
/// redundant rows) bounded, so the primal residual `δ·‖dy‖` clears `tol`
/// instead of flooring at ~9e-5. Capped at `1e-2` to stay well-conditioned.
pub(crate) fn adaptive_eq_reg(mu: f64, reg: f64) -> f64 {
    const DELTA_CD_VAL: f64 = 1e-8;
    const DELTA_CD_EXP: f64 = 0.25;
    const DELTA_CD_MAX: f64 = 1e-2;
    (DELTA_CD_VAL * mu.max(0.0).powf(DELTA_CD_EXP))
        .max(reg)
        .min(DELTA_CD_MAX)
}

/// How each cone block enters the `(z,z)` position — diagonal (orthant),
/// diag-plus-rank-1 (SOC), or fully dense (PSD) — probed via `kkt_block` at
/// the cone identity.
fn block_shapes(cone: &CompositeCone) -> Vec<BlockShape> {
    cone.blocks()
        .iter()
        .map(|(_, k)| {
            let d = k.dim();
            let mut e = vec![0.0; d];
            k.identity(&mut e);
            match k.kkt_block(&e, &e) {
                ConeBlock::Diagonal(_) => BlockShape::Diagonal,
                ConeBlock::DiagPlusRank1 { .. } => BlockShape::DiagRank1,
                ConeBlock::DenseLower { .. } => BlockShape::Dense,
            }
        })
        .collect()
}

/// Whether every entry of every block of an iterate is finite.
///
/// A single non-finite entry means the iteration has broken down: there is no
/// point continuing, and — more importantly — no verdict but a failure is
/// honest, since the "solution" carries no information.
pub(crate) fn all_finite(blocks: &[&[f64]]) -> bool {
    blocks.iter().all(|b| b.iter().all(|v: &f64| v.is_finite()))
}

/// Demote a success verdict that is not backed by a usable solution (gh #222).
///
/// The last line of defence before a solution leaves either driver: reporting
/// `Optimal` is a *claim*, and a caller that checks the status — the documented
/// way to know an answer is usable — must never be handed `NaN` alongside it.
/// Whatever went wrong upstream, `NumericalFailure` is the honest verdict.
///
/// Deliberately a separate final pass rather than a fix at one breakdown site:
/// the guarantee wanted is about what comes *out*, so it belongs where the
/// result is assembled, and it then holds no matter which internal path
/// produced the iterate.
pub(crate) fn demote_unusable(status: QpStatus, x: &[f64], obj: f64) -> QpStatus {
    let claims_success = matches!(status, QpStatus::Optimal | QpStatus::OptimalInaccurate);
    if claims_success && !(all_finite(&[x]) && obj.is_finite()) {
        return QpStatus::NumericalFailure;
    }
    status
}

/// `‖v‖∞`, propagating `NaN` rather than swallowing it (gh #222).
///
/// The obvious `fold(0.0, |m, x| m.max(x.abs()))` is **wrong on a `NaN`
/// input**, and silently so: `f64::max` is defined to *ignore* `NaN`, so
/// `0.0f64.max(NaN) == 0.0` and the ∞-norm of an all-`NaN` vector comes back as
/// a perfect `0.0`.
///
/// Every convergence test in both drivers is a comparison of `inf_norm`-derived
/// residuals against `tol`, so that turned a fully diverged iterate into a
/// declaration of optimality. On the gh #222 instance the direct driver's
/// iterate went entirely non-finite at iteration 31 and the residuals it
/// computed from that iterate read `pinf = dinf = res = 0`, so `res < tol`
/// passed and the solve returned `Optimal` with `x = [NaN, NaN]`.
///
/// `NaN` short-circuits here so the norm is genuinely `NaN`; every `< tol`
/// test against it is then false, which is the correct answer.
pub(crate) fn inf_norm(v: &[f64]) -> f64 {
    let mut m = 0.0_f64;
    for &x in v {
        if x.is_nan() {
            return f64::NAN;
        }
        m = m.max(x.abs());
    }
    m
}

pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Check the current iterate for a *verified* infeasibility certificate.
///
/// Returns `Some(PrimalInfeasible | DualInfeasible)` **only** when the
/// certificate's defining (in)equalities hold to `opts.infeas_tol`
/// relative to the certificate's own magnitude. Because the certificate
/// is checked, not assumed, a positive result is a genuine proof and a
/// false positive is impossible; an unverifiable iterate returns `None`
/// and the solve keeps going (ultimately `IterationLimit`).
///
/// This recovers HSDE's headline benefit — clean infeasible/unbounded
/// status instead of silently exhausting the iteration budget — without
/// the homogeneous embedding's full rewrite of the iteration. When the
/// problem is primal-infeasible the IPM's dual iterate `(y, z)` diverges
/// along a Farkas ray, so its normalization satisfies the primal
/// certificate; when the problem is unbounded the primal iterate `x`
/// diverges along a recession direction satisfying the dual certificate.
///
/// Certificates (for `min ½xᵀPx + cᵀx s.t. Ax = b, Gx ≤ h`):
/// - **Primal infeasible:** `(y, z ≥ 0)` with `Aᵀy + Gᵀz ≈ 0` and
///   `bᵀy + hᵀz < 0` (Farkas). `z ≥ 0` is maintained by the IPM.
/// - **Dual infeasible / unbounded:** direction `d` (= `x`) with
///   `Pd ≈ 0, Ad ≈ 0, −Gd ∈ K, cᵀd < 0` (orthant: `−Gd ∈ K ⟺ Gd ≤ 0`).
///
/// This orthant-exact entry point is the documented baseline that the
/// cone-aware variants ([`detect_infeasibility_cone`] for the symmetric
/// composite cone, `detect_infeasibility_nscone` for the non-symmetric
/// driver) generalize. Both production drivers now route through a
/// cone-aware path, so this plain version is retained for documentation
/// and as a contrast oracle in tests.
#[allow(dead_code)]
pub(crate) fn detect_infeasibility(
    prob: &QpProblem,
    x: &[f64],
    y: &[f64],
    z: &[f64],
    opts: &QpOptions,
) -> Option<QpStatus> {
    // Default dual-cone test: componentwise `zᵢ ≥ −tol`, exact for the
    // nonnegative orthant (LP/QP) and the non-symmetric Farkas paths. The
    // cone-aware entry point is [`detect_infeasibility_cone`].
    //
    // Default primal-recession test: `−Gd ∈ R₊ᵐ`, i.e. `(Gd)ᵢ ≤ tol`
    // componentwise — exact for the orthant.
    detect_infeasibility_with(
        prob,
        x,
        y,
        z,
        opts,
        true,
        |z, tol| z.iter().all(|&zi| zi >= -tol),
        |gd, tol| gd.iter().all(|&v| v <= tol),
        || vec![ConeSpec::Nonneg(prob.m_ineq())],
    )
}

/// Cone-aware variant of [`detect_infeasibility`]: validates **both**
/// certificates against the **actual** cone instead of componentwise.
///
/// - *Primal infeasibility* — the Farkas dual multiplier `z` must lie in the
///   dual cone `K*` (orthant: `z ≥ 0`; SOC: `z₀ ≥ ‖z₁‖`; PSD: `smat(z) ⪰ 0`).
/// - *Dual infeasibility / unboundedness* — for a cone constraint
///   `Gx ⪯_K h`, the recession direction `d` must satisfy `−Gd ∈ K`, not the
///   componentwise `Gd ≤ 0`. E.g. `−Gd = (0.1, 0.5)` passes componentwise but
///   is **not** in the SOC, so the componentwise test would emit a false
///   `DualInfeasible`.
///
/// The componentwise default ([`detect_infeasibility`]) is correct only for
/// the orthant. Every cone reaching `CompositeCone` is symmetric (self-dual:
/// orthant/SOC/PSD; exp/power route to `hsde_nonsym`), so `−Gd ∈ K` is tested
/// as `cone.in_dual_cone(−Gd)`.
pub(crate) fn detect_infeasibility_cone(
    prob: &QpProblem,
    x: &[f64],
    y: &[f64],
    z: &[f64],
    opts: &QpOptions,
    cone: &CompositeCone,
) -> Option<QpStatus> {
    detect_infeasibility_with(
        prob,
        x,
        y,
        z,
        opts,
        cone.is_orthant(),
        |z, tol| cone.in_dual_cone(z, tol),
        |gd, tol| {
            // `−Gd ∈ K`; K self-dual here ⇒ test via `in_dual_cone`.
            let neg: Vec<f64> = gd.iter().map(|&v| -v).collect();
            cone.in_dual_cone(&neg, tol)
        },
        || cone.specs(),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn detect_infeasibility_with(
    prob: &QpProblem,
    x: &[f64],
    y: &[f64],
    z: &[f64],
    opts: &QpOptions,
    orthant: bool,
    dual_cone_ok: impl Fn(&[f64], f64) -> bool,
    primal_recession_ok: impl Fn(&[f64], f64) -> bool,
    specs: impl FnOnce() -> Vec<ConeSpec>,
) -> Option<QpStatus> {
    let n = prob.n;
    // Certificate *value* threshold and cone-membership slack: a modest
    // tolerance (`infeas_tol`, 1e-7) is right for "is `bᵀy+hᵀz` meaningfully
    // negative" and "is `z` in the dual cone".
    let ctol = opts.infeas_tol;
    // Certificate *residual* tolerance: far tighter (`FARKAS_RESID_TOL`,
    // ~1e-10). A finite-precision Farkas pair `(y,z)` only proves
    // infeasibility in the limit `‖Aᵀy+Gᵀz‖ → 0`. A FEASIBLE problem still
    // admits an approximate certificate, but its residual cannot fall below a
    // floor `∝ 1/‖x*‖` (the bound `bᵀy+hᵀz ≥ -‖x*‖₁·‖Aᵀy+Gᵀz‖∞` means a
    // large-norm feasible point leaves only a small residual to "explain").
    // POWELL20 (`‖x*‖ ~ 1e7`) floors at `~7.5e-8` — which the loose `ctol`
    // (1e-7) wrongly accepted, declaring a feasible QP primal-infeasible at
    // iteration 2. A *genuine* certificate drives the residual to ~machine
    // precision (`~1e-15`). `FARKAS_RESID_TOL` sits ~5 orders above the latter
    // and ~3 below the former, so it rejects the spurious floor while still
    // accepting real certificates. (Symmetric reasoning applies to the
    // recession residuals `Px,Ax,Gx` in the dual-infeasibility test below.)
    let rtol = FARKAS_RESID_TOL;

    // --- Primal infeasibility (Farkas certificate) ---
    let dual_norm = inf_norm(y).max(inf_norm(z));
    if dual_norm > 0.0 {
        let mut resid = vec![0.0; n]; // Aᵀy + Gᵀz
        prob.at_mul(y, &mut resid);
        prob.gt_mul(z, &mut resid);
        let cert = dot(&prob.b, y) + dot(&prob.h, z); // bᵀy + hᵀz
        let z_ok = dual_cone_ok(z, ctol * dual_norm);
        // The two tests above bound `|β|` and `‖q‖` against `‖(y,z)‖`, which
        // only excludes feasible points within `‖x‖₁ < |β|/‖q‖∞ ≥ 1e3` — an
        // absolute radius that a model whose data live at `1e6` falls well
        // inside. `farkas_margin(..).decisive()` asks for the radius to clear
        // the data's own scale by `FARKAS_MARGIN_MIN`; see [`FarkasMargin`].
        if cert < -ctol * dual_norm
            && inf_norm(&resid) <= rtol * dual_norm
            && z_ok
            && farkas_margin(prob, y, z).decisive()
        {
            return Some(QpStatus::PrimalInfeasible);
        }
        // A Farkas ray whose value is too small *relative to `‖(y,z)‖`* for
        // the margin above can still be an exact proof once the variables'
        // own bounds are brought in. On an orthant, a feasible `x` satisfies
        // `(Aᵀy+Gᵀz)ᵀx ≤ bᵀy+hᵀz`; if no `x` in the bound box can, there is
        // no feasible point. See [`farkas_box_proof`].
        if orthant && cert < 0.0 && farkas_box_proof(prob, y, z) {
            return Some(QpStatus::PrimalInfeasible);
        }
    }

    // --- Dual infeasibility / unboundedness (recession direction d = x) ---
    //
    // The test below is run twice: on the iterate `x` itself, and on `x` with
    // every component a single-coefficient row forbids projected to zero (see
    // [`sign_projected_direction`]). Both must pass.
    //
    // gh (leo2): the slacks are absolute multiples of `‖d‖∞`, and `d = x` is
    // the iterate, not a direction — it carries the finite point the ray
    // starts from. When one free column runs away, every boxed column's
    // finite offset sits `‖x_box‖/‖x‖` below that slack and is read as a
    // zero ray component. On MIPLIB `leo2` (11099 of 11100 columns boxed in
    // `[0, 1]`, the free one an objective epigraph tied to the boxed columns
    // by an equality row) the HSDE iterate at iteration 4 had `‖x‖∞ = 1.4e4`
    // (scaled) in the free column and the boxed columns below `1e-7·‖x‖`,
    // and was certified unbounded (reported objective −4.8e7) on a bounded
    // LP. A boxed
    // column admits no recession component at all, and with it removed
    // `Ad = −e₀` on the epigraph row: the projected direction fails by ten
    // orders. On a genuine ray the projection only drops the finite offset,
    // which the iterate's own norm already dwarfs, so it passes as well.
    let rows = std::cell::OnceCell::new();
    let specs = std::cell::RefCell::new(Some(specs));
    // The rows of nonnegative-orthant blocks, and the rows of each other block.
    let rows = || -> &(Vec<bool>, Vec<std::ops::Range<usize>>) {
        rows.get_or_init(|| {
            let (mut nonneg, mut blocks, mut at) = (Vec::new(), Vec::new(), 0);
            for spec in (specs.borrow_mut().take().expect("init once"))() {
                let orthant = matches!(spec, ConeSpec::Nonneg(_));
                nonneg.resize(at + spec.dim(), orthant);
                if !orthant {
                    blocks.push(at..at + spec.dim());
                }
                at += spec.dim();
            }
            (nonneg, blocks)
        })
    };
    let recession_ok = |x: &[f64]| -> bool {
        let x_norm = inf_norm(x);
        if x_norm > 0.0 {
            let mut pd = vec![0.0; n];
            prob.p_mul(x, &mut pd);
            let mut ad = vec![0.0; prob.m_eq()];
            prob.a_mul(x, &mut ad);
            let mut gd = vec![0.0; prob.m_ineq()];
            prob.g_mul(x, &mut gd);
            let cd = dot(&prob.c, x);
            // Recession condition `−Gd ∈ K` (orthant ⇒ componentwise `Gd ≤ 0`;
            // SOC/PSD ⇒ true cone membership). Checked, not componentwise, so a
            // direction that merely has `Gd ≤ 0` but `−Gd ∉ K` is rejected.
            let gd_ok = primal_recession_ok(&gd, ctol * x_norm);
            // `d` is a recession direction of the *quadratic* iff the objective
            // stays downhill along it forever: `f(x+td) = f + t·cᵀd + ½t²·dᵀPd →
            // −∞`. Since a convex QP has `P ⪰ 0`, that requires **zero directional
            // curvature** `dᵀPd = 0` (any `dᵀPd > 0` makes the quadratic term
            // dominate, so the objective has a finite minimum along `d` and the
            // problem is bounded there) together with `cᵀd < 0`.
            //
            // The quantity to test is the *normalized* directional curvature
            // `dᵀPd/‖d‖²` — the curvature per unit length along `d`, an
            // eigenvalue-scale number that a diverging iterate (`‖d‖ → ∞`) cannot
            // inflate. Two earlier residual tests were both wrong on a mixed-scale
            // Hessian:
            //   * `‖Pd‖ ≤ rtol·‖d‖` collapses to `‖P‖ ≤ rtol` (‖d‖ cancels), so any
            //     strictly-convex QP with `‖P‖ < rtol` read as unbounded (gh #273).
            //   * `‖Pd‖ ≤ rtol·‖d‖·‖P‖` (gh #290) fixes the *uniform* small case but
            //     still fails when `P`'s eigenvalues span many orders: normalizing
            //     by the single global scale `‖P‖ = max|P|` cannot express
            //     `d ∈ null(P)`. For `P = diag(1e6, 1e-12)` the descent ray `d = e₁`
            //     has genuine per-unit curvature `dᵀPd/‖d‖² = 1e-12 > 0` (bounded,
            //     `f* = −5e11`), yet `‖Pd‖ = 1e-12 ≪ rtol·‖P‖ = 1e-16·1e6`, so it
            //     was falsely certified `DualInfeasible` — a wrong unboundedness
            //     certificate on a bounded problem. See gh #293.
            //
            // Testing `dᵀPd/‖d‖²` against an absolute floor separates the two
            // regimes cleanly: a *bounded* problem floors the normalized curvature
            // at its smallest real directional eigenvalue (`1e-12` here, `1e-16` for
            // the #273 `P = 1e-16` case), while a *genuine* recession drives it to
            // zero — exactly `0` for an LP or an axis-aligned null block, and, for a
            // singular `P` whose curved variable is pinned to a bound while the null
            // variable diverges, `~1e-140` and shrinking. `RECESSION_CURV_TOL` sits
            // far below every eigenvalue that must be rejected yet vastly above a
            // true recession's vanishing curvature. See gh #293 (P0/P1/P2).
            let curv = dot(x, &pd); // dᵀPd (pd = P·d)
            let d_norm_sq = dot(x, x); // ‖d‖² > 0 (guarded by x_norm > 0)
            let curv_ok = curv <= RECESSION_CURV_TOL * d_norm_sq;
            // gh#1143: the slacks above are absolute in the row's own units, so a
            // row whose coefficients sit below the slack is invisible to them.
            // `1e-14·x₀ ≤ −1` beside `x₀ ≥ 0` (infeasible) read the HSDE ray
            // `d = (297, 420)` as a recession direction — `(Gd)₀ = 3e-12` passes
            // `≤ 1e-7·‖d‖` — and the LP was reported unbounded after 2 iterations.
            // Scale each row's slack by that row's own size when it is below 1,
            // exactly as the active-set engine's `ray_certifies_unbounded` does
            // (gh#1034). Rows of norm ≥ 1 keep the slack they had, so this only
            // ever rejects a certificate the old test accepted.
            //
            // Equality rows are cone-independent. Inequality rows are tested per
            // row when they belong to a nonnegative-orthant block (`nonneg_rows`),
            // whatever else the cone holds: gating on a whole-problem orthant flag
            // left the false verdict standing on the same model plus one unrelated
            // SOC block. The membership of an SOC/PSD/exp/power block is not a
            // per-row property: such a block is tested as a whole, scaled up to
            // its own size (a cone is closed under scaling). Without that, a
            // block with coefficients near `1e-6` passed when it was violated by
            // 2% of them, and the model was reported unbounded.
            //
            // Evaluated only once every other recession condition holds — i.e. on
            // a candidate certificate, not on every iterate — so the O(nnz) row
            // norms are not paid per iteration.
            let rows_ok = |resid: &[f64],
                           rows: &[crate::qp::Triplet],
                           m: usize,
                           tol: f64,
                           two_sided: bool,
                           mask: Option<&[bool]>| {
                let norms = crate::active_set::row_inf_norms(rows, m);
                resid
                    .iter()
                    .zip(&norms)
                    .enumerate()
                    .filter(|(i, _)| mask.is_none_or(|mk| mk.get(*i).copied().unwrap_or(false)))
                    .all(|(_, (&v, &nrm))| {
                        let v = if two_sided { v.abs() } else { v };
                        v <= tol * x_norm * nrm.min(1.0)
                    })
            };
            let blocks_ok = || {
                let blocks = &rows().1;
                if blocks.is_empty() {
                    return true;
                }
                let norms = crate::active_set::row_inf_norms(&prob.g, prob.m_ineq());
                let mut scaled = gd.clone();
                for block in blocks {
                    let size = inf_norm(&norms[block.clone()]).min(1.0);
                    if size > 0.0 {
                        scaled[block.clone()].iter_mut().for_each(|v| *v /= size);
                    }
                }
                primal_recession_ok(&scaled, ctol * x_norm)
            };
            if cd < -ctol * x_norm
                && curv_ok
                && inf_norm(&ad) <= rtol * x_norm
                && gd_ok
                && rows_ok(&ad, &prob.a, prob.m_eq(), rtol, true, None)
                && rows_ok(&gd, &prob.g, prob.m_ineq(), ctol, false, Some(&rows().0))
                && blocks_ok()
            {
                return true;
            }
        }
        false
    };
    if recession_ok(x) {
        let projected = sign_projected_direction(prob, x, &rows().0);
        if recession_ok(&projected) {
            return Some(QpStatus::DualInfeasible);
        }
    }

    None
}

/// `x` with each component that a single-coefficient row forbids set to zero.
///
/// A recession direction `d` must satisfy every row *exactly* in the limit:
/// a nonnegative-orthant inequality row `a·x_j ≤ h` with one coefficient
/// forces `a·d_j ≤ 0`, and an equality row `a·x_j = b` forces `d_j = 0`. An
/// expanded variable bound is such a row, so a column boxed on both sides has
/// no admissible component at all. The iterate the drivers pass as `d` still
/// holds its finite position in those columns; this drops it, so the
/// recession test is applied to the part of `x` that can actually run away.
fn sign_projected_direction(prob: &QpProblem, x: &[f64], nonneg_rows: &[bool]) -> Vec<f64> {
    let n = prob.n;
    // Per row: `Some((col, val))` while exactly one nonzero has been seen.
    fn singletons(rows: &[crate::qp::Triplet], m: usize) -> Vec<Option<(usize, f64)>> {
        let mut first: Vec<Option<(usize, f64)>> = vec![None; m];
        let mut count = vec![0usize; m];
        for t in rows {
            if t.row < m && t.val != 0.0 {
                count[t.row] += 1;
                first[t.row] = Some((t.col, t.val));
            }
        }
        first
            .into_iter()
            .zip(count)
            .map(|(f, c)| if c == 1 { f } else { None })
            .collect()
    }
    let mut d = x.to_vec();
    for (col, _) in singletons(&prob.a, prob.m_eq()).into_iter().flatten() {
        if col < n {
            d[col] = 0.0;
        }
    }
    for (i, s) in singletons(&prob.g, prob.m_ineq()).into_iter().enumerate() {
        if let Some((col, val)) = s {
            if col < n && nonneg_rows.get(i).copied().unwrap_or(false) && val * x[col] > 0.0 {
                d[col] = 0.0;
            }
        }
    }
    d
}

/// Minimum [`FarkasMargin::radius`] — the factor by which an approximate
/// Farkas ray must push feasible points beyond the data's own scale before
/// [`detect_infeasibility_with`] accepts it as a certificate.
///
/// Measured, not reasoned (see [`FarkasMargin`] for the quantity):
///
/// * every false certificate the ratio test issued on feasible no-box LPs
///   (the adversarial `false_infeas_lp` reproducer and 14 instances of an
///   exact-null-vector family at `‖x*‖ ~ 1e6`) had `radius` in `[0.16, 2.4]`;
/// * the smallest `radius` among the netlib-infeas models this path
///   certifies is `2.4e8` (`pang`), the rest `1e9`–`1e12`.
///
/// `1e4` is the log-midpoint of that gap. It is also the order of Clarabel's
/// *reduced* infeasibility tolerance (default `reduced_tol_infeas_rel = 5e-5`, the
/// threshold below which it will say only `AlmostPrimalInfeasible`), whose
/// test `‖Aᵀy+Gᵀz‖ < tol·|bᵀy+hᵀz|` is the same trade of residual against
/// value — ECOS (`feastol`) and SCS (`eps_infeas`) test the same ratio. The
/// certificates it gives up are on models infeasible by a relative margin of
/// `≲ 1e-12` (`|bᵀy+hᵀz|` against `|b|ᵀ|y|+|h|ᵀ|z|`), where a feasible twin
/// differing in the 13th digit of the data is indistinguishable; on the IPM
/// those now end `DualInfeasible`/`NumericalFailure`/`IterationLimit` (the
/// active-set engine, which shares this threshold, can also end `Optimal`
/// there, at a point violating no row beyond rounding).
pub(crate) const FARKAS_MARGIN_MIN: f64 = 1e4;

/// How decisively an approximate Farkas pair `(y, z)` excludes feasible
/// points, measured against the scale of the rows it combines.
///
/// For any feasible `x`, `qᵀx ≤ β` with `q = Aᵀy + Gᵀz`, `β = bᵀy + hᵀz < 0`,
/// so `‖x‖₁ ≥ |β| / ‖q‖∞`: a ray with `q ≠ 0` proves only that no feasible
/// point lies *within that radius*. The absolute tests in
/// [`detect_infeasibility_with`] (`β < −1e-7·‖(y,z)‖`,
/// `‖q‖ ≤ 1e-10·‖(y,z)‖`) put the radius at `≥ 1e3` in absolute units —
/// meaningless for a model whose data, and whose feasible points, live at
/// `1e6`. The `false_infeas_lp` reproducer (m = n = 18, no bounds) is exactly
/// that: `β/‖z‖ = −1.9e-5`, `‖q‖ = 5.5e-12`, radius `3.4e6`, and an exact
/// rational solve finds a feasible point at `‖x‖∞ ≈ 1.1e9`.
///
/// Both quantities are made relative to the magnitudes they cancel from:
///
/// * `rho_h = |bᵀy + hᵀz| / (|b|ᵀ|y| + |h|ᵀ|z|)` — the fraction of the
///   right-hand side that survives in the Farkas value;
/// * `rho_g = ‖Aᵀy + Gᵀz‖∞ / ‖|A|ᵀ|y| + |G|ᵀ|z|‖∞` — the fraction of the
///   column magnitudes that survives in the residual.
///
/// With `s = (|b|ᵀ|y| + |h|ᵀ|z|) / ‖|A|ᵀ|y| + |G|ᵀ|z|‖∞` — the size of `x`
/// at which the combined rows' left-hand sides reach their right-hand sides,
/// the data's natural scale — the exclusion radius is exactly
/// `|β|/‖q‖∞ = (rho_h / rho_g) · s`. So [`radius`](Self::radius)
/// `= rho_h/rho_g` is the radius in units of the data's own scale, and
/// requiring it `≥ FARKAS_MARGIN_MIN` says "no feasible point within
/// `FARKAS_MARGIN_MIN` times the scale this model is written at". It is
/// invariant to scaling any row (with its multiplier) and to scaling `x`.
///
/// It is not a proof, and no finite threshold is: a feasible model whose
/// feasible points sit beyond `FARKAS_MARGIN_MIN · s` (rows nearly
/// dependent to `1e-10` and beyond) still yields a ray that passes. The
/// threshold moves the boundary from an absolute `1e3` to a data-relative
/// `1e4·s`; `dev-notes/known-limitations.md` records the remainder.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FarkasMargin {
    /// `|bᵀy + hᵀz| / (|b|ᵀ|y| + |h|ᵀ|z|)`, in `[0, 1]` up to rounding.
    pub rho_h: f64,
    /// `‖Aᵀy + Gᵀz‖∞ / ‖|A|ᵀ|y| + |G|ᵀ|z|‖∞`, in `[0, 1]` up to rounding;
    /// `0` for an exact ray.
    pub rho_g: f64,
}

impl FarkasMargin {
    /// `rho_h / rho_g`: the exclusion radius in units of the data scale
    /// (`+∞` for an exact ray with a non-zero value).
    pub(crate) fn radius(&self) -> f64 {
        if self.rho_g == 0.0 {
            if self.rho_h > 0.0 { f64::INFINITY } else { 0.0 }
        } else {
            self.rho_h / self.rho_g
        }
    }

    /// The radius clears [`FARKAS_MARGIN_MIN`]. NaN (no column magnitude at
    /// all, so nothing to measure against) is not decisive.
    pub(crate) fn decisive(&self) -> bool {
        self.radius() >= FARKAS_MARGIN_MIN
    }
}

/// Compute [`FarkasMargin`] for the pair `(y, z)` on `prob`. `z` is used as
/// given (the caller has already checked it lies in the dual cone); the
/// absolute values make the measure cone-agnostic.
pub(crate) fn farkas_margin(prob: &QpProblem, y: &[f64], z: &[f64]) -> FarkasMargin {
    let n = prob.n;
    let mut q = vec![0.0; n];
    prob.at_mul(y, &mut q);
    prob.gt_mul(z, &mut q);
    let beta = dot(&prob.b, y) + dot(&prob.h, z);
    FarkasMargin::new(
        beta.abs(),
        farkas_rhs_magnitude(prob, y, z),
        inf_norm(&q),
        inf_norm(&farkas_column_magnitudes(prob, y, z)),
    )
}

impl FarkasMargin {
    /// Build from the raw pieces: the value margin `gap > 0` and the sum of
    /// absolute terms it was formed from, the residual `‖q‖∞` the margin has
    /// to overcome and the column magnitudes `‖|A|ᵀ|y| + |G|ᵀ|z|‖∞`. Shared
    /// with the active-set certifier, whose margin is `L − v` rather than
    /// `|β|` (see `active_set::certifies_primal_infeasible`).
    pub(crate) fn new(gap: f64, gap_scale: f64, resid: f64, mag: f64) -> Self {
        let rho_g = if resid == 0.0 {
            0.0
        } else if mag > 0.0 {
            resid / mag
        } else {
            f64::NAN
        };
        let rho_h = if gap_scale > 0.0 {
            gap / gap_scale
        } else {
            0.0
        };
        FarkasMargin { rho_h, rho_g }
    }
}

/// `|b|ᵀ|y| + |h|ᵀ|z|`: the magnitudes `bᵀy + hᵀz` cancels from.
pub(crate) fn farkas_rhs_magnitude(prob: &QpProblem, y: &[f64], z: &[f64]) -> f64 {
    prob.b
        .iter()
        .zip(y)
        .map(|(b, y)| (b * y).abs())
        .sum::<f64>()
        + prob
            .h
            .iter()
            .zip(z)
            .map(|(h, z)| (h * z).abs())
            .sum::<f64>()
}

/// `|A|ᵀ|y| + |G|ᵀ|z|`, per column: the magnitudes `Aᵀy + Gᵀz` cancels from.
pub(crate) fn farkas_column_magnitudes(prob: &QpProblem, y: &[f64], z: &[f64]) -> Vec<f64> {
    let mut mag = vec![0.0; prob.n];
    for t in &prob.a {
        mag[t.col] += (t.val * y[t.row]).abs();
    }
    for t in &prob.g {
        mag[t.col] += (t.val * z[t.row]).abs();
    }
    mag
}

/// Prove primal infeasibility from a Farkas pair `(y, z)` and the variable
/// box, with rounding accounted for — an exact test, not a tolerance.
///
/// For any `x` with `Ax = b`, `Gx ≤ h` and `z ≥ 0`,
/// `rᵀx = yᵀAx + zᵀGx ≤ bᵀy + hᵀz =: β`, where `r = Aᵀy + Gᵀz`. So if
/// `min { rᵀx : x ∈ box } > β`, no feasible `x` exists. The box is the
/// declared `lb/ub` intersected with every singleton row of `G` (on an
/// orthant a singleton row *is* a bound; `solve_qp_ipm` expands the box into
/// exactly such rows). `z` is clipped to `z⁺ = max(z, 0)` first, so the
/// inequality holds without a cone tolerance.
///
/// Why it exists: the ratio test in [`detect_infeasibility_with`] wants
/// `β < −infeas_tol·‖(y,z)‖∞`. That margin is what keeps a feasible
/// large-`‖x*‖` model (POWELL20) from being certified off an approximate ray,
/// but it also rejects a converged, machine-precision ray when the model is
/// infeasible by a margin that is small relative to its multipliers. On
/// MIPLIB 2017 Infeas `cmflsp50-24-8-8` the IPM reached `‖r‖ ≈ 2e-16·‖(y,z)‖`
/// with `β ≈ −6.4e-9·‖(y,z)‖`, and then iterated on that same ray to the
/// iteration limit (KKT error 1e115) and a 3-minute NLP fallback. Over the
/// box `min rᵀx ≈ −6e-10` against `β ≈ −1.1e-4`: a proof by five orders.
/// POWELL20 cannot pass this way, because a feasible point lies in its box.
///
/// Rounding: `β` and each `rⱼ` are dot products, each perturbed by at most
/// `γ_L·Σ|terms|` (`γ_L = L·ε/(1−L·ε)`, `L` the length); the bound check
/// widens the box by a few ulps; and the final sum adds its own `γ_n` term.
/// Every slack is charged *against* the proof, so a borderline ray is
/// rejected rather than accepted. An infinite bound on a column with a
/// non-zero (or uncertain) `rⱼ` makes the minimum `−∞`: no proof.
pub(crate) fn farkas_box_proof(prob: &QpProblem, y: &[f64], z: &[f64]) -> bool {
    let n = prob.n;
    let eps = f64::EPSILON;
    let gamma = |len: usize| {
        let le = (len as f64 + 2.0) * eps;
        le / (1.0 - le)
    };
    let zp: Vec<f64> = z.iter().map(|&v| v.max(0.0)).collect();

    // β = bᵀy + hᵀz⁺ and an upper bound on its rounding error.
    let beta = dot(&prob.b, y) + dot(&prob.h, &zp);
    let beta_mag: f64 = prob
        .b
        .iter()
        .zip(y)
        .map(|(b, y)| (b * y).abs())
        .sum::<f64>()
        + prob
            .h
            .iter()
            .zip(&zp)
            .map(|(h, z)| (h * z).abs())
            .sum::<f64>();
    let beta_hi = beta + gamma(prob.b.len() + prob.h.len()) * beta_mag;
    // NaN anywhere in the data makes this no proof.
    if beta_hi.is_nan() || beta_hi >= 0.0 {
        return false;
    }

    // r = Aᵀy + Gᵀz⁺, with per-column magnitude and term count for its error.
    let mut r = vec![0.0; n];
    prob.at_mul(y, &mut r);
    prob.gt_mul(&zp, &mut r);
    let mut mag = vec![0.0; n];
    let mut len = vec![0usize; n];
    for t in &prob.a {
        mag[t.col] += (t.val * y[t.row]).abs();
        len[t.col] += 1;
    }
    for t in &prob.g {
        mag[t.col] += (t.val * zp[t.row]).abs();
        len[t.col] += 1;
    }

    // The box: declared bounds, tightened by singleton rows of G.
    let mut lo: Vec<f64> = (0..n).map(|j| prob.lb_of(j)).collect();
    let mut hi: Vec<f64> = (0..n).map(|j| prob.ub_of(j)).collect();
    // Per row: `Some((col, coeff))` while it touches one column, `None` after.
    let mut single: Vec<Option<Option<(usize, f64)>>> = vec![Some(None); prob.m_ineq()];
    for t in &prob.g {
        if t.val == 0.0 {
            continue;
        }
        single[t.row] = match single[t.row] {
            Some(None) => Some(Some((t.col, t.val))),
            Some(Some((c, v))) if c == t.col => Some(Some((c, v + t.val))),
            _ => None,
        };
    }
    for (row, entry) in single.iter().enumerate() {
        if let Some(Some((col, a))) = *entry {
            if a == 0.0 {
                continue;
            }
            // a·x ≤ h. Widen the quotient by a few ulps so rounding in the
            // division can only loosen the box.
            let q = prob.h[row] / a;
            let q = if a > 0.0 {
                q + 4.0 * eps * q.abs()
            } else {
                q - 4.0 * eps * q.abs()
            };
            if a > 0.0 {
                hi[col] = hi[col].min(q);
            } else {
                lo[col] = lo[col].max(q);
            }
        }
    }

    // Lower bound on min over the box of rᵀx, with every rⱼ ranging over
    // [rⱼ − eⱼ, rⱼ + eⱼ].
    let mut lower = 0.0;
    let mut lower_mag = 0.0;
    for j in 0..n {
        let e = gamma(len[j]) * mag[j];
        let (rl, rh) = (r[j] - e, r[j] + e);
        if rl == 0.0 && rh == 0.0 {
            continue;
        }
        // min over x ∈ [lo, hi], ρ ∈ [rl, rh] of ρ·x is attained at a corner.
        let mut m = f64::INFINITY;
        for &rho in &[rl, rh] {
            for &xv in &[lo[j], hi[j]] {
                let p = if rho == 0.0 { 0.0 } else { rho * xv };
                m = m.min(p);
            }
        }
        if !m.is_finite() || lo[j] > hi[j] {
            // `lo > hi` would itself be an infeasibility, but it is the
            // presolve's and the box screen's to report, not this test's.
            return false;
        }
        lower += m;
        lower_mag += m.abs();
    }
    let lower_lo = lower - gamma(n) * lower_mag;
    lower_lo > beta_hi
}

#[cfg(test)]
mod farkas_box_proof_tests {
    //! [`farkas_box_proof`]: each branch of the rule gets its own fixture —
    //! the weak-but-exact ray it exists to accept, a feasible model, a free
    //! column that leaves `min rᵀx = −∞`, and a conflict at rounding level
    //! that must be charged against the proof rather than accepted.
    use super::{QpOptions, QpProblem, QpStatus, detect_infeasibility, farkas_box_proof};
    use crate::qp::Triplet;

    /// `−x0 − x1 ≤ h0` with `x0, x1 ∈ [0, 1]` as singleton rows (the shape
    /// `solve_qp_ipm` hands the drivers: rows 1–4 are `x0 ≤ 1`, `x1 ≤ 1`,
    /// `−x0 ≤ 0`, `−x1 ≤ 0`). Infeasible iff `−h0 > 2`.
    fn two_var(h0: f64) -> QpProblem {
        QpProblem {
            n: 2,
            p_lower: vec![],
            c: vec![1.0, 1.0],
            a: vec![],
            b: vec![],
            g: vec![
                Triplet::new(0, 0, -1.0),
                Triplet::new(0, 1, -1.0),
                Triplet::new(1, 0, 1.0),
                Triplet::new(2, 1, 1.0),
                Triplet::new(3, 0, -1.0),
                Triplet::new(4, 1, -1.0),
            ],
            h: vec![h0, 1.0, 1.0, 0.0, 0.0],
            lb: vec![],
            ub: vec![],
        }
    }

    /// The Farkas ray of `two_var`: the coupling row plus both upper bounds.
    const RAY: [f64; 5] = [1.0, 1.0, 1.0, 0.0, 0.0];

    #[test]
    fn weak_exact_ray_is_proved_by_the_box() {
        // Infeasible by 1e-8: `x0 + x1 ≥ 2 + 1e-8` against `x0, x1 ≤ 1`.
        // The ray has `r = 0` exactly and `β = −1e-8` — inside the ratio
        // test's `infeas_tol·‖z‖ = 1e-7` margin, so only the box proof can
        // certify it.
        let prob = two_var(-(2.0 + 1e-8));
        let (x, y, z) = (vec![0.0, 0.0], vec![], RAY.to_vec());
        let beta: f64 = prob.h.iter().zip(&z).map(|(h, z)| h * z).sum();
        assert!(
            beta > -QpOptions::default().infeas_tol,
            "the ratio test must not be the one that fires"
        );
        assert!(farkas_box_proof(&prob, &y, &z));
        assert_eq!(
            detect_infeasibility(&prob, &x, &y, &z, &QpOptions::default()),
            Some(QpStatus::PrimalInfeasible)
        );
    }

    #[test]
    fn a_feasible_model_is_never_proved_infeasible() {
        // `x0 + x1 ≥ 2 − 1e-8` with both `≤ 1`: feasible. Same ray, β > 0.
        let prob = two_var(-(2.0 - 1e-8));
        assert!(!farkas_box_proof(&prob, &[], &RAY));
        // A ray with a non-zero residual whose box minimum sits below β:
        // `z = e₀` gives `r = (−1, −1)`, `β = −2 + 1e-8`, box minimum `−2`.
        assert!(!farkas_box_proof(&prob, &[], &[1.0, 0.0, 0.0, 0.0, 0.0]));
        assert_eq!(
            detect_infeasibility(&prob, &[0.0, 0.0], &[], &RAY, &QpOptions::default()),
            None
        );
    }

    #[test]
    fn an_unbounded_column_with_residual_blocks_the_proof() {
        // `−x0 − x1 ≤ −2`, `x0 ≤ 1`, x1 free: feasible (x1 = 1). The
        // candidate `z = (1, 1)` has `β = −1` but `r = (0, −1)` on a free
        // column, so `min rᵀx = −∞`.
        let prob = QpProblem {
            n: 2,
            p_lower: vec![],
            c: vec![0.0, 0.0],
            a: vec![],
            b: vec![],
            g: vec![
                Triplet::new(0, 0, -1.0),
                Triplet::new(0, 1, -1.0),
                Triplet::new(1, 0, 1.0),
            ],
            h: vec![-2.0, 1.0],
            lb: vec![],
            ub: vec![],
        };
        assert!(!farkas_box_proof(&prob, &[], &[1.0, 1.0]));
    }

    #[test]
    fn a_rounding_level_conflict_is_not_a_proof() {
        // `x0 + x1 ≥ 2 + 2ε` against both `≤ 1`: infeasible in exact
        // arithmetic, but `β = −2ε` is inside the rounding error of the dot
        // product that computed it. The error bound is charged against the
        // proof.
        let prob = two_var(-(2.0 + 2.0 * f64::EPSILON));
        assert!(!farkas_box_proof(&prob, &[], &RAY));
    }

    #[test]
    fn declared_bounds_count_as_box() {
        // The box on `lb/ub` instead of in `G`: `−x0 − x1 ≤ −(2 + 1e-6)`,
        // `x ∈ [−10, 1]²`. The ray is `z = 1` on the one row: `r = (−1, −1)`,
        // `β = −(2 + 1e-6)`, and over the box `min rᵀx = −2 > β`.
        let prob = QpProblem {
            n: 2,
            p_lower: vec![],
            c: vec![1.0, 1.0],
            a: vec![],
            b: vec![],
            g: vec![Triplet::new(0, 0, -1.0), Triplet::new(0, 1, -1.0)],
            h: vec![-(2.0 + 1e-6)],
            lb: vec![-10.0, -10.0],
            ub: vec![1.0, 1.0],
        };
        assert!(farkas_box_proof(&prob, &[], &[1.0]));
    }
}

#[cfg(test)]
mod adaptive_tau_tests {
    //! The Mehrotra tail of gh #417: `τ = clamp(1 − μ, tau, tau_max)`.
    use super::{QpOptions, TAU_CEIL, adaptive_tau};

    #[test]
    fn tau_rises_toward_one_as_mu_falls() {
        let opts = QpOptions::default();
        // Far out (large μ) the static τ still governs: no change to the
        // early iterations, which is where the damping earns its keep.
        assert_eq!(adaptive_tau(1.0, &opts), opts.tau);
        assert_eq!(adaptive_tau(0.5, &opts), opts.tau);
        // The rule engages once 1 − μ clears the floor, and is monotone.
        assert!(adaptive_tau(1e-2, &opts) > opts.tau);
        assert!(adaptive_tau(1e-6, &opts) > adaptive_tau(1e-2, &opts));
        // Always strictly inside (0, 1): a step landing exactly on the
        // boundary would divide by a zero `zᵢ` next iteration.
        for mu in [1e-9, 1e-14, 0.0] {
            let t = adaptive_tau(mu, &opts);
            assert!(t < 1.0 && t >= opts.tau, "τ({mu:e}) = {t}");
        }
        assert_eq!(adaptive_tau(0.0, &opts), TAU_CEIL);
    }

    #[test]
    fn tau_max_equal_to_tau_restores_the_static_rule() {
        let opts = QpOptions {
            tau_max: 0.95,
            ..QpOptions::default()
        };
        assert_eq!(opts.tau, 0.95);
        for mu in [10.0, 1.0, 1e-3, 1e-12, 0.0] {
            assert_eq!(adaptive_tau(mu, &opts), 0.95, "μ = {mu:e}");
        }
        // An intermediate ceiling caps the tail where the caller asks it to.
        let capped = QpOptions {
            tau_max: 0.999,
            ..QpOptions::default()
        };
        assert_eq!(adaptive_tau(1e-12, &capped), 0.999);
        // Below the ceiling the rule is untouched: τ = 1 − μ.
        assert!((adaptive_tau(0.005, &capped) - 0.995).abs() < 1e-15);
    }

    /// An inverted pair is not a panic and not a τ below the floor: the
    /// floor wins. (`f64::clamp` panics outright when `min > max`.)
    #[test]
    fn an_inverted_tau_pair_falls_back_to_the_floor() {
        let opts = QpOptions {
            tau: 0.99,
            tau_max: 0.5,
            ..QpOptions::default()
        };
        for mu in [1.0, 1e-3, 1e-12] {
            assert_eq!(adaptive_tau(mu, &opts), 0.99, "μ = {mu:e}");
        }
    }
}

#[cfg(test)]
mod detect_infeasibility_tests {
    //! H7 regression: the dual-infeasibility recession test must validate
    //! `−Gd ∈ K`, not componentwise `Gd ≤ 0`. These call the `pub(crate)`
    //! detectors directly with crafted recession directions.
    use super::{detect_infeasibility, detect_infeasibility_cone, farkas_margin};
    use crate::QpOptions;
    use crate::cones::{CompositeCone, ConeSpec};
    use crate::qp::{QpProblem, QpStatus, Triplet};

    /// leo2 (MIPLIB relaxation): a free epigraph column `x₀` tied by one
    /// equality to a column boxed in `[0, 1]` (bounds as expanded G rows).
    /// The iterate `(−1e5, 1e-3)` passes the ‖x‖-relative slacks, but a boxed
    /// column has no recession component: with `d₁ = 0` the equality reads
    /// `d₀ = 0`, so no ray exists and the LP is bounded.
    fn leo2_shape(tied: bool) -> QpProblem {
        QpProblem {
            n: 2,
            p_lower: vec![],
            c: vec![1.0, 0.0],
            a: if tied {
                vec![Triplet::new(0, 0, 1.0), Triplet::new(0, 1, 1e8)]
            } else {
                vec![]
            },
            b: if tied { vec![0.0] } else { vec![] },
            g: vec![Triplet::new(0, 1, -1.0), Triplet::new(1, 1, 1.0)],
            h: vec![0.0, 1.0],
            lb: vec![],
            ub: vec![],
        }
    }

    #[test]
    fn leo2_boxed_offset_is_not_a_ray() {
        let prob = leo2_shape(true);
        let x = [-1e5, 1e-3];
        let opts = QpOptions::default();
        assert_eq!(
            detect_infeasibility(&prob, &x, &[0.0], &[0.0; 2], &opts),
            None
        );
    }

    /// Other branch: the free column is untied, so `(−1, 0)` is a genuine
    /// recession ray and the projected direction must still certify.
    #[test]
    fn leo2_untied_free_column_is_a_ray() {
        let prob = leo2_shape(false);
        let x = [-1e5, 1e-3];
        let opts = QpOptions::default();
        assert_eq!(
            detect_infeasibility(&prob, &x, &[], &[0.0; 2], &opts),
            Some(QpStatus::DualInfeasible)
        );
    }

    /// gh#1143 with an unrelated SOC block: rows 0–2 are the issue's orthant
    /// rows (`σ·1e-14·x₀ ≤ σ·(−1)`, `−x₀ ≤ 0`, `−x₁ ≤ 0`), rows 3–4 put
    /// `(1, x₂)` in an SOC. The ray `d = (297, 420, 0)` — the HSDE iterate that
    /// was certified — has `−Gd = 0` on the SOC block.
    fn issue1143_mixed(sign: f64) -> (QpProblem, CompositeCone) {
        let prob = QpProblem {
            n: 3,
            p_lower: vec![],
            c: vec![-3.0, 2.0, 0.0],
            a: vec![],
            b: vec![],
            g: vec![
                Triplet::new(0, 0, sign * 1e-14),
                Triplet::new(1, 0, -1.0),
                Triplet::new(2, 1, -1.0),
                Triplet::new(4, 2, -1.0),
            ],
            h: vec![-sign, 0.0, 0.0, 1.0, 0.0],
            lb: vec![],
            ub: vec![],
        };
        let cone = CompositeCone::from_specs(&[ConeSpec::Nonneg(3), ConeSpec::SecondOrder(2)]);
        (prob, cone)
    }

    /// The per-row slack reaches the orthant rows of a *mixed* cone: gating
    /// it on `cone.is_orthant()` left this ray certified (review of gh#1144).
    #[test]
    fn issue1143_mixed_cone_orthant_row_violated_is_not_a_ray() {
        let (prob, cone) = issue1143_mixed(1.0);
        let d = [297.0, 420.0, 0.0];
        let opts = QpOptions::default();
        assert_eq!(
            detect_infeasibility_cone(&prob, &d, &[], &[0.0; 5], &opts, &cone),
            None,
        );
    }

    /// Other branch: the tiny row is *satisfied* by the ray (`−1e-14·x₀ ≤ 1`),
    /// so `d` is a genuine recession direction and must still certify.
    #[test]
    fn issue1143_mixed_cone_orthant_row_satisfied_is_a_ray() {
        let (prob, cone) = issue1143_mixed(-1.0);
        let d = [297.0, 420.0, 0.0];
        let opts = QpOptions::default();
        assert_eq!(
            detect_infeasibility_cone(&prob, &d, &[], &[0.0; 5], &opts, &cone),
            Some(QpStatus::DualInfeasible),
        );
    }

    /// `min −x₀` with the single SOC row block `Gx ⪯_{SOC} h`,
    /// `G = [[−0.1], [−0.5]]`. Recession direction `d = (1)` gives
    /// `Gd = (−0.1, −0.5)`: componentwise `≤ 0` (the OLD test passes) but
    /// `−Gd = (0.1, 0.5)` has `0.1 < ‖0.5‖`, so `−Gd ∉ SOC` — the direction
    /// is NOT a genuine recession ray. The cone-aware detector must return
    /// `None`; the orthant default (wrongly) returns `DualInfeasible`,
    /// demonstrating the bug.
    fn soc_false_recession_problem() -> QpProblem {
        QpProblem {
            n: 1,
            p_lower: vec![],
            c: vec![-1.0], // cᵀd = −1 < 0
            a: vec![],
            b: vec![],
            g: vec![
                Triplet::new(0, 0, -0.1), // (Gd)₀ = −0.1
                Triplet::new(1, 0, -0.5), // (Gd)₁ = −0.5
            ],
            h: vec![0.0, 0.0],
            lb: vec![],
            ub: vec![],
        }
    }

    /// gh #273 — a strictly convex QP must never be certified unbounded just
    /// because its Hessian is numerically small.
    ///
    /// `min -x + x²/(2M)  s.t.  x ≥ 0` has the unique minimum `x* = M`,
    /// `f* = -M/2`, for every finite `M > 0`. The old recession test compared
    /// `‖Pd‖ ≤ rtol·‖d‖`; since `‖Pd‖ = ‖P‖·‖d‖` for a scalar `P`, `‖d‖`
    /// cancelled and the test reduced to `‖P‖ ≤ rtol`. So every `M ≥ 1/rtol`
    /// (i.e. `P ≤ 1e-10`) read as unbounded. The bound is now scaled by `‖P‖`,
    /// making it a genuine relative nullspace test.
    #[test]
    fn tiny_hessian_is_not_a_recession_direction() {
        let opts = QpOptions::default();
        let y: [f64; 0] = [];
        let z: [f64; 0] = [];
        // P far below FARKAS_RESID_TOL (1e-10) in every case.
        for p_val in [1e-10, 1e-12, 1e-16] {
            let prob = QpProblem {
                n: 1,
                p_lower: vec![Triplet::new(0, 0, p_val)],
                c: vec![-1.0],
                a: vec![],
                b: vec![],
                g: vec![],
                h: vec![],
                lb: vec![0.0],
                ub: vec![f64::INFINITY],
            };
            let x = [1.0]; // candidate recession direction
            assert_eq!(
                detect_infeasibility(&prob, &x, &y, &z, &opts),
                None,
                "P = {p_val:e} is strictly positive, so d = 1 is NOT a recession \
                 direction and the QP is bounded below; certifying unboundedness \
                 here returns a wrong answer for a problem with a finite optimum"
            );
        }
    }

    /// The complement of the test above: a genuinely singular `P` with the
    /// direction lying in its nullspace must still certify unboundedness, so
    /// the #273 fix introduces no false negative.
    ///
    /// `min ½x₀² - x₁  s.t.  x ≥ 0` with `P = diag(1, 0)`: `d = (0, 1)` has
    /// `Pd = 0` exactly and `cᵀd = -1 < 0`.
    #[test]
    fn singular_hessian_nullspace_direction_is_still_dual_infeasible() {
        let prob = QpProblem {
            n: 2,
            p_lower: vec![Triplet::new(0, 0, 1.0)], // P = diag(1, 0)
            c: vec![0.0, -1.0],
            a: vec![],
            b: vec![],
            g: vec![],
            h: vec![],
            lb: vec![0.0, 0.0],
            ub: vec![f64::INFINITY, f64::INFINITY],
        };
        let opts = QpOptions::default();
        let x = [0.0, 1.0]; // in null(P)
        let y: [f64; 0] = [];
        let z: [f64; 0] = [];
        assert_eq!(
            detect_infeasibility(&prob, &x, &y, &z, &opts),
            Some(QpStatus::DualInfeasible),
            "d = (0,1) is exactly in null(P) with c'd < 0 — a genuine recession \
             ray that must still be detected"
        );
    }

    /// gh #293 — the mixed-scale regression the normalized-curvature test
    /// exists for. `P = diag(1e6, 1e-12)`, and the tiny-curvature descent ray
    /// `d = (0, 1)` has genuine curvature `dᵀPd = 1e-12 > 0`, so per-unit
    /// curvature `dᵀPd/‖d‖² = 1e-12` — a bounded direction (`f* = −5e11`), NOT a
    /// recession. The pre-#293 `‖Pd‖ ≤ rtol·‖d‖·max|P|` test read `1e-12 ≤
    /// 1e-16·1e6 = 1e-10` and falsely certified `DualInfeasible`; the
    /// normalized-curvature test rejects it because `1e-12 ≫ RECESSION_CURV_TOL`.
    #[test]
    fn mixed_scale_tiny_curvature_direction_is_not_a_recession() {
        let opts = QpOptions::default();
        let y: [f64; 0] = [];
        let z: [f64; 0] = [];
        // Vary the *small* eigenvalue across the whole "looks tiny relative to
        // ‖P‖ = 1e6" band. Every one has positive curvature along d, so none is
        // a recession ray; all must return None. The genuine null block (0.0)
        // is covered by `singular_hessian_nullspace_direction_is_still_dual…`.
        for small in [1e-8, 1e-12, 1e-16, 1e-19] {
            let prob = QpProblem {
                n: 2,
                p_lower: vec![Triplet::new(0, 0, 1e6), Triplet::new(1, 1, small)],
                c: vec![0.0, -1.0],
                a: vec![],
                b: vec![],
                g: vec![],
                h: vec![],
                lb: vec![0.0, 0.0],
                ub: vec![f64::INFINITY, f64::INFINITY],
            };
            let x = [0.0, 1.0]; // descent ray; dᵀPd = small > 0
            assert_eq!(
                detect_infeasibility(&prob, &x, &y, &z, &opts),
                None,
                "P = diag(1e6, {small:e}): d = (0,1) has positive curvature \
                 dᵀPd = {small:e} (bounded below), certifying it unbounded is a \
                 wrong answer regardless of how small that curvature is next to \
                 max|P| = 1e6"
            );
        }
    }

    /// An LP (`P` empty) must be unaffected: `dᵀPd` is exactly zero, so the
    /// normalized curvature is `0 ≤ RECESSION_CURV_TOL` and genuine LP
    /// unboundedness is still certified.
    #[test]
    fn empty_hessian_lp_unboundedness_unaffected() {
        let prob = QpProblem {
            n: 1,
            p_lower: vec![],
            c: vec![-1.0],
            a: vec![],
            b: vec![],
            g: vec![],
            h: vec![],
            lb: vec![0.0],
            ub: vec![f64::INFINITY],
        };
        let opts = QpOptions::default();
        let x = [1.0];
        let y: [f64; 0] = [];
        let z: [f64; 0] = [];
        assert_eq!(
            detect_infeasibility(&prob, &x, &y, &z, &opts),
            Some(QpStatus::DualInfeasible),
            "an LP with no Hessian is unbounded along d = 1; dᵀPd = 0 must \
             certify (normalized curvature 0 ≤ RECESSION_CURV_TOL)"
        );
    }

    #[test]
    fn soc_recession_not_in_cone_is_not_dual_infeasible() {
        let prob = soc_false_recession_problem();
        let opts = QpOptions::default();
        let x = [1.0]; // recession direction d
        let y: [f64; 0] = [];
        let z = [0.0, 0.0];

        // The bug: orthant/componentwise test accepts the bogus direction.
        let componentwise = detect_infeasibility(&prob, &x, &y, &z, &opts);
        assert_eq!(
            componentwise,
            Some(QpStatus::DualInfeasible),
            "componentwise test should (wrongly) accept −Gd=(0.1,0.5) as recession"
        );

        // The fix: cone-aware test rejects it (−Gd ∉ SOC).
        let cone = CompositeCone::from_specs(&[ConeSpec::SecondOrder(2)]);
        let cone_aware = detect_infeasibility_cone(&prob, &x, &y, &z, &opts, &cone);
        assert_eq!(
            cone_aware, None,
            "cone-aware test must reject −Gd=(0.1,0.5): not in SOC, so no \
             verified unboundedness certificate"
        );
    }

    /// A genuine SOC recession: `G = [[−1.0], [0.0]]`, `d = (1)` gives
    /// `Gd = (−1, 0)`, `−Gd = (1, 0)` with `1 ≥ ‖0‖` ⇒ `−Gd ∈ SOC`. The
    /// cone-aware detector must still report `DualInfeasible` (no false
    /// negative from the fix).
    #[test]
    fn soc_genuine_recession_still_dual_infeasible() {
        let prob = QpProblem {
            n: 1,
            p_lower: vec![],
            c: vec![-1.0],
            a: vec![],
            b: vec![],
            g: vec![Triplet::new(0, 0, -1.0), Triplet::new(1, 0, 0.0)],
            h: vec![0.0, 0.0],
            lb: vec![],
            ub: vec![],
        };
        let opts = QpOptions::default();
        let x = [1.0];
        let y: [f64; 0] = [];
        let z = [0.0, 0.0];
        let cone = CompositeCone::from_specs(&[ConeSpec::SecondOrder(2)]);
        assert_eq!(
            detect_infeasibility_cone(&prob, &x, &y, &z, &opts, &cone),
            Some(QpStatus::DualInfeasible),
            "−Gd=(1,0) IS in the SOC ⇒ genuine recession ray"
        );
    }

    /// Orthant LP unboundedness still detected by the cone-aware path
    /// (Nonneg cone), confirming the closure is consistent with the old
    /// componentwise behavior for the orthant.
    #[test]
    fn orthant_unbounded_lp_detected_both_paths() {
        // min −x₀ s.t. −x₀ ≤ 0 (x₀ ≥ 0). d=(1): Gd=(−1) ≤ 0, −Gd=(1) ≥ 0.
        let prob = QpProblem {
            n: 1,
            p_lower: vec![],
            c: vec![-1.0],
            a: vec![],
            b: vec![],
            g: vec![Triplet::new(0, 0, -1.0)],
            h: vec![0.0],
            lb: vec![],
            ub: vec![],
        };
        let opts = QpOptions::default();
        let x = [1.0];
        let y: [f64; 0] = [];
        let z = [0.0];
        assert_eq!(
            detect_infeasibility(&prob, &x, &y, &z, &opts),
            Some(QpStatus::DualInfeasible)
        );
        let cone = CompositeCone::from_specs(&[ConeSpec::Nonneg(1)]);
        assert_eq!(
            detect_infeasibility_cone(&prob, &x, &y, &z, &opts, &cone),
            Some(QpStatus::DualInfeasible)
        );
    }

    /// POWELL20 regression: a Farkas pair `(y,z)` whose certificate *value*
    /// is strongly negative (`hᵀz = −1`) and whose `z` is in the dual cone,
    /// but whose residual `‖Gᵀz‖ = 7.5e-8` sits in the danger zone *between*
    /// `FARKAS_RESID_TOL` (1e-10) and `infeas_tol` (1e-7) — exactly the
    /// spurious near-certificate a feasible large-`‖x*‖` QP (POWELL20)
    /// produces. The OLD code (residual bound = `infeas_tol·dual_norm`)
    /// accepted it and declared the feasible problem primal-infeasible; the
    /// tightened residual bound must reject it (`None`).
    #[test]
    fn spurious_farkas_with_residual_floor_is_not_infeasible() {
        // n=1 inequality-only LP. z=[1] ⇒ dual_norm=1, cert=hᵀz=−1,
        // resid=Gᵀz=[7.5e-8] (the POWELL20 floor).
        let prob = QpProblem {
            n: 1,
            p_lower: vec![],
            c: vec![0.0],
            a: vec![],
            b: vec![],
            g: vec![Triplet::new(0, 0, 7.5e-8)],
            h: vec![-1.0],
            lb: vec![],
            ub: vec![],
        };
        let opts = QpOptions::default();
        let x = [0.0]; // no recession direction ⇒ dual-infeasibility branch inert
        let y: [f64; 0] = [];
        let z = [1.0];
        assert_eq!(
            detect_infeasibility(&prob, &x, &y, &z, &opts),
            None,
            "residual 7.5e-8 (between FARKAS_RESID_TOL and infeas_tol) is a \
             feasibility floor, not a certificate — must not report infeasible"
        );

        // The same structure with residual 1e-12 (≪ FARKAS_RESID_TOL) passes
        // both absolute tests — and is *still feasible*: `1e-12·x ≤ −1` holds
        // at `x = −1e12`. This used to be asserted as a "genuine certificate";
        // it is the false-infeasibility pattern of `false_infeas_lp`. The ray
        // combines one row, so nothing cancels: `rho_h = rho_g = 1` and the
        // exclusion radius is `1×` the data scale `|h|/|G| = 1e12` — exactly
        // where the feasible points start.
        let tight = QpProblem {
            g: vec![Triplet::new(0, 0, 1e-12)],
            ..prob
        };
        assert_eq!(
            detect_infeasibility(&tight, &x, &y, &z, &opts),
            None,
            "1e-12·x ≤ −1 is feasible (x = −1e12); a ray that only excludes \
             |x| < 1e12 must not certify it"
        );
    }

    /// `rows`: `g·(x0 + x1) ≤ −1`, `−g·(x0 + (1−eps)·x1) ≤ 0` (no bounds).
    /// For `eps > 0` it is feasible (`x1 ≤ −1/(g·eps)`); for `eps = 0` it is
    /// infeasible (the rows sum to `0 ≤ −1`).
    fn two_row(g: f64, eps: f64) -> QpProblem {
        QpProblem {
            n: 2,
            p_lower: vec![],
            c: vec![0.0, 0.0],
            a: vec![],
            b: vec![],
            g: vec![
                Triplet::new(0, 0, g),
                Triplet::new(0, 1, g),
                Triplet::new(1, 0, -g),
                Triplet::new(1, 1, -g * (1.0 - eps)),
            ],
            h: vec![-1.0, 0.0],
            lb: vec![],
            ub: vec![],
        }
    }

    /// The branch that must stay certified: no box, so `farkas_box_proof`
    /// cannot help, and an exact ray (`q = 0`, radius `∞`).
    #[test]
    fn exact_ray_without_box_stays_primal_infeasible() {
        let opts = QpOptions::default();
        let (x, y, z) = ([0.0, 0.0], [0.0; 0], [1.0, 1.0]);
        for g in [1.0, 1e-8, 1e6] {
            let prob = two_row(g, 0.0);
            let m = farkas_margin(&prob, &y, &z);
            assert_eq!(m.rho_g, 0.0);
            assert!(m.decisive());
            assert_eq!(
                detect_infeasibility(&prob, &x, &y, &z, &opts),
                Some(QpStatus::PrimalInfeasible),
                "g = {g}"
            );
        }
    }

    /// Both sides of `FARKAS_MARGIN_MIN` with the absolute tests held
    /// passing: `g = 1e-8` keeps `‖q‖ = g·eps ≤ 1e-10`, `β = −1`. The
    /// radius is `rho_h/rho_g = 1/(g·eps / 2g) = 2/eps` (`‖mag‖∞` is column 0's `2g`).
    ///
    /// * `eps = 4e-4` → radius `5e3 < 1e4`: rejected. This is the
    ///   reproducer's regime (feasible points at `2.5e11`, data scale
    ///   `5e7`) and the old rule certified it.
    /// * `eps = 1e-4` → radius `2e4 ≥ 1e4`: accepted, although the model is
    ///   feasible (at `1e12`). That is the documented residual limitation —
    ///   no finite threshold separates "infeasible" from "feasible only beyond
    ///   `K` times the data scale" — and this leg pins where the line is.
    #[test]
    fn margin_threshold_borderline() {
        let opts = QpOptions::default();
        let (x, y, z) = ([0.0, 0.0], [0.0; 0], [1.0, 1.0]);

        let below = two_row(1e-8, 4e-4);
        let m = farkas_margin(&below, &y, &z);
        assert!((m.radius() / 5000.0 - 1.0).abs() < 1e-6, "{m:?}");
        assert!(!m.decisive());
        assert_eq!(detect_infeasibility(&below, &x, &y, &z, &opts), None);
        let cone = CompositeCone::from_specs(&[ConeSpec::Nonneg(2)]);
        assert_eq!(
            detect_infeasibility_cone(&below, &x, &y, &z, &opts, &cone),
            None
        );

        let above = two_row(1e-8, 1e-4);
        let m = farkas_margin(&above, &y, &z);
        assert!((m.radius() / 20000.0 - 1.0).abs() < 1e-6, "{m:?}");
        assert!(m.decisive());
        assert_eq!(
            detect_infeasibility(&above, &x, &y, &z, &opts),
            Some(QpStatus::PrimalInfeasible)
        );
    }

    /// The other branch of the same rule on a *genuinely* infeasible model:
    /// an inaccurate ray (`z = [1, 1−eps]` on the `eps = 0` rows) has the
    /// same radius `≈ 2/eps` and is held back until the iteration sharpens
    /// it — the margin judges the ray, not the model.
    #[test]
    fn inaccurate_ray_on_infeasible_model_waits_for_a_sharper_one() {
        let opts = QpOptions::default();
        let prob = two_row(1e-8, 0.0);
        let (x, y) = ([0.0, 0.0], [0.0; 0]);
        assert_eq!(
            detect_infeasibility(&prob, &x, &y, &[1.0, 1.0 - 1e-3], &opts),
            None
        );
        assert_eq!(
            detect_infeasibility(&prob, &x, &y, &[1.0, 1.0 - 1e-9], &opts),
            Some(QpStatus::PrimalInfeasible)
        );
    }

    /// Row scaling (with the multiplier scaled inversely) leaves the margin
    /// unchanged; scaling the whole model does too.
    #[test]
    fn farkas_margin_is_scale_invariant() {
        let y = [0.0; 0];
        let base = farkas_margin(&two_row(1e-8, 1e-3), &y, &[1.0, 1.0]);
        let mut scaled = two_row(1e-8, 1e-3);
        for t in scaled.g.iter_mut().filter(|t| t.row == 1) {
            t.val *= 1e5;
        }
        let row = farkas_margin(&scaled, &y, &[1.0, 1e-5]);
        let whole = farkas_margin(&two_row(1.0, 1e-3), &y, &[1.0, 1.0]);
        for m in [row, whole] {
            assert!(
                (m.radius() / base.radius() - 1.0).abs() < 1e-9,
                "{m:?} vs {base:?}"
            );
        }
    }
}

#[cfg(test)]
mod non_finite_guard_tests {
    //! gh #222: a success verdict must never accompany an unusable solution.
    use super::{all_finite, demote_unusable, inf_norm};
    use crate::qp::QpStatus;

    #[test]
    fn inf_norm_propagates_nan_instead_of_swallowing_it() {
        // The bug. `f64::max` is specified to IGNORE NaN, so the natural
        // `fold(0.0, |m, x| m.max(x.abs()))` reports the ∞-norm of an all-NaN
        // vector as a perfect 0.0. Every convergence test compares such a norm
        // against `tol`, so that made a fully diverged iterate read as
        // converged — the direct driver returned `Optimal` with `x = [NaN,NaN]`.
        assert!(
            0.0_f64.max(f64::NAN) == 0.0,
            "premise: f64::max ignores NaN"
        );

        assert!(inf_norm(&[f64::NAN, f64::NAN]).is_nan());
        assert!(inf_norm(&[1.0, f64::NAN, 2.0]).is_nan());
        // NaN anywhere wins, including after a larger finite entry (a fold that
        // let `max` swallow it would return 5.0 here).
        assert!(inf_norm(&[5.0, f64::NAN]).is_nan());
        // And the convergence test then rejects it, which is the point: the
        // drivers all decide by comparing such a norm against `tol`.
        let converged = |residual: f64| residual < 1e-8;
        assert!(!converged(inf_norm(&[f64::NAN])));

        // Ordinary inputs are unchanged, infinities included.
        assert_eq!(inf_norm(&[]), 0.0);
        assert_eq!(inf_norm(&[-3.0, 2.0]), 3.0);
        assert_eq!(inf_norm(&[f64::INFINITY]), f64::INFINITY);
        assert!(!converged(inf_norm(&[f64::INFINITY])));
    }

    #[test]
    fn all_finite_spots_a_single_bad_entry_in_any_block() {
        let good = [1.0, 2.0];
        let nan = [1.0, f64::NAN];
        let inf = [f64::INFINITY];
        assert!(all_finite(&[&good, &good]));
        assert!(!all_finite(&[&good, &nan]));
        assert!(!all_finite(&[&inf, &good]));
        assert!(all_finite(&[]));
    }

    #[test]
    fn success_verdicts_are_demoted_when_the_solution_is_unusable() {
        let bad = [f64::NAN, 1.0];
        let good = [1.0, 2.0];
        for claim in [QpStatus::Optimal, QpStatus::OptimalInaccurate] {
            assert_eq!(
                demote_unusable(claim, &bad, 1.0),
                QpStatus::NumericalFailure,
                "{claim:?} with a NaN x must not survive"
            );
            assert_eq!(
                demote_unusable(claim, &good, f64::NAN),
                QpStatus::NumericalFailure,
                "{claim:?} with a NaN objective must not survive"
            );
            // A usable solution is left alone.
            assert_eq!(demote_unusable(claim, &good, 1.0), claim);
        }
        // Failure verdicts are reported as-is; the guard only demotes, never
        // promotes, so it cannot manufacture a success.
        for keep in [
            QpStatus::NumericalFailure,
            QpStatus::IterationLimit,
            QpStatus::PrimalInfeasible,
            QpStatus::DualInfeasible,
        ] {
            assert_eq!(demote_unusable(keep, &bad, f64::NAN), keep);
            assert_eq!(demote_unusable(keep, &good, 1.0), keep);
        }
    }
}

#[cfg(test)]
mod forward_error_operator_tests {
    //! gh #880: the arithmetic corners of [`super::barrier_ratio`], which no
    //! integration test in `tests/issue880_coupled_sigma_forward_error.rs`
    //! reaches. A converged interior point stops at a slack of order `μ`, so
    //! the non-positive-slack branch is defensive by construction — and a
    //! defensive branch with no test is a branch that has never run.
    //!
    //! What it defends is stated in full on `barrier_ratio`: this arm's
    //! right-hand side is `−(Px + c)`, so a `Σ` that reads too *small*
    //! inflates `‖Δ‖` and rejects a correct answer. Every case below is
    //! therefore about which unusable input maps to `None` (decline, accept)
    //! rather than to `0` (declare an active bound free, reject).

    use super::barrier_ratio;

    /// The ordinary case: an interior slack, `Σ = z/s` verbatim.
    #[test]
    fn an_interior_slack_is_the_plain_ratio() {
        assert_eq!(barrier_ratio(2.0, 8.0), Some(0.25));
    }

    /// A tight slack is *stiff*, and nothing clamps it. This is the case the
    /// guard depends on at an active bound.
    #[test]
    fn a_tight_slack_is_stiff_and_unclamped() {
        assert_eq!(barrier_ratio(1.0, 1e-12), Some(1e12));
    }

    /// A zero slack — an exactly active bound — is `None`, not `0`. `0` there
    /// says "this bound is not holding anything", which is the reverse of the
    /// truth and rejects correct answers.
    #[test]
    fn an_exactly_active_bound_declines_rather_than_reading_as_free() {
        assert_eq!(barrier_ratio(1.0, 0.0), None);
    }

    /// A slack driven *negative* by rounding is the same case, not a different
    /// one: it is an active bound the arithmetic overshot.
    #[test]
    fn a_negative_slack_declines_too() {
        assert_eq!(barrier_ratio(1.0, -1e-30), None);
        assert_eq!(barrier_ratio(1.0, f64::NAN), None);
    }

    /// A slack so small the ratio overflows carries no stiffness *number*,
    /// only the knowledge that it is enormous — which is `None`, because an
    /// infinity in the operator turns the CG residual into a `NaN` and the
    /// verdict into a coin flip.
    #[test]
    fn an_overflowing_ratio_declines() {
        assert_eq!(barrier_ratio(1e300, f64::MIN_POSITIVE), None);
    }

    /// A junk or wrong-signed multiplier is no evidence about stiffness, and
    /// no evidence declines. `0` here would again read as "free".
    #[test]
    fn a_junk_multiplier_declines() {
        assert_eq!(barrier_ratio(f64::NAN, 1.0), None);
        assert_eq!(barrier_ratio(-1.0, 1.0), None);
        assert_eq!(barrier_ratio(f64::INFINITY, 1.0), None);
    }

    /// A genuinely zero multiplier on an interior bound is *not* junk: the
    /// bound holds nothing and contributes nothing, and `Some(0.0)` is the
    /// correct answer rather than a decline.
    #[test]
    fn an_inactive_bound_contributes_zero() {
        assert_eq!(barrier_ratio(0.0, 10.0), Some(0.0));
    }

    // -----------------------------------------------------------------------
    // `sigma_forward_error_is_small` called directly.
    //
    // Three parts of it are invisible from outside the crate, because the `σ`
    // cascade's later candidates are also correct on the fixtures that reach
    // it: deleting `Σ_bnd`, deleting `Gᵀ Σ_row G`, or deleting the `‖x‖` scale
    // changes the *verdict* without changing the *answer* the caller finally
    // gets, and removing the `m_eq` early return does the same. Measured, not
    // assumed: each of those four mutations leaves every integration test in
    // `tests/issue880_coupled_sigma_forward_error.rs` green. So the arm is
    // called here directly, on hand-built points whose true optimum is known
    // in closed form.
    // -----------------------------------------------------------------------

    use super::{QpProblem, QpSolution, QpStatus, sigma_forward_error_is_small};
    use crate::Triplet;

    /// A point, its multipliers, and nothing the solver had to produce.
    fn at(
        prob: &QpProblem,
        x: Vec<f64>,
        z_lb: Vec<f64>,
        z_ub: Vec<f64>,
        z: Vec<f64>,
    ) -> QpSolution {
        QpSolution {
            status: QpStatus::Optimal,
            y: vec![0.0; prob.b.len()],
            x,
            z,
            z_lb,
            z_ub,
            obj: 0.0,
            iters: 0,
            iterates: vec![],
        }
    }

    /// `min ½x² − 3x` subject to `x ≤ 1`, expressed as a bound. The minimiser
    /// is the bound, `x = 1`, held there by `z_ub = 2`.
    fn active_bound_qp() -> QpProblem {
        QpProblem {
            n: 1,
            p_lower: vec![Triplet::new(0, 0, 1.0)],
            c: vec![-3.0],
            a: vec![],
            b: vec![],
            g: vec![],
            h: vec![],
            lb: vec![f64::NEG_INFINITY],
            ub: vec![1.0],
        }
    }

    /// gh #1056: on a second-order block the estimate reads the block's
    /// `W⁻²`, and it has to *discriminate* — a cone-aware arm that accepted
    /// everything would pass every integration test, because the cone
    /// cascade only consults it after two answers were already rejected.
    ///
    /// `min 3x₀ + 4x₁ s.t. (2, x₀, x₁) ∈ Q³`: `x* = (−1.2, −1.6)`, held by
    /// `z = (5, 3, 4)`. A converged point (`1e-10` inside, `z` `1e-10` inside)
    /// reads small; the same multipliers at a point rotated `0.01` rad along
    /// the boundary — feasible, `x` off by `0.02` — read large. With the SOC
    /// stiffness made to decline, the second assertion fails.
    #[test]
    fn a_second_order_block_reads_its_own_stiffness() {
        use super::sigma_forward_error_is_small_in;
        use crate::cones::{CompositeCone, ConeSpec};
        let prob = QpProblem {
            n: 2,
            p_lower: vec![],
            c: vec![3.0, 4.0],
            a: vec![],
            b: vec![],
            g: vec![Triplet::new(1, 0, -1.0), Triplet::new(2, 1, -1.0)],
            h: vec![2.0, 0.0, 0.0],
            lb: vec![],
            ub: vec![],
        };
        let cone = CompositeCone::from_specs(&[ConeSpec::SecondOrder(3)]);
        let z = vec![5.0 * (1.0 + 1e-10), 3.0, 4.0];
        let shrink = 1.0 - 1e-10;
        let good = at(
            &prob,
            vec![-1.2 * shrink, -1.6 * shrink],
            vec![],
            vec![],
            z.clone(),
        );
        assert!(
            sigma_forward_error_is_small_in(&prob, Some(&cone), &good, 1e-6),
            "the converged SOC optimum must read as close"
        );
        let theta = (-1.6_f64).atan2(-1.2) + 0.01;
        let bad = at(
            &prob,
            vec![2.0 * shrink * theta.cos(), 2.0 * shrink * theta.sin()],
            vec![],
            vec![],
            z,
        );
        assert!(
            !sigma_forward_error_is_small_in(&prob, Some(&cone), &bad, 1e-6),
            "a point 0.02 along the boundary from x* must read as far"
        );
    }

    /// **`Σ_bnd` is load-bearing.** At `x = 1` the right-hand side `−(Px + c)`
    /// is `2` — the multiplier, in full — and the only thing that makes `Δ`
    /// small is the bound's own stiffness `z/s`. Delete `Σ_bnd` from the
    /// operator and `Δ = 2/P = 2`, so a correct answer is rejected.
    #[test]
    fn an_active_bound_is_held_down_by_its_own_sigma() {
        let prob = active_bound_qp();
        // A converged interior point sits `μ/z` short of the bound.
        let (mu, z) = (1e-9, 2.0);
        let sol = at(&prob, vec![1.0 - mu / z], vec![0.0], vec![z], vec![]);
        assert!(
            sigma_forward_error_is_small(&prob, &sol, 1e-6),
            "the exact constrained minimiser was rejected; without Σ_bnd the \
             estimate is the whole multiplier, ‖Δ‖ = 2"
        );
    }

    /// The same model with the bound written as an inequality **row**, which
    /// is the shape `Σ_row` covers and the shape the cascade actually hands
    /// this arm once bounds are expanded.
    #[test]
    fn an_active_row_is_held_down_by_its_own_sigma() {
        let prob = QpProblem {
            n: 1,
            p_lower: vec![Triplet::new(0, 0, 1.0)],
            c: vec![-3.0],
            a: vec![],
            b: vec![],
            g: vec![Triplet::new(0, 0, 1.0)],
            h: vec![1.0],
            lb: vec![f64::NEG_INFINITY],
            ub: vec![f64::INFINITY],
        };
        let (mu, z) = (1e-9, 2.0);
        let sol = at(&prob, vec![1.0 - mu / z], vec![0.0], vec![0.0], vec![z]);
        assert!(
            sigma_forward_error_is_small(&prob, &sol, 1e-6),
            "the exact constrained minimiser was rejected; without Gᵀ Σ_row G \
             the estimate is the whole multiplier, ‖Δ‖ = 2"
        );
    }

    /// The same point with the bound's multiplier zeroed — the shape a
    /// dropped `Σ` produces — must be **rejected**, so the two tests above are
    /// pinning the operator and not merely the tolerance.
    #[test]
    fn the_same_point_without_the_stiffness_is_rejected() {
        let prob = active_bound_qp();
        let sol = at(&prob, vec![1.0 - 5e-10], vec![0.0], vec![0.0], vec![]);
        assert!(
            !sigma_forward_error_is_small(&prob, &sol, 1e-6),
            "with no stiffness anywhere the estimate is ‖Δ‖ = 2 and this must \
             reject; if it accepts, the arm is inert rather than passing"
        );
    }

    /// **The `‖x‖` scale is load-bearing.** `min ½(x − 10⁶)²` solved to a
    /// *relative* `1e-9` leaves `‖Δ‖ = 1e-3`, three orders above a bare `cut`
    /// of `1e-6` and three below `cut·‖x‖`. The verdict has to be relative or
    /// every large-`x` model is rejected for being large.
    #[test]
    fn the_verdict_is_relative_to_x() {
        let t = 1e6;
        let prob = QpProblem {
            n: 1,
            p_lower: vec![Triplet::new(0, 0, 1.0)],
            c: vec![-t],
            a: vec![],
            b: vec![],
            g: vec![],
            h: vec![],
            lb: vec![f64::NEG_INFINITY],
            ub: vec![f64::INFINITY],
        };
        let sol = at(&prob, vec![t - 1e-3], vec![0.0], vec![0.0], vec![]);
        assert!(
            sigma_forward_error_is_small(&prob, &sol, 1e-6),
            "x = 1e6 − 1e-3 is right to 1e-9 relative and was rejected"
        );
        // …and the same absolute error at x ≈ 1 is genuinely a failure.
        let small = QpProblem {
            c: vec![-1.0],
            ..prob.clone()
        };
        let sol = at(&small, vec![1.0 - 1e-3], vec![0.0], vec![0.0], vec![]);
        assert!(
            !sigma_forward_error_is_small(&small, &sol, 1e-6),
            "the scale must not swallow a genuine 1e-3 error at x ≈ 1"
        );
    }

    /// **The operator is applied afresh each CG iteration.** `p_mul` is
    /// `y += P v`, not `y = P v`, and `mp` is reused across iterations, so
    /// omitting the zeroing makes the operator accumulate — which corrupts the
    /// residual update from the second iteration on and *under*-estimates
    /// `‖Δ‖`, the accepting direction. It takes four coupled variables to see:
    /// at `n ≤ 2` conjugate gradients finishes before the pollution can reach
    /// the `x` update, which is why no fixture in
    /// `tests/issue880_coupled_sigma_forward_error.rs` catches this.
    ///
    /// The point below sits `6.2e-7` from the minimiser of a well-conditioned
    /// (`cond ≈ 16`) integer Hessian; correct CG reproduces the direct solve to
    /// the last digit, the accumulating one reads `2.8e-8`, a 22× under-count,
    /// and a `cut` of `1e-7` lies between them.
    #[test]
    fn the_operator_does_not_accumulate_across_cg_iterations() {
        // Lower triangle of `MᵀM + I`, so symmetric positive definite by
        // construction rather than by a spectral assertion.
        let p_lower = vec![
            Triplet::new(0, 0, 27.0),
            Triplet::new(1, 0, 16.0),
            Triplet::new(1, 1, 18.0),
            Triplet::new(2, 0, 7.0),
            Triplet::new(2, 1, -3.0),
            Triplet::new(2, 2, 24.0),
            Triplet::new(3, 0, -19.0),
            Triplet::new(3, 1, -11.0),
            Triplet::new(3, 2, -12.0),
            Triplet::new(3, 3, 24.0),
        ];
        // At `x = 0` the right-hand side is exactly `−c`, so the step is
        // `P⁻¹ (2, −1, 3, 3)ᵀ · 1e-6` and nothing about the point is implicit.
        let prob = QpProblem {
            n: 4,
            p_lower,
            c: vec![2e-6, -1e-6, 3e-6, 3e-6],
            a: vec![],
            b: vec![],
            g: vec![],
            h: vec![],
            lb: vec![f64::NEG_INFINITY; 4],
            ub: vec![f64::INFINITY; 4],
        };
        let sol = at(&prob, vec![0.0; 4], vec![0.0; 4], vec![0.0; 4], vec![]);
        assert!(
            !sigma_forward_error_is_small(&prob, &sol, 1e-7),
            "‖Δ‖ is 6.2e-7 here and must be rejected against a cut of 1e-7; an \
             accumulating operator reads 2.8e-8 and accepts"
        );
        // …and the same point is accepted one order the other side of it, so
        // the assertion above is about the magnitude and not about the arm
        // rejecting everything.
        assert!(sigma_forward_error_is_small(&prob, &sol, 1e-5));
    }

    /// **The `m_eq > 0` decline.** `A` restricts motion exactly rather than
    /// through a diagonal, so this arm's operator is the wrong one under an
    /// equality and would reject points that are fine: at the minimiser of
    /// `½x₀² + ½x₁²` on `x₀ + x₁ = 2` the right-hand side `−(Px + c)` is
    /// `(−1, −1)`, entirely carried by the equality multiplier that the
    /// operator has no term for, so `‖Δ‖ = 1`. The arm declines instead.
    #[test]
    fn an_equality_row_makes_the_arm_decline() {
        let prob = QpProblem {
            n: 2,
            p_lower: vec![Triplet::new(0, 0, 1.0), Triplet::new(1, 1, 1.0)],
            c: vec![0.0, 0.0],
            a: vec![Triplet::new(0, 0, 1.0), Triplet::new(0, 1, 1.0)],
            b: vec![2.0],
            g: vec![],
            h: vec![],
            lb: vec![f64::NEG_INFINITY; 2],
            ub: vec![f64::INFINITY; 2],
        };
        let sol = at(&prob, vec![1.0, 1.0], vec![0.0; 2], vec![0.0; 2], vec![]);
        assert!(
            sigma_forward_error_is_small(&prob, &sol, 1e-6),
            "the exact minimiser under an equality row was rejected; the \
             m_eq early return is what keeps this arm out of a system it does \
             not model"
        );
    }
}

#[cfg(test)]
mod false_optimum_metric_tests {
    //! gh #414: the measurement the false-optimum repair rests on, and the
    //! floor it guarantees when the repair cannot succeed.

    use super::{
        FALSE_OPTIMUM_REL_TOL, QpOptions, SparseSymLinearSolverInterface,
        cost_normalized_hsde_solve, equilibrated_kkt_rel, expand_bounds, hsde_cost_scale,
        normalized_optimum_is_genuine, normalized_optimum_is_genuine_relative, optimum_is_genuine,
        solve_qp_ipm_unscaled, split_bound_duals, verify_or_repair_optimum,
    };
    use crate::cones::CompositeCone;
    use crate::qp::{QpProblem, QpStatus, Triplet};
    use pounce_feral::FeralSolverInterface;

    fn backend() -> Box<dyn SparseSymLinearSolverInterface> {
        Box::new(FeralSolverInterface::new())
    }

    /// The reported instance: a strictly convex box- and inequality-constrained
    /// QP stated in variables scaled `10^-6‥10^6` (`cond(P) ~ 1e24`, `cond = 10`
    /// after `z = x/s`). True optimum `-3.9585018079`.
    fn illscaled_qp() -> QpProblem {
        QpProblem {
            n: 3,
            p_lower: vec![
                Triplet::new(0, 0, 8395050448209.196),
                Triplet::new(1, 0, -1902145.0448367258),
                Triplet::new(1, 1, 3.251598903330246),
                Triplet::new(2, 0, 2.8600351667480353),
                Triplet::new(2, 1, 1.1387032854093064e-07),
                Triplet::new(2, 2, 2.5156283086289338e-12),
            ],
            c: vec![
                -2410857.501637979,
                -0.47196110542608866,
                1.9297552321865365e-06,
            ],
            a: vec![],
            b: vec![],
            g: vec![
                Triplet::new(0, 0, -1363466.266639565),
                Triplet::new(0, 1, -0.34926083632221316),
                Triplet::new(0, 2, -3.621387263107342e-07),
            ],
            h: vec![2.455293068675696],
            lb: vec![
                -1.1096628522428714e-05,
                -10.254262623099589,
                -9953548.897040607,
            ],
            ub: vec![8.903371477571285e-06, 9.745737376900411, 10046451.102959393],
        }
    }

    /// The point the cost-normalized embedding certifies on [`illscaled_qp`] —
    /// the one the issue reports: `obj = 67.1341`, its own `kkt_error = 8.28e3`,
    /// under `status = Optimal`.
    ///
    /// Reached through [`cost_normalized_hsde_solve`] rather than
    /// [`super::solve_qp_ipm`] because the `σ` guard now rejects it before any
    /// public entry point can return it (gh #414 reopened) — which is the fix,
    /// and which would otherwise leave the two properties below with no subject
    /// to measure. This is the same arithmetic `solve_qp_core` runs, minus the
    /// verdict check the tests are about.
    fn escaped_sigma_optimum(prob: &QpProblem, opts: &QpOptions) -> super::QpSolution {
        let sigma = hsde_cost_scale(prob, opts.tol);
        assert!(
            sigma > 1.0,
            "premise: this instance triggers cost normalization"
        );
        let (expanded, bound_rows) = expand_bounds(prob);
        let cone = CompositeCone::single_nonneg(expanded.m_ineq());
        let scaled = expanded.scaled_objective(1.0 / sigma);
        let inner = QpOptions {
            obj_constant: opts.obj_constant / sigma,
            ..*opts
        };
        let sol = cost_normalized_hsde_solve(&scaled, &cone, &inner, sigma, &mut backend, None);
        split_bound_duals(prob, &bound_rows, sol)
    }

    /// Why the metric had to change, stated as a measurement rather than an
    /// argument: on the *same point*, the unscaled **relative** test (gh #324)
    /// sees nothing wrong and the equilibrated one sees an `O(100)` violation.
    ///
    /// This is the load-bearing claim of the fix. If a future change to the
    /// normalizers makes the unscaled relative test able to catch this on its
    /// own, this test fails loudly rather than leaving the extra machinery
    /// unexplained.
    ///
    /// The gh #414-reopened gate does not make it redundant, and the two
    /// assertions below say so as a measurement: the gate rejects this point
    /// through the **absolute** arm (`8.3e3 > tol` at a gradient scale that
    /// forbids a relative test), while the relative formula it wraps still
    /// cannot see the violation. The equilibrated metric remains the only thing
    /// that can, and it is what guards the non-`σ` HSDE door, which no gate
    /// covers.
    #[test]
    fn the_false_optimum_is_invisible_unscaled_and_obvious_equilibrated() {
        let prob = illscaled_qp();
        let opts = QpOptions::default();
        // The point the cost-normalized embedding certifies — what `solve_qp_ipm`
        // used to return before the repair, and before the gate.
        let bad = escaped_sigma_optimum(&prob, &opts);
        assert_eq!(
            bad.status,
            QpStatus::Optimal,
            "premise: the embedding certifies this point"
        );
        let abs = bad.kkt_residuals(&prob).kkt_error();
        assert!(
            abs > 1e3,
            "premise: the certified point's own KKT error is huge (got {abs:.3e}, \
             the issue reports 8.3e3)"
        );

        // The gh #324 test normalizes by *global* ∞-norms in the original
        // coordinates, where the badly-scaled column inflates ‖Px‖ enough to
        // hide the violation — it passes this point.
        assert!(
            normalized_optimum_is_genuine_relative(&prob, &bad),
            "premise: the unscaled relative test cannot see this failure"
        );
        // The gh #414-reopened gate rejects it anyway, on the absolute arm.
        assert!(
            !normalized_optimum_is_genuine(
                &prob,
                &CompositeCone::single_nonneg(prob.m_ineq()),
                &bad,
                opts.tol
            ),
            "the gated test must reject a point whose own KKT error is {abs:.3e}"
        );

        // Measured in the equilibrated metric the same point is plainly not a
        // KKT point, by orders of magnitude either side of the cut.
        let rel = equilibrated_kkt_rel(&prob, &bad, 0.0);
        assert!(
            rel > 1.0,
            "equilibrated relative KKT should be O(1) or worse, got {rel:.3e}"
        );
        assert!(!optimum_is_genuine(&prob, &bad, opts.tol, 0.0));

        // And the repaired solve — the same problem, the real optimum — sits far
        // below the cut, so the two are separated with room to spare.
        let good = super::solve_qp_ipm(&prob, &opts, backend);
        assert_eq!(good.status, QpStatus::Optimal);
        let good_rel = equilibrated_kkt_rel(&prob, &good, 0.0);
        assert!(
            good_rel < 1e-6,
            "the true optimum must be far inside the cut, got {good_rel:.3e}"
        );
        assert!(
            good_rel < FALSE_OPTIMUM_REL_TOL / 100.0 && rel > FALSE_OPTIMUM_REL_TOL * 100.0,
            "cut {FALSE_OPTIMUM_REL_TOL:.0e} must sit with margin between \
             {good_rel:.3e} and {rel:.3e}"
        );
    }

    /// The floor: when the equilibrated re-solve cannot certify an optimum
    /// either, the verdict is demoted — never handed back as a success.
    ///
    /// Forced deterministically by capping the retry at a single iteration, so
    /// the repair provably cannot converge. What must survive is the guarantee,
    /// not the repair: no `Optimal`, and no `OptimalInaccurate` either, since
    /// that still reports `ok` / exit 0 through the CLI.
    #[test]
    fn an_unrepairable_false_optimum_is_demoted_never_reported_optimal() {
        let prob = illscaled_qp();
        let bad = escaped_sigma_optimum(&prob, &QpOptions::default());
        assert_eq!(bad.status, QpStatus::Optimal, "premise");

        let starved = QpOptions {
            max_iter: 1,
            ..QpOptions::default()
        };
        let mut mb = backend;
        let out = verify_or_repair_optimum(&prob, &starved, bad, &mut mb);
        assert_eq!(
            out.status,
            QpStatus::NumericalFailure,
            "an uncertifiable point must not keep a success status (got {:?})",
            out.status
        );
    }

    /// The check must not tax a solve that is simply correct: a well-scaled QP
    /// reaches absolute `tol` accuracy, short-circuits before any equilibration,
    /// and is returned untouched.
    #[test]
    fn a_well_scaled_optimum_short_circuits_without_equilibrating() {
        // min ½‖x‖² − xᵀ[1,2]  s.t.  −5 ≤ x ≤ 5 — optimum x* = [1, 2].
        let prob = QpProblem {
            n: 2,
            p_lower: vec![Triplet::new(0, 0, 1.0), Triplet::new(1, 1, 1.0)],
            c: vec![-1.0, -2.0],
            a: vec![],
            b: vec![],
            g: vec![],
            h: vec![],
            lb: vec![-5.0, -5.0],
            ub: vec![5.0, 5.0],
        };
        let opts = QpOptions::default();
        let sol = solve_qp_ipm_unscaled(&prob, &opts, backend, None);
        assert_eq!(sol.status, QpStatus::Optimal);
        assert!(
            sol.kkt_residuals(&prob).kkt_error() <= opts.tol,
            "premise: this solve is absolutely tol-accurate"
        );
        assert!(optimum_is_genuine(&prob, &sol, opts.tol, 0.0));

        let x = sol.x.clone();
        let mut mb = backend;
        let out = verify_or_repair_optimum(&prob, &opts, sol, &mut mb);
        assert_eq!(out.status, QpStatus::Optimal);
        assert_eq!(out.x, x, "a genuine optimum must be returned unchanged");
    }
}

#[cfg(test)]
mod objective_constant_metric_tests {
    //! gh #712: the second place the objective magnitude normalizes a duality
    //! gap, and the noise floor that keeps the correction from over-rejecting.

    use super::{
        FALSE_OPTIMUM_REL_TOL, QpOptions, optimum_is_genuine, resolvable_complementarity,
        slack_is_resolvable,
    };
    use crate::qp::{QpProblem, QpSolution, QpStatus, Triplet};

    /// `min (x − a)²` — a one-variable least squares, `a = 5e5`, over the box
    /// `0 ≤ x ≤ 1e6`. As a [`QpProblem`] that is `½·2x² − 2a·x`, and the `a² =
    /// 2.5e11` the caller's objective also carries lives nowhere in the data:
    /// it is exactly what [`QpOptions::obj_constant`] is for. The shape of
    /// `scaled_feasible_a`, in one variable.
    fn least_squares_with_constant(a: f64) -> QpProblem {
        QpProblem {
            n: 1,
            p_lower: vec![Triplet::new(0, 0, 2.0)],
            c: vec![-2.0 * a],
            a: vec![],
            b: vec![],
            g: vec![],
            h: vec![],
            lb: vec![0.0],
            ub: vec![2.0 * a],
        }
    }

    fn point(x: f64, z_lb: f64) -> QpSolution {
        QpSolution {
            status: QpStatus::Optimal,
            x: vec![x],
            y: vec![],
            z: vec![],
            z_lb: vec![z_lb],
            z_ub: vec![0.0],
            obj: 0.0,
            iters: 0,
            iterates: Vec::new(),
        }
    }

    /// The defect, in the small: a point carrying a multiplier on a bound it is
    /// `5e5` away from is not a KKT point, and the only reason the equilibrated
    /// test certified it is that it divided that `2.3e3` of complementarity by
    /// an objective magnitude which is the *constant* `QpProblem` never models.
    ///
    /// Told the constant — the same correction gh #696 made to HSDE's `scale_g`
    /// — the normalizer measures the objective the caller actually reads and the
    /// point is refused. `0.0`, the default, reproduces the old reading exactly,
    /// which is what keeps every caller that has no constant bit-for-bit
    /// unchanged.
    #[test]
    fn the_objective_constant_reaches_the_equilibrated_gap_normalizer() {
        let a = 5.0e5;
        let prob = least_squares_with_constant(a);
        // `z_lb` is the whole defect: at `x = a` stationarity would want it at
        // `0`, and the bound is `5e5` away, so the product is a violation.
        let bad = point(a, 4.566e-3);
        let tol = QpOptions::default().tol;
        assert!(
            bad.kkt_residuals(&prob).kkt_error() > 1e3,
            "premise: the point's own absolute KKT error is huge ({:.3e})",
            bad.kkt_residuals(&prob).kkt_error()
        );

        assert!(
            optimum_is_genuine(&prob, &bad, tol, 0.0),
            "premise (the gh #712 defect): normalized by the displaced objective \
             magnitude `a² = {:.1e}`, this point reads genuine",
            a * a
        );
        assert!(
            !optimum_is_genuine(&prob, &bad, tol, a * a),
            "told the objective constant, the same point must be refused"
        );
    }

    /// And the correction must not reject a point that *is* one: the same
    /// problem, the same constant, with the spurious multiplier gone.
    #[test]
    fn the_correction_still_certifies_a_genuine_optimum() {
        let a = 5.0e5;
        let prob = least_squares_with_constant(a);
        let good = point(a, 0.0);
        let tol = QpOptions::default().tol;
        assert!(optimum_is_genuine(&prob, &good, tol, a * a));
    }

    /// The floor that makes the correction survivable, measured on the two
    /// geometries that forced it (both are a variable pinned inside a box far
    /// tighter than the variable's own magnitude, with large multipliers on
    /// both sides — the difference is entirely whether the slack is a number
    /// double precision can hold).
    ///
    /// `feasible_x0_wide_scale`: presolve derives a box `1.4e-8` wide around
    /// `|x| ≈ 7.1e5`, the converged iterate sits `7e-9` inside it — `46` ulps —
    /// and against a multiplier of `1.8e7` that is a `0.13` product on a point
    /// matching the NLP oracle to 13 digits. Nothing about it is a violation:
    /// the slack is not distinguishable from zero.
    #[test]
    fn a_slack_under_its_own_rounding_quantum_is_not_a_violation() {
        let x = 7.071044e5;
        let (lo, hi) = (7.0e-9, 7.2e-9);
        let prob = QpProblem {
            n: 1,
            p_lower: vec![],
            c: vec![0.0],
            a: vec![],
            b: vec![],
            g: vec![],
            h: vec![],
            lb: vec![x - lo],
            ub: vec![x + hi],
        };
        let sol = point(x, 1.847e7);
        let sol = QpSolution {
            z_ub: vec![1.847e7],
            ..sol
        };
        assert!(
            sol.kkt_residuals(&prob).complementarity > 0.1,
            "premise: measured absolutely these products are O(0.1)"
        );
        assert_eq!(
            resolvable_complementarity(&prob, &sol),
            0.0,
            "a slack of {lo:.1e}/{hi:.1e} at |x| = {x:.3e} is under the quantum \
             of the subtraction that produced it"
        );
    }

    /// The other side of the same measurement, and the reason the floor cannot
    /// simply be "a tight box abstains": on `scaled_feasible_a` — the model
    /// gh #712 exists to reject — the box is `1e-9` wide at `|x| ≈ 3.8`, the
    /// iterate sits `5e-10` inside it, and *that* slack is six orders above its
    /// own quantum. It is counted, and the point is refused.
    #[test]
    fn a_resolvable_slack_in_an_equally_tight_box_is_counted() {
        let x = -3.8075263197246607;
        let half = 5.0e-10;
        let prob = QpProblem {
            n: 1,
            p_lower: vec![],
            c: vec![0.0],
            a: vec![],
            b: vec![],
            g: vec![],
            h: vec![],
            lb: vec![x - half],
            ub: vec![x + half],
        };
        let sol = point(x, 4.566e12);
        let comp = resolvable_complementarity(&prob, &sol);
        assert!(
            comp > 1e3,
            "a slack of {half:.1e} at |x| = {:.3e} is {:.0e} quanta wide and must \
             be counted, got {comp:.3e}",
            x.abs(),
            half / (f64::EPSILON * x.abs())
        );
        assert!(
            comp / 1.0 > FALSE_OPTIMUM_REL_TOL,
            "and it must clear the cut once the objective normalizer is honest"
        );
    }

    /// The rule itself, stated once: the quantum scales with the *magnitude of
    /// the quantities subtracted*, not with the slack.
    #[test]
    fn the_quantum_scales_with_the_operands_not_the_slack() {
        // The same absolute slack is noise next to `1e12` and plain data next
        // to `1.0`.
        assert!(!slack_is_resolvable(1e-3, 1e12));
        assert!(slack_is_resolvable(1e-3, 1.0));
        // An exact zero never counts, at any magnitude.
        assert!(!slack_is_resolvable(0.0, 0.0));
    }
}

#[cfg(test)]
/// gh #293 retry budget. The halving is gated on two conditions and both
/// are load-bearing, so both are pinned here rather than left to the corpus.
mod equilibrated_retry_budget_tests {
    use super::equilibrated_retry_budget;
    use crate::qp::{QpProblem, QpStatus, Triplet};

    fn lp() -> QpProblem {
        QpProblem {
            n: 1,
            p_lower: vec![],
            c: vec![1.0],
            a: vec![],
            b: vec![],
            g: vec![],
            h: vec![],
            lb: vec![0.0],
            ub: vec![1.0],
        }
    }

    fn qp() -> QpProblem {
        QpProblem {
            p_lower: vec![Triplet::new(0, 0, 2.0)],
            ..lp()
        }
    }

    /// An LP retry that has not converged is only ever accepted as a
    /// certified `Optimal`, so half a budget is all it can usefully spend.
    #[test]
    fn a_stalled_lp_retry_gets_half_the_budget() {
        for first in [QpStatus::IterationLimit, QpStatus::OptimalInaccurate] {
            assert_eq!(equilibrated_retry_budget(&lp(), first, 200), 100);
        }
    }

    /// The retry exists for Hessian curvature that NT scaling cannot see,
    /// which a QP can legitimately spend most of a budget recovering from —
    /// `QSCFXM1/2/3` and `Q25FV47` are accepted at 131–168 iterations, and a
    /// blanket cap would demote all four to `OptimalInaccurate`.
    #[test]
    fn a_qp_retry_keeps_the_full_budget() {
        for first in [QpStatus::IterationLimit, QpStatus::OptimalInaccurate] {
            assert_eq!(equilibrated_retry_budget(&qp(), first, 200), 200);
        }
    }

    /// A `NumericalFailure` first solve accepts *any* non-failing retry
    /// status as an improvement on a breakdown. Capping the budget there
    /// would let the cap manufacture an `IterationLimit` and have it
    /// accepted — returning the capped iterate and reporting "Maximum
    /// iterations exceeded" where the honest answer is "Numerical failure".
    /// `issue_535_lp_falls_back_to_nlp` catches the end-to-end symptom on
    /// `lp_afiro` at `qp_tau=0.99`; this pins the cause.
    #[test]
    fn a_broken_down_lp_retry_keeps_the_full_budget() {
        assert_eq!(
            equilibrated_retry_budget(&lp(), QpStatus::NumericalFailure, 200),
            200
        );
    }

    /// The budget is a fraction of the caller's, not a constant, so a
    /// user-set `max_iter` carries through instead of being overridden.
    #[test]
    fn the_budget_scales_with_a_user_set_max_iter() {
        assert_eq!(
            equilibrated_retry_budget(&lp(), QpStatus::IterationLimit, 40),
            20
        );
    }
}

#[cfg(test)]
mod finite_guard_tests {
    //! gh #491: a non-finite entry never leaves the crate.

    use super::{finite_or_failed, mark_timed_out};
    use crate::qp::{QpProblem, QpSolution, QpStatus, Triplet};

    fn prob() -> QpProblem {
        QpProblem {
            n: 2,
            p_lower: vec![Triplet::new(0, 0, 2.0), Triplet::new(1, 1, 2.0)],
            c: vec![-1.0, -1.0],
            a: vec![],
            b: vec![],
            g: vec![Triplet::new(0, 0, 1.0), Triplet::new(0, 1, 1.0)],
            h: vec![1.0],
            lb: vec![],
            ub: vec![],
        }
    }

    fn sol(status: QpStatus, x: Vec<f64>, obj: f64) -> QpSolution {
        QpSolution {
            status,
            x,
            y: vec![],
            z: vec![0.0],
            z_lb: vec![0.0; 2],
            z_ub: vec![0.0; 2],
            obj,
            iters: 7,
            iterates: Vec::new(),
        }
    }

    /// A finite solution passes through untouched — *including* a failed one,
    /// whose iterate a caller may still want to look at.
    #[test]
    fn finite_solutions_are_returned_unchanged() {
        for status in [QpStatus::Optimal, QpStatus::NumericalFailure] {
            let s = sol(status, vec![0.25, 0.75], -0.5);
            let out = finite_or_failed(&prob(), s.clone());
            assert_eq!(out.status, status);
            assert_eq!(out.x, s.x);
            assert_eq!(out.obj, s.obj);
            assert_eq!(out.iters, 7, "the iteration count is not a casualty");
        }
    }

    /// A `NaN` anywhere — the iterate, a multiplier, or the objective — is
    /// replaced by a zero-filled `NumericalFailure`. `NaN` is never
    /// information: it cannot be checked against a bound, printed into a
    /// `.sol`, or warm-started from, and it turns every arithmetic downstream
    /// into another `NaN`.
    #[test]
    fn non_finite_solutions_become_an_honest_failure() {
        let cases = [
            sol(QpStatus::NumericalFailure, vec![f64::NAN, 0.0], f64::NAN),
            sol(QpStatus::Optimal, vec![f64::INFINITY, 0.0], 1.0),
            sol(QpStatus::Optimal, vec![0.0, 0.0], f64::NAN),
            QpSolution {
                z: vec![f64::NAN],
                ..sol(QpStatus::Optimal, vec![0.0, 0.0], 0.0)
            },
            QpSolution {
                z_ub: vec![0.0, f64::NAN],
                ..sol(QpStatus::Optimal, vec![0.0, 0.0], 0.0)
            },
        ];
        for (i, s) in cases.into_iter().enumerate() {
            let out = finite_or_failed(&prob(), s);
            assert_eq!(out.status, QpStatus::NumericalFailure, "case {i}");
            assert!(
                out.x.iter().chain(&out.z).all(|v| v.is_finite()) && out.obj.is_finite(),
                "case {i}: still non-finite"
            );
            assert_eq!(out.x, vec![0.0, 0.0], "case {i}");
            assert_eq!(out.iters, 7, "case {i}: the iteration count is kept");
        }
    }

    /// A deadline crossing can only ever *land on* a finished solve — every
    /// caller of [`mark_timed_out`] runs after an inner solve returned. So a
    /// conclusion the solve actually reached must survive it: the user whose
    /// problem converges a millisecond past `time_limit` gets the optimum they
    /// computed, not a report that nothing was solved.
    #[test]
    fn a_verdict_outranks_the_clock() {
        for status in [
            QpStatus::Optimal,
            QpStatus::OptimalInaccurate,
            QpStatus::PrimalInfeasible,
            QpStatus::DualInfeasible,
        ] {
            let s = sol(status, vec![0.25, 0.75], -0.5);
            let out = mark_timed_out(s.clone());
            assert_eq!(out.status, status, "a timeout erased a {status:?} verdict");
            assert_eq!(out.x, s.x, "and it must not disturb the iterate");
        }
    }

    /// The other half of the rule: a solve that stopped *without* concluding
    /// anything is relabelled, because "the clock ran out" is the more useful
    /// account of why it stopped.
    #[test]
    fn a_non_verdict_is_relabelled_as_cancelled() {
        for status in [QpStatus::IterationLimit, QpStatus::NumericalFailure] {
            let s = sol(status, vec![0.25, 0.75], -0.5);
            let out = mark_timed_out(s.clone());
            assert_eq!(out.status, QpStatus::TimeLimit, "from {status:?}");
            assert_eq!(out.x, s.x, "the best iterate is still worth returning");
        }
    }
}

#[cfg(test)]
mod compensated_residual_tests {
    //! gh #880: the `σ` forward-error arm's right-hand side is `−(Px + c)`,
    //! and it now drives a user-visible status, so the arithmetic that builds
    //! it has to be better than the quantity it is measuring.

    use super::residual_compensated;
    use crate::qp::{QpProblem, Triplet};

    fn row_problem(vals: &[f64], c0: f64) -> QpProblem {
        QpProblem {
            n: vals.len(),
            // One dense row 0 of `P`, off-diagonals held on the lower triangle.
            // Row 0 of a symmetric `P`, held on the lower triangle: `P[0][j]`
            // is stored at `(j, 0)`.
            p_lower: vals
                .iter()
                .enumerate()
                .map(|(j, v)| Triplet::new(j, 0, *v))
                .collect(),
            c: std::iter::once(c0)
                .chain(std::iter::repeat_n(0.0, vals.len() - 1))
                .collect(),
            a: vec![],
            b: vec![],
            g: vec![],
            h: vec![],
            lb: vec![f64::NEG_INFINITY; vals.len()],
            ub: vec![f64::INFINITY; vals.len()],
        }
    }

    /// **The plain sum does not merely lose digits here — it loses the
    /// answer.** `1e16 + 1 − 1e16` left to right is `0.0` in `f64`: the `1`
    /// falls off the end of the accumulator and never comes back. The exact
    /// row value is `1.0`, so the estimator would read a converged residual
    /// where the truth is `1.0`, and `sigma_forward_error_is_small` would
    /// certify a point it should reject.
    ///
    /// This is the mechanism behind the `0.29×`–`5.4×` spread recorded at the
    /// call site, isolated to a case whose exact answer is known by
    /// construction rather than by a reference implementation — every value
    /// here is exactly representable, so `1.0` is arithmetic, not a
    /// tolerance.
    ///
    /// | change | effect |
    /// |---|---|
    /// | restore `prob.p_mul` + a plain `+= c` | reads `0.0`; this test fails |
    /// | drop the `lo` correction term when summing | reads `0.0`; this test fails |
    /// | drop the `mul_add` product-error term | the scaled arm below fails |
    #[test]
    fn the_compensated_residual_survives_a_cancelling_row() {
        // Row 0 of `P` is (1e16, 1, -1e16) and `x = (1, 1, 1)`, so
        // `(Px)₀ = 1.0` exactly and `c₀ = 0`.
        let prob = row_problem(&[1e16, 1.0, -1e16], 0.0);
        let x = vec![1.0, 1.0, 1.0];

        let mut plain = vec![0.0; prob.n];
        prob.p_mul(&x, &mut plain);
        assert_eq!(
            plain[0], 0.0,
            "the premise: the plain traversal loses the row entirely"
        );

        // `residual_compensated` returns `−(Px + c)`, the affine-scaling
        // right-hand side, so the exact row value `1.0` comes back negated.
        let got = residual_compensated(&prob, &x);
        assert_eq!(
            got[0], -1.0,
            "compensated residual must recover the exact row value"
        );
    }

    /// The same row with a non-unit `x`, so the *products* cancel rather than
    /// the stored coefficients. This is the half `two_sum` alone cannot fix:
    /// `1e16 · 3` and `−1e16 · 3` are exact, but `1 · 0.1` is not, and the
    /// `mul_add` term is what carries that product's rounding error.
    #[test]
    fn the_product_error_term_is_carried_too() {
        let prob = row_problem(&[1e16, 1.0, -1e16], 0.0);
        let x = vec![3.0, 0.1, 3.0];
        // Exact: 1e16·3 + 1·0.1 + (−1e16)·3 = 0.1 (the `f64` nearest 0.1),
        // negated by the `−(Px + c)` convention.
        let got = residual_compensated(&prob, &x);
        assert!(
            (got[0] + 0.1_f64).abs() <= f64::EPSILON,
            "expected the f64 nearest −0.1, got {}",
            got[0]
        );
    }
}

#[cfg(test)]
mod complementarity_scale_tests {
    //! gh #880: the slack scale in [`super::sigma_complementarity_is_genuine`]
    //! must not collapse to zero on a bound of `0`.

    use crate::cones::CompositeCone;
    use crate::qp::{QpProblem, QpSolution, QpStatus};

    /// A variable resting on `lb = 0` with a converged slack and a large
    /// multiplier. `z·slack` exceeds an absolute `tol` on the multiplier's
    /// magnitude alone, so the guard falls through to its two ratio tests; the
    /// slack one is the escape that must fire.
    ///
    /// Without the `max(1, ·)` floor the scale is `max(|0|, |0|) = 0`, so
    /// `|1e-16| <= cut·0` is false and a converged point is declared
    /// non-complementary. The multiplier test cannot save it — the multiplier
    /// is genuinely the dominant term in its row, which is the whole point of
    /// an active bound.
    ///
    /// | change | effect |
    /// |---|---|
    /// | drop `.max(1.0)` from `negligible` | this test fails |
    #[test]
    fn a_converged_slack_on_a_zero_bound_is_negligible() {
        let prob = QpProblem {
            n: 1,
            p_lower: vec![],
            c: vec![1e10],
            a: vec![],
            b: vec![],
            g: vec![],
            h: vec![],
            lb: vec![0.0],
            ub: vec![f64::INFINITY],
        };
        let sol = QpSolution {
            status: QpStatus::Optimal,
            // Converged: on the bound to within one ulp of the scale.
            x: vec![1e-16],
            y: vec![],
            z: vec![],
            z_lb: vec![1e10],
            z_ub: vec![0.0],
            obj: 1e-6,
            iters: 1,
            iterates: vec![],
        };
        // `z·slack = 1e10 · 1e-16 = 1e-6`, above `tol`, so the absolute arm
        // does not apply and the ratio tests decide.
        let dscale = vec![1e10];
        assert!(
            super::sigma_complementarity_is_genuine(
                &prob,
                &CompositeCone::single_nonneg(0),
                &sol,
                1e-8,
                1e-6,
                &dscale,
            ),
            "a slack of 1e-16 on a bound of 0 is complementary; the scale must \
             not collapse to zero underneath it"
        );
    }
}

#[cfg(test)]
mod sigma_crossover_rerecord_tests {
    //! gh#880 follow-up: the `σ` demotion must describe the point being
    //! returned, not the one `maybe_crossover` replaced.
    //!
    //! Unit tests rather than a fixture because the path is very nearly
    //! unreachable by construction — `σ` engages only when
    //! `max(‖P‖∞, ‖c‖∞)·ε > tol`, which 1 of 79 CLI fixtures, 0 of 138
    //! Maros-Mészáros problems and 0 of 150 purpose-built degenerate LPs
    //! with `‖c‖∞` from `1e8` to `1e13` satisfy — while the consequence
    //! is not small: gh#888 reroutes `ProblemClass::Lp` on
    //! `OptimalInaccurate`, so a stale demotion discards a
    //! crossover-purified **exact vertex** and re-solves on the NLP arm.
    //!
    //! All three branches, because the rule branches.
    //!
    //! | mutation | what goes red |
    //! |---|---|
    //! | drop the `before != sol.x` guard | `an_unmoved_answer_keeps_its_recorded_verdict` |
    //! | return `recorded` unconditionally | `a_crossover_that_moved_the_answer_re_asks` |
    //! | drop the `None` arm (always re-ask) | `no_recorded_verdict_means_nothing_to_re_ask` |

    use super::{QpSolution, QpStatus, sigma_verdict_after_crossover};
    use crate::qp::{QpProblem, Triplet};

    /// `min ½‖x‖² − xᵀe`, whose unconstrained minimiser is `x = e`.
    /// `P = I` so the forward-error estimator is exactly `‖x − e‖`.
    fn unit_problem(n: usize) -> QpProblem {
        QpProblem {
            n,
            p_lower: (0..n).map(|i| Triplet::new(i, i, 1.0)).collect(),
            c: vec![-1.0; n],
            a: vec![],
            b: vec![],
            g: vec![],
            h: vec![],
            lb: vec![f64::NEG_INFINITY; n],
            ub: vec![f64::INFINITY; n],
        }
    }

    fn solution_at(x: Vec<f64>) -> QpSolution {
        QpSolution {
            status: QpStatus::Optimal,
            x,
            y: vec![],
            z: vec![],
            z_lb: vec![],
            z_ub: vec![],
            obj: 0.0,
            iters: 0,
            iterates: vec![],
        }
    }

    /// No verdict was recorded, so there is nothing to re-ask and the
    /// estimator must not run — this is the ordinary path, and it pays
    /// neither the clone nor the back-solve.
    #[test]
    fn no_recorded_verdict_means_nothing_to_re_ask() {
        let prob = unit_problem(3);
        // A point far from the optimum, which the estimator *would*
        // reject if it were consulted. `None` says it is not.
        let sol = solution_at(vec![100.0, 100.0, 100.0]);
        assert!(!sigma_verdict_after_crossover(
            &prob, &sol, None, 1e-8, false
        ));
        assert!(sigma_verdict_after_crossover(&prob, &sol, None, 1e-8, true));
    }

    /// Crossover declined, so the recorded verdict still describes the
    /// answer and stands unchanged — including when it demoted.
    #[test]
    fn an_unmoved_answer_keeps_its_recorded_verdict() {
        let prob = unit_problem(3);
        let x = vec![1.0, 1.0, 1.0];
        let sol = solution_at(x.clone());
        // Recorded `true` on a point that is in fact exact: the verdict
        // is carried through regardless, because nothing moved.
        assert!(sigma_verdict_after_crossover(
            &prob,
            &sol,
            Some(&x),
            1e-8,
            true
        ));
        assert!(!sigma_verdict_after_crossover(
            &prob,
            &sol,
            Some(&x),
            1e-8,
            false
        ));
    }

    /// Crossover moved the answer, so the verdict is re-asked of the new
    /// point — and a demotion recorded about the interior iterate is
    /// dropped when the vertex it was replaced by is exact.
    ///
    /// This is the case gh#888's reroute turns from a label into a
    /// discarded answer.
    #[test]
    fn a_crossover_that_moved_the_answer_re_asks() {
        let prob = unit_problem(3);
        let interior = vec![0.5, 0.5, 0.5];
        // The purified vertex: the exact minimiser of `unit_problem`.
        let exact = solution_at(vec![1.0, 1.0, 1.0]);
        assert!(
            !sigma_verdict_after_crossover(&prob, &exact, Some(&interior), 1e-8, true),
            "a demotion about the discarded interior iterate survived onto \
             the exact vertex that replaced it"
        );
        // ...and the re-ask is a measurement, not a clear: a moved answer
        // that is still far from optimal stays demoted.
        let far = solution_at(vec![1.0e3, 1.0e3, 1.0e3]);
        assert!(sigma_verdict_after_crossover(
            &prob,
            &far,
            Some(&interior),
            1e-8,
            false
        ));
    }
}

#[cfg(test)]
mod kkt_row_elim_tests {
    //! gh#1243: eliminating single-column orthant rows from the factored KKT
    //! must leave the *full* system the drivers solve unchanged — its
    //! solution, its product, its inertia — and must hand the drivers back
    //! their value array bit for bit.
    //!
    //! The fixture is built to reach every branch of the detection rule:
    //! bound pairs on one column (two eliminated rows sharing an `(x, x)`
    //! entry), a lone bound, a user singleton row with a non-unit
    //! coefficient, a singleton written as two duplicate triplets, a row with
    //! two columns (kept), a single-column row inside a second-order cone
    //! (kept: not orthant), a fixed column and one boxed narrower than
    //! `NARROW_BOX` (both kept: their two slacks vanish together), a wide box
    //! written with a non-unit coefficient (eliminated), and a PSD `P`.
    use super::{KktStructure, triplet_matvec};
    use crate::cones::{CompositeCone, ConeSpec};
    use crate::qp::{QpProblem, Triplet};
    use pounce_common::types::Index;
    use pounce_feral::FeralSolverInterface;
    use pounce_linsol::Factorization;

    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*state >> 11) as f64) / ((1u64 << 53) as f64)
    }

    /// `(problem, cone, rows the rule must eliminate)`.
    fn fixture() -> (QpProblem, CompositeCone, Vec<usize>) {
        let n = 10;
        let t = Triplet::new;
        // Orthant block A: rows 0..6.
        //   0: x0 + x1 ≤ ·        (two columns: kept)
        //   1: 2.5·x2 ≤ ·         (user singleton: eliminated)
        //   2: 0.75·x3 + 0.25·x3  (duplicate triplets, one column: eliminated)
        //   3: x4 - x5 + x6 ≤ ·   (kept)
        //   4: x1 ≤ u             (bound: eliminated)
        //   5: -x1 ≤ -l           (bound on the same column: eliminated)
        // SOC block: rows 6..9 — row 7 touches only x0 (kept: not orthant).
        // Orthant block B: rows 9..11 — two more bounds.
        let g = vec![
            t(0, 0, 1.0),
            t(0, 1, 1.0),
            t(1, 2, 2.5),
            t(2, 3, 0.75),
            t(2, 3, 0.25),
            t(3, 4, 1.0),
            t(3, 5, -1.0),
            t(3, 6, 1.0),
            t(4, 1, 1.0),
            t(5, 1, -1.0),
            t(6, 4, -1.0),
            t(6, 5, 0.5),
            t(7, 0, -2.0),
            t(8, 6, 1.0),
            t(8, 2, 0.3),
            t(9, 6, -1.0),
            t(10, 0, 1.0),
            // Orthant block C: rows 11..17 — three boxed columns.
            //   11, 12: x7 ∈ [0.5, 0.5]           (fixed: kept)
            //   13, 14: x8 ∈ [1, 1 + 1e-12]       (narrower than NARROW_BOX: kept)
            //   15, 16: x9 ∈ [−1, 2], as 2·x9 ≤ 4 (wide, scaled row: eliminated)
            t(11, 7, 1.0),
            t(12, 7, -1.0),
            t(13, 8, 1.0),
            t(14, 8, -1.0),
            t(15, 9, 2.0),
            t(16, 9, -1.0),
        ];
        let mut h = vec![1.0; 17];
        h[11..17].copy_from_slice(&[0.5, -0.5, 1.0 + 1e-12, -1.0, 4.0, 1.0]);
        let prob = QpProblem {
            n,
            p_lower: vec![t(0, 0, 2.0), t(1, 0, 0.5), t(1, 1, 1.0), t(4, 4, 3.0)],
            c: vec![1.0, -1.0, 0.5, 0.0, 2.0, -0.5, 1.5, 0.3, -0.2, 0.7],
            a: vec![t(0, 0, 1.0), t(0, 3, 1.0), t(1, 5, 1.0), t(1, 6, -2.0)],
            b: vec![1.0, 0.5],
            g,
            h,
            lb: Vec::new(),
            ub: Vec::new(),
        };
        let cone = CompositeCone::from_specs(&[
            ConeSpec::Nonneg(6),
            ConeSpec::SecondOrder(3),
            ConeSpec::Nonneg(8),
        ]);
        (prob, cone, vec![1, 2, 4, 5, 9, 10, 15, 16])
    }

    /// A strictly interior `(s, z)`: positive on the orthant rows, inside the
    /// Lorentz cone on the SOC rows.
    fn interior(seed: u64) -> (Vec<f64>, Vec<f64>) {
        let mut st = seed;
        let mut s: Vec<f64> = (0..17).map(|_| 0.05 + 3.0 * lcg(&mut st)).collect();
        let mut z: Vec<f64> = (0..17).map(|_| 0.05 + 3.0 * lcg(&mut st)).collect();
        s[6..9].copy_from_slice(&[2.0, 0.3, -0.4]);
        z[6..9].copy_from_slice(&[1.5, -0.2, 0.5]);
        (s, z)
    }

    fn values(kkt: &KktStructure, cone: &CompositeCone, s: &[f64], z: &[f64]) -> Vec<f64> {
        let mut v = kkt.values.clone();
        kkt.update_blocks(cone, s, z, 1e-8, &mut v);
        kkt.update_eq_reg(1e-7, &mut v);
        kkt.update_primal_reg(1e-6, &mut v);
        v
    }

    fn factor(kkt: &KktStructure, vals: &[f64]) -> Factorization {
        Factorization::with_pattern(
            kkt.fact_dim as Index,
            &kkt.airn,
            &kkt.ajcn,
            kkt.factor_values(vals.to_vec()),
            Box::new(FeralSolverInterface::new()),
        )
        .expect("the fixture's KKT factors")
    }

    fn rel_diff(a: &[f64], b: &[f64]) -> f64 {
        let scale = a.iter().chain(b).fold(1.0f64, |m, v| m.max(v.abs()));
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max)
            / scale
    }

    #[test]
    fn detection_takes_exactly_the_single_column_orthant_rows() {
        let (prob, cone, want) = fixture();
        let red = KktStructure::build(&prob, &cone, 1e-8, true);
        assert_eq!(red.elim.zrow, want);
        assert_eq!(red.elim.col, vec![2, 3, 1, 1, 6, 0, 9, 9]);
        // Duplicate triplets summed in input order, from 0.0, as the
        // in-matrix entry would have been.
        assert_eq!(
            red.elim.coef,
            vec![2.5, 0.0 + 0.75 + 0.25, 1.0, -1.0, -1.0, 1.0, 2.0, -1.0]
        );
        let full = KktStructure::build(&prob, &cone, 1e-8, false);
        assert_eq!(full.n_eliminated(), 0);
        assert_eq!(full.fact_dim, full.dim);
        assert_eq!(red.dim, full.dim, "the drivers' layout must not change");
        assert_eq!(red.fact_dim, full.dim - want.len());
        assert_eq!(red.values.len(), red.airn.len() + want.len());
    }

    #[test]
    fn the_full_product_is_unchanged() {
        let (prob, cone, _) = fixture();
        let full = KktStructure::build(&prob, &cone, 1e-8, false);
        let red = KktStructure::build(&prob, &cone, 1e-8, true);
        for seed in 1..6 {
            let (s, z) = interior(seed);
            let (vf, vr) = (values(&full, &cone, &s, &z), values(&red, &cone, &s, &z));
            let mut st = seed * 977;
            let x: Vec<f64> = (0..full.dim).map(|_| lcg(&mut st) - 0.5).collect();
            let mut yf = vec![0.0; full.dim];
            let mut yr = vec![0.0; full.dim];
            full.matvec(&vf, &x, &mut yf);
            red.matvec(&vr, &x, &mut yr);
            let mut yt = vec![0.0; full.dim];
            triplet_matvec(&full.airn, &full.ajcn, &vf, &x, &mut yt);
            assert_eq!(
                yf, yt,
                "with nothing eliminated, matvec is the triplet product"
            );
            assert!(
                rel_diff(&yf, &yr) < 1e-14,
                "seed {seed}: {}",
                rel_diff(&yf, &yr)
            );
        }
    }

    #[test]
    fn the_reduced_factor_solves_the_full_system() {
        let (prob, cone, _) = fixture();
        let full = KktStructure::build(&prob, &cone, 1e-8, false);
        let red = KktStructure::build(&prob, &cone, 1e-8, true);
        for seed in 1..6 {
            let (s, z) = interior(seed);
            let (vf, vr) = (values(&full, &cone, &s, &z), values(&red, &cone, &s, &z));
            let mut ff = factor(&full, &vf);
            let mut fr = factor(&red, &vr);
            let mut st = seed * 31;
            let b: Vec<f64> = (0..full.dim).map(|_| lcg(&mut st) - 0.5).collect();
            let (mut uf, mut ur) = (b.clone(), b.clone());
            full.solve(&mut ff, &vf, &mut uf).unwrap();
            red.solve(&mut fr, &vr, &mut ur).unwrap();
            assert!(
                rel_diff(&uf, &ur) < 1e-10,
                "seed {seed}: {}",
                rel_diff(&uf, &ur)
            );
            // And it is a solution of the full system, not merely close to
            // the other one.
            let mut ku = vec![0.0; full.dim];
            full.matvec(&vf, &ur, &mut ku);
            assert!(
                rel_diff(&ku, &b) < 1e-10,
                "seed {seed}: residual {}",
                rel_diff(&ku, &b)
            );
        }
    }

    #[test]
    fn each_eliminated_row_takes_exactly_one_negative_eigenvalue() {
        let (prob, cone, want) = fixture();
        let full = KktStructure::build(&prob, &cone, 1e-8, false);
        let red = KktStructure::build(&prob, &cone, 1e-8, true);
        for seed in 1..6 {
            let (s, z) = interior(seed);
            let ff = factor(&full, &values(&full, &cone, &s, &z));
            let fr = factor(&red, &values(&red, &cone, &s, &z));
            let (nf, nr) = (
                ff.number_of_neg_evals().expect("feral reports inertia"),
                fr.number_of_neg_evals().expect("feral reports inertia"),
            );
            assert_eq!(nf as usize - nr as usize, want.len(), "seed {seed}");
        }
    }

    #[test]
    fn refactor_hands_the_value_array_back_bit_for_bit() {
        let (prob, cone, _) = fixture();
        let red = KktStructure::build(&prob, &cone, 1e-8, true);
        let (s, z) = interior(3);
        let mut fr = factor(&red, &values(&red, &cone, &s, &z));
        let (s2, z2) = interior(4);
        let mut v2 = values(&red, &cone, &s2, &z2);
        let before = v2.clone();
        red.refactor(&mut fr, &mut v2).unwrap();
        assert_eq!(
            v2.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            before.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "the folded (x, x) entries must be restored exactly"
        );
        // The refactored factor is the one for `v2`, not for `v`.
        let mut fresh = factor(&red, &v2);
        let b: Vec<f64> = (0..red.dim).map(|i| (i as f64).sin()).collect();
        let (mut u1, mut u2) = (b.clone(), b.clone());
        red.solve(&mut fr, &v2, &mut u1).unwrap();
        red.solve(&mut fresh, &v2, &mut u2).unwrap();
        assert!(rel_diff(&u1, &u2) < 1e-12);
    }

    /// The guard's branch: an eliminated row whose `(z, z)` value is not a
    /// finite negative number makes `refactor` report `Singular` — the
    /// signal the HSDE escalates on — and leaves the values untouched.
    #[test]
    fn a_non_negative_eliminated_diagonal_is_reported_singular() {
        let (prob, cone, _) = fixture();
        let red = KktStructure::build(&prob, &cone, 1e-8, true);
        let (s, z) = interior(2);
        let mut fr = factor(&red, &values(&red, &cone, &s, &z));
        for bad in [0.0, -0.0, 1e-3, f64::NAN, f64::NEG_INFINITY] {
            let mut v = values(&red, &cone, &s, &z);
            v[red.elim.vpos + 2] = bad;
            let before: Vec<u64> = v.iter().map(|x| x.to_bits()).collect();
            assert_eq!(
                red.refactor(&mut fr, &mut v),
                Err(pounce_linsol::FactorizationError::Singular),
                "v = {bad}"
            );
            assert_eq!(v.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), before);
        }
        // A genuine negative `v` can still overflow the fold: with a = 2.5,
        // a²/v at v = −1e-308 is −6.25e308, past `f64::MAX`.
        let mut v = values(&red, &cone, &s, &z);
        v[red.elim.vpos] = -1e-308;
        assert_eq!(
            red.refactor(&mut fr, &mut v),
            Err(pounce_linsol::FactorizationError::Singular)
        );
        // And the ordinary case still factors.
        let mut v = values(&red, &cone, &s, &z);
        assert!(red.refactor(&mut fr, &mut v).is_ok());
    }
}

#[cfg(test)]
mod issue1351_inaccurate_runaway_tests {
    use super::*;
    use crate::qp::Triplet;
    use pounce_feral::FeralSolverInterface;

    fn backend() -> Box<dyn SparseSymLinearSolverInterface> {
        Box::new(FeralSolverInterface::new())
    }

    /// `P = 400·[[1,-1,0],[-1,1,0],[0,0,1]] + eps·ddᵀ` with `d = (1,1,0)`,
    /// `c = (0,-1,-3)`, `x₀ ≥ -4`, `x₁ ≥ 3`, `x₂ ≤ -2`. `eps = 0` is gh#1351's
    /// unbounded model; `eps > 0` is bounded, optimum near `t = 1/(4eps)`.
    fn model(eps: f64) -> QpProblem {
        QpProblem {
            n: 3,
            p_lower: vec![
                Triplet::new(0, 0, 400.0 + eps),
                Triplet::new(1, 0, -400.0 + eps),
                Triplet::new(1, 1, 400.0 + eps),
                Triplet::new(2, 2, 400.0),
            ],
            c: vec![0.0, -1.0, -3.0],
            a: vec![],
            b: vec![],
            g: vec![],
            h: vec![],
            lb: vec![-4.0, 3.0, crate::qp::NEG_INF],
            ub: vec![crate::qp::POS_INF, crate::qp::POS_INF, -2.0],
        }
    }

    /// The point the HSDE stopped on in the issue, far out along `d`.
    fn inaccurate(status: QpStatus, t: f64) -> QpSolution {
        QpSolution {
            status,
            x: vec![t, t + 1.25e-3, -2.0],
            y: vec![],
            z: vec![],
            z_lb: vec![0.0; 3],
            z_ub: vec![0.0; 3],
            obj: -t,
            iters: 18,
            iterates: Vec::new(),
        }
    }

    #[test]
    fn unbounded_inaccurate_point_becomes_dual_infeasible() {
        let mut mk = backend;
        let out = inaccurate_runaway_is_unbounded(
            &model(0.0),
            inaccurate(QpStatus::OptimalInaccurate, 3.12e8),
            1e-8,
            &mut mk,
        );
        assert_eq!(out.status, QpStatus::DualInfeasible);
        assert!(
            (out.x[0] - out.x[1]).abs() < 1e-9 * out.x[0].abs(),
            "{:?}",
            out.x
        );
        assert!(
            out.x[0] > 0.0 && out.x[2].abs() < 1e-9 * out.x[0],
            "{:?}",
            out.x
        );
    }

    /// The reject branch: the same point on a *bounded* model (positive
    /// curvature `eps` along `d`) keeps its `OptimalInaccurate`. The projection
    /// onto `null(P)` keeps the `eps` mode (`eps` is below the `1e-10·‖P‖`
    /// shift), and its curvature is far above the `1e-20` floor.
    #[test]
    fn bounded_near_ray_keeps_its_status() {
        for eps in [1e-6, 1e-9, 1e-12] {
            let mut mk = backend;
            let out = inaccurate_runaway_is_unbounded(
                &model(eps),
                inaccurate(QpStatus::OptimalInaccurate, 3.12e8),
                1e-8,
                &mut mk,
            );
            assert_eq!(out.status, QpStatus::OptimalInaccurate, "eps = {eps}");
            assert_eq!(out.x[0], 3.12e8);
        }
    }

    /// PR #1352 review: the model above plus `x₃, x₄ ∈ [0, 10]` tied by
    /// `x₃ + x₄ = 1`. `eps = 0` is unbounded along `(1, 1, 0, 0, 0)`; `eps > 0`
    /// is bounded.
    fn model_with_row(eps: f64) -> QpProblem {
        let mut p = model(eps);
        p.n = 5;
        p.c.extend([0.0, 0.0]);
        p.lb.extend([0.0, 0.0]);
        p.ub.extend([10.0, 10.0]);
        p.a = vec![Triplet::new(0, 3, 1.0), Triplet::new(0, 4, 1.0)];
        p.b = vec![1.0];
        p
    }

    /// Where the HSDE stopped on that model at `s = 1e4`: `‖x‖∞ ~ 5e6`, so
    /// the feasible point's `x₃ = x₄ = 0.5` is `1e-7` of the ray.
    fn row_point(t: f64) -> Vec<f64> {
        vec![t, t + 1.25e-3, -2.0, 0.5, 0.5]
    }

    /// Both stages, each branch. The `null(P)` projection alone cannot
    /// certify the unbounded model (the offset sits on columns `P` does not
    /// touch, so `Au = 2e-7` fails the row slack); the constrained one can,
    /// and refuses every bounded near-ray.
    #[test]
    fn constrained_projection_removes_the_row_offset_and_only_that() {
        let x = row_point(5e6);
        let mut mk = backend;
        let unbounded = model_with_row(0.0);
        // `recession_rescue` now runs both stages itself (gh#1034), so stage 1
        // is checked here on its own: the direction as returned, then its
        // `null(P)` projection.
        assert!(
            !crate::active_set::recession_ray_certifies(&unbounded, &x)
                && crate::active_set::null_p_projection_rescue(&unbounded, &[&x], &mut mk)
                    .is_none(),
            "stage 1 must not reach this case, or the test below is not about stage 2"
        );
        let d = crate::active_set::constrained_recession_rescue(&unbounded, &x, &mut mk)
            .expect("constrained projection certifies the ray");
        assert!(d[3].abs() < 1e-12 && d[4].abs() < 1e-12, "{d:?}");
        let out = inaccurate_runaway_is_unbounded(
            &unbounded,
            QpSolution {
                x: x.clone(),
                z_lb: vec![0.0; 5],
                z_ub: vec![0.0; 5],
                y: vec![0.0],
                ..inaccurate(QpStatus::OptimalInaccurate, 0.0)
            },
            1e-8,
            &mut mk,
        );
        assert_eq!(out.status, QpStatus::DualInfeasible);
        for eps in [1e-6, 1e-9, 1e-12] {
            let bounded = model_with_row(eps);
            assert!(
                crate::active_set::constrained_recession_rescue(&bounded, &x, &mut mk).is_none(),
                "eps = {eps}"
            );
        }
        // A ray the bounds block: `x₁ ≤ 1e7` makes `(1, 1, 0, 0, 0)` leave
        // the box, and no projection may hide that.
        let mut blocked = model_with_row(0.0);
        blocked.ub[1] = 1e7;
        assert!(
            crate::active_set::constrained_recession_rescue(&blocked, &x, &mut mk).is_none(),
            "blocked"
        );
    }

    /// An `Optimal` is asked where its dual residual is above
    /// `tol`: only the allowance for rounding made it one.
    #[test]
    fn an_optimum_by_the_allowance_for_rounding_is_asked() {
        for (tol, want) in [(1e-8, QpStatus::DualInfeasible), (1e3, QpStatus::Optimal)] {
            let mut mk = backend;
            let far = inaccurate(QpStatus::Optimal, 3.12e8);
            let out = inaccurate_runaway_is_unbounded(&model(0.0), far, tol, &mut mk);
            assert_eq!(out.status, want, "tol = {tol}");
        }
    }

    /// `min c'x` over `x0 - x1 <= 1`, `x >= 0`, with `x1` free to grow.
    fn lp(c: [f64; 2]) -> QpProblem {
        QpProblem {
            n: 2,
            p_lower: vec![],
            c: c.to_vec(),
            a: vec![],
            b: vec![],
            g: vec![Triplet::new(0, 0, 1.0), Triplet::new(0, 1, -1.0)],
            h: vec![1.0],
            lb: vec![0.0; 2],
            ub: vec![],
        }
    }

    fn lp_point(z: f64) -> QpSolution {
        QpSolution {
            x: vec![1.0, 0.0],
            z: vec![z],
            z_lb: vec![0.0; 2],
            z_ub: vec![0.0; 2],
            ..inaccurate(QpStatus::Optimal, 0.0)
        }
    }

    /// Any `1 <= z <= 2` proves `min -x0 + 2 x1` bounded. Multipliers a little
    /// outside are brought there, and from far off nothing is said.
    #[test]
    fn multipliers_of_a_bounded_lp_rule_a_ray_out() {
        for (z, want) in [
            (1.0, true),
            (1.0 - 3e-7, true),
            (0.99, true),
            (2.01, true),
            (-1.0, false),
            (1e6, false),
        ] {
            let out = multipliers_rule_out_a_ray(&lp([-1.0, 2.0]), &lp_point(z));
            assert_eq!(out, want, "z = {z}");
        }
    }

    /// Along `(1, 1)` the objective `-x0 + (1 - fall) x1` falls by `fall`. No
    /// multipliers rule that out, down to the least a certificate asks for.
    #[test]
    fn multipliers_never_rule_out_a_ray_that_is_there() {
        for fall in [1.0, 1e-3, 1.01e-7] {
            let p = lp([-1.0, 1.0 - fall]);
            assert!(crate::active_set::recession_ray_certifies(&p, &[1.0, 1.0]));
            for z in [1.0, 1.0 - fall, 1.0 - 0.5 * fall, 0.0, 9.0] {
                assert!(
                    !multipliers_rule_out_a_ray(&p, &lp_point(z)),
                    "fall = {fall}, z = {z}"
                );
            }
        }
    }

    /// Free variables and equality rows: `min x0 + x1` over `x0 + x1 = 1` is
    /// bounded, `min x0` over it is not.
    #[test]
    fn multipliers_of_an_equality_row() {
        let p = |c: [f64; 2]| QpProblem {
            a: vec![Triplet::new(0, 0, 1.0), Triplet::new(0, 1, 1.0)],
            b: vec![1.0],
            g: vec![],
            h: vec![],
            lb: vec![],
            ..lp(c)
        };
        let s = QpSolution {
            y: vec![0.3],
            z: vec![],
            ..lp_point(0.0)
        };
        assert!(multipliers_rule_out_a_ray(&p([1.0, 1.0]), &s));
        assert!(!multipliers_rule_out_a_ray(&p([1.0, 0.0]), &s));
    }

    /// Nothing is claimed of a QP: rounding in `P` can bound what the model it
    /// stands for does not.
    #[test]
    fn multipliers_say_nothing_of_a_qp() {
        let mut p = lp([-1.0, 2.0]);
        assert!(multipliers_rule_out_a_ray(&p, &lp_point(1.0)));
        p.p_lower = vec![Triplet::new(0, 0, 1.0)];
        assert!(!multipliers_rule_out_a_ray(&p, &lp_point(1.0)));
    }

    /// Any other status passes through untouched even on the unbounded model.
    #[test]
    fn other_statuses_are_not_asked() {
        for status in [QpStatus::IterationLimit, QpStatus::NumericalFailure] {
            let mut mk = backend;
            let out = inaccurate_runaway_is_unbounded(
                &model(0.0),
                inaccurate(status, 3.12e8),
                1e-8,
                &mut mk,
            );
            assert_eq!(out.status, status);
        }
    }
}

/// When a conic verdict of the solve as given ends [`in_natural_units`].
#[cfg(test)]
mod verdict_in_natural_units_tests {
    use super::*;
    use crate::qp::Triplet;

    /// `x ≤ −1` and `x ≥ 1`, or only the first of them, in rows of `10⁻⁶`.
    fn model(rows: usize) -> (QpProblem, Vec<ConeSpec>) {
        let prob = QpProblem {
            n: 1,
            p_lower: vec![],
            c: vec![1.0],
            a: vec![],
            b: vec![],
            g: (0..rows)
                .map(|i| Triplet::new(i, 0, [1e-6, -1e-6][i]))
                .collect(),
            h: vec![-1e-6; rows],
            lb: vec![],
            ub: vec![],
        };
        (prob, vec![ConeSpec::Psd(1); rows])
    }

    /// The number of solves, where the first ends with this verdict and ray.
    fn solves(rows: usize, status: QpStatus, x: f64, z: &[f64]) -> usize {
        let (prob, cones) = model(rows);
        let mut calls = 0;
        in_natural_units(&prob, &cones, &QpOptions::default(), |_, _, _| {
            calls += 1;
            QpSolution {
                status,
                ..failed_solution(&prob, vec![x], vec![], z.to_vec(), 0)
            }
        });
        calls
    }

    #[test]
    fn a_ray_that_proves_it_stands() {
        assert_eq!(solves(2, QpStatus::PrimalInfeasible, 0.0, &[1.0, 1.0]), 1);
        assert_eq!(solves(1, QpStatus::DualInfeasible, -1.0, &[0.0]), 1);
    }

    #[test]
    fn a_ray_that_proves_nothing_does_not() {
        assert_eq!(solves(2, QpStatus::PrimalInfeasible, 0.0, &[1.0, 0.0]), 2);
        // `x = 1` leaves the first row, `x = −1` the second.
        assert_eq!(solves(1, QpStatus::DualInfeasible, 1.0, &[0.0]), 2);
        assert_eq!(solves(2, QpStatus::DualInfeasible, -1.0, &[0.0, 0.0]), 2);
    }
}

/// gh#1429: what [`scale_relative_stop`] excuses when `c`, `b`, `h` and `s`
/// are all `O(1)`.
#[cfg(test)]
mod issue1429_round_off_floor_tests {
    use super::*;
    use crate::qp::Triplet;

    const TOL: f64 = 1e-8;

    /// `P = p·I` on two variables, the row `a·x0 = b` with `b` at most `O(1)`
    /// unless the test says otherwise. At `x = (1, 1)` each stationarity entry
    /// has terms of size `p`.
    fn stops(p: f64, a: f64, b: f64, r_p: f64, r_d: f64) -> bool {
        let prob = QpProblem {
            n: 2,
            p_lower: vec![Triplet::new(0, 0, p), Triplet::new(1, 1, p)],
            c: vec![1.0, 1.0],
            a: vec![Triplet::new(0, 0, a)],
            b: vec![b],
            g: vec![],
            h: vec![],
            lb: vec![],
            ub: vec![],
        };
        scale_relative_stop(
            &prob,
            &[1.0, 1.0],
            &[0.0],
            &[],
            &[],
            &[r_p],
            &[],
            &[0.0, r_d],
            0.0,
            1.0,
            TOL,
        )
    }

    #[test]
    fn a_dual_residual_at_its_own_round_off_floor_stops() {
        // 64·ε·1e9 = 1.4e-5.
        assert!(stops(1e9, 1.0, 1.0, 0.0, 1e-6));
    }

    #[test]
    fn a_dual_residual_above_the_floor_does_not() {
        // `tol·(1 + scale)` would pass both of these.
        assert!(!stops(1e9, 1.0, 1.0, 0.0, 1e-4));
        assert!(!stops(1e9, 1.0, 1.0, 0.0, 5.0));
    }

    #[test]
    fn ordinary_terms_keep_the_absolute_test() {
        assert!(!stops(1.0, 1.0, 1.0, 0.0, 2.0 * TOL));
        assert!(stops(1.0, 1.0, 1.0, 0.0, 0.5 * TOL));
    }

    #[test]
    fn a_primal_row_is_not_excused() {
        // The row's terms are `1e9` too, but feasibility stays absolute.
        assert!(!stops(1e9, 1e9, 1.0, 1e-6, 0.0));
    }

    #[test]
    fn large_data_still_opens_the_relative_test() {
        // `b = 1e9` is past the crossover: the row and the stationarity entry
        // are read relative to their own terms, as before.
        assert!(stops(1e9, 1e9, 1e9, 1.0, 1.0));
    }
}
