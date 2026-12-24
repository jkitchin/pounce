//! Backtracking line-search driver — port of
//! `Algorithm/IpBacktrackingLineSearch.{hpp,cpp}`.
//!
//! Owns the alpha-reduction loop, max-soc / second-order-correction
//! slot, watchdog mechanism, and the fallback to restoration. Phase 7
//! ships the alpha-loop for the filter line search; SOC and watchdog
//! land alongside the restoration phase (Phase 9).
//!
//! The contract with the acceptor is the trio
//! `(theta, phi, d_phi)` at the current iterate plus the trial
//! `(theta_trial, phi_trial)` per backtracking step. Trial-point
//! construction is `x_trial = x + α·dx`, `s_trial = s + α·ds`; the dual
//! step uses the same α for the filter acceptor (upstream
//! `IpBacktrackingLineSearch.cpp:702-728` — primal-dual share α
//! when no fraction-to-the-boundary truncation differs).
//!
//! `find_acceptable_trial_point` returns `Outcome::Accepted` on a
//! successful trial, `Outcome::TinyStep` when α drops below
//! `alpha_min`, and `Outcome::Failed` when the alpha loop exhausts
//! without acceptance (which the main loop maps to a restoration
//! attempt).

use crate::ipopt_cq::IpoptCqHandle;
use crate::ipopt_data::IpoptDataHandle;
use crate::ipopt_nlp::IpoptNlp;
use crate::iterates_vector::IteratesVector;
use crate::kkt::pd_search_dir_calc::PdSearchDirCalc;
use crate::line_search::filter_acceptor::AcceptDecision;
use crate::line_search::ls_acceptor::BacktrackingLsAcceptor;
use pounce_common::types::Number;
use std::cell::RefCell;
use std::rc::Rc;

/// Number of trial points the plain geometric sequence gets to itself
/// before [`BacktrackingLineSearch::next_alpha`]'s quadratic
/// interpolation is allowed to pick the next `alpha` (gh #818).
///
/// **The interpolation is a treatment for a long line search, and it is
/// only harmless where the line search is long.** gh #818 is a
/// quasi-Newton model whose *scale* is wrong by orders of magnitude in
/// the directions its curvature pairs do not span: the acceptable step
/// is `alpha ~ 4e-6`, and halving walks there in 19-20 trial points,
/// every one of them a full objective evaluation, every iteration. A
/// line search that accepts in two or three trials does not have that
/// problem, and interpolating into it replaces a step length the filter
/// was about to accept with a different one — a trajectory change
/// bought for nothing.
///
/// Measured, `scripts/sweep-fixtures.sh` against `a5e0a837`, 156
/// fixture-legs, every row taken against that one baseline. The `exact`
/// leg is byte-identical at every value, because `alpha_red_factor_min`
/// resolves to `alpha_red_factor` there, so every line below is an
/// `lbfgs` leg. **Bold is a status the baseline did not have.**
///
/// | this constant | legs moved | `cresc4` `RestoFailed`/1323 | `deb7` `ErrInStep`/1242 | `eigena2` `ErrInStep`/252 | `square_flowsheet_resto` `Infeasible`/3000 |
/// |---|---|---|---|---|---|
/// | 0 (interpolate always) | 12 | `Succeeded`/241 | **`RestoFailed`**/2381 | 131 | **`Succeeded`**/2393 |
/// | 2 | 7 | `RestoFailed`/215 | **`MaxIter`**/3000 | 170 | `Infeasible`/49 |
/// | 3 | 6 | `Succeeded`/226 | `ErrInStep`/1327 | 109 | `Infeasible`/2022 |
/// | 5 | 4 | `Succeeded`/264 | **`RestoFailed`**/455 | 91 | unmoved |
/// | **6** (shipped) | **4** | `Succeeded`/281 | `ErrInStep`/1010 | 201 | unmoved |
///
/// Six is the only value measured that gains a status and loses none.
/// `cresc4` is the gain at every gate that reaches it; what separates 6
/// from its neighbours is `deb7`, which changes verdict at 0, 2 **and
/// 5** and keeps `ErrorInStepComputation` only at 3 and 6, and of those
/// two only 6 shortens it (1242 -> 1010 against 3's 1327). The fourth
/// moving line at 5 and 6 is one objective digit on `hs13_bigstart` at
/// an unchanged iteration count.
///
/// **Why not 5, which an earlier revision shipped.** Two reasons, and
/// the second is the one that forced the change. `deb7` above is the
/// first. The second is `python/tests/test_starts_racing.py`: one
/// `_rastrigin_eq` line search in that suite reaches exactly 5-6 trial
/// points, so a gate of 5 interpolates into it and reroutes the whole
/// multistart race. Halving-against-fixed `solver_evals` over that
/// suite reads 1.022 with the interpolation off, **1.320 at gate 5**,
/// and 1.019 / 1.022 / 1.022 at gates 6 / 7 / 8 — two red assertions,
/// at 2870 `user_evals` and 2169 `solver_evals` against budgets of
/// 2800 and 2006. Six restores that suite to its interpolation-off
/// numbers (1949 `solver_evals` against 1951 off) without giving up
/// gh #818.
///
/// **`square_flowsheet_resto` is a pre-existing wrong verdict on the
/// baseline, not something a gate value creates.** An earlier revision
/// of this comment had it the other way round — that interpolating
/// from the first trial reports a model feasible by construction as
/// converged to a point of local infeasibility. Re-measured against
/// `a5e0a837`, the *baseline* is the `InfeasibleProblemDetected`/3000
/// line and gate 0 is what turns it into `SolveSucceeded`/2393. The
/// original measurement predates gh #817, which is in `main` now and
/// moved that fixture's `lbfgs` leg. Gates 5 and 6 do not touch the
/// line either way, so this constant is not the lever for it; it is
/// recorded here so the next reader does not inherit the inverted
/// claim.
///
/// It also fixes gh #818's own model. On the issue's quadratic at the
/// default memory `m = 6` and `limited_memory_initialization=scalar1`,
/// `before` being `alpha_red_factor_min` set equal to
/// `alpha_red_factor` — upstream's fixed sequence, bit for bit:
///
/// | | before gh #818 | **gated at 6** |
/// |---|---|---|
/// | `n = 4` (the report) | 76 | **22** |
/// | `n = 8`, `m = 10` | 74 | **61** |
///
/// The 8-variable case at the *default* memory is not on that list.
/// It is not closed by this change and is not closed by any gate:
/// see `issue_818_eight_variable_default_memory_does_not_stall` in
/// `pounce-rs/tests/issue_818_lbfgs_illconditioned_quadratic.rs`,
/// which carries the two-knob sweep showing it converging in 5 of 15
/// cells with no pattern. Tuning this constant to that cell is what
/// produced the gate of 5 and the racing regression above.
///
/// One cell of the 32-cell model sweep — `n = 8` at cond 1e12 with
/// `m = 6` — exited `Diverging_Iterates` at 352 under every gate in
/// {5, 8, 12, 20} and every `alpha_red_factor_min` measured, which is
/// what it looks like when the constant is not the variable. It was
/// not: the interpolation was reaching a *watchdog* trial excursion
/// that the divergence guard in `IpoptAlgorithm::iterate` then read as
/// unboundedness, on a point [`Self::handle_watchdog_failure`] had
/// already rejected and was holding a snapshot for. With that guard
/// fixed the cell no longer claims divergence — it reports
/// `Error_In_Step_Computation` at 521, still not a solve, but at a
/// better objective than the fixed sequence reaches in four times the
/// iterations (6.4e-11 against 2.8e-10 at `max_iter`). See
/// `pounce-rs/tests/watchdog_trial_is_not_a_divergence_verdict.rs`;
/// CHANGELOG.md carries the full grid.
///
/// Not a registered option. `alpha_red_factor_min = alpha_red_factor`
/// already turns the interpolation off entirely, which is the escape
/// hatch a caller needs; a second knob between "off" and "on" would be
/// one more number with no population behind it.
const ALPHA_INTERP_MIN_TRIALS: i32 = 6;

/// The smallest step the backtracking loop tries before it gives up on
/// the direction (gh#1217, gh#1226).
///
/// Upstream's loop is `while (alpha_primal >= alpha_min || n_steps == 0)`
/// with `alpha_min` from the acceptor's `CalculateAlphaMin` and nothing
/// else (`IpBacktrackingLineSearch.cpp:740`). The filter acceptor's value
/// is `alpha_min_frac · min(γ_θ, γ_φ·θ/(−∇φᵀd), δ·θ^{s_θ}/(−∇φᵀd)^{s_φ})`,
/// the last term only in the switching region `θ ≤ θ_min`. pounce used to
/// clamp it to `driver_floor` (the `alpha_min` field, `1e-12`) from below
/// everywhere. Since gh#1217 it does so only in the switching region:
///
/// * **Outside it (`θ > θ_min`) the acceptor's value is used as is.** There
///   it falls below `1e-12` only through `γ_φ·θ/(−∇φᵀd)`, i.e. because
///   the directional derivative is huge — a long step, which may need a
///   tiny `α` to move a sensible distance. gh#1217's maximum-entropy model
///   is the case: at iteration 20 of the solve started at the optimum,
///   `θ = 4.0e3`, the step has `‖d‖ = 3.7e17`, and upstream accepts it
///   after 75 halvings at `α = 5.2e-23`; the clamp sent it to restoration
///   instead, and it never came back (`Error_In_Step_Computation` where
///   Ipopt converges in 64 iterations — pounce reproduces those 64 line
///   for line).
/// * **Inside it (`θ ≤ θ_min`) the floor stays at least `driver_floor`.**
///   There `δ·θ^{s_θ}` falls with `θ` itself, so at a nearly feasible
///   iterate the acceptor's value says how close to feasible the point is,
///   not how long the step is: `5e-226` at `θ = 1e-200`, `−∇φᵀd = 1`.
///   gh#1226 is what using it costs. discopt's `max`/norm objectives are
///   nonsmooth at the iterate, `θ ≈ 1e-15`, and `‖d‖` grows each iteration
///   (to `1.8e11`): every iteration backtracked 30–46 times and accepted an
///   `f`-step near `α = 1e-25` that left the objective fixed to eight
///   digits, until `max_iter` — 5–37× the wall time of the restoration
///   exit this floor sends such an iterate to, as it did before gh#1217.
///
/// Why `θ` is the line to draw (gh#1227 review): outside the switching
/// region a trial is accepted only on the filter's sufficient-decrease
/// test, `θ⁺ ≤ (1−γ_θ)·θ` or `φ⁺ ≤ φ − γ_φ·θ`, a decrease proportional to
/// `θ > θ_min` — so an accepted step there is never a null step, however
/// small `α` is. Inside it an `f`-step is accepted on Armijo,
/// `φ⁺ ≤ φ + η·α·∇φᵀd`, whose required decrease shrinks with `α`; that is
/// how gh#1226's `α ≈ 1e-25` steps got through. The clamp sits exactly
/// where acceptance stops guaranteeing progress.
///
/// The floor is therefore **discontinuous at `θ_min`, on purpose**: just
/// above it, a huge `−∇φᵀd` can still give `≈ 1e-24`; just below it, the
/// floor is `1e-12`. A nearly feasible iterate that genuinely needs a
/// tiny `α` goes to restoration, as on 0.17.0. Smoothing the jump would
/// readmit the Armijo-accepted null steps above.
///
/// `driver_floor` is also the answer whenever the acceptor's value is not
/// a positive finite number: an acceptor with no floor of its own (the
/// trait default returns `0`), and the filter acceptor at an **exactly**
/// feasible iterate with descent, where `θ = 0` zeroes both descent terms.
fn effective_alpha_min(
    acceptor_alpha_min: Number,
    driver_floor: Number,
    in_switching_region: bool,
) -> Number {
    if acceptor_alpha_min > 0.0 && acceptor_alpha_min.is_finite() {
        if in_switching_region {
            acceptor_alpha_min.max(driver_floor)
        } else {
            acceptor_alpha_min
        }
    } else {
        driver_floor
    }
}

/// The trial budget for one backtracking sweep: at least `configured`
/// (the `max_trials` field), and never fewer than it takes to contract
/// from `alpha_start` past `alpha_min` (gh#1217).
///
/// Every trial after the first shrinks `alpha` by at least
/// `alpha_red_factor` (`next_alpha` is capped at the fixed factor), so
/// `ceil(ln(alpha_min/alpha_start) / ln(alpha_red_factor)) + 1` trials
/// always reach the `alpha < alpha_min` exit, which is the loop's only
/// exit upstream. With the fixed cap of 50 the cap could end the sweep
/// first: gh#1217's step needed 75. The configured value still bounds a
/// sweep whose floor is unreachable (a non-finite ratio, or a reduction
/// factor outside `(0, 1)`).
fn trials_to_reach(
    alpha_start: Number,
    alpha_min: Number,
    alpha_red_factor: Number,
    configured: i32,
) -> i32 {
    if !(alpha_start > 0.0 && alpha_min > 0.0 && alpha_red_factor > 0.0 && alpha_red_factor < 1.0) {
        return configured;
    }
    let needed = ((alpha_min / alpha_start).ln() / alpha_red_factor.ln()).ceil() + 1.0;
    if needed.is_finite() && needed > configured as Number {
        // A floor at the smallest positive double over a factor of 0.5
        // needs 1075 trials; clamp only against overflow.
        needed.min(i32::MAX as Number) as i32
    } else {
        configured
    }
}

/// gh#1016 — the approximate-Wolfe test of Hager & Zhang (*SIAM J. Optim.*
/// 16(1), 2005, eq. 4.1), used only once a solve has shown that the
/// objective cannot resolve its own decrease (see
/// [`BacktrackingLineSearch::objective_noise_limited`]).
///
/// `phi'(alpha)` must satisfy `WOLFE_SIGMA * phi'(0) <= phi'(alpha) <=
/// (2 * WOLFE_DELTA - 1) * phi'(0)`: the slope at the trial point has fallen
/// to within `1 - SIGMA` of flat but not overshot to more than `1 - 2*DELTA`
/// of the starting slope the other way. Both are the paper's values.
const WOLFE_DELTA: Number = 0.1;
const WOLFE_SIGMA: Number = 0.9;
/// The test only fires when `|phi(alpha) - phi|` is within `WOLFE_EPS * max(1,
/// |phi|)` — the paper's `epsilon_k` (there `1e-6 * |f_k|`). The slope
/// conditions are what keeps the tolerated increase small; this only rules
/// out a step the objective itself says is a real ascent.
const WOLFE_EPS: Number = 1e-6;

/// Outcome of the backtracking line search. Mirrors the booleans
/// upstream returns through `accept_` plus the `tiny_step_flag` on
/// `IpoptData`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// Trial point accepted at the recorded `alpha`.
    Accepted,
    /// `alpha` fell below `alpha_min_frac` × current α₀ ⇒ tiny step.
    /// Caller maps to `STEP_BECOMES_TINY` in upstream's exception flow.
    TinyStep,
    /// All α reductions rejected; the caller hands off to restoration.
    Failed,
    /// The shared wall/CPU-time deadline was crossed mid-search
    /// (pounce#242). The caller terminates the solve with the
    /// corresponding time-limit status, returning the current best
    /// iterate (`data.curr`, left untouched — no trial was promoted).
    Deadline,
}

/// Policy for the step length applied to the equality multipliers
/// `y_c`, `y_d`. Mirrors upstream's `alpha_for_y` option
/// (`IpBacktrackingLineSearch.cpp:931-999`, `PerformDualStep`).
///
/// Every value upstream accepts with the filter line search is here
/// (gh#1291). The tenth, `acceptor`, asks the acceptor for the step and is
/// refused by upstream itself under every acceptor it ships
/// (`IpBacktrackingLSAcceptor.hpp:167-175`); pounce refuses it at option
/// time through `unimplemented_options::UNIMPLEMENTED_VALUES`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlphaForY {
    /// Use the primal step length (upstream default).
    Primal,
    /// Use the dual step length. Selected by the Mehrotra cascade
    /// (`alpha_for_y=bound-mult`).
    BoundMult,
    /// Always take a full step on the equality multipliers.
    Full,
    /// Use the minimum of the primal and dual step lengths.
    Min,
    /// Use the maximum of the primal and dual step lengths.
    Max,
    /// Use the arithmetic mean of the primal and dual step lengths.
    /// Not an upstream value; no option selects it.
    Average,
    /// `primal-and-full`: the primal step length, or a full step once
    /// `max(‖Δx‖∞, ‖Δs‖∞) ≤ alpha_for_y_tol`.
    PrimalAndFull,
    /// `dual-and-full`: the dual step length, or a full step once
    /// `max(‖Δx‖∞, ‖Δs‖∞) ≤ alpha_for_y_tol`.
    DualAndFull,
    /// `min-dual-infeas`: the step along `Δy` that minimises the 2-norm of
    /// the dual infeasibility at the trial `(x, s, z, v)`, clipped to
    /// `[0, 1]`.
    MinDualInfeas,
    /// `safer-min-dual-infeas`: the same minimiser, clipped to
    /// `[min(α_p, α_d), max(α_p, α_d)]`.
    SaferMinDualInfeas,
}

impl AlphaForY {
    /// Parse an `alpha_for_y` option value. `None` for a value this enum
    /// has no variant for (`acceptor`, which the option layer refuses
    /// before it gets here, and anything unregistered).
    pub fn from_option_value(v: &str) -> Option<Self> {
        Some(match v {
            "primal" => AlphaForY::Primal,
            "bound-mult" | "bound_mult" => AlphaForY::BoundMult,
            "full" => AlphaForY::Full,
            "min" => AlphaForY::Min,
            "max" => AlphaForY::Max,
            "primal-and-full" => AlphaForY::PrimalAndFull,
            "dual-and-full" => AlphaForY::DualAndFull,
            "min-dual-infeas" => AlphaForY::MinDualInfeas,
            "safer-min-dual-infeas" => AlphaForY::SaferMinDualInfeas,
            _ => return None,
        })
    }

    /// Whether the step is the dual-infeasibility minimiser, which needs
    /// the accepted trial point's Jacobian and so is computed once, after
    /// the line search has accepted a primal step — where upstream's
    /// `PerformDualStep` runs — rather than for every backtracking trial.
    pub fn minimizes_dual_infeasibility(self) -> bool {
        matches!(
            self,
            AlphaForY::MinDualInfeas | AlphaForY::SaferMinDualInfeas
        )
    }

    /// Compute the actual step length for `y_c`, `y_d` given the
    /// already-selected primal and dual step lengths.
    ///
    /// `dx_norm` is `max(‖Δx‖∞, ‖Δs‖∞)` of the step being taken and
    /// `alpha_for_y_tol` its threshold; only the `-and-full` rules read
    /// them. The two dual-infeasibility rules return `1.0` here: the trial
    /// is staged with the full `Δy`, which is the direction
    /// [`BacktrackingLineSearch::apply_dual_infeasibility_step`] then
    /// rescales once the step is accepted.
    pub fn alpha_y(
        self,
        alpha_primal: Number,
        alpha_dual: Number,
        dx_norm: Number,
        alpha_for_y_tol: Number,
    ) -> Number {
        match self {
            AlphaForY::Primal => alpha_primal,
            AlphaForY::BoundMult => alpha_dual,
            AlphaForY::Full => 1.0,
            AlphaForY::Min => alpha_primal.min(alpha_dual),
            AlphaForY::Max => alpha_primal.max(alpha_dual),
            AlphaForY::Average => 0.5 * (alpha_primal + alpha_dual),
            AlphaForY::PrimalAndFull => {
                if dx_norm <= alpha_for_y_tol {
                    1.0
                } else {
                    alpha_primal
                }
            }
            AlphaForY::DualAndFull => {
                if dx_norm <= alpha_for_y_tol {
                    1.0
                } else {
                    alpha_dual
                }
            }
            AlphaForY::MinDualInfeas | AlphaForY::SaferMinDualInfeas => 1.0,
        }
    }

    /// The dual-infeasibility minimiser's final step, from the unclipped
    /// minimiser `alpha_star = -b / a` (`IpBacktrackingLineSearch.cpp:986-997`).
    /// Only meaningful for the two `*-dual-infeas` rules.
    pub fn clip_dual_infeasibility_step(
        self,
        alpha_star: Number,
        alpha_primal: Number,
        alpha_dual: Number,
    ) -> Number {
        if self == AlphaForY::SaferMinDualInfeas {
            alpha_primal
                .max(alpha_dual)
                .min(alpha_star.max(alpha_primal.min(alpha_dual)))
        } else {
            alpha_star.clamp(0.0, 1.0)
        }
    }
}

/// `max(‖Δx‖∞, ‖Δs‖∞)` — the primal step norm the `-and-full`
/// `alpha_for_y` rules compare against `alpha_for_y_tol`.
fn primal_step_norm(delta: &IteratesVector) -> Number {
    delta.x.amax().max(delta.s.amax())
}

pub struct BacktrackingLineSearch {
    pub acceptor: Box<dyn BacktrackingLsAcceptor>,
    pub alpha_red_factor: Number,
    /// `alpha_red_factor_min` — the *floor* on one backtracking
    /// reduction, which is what turns the fixed geometric sequence into
    /// a safeguarded interpolation (gh#818). See
    /// [`BacktrackingLineSearch::next_alpha`]. Setting it equal to
    /// `alpha_red_factor` collapses the clamp and restores the plain
    /// `alpha *= alpha_red_factor` sequence.
    ///
    /// The `0.05` here is the *direct-construction* default (tests and
    /// drivers that assemble a line search by hand).
    /// `AlgorithmBuilder::build` overwrites it from
    /// `LineSearchOptions::alpha_red_factor_min`, which resolves to
    /// `0.05` under `limited-memory` and to `alpha_red_factor` — i.e.
    /// off — under an exact Hessian; that field's doc carries the
    /// measurement behind the split.
    pub alpha_red_factor_min: Number,
    pub max_soc: i32,
    /// Threshold for the SOC outer-loop convergence test
    /// `theta_trial <= kappa_soc * theta_soc_old`. Mirrors upstream's
    /// `kappa_soc` (default 0.99).
    pub kappa_soc: Number,
    /// SOC RHS variant. `0` = upstream default ("old"), `1` = scaled
    /// gradient-block variant. Both correspond to upstream's
    /// `soc_method` option.
    pub soc_method: i32,
    /// `tail_soc` (gh#1211), off by default. In the last barrier problem
    /// of a monotone-μ solve, replace a full step that the acceptor took on
    /// its first trial by its second-order correction, when the corrected
    /// point is a full step, has a smaller constraint violation than the
    /// accepted trial, and passes the same acceptance test at the same
    /// reference iterate. See [`Self::try_tail_soc`].
    pub tail_soc: bool,
    /// Number of consecutive shortened iterations before the watchdog
    /// procedure activates. Disabled when `<= 0`. Mirrors upstream's
    /// `watchdog_shortened_iter_trigger` (default 10).
    pub watchdog_shortened_iter_trigger: i32,
    /// Maximum number of outer iterations the watchdog will accept
    /// non-decreasing trial points before reverting to the snapshot.
    /// Mirrors upstream's `watchdog_trial_iter_max` (default 3).
    pub watchdog_trial_iter_max: i32,
    /// Smallest α tried when the acceptor reports no floor of its own
    /// (its `calc_alpha_min` returns `0`), and the least floor in the
    /// acceptor's switching region (`θ ≤ θ_min`). Outside that region the
    /// acceptor's floor — upstream's `CalculateAlphaMin` — is used as is,
    /// however small; see [`effective_alpha_min`].
    pub alpha_min: Number,
    /// `filter_theta_roundoff_retry` (gh#945) — whether a line search that
    /// has run out of `alpha` at an iterate that is *already feasible to
    /// round-off* gets one more pass with the filter's `theta` axis measured
    /// against `theta`'s own evaluation noise, before the driver hands off to
    /// a restoration phase that has nothing to minimize. `true` is the
    /// default; `false` restores the plain hand-off.
    pub filter_theta_roundoff_retry: bool,
    /// `objective_noise_wolfe` (gh#1016) — whether [`Self::objective_noise_limited`]
    /// can be entered at all. `true` is the default; `false` restores the
    /// plain Armijo/filter test.
    pub objective_noise_wolfe: bool,
    /// Minimum trial budget of one backtracking sweep. A sweep whose
    /// `alpha_min` needs more contractions gets them, so this never ends a
    /// sweep before `alpha < alpha_min` does; see [`trials_to_reach`].
    pub max_trials: i32,

    // ---- Watchdog state (port of `IpBacktrackingLineSearch.{hpp,cpp}`'s
    //      `in_watchdog_`, `watchdog_iterate_`, `watchdog_delta_`,
    //      `watchdog_alpha_primal_test_`, `watchdog_trial_iter_`,
    //      `watchdog_shortened_iter_`, `last_mu_`).
    //
    // Watchdog mechanism: after `watchdog_shortened_iter_trigger`
    // consecutive shortened (n_steps > 0) accepts, we snapshot the
    // current iterate `(curr, delta, theta, phi, d_phi)` and enter
    // watchdog mode. While in watchdog: the acceptor's reference
    // values are FROZEN to the snapshot for up to
    // `watchdog_trial_iter_max` outer iterations. Each iteration's
    // alpha-loop runs against the frozen reference; if it accepts,
    // watchdog terminates with success ("W"). If it rejects, we
    // accept the last trial anyway (info char 'w') and let the next
    // outer iteration try again. If `watchdog_trial_iter_max` outer
    // iterations all reject, we revert to the snapshot and re-run
    // the alpha-loop on the saved `delta` with `skip_first=true`.
    /// True iff currently inside a watchdog window.
    in_watchdog: bool,
    /// gh#1016: this solve has accepted a step that did not move the iterate
    /// in floating point — the objective's evaluation noise exceeds any
    /// decrease the step could deliver, so the Armijo comparison on `phi` can
    /// no longer tell a good step from a bad one. Sticky for the rest of the
    /// solve; from then on a trial the Armijo/filter test rejects is also
    /// accepted if the *slope* of `phi` along the step at the trial point
    /// passes [`WOLFE_SIGMA`]/[`WOLFE_DELTA`] (the gradient carries no such
    /// noise floor). Never set on a solve whose line searches behave.
    objective_noise_limited: bool,
    /// gh#1373: the last accepted step's `(alpha, trials, warm-started)`;
    /// see [`warm_start_alpha`].
    last_accept: Option<(Number, i32, bool)>,
    /// Set by the α-loop, instead of accepting, when the step it was about to
    /// accept was a numerical null step on a model with no constraint rows;
    /// read by [`Self::run_alpha_loop`], which then re-runs the loop.
    noise_limit_detected: bool,
    /// Snapshot of the iterate at watchdog activation.
    watchdog_iterate: Option<IteratesVector>,
    /// Snapshot of the search direction at watchdog activation.
    watchdog_delta: Option<IteratesVector>,
    /// Number of outer iterations elapsed since watchdog activation.
    watchdog_trial_iter: i32,
    /// Number of consecutive shortened (n_steps > 0) accepts.
    /// Reset on a full step (n_steps == 0), on mu change, on watchdog
    /// success, and on watchdog stop-with-revert.
    watchdog_shortened_iter: i32,
    /// `mu` at the previous outer iteration. A change clears the
    /// watchdog state (`IpBacktrackingLineSearch.cpp:259-270`).
    last_mu: Number,
    /// Frozen reference theta at watchdog activation.
    watchdog_theta: Number,
    /// Frozen reference phi at watchdog activation.
    watchdog_phi: Number,
    /// Frozen reference d_phi at watchdog activation.
    watchdog_d_phi: Number,

    // ---- Soft restoration phase (port of `IpBacktrackingLineSearch`'s
    //      `in_soft_resto_phase_`, `soft_resto_counter_`).
    //
    // When the regular filter line search fails, before handing off to
    // the full (sub-NLP) restoration phase, the driver tries a single
    // damped primal-dual step along the *same* search direction. The
    // step is damped only by the fraction-to-the-boundary rule and is
    // accepted if it either satisfies the original filter criterion
    // ('S' — leave soft resto) or merely reduces the primal-dual KKT
    // system error by `soft_resto_pderror_reduction_factor` ('s' —
    // stay in soft resto). Subsequent outer iterations keep taking
    // soft-resto steps until the original criterion is met, the step
    // is rejected, or `max_soft_resto_iters` consecutive iterations
    // elapse — any of which drops through to full restoration.
    /// Required relative reduction in the primal-dual system error for
    /// a soft-resto step to be accepted. `0` disables soft restoration.
    /// Mirrors upstream `soft_resto_pderror_reduction_factor`
    /// (default `1 - 1e-4`).
    pub soft_resto_pderror_reduction_factor: Number,
    /// Cap on consecutive soft-resto iterations before full
    /// restoration is forced. Mirrors upstream `max_soft_resto_iters`
    /// (default 10).
    pub max_soft_resto_iters: i32,
    /// True iff the driver is currently inside the soft-resto phase.
    in_soft_resto_phase: bool,
    /// Count of consecutive soft-resto iterations taken so far.
    soft_resto_counter: i32,

    /// `accept_every_trial_step` — when true, the alpha loop and filter
    /// are bypassed: the FTB-truncated `alpha_init`/`alpha_dual` step
    /// is set as the trial and accepted unconditionally. Mirrors
    /// upstream's `IpBacktrackingLineSearch.cpp:accept_every_trial_step_`
    /// short-circuit at the top of `FindAcceptableTrialPoint`.
    pub accept_every_trial_step: bool,
    /// `alpha_for_y` policy applied to the equality multipliers `y_c`,
    /// `y_d` when constructing the trial iterate. See [`AlphaForY`].
    pub alpha_for_y: AlphaForY,
    /// `alpha_for_y_tol` — the primal step norm at or below which the
    /// `primal-and-full` / `dual-and-full` rules take a full multiplier
    /// step (upstream default 10).
    pub alpha_for_y_tol: Number,
    /// `accept_after_max_steps` — once this many backtracking steps have
    /// been taken in one line search, the trial point is accepted
    /// without consulting the acceptor. `-1` (the default, and
    /// upstream's) disables the escape hatch entirely, so the field is
    /// inert unless a caller sets it.
    ///
    /// Port of `IpBacktrackingLineSearch.cpp:759-770`: upstream
    /// evaluates the trial barrier objective and constraint violation
    /// first (so an evaluation error still backtracks — the finiteness
    /// check in the alpha loop is pounce's equivalent), tags the
    /// iteration `MaxS`, and calls `Reset()` — leaving the soft
    /// restoration phase and resetting the acceptor — before accepting.
    ///
    /// Like `accept_every_trial_step`, this drops the global
    /// convergence guarantee: the accepted point satisfies neither the
    /// filter nor the Armijo condition.
    pub accept_after_max_steps: i32,

    // ---- Early hand-off to restoration (gh#1442; port of
    //      `IpBacktrackingLineSearch`'s `expect_infeasible_problem_`).
    /// `expect_infeasible_problem` — live state, not just the option: it is
    /// switched off for the rest of the solve once the constraint violation
    /// falls to [`Self::expect_infeasible_problem_ctol`] or a restoration
    /// succeeds. While on, the watchdog and the soft restoration phase stay
    /// out of the way, and restoration is entered when a step is rejected
    /// after [`EXPECT_INFEASIBLE_SHORTENED_STEPS`] backtracked ones in a row
    /// or when the multipliers pass `expect_infeasible_problem_ytol`.
    pub expect_infeasible_problem: bool,
    /// `expect_infeasible_problem_ctol` (default 1e-3).
    pub expect_infeasible_problem_ctol: Number,
    /// `expect_infeasible_problem_ytol` (default 1e8).
    pub expect_infeasible_problem_ytol: Number,
    /// Accepted steps in a row that needed backtracking, counted only while
    /// `expect_infeasible_problem` is on. Unlike `watchdog_shortened_iter`
    /// it survives a barrier-parameter change, as upstream's does.
    successive_shortened_steps: i32,
}

/// Backtracked steps in a row after which `expect_infeasible_problem` hands
/// the next rejected trial to restoration
/// (`IpBacktrackingLineSearch.cpp:800`).
const EXPECT_INFEASIBLE_SHORTENED_STEPS: i32 = 5;

/// Internal alpha-loop outcome. The watchdog wrapper translates this
/// into the public [`Outcome`] after applying its state machine.
enum AlphaResult {
    /// Trial accepted at `alpha_used` after `n_steps` reductions.
    Accepted { n_steps: i32 },
    /// α dropped below `alpha_min_eff` ⇒ tiny step. `last_alpha` is
    /// the smallest α actually evaluated; `n_steps` is the number of
    /// reductions performed.
    TinyStep { n_steps: i32, last_alpha: Number },
    /// `max_trials` exhausted without acceptance. The last attempted
    /// trial iterate is left in `data.trial` so the watchdog
    /// "accept-anyway" path can promote it.
    ///
    /// `evaluation_error` flags that the last attempted trial produced
    /// a non-finite `theta_trial`/`phi_trial` — mirrors upstream's
    /// `evaluation_error` tracked from `IpoptNLP::Eval_Error`
    /// (`IpBacktrackingLineSearch.cpp:776-784`). The watchdog handler
    /// must treat this as a forced StopWatchDog
    /// (`IpBacktrackingLineSearch.cpp:493`) — accepting a non-finite
    /// iterate via the 'w' branch propagates NaN/Inf into the next
    /// outer iter (observed on PFIT3 iter 53: inf_pr=7.87e305 from a
    /// 'w'-accepted trial; on PFIT4 iter 31: inf_pr=1.01e11).
    Failed {
        n_steps: i32,
        last_alpha: Number,
        evaluation_error: bool,
    },
    /// The shared wall/CPU-time deadline was crossed before a trial was
    /// accepted (pounce#242). Propagated up as [`Outcome::Deadline`].
    Deadline,
}

impl BacktrackingLineSearch {
    pub fn new(acceptor: Box<dyn BacktrackingLsAcceptor>) -> Self {
        Self {
            acceptor,
            alpha_red_factor: 0.5,
            alpha_red_factor_min: 0.05,
            max_soc: 4,
            kappa_soc: 0.99,
            soc_method: 0,
            tail_soc: false,
            watchdog_shortened_iter_trigger: 10,
            watchdog_trial_iter_max: 3,
            alpha_min: 1e-12,
            filter_theta_roundoff_retry: true,
            objective_noise_wolfe: true,
            max_trials: 50,
            in_watchdog: false,
            objective_noise_limited: false,
            last_accept: None,
            noise_limit_detected: false,
            watchdog_iterate: None,
            watchdog_delta: None,
            watchdog_trial_iter: 0,
            watchdog_shortened_iter: 0,
            last_mu: -1.0,
            watchdog_theta: 0.0,
            watchdog_phi: 0.0,
            watchdog_d_phi: 0.0,
            soft_resto_pderror_reduction_factor: 1.0 - 1e-4,
            max_soft_resto_iters: 10,
            in_soft_resto_phase: false,
            soft_resto_counter: 0,
            accept_every_trial_step: false,
            alpha_for_y: AlphaForY::Primal,
            alpha_for_y_tol: 10.0,
            accept_after_max_steps: -1,
            expect_infeasible_problem: false,
            expect_infeasible_problem_ctol: 1e-3,
            expect_infeasible_problem_ytol: 1e8,
            successive_shortened_steps: 0,
        }
    }

    /// Whether `expect_infeasible_problem` sends this iteration to
    /// restoration before any trial point: the largest constraint multiplier
    /// is above `expect_infeasible_problem_ytol`
    /// (`IpBacktrackingLineSearch.cpp:351-356`). Stamps the hand-off's info
    /// fields when it does. The caller checks that a restoration phase
    /// exists.
    pub(crate) fn multipliers_call_for_restoration(&self, data: &IpoptDataHandle) -> bool {
        if !self.expect_infeasible_problem {
            return false;
        }
        let y_max = match data.borrow().curr.as_ref() {
            Some(c) => c.y_c.amax().max(c.y_d.amax()),
            None => return false,
        };
        if !(y_max > self.expect_infeasible_problem_ytol) {
            return false;
        }
        tracing::debug!(target: "pounce::linesearch",
            y_max, ytol = self.expect_infeasible_problem_ytol,
            "expect_infeasible_problem: multipliers above ytol, entering restoration");
        self.fail_to_restoration(data);
        true
    }

    /// Bookkeeping of `expect_infeasible_problem` on an accepted step, still
    /// at the iterate the step leaves from
    /// (`IpBacktrackingLineSearch.cpp:644-663`). Inert while the option is
    /// off.
    pub(crate) fn note_accepted_step(&mut self, cq: &IpoptCqHandle, n_steps: i32) {
        if !self.expect_infeasible_problem {
            return;
        }
        if n_steps == 0 {
            self.successive_shortened_steps = 0;
        } else {
            self.successive_shortened_steps += 1;
        }
        let theta = cq.borrow().curr_constraint_violation();
        if theta <= self.expect_infeasible_problem_ctol {
            tracing::debug!(target: "pounce::linesearch",
                theta, ctol = self.expect_infeasible_problem_ctol,
                "expect_infeasible_problem: violation below ctol, heuristics off");
            self.expect_infeasible_problem = false;
        }
    }

    /// The `alpha_for_y` step for a trial staged from `delta` with these
    /// primal and dual lengths. See [`AlphaForY::alpha_y`].
    fn step_alpha_y(
        &self,
        alpha_primal: Number,
        alpha_dual: Number,
        delta: &IteratesVector,
    ) -> Number {
        let dx_norm = match self.alpha_for_y {
            AlphaForY::PrimalAndFull | AlphaForY::DualAndFull => primal_step_norm(delta),
            _ => 0.0,
        };
        self.alpha_for_y
            .alpha_y(alpha_primal, alpha_dual, dx_norm, self.alpha_for_y_tol)
    }

    /// `alpha_for_y = min-dual-infeas` / `safer-min-dual-infeas`: rescale
    /// the equality-multiplier step of the staged trial to the minimiser of
    /// the dual infeasibility along it. A no-op for every other rule.
    ///
    /// Port of `IpBacktrackingLineSearch.cpp:969-998`. The trial was staged
    /// with the full step `y_trial = y_curr + Δy` ([`AlphaForY::alpha_y`]
    /// returns `1` for these rules), so `Δy` is read back off it — which also
    /// makes it the right `Δy` when the accepted step was a second-order
    /// correction. With the trial's `(x, s, z, v)` and the *current* `y`,
    ///
    /// ```text
    ///   r_x = ∇_x L,   r_s = ∇_s L,   j = J_cᵀ Δy_c + J_dᵀ Δy_d
    ///   a = ‖j‖² + ‖Δy_d‖²,   b = r_x·j − r_s·Δy_d,   α* = −b / a
    /// ```
    ///
    /// is the minimiser of `‖∇L(α)‖²` along `Δy`, then clipped by the rule.
    /// A degenerate `a = 0` (a zero `Δy`, or one the Jacobian annihilates)
    /// makes `α*` non-finite; it is then taken as `0` before clipping, where
    /// upstream would carry the NaN/∞ into the clip.
    fn apply_dual_infeasibility_step(
        &self,
        data: &IpoptDataHandle,
        cq: &IpoptCqHandle,
        curr: &IteratesVector,
        alpha_primal: Number,
        alpha_dual: Number,
    ) {
        if !self.alpha_for_y.minimizes_dual_infeasibility() {
            return;
        }
        let Some(staged) = data.borrow().trial.clone() else {
            return;
        };
        if staged.y_c.dim() + staged.y_d.dim() == 0 {
            return;
        }
        // Δy, read back off the staged full step.
        let mut dy_c = staged.y_c.make_new();
        dy_c.copy(&*staged.y_c);
        dy_c.axpy(-1.0, &*curr.y_c);
        let mut dy_d = staged.y_d.make_new();
        dy_d.copy(&*staged.y_d);
        dy_d.axpy(-1.0, &*curr.y_d);

        // The trial point with the current y (upstream's `temp_trial`). It
        // shares every other block with the staged trial, as upstream's
        // `MakeNewContainer` does: the evaluation caches are keyed on the
        // vectors' tags, so a deep copy of `x` and `s` here would re-evaluate
        // the Jacobian and gradient at a point already evaluated (measured on
        // `batch_reactor_radau_n50`: 25 evaluations for 12 iterations instead
        // of 13; #1292 review).
        let mut probe = staged.clone();
        probe.y_c = Rc::clone(&curr.y_c);
        probe.y_d = Rc::clone(&curr.y_d);
        data.borrow_mut().set_trial(probe);

        let alpha_star = {
            let cq_ref = cq.borrow();
            let r_x = cq_ref.trial_grad_lag_x();
            let r_s = cq_ref.trial_grad_lag_s();
            let jac_c = cq_ref.trial_jac_c();
            let jac_d = cq_ref.trial_jac_d();
            let mut j = r_x.make_new();
            jac_c.trans_mult_vector(1.0, &*dy_c, 0.0, &mut *j);
            jac_d.trans_mult_vector(1.0, &*dy_d, 1.0, &mut *j);
            let a = j.nrm2().powi(2) + dy_d.nrm2().powi(2);
            let b = r_x.dot(&*j) - r_s.dot(&*dy_d);
            -b / a
        };
        let alpha_star = if alpha_star.is_finite() {
            alpha_star
        } else {
            0.0
        };
        let alpha_y =
            self.alpha_for_y
                .clip_dual_infeasibility_step(alpha_star, alpha_primal, alpha_dual);

        // Again only `y` is new.
        let mut y_c = curr.y_c.make_new();
        y_c.copy(&*curr.y_c);
        y_c.axpy(alpha_y, &*dy_c);
        let mut y_d = curr.y_d.make_new();
        y_d.copy(&*curr.y_d);
        y_d.axpy(alpha_y, &*dy_d);
        let mut out = staged;
        out.y_c = Rc::from(y_c);
        out.y_d = Rc::from(y_d);
        data.borrow_mut().set_trial(out);
    }

    /// Whether the line search is inside a watchdog trial sequence.
    ///
    /// While this is `true` the iterate in `data.curr` is **provisional**:
    /// it was promoted through the `accept-anyway` branch of
    /// [`Self::handle_watchdog_failure`] (info char `'w'`) despite the
    /// acceptor *rejecting* it, the filter was deliberately not augmented,
    /// and a snapshot of the pre-watchdog iterate and direction is held in
    /// `watchdog_iterate` / `watchdog_delta`. Within
    /// `watchdog_trial_iter_max` (default 3) further iterations the line
    /// search either finds the gamble paid off or executes `StopWatchDog`
    /// and reverts to that snapshot.
    ///
    /// The outer algorithm reads this so a *terminal* verdict is never
    /// pronounced on a point the line search itself has already rejected
    /// and is holding a replacement for — see the divergence guard in
    /// [`crate::ipopt_alg::IpoptAlgorithm::iterate`].
    pub(crate) fn in_watchdog(&self) -> bool {
        self.in_watchdog
    }

    /// Test-only accessor for the shortened-iter counter.
    #[cfg(test)]
    pub(crate) fn watchdog_shortened_iter(&self) -> i32 {
        self.watchdog_shortened_iter
    }

    pub fn acceptor(&self) -> &dyn BacktrackingLsAcceptor {
        &*self.acceptor
    }

    pub fn acceptor_mut(&mut self) -> &mut dyn BacktrackingLsAcceptor {
        &mut *self.acceptor
    }

    /// Reset the acceptor state at the start of a new outer iteration.
    pub fn reset(&mut self) {
        self.acceptor.reset();
    }

    /// Clear the globalization heuristics' cross-iteration counters
    /// after the full restoration phase has *succeeded* — port of
    /// `IpBacktrackingLineSearch.cpp:624-631`.
    ///
    /// Upstream calls `PerformRestoration()` from inside
    /// `FindAcceptableTrialPoint`, so these four assignments sit
    /// directly after it and the state is in scope. pounce hands the
    /// restoration off to the caller (`IpoptAlgorithm::invoke_restoration`)
    /// and returns `Outcome::Failed`, so the reset has to be driven from
    /// there instead — see the `RestorationOutcome::Recovered` arm.
    ///
    /// Getting this wrong is not cosmetic. `watchdog_shortened_iter`
    /// counts *consecutive* shortened steps, and the watchdog arms at
    /// `watchdog_shortened_iter_trigger` (default 10). A restoration
    /// episode is not a shortened step — it is a different point — so
    /// carrying the count across one lets runs of shortened steps that
    /// are separated by restoration accumulate as if they were
    /// consecutive. On `steenbrf` that is exactly what happened: five
    /// shortened steps before restoration plus five after reached the
    /// trigger, the watchdog armed, spent its three trial iterations
    /// and reverted to the pre-watchdog point, and the line search then
    /// collapsed to alpha ~1e-08 with 20+ backtracks. That cycle
    /// repeated 105 times and the solve hit `max_iter`; with the reset
    /// in place the counter never reaches the trigger (upstream
    /// Ipopt's longest run on this problem is 6) and the same
    /// trajectory converges.
    ///
    /// The caller also switches `expect_infeasible_problem` off on a
    /// successful restoration (cpp:625-628); that is not done here because
    /// the saddle escape in `ipopt_alg` resets through this method too.
    pub fn reset_after_restoration(&mut self) {
        self.last_accept = None;
        self.in_soft_resto_phase = false;
        self.soft_resto_counter = 0;
        self.watchdog_shortened_iter = 0;
        self.successive_shortened_steps = 0;
    }

    /// Public line-search entry point. Wraps the regular filter line
    /// search ([`Self::run_filter_line_search`]) with the soft
    /// restoration phase — port of the `in_soft_resto_phase_` state
    /// machine in `IpBacktrackingLineSearch::FindAcceptableTrialPoint`
    /// (`IpBacktrackingLineSearch.cpp:439-465` for the in-phase
    /// continuation, `:528-556` for entering the phase).
    ///
    /// Outcomes:
    /// - `Accepted`: a trial point is in `data.trial` — either a
    ///   regular filter/watchdog step or a soft-resto step (info char
    ///   's' = stay in soft resto, 'S' = step also satisfies the
    ///   original filter so soft resto is left).
    /// - `TinyStep` / `Failed`: neither the regular line search nor a
    ///   soft-resto step could make progress; the caller hands off to
    ///   the full restoration phase.
    #[allow(clippy::too_many_arguments)]
    pub fn find_acceptable_trial_point(
        &mut self,
        data: &IpoptDataHandle,
        cq: &IpoptCqHandle,
        delta: &IteratesVector,
        alpha_init: Number,
        alpha_dual: Number,
        nlp: Option<&Rc<RefCell<dyn IpoptNlp>>>,
        search_dir: Option<&mut PdSearchDirCalc>,
    ) -> Outcome {
        // ---- `accept_every_trial_step` short-circuit. Mirrors the
        // unglobalized path at the top of
        // `IpBacktrackingLineSearch::FindAcceptableTrialPoint` (when
        // `accept_every_trial_step_` is true): no soft-resto, no
        // watchdog, no alpha loop, no filter update — just take the
        // FTB-truncated step (`alpha_init`, `alpha_dual` already
        // include the fraction-to-the-boundary rule) and accept it
        // unconditionally. Used by the Mehrotra cascade.
        if self.accept_every_trial_step {
            let curr = match data.borrow().curr.clone() {
                Some(c) => c,
                None => return Outcome::Failed,
            };
            let alpha_y = self.step_alpha_y(alpha_init, alpha_dual, delta);
            let trial_iv = scaled_step(&curr, delta, alpha_init, alpha_y, alpha_dual);
            {
                let mut d = data.borrow_mut();
                d.set_trial(trial_iv);
                d.info_alpha_primal = alpha_init;
                d.info_alpha_dual = alpha_dual;
                d.info_alpha_primal_char = ' ';
                d.info_ls_count = 1;
            }
            self.apply_dual_infeasibility_step(data, cq, &curr, alpha_init, alpha_dual);
            return Outcome::Accepted;
        }

        // ---- Soft-resto continuation. Already inside the phase: bump
        // the counter, bail to full restoration once it exceeds
        // `max_soft_resto_iters`, otherwise take another damped
        // primal-dual step along the caller's `delta`
        // (`IpBacktrackingLineSearch.cpp:439-465`).
        if self.in_soft_resto_phase {
            self.soft_resto_counter += 1;
            if self.soft_resto_counter > self.max_soft_resto_iters {
                self.in_soft_resto_phase = false;
                self.soft_resto_counter = 0;
                return self.fail_to_restoration(data);
            }
            // Per-outer-iteration acceptor hook (no-op for the filter
            // acceptor; the penalty acceptor caches its reference here).
            self.acceptor.init_this_line_search(data, cq, delta);
            return match self.try_soft_resto_step(data, cq, delta) {
                Some(satisfies_original) => {
                    if satisfies_original {
                        self.in_soft_resto_phase = false;
                        self.soft_resto_counter = 0;
                        data.borrow_mut().info_alpha_primal_char = 'S';
                    } else {
                        data.borrow_mut().info_alpha_primal_char = 's';
                    }
                    Outcome::Accepted
                }
                None => {
                    self.in_soft_resto_phase = false;
                    self.soft_resto_counter = 0;
                    self.fail_to_restoration(data)
                }
            };
        }

        // ---- Regular filter line search (watchdog + alpha loop).
        let outcome =
            self.run_filter_line_search(data, cq, delta, alpha_init, alpha_dual, nlp, search_dir);
        if outcome == Outcome::Accepted {
            // Upstream's `PerformDualStep` runs here, once, on the accepted
            // step (`IpBacktrackingLineSearch.cpp:636-642`). Every other
            // rule was already applied where the trial was staged; the
            // dual-infeasibility minimiser needs the accepted point.
            let (curr, ap, ad) = {
                let d = data.borrow();
                (d.curr.clone(), d.info_alpha_primal, d.info_alpha_dual)
            };
            if let Some(curr) = curr {
                self.apply_dual_infeasibility_step(data, cq, &curr, ap, ad);
            }
            return Outcome::Accepted;
        }
        // Time budget crossed (pounce#242): the caller is stopping the
        // solve, so skip the soft-restoration attempt and hand the
        // terminal outcome straight back.
        if outcome == Outcome::Deadline {
            return Outcome::Deadline;
        }
        // `expect_infeasible_problem` skips the soft restoration phase and
        // goes straight to the full one (`IpBacktrackingLineSearch.cpp:529`).
        if self.expect_infeasible_problem {
            return outcome;
        }

        // ---- Regular line search failed. Before the (expensive) full
        // restoration sub-NLP, try to *enter* the soft restoration
        // phase with one damped primal-dual step
        // (`IpBacktrackingLineSearch.cpp:528-556`). `prepare_resto_phase_start`
        // augments the outer filter with the entry envelope — mirrors
        // upstream's `acceptor_->PrepareRestoPhaseStart()` at line 537.
        let reference_theta = cq.borrow().curr_constraint_violation();
        let reference_barr = cq.borrow().curr_barrier_obj();
        self.acceptor
            .prepare_resto_phase_start(reference_theta, reference_barr);
        match self.try_soft_resto_step(data, cq, delta) {
            Some(satisfies_original) => {
                if satisfies_original {
                    data.borrow_mut().info_alpha_primal_char = 'S';
                } else {
                    self.in_soft_resto_phase = true;
                    self.soft_resto_counter = 0;
                    data.borrow_mut().info_alpha_primal_char = 's';
                }
                Outcome::Accepted
            }
            // Soft resto could not help — fall through to full
            // restoration with the original failure outcome. The
            // caller's `invoke_restoration` re-runs
            // `prepare_resto_phase_start`; the duplicate filter
            // augmentation is idempotent (same envelope).
            None => outcome,
        }
    }

    /// Stamp the info fields for a hand-off to the full restoration
    /// phase and return `Outcome::Failed`. Used when the soft
    /// restoration phase exhausts its iteration budget or its step is
    /// rejected mid-phase.
    fn fail_to_restoration(&self, data: &IpoptDataHandle) -> Outcome {
        let mut d = data.borrow_mut();
        d.trial = None;
        d.info_alpha_primal = 0.0;
        d.info_alpha_dual = 0.0;
        d.info_alpha_primal_char = 'R';
        d.info_ls_count = 0;
        Outcome::Failed
    }

    /// Attempt a single damped primal-dual step for the soft
    /// restoration phase — port of
    /// `BacktrackingLineSearch::TrySoftRestoStep`
    /// (`IpBacktrackingLineSearch.cpp:1112-1217`). The step along
    /// `delta` is damped only by the fraction-to-the-boundary rule,
    /// with an identical step length for primal and dual variables.
    ///
    /// Returns:
    /// - `Some(true)`  — trial accepted *and* it satisfies the
    ///   original filter criterion ⇒ caller leaves soft resto ('S').
    /// - `Some(false)` — trial accepted only on the primal-dual error
    ///   reduction test ⇒ caller stays in soft resto ('s').
    /// - `None`        — trial rejected (or soft resto disabled / a
    ///   non-finite evaluation) ⇒ caller falls through to the full
    ///   restoration phase.
    ///
    /// On a `Some(_)` return the accepted trial is left in `data.trial`
    /// and the numeric `info_*` fields are stamped; the caller stamps
    /// `info_alpha_primal_char`.
    fn try_soft_resto_step(
        &mut self,
        data: &IpoptDataHandle,
        cq: &IpoptCqHandle,
        delta: &IteratesVector,
    ) -> Option<bool> {
        // Soft restoration is disabled when the reduction factor is
        // zero (`IpBacktrackingLineSearch.cpp:1124`).
        if self.soft_resto_pderror_reduction_factor == 0.0 {
            return None;
        }
        let curr = data.borrow().curr.clone()?;
        let tau = data.borrow().curr_tau;

        // Identical step length for primal and dual variables, damped
        // only by the fraction-to-the-boundary rule
        // (`IpBacktrackingLineSearch.cpp:1135-1140`).
        let alpha = {
            let cq_ref = cq.borrow();
            cq_ref
                .aff_step_alpha_primal_max(delta, tau)
                .min(cq_ref.aff_step_alpha_dual_max(delta, tau))
        };

        // Soft-resto uses the same scalar α for the primal and bound
        // multiplier steps; the equality multipliers follow `alpha_for_y`
        // with that α as both lengths — upstream calls
        // `PerformDualStep(alpha, alpha, actual_delta)` here
        // (`IpBacktrackingLineSearch.cpp:1148`), before the primal-dual
        // error test below reads the trial multipliers (gh#1291: this used
        // `α` for `y` whatever the rule, so `full` and the `-and-full`
        // rules were not applied on a soft-restoration step).
        let alpha_y = self.step_alpha_y(alpha, alpha, delta);
        let trial_iv = scaled_step(&curr, delta, alpha, alpha_y, alpha);
        data.borrow_mut().set_trial(trial_iv);

        let theta_trial = cq.borrow().trial_constraint_violation();
        let phi_trial = cq.borrow().trial_barrier_obj();
        if !theta_trial.is_finite() || !phi_trial.is_finite() {
            // Upstream retries up to three times on `Eval_Error`; the
            // step length is fixed, so a non-finite eval here is
            // deterministic — treat it as a rejection.
            return None;
        }
        self.apply_dual_infeasibility_step(data, cq, &curr, alpha, alpha);

        let theta = cq.borrow().curr_constraint_violation();
        let phi = cq.borrow().curr_barrier_obj();
        let d_phi = self.compute_d_phi(cq, delta);

        // First test: is the trial acceptable to the *original*
        // backtracking globalization? Upstream
        // `acceptor_->CheckAcceptabilityOfTrialPoint(0.)`.
        if self
            .acceptor
            .check_trial_point(0.0, theta, phi, d_phi, theta_trial, phi_trial)
            == AcceptDecision::Accept
        {
            let mut d = data.borrow_mut();
            d.info_alpha_primal = alpha;
            d.info_alpha_dual = alpha;
            d.info_ls_count = 1;
            return Some(true);
        }

        // Second test: sufficient reduction in the primal-dual KKT
        // system error (`IpBacktrackingLineSearch.cpp:1184-1211`).
        let mu = data.borrow().curr_mu;
        let curr_pderror = cq.borrow().curr_primal_dual_system_error(mu);
        let trial_pderror = cq.borrow().trial_primal_dual_system_error(mu);
        if !trial_pderror.is_finite() {
            return None;
        }
        if trial_pderror <= self.soft_resto_pderror_reduction_factor * curr_pderror {
            let mut d = data.borrow_mut();
            d.info_alpha_primal = alpha;
            d.info_alpha_dual = alpha;
            d.info_ls_count = 1;
            return Some(false);
        }
        None
    }

    /// Drive the watchdog state machine + alpha-reduction loop.
    /// Port of `IpBacktrackingLineSearch::FindAcceptableTrialPoint`
    /// (`IpBacktrackingLineSearch.cpp:252-677`) restricted to the
    /// regular (non-soft-resto) filter-acceptor, exact-Hessian path.
    /// The soft restoration phase is layered on top by
    /// [`Self::find_acceptable_trial_point`].
    ///
    /// Outcomes:
    /// - `Accepted`: a trial point is in `data.trial`, info fields are
    ///   stamped. The watchdog state has been advanced (success → "W",
    ///   `accept-anyway` → 'w').
    /// - `TinyStep`: α dropped below the dynamic alpha-min before any
    ///   trial was accepted. Caller hands off to restoration.
    /// - `Failed`: alpha-loop exhausted AND watchdog could not rescue.
    ///   Caller hands off to restoration.
    #[allow(clippy::too_many_arguments)]
    fn run_filter_line_search(
        &mut self,
        data: &IpoptDataHandle,
        cq: &IpoptCqHandle,
        delta: &IteratesVector,
        alpha_init: Number,
        alpha_dual: Number,
        nlp: Option<&Rc<RefCell<dyn IpoptNlp>>>,
        search_dir: Option<&mut PdSearchDirCalc>,
    ) -> Outcome {
        // ---- Watchdog: detect mu change → reset state.
        // Mirrors `IpBacktrackingLineSearch.cpp:259-270`.
        let curr_mu = data.borrow().curr_mu;
        if self.last_mu < 0.0 || self.last_mu != curr_mu {
            self.in_watchdog = false;
            self.watchdog_iterate = None;
            self.watchdog_delta = None;
            self.watchdog_shortened_iter = 0;
            self.last_mu = curr_mu;
        }

        // ---- Watchdog: maybe wake up.
        // Mirrors `IpBacktrackingLineSearch.cpp:376-380`.
        // `expect_infeasible_problem` keeps the watchdog off: it exists to
        // ride out the shortened steps the option treats as a warning.
        if !self.in_watchdog
            && !self.expect_infeasible_problem
            && self.watchdog_shortened_iter_trigger > 0
            && self.watchdog_shortened_iter >= self.watchdog_shortened_iter_trigger
        {
            self.start_watchdog(data, cq, delta);
        }

        // Tell the acceptor how many constraint rows back `theta`'s
        // 1-norm, so its `theta_max` reference can be floored in
        // per-row rather than absolute units. Guarded inside the
        // acceptor to be a no-op once `theta_max` has locked, so this
        // only ever takes effect on the first line search of a solve.
        self.acceptor
            .set_theta_rows(cq.borrow().constraint_violation_rows() as Number);

        // Per-outer-iteration acceptor hook.
        self.acceptor.init_this_line_search(data, cq, delta);

        // Decide reference (theta, phi, d_phi). Mirrors upstream's
        // `FilterLSAcceptor::InitThisLineSearch(in_watchdog)` choice
        // between `curr_*` and the saved `watchdog_*` snapshot.
        let (theta, phi, d_phi) = if self.in_watchdog {
            (self.watchdog_theta, self.watchdog_phi, self.watchdog_d_phi)
        } else {
            let theta = cq.borrow().curr_constraint_violation();
            let phi = cq.borrow().curr_barrier_obj();
            let d_phi = self.compute_d_phi(cq, delta);
            (theta, phi, d_phi)
        };

        // Run the alpha-loop on the caller's `delta`.
        let mut result = self.run_alpha_loop(
            data, cq, delta, alpha_init, alpha_dual, nlp, search_dir, theta, phi, d_phi,
            /*skip_first*/ false, /*theta_floor*/ 0.0,
        );

        // ---- gh#945: the round-off retry.
        //
        // The branch below this one hands a failed line search to the
        // restoration phase, whose job is to *reduce the constraint
        // violation*. When the iterate the hand-off starts from is already
        // feasible to the round-off of its own constraint evaluation, that
        // phase has nothing to minimize: it converges on its first iterate,
        // returns the point it was given, and the solve dies from the
        // optimum with `Error_In_Step_Computation`.
        //
        // What blocked the line search in that situation is not a real
        // filter entry. `theta` at every entry and at every trial is one or
        // two ulp of the same cancellation, so the `theta` arm of
        // `FilterEntry::Acceptable` turns on which way the last constraint
        // sum rounded. Where it rounds the wrong way the entry falls back on
        // its `phi` arm alone, and a one-dimensional filter on `phi` is a
        // *monotone* test — strictly stronger than the Armijo condition the
        // filter method exists to replace, and able to reject the step the
        // algorithm has to take. Measured on gh#945 at iteration 94, trial
        // 3, `alpha = 0.125`: the trial cut `phi` by 5.1e-9 and passed
        // Armijo, the entry's `phi` was 2.0e-8 below it, and the whole
        // decision turned on `theta` 5.55e-16 against 1.11e-16.
        //
        // So before the hand-off that cannot work, re-run the alpha loop
        // once with the `theta` axis measured against `theta`'s own
        // evaluation noise (`IpoptCq::theta_evaluation_noise_floor`). A
        // point that genuinely worsens feasibility is still dominated; a
        // point that differs from an entry only in how the sum rounded is
        // not. If the retry finds nothing either, the original outcome
        // stands and the hand-off proceeds exactly as before — which is why
        // this can only ever be reached on a trajectory that was otherwise
        // about to enter restoration.
        if self.filter_theta_roundoff_retry
            && !self.in_watchdog
            && matches!(
                result,
                AlphaResult::Failed { .. } | AlphaResult::TinyStep { .. }
            )
        {
            // `theta <= floor` is the gate, and it is the whole reason this
            // is a retry rather than a filter setting. Applying the floor to
            // every filter decision fixes gh#945 too and costs MacMPEC's
            // `qpec_small` its answer at exactly the floor gh#945 needs, with
            // no constant and no scale-aware formula between them. This gate
            // is a question about the *iterate*, not about a pair of entries:
            // `qpec_small`'s one line-search failure under the `prod_eq`
            // lowering sits at `theta = 1.746646e-15` against a floor of
            // `6.664715e-16`, 2.6x above it, so restoration there has real
            // violation to work on, the gate declines, and that fixture is
            // byte-identical. See
            // `pounce-algorithm/tests/issue_884_biactive_dual_divergence.rs`,
            // `the_gh945_retry_gate_is_what_this_fixture_relies_on`.
            let floor = cq.borrow().theta_evaluation_noise_floor();
            // The gate reads the same *capped* allowance the filter does, not
            // the raw bound (gh#946 review). `theta_evaluation_noise_floor` is
            // a product of ∞-norms, so on a badly scaled model it runs orders
            // above the noise the near-zero rows carry, and gating on it opens
            // the retry exactly where the rule above says it must not:
            // `square_flowsheet_resto` reads a floor of 2.0e-7 against a
            // `theta` pinned at 1.04e-9, five orders above round-off and with
            // real violation for restoration to work on. The cap is
            // `compare_le`'s band, evaluated here at the iterate as
            // [`super::filter::entry_accepts`] evaluates it at the entry.
            let gate = floor.min(10.0 * Number::EPSILON * theta.abs().max(1.0));
            if floor > 0.0 && theta <= gate {
                // No SOC on the retry: `search_dir` was consumed by the
                // first pass, and the point of this pass is the filter
                // decision, not a different direction.
                let retry = self.run_alpha_loop(
                    data, cq, delta, alpha_init, alpha_dual, nlp, None, theta, phi, d_phi,
                    /*skip_first*/ false, floor,
                );
                // Take the retry's outcome when it found a point, and when
                // the time budget went during it (pounce#242) — that one is
                // terminal and must not be masked by the first pass's
                // failure. Anything else leaves the original outcome, and
                // with it the info fields the hand-off reports.
                if matches!(retry, AlphaResult::Accepted { .. } | AlphaResult::Deadline) {
                    result = retry;
                }
            }
        }

        match result {
            AlphaResult::Accepted { n_steps } => {
                // Update the shortened-iter counter
                // (`IpBacktrackingLineSearch.cpp:644-655`).
                if n_steps == 0 {
                    self.watchdog_shortened_iter = 0;
                } else {
                    self.watchdog_shortened_iter += 1;
                }
                self.note_accepted_step(cq, n_steps);
                if self.in_watchdog {
                    // Watchdog success — clear state, info char already
                    // stamped by the alpha loop's
                    // `update_for_next_iteration` call. Upstream also
                    // appends "W" to the info string here; pounce
                    // doesn't track an info string yet.
                    self.in_watchdog = false;
                    self.watchdog_iterate = None;
                    self.watchdog_delta = None;
                    self.watchdog_shortened_iter = 0;
                }
                Outcome::Accepted
            }
            AlphaResult::TinyStep {
                n_steps,
                last_alpha,
            } => {
                let mut d = data.borrow_mut();
                d.trial = None;
                d.info_alpha_primal = last_alpha;
                d.info_alpha_dual = 0.0;
                d.info_alpha_primal_char = 'R';
                d.info_ls_count = n_steps + 1;
                Outcome::TinyStep
            }
            AlphaResult::Failed {
                n_steps,
                last_alpha,
                evaluation_error,
            } => {
                if self.in_watchdog {
                    self.handle_watchdog_failure(
                        data,
                        cq,
                        alpha_dual,
                        nlp,
                        n_steps,
                        last_alpha,
                        evaluation_error,
                    )
                } else {
                    // Genuine failure → restoration.
                    let mut d = data.borrow_mut();
                    d.trial = None;
                    d.info_alpha_primal = last_alpha;
                    d.info_alpha_dual = 0.0;
                    d.info_alpha_primal_char = 'R';
                    d.info_ls_count = n_steps + 1;
                    Outcome::Failed
                }
            }
            // Time budget crossed mid-loop (pounce#242) — terminal, and it
            // pre-empts the watchdog: there is no point reverting to a
            // snapshot when the caller is about to stop the solve.
            AlphaResult::Deadline => Outcome::Deadline,
        }
    }

    /// Snapshot the current `(curr, delta, theta, phi, d_phi)` and
    /// activate the watchdog. Mirrors upstream
    /// `IpBacktrackingLineSearch::StartWatchDog`
    /// (`IpBacktrackingLineSearch.cpp:855-869`) plus
    /// `IpFilterLSAcceptor::StartWatchDog`
    /// (`IpFilterLSAcceptor.cpp:506-513`) — pounce stores the
    /// frozen reference values directly on the driver because the
    /// acceptor is stateless w.r.t. reference values (the driver
    /// passes them per call).
    fn start_watchdog(
        &mut self,
        data: &IpoptDataHandle,
        cq: &IpoptCqHandle,
        delta: &IteratesVector,
    ) {
        let curr = data.borrow().curr.clone();
        let Some(curr) = curr else {
            return;
        };
        self.in_watchdog = true;
        self.watchdog_iterate = Some(curr);
        self.watchdog_delta = Some(delta.clone());
        self.watchdog_trial_iter = 0;
        self.watchdog_theta = cq.borrow().curr_constraint_violation();
        self.watchdog_phi = cq.borrow().curr_barrier_obj();
        self.watchdog_d_phi = self.compute_d_phi(cq, delta);
    }

    /// Handle alpha-loop failure while in watchdog mode. Bumps
    /// `watchdog_trial_iter`; if the cap is exceeded, reverts to the
    /// snapshot (StopWatchDog) and re-runs the alpha-loop on the
    /// saved `delta` with `skip_first=true`. Otherwise accepts the
    /// current trial as 'w' and returns. Mirrors
    /// `IpBacktrackingLineSearch.cpp:480-503` together with
    /// `IpBacktrackingLineSearch.cpp:871-908`'s `StopWatchDog`.
    fn handle_watchdog_failure(
        &mut self,
        data: &IpoptDataHandle,
        cq: &IpoptCqHandle,
        alpha_dual: Number,
        nlp: Option<&Rc<RefCell<dyn IpoptNlp>>>,
        n_steps: i32,
        last_alpha: Number,
        evaluation_error: bool,
    ) -> Outcome {
        self.watchdog_trial_iter += 1;
        // Mirror upstream `IpBacktrackingLineSearch.cpp:493`:
        // `if (evaluation_error || watchdog_trial_iter > max)` →
        // StopWatchDog. A non-finite trial must NOT be promoted via
        // the 'w' accept-anyway path; doing so propagates NaN/Inf
        // into the next outer iter and the iterate is unrecoverable
        // (observed on PFIT3, PFIT4).
        if evaluation_error || self.watchdog_trial_iter > self.watchdog_trial_iter_max {
            // StopWatchDog: revert curr to the snapshot, re-run on
            // saved delta with `skip_first=true` (alpha starts at
            // `alpha_init * alpha_red_factor`).
            let snapshot_iter = self.watchdog_iterate.take();
            let snapshot_delta = self.watchdog_delta.take();
            self.in_watchdog = false;
            self.watchdog_shortened_iter = 0;
            let (Some(snap), Some(snap_delta)) = (snapshot_iter, snapshot_delta) else {
                // Defensive — this should not happen if start_watchdog
                // ran successfully. Fall through to genuine failure.
                let mut d = data.borrow_mut();
                d.trial = None;
                d.info_alpha_primal = last_alpha;
                d.info_alpha_dual = 0.0;
                d.info_alpha_primal_char = 'R';
                d.info_ls_count = n_steps + 1;
                return Outcome::Failed;
            };
            {
                let mut d = data.borrow_mut();
                d.set_curr(snap);
            }
            let theta = cq.borrow().curr_constraint_violation();
            let phi = cq.borrow().curr_barrier_obj();
            let d_phi = self.compute_d_phi(cq, &snap_delta);
            // Recompute the fraction-to-the-boundary caps from the
            // *reverted* snapshot direction at the *reverted* iterate
            // (`curr` was just set to `snap`). This mirrors upstream
            // `IpBacktrackingLineSearch::FindAcceptableTrialPoint`, which
            // recomputes `alpha_primal_max` / `alpha_dual_max` from
            // `actual_delta_` after `StopWatchDog` has reverted it to the
            // snapshot — the whole FindAcceptableTrialPoint body re-runs
            // on the recovered direction, caps included.
            //
            // The failed direction's caps (the `alpha_init` / `alpha_dual`
            // this method was handed, sized for the pre-revert iterate and
            // the now-abandoned search direction) are NOT reused: applying
            // them to `snap_delta` is wrong in both directions. If the
            // failed cap is looser than the snapshot's FTB limit, the first
            // retry trial overshoots the boundary — a negative slack /
            // bound-multiplier, i.e. a non-finite barrier objective — and
            // the loop wastes trials backtracking out of infeasibility; if
            // tighter, it needlessly shortens a feasible step. Clamp by the
            // full step `1.0` (the default `alpha_max`), matching the main
            // path's `alpha_init.min(alpha_primal_max)` at
            // `ipopt_alg.rs:1045`.
            let tau = data.borrow().curr_tau;
            let (alpha_primal_retry, alpha_dual_retry) = {
                let cq_ref = cq.borrow();
                (
                    1.0_f64.min(cq_ref.aff_step_alpha_primal_max(&snap_delta, tau)),
                    1.0_f64.min(cq_ref.aff_step_alpha_dual_max(&snap_delta, tau)),
                )
            };
            // SOC is disabled on the StopWatchDog retry. The original
            // `search_dir` was consumed by the first alpha-loop call
            // and we want a plain backtracking pass over the saved
            // delta; mirrors upstream's behavior of not running the
            // soc_method on the recovered search (hence `search_dir =
            // None` and `skip_first = true`, which starts the retry from
            // `alpha_*_retry * alpha_red_factor`).
            let result2 = self.run_alpha_loop(
                data,
                cq,
                &snap_delta,
                alpha_primal_retry,
                alpha_dual_retry,
                nlp,
                None,
                theta,
                phi,
                d_phi,
                /*skip_first*/ true,
                /*theta_floor*/ 0.0,
            );
            match result2 {
                AlphaResult::Accepted { n_steps: ns2 } => {
                    if ns2 == 0 {
                        self.watchdog_shortened_iter = 0;
                    } else {
                        self.watchdog_shortened_iter += 1;
                    }
                    Outcome::Accepted
                }
                AlphaResult::TinyStep {
                    n_steps: ns2,
                    last_alpha: la2,
                } => {
                    let mut d = data.borrow_mut();
                    d.trial = None;
                    d.info_alpha_primal = la2;
                    d.info_alpha_dual = 0.0;
                    d.info_alpha_primal_char = 'R';
                    d.info_ls_count = ns2 + 1;
                    Outcome::TinyStep
                }
                AlphaResult::Failed {
                    n_steps: ns2,
                    last_alpha: la2,
                    evaluation_error: _,
                } => {
                    let mut d = data.borrow_mut();
                    d.trial = None;
                    d.info_alpha_primal = la2;
                    d.info_alpha_dual = 0.0;
                    d.info_alpha_primal_char = 'R';
                    d.info_ls_count = ns2 + 1;
                    Outcome::Failed
                }
                // Deadline crossed during the StopWatchDog retry sweep
                // (pounce#242) — propagate the terminal outcome.
                AlphaResult::Deadline => Outcome::Deadline,
            }
        } else {
            // Accept the last attempted trial despite filter rejection
            // — `accept-anyway` watchdog branch
            // (`IpBacktrackingLineSearch.cpp:498-503`). The trial
            // iterate from the final α attempt is already in
            // `data.trial`. Crucially, we do NOT call
            // `update_for_next_iteration`, so the filter is NOT
            // augmented (matching upstream's char='w' branch at
            // line 833-836 which skips `UpdateForNextIteration`).
            let mut d = data.borrow_mut();
            d.info_alpha_primal = last_alpha;
            d.info_alpha_dual = alpha_dual;
            d.info_alpha_primal_char = 'w';
            d.info_ls_count = n_steps + 1;
            Outcome::Accepted
        }
    }

    /// Inner alpha-reduction loop. Tries
    /// `alpha = alpha_init * alpha_red_factor^k` (or
    /// `alpha_red_factor^(k+1)` when `skip_first=true`) and consults
    /// the acceptor against the supplied reference `(theta, phi, d_phi)`.
    /// On accept stamps the info fields and calls
    /// `update_for_next_iteration`. On reject leaves the LAST trial in
    /// `data.trial` so the watchdog `accept-anyway` path can promote
    /// it.
    #[allow(clippy::too_many_arguments)]
    fn run_alpha_loop(
        &mut self,
        data: &IpoptDataHandle,
        cq: &IpoptCqHandle,
        delta: &IteratesVector,
        alpha_init: Number,
        alpha_dual: Number,
        nlp: Option<&Rc<RefCell<dyn IpoptNlp>>>,
        search_dir: Option<&mut PdSearchDirCalc>,
        theta: Number,
        phi: Number,
        d_phi: Number,
        skip_first: bool,
        theta_floor: Number,
    ) -> AlphaResult {
        // Every α-loop states its `theta` floor, and every α-loop leaves it at
        // zero. Only the gh#945 retry passes a nonzero one, and having the set
        // and the clear be this function's own entry and exit is what makes
        // "left switched on" unreachable rather than merely tested for
        // (gh#946 review): the floor cannot outlive the pass that asked for
        // it, and the paths that read the filter outside an α-loop — the
        // acceptor's `make_orig_progress_check` snapshot among them — always
        // see zero.
        self.acceptor.set_theta_roundoff_floor(theta_floor);
        self.noise_limit_detected = false;
        let mut search_dir = search_dir;
        let mut result = self.run_alpha_loop_inner(
            data,
            cq,
            delta,
            alpha_init,
            alpha_dual,
            nlp,
            search_dir.as_deref_mut(),
            theta,
            phi,
            d_phi,
            skip_first,
        );
        // gh#1016: the loop was about to accept a step too small to move the
        // iterate (and declined to, before touching the acceptor). That is
        // not progress, it is the objective's noise floor swallowing the
        // whole backtracking sweep (each halving changes `phi` by round-off,
        // none of it a decrease). Say so and run the loop once more, now
        // allowed to judge a trial by the slope of `phi` instead of its
        // value. Once per solve: after the flag is set a null step is just a
        // step.
        if self.noise_limit_detected {
            self.objective_noise_limited = true;
            // gh#1373: the convergence check needs to know too (see
            // `IpoptData::objective_noise_limited`).
            data.borrow_mut().objective_noise_limited = true;
            tracing::info!(
                phi,
                d_phi,
                "line search was about to accept a step too small to move the iterate: the \
                 objective's evaluation noise exceeds the decrease it can resolve; judging further trials \
                 by the slope of the barrier objective as well (gh#1016)"
            );
            self.noise_limit_detected = false;
            result = self.run_alpha_loop_inner(
                data,
                cq,
                delta,
                alpha_init,
                alpha_dual,
                nlp,
                search_dir.as_deref_mut(),
                theta,
                phi,
                d_phi,
                skip_first,
            );
        }
        self.acceptor.set_theta_roundoff_floor(0.0);
        result
    }

    /// True iff a step of length `alpha` along `delta` is smaller than the
    /// resolution of the iterate it is added to — `alpha * ||dx||_inf` at or
    /// below a few ulps of `||x||_inf`, so `x + alpha*dx` rounds back to `x`
    /// in the coordinate that moves most.
    fn is_null_step(curr: &IteratesVector, delta: &IteratesVector, alpha: Number) -> bool {
        let moved = alpha * delta.x.amax().max(delta.s.amax());
        let scale = curr.x.amax().max(curr.s.amax());
        scale > 0.0 && moved <= 4.0 * Number::EPSILON * scale
    }

    /// gh#1016: the approximate-Wolfe override. See
    /// [`Self::objective_noise_limited`]. The trial has been staged in
    /// `data.trial`; costs one objective-gradient evaluation when it gets
    /// as far as the slope, and nothing otherwise.
    ///
    /// gh#1373: `slope_too_steep` is set when the slope was read and is
    /// still steeper than `WOLFE_SIGMA * phi'(0)`. The caller then stops
    /// asking for the rest of the sweep: the trials after it are shorter
    /// steps along the same ray, and where `phi` is convex along that ray
    /// its slope only gets steeper as `alpha` shrinks, so none of them can
    /// pass. Without that, a sweep whose `phi'(0)` sits at the gradient's
    /// own noise level spends one gradient per trial on a test it cannot
    /// pass (measured: ~14 gradients per Hessian on a noisy least-squares
    /// fit, `tests/issue_1373_noise_wolfe_gradient_count.rs`).
    #[allow(clippy::too_many_arguments)]
    fn passes_noise_limited_wolfe(
        &self,
        cq: &IpoptCqHandle,
        delta: &IteratesVector,
        theta: Number,
        theta_trial: Number,
        phi: Number,
        d_phi: Number,
        phi_trial: Number,
        slope_too_steep: &mut bool,
    ) -> bool {
        let band = 10.0 * Number::EPSILON;
        if !self.objective_noise_limited
            || self.in_watchdog
            || !(d_phi < 0.0)
            || theta.max(theta_trial) > band
            || (phi_trial - phi).abs() > WOLFE_EPS * phi.abs().max(1.0)
        {
            return false;
        }
        let cq_ref = cq.borrow();
        let d_phi_trial = cq_ref.trial_grad_barrier_obj_x().dot(&*delta.x)
            + cq_ref.trial_grad_barrier_obj_s().dot(&*delta.s);
        if !d_phi_trial.is_finite() {
            return false;
        }
        if d_phi_trial < WOLFE_SIGMA * d_phi {
            *slope_too_steep = true;
            return false;
        }
        d_phi_trial <= (2.0 * WOLFE_DELTA - 1.0) * d_phi
    }

    #[allow(clippy::too_many_arguments)]
    fn run_alpha_loop_inner(
        &mut self,
        data: &IpoptDataHandle,
        cq: &IpoptCqHandle,
        delta: &IteratesVector,
        alpha_init: Number,
        alpha_dual: Number,
        nlp: Option<&Rc<RefCell<dyn IpoptNlp>>>,
        search_dir: Option<&mut PdSearchDirCalc>,
        theta: Number,
        phi: Number,
        d_phi: Number,
        skip_first: bool,
    ) -> AlphaResult {
        let curr = match data.borrow().curr.clone() {
            Some(c) => c,
            None => {
                return AlphaResult::Failed {
                    n_steps: 0,
                    last_alpha: 0.0,
                    evaluation_error: false,
                };
            }
        };

        let mut evaluation_error = false;
        // gh#1373: a trial whose slope was still too steep for the
        // noise-limited Wolfe test ends that test for this sweep; see
        // `passes_noise_limited_wolfe`.
        let mut wolfe_slope_too_steep = false;
        // gh#1373: the previous rejected trial's `(alpha, phi_trial - phi)`
        // while `phi` rose along a descent direction; see `uphill_skip_alpha`.
        let mut prev_rise: Option<(Number, Number)> = None;

        let mut soc_search_dir = search_dir;
        let (mut c_soc_buf, mut dms_soc_buf) =
            if soc_search_dir.is_some() && nlp.is_some() && self.max_soc > 0 && !skip_first {
                let cq_ref = cq.borrow();
                let curr_c = cq_ref.curr_c();
                let curr_dms = cq_ref.curr_d_minus_s();
                let mut c_soc = curr_c.make_new();
                c_soc.copy(&*curr_c);
                let mut dms_soc = curr_dms.make_new();
                dms_soc.copy(&*curr_dms);
                (Some(c_soc), Some(dms_soc))
            } else {
                (None, None)
            };

        let alpha_cold = if skip_first {
            alpha_init * self.alpha_red_factor
        } else {
            alpha_init
        };
        let mut alpha = if skip_first {
            alpha_init * self.alpha_red_factor
        } else if !self.in_watchdog && cq.borrow().constraint_violation_rows() == 0 {
            warm_start_alpha(
                alpha_init,
                self.last_accept,
                data.borrow().stall_iters,
                self.alpha_red_factor,
            )
        } else {
            alpha_init
        };
        let started_warm = alpha < alpha_cold;
        let mut last_alpha = alpha;
        let mut n_steps: i32 = 0;
        // Smallest step allowed before the loop bails. Upstream
        // `DoBacktrackingLineSearch` sets `alpha_min = alpha_primal_max`
        // (the FTB max step) while in the watchdog window, *bypassing*
        // the acceptor's `CalculateAlphaMin`
        // (`IpBacktrackingLineSearch.cpp:700-704`). Together with the
        // `|| n_steps == 0` loop guard (cpp:740) this guarantees the
        // single full-step watchdog trial always runs, is rejected, and
        // is then routed through the watchdog handler (accept-anyway 'w'
        // or `StopWatchDog` revert). If pounce instead applied the
        // acceptor floor here, a tiny FTB step under watchdog (e.g.
        // scon1dls iter 50, alpha ~6e-13 << acceptor min) would trip the
        // `alpha < alpha_min_eff` early-out below with zero trials and
        // return `TinyStep`, which `run_filter_line_search` hands back
        // directly — bypassing `handle_watchdog_failure`. The watchdog
        // would never revert, `curr` would stay at the diverged iterate,
        // and the solve would die with `ErrorInStepComputation` while
        // upstream IPOPT converges.
        let alpha_min_eff = if self.in_watchdog {
            alpha_init
        } else {
            let acceptor_alpha_min = self.acceptor.calc_alpha_min(d_phi, theta);
            effective_alpha_min(
                acceptor_alpha_min,
                self.alpha_min,
                self.acceptor.in_switching_region(theta),
            )
        };
        let max_trials =
            trials_to_reach(alpha, alpha_min_eff, self.alpha_red_factor, self.max_trials);

        for trial in 0..max_trials {
            // Fine-grained time-budget gate (pounce#242): each trial
            // evaluates the constraints / barrier objective, which on a
            // large problem is not cheap, so honor the deadline at
            // per-trial granularity rather than letting a full backtracking
            // sweep run past it. Bail before staging another trial; no
            // trial is promoted, so `data.curr` stays the best iterate.
            if data
                .borrow()
                .deadline
                .as_ref()
                .is_some_and(|dl| dl.exceeded().is_some())
            {
                return AlphaResult::Deadline;
            }
            if alpha < alpha_min_eff {
                return AlphaResult::TinyStep {
                    n_steps,
                    last_alpha,
                };
            }
            last_alpha = alpha;
            n_steps = trial;

            let alpha_y = self.step_alpha_y(alpha, alpha_dual, delta);
            let trial_iv = scaled_step(&curr, delta, alpha, alpha_y, alpha_dual);
            data.borrow_mut().set_trial(trial_iv);

            let theta_trial = cq.borrow().trial_constraint_violation();
            let phi_trial = cq.borrow().trial_barrier_obj();
            if !theta_trial.is_finite() || !phi_trial.is_finite() {
                // Mirror upstream `IpBacktrackingLineSearch.cpp:776-784`:
                // a non-finite eval is treated as `Eval_Error`, sets the
                // `evaluation_error` flag, and the alpha-loop continues
                // to backtrack. Under watchdog, upstream breaks out
                // immediately (line 791-794) so the watchdog handler
                // can force StopWatchDog via line 493.
                evaluation_error = true;
                if self.in_watchdog {
                    return AlphaResult::Failed {
                        n_steps: trial,
                        last_alpha: alpha,
                        evaluation_error: true,
                    };
                }
                alpha *= self.alpha_red_factor;
                continue;
            }

            // `accept_after_max_steps` (upstream
            // `IpBacktrackingLineSearch.cpp:759-770`): once this many
            // backtracking steps have been taken, take the point
            // whatever the acceptor thinks of it. Upstream evaluates
            // the trial objective/violation first so an evaluation
            // error still backtracks — that is the finiteness check
            // just above — then calls `Reset()` (leave soft resto,
            // reset the acceptor) and accepts. `-1` disables it, so a
            // solve that does not set the option never takes this
            // branch and the acceptor decides as before.
            let force_accept =
                self.accept_after_max_steps >= 0 && trial >= self.accept_after_max_steps;
            let mut decision = if force_accept {
                self.in_soft_resto_phase = false;
                self.soft_resto_counter = 0;
                self.acceptor.reset();
                AcceptDecision::Accept
            } else {
                self.acceptor
                    .check_trial_point(alpha, theta, phi, d_phi, theta_trial, phi_trial)
            };
            let judged_by_acceptor = !force_accept && decision == AcceptDecision::Accept;
            if decision == AcceptDecision::Reject
                && !wolfe_slope_too_steep
                && self.passes_noise_limited_wolfe(
                    cq,
                    delta,
                    theta,
                    theta_trial,
                    phi,
                    d_phi,
                    phi_trial,
                    &mut wolfe_slope_too_steep,
                )
            {
                decision = AcceptDecision::Accept;
            }
            // gh#1016: a null step is not an acceptance. Checked before the
            // acceptor hears about the step, so the re-run in
            // `run_alpha_loop` starts from an untouched filter. Models with
            // constraint rows are excluded: the slope test reads `phi` alone,
            // and with constraints the multiplier estimate the step leaves
            // behind is not what the slope vouches for (the L-BFGS leg of
            // `eigena2` ends `Solved_To_Acceptable_Level` with an unscaled
            // dual residual of 25 against `dual_inf_tol = 1`).
            if decision == AcceptDecision::Accept
                && self.objective_noise_wolfe
                && !self.objective_noise_limited
                && !self.in_watchdog
                && d_phi < 0.0
                && Self::is_null_step(&curr, delta, alpha)
                && cq.borrow().constraint_violation_rows() == 0
            {
                self.noise_limit_detected = true;
                return AlphaResult::Failed {
                    n_steps: trial,
                    last_alpha: alpha,
                    evaluation_error,
                };
            }
            if decision == AcceptDecision::Accept {
                // gh#1211: in the last barrier problem, a full step accepted
                // on its first trial may be replaced by its second-order
                // correction. Only a step the acceptor itself judged (not a
                // forced or slope-test acceptance), never under watchdog,
                // and only while the trial still leaves a constraint
                // residual to remove.
                let mut phi_accepted = phi_trial;
                let mut alpha_dual_accepted = alpha_dual;
                let mut corrected = false;
                if self.tail_soc
                    && judged_by_acceptor
                    && trial == 0
                    && !skip_first
                    && !self.in_watchdog
                    && alpha == 1.0
                    && theta_trial > 0.0
                    && data.borrow().mu_at_floor()
                    && let (Some(sd), Some(nlp_ref)) = (soc_search_dir.as_deref_mut(), nlp)
                    && let Some((phi_soc, alpha_dual_soc)) = self.try_tail_soc(
                        data,
                        cq,
                        nlp_ref,
                        sd,
                        &curr,
                        theta,
                        phi,
                        d_phi,
                        theta_trial,
                    )
                {
                    phi_accepted = phi_soc;
                    alpha_dual_accepted = alpha_dual_soc;
                    corrected = true;
                }
                let mode =
                    self.acceptor
                        .update_for_next_iteration(alpha, theta, phi, d_phi, phi_accepted);
                let mode = if corrected {
                    mode.to_ascii_uppercase()
                } else {
                    mode
                };
                if std::env::var_os("POUNCE_DBG_LS").is_some() {
                    let d = data.borrow();
                    tracing::debug!(target: "pounce::linesearch",
                        "[PN_LS] iter={} mu={:.3e} alpha={:.3e} alpha_d={:.3e} mode={} theta={:.6e} theta_trial={:.6e} phi={:.6e} phi_trial={:.6e} n_steps={}",
                        d.iter_count, d.curr_mu, alpha, alpha_dual, mode, theta, theta_trial, phi, phi_trial, trial
                    );
                }
                let mut d = data.borrow_mut();
                d.info_alpha_primal = alpha;
                d.info_alpha_dual = alpha_dual_accepted;
                d.info_ls_count = trial + 1;
                d.info_alpha_primal_char = mode;
                drop(d);
                self.last_accept = Some((alpha, trial + 1, started_warm));
                return AlphaResult::Accepted { n_steps: trial };
            }

            // Watchdog: under upstream `IpBacktrackingLineSearch.cpp:791-794`,
            // a failed trial inside the watchdog window breaks out of the
            // alpha-loop immediately — alpha is NOT reduced. The trial just
            // attempted (at the full `alpha_init`) is left in `data.trial`
            // so `handle_watchdog_failure` can promote it via the 'w'
            // accept-anyway branch. Without this break, pounce kept
            // reducing alpha under watchdog and accepted the same tiny
            // step that triggered watchdog activation in the first place,
            // leaving the iterate stalled (observed on HATFLDFLNE: iter 11
            // accepted α=1.22e-4 'h' instead of α=1.00 'w').
            if self.in_watchdog {
                return AlphaResult::Failed {
                    n_steps: trial,
                    last_alpha: alpha,
                    evaluation_error,
                };
            }

            // gh#1442: after enough backtracked steps in a row, a model
            // expected to be infeasible does not get another shortened one:
            // the first rejected trial ends the search and restoration takes
            // over (`IpBacktrackingLineSearch.cpp:798-804`).
            if self.expect_infeasible_problem
                && self.successive_shortened_steps >= EXPECT_INFEASIBLE_SHORTENED_STEPS
            {
                tracing::debug!(target: "pounce::linesearch",
                    shortened_steps = self.successive_shortened_steps,
                    "expect_infeasible_problem: successive shortened steps, entering restoration");
                return AlphaResult::Failed {
                    n_steps: trial,
                    last_alpha: alpha,
                    evaluation_error,
                };
            }

            // SOC: only on the first non-skipped trial when constraint
            // violation grew. Disabled when `skip_first=true` (no SOC
            // buffers were allocated). Also disabled under watchdog (the
            // `in_watchdog` break above pre-empts SOC, matching upstream
            // which gates SOC after the in_watchdog break).
            if trial == 0
                && !skip_first
                && self.max_soc > 0
                && theta <= theta_trial
                && c_soc_buf.is_some()
                && dms_soc_buf.is_some()
            {
                let alpha_test = alpha;
                let mut count_soc: i32 = 0;
                let mut theta_soc_old: Number = 0.0;
                let mut theta_trial_local = theta_trial;
                let mut alpha_primal_soc = alpha;
                let mut soc_accepted = false;
                while count_soc < self.max_soc
                    && !soc_accepted
                    && (count_soc == 0 || theta_trial_local <= self.kappa_soc * theta_soc_old)
                {
                    theta_soc_old = theta_trial_local;
                    {
                        let cq_ref = cq.borrow();
                        let trial_c = cq_ref.trial_c();
                        let trial_dms = cq_ref.trial_d_minus_s();
                        if let Some(c_soc) = c_soc_buf.as_mut() {
                            c_soc.scal(alpha_primal_soc);
                            c_soc.axpy(1.0, &*trial_c);
                        }
                        if let Some(dms_soc) = dms_soc_buf.as_mut() {
                            dms_soc.scal(alpha_primal_soc);
                            dms_soc.axpy(1.0, &*trial_dms);
                        }
                    }
                    let delta_soc_opt = {
                        let sd = soc_search_dir
                            .as_deref_mut()
                            .expect("SOC: search_dir is gated above");
                        let nlp_ref = nlp.expect("SOC: nlp is gated above");
                        let c_soc = c_soc_buf.as_deref().expect("SOC: c_soc_buf is gated above");
                        let dms_soc = dms_soc_buf
                            .as_deref()
                            .expect("SOC: dms_soc_buf is gated above");
                        sd.compute_soc_step(
                            data,
                            cq,
                            nlp_ref,
                            c_soc,
                            dms_soc,
                            alpha_primal_soc,
                            self.soc_method,
                        )
                    };
                    let Some(delta_soc) = delta_soc_opt else {
                        break;
                    };
                    let tau = data.borrow().curr_tau;
                    alpha_primal_soc = cq.borrow().aff_step_alpha_primal_max(&delta_soc, tau);
                    // Upstream `IpFilterLSAcceptor.cpp` sets `actual_delta =
                    // delta_soc` on an accepted SOC step: the *entire* step,
                    // primal and dual, is replaced. The dual update therefore
                    // uses the SOC step's own multiplier components — not the
                    // original `delta` — and the dual fraction-to-boundary is
                    // recomputed from `delta_soc`
                    // (`IpBacktrackingLineSearch.cpp:639`). Applying `delta`'s
                    // duals here left the accepted iterate with a primal from
                    // `delta_soc` but duals from `delta`, diverging `inf_du`
                    // from Ipopt on any `H`-flagged iteration (e.g. CRESC4).
                    let alpha_dual_soc = cq.borrow().aff_step_alpha_dual_max(&delta_soc, tau);
                    // `alpha_for_y` on the SOC step, as upstream's
                    // `PerformDualStep(alpha_primal, alpha_dual_max,
                    // actual_delta)` applies it (gh#1291: this used the
                    // primal length whatever the rule).
                    let alpha_y_soc =
                        self.step_alpha_y(alpha_primal_soc, alpha_dual_soc, &delta_soc);
                    let mut trial_iv = curr.deep_copy();
                    trial_iv.x.axpy(alpha_primal_soc, &*delta_soc.x);
                    trial_iv.s.axpy(alpha_primal_soc, &*delta_soc.s);
                    trial_iv.y_c.axpy(alpha_y_soc, &*delta_soc.y_c);
                    trial_iv.y_d.axpy(alpha_y_soc, &*delta_soc.y_d);
                    trial_iv.z_l.axpy(alpha_dual_soc, &*delta_soc.z_l);
                    trial_iv.z_u.axpy(alpha_dual_soc, &*delta_soc.z_u);
                    trial_iv.v_l.axpy(alpha_dual_soc, &*delta_soc.v_l);
                    trial_iv.v_u.axpy(alpha_dual_soc, &*delta_soc.v_u);
                    let trial_iv = trial_iv.freeze();
                    data.borrow_mut().set_trial(trial_iv);
                    let theta_soc = cq.borrow().trial_constraint_violation();
                    let phi_soc = cq.borrow().trial_barrier_obj();
                    if !theta_soc.is_finite() || !phi_soc.is_finite() {
                        break;
                    }
                    let dec = self
                        .acceptor
                        .check_trial_point(alpha_test, theta, phi, d_phi, theta_soc, phi_soc);
                    if dec == AcceptDecision::Accept {
                        let mode = self
                            .acceptor
                            .update_for_next_iteration(alpha_test, theta, phi, d_phi, phi_soc);
                        let mut d = data.borrow_mut();
                        d.info_alpha_primal = alpha_primal_soc;
                        d.info_alpha_dual = alpha_dual_soc;
                        d.info_ls_count = trial + 1;
                        d.info_alpha_primal_char = mode.to_ascii_uppercase();
                        return AlphaResult::Accepted { n_steps: trial };
                    }
                    count_soc += 1;
                    theta_trial_local = theta_soc;
                    soc_accepted = false;
                }
            }

            let next = if trial < ALPHA_INTERP_MIN_TRIALS {
                // The fixed sequence gets the first `ALPHA_INTERP_MIN_TRIALS`
                // trials to itself; see that constant for why.
                alpha * self.alpha_red_factor
            } else {
                self.next_alpha(alpha, phi, d_phi, phi_trial)
            };
            let rise = phi_trial - phi;
            let skip_to = if d_phi < 0.0
                && rise > 0.0
                && theta_trial == 0.0
                && cq.borrow().constraint_violation_rows() == 0
            {
                let band = if self.objective_noise_limited && !wolfe_slope_too_steep {
                    WOLFE_EPS * phi.abs().max(1.0)
                } else {
                    10.0 * Number::EPSILON * phi.abs().max(1.0)
                };
                let s =
                    uphill_skip_alpha(prev_rise, alpha, rise, d_phi, band, self.alpha_red_factor)
                        .filter(|&a| a >= alpha_min_eff);
                prev_rise = Some((alpha, rise));
                s
            } else {
                prev_rise = None;
                None
            };
            alpha = match skip_to {
                Some(a) if a < next => a,
                _ => next,
            };
        }

        AlphaResult::Failed {
            n_steps,
            last_alpha,
            evaluation_error,
        }
    }

    /// The tail second-order correction (gh#1211). Called with the full
    /// step `x + d` already accepted and staged in `data.trial`.
    ///
    /// A full Newton step leaves a constraint residual
    /// `c(x + d) = O(‖d‖²)` from the constraints' curvature. Near a
    /// solution, with every step a full first-trial acceptance, the
    /// existing SOC (`max_soc`) never runs — it is tried only after a
    /// *rejected* first trial — so the residual is removed only by the next
    /// iteration's step, which leaves a new one of the same order, and
    /// `inf_pr` hovers above `constr_viol_tol` until `‖d‖` itself shrinks.
    /// The correction `p` solves the current primal-dual system (the
    /// factorization in hand, no new one) with the constraint rows set to
    /// `c(x) + c(x + d)` — the right-hand side `max_soc` uses at `α = 1` —
    /// so `c(x + d + p) = O(‖d‖³)` (Nocedal & Wright §15.6; Wächter &
    /// Biegler 2006 §3.4).
    ///
    /// The corrected point replaces the accepted one only if
    ///
    /// * the correction is taken in full — the `O(‖d‖³)` argument is about
    ///   `x + d + p` itself, so a fraction-to-the-boundary cut voids it;
    /// * its constraint violation is strictly below the accepted trial's;
    /// * the acceptor's side-effect-free [`BacktrackingLsAcceptor::is_acceptable`]
    ///   accepts it at the same reference iterate and step size — the test
    ///   an accepted `max_soc` point passes.
    ///
    /// On success returns `(phi_soc, alpha_dual_soc)` with the corrected
    /// point staged as the trial; otherwise restores the original trial and
    /// returns `None`. Costs one back-solve plus one constraint and one
    /// objective evaluation.
    #[allow(clippy::too_many_arguments)]
    fn try_tail_soc(
        &self,
        data: &IpoptDataHandle,
        cq: &IpoptCqHandle,
        nlp: &Rc<RefCell<dyn IpoptNlp>>,
        search_dir: &mut PdSearchDirCalc,
        curr: &IteratesVector,
        theta: Number,
        phi: Number,
        d_phi: Number,
        theta_trial: Number,
    ) -> Option<(Number, Number)> {
        let accepted_trial = data.borrow().trial.clone()?;
        let restore = |data: &IpoptDataHandle| data.borrow_mut().set_trial(accepted_trial.clone());

        let (c_soc, dms_soc) = {
            let cq_ref = cq.borrow();
            let mut c_soc = cq_ref.curr_c().make_new();
            c_soc.copy(&*cq_ref.curr_c());
            c_soc.axpy(1.0, &*cq_ref.trial_c());
            let mut dms_soc = cq_ref.curr_d_minus_s().make_new();
            dms_soc.copy(&*cq_ref.curr_d_minus_s());
            dms_soc.axpy(1.0, &*cq_ref.trial_d_minus_s());
            (c_soc, dms_soc)
        };
        let Some(delta_soc) =
            search_dir.compute_soc_step(data, cq, nlp, &*c_soc, &*dms_soc, 1.0, self.soc_method)
        else {
            return None;
        };
        let tau = data.borrow().curr_tau;
        let alpha_primal_soc = cq.borrow().aff_step_alpha_primal_max(&delta_soc, tau);
        // Discarded before `data.trial` is touched, so the accepted trial is
        // still staged and there is nothing to restore.
        if !tail_soc_is_full_step(alpha_primal_soc) {
            return None;
        }
        let alpha_dual_soc = cq.borrow().aff_step_alpha_dual_max(&delta_soc, tau);
        // A full primal correction; the multipliers follow `alpha_for_y`
        // with that unit length, as every other staged trial does.
        let alpha_y_soc = self.step_alpha_y(1.0, alpha_dual_soc, &delta_soc);
        let mut trial_iv = curr.deep_copy();
        trial_iv.x.axpy(1.0, &*delta_soc.x);
        trial_iv.s.axpy(1.0, &*delta_soc.s);
        trial_iv.y_c.axpy(alpha_y_soc, &*delta_soc.y_c);
        trial_iv.y_d.axpy(alpha_y_soc, &*delta_soc.y_d);
        trial_iv.z_l.axpy(alpha_dual_soc, &*delta_soc.z_l);
        trial_iv.z_u.axpy(alpha_dual_soc, &*delta_soc.z_u);
        trial_iv.v_l.axpy(alpha_dual_soc, &*delta_soc.v_l);
        trial_iv.v_u.axpy(alpha_dual_soc, &*delta_soc.v_u);
        data.borrow_mut().set_trial(trial_iv.freeze());

        let theta_soc = cq.borrow().trial_constraint_violation();
        let phi_soc = cq.borrow().trial_barrier_obj();
        // Judged against the filter as it stands *after* the accepted trial's
        // own `check_trial_point`, i.e. after its bookkeeping has run. If that
        // call fired the filter-reset heuristic (`max_filter_resets`), the
        // filter is empty here and the correction is judged against the
        // iterate test alone, whereas the accepted trial was also held to the
        // pre-reset filter. That is the same test every trial faces after a
        // reset, so the corrected point is no less acceptable than any later
        // one would be. Narrow: the heuristic fires only after
        // `filter_reset_trigger` successive filter rejections, while this
        // path runs only on a first-trial acceptance.
        let verdict = tail_soc_verdict(theta_trial, theta_soc, phi_soc, |t, p| {
            self.acceptor.is_acceptable(1.0, theta, phi, d_phi, t, p)
        });
        if verdict == TailSocVerdict::Keep {
            tracing::debug!(target: "pounce::linesearch",
                theta_trial, theta_soc, "tail second-order correction accepted (gh#1211)");
            Some((phi_soc, alpha_dual_soc))
        } else {
            restore(data);
            None
        }
    }

    /// The next backtracking trial step, given that `alpha` was
    /// rejected and `phi_trial = φ(alpha)` was measured there.
    ///
    /// Upstream reduces by a fixed factor, `alpha *= alpha_red_factor`
    /// (`IpBacktrackingLineSearch.cpp`), which walks down in halves and
    /// so needs `log₂(1/α*)` trial points to reach a step of size `α*`.
    /// That is cheap when the model is roughly right and ruinous when
    /// it is not: on gh#818's unconstrained ill-conditioned quadratic
    /// the limited-memory model understates the curvature along `d` by
    /// six orders of magnitude, the acceptable step is `α ≈ 4e-6`, and
    /// every iteration spends 19–20 trial points — each a full
    /// objective evaluation — walking there. Under `alpha_red_factor
    /// 0.2` (nine trials instead of twenty) the same solve goes from
    /// `Maximum_Iterations_Exceeded` at 2000 iterations to converged at
    /// 1099, which is the measurement that says the trial *sequence*,
    /// not the acceptance test, is what costs.
    ///
    /// So instead of a fixed factor, fit the quadratic through
    /// `(0, φ)`, `(0, φ')` and `(alpha, φ(alpha))` and jump to its
    /// minimizer — the textbook safeguarded backtracking step
    /// (Nocedal & Wright, *Numerical Optimization* §3.5;
    /// Dennis & Schnabel Alg. A6.3.1). This is a heuristic for *which*
    /// `alpha` to try next and nothing more: the acceptor still decides
    /// whether a trial is taken, so no step this method proposes can be
    /// accepted that the fixed-factor sequence would have rejected.
    ///
    /// Two safeguards keep it bounded, and they are what make the
    /// change safe rather than merely faster:
    ///
    /// * **Never slower than upstream.** The result is capped at
    ///   `alpha_red_factor · alpha`, so the trial sequence still
    ///   contracts at least as fast as the plain geometric one and the
    ///   `alpha < alpha_min_eff` bail is still reached in a bounded
    ///   number of trials.
    /// * **Never a collapse.** The result is floored at
    ///   `alpha_red_factor_min · alpha` (default 0.05, i.e. at most a
    ///   20× reduction per trial), so one badly-shaped `φ` cannot drop
    ///   `alpha` to noise in a single step and skip past an acceptable
    ///   interval. The cap wins if a caller inverts the pair, so the
    ///   two options can be set in either order without aborting the
    ///   solve.
    ///
    /// Falls back to the fixed factor whenever the interpolation is not
    /// defined: a non-descent `d_phi` (the quadratic has no positive
    /// minimizer), a non-finite `phi_trial`, or a non-positive
    /// denominator (`φ(alpha)` below the tangent line, i.e. the fit is
    /// concave and its stationary point is a maximum).
    fn next_alpha(&self, alpha: Number, phi: Number, d_phi: Number, phi_trial: Number) -> Number {
        let fixed = alpha * self.alpha_red_factor;
        if !(d_phi < 0.0) || !phi_trial.is_finite() || !phi.is_finite() {
            return fixed;
        }
        // φ(α) ≈ φ + φ'·α + c·α², with c pinned by the measured
        // `phi_trial`; the minimizer is −φ'/(2c).
        let denom = 2.0 * (phi_trial - phi - d_phi * alpha);
        if !(denom > 0.0) {
            return fixed;
        }
        let alpha_q = -d_phi * alpha * alpha / denom;
        if !alpha_q.is_finite() {
            return fixed;
        }
        // `f64::clamp` panics when `min > max`, and nothing constrains
        // the two options against each other: the registry accepts
        // `alpha_red_factor` anywhere in (0, 1) while the limited-memory
        // default installs `alpha_red_factor_min = 0.05` regardless, so
        // a lone `alpha_red_factor 0.01` is enough to invert them. The
        // cap wins the tie, because "never slower than upstream" is the
        // safeguard that bounds the trial count and the floor is only
        // there to stop a collapse.
        let floor = (alpha * self.alpha_red_factor_min).min(fixed);
        alpha_q.clamp(floor, fixed)
    }

    /// Directional derivative of the barrier objective along the step
    /// `delta`: `d_phi = ∇_x φ · dx + ∇_s φ · ds`.
    fn compute_d_phi(&self, cq: &IpoptCqHandle, delta: &IteratesVector) -> Number {
        let cq_ref = cq.borrow();
        let g_x = cq_ref.curr_grad_barrier_obj_x();
        let g_s = cq_ref.curr_grad_barrier_obj_s();
        g_x.dot(&*delta.x) + g_s.dot(&*delta.s)
    }
}

/// Why the tail second-order correction (gh#1211) kept or discarded a
/// corrected point. See [`BacktrackingLineSearch::try_tail_soc`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TailSocVerdict {
    /// Replace the accepted trial by the corrected point.
    Keep,
    /// `theta` or `phi` at the corrected point is not finite.
    NonFinite,
    /// The corrected point does not lower `theta` strictly below the
    /// accepted trial's.
    NoThetaDecrease,
    /// The acceptor refuses the corrected point at the accepted trial's
    /// reference iterate and step size.
    NotAcceptable,
}

/// The `O(‖d‖³)` argument behind the tail correction holds for `x + d + p`
/// itself, so a correction the fraction-to-the-boundary rule would cut is
/// discarded rather than shortened.
/// gh#1373: where a backtracking sweep along a direction that is uphill for
/// the true objective can skip to.
///
/// At a noise floor the search direction comes from a gradient whose error
/// exceeds the gradient itself, so `phi'(0) < 0` as computed while `phi`
/// actually rises along the ray: `phi(alpha) - phi ~ s * alpha` with
/// `s > 0`. No trial passes Armijo until that rise falls inside the
/// round-off slack of `compare_le` (`10 eps |phi|`), which on the
/// reproducer took up to 33 halvings, each an objective evaluation (an ODE
/// solve in the report), to accept a step of about `1e-9` that moves
/// nothing.
///
/// Two consecutive rejected trials whose rises scale with their step
/// lengths (ratio within 25% of linear) establish the regime. The rise at a
/// shorter step is then predicted from the smaller of the two slopes, and
/// the sweep jumps to the longest step on its own geometric grid whose
/// predicted rise is at most twice `band`: the largest rise any acceptance
/// test could pass (the Armijo slack, or the noise-limited Wolfe band while
/// that test is live). Every trial is still judged by the acceptor, and the
/// trials skipped are ones both tests would reject under the linear model,
/// so the step accepted is the plain sweep's at a fraction of the
/// evaluations (measured on the reproducer: 906 -> 596 and 552 -> 416
/// objective calls on the two 1e-3 gradient-noise cases). A curved
/// `phi`, or one whose rise is noise, fails the linearity check and is left
/// to the plain sweep; a quadratic fit that tried to cover the curved case
/// too was measured and rejected, because noise in `phi` made it land in
/// the wrong place and cost up to 3.4x the evaluations it was meant to save.
/// With exact derivatives the regime does not arise: an accurate
/// `phi'(0) < 0` makes `phi` fall at short steps.
fn uphill_skip_alpha(
    prev: Option<(Number, Number)>,
    alpha: Number,
    rise: Number,
    d_phi: Number,
    band: Number,
    red: Number,
) -> Option<Number> {
    let (a0, r0) = prev?;
    if !(a0 > alpha && alpha > 0.0 && r0 > 0.0 && rise > 0.0 && band > 0.0) {
        return None;
    }
    if !(red > 0.0 && red < 1.0) {
        return None;
    }
    let q = (rise / r0) / (alpha / a0);
    if !(0.8..=1.25).contains(&q) {
        return None;
    }
    let slope = (rise / alpha).min(r0 / a0);
    // The computed `phi'(0)` must be mostly error: `phi'(0) = s + e'd` with
    // `s` the true slope, so an observed `s` an order below `|phi'(0)|` says
    // the claimed descent is the gradient error's. A rise steeper than that
    // is the ray's curvature or a barrier term on a long step (measured on
    // the L-BFGS leg of `cute_palmer8e`, slope 3x `|phi'(0)|`, where
    // skipping replaced a real decrease at `alpha = 2.9e-4` by soft
    // restoration and the solve failed).
    if !(slope <= 0.1 * d_phi.abs()) {
        return None;
    }
    let target = 2.0 * band / slope;
    if !(target.is_finite() && target < alpha) {
        return None;
    }
    // The longest grid point `alpha * red^k` at or below `target`.
    let k = ((target / alpha).ln() / red.ln()).ceil().max(1.0);
    let a = alpha * red.powf(k);
    (a.is_finite() && a > 0.0).then_some(a)
}

/// gh#1373: where a sweep inside a stall starts.
///
/// A backtracking sweep starts at the full step every iteration. At a noise
/// floor the step it accepts is short, about the same length each time, and
/// reaching it from `alpha = 1` costs a dozen or more objective evaluations
/// per iteration (measured: 13 to 18 on the reproducer once the iterate sits
/// at the minimum; one ODE solve each in the report). A trust-region
/// method keeps its radius between
/// iterations instead, which is much of why scipy's TRF needs 6 to 14
/// residual evaluations on the same fit.
///
/// Inside a stall (`stall_iters >= 4`: four iterations in a row with no 1%
/// new low in the error and no 1e-9 relative new low in the objective,
/// counted as the stall stop counts them but acceptable iterates included)
/// and after a sweep that took six or more trials,
/// the sweep starts at `2^3` times the last accepted step, on the sweep's
/// own grid, instead; a warm-started sweep keeps the next one warm. A clean
/// solve does not reach this: its objective or its error sets a new low at
/// nearly every step. A stall that is not a floor grows the start by 8 per
/// iteration, and the first iteration with progress lifts the warm start
/// altogether. The threshold is 4 because 2 was measured to reach gh#1016's
/// own case (a round-off-limited objective, exact gradient) near its
/// solution and slow it from 9 iterations to 16; at 4 it is unchanged.
fn warm_start_alpha(
    alpha_init: Number,
    last_accept: Option<(Number, i32, bool)>,
    stall_iters: usize,
    red: Number,
) -> Number {
    const MIN_TRIALS: i32 = 6;
    const STALL_ITERS: usize = 4;
    const HEADROOM: i32 = 3;
    let Some((a, n, warm)) = last_accept else {
        return alpha_init;
    };
    if stall_iters < STALL_ITERS || !(n >= MIN_TRIALS || warm) || !(red > 0.0 && red < 1.0) {
        return alpha_init;
    }
    let start = a / red.powi(HEADROOM);
    if !(start.is_finite() && start > 0.0) {
        return alpha_init;
    }
    // On the grid `alpha_init * red^k`, the longest point at or below `start`.
    let k = ((start / alpha_init).ln() / red.ln()).ceil().max(0.0);
    alpha_init * red.powf(k)
}

fn tail_soc_is_full_step(alpha_primal_soc: Number) -> bool {
    alpha_primal_soc >= 1.0
}

/// The keep/discard decision of [`BacktrackingLineSearch::try_tail_soc`] for
/// a corrected point already evaluated at `(theta_soc, phi_soc)`. The checks
/// run cheapest first; `acceptable` is consulted only if the others pass.
fn tail_soc_verdict(
    theta_trial: Number,
    theta_soc: Number,
    phi_soc: Number,
    acceptable: impl FnOnce(Number, Number) -> bool,
) -> TailSocVerdict {
    if !theta_soc.is_finite() || !phi_soc.is_finite() {
        TailSocVerdict::NonFinite
    } else if !(theta_soc < theta_trial) {
        TailSocVerdict::NoThetaDecrease
    } else if !acceptable(theta_soc, phi_soc) {
        TailSocVerdict::NotAcceptable
    } else {
        TailSocVerdict::Keep
    }
}

/// `out = curr + alpha * delta` for all eight components, returned as a
/// fresh `IteratesVector` with `Rc<dyn Vector>` slots. Mirrors
/// `IpoptData::SetTrialBoundMultipliersFromStep` + the primal step
/// path in upstream — both share the same scalar α here because
/// fraction-to-the-boundary truncation has already been folded into
/// `alpha_init` upstream.
fn scaled_step(
    curr: &IteratesVector,
    delta: &IteratesVector,
    alpha_primal: Number,
    alpha_y: Number,
    alpha_dual: Number,
) -> IteratesVector {
    let mut out = curr.make_new_zeroed();
    out.add_one_vector(1.0, curr, 0.0); // out = curr
    out.x.axpy(alpha_primal, &*delta.x);
    out.s.axpy(alpha_primal, &*delta.s);
    out.y_c.axpy(alpha_y, &*delta.y_c);
    out.y_d.axpy(alpha_y, &*delta.y_d);
    out.z_l.axpy(alpha_dual, &*delta.z_l);
    out.z_u.axpy(alpha_dual, &*delta.z_u);
    out.v_l.axpy(alpha_dual, &*delta.v_l);
    out.v_u.axpy(alpha_dual, &*delta.v_u);
    out.freeze()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// gh#1211 review: the discard half of `try_tail_soc`. Each rejection
    /// branch is reached on its own, and a later check is not consulted once
    /// an earlier one has discarded the point.
    /// gh#1373: `warm_start_alpha` on each branch. Cold unless the solve
    /// has stalled and the last sweep was long or itself warm; warm starts
    /// land on the sweep's grid, 8x above the last accepted step.
    #[test]
    fn warm_start_only_inside_a_stall_after_a_long_sweep() {
        let a = 1.0 / 1024.0;
        // Stalled, long last sweep: 8x the accepted step, on the grid.
        assert_eq!(warm_start_alpha(1.0, Some((a, 11, false)), 4, 0.5), 8.0 * a);
        // A warm-started sweep keeps the next warm even when short.
        assert_eq!(warm_start_alpha(1.0, Some((a, 2, true)), 4, 0.5), 8.0 * a);
        // Never above the step the direction allows.
        assert_eq!(warm_start_alpha(0.004, Some((a, 11, false)), 4, 0.5), 0.004);
        assert_eq!(warm_start_alpha(1.0, Some((0.5, 11, false)), 4, 0.5), 1.0);
        // Cold: not stalled long enough, a short cold sweep, nothing accepted.
        assert_eq!(warm_start_alpha(1.0, Some((a, 11, false)), 3, 0.5), 1.0);
        assert_eq!(warm_start_alpha(1.0, Some((a, 5, false)), 9, 0.5), 1.0);
        assert_eq!(warm_start_alpha(1.0, None, 9, 0.5), 1.0);
    }

    /// gh#1373: `uphill_skip_alpha` on each branch. A linear rise skips to
    /// the grid point where the predicted rise first fits in twice the band;
    /// a curved rise, a first rise and a rise already inside the band do not.
    #[test]
    fn uphill_skip_takes_a_linear_rise_and_nothing_else() {
        let s = 1e-6; // rise per unit step
        let band = 2e-15;
        // Linear: halving the step halves the rise.
        let a = uphill_skip_alpha(Some((1.0, s)), 0.5, 0.5 * s, -1e-4, band, 0.5).unwrap();
        assert!(
            s * a <= 2.0 * band,
            "predicted rise {} over the band",
            s * a
        );
        assert!(
            s * 2.0 * a > 2.0 * band,
            "skipped past the first grid point that fits"
        );
        // On the sweep's own grid: a power of two below 0.5.
        let k = (0.5 / a).log2();
        assert!(
            (k - k.round()).abs() < 1e-9,
            "alpha {a} is off the halving grid"
        );
        // Curved: the rise falls as alpha^2, so it is not the uphill regime.
        assert_eq!(
            uphill_skip_alpha(Some((1.0, s)), 0.5, 0.25 * s, -1e-4, band, 0.5),
            None
        );
        // No earlier rise in this sweep.
        assert_eq!(
            uphill_skip_alpha(None, 0.5, 0.5 * s, -1e-4, band, 0.5),
            None
        );
        // Already inside the band: the next plain trial is as far as a skip.
        assert_eq!(
            uphill_skip_alpha(Some((2e-9, 2e-15)), 1e-9, 1e-15, -1e-4, band, 0.5),
            None
        );
        // A rise as steep as the claimed descent is curvature, not error.
        assert_eq!(
            uphill_skip_alpha(Some((1.0, s)), 0.5, 0.5 * s, -5e-6, band, 0.5),
            None
        );
    }

    #[test]
    fn tail_soc_discards_a_correction_on_each_branch() {
        // A boundary-cut correction is never taken, however small the cut.
        assert!(tail_soc_is_full_step(1.0));
        assert!(!tail_soc_is_full_step(1.0 - 1e-12));
        assert!(!tail_soc_is_full_step(0.5));
        assert!(!tail_soc_is_full_step(Number::NAN));

        let theta_trial = 1e-2;
        let never_called = |_: Number, _: Number| -> bool {
            panic!("acceptor consulted after an earlier check discarded the point")
        };
        assert_eq!(
            tail_soc_verdict(theta_trial, Number::NAN, 1.0, never_called),
            TailSocVerdict::NonFinite
        );
        assert_eq!(
            tail_soc_verdict(theta_trial, 1e-3, Number::INFINITY, never_called),
            TailSocVerdict::NonFinite
        );
        // Strictly lower: an equal theta is not progress.
        assert_eq!(
            tail_soc_verdict(theta_trial, theta_trial, 1.0, never_called),
            TailSocVerdict::NoThetaDecrease
        );
        assert_eq!(
            tail_soc_verdict(theta_trial, 2e-2, 1.0, never_called),
            TailSocVerdict::NoThetaDecrease
        );
        // The acceptor sees the corrected point's own (theta, phi).
        let mut seen = None;
        assert_eq!(
            tail_soc_verdict(theta_trial, 1e-5, 0.5, |t, p| {
                seen = Some((t, p));
                false
            }),
            TailSocVerdict::NotAcceptable
        );
        assert_eq!(seen, Some((1e-5, 0.5)));
        assert_eq!(
            tail_soc_verdict(theta_trial, 1e-5, 0.5, |_, _| true),
            TailSocVerdict::Keep
        );
    }
    use crate::ipopt_cq::IpoptCalculatedQuantities;
    use crate::ipopt_data::IpoptData;
    use crate::ipopt_nlp::Nlp;
    use crate::iterates_vector::IteratesVector;
    use crate::line_search::filter_acceptor::FilterLsAcceptor;
    use pounce_common::types::Index;
    use pounce_linalg::dense_vector::{DenseVector, DenseVectorSpace};
    use pounce_linalg::expansion_matrix::{ExpansionMatrix, ExpansionMatrixSpace};
    use pounce_linalg::{Matrix, SymMatrix, Vector};
    use std::rc::Rc;

    fn dense(n: i32, vals: &[Number]) -> Rc<dyn Vector> {
        let mut v = DenseVectorSpace::new(n).make_new_dense();
        v.set(0.0);
        if !vals.is_empty() {
            v.values_mut().copy_from_slice(vals);
        }
        Rc::new(v)
    }

    fn dvec(vals: &[Number]) -> DenseVector {
        let mut v = DenseVectorSpace::new(vals.len() as Index).make_new_dense();
        v.set(0.0);
        if !vals.is_empty() {
            v.values_mut().copy_from_slice(vals);
        }
        v
    }

    /// Minimal NLP for the F4 watchdog test: one variable `x[0] >= 0`,
    /// no constraints. `f(x) = x[0]^2`. The only finite bound is the
    /// lower bound on `x[0]`, so the primal fraction-to-the-boundary cap
    /// is governed entirely by the `x[0]` slack.
    struct F4MockNlp {
        x_l: DenseVector,
        x_u: DenseVector,
        d_l: DenseVector,
        d_u: DenseVector,
        px_l: Rc<dyn Matrix>,
        px_u: Rc<dyn Matrix>,
        pd_l: Rc<dyn Matrix>,
        pd_u: Rc<dyn Matrix>,
    }

    impl F4MockNlp {
        fn new() -> Self {
            Self {
                x_l: dvec(&[0.0]),
                x_u: dvec(&[]),
                d_l: dvec(&[]),
                d_u: dvec(&[]),
                // P_L lifts the single lower-bounded var (col 0) into x[0].
                px_l: Rc::new(ExpansionMatrix::new(ExpansionMatrixSpace::new(
                    1,
                    1,
                    &[0],
                    0,
                ))),
                px_u: Rc::new(ExpansionMatrix::new(ExpansionMatrixSpace::new(
                    1,
                    0,
                    &[],
                    0,
                ))),
                pd_l: Rc::new(ExpansionMatrix::new(ExpansionMatrixSpace::new(
                    0,
                    0,
                    &[],
                    0,
                ))),
                pd_u: Rc::new(ExpansionMatrix::new(ExpansionMatrixSpace::new(
                    0,
                    0,
                    &[],
                    0,
                ))),
            }
        }
    }

    impl Nlp for F4MockNlp {
        fn n(&self) -> Index {
            1
        }
        fn m_eq(&self) -> Index {
            0
        }
        fn m_ineq(&self) -> Index {
            0
        }
        fn eval_f(&mut self, x: &dyn Vector) -> Number {
            let xx = x.as_any().downcast_ref::<DenseVector>().unwrap();
            xx.values()[0] * xx.values()[0]
        }
        fn eval_grad_f(&mut self, x: &dyn Vector, g: &mut dyn Vector) {
            let xx = x.as_any().downcast_ref::<DenseVector>().unwrap();
            let gg = g.as_any_mut().downcast_mut::<DenseVector>().unwrap();
            gg.values_mut()[0] = 2.0 * xx.values()[0];
        }
        fn eval_c(&mut self, _x: &dyn Vector, _c: &mut dyn Vector) {}
        fn eval_d(&mut self, _x: &dyn Vector, _d: &mut dyn Vector) {}
        fn eval_jac_c(&mut self, _x: &dyn Vector) -> Rc<dyn Matrix> {
            unimplemented!("no equality constraints in the F4 watchdog fixture")
        }
        fn eval_jac_d(&mut self, _x: &dyn Vector) -> Rc<dyn Matrix> {
            unimplemented!("no inequality constraints in the F4 watchdog fixture")
        }
        fn eval_h(
            &mut self,
            _x: &dyn Vector,
            _obj_factor: Number,
            _y_c: &dyn Vector,
            _y_d: &dyn Vector,
        ) -> Rc<dyn SymMatrix> {
            unimplemented!("Hessian not exercised by the line search")
        }
    }

    impl IpoptNlp for F4MockNlp {
        fn x_l(&self) -> &dyn Vector {
            &self.x_l
        }
        fn x_u(&self) -> &dyn Vector {
            &self.x_u
        }
        fn d_l(&self) -> &dyn Vector {
            &self.d_l
        }
        fn d_u(&self) -> &dyn Vector {
            &self.d_u
        }
        fn px_l(&self) -> Rc<dyn Matrix> {
            self.px_l.clone()
        }
        fn px_u(&self) -> Rc<dyn Matrix> {
            self.px_u.clone()
        }
        fn pd_l(&self) -> Rc<dyn Matrix> {
            self.pd_l.clone()
        }
        fn pd_u(&self) -> Rc<dyn Matrix> {
            self.pd_u.clone()
        }
    }

    /// Acceptor that accepts the first trial unconditionally and records
    /// the primal step it was offered — lets the test read back the
    /// alpha the StopWatchDog retry started from.
    struct RecordingAcceptor {
        first_alpha: Rc<RefCell<Option<Number>>>,
    }

    impl BacktrackingLsAcceptor for RecordingAcceptor {
        fn reset(&mut self) {}
        fn check_trial_point(
            &mut self,
            alpha_primal: Number,
            _theta: Number,
            _phi: Number,
            _d_phi: Number,
            _theta_trial: Number,
            _phi_trial: Number,
        ) -> AcceptDecision {
            let mut slot = self.first_alpha.borrow_mut();
            if slot.is_none() {
                *slot = Some(alpha_primal);
            }
            AcceptDecision::Accept
        }
    }

    fn empty() -> Rc<dyn Vector> {
        dense(0, &[])
    }

    /// F4 (L7 reopen): on the StopWatchDog revert, the alpha-loop retry
    /// must restart from the fraction-to-the-boundary cap of the
    /// *snapshot* direction at the *reverted* iterate — NOT the failed
    /// direction's cap. Pre-fix `handle_watchdog_failure` reused
    /// `alpha_init` (the failed direction's cap); this test pins the
    /// retry's first trial alpha to the recomputed snapshot cap.
    #[test]
    fn stop_watchdog_retry_recomputes_ftb_cap_from_snapshot_direction() {
        let nlp: Rc<RefCell<dyn IpoptNlp>> = Rc::new(RefCell::new(F4MockNlp::new()));
        let data: IpoptDataHandle = Rc::new(RefCell::new(IpoptData::new()));

        // Snapshot iterate: x = 2 (so the x[0] slack is 2), z_L = 0.5.
        let snap = IteratesVector::new(
            dense(1, &[2.0]),
            empty(),
            empty(),
            empty(),
            dense(1, &[0.5]),
            empty(),
            empty(),
            empty(),
        );
        {
            let mut d = data.borrow_mut();
            d.curr_mu = 0.1;
            d.curr_tau = 1.0;
            d.set_curr(snap.clone());
        }
        let cq: IpoptCqHandle = Rc::new(RefCell::new(IpoptCalculatedQuantities::new(
            data.clone(),
            nlp,
        )));

        // Snapshot search direction: Δx = -4. At x = 2 with τ = 1 the
        // fraction-to-the-boundary cap is τ·s/|Δx| = 1·2/4 = 0.5.
        let snap_delta = IteratesVector::new(
            dense(1, &[-4.0]),
            empty(),
            empty(),
            empty(),
            dense(1, &[0.0]),
            empty(),
            empty(),
            empty(),
        );

        let recorded = Rc::new(RefCell::new(None));
        let mut bls = BacktrackingLineSearch::new(Box::new(RecordingAcceptor {
            first_alpha: recorded.clone(),
        }));

        // Arm the watchdog at the snapshot and put it one trial over the
        // cap, so the next failure triggers StopWatchDog (revert + retry).
        bls.in_watchdog = true;
        bls.watchdog_iterate = Some(snap.clone());
        bls.watchdog_delta = Some(snap_delta);
        bls.watchdog_trial_iter = bls.watchdog_trial_iter_max;

        let outcome = bls.handle_watchdog_failure(
            &data, &cq, /*alpha_dual*/ 1.0, None, /*n_steps*/ 0, /*last_alpha*/ 1.0,
            /*evaluation_error*/ false,
        );
        assert_eq!(outcome, Outcome::Accepted);

        // skip_first halves the recomputed cap: 0.5 × alpha_red_factor
        // (0.5) = 0.25. The failed direction's cap would differ.
        let a = recorded
            .borrow()
            .expect("acceptor must have seen at least one trial");
        assert!(
            (a - 0.25).abs() < 1e-12,
            "retry first alpha = {a}, expected 0.25 (snapshot FTB cap 0.5 × red 0.5)"
        );
    }

    /// pounce#242: an already-crossed shared [`Deadline`] on `data` makes
    /// the alpha loop bail on its very first trial with `Outcome::Deadline`
    /// — before staging or evaluating any trial point — so the main loop
    /// can stop the solve at per-trial granularity while `data.curr`
    /// (untouched) remains the best iterate.
    #[test]
    fn deadline_short_circuits_the_alpha_loop() {
        let nlp: Rc<RefCell<dyn IpoptNlp>> = Rc::new(RefCell::new(F4MockNlp::new()));
        let data: IpoptDataHandle = Rc::new(RefCell::new(IpoptData::new()));
        let curr = IteratesVector::new(
            dense(1, &[2.0]),
            empty(),
            empty(),
            empty(),
            dense(1, &[0.5]),
            empty(),
            empty(),
            empty(),
        );
        {
            let mut d = data.borrow_mut();
            d.curr_mu = 0.1;
            d.curr_tau = 1.0;
            d.set_curr(curr.clone());
            // Zero wall budget — already crossed by the time the loop runs.
            d.deadline = Some(pounce_common::timing::Deadline::new(0.0, 1e6));
        }
        let cq: IpoptCqHandle = Rc::new(RefCell::new(IpoptCalculatedQuantities::new(
            data.clone(),
            nlp.clone(),
        )));
        let delta = IteratesVector::new(
            dense(1, &[-1.0]),
            empty(),
            empty(),
            empty(),
            dense(1, &[0.0]),
            empty(),
            empty(),
            empty(),
        );
        let mut bls = BacktrackingLineSearch::new(Box::new(FilterLsAcceptor::new()));
        let outcome = bls.find_acceptable_trial_point(
            &data,
            &cq,
            &delta,
            /*alpha_init*/ 1.0,
            /*alpha_dual*/ 1.0,
            Some(&nlp),
            None,
        );
        assert_eq!(outcome, Outcome::Deadline);
        // No trial was staged/promoted — curr is still the best iterate.
        assert!(data.borrow().trial.is_none());
    }

    // ------------------------------- gh#1442: expect_infeasible_problem

    /// Rejects the next `rejects` trials, then accepts. Counts the trials.
    struct ScriptedAcceptor {
        rejects: Rc<std::cell::Cell<i32>>,
        trials: Rc<std::cell::Cell<i32>>,
    }

    impl BacktrackingLsAcceptor for ScriptedAcceptor {
        fn reset(&mut self) {}
        fn check_trial_point(
            &mut self,
            _alpha_primal: Number,
            _theta: Number,
            _phi: Number,
            _d_phi: Number,
            _theta_trial: Number,
            _phi_trial: Number,
        ) -> AcceptDecision {
            self.trials.set(self.trials.get() + 1);
            if self.rejects.get() > 0 {
                self.rejects.set(self.rejects.get() - 1);
                AcceptDecision::Reject
            } else {
                AcceptDecision::Accept
            }
        }
    }

    /// A line search driven by `ScriptedAcceptor` from one fixed iterate.
    /// The mock has no constraint rows, so its violation is 0 throughout;
    /// `ctol` is what decides whether that counts as feasible.
    struct ScriptedSearch {
        bls: BacktrackingLineSearch,
        data: IpoptDataHandle,
        cq: IpoptCqHandle,
        delta: IteratesVector,
        rejects: Rc<std::cell::Cell<i32>>,
        trials: Rc<std::cell::Cell<i32>>,
    }

    impl ScriptedSearch {
        fn new(expect_infeasible: bool, ctol: Number) -> Self {
            let nlp: Rc<RefCell<dyn IpoptNlp>> = Rc::new(RefCell::new(F4MockNlp::new()));
            let data: IpoptDataHandle = Rc::new(RefCell::new(IpoptData::new()));
            let iv = |x: Number, z: Number| {
                IteratesVector::new(
                    dense(1, &[x]),
                    empty(),
                    empty(),
                    empty(),
                    dense(1, &[z]),
                    empty(),
                    empty(),
                    empty(),
                )
            };
            {
                let mut d = data.borrow_mut();
                d.curr_mu = 0.1;
                d.curr_tau = 1.0;
                d.set_curr(iv(2.0, 0.5));
            }
            let cq: IpoptCqHandle = Rc::new(RefCell::new(IpoptCalculatedQuantities::new(
                data.clone(),
                nlp,
            )));
            let rejects = Rc::new(std::cell::Cell::new(0));
            let trials = Rc::new(std::cell::Cell::new(0));
            let mut bls = BacktrackingLineSearch::new(Box::new(ScriptedAcceptor {
                rejects: rejects.clone(),
                trials: trials.clone(),
            }));
            bls.expect_infeasible_problem = expect_infeasible;
            bls.expect_infeasible_problem_ctol = ctol;
            // gh#945's retry is for an iterate feasible to round-off, which
            // these stand in for the opposite of; the mock cannot rate one.
            bls.filter_theta_roundoff_retry = false;
            Self {
                bls,
                data,
                cq,
                delta: iv(-1.0, 0.0),
                rejects,
                trials,
            }
        }

        /// One line search whose first `rejects` trials are refused.
        /// Returns the outcome and how many trials it judged.
        fn search(&mut self, rejects: i32) -> (Outcome, i32) {
            self.rejects.set(rejects);
            self.trials.set(0);
            let outcome = self.bls.find_acceptable_trial_point(
                &self.data,
                &self.cq,
                &self.delta,
                1.0,
                1.0,
                None,
                None,
            );
            (outcome, self.trials.get())
        }
    }

    /// Never satisfied by the mock's zero violation, i.e. an iterate that
    /// stays infeasible.
    const STAYS_INFEASIBLE: Number = -1.0;

    #[test]
    fn five_shortened_steps_send_the_next_rejection_to_restoration() {
        let mut s = ScriptedSearch::new(true, STAYS_INFEASIBLE);
        for _ in 0..5 {
            assert_eq!(s.search(1), (Outcome::Accepted, 2));
        }
        // One trial, no backtracking, and no soft-restoration step after it.
        assert_eq!(s.search(1), (Outcome::Failed, 1));
        assert!(s.data.borrow().trial.is_none());
        assert_eq!(s.data.borrow().info_alpha_primal_char, 'R');
    }

    /// The same sequence with the option off backtracks as ever.
    #[test]
    fn shortened_steps_do_nothing_with_the_option_off() {
        let mut s = ScriptedSearch::new(false, STAYS_INFEASIBLE);
        for _ in 0..8 {
            assert_eq!(s.search(1), (Outcome::Accepted, 2));
        }
        assert_eq!(s.bls.successive_shortened_steps, 0);
    }

    /// The trigger needs a rejection: a full step after five shortened ones
    /// is taken, and it starts the count again.
    #[test]
    fn a_full_step_restarts_the_shortened_step_count() {
        let mut s = ScriptedSearch::new(true, STAYS_INFEASIBLE);
        for _ in 0..5 {
            assert_eq!(s.search(1), (Outcome::Accepted, 2));
        }
        assert_eq!(s.search(0), (Outcome::Accepted, 1));
        for _ in 0..5 {
            assert_eq!(s.search(1), (Outcome::Accepted, 2));
        }
        assert_eq!(s.search(1), (Outcome::Failed, 1));
    }

    /// An accepted step from an iterate at or below `ctol` switches the
    /// heuristics off for good, whatever the steps after it do.
    #[test]
    fn reaching_ctol_switches_expect_infeasible_problem_off() {
        let mut s = ScriptedSearch::new(true, 1e-3);
        for _ in 0..8 {
            assert_eq!(s.search(1), (Outcome::Accepted, 2));
        }
        assert!(!s.bls.expect_infeasible_problem);
    }

    /// The watchdog would swallow the shortened steps the trigger counts, so
    /// it does not start while the option is on.
    #[test]
    fn expect_infeasible_problem_keeps_the_watchdog_off() {
        for on in [false, true] {
            let mut s = ScriptedSearch::new(on, STAYS_INFEASIBLE);
            s.bls.watchdog_shortened_iter_trigger = 1;
            s.search(1);
            s.search(1);
            assert_eq!(s.bls.in_watchdog(), !on, "expect_infeasible_problem = {on}");
        }
    }

    #[test]
    fn restoration_clears_the_successive_shortened_step_count() {
        let mut s = ScriptedSearch::new(true, STAYS_INFEASIBLE);
        for _ in 0..5 {
            s.search(1);
        }
        s.bls.reset_after_restoration();
        assert_eq!(s.search(1), (Outcome::Accepted, 2));
    }

    /// `ytol`: strictly above it, in either multiplier block, and only with
    /// the option on.
    #[test]
    fn multipliers_above_ytol_call_for_restoration() {
        let cases = [
            (true, 2e8, 0.0, true),
            (true, 0.0, -2e8, true),
            (true, 1e8, 1e8, false),
            (false, 2e8, 2e8, false),
        ];
        for (on, y_c, y_d, want) in cases {
            let s = ScriptedSearch::new(on, STAYS_INFEASIBLE);
            s.data.borrow_mut().set_curr(IteratesVector::new(
                dense(1, &[2.0]),
                empty(),
                dense(1, &[y_c]),
                dense(1, &[y_d]),
                empty(),
                empty(),
                empty(),
                empty(),
            ));
            assert_eq!(
                s.bls.multipliers_call_for_restoration(&s.data),
                want,
                "on = {on}, y_c = {y_c}, y_d = {y_d}"
            );
        }
    }

    fn iv_from(x: &[Number], s: &[Number]) -> IteratesVector {
        IteratesVector::new(
            dense(x.len() as i32, x),
            dense(s.len() as i32, s),
            dense(0, &[]),
            dense(0, &[]),
            dense(0, &[]),
            dense(0, &[]),
            dense(0, &[]),
            dense(0, &[]),
        )
    }

    #[test]
    fn driver_constructs_with_defaults() {
        let bls = BacktrackingLineSearch::new(Box::new(FilterLsAcceptor::new()));
        assert_eq!(bls.alpha_red_factor, 0.5);
        assert_eq!(bls.alpha_red_factor_min, 0.05);
        assert_eq!(bls.max_soc, 4);
    }

    #[test]
    fn scaled_step_writes_curr_plus_alpha_delta() {
        // curr.x = (0,0), delta.x = (1,1) → at alpha=0.5, trial.x = (0.5, 0.5).
        let curr = iv_from(&[0.0, 0.0], &[0.0]);
        let delta = iv_from(&[1.0, 1.0], &[2.0]);
        let trial = scaled_step(&curr, &delta, 0.5, 0.5, 0.5);
        let xv = trial
            .x
            .as_any()
            .downcast_ref::<pounce_linalg::dense_vector::DenseVector>()
            .unwrap()
            .values()
            .to_vec();
        assert_eq!(xv, vec![0.5, 0.5]);
        let sv = trial
            .s
            .as_any()
            .downcast_ref::<pounce_linalg::dense_vector::DenseVector>()
            .unwrap()
            .values()
            .to_vec();
        assert_eq!(sv, vec![1.0]); // 0.0 + 0.5 * 2.0
    }

    #[test]
    fn outcome_variants_are_distinct() {
        assert_ne!(Outcome::Accepted, Outcome::Failed);
        assert_ne!(Outcome::Accepted, Outcome::TinyStep);
        assert_ne!(Outcome::Failed, Outcome::TinyStep);
    }

    #[test]
    fn watchdog_state_starts_inactive() {
        // Mirror upstream `IpBacktrackingLineSearch::InitializeImpl`
        // (`IpBacktrackingLineSearch.cpp:240-249`): the watchdog is
        // inactive at construction and `last_mu_` is initialised to
        // a sentinel `-1` so the first iteration's mu always
        // triggers the reset branch (which is harmless when the
        // watchdog was never armed).
        let bls = BacktrackingLineSearch::new(Box::new(FilterLsAcceptor::new()));
        assert!(!bls.in_watchdog());
        assert_eq!(bls.watchdog_shortened_iter(), 0);
        assert!(bls.last_mu < 0.0);
        assert_eq!(bls.watchdog_shortened_iter_trigger, 10);
        assert_eq!(bls.watchdog_trial_iter_max, 3);
    }

    #[test]
    fn restoration_resets_the_shortened_iter_counter() {
        // Port check for `IpBacktrackingLineSearch.cpp:624-631`. The
        // shortened-iter counter is a *consecutive* count, so a
        // restoration episode has to zero it — otherwise runs of
        // shortened steps on either side of one restoration add up and
        // arm the watchdog where upstream would not.
        //
        // The numbers here are steenbrf's (gh #524): five shortened
        // steps, restoration, five more. Without the reset that is 10 —
        // exactly `watchdog_shortened_iter_trigger` — and the watchdog
        // arms, burns its three trial iterations, reverts, and the line
        // search collapses to alpha ~1e-08. With it the counter tops
        // out at 5 and the solve converges.
        let mut bls = BacktrackingLineSearch::new(Box::new(FilterLsAcceptor::new()));
        bls.watchdog_shortened_iter = 5;
        bls.in_soft_resto_phase = true;
        bls.soft_resto_counter = 4;

        bls.reset_after_restoration();

        assert_eq!(bls.watchdog_shortened_iter, 0);
        assert!(!bls.in_soft_resto_phase);
        assert_eq!(bls.soft_resto_counter, 0);

        // Five more shortened steps after the restoration stay clear of
        // the trigger, which is the whole point.
        bls.watchdog_shortened_iter += 5;
        assert!(bls.watchdog_shortened_iter < bls.watchdog_shortened_iter_trigger);
    }

    #[test]
    fn alpha_result_failed_carries_n_steps_and_last_alpha() {
        // Sanity check on the internal AlphaResult enum: the watchdog
        // wrapper relies on `Failed { n_steps, last_alpha }` to stamp
        // the info-* fields when handing off to restoration.
        let r = AlphaResult::Failed {
            n_steps: 7,
            last_alpha: 1e-6,
            evaluation_error: false,
        };
        match r {
            AlphaResult::Failed {
                n_steps,
                last_alpha,
                evaluation_error,
            } => {
                assert_eq!(n_steps, 7);
                assert!((last_alpha - 1e-6).abs() < 1e-20);
                assert!(!evaluation_error);
            }
            _ => unreachable!(),
        }
    }

    // ---------------------------------------------------- gh#818: next_alpha

    fn ls_for_next_alpha(red: Number, red_min: Number) -> BacktrackingLineSearch {
        let mut bls = BacktrackingLineSearch::new(Box::new(FilterLsAcceptor::default()));
        bls.alpha_red_factor = red;
        bls.alpha_red_factor_min = red_min;
        bls
    }

    /// gh#1217: outside the switching region the filter acceptor's
    /// `alpha_min` is upstream's floor and is not raised to the driver's
    /// `1e-12`.
    #[test]
    fn acceptor_alpha_min_below_the_driver_floor_is_kept_outside_the_switching_region() {
        assert_eq!(effective_alpha_min(5e-24, 1e-12, false), 5e-24);
        assert_eq!(effective_alpha_min(1e-3, 1e-12, false), 1e-3);
    }

    /// gh#1226: inside it the driver floor stays under the acceptor's, and
    /// an acceptor floor above it is unaffected.
    #[test]
    fn the_switching_region_keeps_the_driver_floor() {
        assert_eq!(effective_alpha_min(5e-24, 1e-12, true), 1e-12);
        assert_eq!(effective_alpha_min(1e-3, 1e-12, true), 1e-3);
    }

    /// The filter acceptor's own answers on both sides of `θ_min`
    /// (`1e-4` once initialised from a reference `θ ≤ 1`), pinned against
    /// the two iterates the floor was set by.
    ///
    /// * gh#1226: nearly feasible (`θ = 1e-15`) with a long step — the
    ///   acceptor's value is far below `1e-12` only because `θ` is small;
    ///   the floor is the driver's.
    /// * gh#1217's iteration 20: `θ = 4.0e3` with `−∇φᵀd` huge — the
    ///   acceptor's value is far below `1e-12` because the step is long;
    ///   it is kept. (`θ_min` there is the solve's, initialised below `θ`.)
    #[test]
    fn the_filter_acceptor_floor_on_each_side_of_theta_min() {
        let mut acc = FilterLsAcceptor::new();
        let near_feasible = acc.calc_alpha_min(-1e11, 1e-15);
        assert!(acc.in_switching_region(1e-15));
        assert!(near_feasible < 1e-30, "got {near_feasible}");
        assert_eq!(
            effective_alpha_min(near_feasible, 1e-12, acc.in_switching_region(1e-15)),
            1e-12
        );

        let long_step = acc.calc_alpha_min(-1e20, 4.0e3);
        assert!(!acc.in_switching_region(4.0e3));
        assert!(long_step < 1e-20, "got {long_step}");
        assert_eq!(
            effective_alpha_min(long_step, 1e-12, acc.in_switching_region(4.0e3)),
            long_step
        );
    }

    /// The common path into the driver floor (gh#1217 review): at an
    /// exactly feasible iterate with descent the filter's own `alpha_min`
    /// is `alpha_min_frac · min(γ_θ, γ_φ·0/(−∇φᵀd), δ·0^{s_θ}/…) = 0`.
    #[test]
    fn an_exactly_feasible_iterate_keeps_the_driver_floor() {
        let mut acc = FilterLsAcceptor::new();
        let at_zero = acc.calc_alpha_min(-1.0, 0.0);
        assert_eq!(at_zero, 0.0);
        assert_eq!(effective_alpha_min(at_zero, 1e-12, false), 1e-12);
        assert_eq!(effective_alpha_min(at_zero, 1e-12, true), 1e-12);
    }

    /// The other branch: an acceptor with no floor (the trait default `0`,
    /// or a non-finite value) gets the driver's, on either side.
    #[test]
    fn acceptor_without_a_floor_gets_the_driver_floor() {
        for region in [false, true] {
            assert_eq!(effective_alpha_min(0.0, 1e-12, region), 1e-12);
            assert_eq!(effective_alpha_min(Number::NAN, 1e-12, region), 1e-12);
            assert_eq!(effective_alpha_min(Number::INFINITY, 1e-12, region), 1e-12);
        }
    }

    /// The default acceptor reports no switching region.
    #[test]
    fn the_default_acceptor_has_no_switching_region() {
        let plain = RecordingAcceptor {
            first_alpha: Rc::new(RefCell::new(None)),
        };
        assert!(!plain.in_switching_region(0.0));
    }

    /// gh#1217's sweep: 75 halvings from `α ≈ 1` to `5.2e-23` must fit in
    /// the budget the configured 50 would have cut short.
    #[test]
    fn trial_budget_reaches_a_small_alpha_min() {
        let n = trials_to_reach(1.0, 5e-24, 0.5, 50);
        assert!(n >= 78, "budget {n}");
        // Halving `n - 1` times from 1 does cross the floor.
        assert!(0.5_f64.powi(n - 1) < 5e-24);
        // A floor reachable within the configured cap keeps the cap.
        assert_eq!(trials_to_reach(1.0, 1e-12, 0.5, 50), 50);
    }

    /// Degenerate inputs fall back to the configured cap rather than to
    /// an unbounded or negative budget.
    #[test]
    fn trial_budget_falls_back_to_the_configured_cap() {
        assert_eq!(trials_to_reach(1.0, 0.0, 0.5, 50), 50);
        assert_eq!(trials_to_reach(0.0, 1e-12, 0.5, 50), 50);
        assert_eq!(trials_to_reach(1.0, 1e-12, 1.0, 50), 50);
        assert_eq!(trials_to_reach(1.0, Number::NAN, 0.5, 50), 50);
        assert_eq!(trials_to_reach(1.0, 5e-324, 0.5, 50), 1075);
    }

    /// The interpolated step is what the model says, when the model is
    /// inside the safeguards. `φ(α) = 1 − α + 50α²` has `φ(0) = 1`,
    /// `φ'(0) = −1` and minimizer `1/100`; at the rejected `α = 1`,
    /// `φ(1) = 50`, so the fit is exact and `next_alpha` must return
    /// `0.01` — a 100× reduction the fixed factor would have needed
    /// seven halvings to reach.
    #[test]
    fn next_alpha_jumps_to_the_interpolated_minimizer() {
        let bls = ls_for_next_alpha(0.5, 1e-4);
        let a = bls.next_alpha(1.0, 1.0, -1.0, 50.0);
        assert!((a - 0.01).abs() < 1e-12, "got {a}");
    }

    /// Never slower than upstream: the result is capped at
    /// `alpha_red_factor · alpha`, so a `φ` whose minimizer sits above
    /// the fixed step still contracts at the fixed rate. Without this
    /// cap the `alpha < alpha_min_eff` bail could be pushed arbitrarily
    /// far out, turning a bounded backtracking sweep into
    /// `max_trials` evaluations.
    #[test]
    fn next_alpha_is_never_slower_than_the_fixed_factor() {
        let bls = ls_for_next_alpha(0.5, 1e-4);
        // φ(1) barely above the tangent line ⇒ interpolated minimizer
        // near 1, far above 0.5.
        let a = bls.next_alpha(1.0, 1.0, -1.0, 0.001);
        assert_eq!(a, 0.5, "must clamp up to alpha_red_factor * alpha");
    }

    /// Never a collapse: floored at `alpha_red_factor_min · alpha`, so
    /// one badly-shaped `φ` cannot drop α to noise in a single trial and
    /// step over an acceptable interval.
    #[test]
    fn next_alpha_is_floored_by_alpha_red_factor_min() {
        let bls = ls_for_next_alpha(0.5, 0.05);
        // Minimizer at 1e-6; the floor holds it at 0.05.
        let a = bls.next_alpha(1.0, 1.0, -1.0, 5e5);
        assert!((a - 0.05).abs() < 1e-15, "got {a}");
    }

    /// `alpha_red_factor_min == alpha_red_factor` collapses the clamp,
    /// which is the documented way to restore upstream's fixed
    /// geometric sequence — and the default the builder installs on the
    /// exact-Hessian path.
    #[test]
    fn next_alpha_degenerates_to_the_fixed_factor_when_the_clamp_is_closed() {
        let bls = ls_for_next_alpha(0.5, 0.5);
        for phi_trial in [0.001, 2.0, 50.0, 5e5] {
            assert_eq!(bls.next_alpha(1.0, 1.0, -1.0, phi_trial), 0.5);
        }
    }

    /// The two safeguards can be set in either order, and an inverted
    /// pair must not take the process down. `f64::clamp` panics on
    /// `min > max`, and the pair inverts on one legal option: the
    /// limited-memory default installs `alpha_red_factor_min = 0.05`
    /// while the registry accepts `alpha_red_factor` anywhere in
    /// (0, 1), so `alpha_red_factor 0.01` alone used to abort the solve
    /// mid-iteration (measured on `deb7` at iteration 16). The cap wins
    /// the tie, which also collapses the clamp — an inverted pair gets
    /// upstream's fixed sequence, the same thing a closed clamp gives.
    #[test]
    fn next_alpha_survives_an_inverted_safeguard_pair() {
        // Floor above the cap, both legal on their own.
        let bls = ls_for_next_alpha(0.01, 0.05);
        for phi_trial in [0.001, 2.0, 50.0, 5e5] {
            let a = bls.next_alpha(1.0, 1.0, -1.0, phi_trial);
            assert_eq!(a, 0.01, "inverted pair must fall back to the cap");
        }
        // And the same the other way about, where the clamp is ordinary.
        let bls = ls_for_next_alpha(0.5, 0.05);
        assert!((bls.next_alpha(1.0, 1.0, -1.0, 5e5) - 0.05).abs() < 1e-15);
    }

    /// Every case in which the quadratic fit is not defined falls back
    /// to the fixed factor rather than producing a NaN, a negative step,
    /// or an increase. A NaN α here would be silent: the
    /// `alpha < alpha_min_eff` comparison is false for NaN, so the loop
    /// would keep staging trial points at a NaN step until `max_trials`.
    #[test]
    fn next_alpha_falls_back_on_every_undefined_fit() {
        let bls = ls_for_next_alpha(0.5, 0.05);
        // Non-descent direction: no positive minimizer.
        assert_eq!(bls.next_alpha(1.0, 1.0, 0.0, 2.0), 0.5);
        assert_eq!(bls.next_alpha(1.0, 1.0, 1.0, 2.0), 0.5);
        assert_eq!(bls.next_alpha(1.0, 1.0, Number::NAN, 2.0), 0.5);
        // Non-finite / non-finite-from φ.
        assert_eq!(bls.next_alpha(1.0, 1.0, -1.0, Number::INFINITY), 0.5);
        assert_eq!(bls.next_alpha(1.0, 1.0, -1.0, Number::NAN), 0.5);
        assert_eq!(bls.next_alpha(1.0, Number::NAN, -1.0, 2.0), 0.5);
        // φ(α) at or below the tangent line ⇒ denominator ≤ 0, the fit
        // is concave and its stationary point is a maximum. (The
        // acceptor rejected this α for a filter reason, not an Armijo
        // one, so it is reachable.)
        assert_eq!(bls.next_alpha(1.0, 1.0, -1.0, 0.0), 0.5);
        assert_eq!(bls.next_alpha(1.0, 1.0, -1.0, -5.0), 0.5);
    }
}
