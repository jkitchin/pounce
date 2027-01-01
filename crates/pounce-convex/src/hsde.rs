//! Homogeneous self-dual embedding (HSDE) driver for the convex IPM.
//!
//! This is the foundation for Clarabel cone parity (see
//! `dev-notes/hsde.md` and `dev-notes/clarabel-parity.md`). It reformulates
//! the interior-point iteration as a *single self-dual system* in the
//! embedded variables `(x, y, z, s, τ, κ)`, so that
//!
//! - a self-starting iterate handles primal- and dual-infeasible problems
//!   uniformly (no infeasible start), and
//! - infeasibility/unboundedness falls out of the embedding (`τ → 0`,
//!   `κ > 0`) rather than from a bolt-on certificate watch.
//!
//! **The per-cone math and the KKT factorization are reused verbatim.** The
//! embedding borders the existing symmetric `(x, y, z)` block `M`
//! (assembled by [`crate::ipm::KktStructure`], with each cone's NT scaling
//! `W²` from [`Cone::kkt_block`]) by the scalar `τ`, and solves it with
//! **two** back-solves through the *same* factorization plus a scalar Schur
//! complement (the SCS/ECOS scheme): `M p = (−c, b, h)` (the constant
//! direction) and `M q = residual`, combined with `Δτ` from the τ/κ row.
//!
//! ## Scope (Phases H2–H3)
//!
//! This driver implements the embedding over a product of nonnegative-orthant
//! and second-order cones — it solves LPs, QPs, and SOCPs (the full current
//! problem class). The **quadratic objective** (`P ⪰ 0`) is handled via
//! Clarabel's QP embedding: the τ-row gains the `xᵀPx/τ` coupling, so its
//! gradient becomes `g̃ = (c + (2/τ)Px, b, h)` and its scalar Schur
//! complement a `−xᵀPx/τ²` term. Crucially, `P` already sits in `M`'s
//! `(x, x)` block and in the dual residual `ρ_x`, so the two M-solves, the
//! cone elimination, and the step are *identical* to the linear case — only
//! the τ-row scalar is new (and reduces to the linear case at `P = 0`).
//!
//! The switch-over to make HSDE the default (Phase H4) still follows; for
//! now `solve_qp_ipm`/`solve_socp_ipm` remain the production path and this
//! module is validated to reproduce their optima and certificates.

use crate::cones::{CompositeCone, Cone};
use crate::correctors;
use crate::debug::{ConvexDebugState, fire};
use crate::ipm::{
    KktStructure, QpOptions, build_rhs, detect_infeasibility_cone, dot, inf_norm, seed_kkt,
    split_step,
};
use crate::kkt_reduce::{KktFactor, Reduced};
use crate::qp::{QpIterate, QpProblem, QpSolution, QpStatus};
use pounce_common::debug::{Checkpoint, DebugAction, DebugHook};
use pounce_common::types::Index;
use pounce_linsol::{FactorizationError, SparseSymLinearSolverInterface};

/// Strictly-positive floor for the adaptive static regularization δ (see the
/// `update_blocks` call in [`solve_conic_hsde`]). δ must stay above this so the
/// reduced KKT remains quasi-definite for a stable LDLᵀ inertia; the adaptive
/// rule only ever shrinks δ *toward* this floor on large-dual problems, never
/// below it. Sits ~4 orders under the configured default (`QpOptions::reg`,
/// 1e-10) — enough room for the LISWET cluster (‖ŷ‖ ~ 1e4 ⇒ δ ~ 1e-12) without
/// reaching machine-noise territory.
const REG_MIN: f64 = 1e-14;

/// Maximum iterative-refinement passes per KKT back-solve, and the relative
/// residual at which refinement stops. Each HSDE step solves the same factored
/// KKT three times (constant direction, predictor, corrector); near a
/// degenerate optimum that KKT is ill-conditioned and a single LDLᵀ back-solve
/// loses several digits, biasing the Newton direction and collapsing the
/// fraction-to-boundary step (the NETLIB GEN stall). Refining each solve
/// against the assembled matrix recovers those digits — Clarabel, QDLDL, and
/// SCS all refine every solve by default. Passes are few (refinement converges
/// in 1–2 steps when it helps) and a well-conditioned solve exits after a
/// single residual check, so the overhead on easy problems is one matvec.
const IR_MAX_PASSES: usize = 5;
const IR_RELTOL: f64 = 1e-12;

/// Proximal-term stall guard (gh#989 item 7). A static `qp_reg` above
/// [`PROX_STALL_ABOVE`] is not a roundoff guard but a Tikhonov perturbation of
/// the `(x, x)` and equality blocks, and it is the same absolute number on
/// every column. On a column whose curvature is far below it (the MPC control
/// in J/min: reduced curvature ~1e-10 against `qp_reg = 1e-4`) the Newton step
/// is damped by `curv / (curv + δ)` and the iteration crawls -- 199 iterations
/// to a cost of 541 against 149.48 for the same model in K. No static
/// per-column scale can see that (the nullspace curvature is a property of the
/// reduced Hessian, not of any diagonal), so the guard watches progress
/// instead: after [`PROX_STALL_ITERS`] iterations without the merit
/// `max(residuals, mu)` improving by [`PROX_STALL_GAIN`], the proximal weight
/// is cut by [`PROX_DECAY`] (floored at [`PROX_REF_REG`]) and a warning is
/// logged. A solve that converges at the requested `qp_reg` never fires it, and
/// the default `qp_reg = 1e-10` is below the threshold.
const PROX_STALL_ABOVE: f64 = 1e-8;
const PROX_STALL_ITERS: usize = 6;
const PROX_STALL_GAIN: f64 = 0.9;
const PROX_DECAY: f64 = 1e-2;
const PROX_REF_REG: f64 = 1e-10;

/// Dynamic-regularization schedule (Ipopt-style inertia/regularization
/// correction; Clarabel's dynamic KKT regularization). When the factorization
/// is singular, or the constant-direction solve cannot be refined below
/// [`DYN_REG_RES_TOL`] (the KKT is numerically singular on the degenerate
/// face), raise the `(z,z)` regularization δ by [`DYN_REG_FACTOR`] — up to
/// [`DYN_REG_MAX`] — and refactor. δ is reset to its small per-iteration base
/// every iteration, so a single hard iterate never inflates δ for the rest of
/// the solve; well-conditioned iterations keep the tight static δ and never
/// enter the bump loop. The bump count is shared with the δ_c inertia
/// escalation below and bounded by [`INERTIA_MAX_TRIES`].
const DYN_REG_FACTOR: f64 = 10.0;
const DYN_REG_MAX: f64 = 1e-7;
const DYN_REG_RES_TOL: f64 = 1e-8;

/// Inertia-based perturbation escalation (Ipopt's `perturb_for_singular` /
/// `perturb_for_wrong_inertia`, adapted to the HSDE KKT). A rank-deficient
/// equality Jacobian — gen/gen1's redundant rows, non-unique duals — factors
/// "successfully" but with **too few negative eigenvalues**: an indefinite
/// (saddle) direction whose step never reduces the primal residual, so the
/// solve plateaus at `δ·‖ŷ‖ ~ 9e-5` and runs to `max_iter`. The `(z,z)`
/// dynamic bump above keys only on a *singular* factor or an un-refinable
/// constant-direction solve; it misses wrong inertia because nothing checks
/// it. Here we read the factor's negative-eigenvalue count and, when it falls
/// short of the `m_eq + m_ineq` a correct KKT requires, escalate the
/// equality-block regularization `δ_c` — from [`DELTA_C_INIT`], by
/// [`DELTA_C_FACTOR`], up to [`DELTA_C_MAX`] — and refactor until the inertia
/// is right, so the Newton step is a genuine descent direction. `δ_c` resets
/// to its small μ-scaled base every iteration; the regularized step leaves the
/// new primal residual at `δ_c·‖dy‖`, and as `μ → 0` both `δ_c` and `dy`
/// shrink, so that residual drives to zero (Ipopt's convergence argument on
/// degenerate equality systems).
/// Primal `(x, x)` regularization δ_w, escalated on wrong inertia — Ipopt's
/// Algorithm IC knob, which the HSDE loop previously had no way to move.
/// For an LP the `(x, x)` block *is* δ_w (`P = 0`), so at the 1e-10 static
/// default its pivots sit at the roundoff floor and the factorization loses
/// their signs; escalating `δ_c` / `(z, z)` cannot repair a defect that lives
/// in `(x, x)`. Measured on NETLIB `gen`: 4.19 extra refactorizations per
/// iteration and a 134-eigenvalue mean inertia deficit at the static default,
/// both going to zero once δ_w reaches ~1e-6.
///
/// Escalated, not raised statically: a static 1e-6 fixes `gen` (199 → 16
/// iterations) but biases `pilot.we`'s objective by 12% while still
/// certifying Optimal — the regularized problem is a different problem. Only
/// the iterates that actually show a deficit should pay.
pub(crate) const DELTA_W_INIT: f64 = 1e-8;
pub(crate) const DELTA_W_FACTOR: f64 = 10.0;
pub(crate) const DELTA_W_MAX: f64 = 1e-4;

pub(crate) const DELTA_C_INIT: f64 = 1e-8;
pub(crate) const DELTA_C_FACTOR: f64 = 10.0;
pub(crate) const DELTA_C_MAX: f64 = 1e-1;
const INERTIA_MAX_TRIES: usize = 20;

/// Centering fallback for a collapsing step (gh #218).
///
/// Mehrotra's centering parameter `σ = (μ_aff/μ)³` is inferred from how far the
/// *affine* (σ = 0) direction could travel. On a degenerate face that inference
/// inverts: the affine direction looks excellent while actually pointing almost
/// straight out of the cone, so σ comes back near zero — almost no centering —
/// exactly when centering is the only thing that helps. The step length then
/// collapses geometrically and the solve freezes with `μ` still far from zero.
///
/// Observed on gh #218's order-4 moment SDP: `σ` pinned at 0.0218 while the
/// step fell 4.0e-1 → 2.1e-2 → 9.7e-4 → 4.8e-5 → … → 1e-281, throttled by the
/// PSD slack block alone (`z`, `τ`, `κ` all stayed healthy), with `μ` stuck at
/// 2.6e-3 and the residuals frozen at 4.2e-4. Nothing was near convergence; the
/// iterate had simply run into the boundary and could not get off it.
///
/// So when the corrector's step comes back below `CENTERING_MIN_STEP`, redo it
/// with a larger σ — a more centered target pulls the direction back inside the
/// cone, where a usable step exists. Each retry costs one back-solve through
/// the factorization already computed. The ladder is bounded by
/// `CENTERING_MAX_TRIES`, and the last (most centered) attempt is kept if none
/// clears the bar, since a near-pure centering direction is the one most likely
/// to admit a step.
///
/// This is the PSD-cone counterpart of what the Gondzio correctors
/// ([`crate::correctors`]) do on
/// the orthant — they lengthen the step by re-centering — and it is deliberately
/// step-length-triggered so that a healthy iteration never pays for it.
const CENTERING_MIN_STEP: f64 = 1e-2;
const CENTERING_MAX_TRIES: usize = 3;
const CENTERING_FACTOR: f64 = 10.0;
const CENTERING_SIGMA_FLOOR: f64 = 0.1;
const CENTERING_SIGMA_MAX: f64 = 0.9;

/// HSDE infeasibility-ray discriminant: is the homogenizing pair `(τ, κ)` on
/// the Farkas/recession ray (`κ ≫ τ`), as opposed to converging to a solution
/// (`τ → τ* > 0`) or merely degenerating on a feasible-but-ill-scaled problem
/// (`τ, κ → 0` together)?
///
/// The defining signature of infeasibility is the *ratio* `κ/τ → ∞`: at a
/// genuine certificate `τ → 0` while `κ → κ* > 0`. This must NOT be a bare
/// `τ < ε` floor — a feasible large-‖x*‖ QP (e.g. POWELL20) can drive `τ → 0`
/// too, but there `κ → 0` *alongside* `τ` (no ray supports `κ > 0`), so `κ/τ`
/// stays bounded and the gate stays shut. The threshold here is `κ/τ > 100`.
///
/// A prior `κ.max(1.0)` floor degraded this to `τ < 1e-2`, firing on the
/// collapsed-`τ` iterate of a feasible problem and declaring it infeasible.
fn on_infeasibility_ray(tau: f64, kappa: f64) -> bool {
    tau < 1e-2 * kappa
}

/// gh#984: how many rounding units of its own scale a residual must be inside
/// before the scale-relative arm may stop on it. The same reading of "numerically
/// zero" as `ipm::SLACK_NOISE_KAPPA`.
pub(crate) const REL_FLOOR_KAPPA: f64 = 64.0;

/// Width of [`true_slack_complementarity`]'s per-product floor, in units of
/// `REL_FLOOR_KAPPA·ε·|ẑ_i|·(|h_i| + Σ|g_ij x̂_j|)` (gh#1180).
///
/// The verdict ([`crate::qp::QpSolution::kkt_residuals_above_floor`]) reads
/// each product above `REPORT_FLOOR_FACTOR = 4` of these; the loop must be
/// *stricter* than that, by a margin for the few ulps its homogeneous
/// residuals and the verdict's recomputation from the returned point differ
/// by, or it stops on points the verdict then demotes. Half the verdict's
/// width leaves a factor of two.
///
/// It used to be a binary gate on the slack: once the slack cleared its own
/// quantum the whole product counted, against `tol`. At multipliers of `1e11`
/// on every row (Maros-Meszaros POWELL20) a slack at the primal residual's
/// level (`1e-9`, which `pres < tol` accepts) reads `~1e2`. That is
/// unreachable in doubles, and the loop ground `μ` to `1e-63` for a hundred
/// iterations, stopping at 121 only when the product happened to read exactly
/// `0`. The verdict accepted every one of those iterates from 18 on. Measured
/// on POWELL20: factor 1 still runs to 121; factor 2 stops at 27, objective
/// within `2.2e-11` of the 121-iteration answer, worst row residual `1.4e-10`.
const TRUE_COMP_FLOOR_FACTOR: f64 = 2.0;

/// `max_i |ẑ_i · (h_i − (Gx̂)_i)|` over the rows whose true slack is
/// resolvable (above `REL_FLOOR_KAPPA·ε` of its own terms), each product read
/// above its own noise ([`TRUE_COMP_FLOOR_FACTOR`]), in the un-homogenized
/// frame: `gx` is `G x` and `x̂ = x/τ`, `ẑ = z/τ`.
///
/// The complementarity of the point the solve will actually return. The
/// loop's own `max sᵢzᵢ` reads the internal slack, which is the true slack only
/// up to the primal residual `ρ_z/τ` -- negligible at `τ ≈ 1`, and not at all
/// when `τ` collapses (gh#689: `τ = 4.5e-7`, internal product `2.8e-22`, true
/// product `5.0e-3`). A slack inside its own rounding quantum is not counted,
/// for the reason `ipm::resolvable_complementarity` gives: there the product
/// measures the quantum, not a violation (the gh#984 item-3 `1e9` shift).
///
/// `gabs` is `|G||x|`, the row's term magnitudes, and sets the quantum: a row
/// written `body ≤ 0` has `h = 0` and `Gx ≈ 0` by cancellation of terms that
/// need not be small (gh#1000, I.8: the blend LP at costs `1e4` read a
/// `2e-13` slack, rounding of `1e3`-sized terms, times `ẑ = 1.6e6` as a
/// `3e-7` violation, and ground on for 90 iterations).
///
/// `z` is the multiplier each product is read with,
/// [`crate::qp::ParallelRows::complementarity_multipliers`], as the verdict
/// reads it: rows that repeat one another up to sign and round-off at their
/// summed multiplier, an equality among them not at all (gh#1023, gh#1026).
///
/// `obj_ulp` is one rounding unit of the objective's terms,
/// `ε·(½|x̂ᵀPx̂| + Σ|c_j x̂_j|)`, and is taken off every product: a product
/// below it cannot move the objective it is a component of, so no amount of
/// iterating makes it mean anything (gh#1029). That is the case when the
/// multipliers are large because `x̂` is: the fac2 node LPs carry `x̂` to
/// `2e9` against `c = e₆₇`, multipliers to `1.5e8`, and a bound row at
/// `x̂_j = 3e-16` -- the linear solve's residual on a row whose own terms are
/// all zero, so the slack quantum above cannot see it -- reads `4.8e-8`
/// against `tol = 1e-8` while the objective's ulp is `4.3e-7`. The loop ran
/// to `max_iter` with `κ` at `1e-169`. One ulp, not `REL_FLOOR_KAPPA` of
/// them: the gh#984 item-3 shift (a product of `1.08e-5` on an objective of
/// `~1e9`, genuinely reducible) sits fifty ulps above it.
pub(crate) fn true_slack_complementarity(
    h: &[f64],
    gx: &[f64],
    gabs: &[f64],
    z: &[f64],
    tau: f64,
    obj_ulp: f64,
) -> f64 {
    if !(tau > 0.0) {
        return f64::INFINITY;
    }
    let k = REL_FLOOR_KAPPA * f64::EPSILON;
    let k_prod = TRUE_COMP_FLOOR_FACTOR * k;
    let mut worst = 0.0_f64;
    for (((&hi, &gxi), &gai), &zi) in h.iter().zip(gx).zip(gabs).zip(z) {
        let gxh = gxi / tau;
        let slack = hi - gxh;
        let mag = hi.abs() + gai / tau;
        let zh = (zi / tau).abs();
        // gh#1180: the product is read above *its* noise, the verdict's
        // per-product floor; see `TRUE_COMP_FLOOR_FACTOR`. A slack inside its
        // quantum still reads `0`, so this only relaxes the old rule.
        if slack.abs() > k * hi.abs().max(gai / tau) {
            worst = worst.max(((slack * zi / tau).abs() - k_prod * zh * mag - obj_ulp).max(0.0));
        }
    }
    worst
}

/// The un-homogenized stationarity residual `ρ_x/τ` above its own rounding
/// noise, per column: `max_j (|ρ_x,j|/τ − REL_FLOOR_KAPPA·ε·t_j)⁺` with
/// `t_j = (|P||x| + |A|ᵀ|y| + |G|ᵀ|z|)_j/τ + |c_j|`, the magnitudes summed
/// into entry `j` (gh#1000, I.8). Per column, as the verdict
/// ([`crate::qp::QpSolution::kkt_residuals_above_floor`]) reads it: one large
/// column's scale must not excuse another column's residual.
fn dual_excess_above_floor(
    prob: &QpProblem,
    x: &[f64],
    y: &[f64],
    z: &[f64],
    rho_x: &[f64],
    tau: f64,
) -> f64 {
    let mut t = vec![0.0_f64; prob.n];
    for e in &prob.p_lower {
        t[e.row] += (e.val * x[e.col]).abs();
        if e.row != e.col {
            t[e.col] += (e.val * x[e.row]).abs();
        }
    }
    for e in &prob.a {
        t[e.col] += (e.val * y[e.row]).abs();
    }
    for e in &prob.g {
        t[e.col] += (e.val * z[e.row]).abs();
    }
    let k = REL_FLOOR_KAPPA * f64::EPSILON;
    t.iter()
        .zip(&prob.c)
        .zip(rho_x)
        .fold(0.0_f64, |m, ((&tj, &cj), &rj)| {
            m.max((rj.abs() / tau - k * (tj / tau + cj.abs())).max(0.0))
        })
}

/// A conic solve whose scale-relative residual is within the reduced-accuracy
/// band and has not fallen by [`CONIC_STALL_GAIN`] in this many iterations ends
/// with its best iterate or the last, whichever has the smaller KKT error.
///
/// The scaling of a second-order or PSD block loses digits near the boundary, so
/// where the data are near `1e6` the absolute test can be out of reach while
/// [`relative_stop_permitted`] still says that it is not. Steps of almost no
/// length then alternate with long ones at the same residual up to `max_iter`,
/// on models that a solve in natural units takes ten iterations for.
const CONIC_STALL_ITERS: usize = 15;
const CONIC_STALL_GAIN: f64 = 0.9;

/// A relatively-converged iterate set aside while the loop tries to do better.
struct RelCandidate {
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
    s: Vec<f64>,
    tau: f64,
    kappa: f64,
    /// Worst residual-to-floor ratio at the stash.
    worst: f64,
    /// The trace record of the stashed iterate, pushed as the terminal record
    /// when the stash is what the solve returns (gh#984 review).
    record: QpIterate,
}

#[allow(clippy::too_many_arguments)]
fn restore_candidate(
    cand: &mut Option<RelCandidate>,
    x: &mut Vec<f64>,
    y: &mut Vec<f64>,
    z: &mut Vec<f64>,
    s: &mut Vec<f64>,
    tau: &mut f64,
    kappa: &mut f64,
    trace: Option<&mut Vec<QpIterate>>,
) {
    if let Some(c) = cand.take() {
        if let Some(t) = trace {
            t.push(QpIterate {
                alpha_primal: 0.0,
                alpha_dual: 0.0,
                ..c.record
            });
        }
        *x = c.x;
        *y = c.y;
        *z = c.z;
        *s = c.s;
        *tau = c.tau;
        *kappa = c.kappa;
    }
}

/// May the scale-relative stopping test *relax* the absolute one for a problem
/// of natural scale `max_scale` (the largest of the dual/primal/gap term norms)
/// at tolerance `tol`?
///
/// Only once `tol`-level *absolute* KKT accuracy is genuinely unreachable: the
/// finite-precision floor on an absolute residual is `≈ max_scale·ε`, so when
/// `max_scale·ε > tol` no iterate can drive the absolute residual under `tol`
/// and the scale-relative residual is the only valid optimality certificate.
/// Below that crossover (`max_scale ≲ tol/ε ≈ 4.5e7` at `tol = 1e-8`) the tight
/// absolute test must govern — relaxing it there lets a moderately-scaled
/// reduced problem stop a step early, and the bound-tightening presolve's dual
/// re-attribution then amplifies that slack into a large stationarity violation
/// in the original problem. Tying the crossover to `tol` keeps it self-consistent
/// under a caller-tightened/loosened tolerance.
///
/// Shared with the active-set driver's post-loop adjudication
/// (`crate::active_set`, gh #641), which faces the identical crossover: its
/// status test compares the same unnormalized KKT error against the same `tol`.
pub(crate) fn relative_stop_permitted(max_scale: f64, tol: f64) -> bool {
    max_scale * f64::EPSILON > tol
}

/// The KKT error of the **un-homogenized** iterate `(x, y, z)/τ`, measured
/// directly against the original problem and this solve's own cones.
///
/// This is the definition of optimality applied to the point a caller would
/// actually receive: cone feasibility of `h − Gx̂`, stationarity
/// `‖Px̂ + c + Aᵀŷ + Gᵀẑ‖∞`, and per-cone-block complementarity. It is a
/// *stronger* certificate than the driver's homogeneous residual, which also
/// carries the consistency of the internal slack `s` (`Gx + s − hτ`) — a
/// quantity that is pure bookkeeping (`s` is never returned) and that goes
/// numerically noisy once `μ` reaches ~1e-16 and the NT scaling's condition
/// number blows up. On a feasible convex QCQP the surrogate stalled at ~1e-7
/// and drifted as high as 1e-4 while this error sat at 1e-14 (pounce#209).
///
/// Returns `None` when `τ ≤ 0` (an infeasibility ray, where un-homogenizing is
/// meaningless) or when `ẑ` has left the dual cone — without `ẑ ∈ K*` the
/// residuals below are not a KKT certificate, however small they are.
fn true_kkt_error(
    prob: &QpProblem,
    cone: &CompositeCone,
    x: &[f64],
    y: &[f64],
    z: &[f64],
    tau: f64,
) -> Option<f64> {
    if !(tau > 0.0) {
        return None;
    }
    let inv = 1.0 / tau;
    let z_hat: Vec<f64> = z.iter().map(|v| v * inv).collect();
    // `in_dual_cone` is scale-free in the sense that matters here: the cones
    // are self-dual, so this asks whether `ẑ` is (nearly) in `K` itself.
    if !cone.in_dual_cone(&z_hat, 1e-9) {
        return None;
    }
    let candidate = QpSolution {
        status: QpStatus::Optimal,
        x: x.iter().map(|v| v * inv).collect(),
        y: y.iter().map(|v| v * inv).collect(),
        z: z_hat,
        z_lb: vec![0.0; prob.n],
        z_ub: vec![0.0; prob.n],
        obj: 0.0,
        iters: 0,
        iterates: Vec::new(),
    };
    Some(
        candidate
            .kkt_residuals_conic(prob, &cone.specs())
            .kkt_error(),
    )
}

/// Fraction-to-boundary step for a positive scalar ray `v + α dv > 0`,
/// scaled by `tau` and capped at 1 (the scalar analogue of `Cone::max_step`
/// for the homogenizing variables `τ`, `κ`).
fn ray_step(v: f64, dv: f64, tau: f64) -> f64 {
    if dv < 0.0 {
        (tau * (-v / dv)).min(1.0)
    } else {
        1.0
    }
}

/// Solve `M u = rhs` against the cached factor (overwriting `rhs` with `u`),
/// applying iterative refinement against the assembled KKT triplets
/// `(airn, ajcn, vals)`. Recovers digits lost to factorization round-off on
/// the ill-conditioned KKT near a degenerate optimum (see [`IR_MAX_PASSES`]).
///
/// Refinement runs against the *factored* (regularized) matrix `vals`: the
/// static δ is below `tol` at the default, so the regularized and true systems
/// coincide to working precision there; when dynamic regularization raises δ
/// the resulting bias is accepted in exchange for a usable (stable) step.
/// `b`/`r`/`d` are caller-owned scratch of length `dim`. Returns the final
/// relative residual `‖rhs − M u‖∞ / (1 + ‖rhs‖∞)`, which the caller uses as
/// the dynamic-regularization trigger.
///
/// `kkt` carries out the solve and the residual product: when it eliminated
/// rows from the factored matrix ([`KktStructure::n_eliminated`]), `fact` is
/// the reduced factor, every vector here is still full-length, and the
/// residual is still `rhs − K u` for the **full** `K` (gh#1243). The same
/// holds when `fact` is the column-eliminated reduction (gh#1407).
#[allow(clippy::too_many_arguments)]
fn solve_refined(
    fact: &mut KktFactor,
    kkt: &KktStructure,
    vals: &[f64],
    rhs: &mut [f64],
    b: &mut [f64],
    r: &mut [f64],
    d: &mut [f64],
) -> Result<f64, FactorizationError> {
    b.copy_from_slice(rhs);
    fact.solve(kkt, vals, rhs)?;
    let bnorm = 1.0 + inf_norm(b);
    let mut res = f64::INFINITY;
    for _ in 0..IR_MAX_PASSES {
        kkt.matvec(vals, rhs, r);
        for k in 0..r.len() {
            r[k] = b[k] - r[k];
        }
        let new_res = inf_norm(r) / bnorm;
        // Stop once converged, or once refinement stops making progress — the
        // latter means the factor can no longer recover accuracy (a
        // near-singular KKT on the degenerate face), which is the signal the
        // dynamic-regularization loop keys on via the returned residual.
        if new_res <= IR_RELTOL || new_res >= res {
            res = new_res;
            break;
        }
        res = new_res;
        d.copy_from_slice(r);
        fact.solve(kkt, vals, d)?;
        for k in 0..rhs.len() {
            rhs[k] += d[k];
        }
    }
    Ok(res)
}

/// Solve `min ½xᵀPx + cᵀx s.t. Ax = b, Gx ⪯_K h` via the homogeneous
/// self-dual embedding, returning the un-homogenized solution. `P = 0` is an
/// LP/SOCP; `P ⪰ 0` a QP (the τ-row picks up the `xᵀPx/τ` coupling).
///
/// `cone` is the product cone `K` over the `m_ineq` inequality rows (built
/// by the caller exactly as for [`crate::ipm::solve_socp_ipm`]). Variable
/// bounds must already be expanded into `cone` rows by the caller.
pub(crate) fn solve_conic_hsde<F>(
    prob: &QpProblem,
    cone: &CompositeCone,
    opts: &QpOptions,
    mut make_backend: F,
    mut hook: Option<&mut dyn DebugHook>,
) -> QpSolution
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    if crate::deadline::expired() {
        return timed_out(prob);
    }
    let n = prob.n;
    let m_eq = prob.m_eq();
    let m_ineq = prob.m_ineq();
    let degree = cone.degree();

    let (kkt, seed) = seed_kkt(prob, cone, opts);
    let reduced = Reduced::new(&kkt, cone, opts.kkt_col_elim, &seed, &mut make_backend);
    // The augmented matrix's seed values, held only while a switch back to it
    // is possible.
    let mut augmented_seed = None;
    let mut fact = match reduced {
        Some(r) => {
            augmented_seed = Some(seed);
            #[cfg(test)]
            crate::kkt_reduce::USED.with(|u| u.set((u.get().0 + 1, u.get().1)));
            KktFactor::Reduced(Box::new(r))
        }
        None => match kkt.factorization(seed, make_backend()) {
            Ok(f) => KktFactor::Augmented(f),
            Err(_) => return failed(prob),
        },
    };
    if crate::deadline::expired() {
        return timed_out(prob);
    }

    // Constant border data: −b, −h (so `build_rhs` yields the `(−c, b, h)`
    // right-hand side of the constant direction `p`).
    let neg_b: Vec<f64> = prob.b.iter().map(|v| -v).collect();
    let neg_h: Vec<f64> = prob.h.iter().map(|v| -v).collect();
    let zeros_m = vec![0.0; m_ineq];
    // Zero linear-residual blocks for the Gondzio corrector solves, whose only
    // non-zero right-hand side is the re-centered complementarity term.
    let zeros_n = vec![0.0; n];
    let zeros_meq = vec![0.0; m_eq];

    // Self-dual start: x = y = 0, s = z = e (cone identity), τ = κ = 1.
    let mut x = vec![0.0; n];
    let mut y = vec![0.0; m_eq];
    let mut e = vec![0.0; m_ineq];
    cone.identity(&mut e);
    let mut s = e.clone();
    let mut z = e;
    let mut tau = 1.0_f64;
    let mut kappa = 1.0_f64;

    // Residual + work buffers.
    let mut rho_x = vec![0.0; n];
    let mut rho_y = vec![0.0; m_eq];
    let mut rho_z = vec![0.0; m_ineq];
    let mut px_vec = vec![0.0; n]; // P x (quadratic-objective coupling)
    let mut r_c = vec![0.0; m_ineq];
    let mut comp = vec![0.0; m_ineq];
    let mut kkt_vals = kkt.values.clone();
    let mut rhs = vec![0.0; kkt.dim];
    // Iterative-refinement scratch (residual b, residual-of-residual r, and
    // the correction d), each one full KKT right-hand side.
    let mut ir_b = vec![0.0; kkt.dim];
    let mut ir_r = vec![0.0; kkt.dim];
    let mut ir_d = vec![0.0; kkt.dim];
    // Effective static proximal weight; starts at `qp_reg`, decays on a stall.
    let mut reg_static = opts.reg;
    let mut prox_best = f64::INFINITY;
    let mut prox_stall = 0usize;

    // Scratch + constants for the scale-relative convergence normalizers
    // (see the stopping test below). Dual side: ‖Aᵀŷ‖, ‖Gᵀẑ‖; primal side:
    // ‖Ax̂‖, ‖Gx̂‖. The RHS/cost data norms are constant and double as the
    // `1+` absolute floors that preserve the old behavior on well-scaled data.
    let mut nrm_aty = vec![0.0; n];
    let mut nrm_gtz = vec![0.0; n];
    let mut nrm_ax = vec![0.0; m_eq];
    let mut nrm_gx = vec![0.0; m_ineq];
    let mut nrm_gabs = vec![0.0; m_ineq];
    let norm_b = inf_norm(&prob.b);
    let norm_h = inf_norm(&prob.h);
    let norm_c = inf_norm(&prob.c);
    // gh#984: the objective's own unit. The dual residual and the gap are in
    // units of `(P, c)`, so an absolute `tol` on them is a statement about the
    // caller's choice of units: scale the objective by `1e-9` and the same
    // iterate, with the same *relative* error, clears it nine iterations
    // sooner (item 5 -- weights off by `1.6e-2`, `optimal`). Only the downward
    // direction is handled here; a large objective is `hsde_cost_scale`'s.
    // Equivalent to solving the objective-normalized problem at `tol`, hence
    // argmin-invariant. A zero objective has no unit and is left alone.
    let (unit_d, unit_g) = crate::qp::objective_units(prob);
    let tol_cost = opts.tol * unit_d;
    let tol_gap = opts.tol * unit_g;
    let tol_true_comp = opts.tol * crate::qp::report_units(prob).1;
    let parallel_rows = crate::qp::ParallelRows::new(prob);
    let mut row_slack = vec![0.0; prob.h.len()];
    let mut row_mag = vec![0.0; prob.h.len()];
    // The relative arm's stash: the first iterate to satisfy it without being
    // inside the finite-precision floor (see `REL_FLOOR_KAPPA`).
    let mut rel_candidate: Option<RelCandidate> = None;
    // See `CONIC_STALL_ITERS`.
    let mut best: Option<RelCandidate> = None;
    let mut best_rel = f64::INFINITY;
    let mut since_best = 0usize;
    // Complementarity is only a clean product on the nonnegative orthant.
    let orthant_only = cone
        .specs()
        .iter()
        .all(|c| matches!(c, crate::ConeSpec::Nonneg(_)));

    // Direction buffers: p = constant direction, (dx,dy,dz) = the running
    // step, with affine slack/dual kept for the Mehrotra corrector.
    let mut p_x = vec![0.0; n];
    let mut p_y = vec![0.0; m_eq];
    let mut p_z = vec![0.0; m_ineq];
    let mut dx = vec![0.0; n];
    let mut dy = vec![0.0; m_eq];
    let mut dz = vec![0.0; m_ineq];
    let mut ds = vec![0.0; m_ineq];
    let mut dz_aff = vec![0.0; m_ineq];
    let mut ds_aff = vec![0.0; m_ineq];
    // Gondzio centrality-corrector buffers: one extra direction (cdx, cdy,
    // cdz, cds) plus two combined-step scratch vectors. Allocated once.
    let mut cdx = vec![0.0; n];
    let mut cdy = vec![0.0; m_eq];
    let mut cdz = vec![0.0; m_ineq];
    let mut cds = vec![0.0; m_ineq];
    let mut step_s = vec![0.0; m_ineq];
    let mut step_z = vec![0.0; m_ineq];

    let mut status = QpStatus::IterationLimit;
    let mut iters = 0;
    let mut tally = correctors::Tally::default();
    // Opt-in per-iteration convergence trace (mirrors the direct path's
    // `collect_iterates`): one record per stepping iteration plus a terminal
    // record at the converged iterate (α = 0).
    let mut trace: Vec<QpIterate> = Vec::new();

    // Latched once δ_w has climbed to its cap without curing the defect: on
    // that solve the rank loss is not in `(x, x)`, so re-probing the whole
    // δ_w ladder every subsequent iteration is pure wasted factorization.
    // Only the *decision* is carried across iterations — the δ values
    // themselves still reset, unlike a regularization warm start.
    let mut dw_exhausted = false;
    for it in 0..opts.max_iter {
        iters = it;
        if crate::deadline::expired() {
            status = QpStatus::TimeLimit;
            break;
        }

        // --- quadratic-objective coupling: Px and xᵀPx (zero for an LP) ---
        for v in px_vec.iter_mut() {
            *v = 0.0;
        }
        prob.p_mul(&x, &mut px_vec);
        let xpx = dot(&x, &px_vec);

        // --- homogeneous residuals ---
        // ρ_x = P x + Aᵀy + Gᵀz + c·τ
        for (r, (&ci, &pxi)) in rho_x.iter_mut().zip(prob.c.iter().zip(&px_vec)) {
            *r = ci * tau + pxi;
        }
        prob.at_mul(&y, &mut rho_x);
        prob.gt_mul(&z, &mut rho_x);
        // ρ_y = A x − b·τ
        for (r, &bi) in rho_y.iter_mut().zip(&prob.b) {
            *r = -bi * tau;
        }
        prob.a_mul(&x, &mut rho_y);
        // ρ_z = G x + s − h·τ
        for i in 0..m_ineq {
            rho_z[i] = s[i] - prob.h[i] * tau;
        }
        prob.g_mul(&x, &mut rho_z);
        // ρ_τ = κ + cᵀx + bᵀy + hᵀz + xᵀPx/τ
        let ctx = dot(&prob.c, &x);
        let bty = dot(&prob.b, &y);
        let htz = dot(&prob.h, &z);
        let rho_tau = kappa + ctx + bty + htz + xpx / tau;

        let sz = dot(&s, &z);
        let mu = (sz + tau * kappa) / (degree as f64 + 1.0);

        // --- convergence (un-homogenized residuals; divide out τ) ---
        // Gap = x̂ᵀPx̂ + cᵀx̂ + bᵀŷ + hᵀẑ = (xᵀPx/τ + cᵀx + bᵀy + hᵀz)/τ.
        // These are the *absolute* residuals (what the trace/debugger report).
        let pres = inf_norm(&rho_y).max(inf_norm(&rho_z)) / tau;
        let dres = inf_norm(&rho_x) / tau;
        let gap = (xpx / tau + ctx + bty + htz).abs() / tau;
        // Un-homogenized objective `½x̂ᵀPx̂ + cᵀx̂` (x̂ = x/τ).
        let obj_hat = 0.5 * xpx / (tau * tau) + ctx / tau;

        // --- scale-relative residuals (Clarabel-style) ---
        // A pure absolute test `res < tol` is unreachable for large-data
        // problems: a feasible QP whose data norms are large (POWELL20:
        // ‖Px̂‖ ~ 7.5e3, objective ~5e10) floors its absolute KKT residuals far
        // above `tol` (primal ~3e-5, gap ~4e2) while the *relative* residuals
        // are ~1e-9 — genuinely optimal. Normalize each residual by the natural
        // scale of its own terms. Data-only (`‖c‖`/`‖b‖`/`‖h‖`) normalizers are
        // *insufficient* for a QP — the dual residual's dominant scale is the
        // Hessian-gradient term ‖Px̂‖, which only the matvec norms capture.
        // `px_vec` already holds `Px` (computed above) ⇒ ‖Px̂‖ = ‖px_vec‖/τ.
        //
        // These relative residuals do NOT simply replace the absolute test:
        // the relative test is *gated* on the problem scale below (it only
        // relaxes the absolute test once `tol`-level absolute accuracy is
        // unreachable). The `1.0 +` floor alone is not enough — a moderately
        // scaled problem (scale ~30) has a relative residual ~30× looser than
        // its absolute one, and the bound-tightening presolve's dual
        // re-attribution amplifies that slack into a large stationarity
        // violation in the *original* problem (the reduced solve stops a step
        // early, before the final quadratic plunge to ~machine-ε accuracy).
        for v in nrm_aty.iter_mut() {
            *v = 0.0;
        }
        prob.at_mul(&y, &mut nrm_aty);
        for v in nrm_gtz.iter_mut() {
            *v = 0.0;
        }
        prob.gt_mul(&z, &mut nrm_gtz);
        for v in nrm_ax.iter_mut() {
            *v = 0.0;
        }
        prob.a_mul(&x, &mut nrm_ax);
        for v in nrm_gx.iter_mut() {
            *v = 0.0;
        }
        prob.g_mul(&x, &mut nrm_gx);
        nrm_gabs.iter_mut().for_each(|v| *v = 0.0);
        for e in &prob.g {
            nrm_gabs[e.row] += (e.val * x[e.col]).abs();
        }
        let scale_d = (inf_norm(&px_vec)
            .max(inf_norm(&nrm_aty))
            .max(inf_norm(&nrm_gtz))
            / tau)
            .max(norm_c);
        let scale_p = (inf_norm(&nrm_ax).max(inf_norm(&nrm_gx)).max(inf_norm(&s)) / tau)
            .max(norm_b)
            .max(norm_h);
        let d_obj = -0.5 * xpx / (tau * tau) - bty / tau - htz / tau;
        // Measured **including the caller's objective constant** (gh #689).
        // `QpProblem` holds the quadratic form only, so on a model whose
        // objective carries a degree-0 term — every least-squares objective —
        // `obj_hat` is the caller's objective displaced by that constant, and
        // the displacement is unbounded (`scaled_feasible_a`: caller optimum
        // `0`, solver optimum `−5.0e11`). Normalizing the gap by the displaced
        // magnitude turns `gap_rel < tol` into a blanket `tol·|constant|`
        // absolute slack — `5e3` there — which is how this loop certified
        // `Optimal` at a caller-visible `236.85`. `opts.obj_constant` is `0.0`
        // unless a caller supplies it, so this is a no-op for everything else,
        // including every problem whose objective genuinely *is* large
        // (POWELL20 and the rest of the large-data cluster below).
        let scale_g = (obj_hat + opts.obj_constant)
            .abs()
            .max((d_obj + opts.obj_constant).abs());
        let pres_rel = pres / (1.0 + scale_p);
        let dres_rel = dres / (1.0 + scale_d);
        let gap_rel = gap / (1.0 + scale_g);
        // Gate (see [`relative_stop_permitted`]): the scale-relative test only
        // *relaxes* the absolute one once the problem's natural scale is large
        // enough that `tol`-level absolute accuracy is below the
        // finite-precision floor. Empirically this cleanly separates the two
        // regimes seen across the QP set — well-/moderately-scaled problems
        // (scale ≲ 1e3, incl. every bound-tightening presolve instance at
        // scale ≲ 30) reach the tight absolute test, while the large-data
        // cluster (POWELL20/BOYD/QFORPLAN/QSHELL at scale 7e9–4e12) can only be
        // certified relatively.
        // The gate is asked whether `tol`-level *absolute* accuracy is reachable
        // on this data at all, which is a property of the magnitudes actually
        // being computed — so it reads the objective's own magnitude, not the
        // caller-relative one `scale_g` became in gh #689. Correcting `scale_g`
        // by a constant that makes the caller's objective come out near zero
        // must not *close* this gate: on `feasible_x0_wide_scale` it did, and
        // the primal and dual residuals — which floor at `5e-9` and `5e-6` on
        // data of this scale, and have nothing to do with the objective
        // constant — lost a relaxation they still needed.
        let scale_g_raw = obj_hat.abs().max(d_obj.abs());
        let large_scale = relative_stop_permitted(scale_d.max(scale_p).max(scale_g_raw), opts.tol);
        // `res` (used only for the `near_opt` salvage check below) tracks
        // whichever test governs this iterate.
        let res = if large_scale {
            pres_rel.max(dres_rel).max(gap_rel)
        } else {
            pres.max(dres).max(gap)
        };
        // gh#989 item 7: proximal-stall guard, see `PROX_STALL_ABOVE`.
        if opts.reg > PROX_STALL_ABOVE && reg_static > PROX_REF_REG {
            let merit = res.max(mu);
            if merit < prox_best * PROX_STALL_GAIN {
                prox_best = merit;
                prox_stall = 0;
            } else {
                prox_stall += 1;
                if prox_stall >= PROX_STALL_ITERS {
                    let next = (reg_static * PROX_DECAY).max(PROX_REF_REG);
                    tracing::warn!(
                        requested = opts.reg,
                        from = reg_static,
                        to = next,
                        iter = it,
                        "qp_reg is a proximal term far above the curvature of some block and the \
                         solve stopped making progress; reducing the effective regularization"
                    );
                    reg_static = next;
                    prox_stall = 0;
                    prox_best = f64::INFINITY;
                }
            }
        }
        // (`res` also feeds the debugger checkpoints below. The
        // reduced-accuracy salvage that used to read it here now runs *after*
        // the loop, against the true KKT residual — see `SALVAGE`.)

        // Debugger checkpoint: top of iteration. Blocks expose the
        // homogeneous iterate `(x, s, y, z, τ, κ)`; the objective is the
        // un-homogenized `½x̂ᵀPx̂ + cᵀx̂` with `x̂ = x/τ` (what the user reads).
        if hook.is_some() {
            let mut st = ConvexDebugState {
                cp: Checkpoint::IterStart,
                iter: it as i32,
                mu,
                pinf: pres,
                dinf: dres,
                res,
                obj: obj_hat,
                alpha: (0.0, 0.0),
                x: &mut x,
                s: &mut s,
                y: &mut y,
                z: &mut z,
                dx: &dx,
                dy: &dy,
                dz: &dz,
                ds: &ds,
                tau: Some(&mut tau),
                kappa: Some(&mut kappa),
                status: None,
            };
            if fire(&mut hook, &mut st) == DebugAction::Stop {
                break;
            }
        }

        // Breakdown: a non-finite iterate carries no information, and every
        // test below is a comparison against it. Stop and say so (gh #222).
        if !crate::ipm::all_finite(&[&x, &s, &y, &z]) || !tau.is_finite() || !kappa.is_finite() {
            status = QpStatus::NumericalFailure;
            break;
        }

        // Absolute test always governs; the scale-relative test only relaxes
        // it for genuinely large-data problems (`large_scale`, gated above).
        //
        // gh#984: and only down to the finite-precision floor of *each
        // residual's own scale*. `large_scale` is opened by the largest of the
        // three scales, but `pres_rel < tol` then grants the primal residual
        // `tol·(1 + scale_p)` -- a slack set by `b` and `A`, not by anything
        // that made the absolute test unreachable. A large `c` (costs in
        // cents) opened the gate and let `‖Ax − b‖∞ = 4.9e-6` through; a large
        // objective at `tol = 1e-10` stopped at `kkt_error 1e-6` where
        // `tol = 1e-6` reached `1e-7`. So the relative arm may stop only when
        // every residual is also within `REL_FLOOR_KAPPA·ε·(its own scale)`;
        // short of that it is a *candidate*, and the loop is allowed to keep
        // improving on it (below).
        let cap_p = (REL_FLOOR_KAPPA * f64::EPSILON * scale_p).max(opts.tol);
        let cap_d = (REL_FLOOR_KAPPA * f64::EPSILON * scale_d).max(opts.tol);
        let cap_g_floor = REL_FLOOR_KAPPA * f64::EPSILON * scale_g_raw;
        let cap_g = cap_g_floor.max(opts.tol);
        // gh#1000 (I.8): the gap's rounding noise is set by the terms it sums,
        // not by their sum. `scale_g_raw` is the objective, and the two part
        // company when the optimal duals are unbounded: the book's blend LP
        // with a contract row that removes the strict interior carries
        // `|hᵀẑ| ~ 1e8` against an objective of `0.56` (costs scaled by
        // `1e-6`), so its gap floors at `~2e-8` while `cap_g_floor` allowed
        // `8e-15` -- and the loop, unable to stop, divided `μ` by ten per
        // full step to `1e-199` at `max_iter`. Used only to *excuse* the gap
        // below, which still needs the cancellation-free complementarity.
        let gap_terms = (xpx.abs() / tau
            + prob
                .c
                .iter()
                .zip(&x)
                .map(|(a, b)| (a * b).abs())
                .sum::<f64>()
            + prob
                .b
                .iter()
                .zip(&y)
                .map(|(a, b)| (a * b).abs())
                .sum::<f64>()
            + prob
                .h
                .iter()
                .zip(&z)
                .map(|(a, b)| (a * b).abs())
                .sum::<f64>())
            / tau;
        let gap_noise = REL_FLOOR_KAPPA * f64::EPSILON * gap_terms.max(scale_g_raw);
        // One rounding unit of the objective's terms (gh#1029); see
        // `true_slack_complementarity`.
        let obj_ulp = f64::EPSILON
            * (0.5 * xpx.abs() / tau
                + prob
                    .c
                    .iter()
                    .zip(&x)
                    .map(|(a, b)| (a * b).abs())
                    .sum::<f64>())
            / tau;
        let rel_ok =
            large_scale && pres_rel < opts.tol && dres_rel < opts.tol && gap_rel < opts.tol;
        // gh#984 item 4: the gap is a *sum* of objective-sized terms, so its
        // evaluation carries `eps*|objective|` noise that an absolute `tol` does
        // not grow with. Costs in dollars put the dispatch LP's objective at
        // 2.3e7: the noise (5e-9) sits within a factor of two of `tol = 1e-8`,
        // the absolute gap test was met only by luck, and the loop ground on
        // for 37 iterations where the same LP in k$ stopped in 15 (199 against
        // 17 on the 3328-week production LP). So the gap may be accepted down
        // to its own noise floor -- but only together with the
        // cancellation-free half below (`comp_ok`: every product `s_i z_i`
        // within `tol`), which is what actually certifies it; the floor excuses
        // the *measurement*, never a large product.
        //
        // gh#689 regression (found bisecting `the_default_route_reaches_the_same_optimum`):
        // the excuse is only sound when complementarity holds *at the point
        // being returned*. `comp_ok` below reads the internal slack `s`, and
        // as `tau -> 0` that slack decouples from the true row slack
        // `h - Gx/tau` by up to `pres/tau`. On `scaled_feasible_a` at
        // `max_iter = 4000` this stopped at iteration 1563 with `max s_i z_i =
        // 2.8e-22` and a gap of `5.0e-5` excused by a floor of `7.1e-3`, while
        // the un-homogenized point's complementarity was `5.0e-3` -- six
        // orders above `tol`, and reachable: the same solve without the excuse
        // converges at 3596 to `1.9e-10`. gh#414's verifier then refused that
        // `Optimal` and the solve ended `NumericalFailure`. So a gap above
        // `tol_gap` is excused only when every *resolvable* true-slack product
        // is within `tol_gap` too ([`true_slack_complementarity`]).
        // The products below read rows that repeat one another up to round-off
        // at their summed multiplier (gh#1026): a split along the dual ray --
        // a duplicated cut, a pinned column's two bound rows -- is not a
        // complementarity error.
        let z_comp = if orthant_only {
            for i in 0..prob.h.len() {
                row_slack[i] = prob.h[i] - nrm_gx[i] / tau;
                row_mag[i] = prob.h[i].abs().max(nrm_gabs[i] / tau);
            }
            parallel_rows.complementarity_multipliers(&prob.h, &z, &row_slack, &row_mag)
        } else {
            Vec::new()
        };
        let gap_strict = gap < tol_gap;
        let gap_excused = !gap_strict
            && gap < gap_noise
            && orthant_only
            && true_slack_complementarity(&prob.h, &nrm_gx, &nrm_gabs, &z_comp, tau, obj_ulp)
                <= tol_gap;
        // gh#1000 (I.8): the dual residual likewise cannot be asked to read
        // below the rounding noise of its own terms. `tol_cost` shrinks with
        // the cost unit and that noise does not -- the blend LP at costs
        // `1e-6`, `tol = 1e-9`, holds `dres` at `7e-13` against `7.7e-14` --
        // while `large_scale` compares against the raw `tol` and stays shut.
        // Excused under the same `orthant_only` and true-slack
        // complementarity conditions as the gap, never for `pres`.
        // The scale is the terms' (`dual_excess_above_floor`), not `scale_d`:
        // that is the norm of `Gᵀẑ` *after* cancellation, which at a
        // stationary point is `~‖c‖` however large the terms are.
        let dres_excused = dres >= tol_cost
            && orthant_only
            && dual_excess_above_floor(prob, &x, &y, &z, &rho_x, tau) < tol_cost
            && true_slack_complementarity(&prob.h, &nrm_gx, &nrm_gabs, &z_comp, tau, obj_ulp)
                <= tol_gap;
        let abs_ok =
            pres < opts.tol && (dres < tol_cost || dres_excused) && (gap_strict || gap_excused);
        let rel_in_floor = rel_ok && pres <= cap_p && dres <= cap_d && gap <= cap_g;
        // gh#984 item 3: the duality gap is a *difference* of objective-sized
        // sums, so on a large (or large-offset) objective it carries
        // rounding noise `~ε·|objective|` that complementarity does not:
        // `max sᵢzᵢ` is a product of two nonnegative numbers and can be driven
        // to zero however large the objective is. A shifted variable (`1e9`)
        // let the gap floor wave through a complementarity of `1.08e-5`
        // against `tol = 1e-8`. So an orthant solve also needs its largest
        // product within the objective-unit tolerance before either arm may
        // stop. Short of that the iterate is a candidate, like the relative
        // arm's, and is restored if the loop cannot improve on it.
        let comp_max = if orthant_only {
            s.iter()
                .zip(&z)
                .fold(0.0_f64, |m, (&si, &zi)| m.max((si * zi).abs()))
                / (tau * tau)
        } else {
            0.0
        };
        // gh#1000 (I.D): `s·z` reads the internal slack, which the gh#689
        // decoupling lets drift from the row's true slack `h − Gx`. A stop on
        // the internal product alone accepted an iterate whose true product
        // the verdict ([`crate::qp::QpSolution::kkt_residuals_above_floor`])
        // then read above `tol`, ending `optimal_inaccurate` at the default
        // `tol`. So the true product must clear the *verdict's* threshold too:
        // `tol` in the objective's unit, up as well as down. Not `tol_gap`,
        // which stays absolute for a large unit (gh#846): at costs `1e6` the
        // multipliers are `1e8` and a residual-sized `4e-13` slack can never
        // read below `1e-7`, so the loop ran to 196 iterations on a point the
        // verdict accepts.
        let true_comp = if orthant_only {
            true_slack_complementarity(&prob.h, &nrm_gx, &nrm_gabs, &z_comp, tau, obj_ulp)
        } else {
            0.0
        };
        // The duality gap of the point being returned is `ŝᵀẑ`, a sum of
        // nonnegative terms -- not the signed `gap` above. The two differ by
        // the residual couplings `x̂ᵀρ̂_x`, `ŷᵀρ̂_y`, `ẑᵀρ̂_z`, and along the
        // embedding's path those residuals shrink at the same rate as `μ`, so
        // on a model with large `‖x̂‖₁` the coupling cancels most of `ŝᵀẑ`.
        // MIPLIB `traininstance6`'s reduced LP stopped at a signed gap of
        // `9.8e-9` with `ŝᵀẑ = 3.3e-6` (`x̂ᵀρ̂_x = -3.3e-6`): every product was
        // below `tol` (`comp_max = 5.9e-9`), but the multipliers, once the
        // dual residual is folded into the bound duals, are those of a dual
        // objective `2.5e-6` below the primal one, and an independent check
        // of `(x, λ)` refused the point at `tol = 1e-8`. So the sum is held to
        // the gap's own tolerance too: absolute (`tol_gap`, in the objective's
        // unit) or relative to the caller's objective (`scale_g`), whichever
        // is looser -- the relative half keeps a large objective from being
        // asked for `1e-8` of absolute gap it never was before. Cancellation-
        // free, so no noise floor applies. Every cone has `⟨s, z⟩ ≥ 0`.
        let comp_sum = sz / (tau * tau);
        let comp_sum_ok = comp_sum <= tol_gap.max(opts.tol * scale_g);
        let comp_ok = comp_max <= tol_gap && true_comp <= tol_true_comp && comp_sum_ok;
        let loose_ok = rel_ok || abs_ok;
        let converged = (abs_ok || rel_in_floor) && comp_ok;
        if !converged {
            let worst = (pres / cap_p)
                .max(dres / cap_d)
                .max(gap / cap_g)
                .max(comp_max / tol_gap)
                .max(true_comp / tol_true_comp);
            let stash = |c: &mut Option<RelCandidate>| {
                *c = Some(RelCandidate {
                    x: x.clone(),
                    y: y.clone(),
                    z: z.clone(),
                    s: s.clone(),
                    tau,
                    kappa,
                    worst,
                    record: QpIterate {
                        iter: it,
                        objective: obj_hat,
                        primal_infeasibility: pres,
                        dual_infeasibility: dres,
                        mu,
                        alpha_primal: 0.0,
                        alpha_dual: 0.0,
                    },
                });
            };
            // gh#984 review: a candidate must satisfy the complementarity half
            // (`comp_ok`) too. Stashing on `loose_ok` alone kept an iterate
            // whose largest product `s_i z_i` was above `tol` and later
            // returned it as `Optimal` -- exactly the item-3 point the
            // complementarity test was added to refuse.
            let candidate_ok = loose_ok && comp_ok;
            match (&rel_candidate, candidate_ok) {
                (None, true) => stash(&mut rel_candidate),
                // Still relatively converged and still improving by at least
                // 2x: keep going, holding the better point.
                (Some(c), true) if worst <= 0.5 * c.worst => stash(&mut rel_candidate),
                // Stalled at the floor, or the relative certificate lapsed:
                // the stash is what the old rule would have returned.
                (Some(_), _) => {
                    restore_candidate(
                        &mut rel_candidate,
                        &mut x,
                        &mut y,
                        &mut z,
                        &mut s,
                        &mut tau,
                        &mut kappa,
                        opts.collect_iterates.then_some(&mut trace),
                    );
                    status = QpStatus::Optimal;
                    break;
                }
                (None, false) => {}
            }
        }
        if converged {
            status = QpStatus::Optimal;
            // Terminal record at the converged iterate (no step taken).
            if opts.collect_iterates {
                trace.push(QpIterate {
                    iter: it,
                    objective: obj_hat,
                    primal_infeasibility: pres,
                    dual_infeasibility: dres,
                    mu,
                    alpha_primal: 0.0,
                    alpha_dual: 0.0,
                });
            }
            break;
        }

        if !orthant_only {
            let rel = pres_rel
                .max(dres_rel)
                .max(gap_rel)
                .max(comp_sum / (1.0 + scale_g));
            let band = crate::qp::reduced_accuracy_band(opts.tol);
            if rel < CONIC_STALL_GAIN * best_rel {
                best_rel = rel;
                since_best = 0;
                if rel < band {
                    best = Some(RelCandidate {
                        x: x.clone(),
                        y: y.clone(),
                        z: z.clone(),
                        s: s.clone(),
                        tau,
                        kappa,
                        worst: rel,
                        record: QpIterate {
                            iter: it,
                            objective: obj_hat,
                            primal_infeasibility: pres,
                            dual_infeasibility: dres,
                            mu,
                            alpha_primal: 0.0,
                            alpha_dual: 0.0,
                        },
                    });
                }
            } else {
                since_best += 1;
            }
            if let Some(b) = best.as_ref().filter(|_| since_best >= CONIC_STALL_ITERS) {
                // `pres` has the slack's own drift in it. Where that is what
                // stalled, the point can have gone on getting better.
                let error = |x: &[f64], y: &[f64], z: &[f64], tau| {
                    true_kkt_error(prob, cone, x, y, z, tau).unwrap_or(f64::INFINITY)
                };
                if error(&b.x, &b.y, &b.z, b.tau) < error(&x, &y, &z, tau) {
                    restore_candidate(
                        &mut best,
                        &mut x,
                        &mut y,
                        &mut z,
                        &mut s,
                        &mut tau,
                        &mut kappa,
                        opts.collect_iterates.then_some(&mut trace),
                    );
                }
                // What the point is good for is settled below.
                status = QpStatus::NumericalFailure;
                break;
            }
        }

        // --- infeasibility (the embedding drives the iterate onto the
        // Farkas/recession ray as τ → 0; the same verified relative checks
        // as the direct driver apply to the homogeneous (x, y, z)). ---
        //
        // The trigger is the ratio discriminant κ ≫ τ — see
        // [`on_infeasibility_ray`]. Concretely POWELL20 (‖x*‖ ~ 1e7): once τ
        // collapses far enough that the homogeneous Farkas residual
        // ‖Aᵀy+Gᵀz‖ = τ·‖Px̂+c‖ slips under `FARKAS_RESID_TOL` (~iter 33), κ has
        // collapsed with it (κ/τ ~ 1e-9), so the gate stays shut.
        if on_infeasibility_ray(tau, kappa) {
            if let Some(st) = detect_infeasibility_cone(prob, &x, &y, &z, opts, cone) {
                status = st;
                break;
            }
        }

        // --- adaptive static regularization δ ---
        // The static δ added to the KKT diagonal biases the *step*, flooring
        // the un-homogenized residual at ~δ·‖(x̂,ŷ,ẑ)‖ (x̂ = x/τ, …) — see the
        // `δ·‖dy‖` floor noted on `QpOptions::reg`. On large-dual problems
        // (the LISWET cluster: ‖ŷ‖ ~ 1e4) a fixed δ = 1e-10 floors that
        // residual at ~1e-6 ≫ `tol`, so the solve plateaus and runs to
        // `max_iter`. Scale δ down by the current iterate norm so the floor
        // tracks ~`tol` regardless of dual scale, but never below `REG_MIN`
        // (keeps the reduced KKT quasi-definite). Well-scaled problems
        // (‖iterate‖ ~ 1) are untouched: `tol/scale ≥ opts.reg`, so the `min`
        // keeps the configured δ.
        //
        // gh#1000 (I.D): the floor is sized by the smaller of `tol` and
        // `tol_gap`. The slack-block δ also decouples the internal slack from
        // the row's true slack `h − Gx` by `~δ`, and that error times `ẑ` is
        // complementarity, judged against `tol_gap` (objective units), not
        // `tol`. The battery QP (`‖x̂‖ = 190`, `ẑ = 72`, `tol_gap = tol/16`)
        // held a `5.3e-11` δ, a true product of `1.4e-9`, and ended
        // `optimal_inaccurate` at the default `tol`.
        let iterate_scale = (inf_norm(&x).max(inf_norm(&y)).max(inf_norm(&z)) / tau).max(1.0);
        let base_reg = (opts.tol.min(tol_gap) / iterate_scale)
            .min(opts.reg)
            .max(REG_MIN);

        // --- refactor M with the current cone scaling + dynamic regularization ---
        // Factor at the small static δ; if the factorization is singular, or
        // the constant-direction solve cannot be refined below DYN_REG_RES_TOL
        // (the KKT is numerically singular on the degenerate face), raise δ on
        // the (z,z) block and refactor — bounded, and reset to `base_reg` next
        // iteration. The constant direction `p: M p = (−c, b, h)` doubles as
        // the conditioning probe: it is solved here inside the loop so its
        // refinement residual gates the bump.
        let mut reg_eff = base_reg;
        // δ_c on the (y,y) equality-multiplier block. `build` freezes (y,y) at
        // the static `opts.reg`; we override it each iteration, starting from a
        // moderate μ-scaled base (Ipopt's `1e-8·μ^0.25`) and escalating on
        // wrong inertia / singularity (see `DELTA_C_INIT` & co.). The (z,z)
        // slack block keeps `reg_eff`, whose iterate-norm scaling is correct
        // for full-rank large-dual problems (LISWET).
        let mut delta_c = crate::ipm::adaptive_eq_reg(mu, reg_static);
        // δ_w on the (x,x) primal block. Starts at the static `opts.reg` — no
        // change from the previous behaviour on a healthy iterate — and is
        // escalated below only when the factorization reports a defect.
        let mut delta_w = reg_static;
        // Correct KKT inertia has one negative eigenvalue per equality and per
        // inequality row; the SOC auxiliary variables contribute positives
        // only. Too few negatives ⇒ the factor is an indefinite saddle.
        // Rows eliminated from the factored matrix each take one negative
        // eigenvalue with them (Haynsworth; see `RowElim`), so the reduced
        // factor is held to the full count less those (gh#1243).
        let expected_neg = (m_eq + m_ineq - kkt.n_eliminated()) as Index;
        let mut tries = 0usize;
        let mut factored = false;
        let mut out_of_time = false;
        // Set when the column-eliminated factor could not carry this
        // iteration: switch to the augmented system before escalating
        // anything, since the defect may be the reduction's own (it squares
        // the conditioning of `A`) and every escalation biases the step.
        let mut abandon_reduction = false;
        loop {
            // Each retry below is a full refactorization, and the loop is not
            // otherwise interruptible: on ns1116954 one iteration ran four
            // ~22 s factorizations past a deadline crossed after the first.
            // The iterate has not moved yet, so stopping here returns exactly
            // the point the top-of-loop deadline check would have returned
            // one iteration later.
            if (tries > 0 || abandon_reduction) && crate::deadline::expired() {
                out_of_time = true;
                break;
            }
            if std::mem::take(&mut abandon_reduction) {
                #[cfg(test)]
                crate::kkt_reduce::USED.with(|u| u.set((u.get().0, u.get().1 + 1)));
                // Seeded and then refactored, exactly as a solve that never
                // reduced: a singular matrix at these values then reaches the
                // ladder below instead of failing the analysis.
                let seed = augmented_seed.take().unwrap_or_default();
                match kkt.factorization(seed, make_backend()) {
                    Ok(f) => fact = KktFactor::Augmented(f),
                    Err(_) => break, // factored stays false → breakdown below
                }
            }
            kkt.update_blocks(cone, &s, &z, reg_eff, &mut kkt_vals);
            kkt.update_eq_reg(delta_c, &mut kkt_vals);
            kkt.update_primal_reg(delta_w, &mut kkt_vals);

            // Escalation budget (tries + per-block ceilings) and the bump that
            // raises δ_c (equality/Jacobian reg) and the (z,z) reg together.
            // `macro` would be cleaner, but inlined to keep the borrow trivial.
            let budget = tries < INERTIA_MAX_TRIES
                && (delta_c < DELTA_C_MAX || reg_eff < DYN_REG_MAX || delta_w < DELTA_W_MAX);

            match fact.refactor(&kkt, &mut kkt_vals) {
                Err(_) if fact.is_reduced() => {
                    abandon_reduction = true;
                    continue;
                }
                Err(_) => {
                    // Singular factorization: rank-deficient KKT. Escalate.
                    if budget {
                        // Staged ladder: δ_w answers wrong inertia (Ipopt
                        // Algorithm IC). Only once δ_w has saturated without
                        // curing it does the defect look like something other
                        // than a (x,x) rank loss, and the older δ_c / (z,z)
                        // knobs take over. Bumping all three together drags
                        // δ_c up on iterates that never needed it — the gh
                        // #218 ratchet — which costs cq5 and maros their
                        // Optimal verdict.
                        if dw_exhausted || delta_w >= DELTA_W_MAX {
                            dw_exhausted = true;
                            delta_c = (delta_c.max(DELTA_C_INIT) * DELTA_C_FACTOR).min(DELTA_C_MAX);
                            reg_eff = (reg_eff * DYN_REG_FACTOR).min(DYN_REG_MAX);
                        } else {
                            delta_w = (delta_w.max(DELTA_W_INIT) * DELTA_W_FACTOR).min(DELTA_W_MAX);
                        }
                        tries += 1;
                        continue;
                    }
                    break; // factored stays false → breakdown below
                }
                Ok(()) => {
                    // Inertia check: a rank-deficient equality Jacobian factors
                    // without error but with too few negative eigenvalues — a
                    // saddle direction. Escalate δ_c until the inertia is right.
                    let wrong_inertia =
                        matches!(fact.number_of_neg_evals(), Some(n) if n < expected_neg);
                    if wrong_inertia && fact.is_reduced() {
                        abandon_reduction = true;
                        continue;
                    }
                    if wrong_inertia && budget {
                        // Staged ladder: δ_w answers wrong inertia (Ipopt
                        // Algorithm IC). Only once δ_w has saturated without
                        // curing it does the defect look like something other
                        // than a (x,x) rank loss, and the older δ_c / (z,z)
                        // knobs take over. Bumping all three together drags
                        // δ_c up on iterates that never needed it — the gh
                        // #218 ratchet — which costs cq5 and maros their
                        // Optimal verdict.
                        if dw_exhausted || delta_w >= DELTA_W_MAX {
                            dw_exhausted = true;
                            delta_c = (delta_c.max(DELTA_C_INIT) * DELTA_C_FACTOR).min(DELTA_C_MAX);
                            reg_eff = (reg_eff * DYN_REG_FACTOR).min(DYN_REG_MAX);
                        } else {
                            delta_w = (delta_w.max(DELTA_W_INIT) * DELTA_W_FACTOR).min(DELTA_W_MAX);
                        }
                        tries += 1;
                        continue;
                    }
                }
            }

            build_rhs(&prob.c, &neg_b, &neg_h, &zeros_m, n, m_eq, m_ineq, &mut rhs);
            let res_p = match solve_refined(
                &mut fact, &kkt, &kkt_vals, &mut rhs, &mut ir_b, &mut ir_r, &mut ir_d,
            ) {
                Ok(res) => res,
                Err(_) if fact.is_reduced() => f64::INFINITY,
                Err(_) => break, // factored stays false → breakdown below
            };
            if fact.is_reduced() && !(res_p <= DYN_REG_RES_TOL) {
                abandon_reduction = true;
                continue;
            }
            // An un-refinable solve means the *scaling* has gone ill-conditioned,
            // so bump the `(z,z)` dynamic regularization — and deliberately NOT
            // `δ_c`. `δ_c` regularizes the equality block; escalating it here
            // treats a cone-conditioning symptom as an equality-Jacobian rank
            // defect, and it is actively harmful. The KKT is inherently
            // ill-conditioned in the μ→0 endgame (the NT scaling's condition
            // number blows up by design), so this branch fires there on healthy
            // solves and used to ratchet `δ_c` all the way to `DELTA_C_MAX`
            // = 1e-1. That biases the equality residual by ~`δ_c·‖dy‖`, which
            // floors `pres` permanently.
            //
            // gh #218 order 3: at the iteration before the escalation the solve
            // stood at `pres` 8.6e-9 ✓, `dres` 1.2e-10 ✓, `gap` 1.7e-8 — one
            // step from converging. The escalation pushed `pres` to 2.7e-8 and
            // it never recovered, ending `OptimalInaccurate` instead of
            // `Optimal`. Inertia was correct at every single try throughout, so
            // nothing here was a rank defect.
            if res_p > DYN_REG_RES_TOL && tries < INERTIA_MAX_TRIES && reg_eff < DYN_REG_MAX {
                reg_eff = (reg_eff * DYN_REG_FACTOR).min(DYN_REG_MAX);
                tries += 1;
                continue;
            }
            factored = true;
            break;
        }
        if out_of_time {
            status = QpStatus::TimeLimit;
            break;
        }
        if !factored {
            status = QpStatus::NumericalFailure;
            break;
        }
        split_step(&rhs, n, m_eq, m_ineq, &mut p_x, &mut p_y, &mut p_z);
        // τ-row gradient g̃ = (c + (2/τ)Px, b, h) and the scalar Schur
        // denominator g̃ᵀp − κ/τ − xᵀPx/τ² (the last two terms are the τ/κ
        // ray and the quadratic coupling; both vanish for an LP).
        let two_over_tau = 2.0 / tau;
        let gtp = dot(&prob.c, &p_x)
            + two_over_tau * dot(&px_vec, &p_x)
            + dot(&prob.b, &p_y)
            + dot(&prob.h, &p_z);
        let denom = gtp - kappa / tau - xpx / (tau * tau);

        // === Predictor (affine, σ = 0) ===
        cone.comp_residual(&s, &z, 0.0, &mut r_c);
        cone.rhs_comp_term(&s, &z, &r_c, &mut comp);
        build_rhs(&rho_x, &rho_y, &rho_z, &comp, n, m_eq, m_ineq, &mut rhs);
        if solve_refined(
            &mut fact, &kkt, &kkt_vals, &mut rhs, &mut ir_b, &mut ir_r, &mut ir_d,
        )
        .is_err()
        {
            status = QpStatus::NumericalFailure;
            break;
        }
        split_step(&rhs, n, m_eq, m_ineq, &mut dx, &mut dy, &mut dz);
        let gtq = dot(&prob.c, &dx)
            + two_over_tau * dot(&px_vec, &dx)
            + dot(&prob.b, &dy)
            + dot(&prob.h, &dz);
        // Δτ = [−ρ_τ − g̃ᵀq − (σμ − τκ)/τ] / denom; predictor σμ = 0,
        // so −(0 − τκ)/τ = +κ.
        let dtau_aff = (-rho_tau - gtq + kappa) / denom;
        // Full affine directions dw = q + Δτ·p (only dz needed downstream).
        for i in 0..m_ineq {
            dz_aff[i] = dz[i] + dtau_aff * p_z[i];
        }
        let dkappa_aff = (-tau * kappa - kappa * dtau_aff) / tau;
        cone.recover_ds(&s, &z, &r_c, &dz_aff, &mut ds_aff);

        // Affine step length over the cone and the τ/κ rays.
        let mut alpha_aff =
            ray_step(tau, dtau_aff, opts.tau).min(ray_step(kappa, dkappa_aff, opts.tau));
        if m_ineq > 0 {
            alpha_aff = alpha_aff
                .min(cone.max_step(&s, &ds_aff, opts.tau))
                .min(cone.max_step(&z, &dz_aff, opts.tau));
        }
        // μ_aff and Mehrotra centering σ = (μ_aff/μ)³.
        let mut dot_aff = (tau + alpha_aff * dtau_aff) * (kappa + alpha_aff * dkappa_aff);
        for i in 0..m_ineq {
            dot_aff += (s[i] + alpha_aff * ds_aff[i]) * (z[i] + alpha_aff * dz_aff[i]);
        }
        let mu_aff = dot_aff / (degree as f64 + 1.0);
        let mut sigma = if mu > 0.0 { (mu_aff / mu).powi(3) } else { 0.0 };

        // === Corrector (centered target + second-order term) ===
        // Recomputed under an escalating σ when the resulting step collapses —
        // see `CENTERING_MIN_STEP`. Each retry is one extra back-solve through
        // the factorization already in hand, and a healthy iteration (the
        // overwhelming majority) clears the threshold on the first pass and
        // never enters the ladder.
        let mut dtau = 0.0;
        let mut dkappa = 0.0;
        let mut alpha = 0.0;
        let mut centering_tries = 0usize;
        let mut solve_failed = false;
        loop {
            let sigma_mu = sigma * mu;
            cone.comp_residual_corrector(&s, &z, &ds_aff, &dz_aff, sigma_mu, &mut r_c);
            cone.rhs_comp_term(&s, &z, &r_c, &mut comp);
            build_rhs(&rho_x, &rho_y, &rho_z, &comp, n, m_eq, m_ineq, &mut rhs);
            if solve_refined(
                &mut fact, &kkt, &kkt_vals, &mut rhs, &mut ir_b, &mut ir_r, &mut ir_d,
            )
            .is_err()
            {
                solve_failed = true;
                break;
            }
            split_step(&rhs, n, m_eq, m_ineq, &mut dx, &mut dy, &mut dz);
            let gtq = dot(&prob.c, &dx)
                + two_over_tau * dot(&px_vec, &dx)
                + dot(&prob.b, &dy)
                + dot(&prob.h, &dz);
            // τκ corrector residual: τκ + Δτ_aff·Δκ_aff (target σμ).
            let r_tk = tau * kappa + dtau_aff * dkappa_aff;
            dtau = (-rho_tau - gtq - (sigma_mu - r_tk) / tau) / denom;
            // Combine: dw = q + Δτ·p.
            for i in 0..n {
                dx[i] += dtau * p_x[i];
            }
            for i in 0..m_eq {
                dy[i] += dtau * p_y[i];
            }
            for i in 0..m_ineq {
                dz[i] += dtau * p_z[i];
            }
            dkappa = (sigma_mu - r_tk - kappa * dtau) / tau;
            cone.recover_ds(&s, &z, &r_c, &dz, &mut ds);

            // Single fraction-to-boundary step (HSDE is primal/dual-symmetric).
            // A *separate* primal/dual step is unsound here: τ couples both
            // residuals (ρ_x carries `cτ` + `Px`, ρ_y carries `bτ`), so stepping
            // the primal block (x, s, τ) and dual block (y, z, κ) by different
            // amounts leaves a dual-infeasibility residual ∝ (α_p − α_d) — on the
            // degenerate NETLIB GEN family (α_p ≫ α_d) that blows ρ_x up from
            // ~1e-8 to ~5e-2. The symmetric step keeps the embedding's clean
            // (1−α) residual decrease.
            alpha = ray_step(tau, dtau, opts.tau).min(ray_step(kappa, dkappa, opts.tau));
            if m_ineq > 0 {
                alpha = alpha
                    .min(cone.max_step(&s, &ds, opts.tau))
                    .min(cone.max_step(&z, &dz, opts.tau));
            }

            if alpha >= CENTERING_MIN_STEP
                || centering_tries >= CENTERING_MAX_TRIES
                || sigma >= CENTERING_SIGMA_MAX
            {
                break;
            }
            centering_tries += 1;
            sigma = (sigma * CENTERING_FACTOR).clamp(CENTERING_SIGMA_FLOOR, CENTERING_SIGMA_MAX);
        }
        if solve_failed {
            status = QpStatus::NumericalFailure;
            break;
        }

        // === Gondzio multiple centrality correctors ===
        // Restricted to the pure nonnegative orthant: the complementarity
        // product s∘z is then elementwise, so we can box-project it directly.
        // Each pass forms a trial step enlarged by GONDZIO_DELTA, projects the
        // resulting complementarity products into the centrality band
        // [β_lo·μ, β_hi·μ], solves a *corrector* system through the existing
        // factor (zero linear residual, only the re-centered complementarity
        // RHS), and accepts the extra direction only if it lengthens the step
        // by at least GONDZIO_GAMMA·GONDZIO_DELTA — otherwise the loop stops.
        if opts.gondzio_max_corr > 0 && cone.is_orthant() && m_ineq > 0 && mu > 0.0 {
            let band = correctors::Band::around(mu);
            tally.iters += 1;
            for _ in 0..opts.gondzio_max_corr {
                let a_trial = correctors::trial_step(alpha);
                // Cone complementarity targets: project the trial products into
                // the band; r_c holds the deviation ṽ − t so that recover_ds
                // yields a correction with z∘cds + s∘cdz = t − ṽ. The step is
                // symmetric here, so the same trial length scales both blocks.
                let active = correctors::project_products(
                    band,
                    (&s, &ds),
                    (&z, &dz),
                    (a_trial, a_trial),
                    &mut r_c[..m_ineq],
                );
                // τ/κ complementarity target (same band).
                let v_tk = (tau + a_trial * dtau) * (kappa + a_trial * dkappa);
                let t_tk = band.project(v_tk);
                if !active && (v_tk - t_tk) == 0.0 {
                    break;
                }
                // Corrector system: zero linear residual, complementarity RHS
                // only. Solve through the existing factor with refinement.
                cone.rhs_comp_term(&s, &z, &r_c, &mut comp);
                build_rhs(
                    &zeros_n, &zeros_meq, &zeros_m, &comp, n, m_eq, m_ineq, &mut rhs,
                );
                if solve_refined(
                    &mut fact, &kkt, &kkt_vals, &mut rhs, &mut ir_b, &mut ir_r, &mut ir_d,
                )
                .is_err()
                {
                    break;
                }
                split_step(&rhs, n, m_eq, m_ineq, &mut cdx, &mut cdy, &mut cdz);
                // τ-row Schur solve for the corrector (rho_tau = 0).
                let gtq_c = dot(&prob.c, &cdx)
                    + two_over_tau * dot(&px_vec, &cdx)
                    + dot(&prob.b, &cdy)
                    + dot(&prob.h, &cdz);
                let dtau_c = (-gtq_c - (t_tk - v_tk) / tau) / denom;
                for i in 0..n {
                    cdx[i] += dtau_c * p_x[i];
                }
                for i in 0..m_eq {
                    cdy[i] += dtau_c * p_y[i];
                }
                for i in 0..m_ineq {
                    cdz[i] += dtau_c * p_z[i];
                }
                let dkappa_c = (t_tk - v_tk - kappa * dtau_c) / tau;
                cone.recover_ds(&s, &z, &r_c, &cdz, &mut cds);
                // Trial enlarged step and its fraction-to-boundary length.
                for i in 0..m_ineq {
                    step_s[i] = ds[i] + cds[i];
                    step_z[i] = dz[i] + cdz[i];
                }
                let a_new = ray_step(tau, dtau + dtau_c, opts.tau)
                    .min(ray_step(kappa, dkappa + dkappa_c, opts.tau))
                    .min(cone.max_step(&s, &step_s, opts.tau))
                    .min(cone.max_step(&z, &step_z, opts.tau));
                let keep = correctors::accepts(a_new, alpha);
                tally.record(keep, a_new - alpha);
                if keep {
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
                    dtau += dtau_c;
                    dkappa += dkappa_c;
                    alpha = a_new;
                } else {
                    break;
                }
            }
        }

        // Debugger checkpoint: the combined Newton direction and the single
        // symmetric step length are known but not yet applied (α reported
        // in both the primal and dual slots).
        // Stepping record: the residuals/μ/objective at the start of this
        // iteration, paired with the symmetric step length just computed.
        if opts.collect_iterates {
            trace.push(QpIterate {
                iter: it,
                objective: obj_hat,
                primal_infeasibility: pres,
                dual_infeasibility: dres,
                mu,
                alpha_primal: alpha,
                alpha_dual: alpha,
            });
        }

        if hook.is_some() {
            let mut st = ConvexDebugState {
                cp: Checkpoint::AfterSearchDirection,
                iter: it as i32,
                mu,
                pinf: pres,
                dinf: dres,
                res,
                obj: obj_hat,
                alpha: (alpha, alpha),
                x: &mut x,
                s: &mut s,
                y: &mut y,
                z: &mut z,
                dx: &dx,
                dy: &dy,
                dz: &dz,
                ds: &ds,
                tau: Some(&mut tau),
                kappa: Some(&mut kappa),
                status: None,
            };
            if fire(&mut hook, &mut st) == DebugAction::Stop {
                break;
            }
        }

        for i in 0..n {
            x[i] += alpha * dx[i];
        }
        for i in 0..m_eq {
            y[i] += alpha * dy[i];
        }
        for i in 0..m_ineq {
            s[i] += alpha * ds[i];
            z[i] += alpha * dz[i];
        }
        tau += alpha * dtau;
        kappa += alpha * dkappa;
        if crate::deadline::expired() {
            status = QpStatus::TimeLimit;
            break;
        }

        // Debugger checkpoint: the new homogeneous iterate is in place.
        if hook.is_some() {
            // Recompute the objective at the *new* point (`x`, `τ` just moved).
            let mut pxn = vec![0.0; n];
            prob.p_mul(&x, &mut pxn);
            let obj_hat = 0.5 * dot(&x, &pxn) / (tau * tau) + dot(&prob.c, &x) / tau;
            let mut st = ConvexDebugState {
                cp: Checkpoint::AfterStep,
                iter: it as i32,
                mu,
                pinf: pres,
                dinf: dres,
                res,
                obj: obj_hat,
                alpha: (alpha, alpha),
                x: &mut x,
                s: &mut s,
                y: &mut y,
                z: &mut z,
                dx: &dx,
                dy: &dy,
                dz: &dz,
                ds: &ds,
                tau: Some(&mut tau),
                kappa: Some(&mut kappa),
                status: None,
            };
            if fire(&mut hook, &mut st) == DebugAction::Stop {
                break;
            }
        }

        // gh#987: count the step just taken, so exhausting `max_iter` reports
        // `max_iter`, not `max_iter - 1`. Early exits break before this.
        iters = it + 1;
    }

    // gh#984: the loop was chasing an improvement on a relatively-converged
    // iterate and ended some other way (breakdown, iteration cap, a spurious
    // certificate). Hand back the stash: it is exactly what the relative rule
    // returned before it was asked to keep going.
    //
    // gh#984 review: only over a status that concluded nothing about the
    // problem -- `IterationLimit` or a `NumericalFailure` breakdown. A
    // certificate is a verdict of its own, and a `TimeLimit` is the caller's
    // budget running out: stamping `Optimal` over it turned a deadline into a
    // success. (Every stash now satisfies `comp_ok`, see above.)
    if matches!(
        status,
        QpStatus::IterationLimit | QpStatus::NumericalFailure
    ) && !crate::deadline::expired()
        && rel_candidate.is_some()
        && !crate::debug_stop::requested()
    {
        restore_candidate(
            &mut rel_candidate,
            &mut x,
            &mut y,
            &mut z,
            &mut s,
            &mut tau,
            &mut kappa,
            opts.collect_iterates.then_some(&mut trace),
        );
        status = QpStatus::Optimal;
    }

    // `!is_verdict`: the loop breaks with `Optimal` as soon as its convergence
    // test passes, and the deadline can cross during the un-homogenization and
    // verdict work below. A conclusion this solve actually reached outranks the
    // clock — see [`crate::ipm::mark_timed_out`].
    if crate::deadline::expired() && !crate::ipm::is_verdict(status) {
        status = QpStatus::TimeLimit;
    }

    // Un-homogenize: divide by τ to recover the original-space solution.
    let inv = if tau.abs() > 0.0 { 1.0 / tau } else { 1.0 };
    let mut x: Vec<f64> = x.iter().map(|v| v * inv).collect();
    let mut y: Vec<f64> = y.iter().map(|v| v * inv).collect();
    let mut z: Vec<f64> = z.iter().map(|v| v * inv).collect();
    // Objective ½xᵀPx + cᵀx.
    let mut px = vec![0.0; n];
    prob.p_mul(&x, &mut px);
    let obj = 0.5 * dot(&x, &px) + dot(&prob.c, &x);

    // VERDICT. The loop's convergence test reads the *homogeneous* residuals,
    // which carry the internal slack's consistency `Gx + s − hτ` alongside the
    // real KKT quantities. That term is bookkeeping — `s` is never returned —
    // and it floors out once `μ` reaches ~1e-16 and the NT scaling's condition
    // number explodes. So a solve can be optimal in every sense the caller can
    // observe while the surrogate refuses to certify it: on a feasible convex
    // QCQP `pres` bottomed at 1e-8, wandered back up to 1e-4, and the solve
    // ground on to a factorization breakdown while the iterate itself was
    // accurate to 1e-14 — reported as `InternalError` / exit 1 (pounce#209).
    //
    // So when the loop ends *without* a verdict of its own, ask the question
    // where it is actually defined: the true KKT error of the un-homogenized
    // point being returned, against this solve's own cones (see
    // [`true_kkt_error`], which is strictly stronger than the surrogate — it
    // also requires `ẑ ∈ K*`). Below `tol` that point satisfies the optimality
    // conditions and `Optimal` is the honest verdict; within
    // `reduced_accuracy_band` it is usable (`OptimalInaccurate`, deliberately
    // kept distinguishable from a clean convergence — code review 2026-06 M20);
    // beyond that the breakdown stands.
    //
    // This deliberately runs *after* the loop rather than as an extra
    // convergence test inside it. Breaking early on the certificate would stop
    // some solves sooner and hand back a less-polished iterate: on a degenerate
    // tangency (`min −x₁ s.t. ‖x‖ ≤ 1, x₀ ≥ 0`) the map from KKT residual to
    // `x`-error is a square root, so a residual of `tol` still leaves `x₀` off
    // by ~1e-4. Judging only at the end changes the verdict and never the
    // iterates. Costs a handful of matvecs, once, and only on a solve that
    // would otherwise have no answer.
    if matches!(
        status,
        QpStatus::NumericalFailure | QpStatus::IterationLimit | QpStatus::TimeLimit
    ) {
        // `x`/`y`/`z` are already un-homogenized above, hence `τ = 1`. Strictly
        // an upgrade: a point that fails both bands leaves the loop's own
        // verdict (breakdown, iteration limit, *or* cancellation) untouched.
        // `TimeLimit` qualifies for the same reason the other two do — it says
        // the loop stopped, not that the point it stopped on is unusable.
        status = match true_kkt_error(prob, cone, &x, &y, &z, 1.0) {
            Some(e) if e < opts.tol => QpStatus::Optimal,
            Some(e) if e < crate::qp::reduced_accuracy_band(opts.tol) => {
                QpStatus::OptimalInaccurate
            }
            _ => status,
        };
    }

    // Debugger post-mortem at the recovered (un-homogenized) solution. `s`
    // stays in its homogeneous scaling; `dx`/… are the last step.
    if hook.is_some() {
        let status_str = format!("{status:?}");
        let mut st = ConvexDebugState {
            cp: Checkpoint::Terminated,
            iter: iters as i32,
            mu: 0.0,
            pinf: 0.0,
            dinf: 0.0,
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
            tau: Some(&mut tau),
            kappa: Some(&mut kappa),
            status: Some(&status_str),
        };
        let _ = fire(&mut hook, &mut st);
    }

    tally.report("hsde", iters);
    crate::hsde_scalars::record(tau, kappa, iters);
    // Never hand back a success verdict without a usable solution (gh #222).
    let status = crate::ipm::demote_unusable(status, &x, obj);
    QpSolution {
        status,
        x,
        y,
        z,
        z_lb: vec![0.0; n],
        z_ub: vec![0.0; n],
        obj,
        iters,
        iterates: trace,
    }
}

fn failed(prob: &QpProblem) -> QpSolution {
    QpSolution {
        status: QpStatus::NumericalFailure,
        x: vec![0.0; prob.n],
        y: vec![0.0; prob.m_eq()],
        // Trivial dual: `z = 0` (the cone apex) is valid in every dual cone,
        // unlike the all-ones vector, which is not a member of an SOC of
        // dimension ≥ 3. Matches `ipm::failed_solution`.
        z: vec![0.0; prob.m_ineq()],
        z_lb: vec![0.0; prob.n],
        z_ub: vec![0.0; prob.n],
        obj: 0.0,
        iters: 0,
        iterates: Vec::new(),
    }
}

fn timed_out(prob: &QpProblem) -> QpSolution {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cones::ConeSpec;
    use crate::ipm::{solve_qp_ipm, solve_socp_ipm};
    use crate::qp::{QpProblem, Triplet};
    use pounce_feral::FeralSolverInterface;
    use pounce_linsol::SparseSymLinearSolverInterface;

    /// gh#689 regression: the gap's noise-floor excuse must read the true row
    /// slack, not the internal one. The numbers are the stopping iterate's on
    /// `scaled_feasible_a` (`tau = 4.5e-7`): a resolvable slack times a unit
    /// multiplier is counted, a slack inside its own rounding quantum is not.
    #[test]
    fn true_slack_complementarity_counts_resolvable_rows_only() {
        let tau = 4.5e-7;
        // Row 0: h = 1e5, Gx/tau = 1e5 - 5e-3 -> slack 5e-3, z/tau = 1.
        // Row 1: h = 1e9, Gx/tau = h exactly up to one ulp -> not resolvable.
        let h = [1e5, 1e9];
        let gx = [(1e5 - 5e-3) * tau, (1e9 + 1e-7) * tau];
        let z = [1.0 * tau, 1e3 * tau];
        let c = true_slack_complementarity(&h, &gx, &gx.map(f64::abs), &z, tau, 0.0);
        // Less its own noise, `2·k·|ẑ|·(|h| + |G||x̂|) = 5.7e-9` (gh#1180).
        assert!((c - 5e-3).abs() < 1e-8, "{c:e}");
        // Both inside the quantum: nothing to count.
        let gx_tight = [1e5 * tau, 1e9 * tau];
        assert_eq!(
            true_slack_complementarity(&h, &gx_tight, &gx_tight, &z, tau, 0.0),
            0.0
        );
        // A collapsed tau cannot certify anything.
        assert!(true_slack_complementarity(&h, &gx, &gx, &z, 0.0, 0.0).is_infinite());
        // gh#1180, POWELL20's shape: every row active at `ẑ = 1.37e11`,
        // terms `2e4`, true slack `5e-10` -- resolvable (quantum `2.8e-10`),
        // so the old gate counted all of `69` against `tol = 1e-8`. Its noise
        // is `2·k·ẑ·mag = 77`: nothing above it. Ten times the slack is.
        let (hp, zp) = ([-1.5], [1.37e11 * tau]);
        let gabs_p = [2e4 * tau];
        let gxp = [(-1.5 - 5e-10) * tau];
        assert_eq!(
            true_slack_complementarity(&hp, &gxp, &gabs_p, &zp, tau, 0.0),
            0.0
        );
        let gxp10 = [(-1.5 - 5e-9) * tau];
        assert!(true_slack_complementarity(&hp, &gxp10, &gabs_p, &zp, tau, 0.0) > 100.0);
        // gh#1000 (I.8): `h = 0`, `Gx` a cancellation of `1e3`-sized terms
        // that left `2e-13`. The terms, not `|Gx|`, set the quantum.
        let (h0, gx0, z0) = ([0.0], [-2e-13 * tau], [1.6e6 * tau]);
        assert!(true_slack_complementarity(&h0, &gx0, &gx0.map(f64::abs), &z0, tau, 0.0) > 0.0);
        assert_eq!(
            true_slack_complementarity(&h0, &gx0, &[2e3 * tau], &z0, tau, 0.0),
            0.0
        );
        // gh#1029: m1's bound row, `x̂_j = 3e-16` on a row whose terms are
        // all zero, times `ẑ = 1.5e8` reads `4.8e-8`; one ulp of a `2e9`
        // objective (`4.3e-7`) takes it off, and only that much: the
        // gh#1000 row above still reads its `3.2e-7` less a `1e-7` ulp.
        let (h1, gx1, z1) = ([0.0], [-3e-16 * tau], [1.5e8 * tau]);
        let ulp = f64::EPSILON * 2e9;
        assert!(true_slack_complementarity(&h1, &gx1, &gx1.map(f64::abs), &z1, tau, 0.0) > 4e-8);
        assert_eq!(
            true_slack_complementarity(&h1, &gx1, &gx1.map(f64::abs), &z1, tau, ulp),
            0.0
        );
        let c0 = true_slack_complementarity(&h0, &gx0, &gx0.map(f64::abs), &z0, tau, 1e-7);
        assert!((c0 - (3.2e-7 - 1e-7)).abs() < 1e-12, "{c0:e}");
    }

    /// gh#1023 / gh#1026: rows repeating one another up to sign and
    /// round-off are read at their summed multiplier, an equality among them
    /// not at all -- and rows that do not coincide, each with its own `z`.
    #[test]
    fn parallel_rows_merge_coincident_rows_only() {
        use crate::qp::{ParallelRows, Triplet};
        // Rows 0..3 share `x0 + 2 x1` up to sign: `≤ 1e-15`, `≥ 4e-15`
        // (written `−x0 − 2x1 ≤ −4e-15`), `≤ 3e-15` -- a conflict, `L > U`.
        // Row 3 is parallel but scaled (`2x0 + 4x1`), row 4 a different row:
        // neither is in the class. Rows 5, 6 are `x1 ≤ 0`, `−x1 ≤ 0`: a
        // column pinned at zero, as the loop sees one.
        let t = |row, col, val| Triplet { row, col, val };
        let prob = QpProblem {
            n: 2,
            p_lower: vec![],
            c: vec![0.0; 2],
            a: vec![],
            b: vec![],
            g: vec![
                t(0, 0, 1.0),
                t(0, 1, 2.0),
                t(1, 1, -2.0),
                t(1, 0, -1.0),
                t(2, 0, 1.0),
                t(2, 1, 2.0),
                t(3, 0, 2.0),
                t(3, 1, 4.0),
                t(4, 0, 1.0),
                t(5, 1, 1.0),
                t(6, 1, -1.0),
            ],
            h: vec![1e-15, -4e-15, 3e-15, -1.0, 0.0, 0.0, 0.0],
            lb: vec![],
            ub: vec![],
        };
        let z = [3.0, 1.0, 2.0, 5.0, 7.0, 9e8, 8e8];
        let slack = [2e-16, -1e-16, 1e-16, 1.0, 0.5, 1.6e-17, -1.6e-17];
        // Terms of size 1: round-off is `~6e-14`, so rows 0..3 coincide.
        let mag = [1.0; 7];
        let read = |p: &QpProblem, mag: &[f64]| {
            ParallelRows::new(p).complementarity_multipliers(&p.h, &z, &slack, mag)
        };
        // Both classes are equalities: nothing to read. Rows 3, 4 keep `z`.
        assert_eq!(read(&prob, &mag), [0.0, 0.0, 0.0, 5.0, 7.0, 0.0, 0.0]);
        // A conflict holds at any term size: row 2 sits inside `[U, L] =
        // [1e-15, 4e-15]`, where the best point leaves every row.
        assert_eq!(
            read(&prob, &[1e-17; 7]),
            [0.0, 0.0, 0.0, 5.0, 7.0, 0.0, 0.0]
        );
        // A consistent equality (`L == U`) is one too.
        let mut eq = prob.clone();
        eq.h[1] = -1e-15;
        assert_eq!(&read(&eq, &mag)[..3], &[0.0; 3]);
        // A range of real width (`g·x ∈ [−0.5, 1e-15]`): its split is
        // determined, so the `≥` row keeps its own `z`; the two coincident
        // `≤` rows are read at `3 + 2` on the one with least `|slack|`.
        let mut range = prob.clone();
        range.h[1] = 0.5;
        assert_eq!(&read(&range, &mag)[..3], &[0.0, 1.0, 5.0]);
        // A duplicate that does not coincide (`≤ 1`) is a row of its own.
        let mut loose = range.clone();
        loose.h[2] = 1.0;
        assert_eq!(&read(&loose, &mag)[..3], &[3.0, 1.0, 2.0]);
        // Coincidence is relative to the terms: at `1e-17` a `2e-15` spread
        // is not round-off, and the rows are read one by one.
        assert_eq!(&read(&range, &[1e-17; 7])[..3], &[3.0, 1.0, 2.0]);
    }

    fn backend() -> Box<dyn SparseSymLinearSolverInterface> {
        Box::new(FeralSolverInterface::new())
    }

    fn opts() -> QpOptions {
        QpOptions {
            max_iter: 200,
            ..QpOptions::default()
        }
    }

    #[test]
    fn zero_duration_is_authoritative_in_symmetric_hsde() {
        let prob = QpProblem {
            n: 1,
            p_lower: vec![],
            c: vec![1.0],
            a: vec![],
            b: vec![],
            g: vec![],
            h: vec![],
            lb: vec![],
            ub: vec![],
        };
        let cone = CompositeCone::single_nonneg(0);
        let mut o = opts();
        o.time_limit = Some(std::time::Duration::ZERO);
        let sol = crate::deadline::with_deadline(o.time_limit, || {
            solve_conic_hsde(&prob, &cone, &o, backend, None)
        });
        assert_eq!(sol.status, QpStatus::TimeLimit);
    }

    /// Solve the same (P=0) problem with the HSDE driver and the direct
    /// driver; assert both converge and agree on the primal.
    fn assert_agrees(prob: &QpProblem, specs: &[ConeSpec], tol: f64) -> QpSolution {
        let cone = CompositeCone::from_specs(specs);
        let hsde = solve_conic_hsde(prob, &cone, &opts(), backend, None);
        let direct = solve_socp_ipm(prob, specs, &opts(), backend);
        assert_eq!(hsde.status, QpStatus::Optimal, "HSDE not optimal");
        assert_eq!(direct.status, QpStatus::Optimal, "direct not optimal");
        assert_eq!(hsde.x.len(), direct.x.len());
        for i in 0..hsde.x.len() {
            assert!(
                (hsde.x[i] - direct.x[i]).abs() < tol,
                "x[{i}] HSDE {} vs direct {}",
                hsde.x[i],
                direct.x[i]
            );
        }
        hsde
    }

    /// LP with one inequality and a known vertex optimum.
    /// min −x0 − x1 s.t. x0+x1 ≤ 1, x ≥ 0  → obj −1 on the face x0+x1=1.
    #[test]
    fn lp_inequality_matches_direct() {
        // rows: x0+x1 ≤ 1 ; −x0 ≤ 0 ; −x1 ≤ 0  (all nonneg slacks)
        let prob = QpProblem {
            n: 2,
            p_lower: vec![],
            c: vec![-1.0, -1.0],
            a: vec![],
            b: vec![],
            g: vec![
                Triplet::new(0, 0, 1.0),
                Triplet::new(0, 1, 1.0),
                Triplet::new(1, 0, -1.0),
                Triplet::new(2, 1, -1.0),
            ],
            h: vec![1.0, 0.0, 0.0],
            lb: vec![],
            ub: vec![],
        };
        let sol = assert_agrees(&prob, &[ConeSpec::Nonneg(3)], 1e-6);
        assert!((sol.obj + 1.0).abs() < 1e-6, "obj {}", sol.obj);
        assert!((sol.x[0] + sol.x[1] - 1.0).abs() < 1e-6);
    }

    /// LP with an equality constraint: min cᵀx s.t. 1ᵀx = 1, x ≥ 0.
    /// min x0 + 2x1 s.t. x0+x1=1, x≥0  → x=(1,0), obj 1.
    #[test]
    fn lp_equality_matches_direct() {
        let prob = QpProblem {
            n: 2,
            p_lower: vec![],
            c: vec![1.0, 2.0],
            a: vec![Triplet::new(0, 0, 1.0), Triplet::new(0, 1, 1.0)],
            b: vec![1.0],
            g: vec![Triplet::new(0, 0, -1.0), Triplet::new(1, 1, -1.0)],
            h: vec![0.0, 0.0],
            lb: vec![],
            ub: vec![],
        };
        let sol = assert_agrees(&prob, &[ConeSpec::Nonneg(2)], 1e-6);
        assert!((sol.obj - 1.0).abs() < 1e-5, "obj {}", sol.obj);
        assert!(sol.x[0] > 0.99 && sol.x[1] < 1e-4, "x {:?}", sol.x);
    }

    /// SOCP norm minimization: min t s.t. (t, x−a) ∈ SOC(3).
    /// With G=−I, h=(0,−a0,−a1): optimum t=0, x=a.
    #[test]
    fn socp_norm_min_matches_direct() {
        let a = [2.0_f64, -1.0];
        let prob = QpProblem {
            n: 3,
            p_lower: vec![],
            c: vec![1.0, 0.0, 0.0],
            a: vec![],
            b: vec![],
            g: vec![
                Triplet::new(0, 0, -1.0),
                Triplet::new(1, 1, -1.0),
                Triplet::new(2, 2, -1.0),
            ],
            h: vec![0.0, -a[0], -a[1]],
            lb: vec![],
            ub: vec![],
        };
        let sol = assert_agrees(&prob, &[ConeSpec::SecondOrder(3)], 1e-5);
        assert!(sol.x[0].abs() < 1e-5, "t {}", sol.x[0]);
        assert!((sol.x[1] - a[0]).abs() < 1e-5 && (sol.x[2] - a[1]).abs() < 1e-5);
    }

    /// Mixed cone: a nonneg row and a second-order block together.
    /// min −x1 s.t. x1 ≤ 0.5 (nonneg), ‖x‖ ≤ 1 (soc (1,x0,x1)).
    #[test]
    fn socp_mixed_matches_direct() {
        let prob = QpProblem {
            n: 2,
            p_lower: vec![],
            c: vec![0.0, -1.0],
            a: vec![],
            b: vec![],
            g: vec![
                Triplet::new(0, 1, 1.0),  // nonneg: 0.5 − x1 ≥ 0
                Triplet::new(2, 0, -1.0), // soc s1 = x0
                Triplet::new(3, 1, -1.0), // soc s2 = x1
            ],
            h: vec![0.5, 1.0, 0.0, 0.0],
            lb: vec![],
            ub: vec![],
        };
        assert_agrees(
            &prob,
            &[ConeSpec::Nonneg(1), ConeSpec::SecondOrder(3)],
            1e-5,
        );
    }

    /// Equality-constrained QP with a closed-form optimum:
    /// min ½‖x‖² − pᵀx s.t. 1ᵀx = 1  →  x = p + (1 − Σp)/n.
    #[test]
    fn qp_equality_closed_form() {
        let p = [0.2_f64, 0.5, 0.1];
        let n = 3;
        let prob = QpProblem {
            n,
            p_lower: vec![
                Triplet::new(0, 0, 1.0),
                Triplet::new(1, 1, 1.0),
                Triplet::new(2, 2, 1.0),
            ],
            c: vec![-p[0], -p[1], -p[2]],
            a: vec![
                Triplet::new(0, 0, 1.0),
                Triplet::new(0, 1, 1.0),
                Triplet::new(0, 2, 1.0),
            ],
            b: vec![1.0],
            g: vec![],
            h: vec![],
            lb: vec![],
            ub: vec![],
        };
        let sol = assert_agrees(&prob, &[], 1e-6);
        let shift = (1.0 - p.iter().sum::<f64>()) / n as f64;
        for i in 0..n {
            assert!((sol.x[i] - (p[i] + shift)).abs() < 1e-6, "x {:?}", sol.x);
        }
    }

    /// Inequality QP with a known optimum:
    /// min ‖x‖² − 3x0 − 4x1 s.t. x0+x1 ≤ 1, x ≥ 0  →  x = (0.25, 0.75).
    #[test]
    fn qp_inequality_matches_direct() {
        let prob = QpProblem {
            n: 2,
            p_lower: vec![Triplet::new(0, 0, 2.0), Triplet::new(1, 1, 2.0)],
            c: vec![-3.0, -4.0],
            a: vec![],
            b: vec![],
            g: vec![
                Triplet::new(0, 0, 1.0),
                Triplet::new(0, 1, 1.0),
                Triplet::new(1, 0, -1.0),
                Triplet::new(2, 1, -1.0),
            ],
            h: vec![1.0, 0.0, 0.0],
            lb: vec![],
            ub: vec![],
        };
        let sol = assert_agrees(&prob, &[ConeSpec::Nonneg(3)], 1e-6);
        assert!((sol.x[0] - 0.25).abs() < 1e-5 && (sol.x[1] - 0.75).abs() < 1e-5);
        assert!((sol.obj + 3.125).abs() < 1e-5, "obj {}", sol.obj);
    }

    /// Quadratic objective *and* a second-order cone together (P in the
    /// (x,x) block, SOC scaling in the (z,z) block):
    /// min ‖x‖² − 3x0 − 4x1 s.t. ‖x‖ ≤ 1  (slack (1, x0, x1) ∈ SOC).
    #[test]
    fn qp_with_soc_matches_direct() {
        let prob = QpProblem {
            n: 2,
            p_lower: vec![Triplet::new(0, 0, 2.0), Triplet::new(1, 1, 2.0)],
            c: vec![-3.0, -4.0],
            a: vec![],
            b: vec![],
            g: vec![Triplet::new(1, 0, -1.0), Triplet::new(2, 1, -1.0)],
            h: vec![1.0, 0.0, 0.0],
            lb: vec![],
            ub: vec![],
        };
        let sol = assert_agrees(&prob, &[ConeSpec::SecondOrder(3)], 1e-5);
        // Constraint active: the optimum lies on the unit ball.
        assert!(
            (sol.x[0].hypot(sol.x[1]) - 1.0).abs() < 1e-5,
            "x {:?}",
            sol.x
        );
    }

    /// The infeasibility-ray discriminant must key off the *ratio* κ/τ, not a
    /// bare `τ < ε` floor. Pins the exact `(τ, κ)` iterates POWELL20 produces:
    /// the early iterates where κ genuinely dominates (κ/τ ≫ 100) are on the
    /// ray; the collapsed-τ late iterate (κ/τ ~ 1e-9) — where the prior
    /// `κ.max(1.0)` floor wrongly fired and declared the feasible QP
    /// infeasible — must NOT be. (See `on_infeasibility_ray`.)
    #[test]
    fn infeasibility_ray_discriminant_is_ratio_not_floor() {
        // POWELL20 late iterate (it=33): τ=9.95e-15, κ=1.15e-23 ⇒ κ/τ ~ 1e-9.
        // Feasible-degenerate: both collapsing, κ does NOT dominate. The old
        // `τ < 1e-2·κ.max(1.0)` = `τ < 1e-2` floor fired here — the bug.
        assert!(
            !on_infeasibility_ray(9.95e-15, 1.15e-23),
            "feasible collapsed-τ iterate (κ ≪ τ) must not be flagged as a ray"
        );
        // POWELL20 early iterate (it=9): τ=1.1e-11, κ=0.637 ⇒ κ/τ ~ 6e10.
        // κ genuinely dominates — on the ray (the FARKAS_RESID_TOL residual
        // gate then rejects the still-too-large certificate, as it should).
        assert!(
            on_infeasibility_ray(1.1e-11, 0.637),
            "κ ≫ τ is the infeasibility-ray signature and must be flagged"
        );
        // A genuine small-certificate infeasible iterate: κ/τ = 1e6 > 100.
        assert!(on_infeasibility_ray(1e-9, 1e-3));
        // Boundary: κ/τ exactly 100 is not yet dominant (strict `>` after the
        // 1e-2 factor); κ/τ = 1000 is.
        assert!(!on_infeasibility_ray(1.0, 100.0));
        assert!(on_infeasibility_ray(1.0, 1000.0));
        // A converged feasible solve (τ → τ* > 0, κ → 0) is never a ray.
        assert!(!on_infeasibility_ray(0.8, 1e-12));
    }

    /// The scale-relative stopping test may only relax the absolute one once
    /// `tol`-level absolute accuracy is unreachable (`max_scale·ε > tol`). Pins
    /// the two regimes measured across the QP set: every bound-tightening
    /// presolve instance (scale ≲ 30, where postsolve dual re-attribution would
    /// otherwise amplify a relaxed reduced-problem residual) stays on the tight
    /// absolute test; the large-data cluster (POWELL20/QFORPLAN/QSHELL/BOYD at
    /// scale 7e9–4e12, whose absolute residuals floor far above `tol`) gets the
    /// relative certificate. (See `relative_stop_permitted`.)
    #[test]
    fn relative_stop_gated_on_unreachable_absolute_accuracy() {
        let tol = 1e-8;
        // Presolve-regime scales (measured at the stopping iterate): the gate
        // must stay shut so the absolute test governs.
        assert!(
            !relative_stop_permitted(32.0, tol),
            "scale 32 must use absolute"
        );
        assert!(
            !relative_stop_permitted(2.489e3, tol),
            "LISWET1 scale (reaches absolute tol) must use absolute"
        );
        // Large-data cluster scales (measured): the gate must open.
        assert!(
            relative_stop_permitted(7.457e9, tol),
            "QFORPLAN scale (smallest of the cluster) must permit relative"
        );
        assert!(relative_stop_permitted(5.209e10, tol), "POWELL20 scale");
        assert!(relative_stop_permitted(3.750e12, tol), "BOYD1 scale");
        // Crossover is `tol/ε`: just below stays absolute, just above goes
        // relative — and it tracks `tol` (a tighter tol opens the gate sooner).
        let crossover = tol / f64::EPSILON;
        assert!(!relative_stop_permitted(0.5 * crossover, tol));
        assert!(relative_stop_permitted(2.0 * crossover, tol));
        assert!(
            relative_stop_permitted(0.5 * crossover, 1e-10),
            "tighter tol lowers the crossover"
        );
    }

    /// Primal-infeasible LP: x ≥ 2 and x ≤ 1.
    #[test]
    fn detects_primal_infeasible() {
        let prob = QpProblem {
            n: 1,
            p_lower: vec![],
            c: vec![1.0],
            a: vec![],
            b: vec![],
            g: vec![Triplet::new(0, 0, -1.0), Triplet::new(1, 0, 1.0)],
            h: vec![-2.0, 1.0], // −x ≤ −2 (x≥2) ; x ≤ 1
            lb: vec![],
            ub: vec![],
        };
        let cone = CompositeCone::from_specs(&[ConeSpec::Nonneg(2)]);
        let sol = solve_conic_hsde(&prob, &cone, &opts(), backend, None);
        assert_eq!(sol.status, QpStatus::PrimalInfeasible);
    }

    /// The `use_hsde` flag routes a bound-constrained QP through the
    /// embedding via the *public* entry point (exercising bound expansion
    /// into cone rows and the z_lb/z_ub split on the way back). The result
    /// must match the default driver.
    #[test]
    fn flag_routes_through_public_entry_with_bounds() {
        // min ‖x‖² − 3x0 − 4x1 s.t. x0+x1 ≤ 1, 0 ≤ x ≤ 1.
        let prob = QpProblem {
            n: 2,
            p_lower: vec![Triplet::new(0, 0, 2.0), Triplet::new(1, 1, 2.0)],
            c: vec![-3.0, -4.0],
            a: vec![],
            b: vec![],
            g: vec![Triplet::new(0, 0, 1.0), Triplet::new(0, 1, 1.0)],
            h: vec![1.0],
            lb: vec![0.0, 0.0],
            ub: vec![1.0, 1.0],
        };
        let direct = solve_qp_ipm(&prob, &opts(), backend);
        let hsde_opts = QpOptions {
            use_hsde: true,
            ..opts()
        };
        let hsde = solve_qp_ipm(&prob, &hsde_opts, backend);
        assert_eq!(direct.status, QpStatus::Optimal);
        assert_eq!(hsde.status, QpStatus::Optimal);
        for i in 0..2 {
            assert!(
                (direct.x[i] - hsde.x[i]).abs() < 1e-5,
                "x[{i}] direct {} vs hsde {}",
                direct.x[i],
                hsde.x[i]
            );
            // Bound multipliers must survive the round-trip split.
            assert!((direct.z_lb[i] - hsde.z_lb[i]).abs() < 1e-5);
            assert!((direct.z_ub[i] - hsde.z_ub[i]).abs() < 1e-5);
        }
        assert!((direct.x[0] - 0.25).abs() < 1e-5 && (direct.x[1] - 0.75).abs() < 1e-5);
    }

    /// Dual-infeasible / unbounded LP: min −x s.t. x ≥ 0 (no upper bound).
    #[test]
    fn detects_dual_infeasible() {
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
        let cone = CompositeCone::from_specs(&[ConeSpec::Nonneg(1)]);
        let sol = solve_conic_hsde(&prob, &cone, &opts(), backend, None);
        assert_eq!(sol.status, QpStatus::DualInfeasible);
    }

    /// SDP `max λ s.t. M − λI ⪰ 0` ⇒ `λ = λ_min(M)`. Diagonal `M = diag(2,5)`
    /// (λ_min = 2): the PSD slack `s = svec(M − λI)` exercises the dense
    /// `(z,z)` block on a diagonal matrix. Solved through the public conic
    /// entry `solve_socp_ipm` with a `Psd(2)` cone.
    #[test]
    fn psd_min_eigenvalue_diagonal() {
        // x = (λ); minimize −λ. G·x places λ on the diagonal svec entries
        // (positions 0 and 2 for a 2×2), h = svec(M), s = svec(M − λI) ⪰ 0.
        let prob = QpProblem {
            n: 1,
            p_lower: vec![],
            c: vec![-1.0],
            a: vec![],
            b: vec![],
            g: vec![Triplet::new(0, 0, 1.0), Triplet::new(2, 0, 1.0)],
            h: vec![2.0, 0.0, 5.0], // svec(diag(2,5))
            lb: vec![],
            ub: vec![],
        };
        let sol = solve_socp_ipm(&prob, &[ConeSpec::Psd(2)], &opts(), backend);
        assert_eq!(sol.status, QpStatus::Optimal, "{:?}", sol.status);
        assert!((sol.x[0] - 2.0).abs() < 1e-5, "λ = {}", sol.x[0]);
        assert!((sol.obj + 2.0).abs() < 1e-5, "obj = {}", sol.obj);
    }

    /// Same SDP with a **non-diagonal** `M = [[2,1],[1,2]]` (λ_min = 1), so
    /// the PSD slack has a nonzero off-diagonal — exercising the off-diagonal
    /// entries of the dense `W ⊗ₛ W` scaling block.
    #[test]
    fn psd_min_eigenvalue_offdiagonal() {
        let r2 = std::f64::consts::SQRT_2;
        let prob = QpProblem {
            n: 1,
            p_lower: vec![],
            c: vec![-1.0],
            a: vec![],
            b: vec![],
            g: vec![Triplet::new(0, 0, 1.0), Triplet::new(2, 0, 1.0)],
            h: vec![2.0, r2, 2.0], // svec([[2,1],[1,2]])
            lb: vec![],
            ub: vec![],
        };
        let sol = solve_socp_ipm(&prob, &[ConeSpec::Psd(2)], &opts(), backend);
        assert_eq!(sol.status, QpStatus::Optimal, "{:?}", sol.status);
        assert!((sol.x[0] - 1.0).abs() < 1e-5, "λ = {}", sol.x[0]);
        assert!((sol.obj + 1.0).abs() < 1e-5, "obj = {}", sol.obj);
    }

    /// A block-diagonal PSD cone (4×4 = two 2×2 blocks, no cross coupling)
    /// decomposes into two `Psd(2)` cones, dropping the structurally-zero
    /// cross rows. svec(4×4) indices: diag at k∈{0,4,7,9}; the within-block
    /// off-diagonals (1,0)=k1 and (3,2)=k8 are present; the cross entries
    /// k∈{2,3,5,6} are absent.
    #[test]
    fn psd_decompose_splits_block_diagonal() {
        use crate::ipm::decompose_psd;
        let prob = QpProblem {
            n: 1,
            p_lower: vec![],
            c: vec![0.0],
            a: vec![],
            b: vec![],
            g: vec![],
            h: vec![1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            lb: vec![],
            ub: vec![],
        };
        let (_p2, cones2, row_map) = decompose_psd(&prob, &[ConeSpec::Psd(4)]);
        assert_eq!(cones2, vec![ConeSpec::Psd(2), ConeSpec::Psd(2)]);
        assert_eq!(row_map, vec![0, 1, 4, 7, 8, 9]); // cross rows 2,3,5,6 dropped
    }

    /// A genuinely coupled PSD cone (a cross entry present) stays one block.
    #[test]
    fn psd_decompose_keeps_coupled() {
        use crate::ipm::decompose_psd;
        let prob = QpProblem {
            n: 1,
            p_lower: vec![],
            c: vec![0.0],
            a: vec![],
            b: vec![],
            // k=2 is the cross entry (2,0); making it present couples the blocks.
            h: vec![1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            g: vec![],
            lb: vec![],
            ub: vec![],
        };
        let (_p2, cones2, _) = decompose_psd(&prob, &[ConeSpec::Psd(4)]);
        assert_eq!(cones2, vec![ConeSpec::Psd(4)]);
    }

    /// End-to-end: a block-diagonal SDP declared as a single `Psd(4)` cone
    /// solves correctly through the auto-decomposition. `max λ s.t. M−λI⪰0`
    /// with `M = blkdiag([[2,1],[1,2]], [[4,1],[1,4]])` has
    /// `λ_min(M) = min(1, 3) = 1`. The decomposed cross rows get dual 0.
    #[test]
    fn psd_block_diagonal_solves_end_to_end() {
        let r2 = std::f64::consts::SQRT_2;
        // G column = svec(I₄): diagonal entries k ∈ {0,4,7,9}.
        let prob = QpProblem {
            n: 1,
            p_lower: vec![],
            c: vec![-1.0],
            a: vec![],
            b: vec![],
            g: vec![
                Triplet::new(0, 0, 1.0),
                Triplet::new(4, 0, 1.0),
                Triplet::new(7, 0, 1.0),
                Triplet::new(9, 0, 1.0),
            ],
            // svec(M): (0,0)=2,(1,0)=√2,(1,1)=2 | (2,2)=4,(3,2)=√2,(3,3)=4.
            h: vec![2.0, r2, 0.0, 0.0, 2.0, 0.0, 0.0, 4.0, r2, 4.0],
            lb: vec![],
            ub: vec![],
        };
        let sol = solve_socp_ipm(&prob, &[ConeSpec::Psd(4)], &opts(), backend);
        assert_eq!(sol.status, QpStatus::Optimal, "{:?}", sol.status);
        assert!((sol.x[0] - 1.0).abs() < 1e-5, "λ = {}", sol.x[0]);
        assert!((sol.obj + 1.0).abs() < 1e-5, "obj = {}", sol.obj);
        // z is returned in the original 10-row layout (dropped rows = 0).
        assert_eq!(sol.z.len(), 10);
        for &k in &[2usize, 3, 5, 6] {
            assert_eq!(sol.z[k], 0.0, "dropped cross row {k} should have dual 0");
        }
    }

    /// Connected **sparse** PSD cone: chordal range-space decomposition.
    /// `max λ s.t. M − λI ⪰ 0` with tridiagonal `M` (path 0–1–2, so the
    /// (2,0) entry is structurally zero). The pattern is chordal with
    /// overlapping cliques {0,1},{1,2}, so `solve_socp_ipm` rewrites it via
    /// clique blocks + consistency equalities. The optimum (`λ = λ_min(M)`)
    /// and objective must match a direct **dense** `Psd(3)` solve (the primal
    /// is unique; the PSD dual is not, so only x/obj are compared).
    #[test]
    fn psd_chordal_matches_dense_on_path_sdp() {
        let r2 = std::f64::consts::SQRT_2;
        // svec(M), M tridiagonal diag 2, off 0.5: (2,0)=k2 is structurally 0.
        let prob = QpProblem {
            n: 1,
            p_lower: vec![],
            c: vec![-1.0],
            a: vec![],
            b: vec![],
            g: vec![
                Triplet::new(0, 0, 1.0),
                Triplet::new(3, 0, 1.0),
                Triplet::new(5, 0, 1.0),
            ],
            h: vec![2.0, 0.5 * r2, 0.0, 2.0, 0.5 * r2, 2.0],
            lb: vec![],
            ub: vec![],
        };
        // Dense reference: the HSDE driver on a single Psd(3) (no decomposition).
        let dense = solve_conic_hsde(
            &prob,
            &CompositeCone::from_specs(&[ConeSpec::Psd(3)]),
            &opts(),
            backend,
            None,
        );
        // solve_socp_ipm auto-applies the chordal decomposition.
        let decomp = solve_socp_ipm(&prob, &[ConeSpec::Psd(3)], &opts(), backend);
        assert_eq!(dense.status, QpStatus::Optimal, "dense {:?}", dense.status);
        assert_eq!(
            decomp.status,
            QpStatus::Optimal,
            "decomp {:?}",
            decomp.status
        );
        assert!(
            (dense.x[0] - decomp.x[0]).abs() < 1e-5,
            "λ: dense {} vs decomp {}",
            dense.x[0],
            decomp.x[0]
        );
        assert!(
            (dense.obj - decomp.obj).abs() < 1e-5,
            "obj: dense {} vs decomp {}",
            dense.obj,
            decomp.obj
        );
        assert_eq!(decomp.z.len(), 6, "dual returned in original svec layout");
    }
}
