//! Newton iterations on the barrier system, against the held factor.
//!
//! A parametric step is the first-order prediction of where the
//! solution moves. It leaves a residual in the barrier KKT system at
//! the perturbed parameter values, and that residual can be driven
//! down by Newton iterations that reuse the converged factorization,
//! so each one costs a back-solve rather than a factorization.
//!
//! The operator is the one the solve left behind, evaluated at the
//! base point. That is what makes an iteration cheap and also what
//! bounds what the corrector can do: where the perturbation moves a
//! bound out of the active set, the held barrier diagonal carries that
//! bound's stiffness from the base point, `z / s` at a bound the solve
//! held tightly is `z² / μ`, and no number of iterations against that
//! operator will let the bound go. The iteration then makes no
//! progress at all, which the residual reports on the first step.
//!
//! So this is not a method that converges to a re-solve. It improves
//! the step where the active set the base point settled still fits,
//! and it says how far it got. The residual is the honest measure: the
//! distance to the true solution is not knowable without solving, and
//! the achievable accuracy varies by problem, from the held-μ offset
//! of about `1e-7` on some models to `1e-9` on others.
//!
//! The engine evaluates the residual and builds the operator, through
//! [`BarrierIterate`], so scaling, fixed variables, and the bound
//! expansions are handled exactly as the engine's own solve handles them.
//! Everything else here is the engine-independent half: where the
//! iterations start, which bounds the step takes out of or brings into
//! the active set, the fraction-to-boundary rule, and the stopping rule.

use pounce_common::types::Number;

use crate::barrier::BarrierIterate;

/// Why a correction could not be made.
#[derive(Debug, Clone, PartialEq)]
pub enum CorrectorError {
    /// The correction could not be set up or did not produce a finite
    /// point. The message says which.
    Failed(String),
    /// A solve against the operator failed.
    Backsolve,
}

/// How far a step may travel toward a bound, as a fraction of the
/// distance remaining. The barrier's own rule, at the value the
/// algorithm uses once `μ` is small.
const TAU: Number = 0.9995;

/// How far below zero an extrapolated multiplier has to land, as a fraction
/// of its base value, for its sign to mean anything. See
/// [`hold_what_the_step_holds`]. Measured on each side: roundoff reads
/// `2e-16` on `corrector_ceiling.rs`, and the multiplier behind gh#1443
/// reads `3e-2`.
const Z_SIGN_RTOL: Number = 1e-10;

/// What one call to the corrector did.
///
/// `residual` is the primal-dual barrier residual at the returned
/// point, and `initial_residual` the same quantity at the step the
/// caller handed in, so the ratio says what the iterations bought.
/// When they are equal the corrector made no progress, which happens
/// when the perturbation needs a bound the base point held to leave.
#[derive(Debug, Clone, PartialEq)]
pub struct CorrectorReport {
    /// Back-solves spent. One per iteration.
    pub iterations: usize,
    /// Residual at the returned point.
    pub residual: Number,
    /// Residual at the step handed in, after the active-set decision has
    /// been applied and any coordinate outside a bound has been put back
    /// inside. It is not the residual of the caller's own step, and the
    /// two differ by exactly what that decision and that clamp changed.
    /// The iterations can start from other multipliers than these
    /// (`hold_what_the_step_holds`), and that start is not the baseline.
    pub initial_residual: Number,
    /// True when the loop stopped because an iteration failed to
    /// improve on the best residual seen, rather than because it ran
    /// out of budget.
    ///
    /// An iteration whose residual is not finite -- the Newton
    /// direction stepped a variable out of the domain of one of the
    /// model's functions -- fails to improve by construction, since a
    /// non-finite residual norms to infinity (gh#845). So it ends the
    /// loop here, and the point handed back is the best *finite* one
    /// seen. It is not reported as a converged correction: `residual`
    /// then equals `initial_residual` and [`Self::improved`] is false.
    pub converged: bool,
    /// Bounds the step took out of the active set, which the corrector
    /// removed from the operator once before iterating.
    pub released: usize,
    /// Bounds the step brought into the active set, whose barrier
    /// diagonal the corrector raised once before iterating.
    pub pinned: usize,
    /// The returned point's residual split the way the compound system
    /// is: how far the Lagrangian's gradient is from zero, how far the
    /// model's own equations are from being satisfied, and how far the
    /// bound multipliers are from complementarity at the held `mu`.
    ///
    /// The three carry different units and the reported `residual` is
    /// the largest of them, so a caller deciding whether an estimate is
    /// usable wants them apart. A correction can leave the equations
    /// nearly satisfied while the multipliers are far off, and only the
    /// first of those affects whether the values can be acted on.
    pub stationarity: Number,
    /// Largest violation of the model's equality and inequality rows.
    pub feasibility: Number,
    /// Largest departure from `z · s = mu` over the bound multipliers.
    pub complementarity: Number,
}

impl CorrectorReport {
    /// Whether the iterations improved on the step handed in.
    ///
    /// False means the returned point is the caller's own step, which
    /// is what happens when the operator cannot represent the
    /// active-set change the perturbation needs.
    pub fn improved(&self) -> bool {
        self.residual < self.initial_residual
    }
}

/// The barrier residual's blocks, in the compound layout's order.
///
/// Assembled from the trial iterate's calculated quantities, with the
/// parametric shift applied to the equality rows the caller pinned:
/// the corrector is aiming at the perturbed problem, whose equality
/// constraints sit at the shifted right-hand side.
/// Sup-norm of a residual block, where a non-finite entry norms to
/// infinity rather than being skipped.
///
/// `f64::max` returns the *other* operand when one of the two is NaN,
/// so a plain fold over it *swallows* NaN: an all-NaN vector norms to
/// `0.0`, the smallest number the stopping rule can see. That is
/// gh#845 -- the NaN iterate was accepted as the best point yet and
/// reported with `residual = 0.0`, all three split residuals `0.0`,
/// `converged = true` and `improved() = true`, while the step handed
/// back was all NaN. A residual that is not a number is not a *small*
/// residual; it is the absence of one, so it norms to the largest
/// value instead of the smallest and can never win the comparison
/// against the best seen.
fn residual_norm(v: &[Number]) -> Number {
    let mut worst = 0.0_f64;
    for &b in v {
        if !b.is_finite() {
            return Number::INFINITY;
        }
        worst = worst.max(b.abs());
    }
    worst
}

pub(crate) fn residual_at<E: BarrierIterate + ?Sized>(
    bs: &E,
    flat: &[Number],
    pin_rows: &[usize],
    deltas: &[Number],
    mu: Number,
    out: &mut [Number],
) -> Result<(), CorrectorError> {
    // `flat` is in natural units, the frame the step and the bounds are
    // in. The algorithm's own iterate is scaled, so undo `F` before
    // handing it back. `solve` post-multiplies by the same vector.
    let scaled: Vec<Number> = match bs.natural_units_factor() {
        None => flat.to_vec(),
        Some(f) => flat
            .iter()
            .zip(f)
            .map(|(&v, &s)| if s == 0.0 { v } else { v / s })
            .collect(),
    };
    bs.barrier_residual(&scaled, out)
        .map_err(CorrectorError::Failed)?;

    // The complementarity products are measured against the barrier
    // level, so the four multiplier blocks are shifted by `mu`.
    let off = bs.offsets();
    for o in &mut out[off[4]..off[8]] {
        *o -= mu;
    }

    // The perturbation moves the pinned equalities' right-hand sides,
    // so the residual there is measured against the moved value.
    //
    // `pin_rows` are flat KKT rows, already through
    // `pin_rows_and_c_scales`. A user `g` index is NOT that row: the
    // two differ whenever an inequality precedes the pin in `g(x)`
    // (pounce#128). `deltas` arrive multiplied by the same call's row
    // scales, since the residual above is in the algorithm's scaled
    // equality block.
    let (yc_a, yc_b) = (off[2], off[3]);
    for (&r, &d) in pin_rows.iter().zip(deltas) {
        if r < yc_a || r >= yc_b {
            return Err(CorrectorError::Failed(format!(
                "corrector: pin row {r} is outside the equality block"
            )));
        }
        out[r] -= d;
    }
    Ok(())
}

/// The largest step from `val` along `dir` that keeps every entry of a
/// positive quantity at or above `1 - TAU` of where it started.
/// `skip` names entries to leave out, by position in `val`. A released
/// multiplier is held at zero for the whole correction, and zero is not
/// a positive quantity: `-TAU * 0 / d` is exactly zero, so leaving one
/// in with a negative direction sets the step length to zero and
/// freezes every other entry with it.
/// How far inside its bound the corrector holds a coordinate it puts
/// back, scaled to the coordinate's base value. A coordinate this close
/// to its bound is on it, as far as the corrector is concerned: the
/// predicted start is put back to it, and a step that would carry a
/// coordinate past its bound by no more than this is a roundoff-scale
/// crossing, not a change of the active set.
fn put_back_margin(base_value: Number) -> Number {
    1e-10 * (1.0 + base_value.abs())
}

/// Whether the base solve held this bound: its slack at the base point is
/// gone, or its multiplier outweighs it. The same test [`pinned_rows`]
/// reads to leave a bound the solve already held alone.
fn held_at_base(
    b: &crate::backsolver::BoundRow,
    base: &[Number],
    lo: &[Number],
    hi: &[Number],
) -> bool {
    let i = b.var_row;
    let s_base = if b.lower {
        base[i] - lo[i]
    } else {
        hi[i] - base[i]
    };
    s_base <= 0.0 || base[b.row] / s_base > 1.0
}

/// Whether the full step `x + dx` carries a bound the base solve held past
/// it by no more than [`put_back_margin`]. The iterate sits on such a
/// bound, and the Newton step lands it a hair past because it linearizes
/// `s · z = mu` around a slack of order `mu / z`.
///
/// A coordinate with exactly zero slack counts when the step points at its
/// bound, however small the step. In floating point `x + dx` then equals
/// the bound and the overshoot reads zero, and without this case the
/// fraction-to-boundary rule returns a step length of zero for the whole
/// iteration.
///
/// Only a held bound qualifies. A bound the step newly brings onto its
/// limit keeps cutting the step: where the predictor hands over several
/// such crossings the operator is the wrong system, and a full step on it
/// moves the answer away from the re-solve while the residual falls
/// (notebook 36, case B: `mode="linear"` went from 0.564 uncorrected to
/// 0.72 after one iteration when those bounds were exempted too).
fn grazes(
    b: &crate::backsolver::BoundRow,
    x: Number,
    dx: Number,
    base: &[Number],
    lo: &[Number],
    hi: &[Number],
) -> bool {
    let i = b.var_row;
    let over = if b.lower {
        lo[i] - (x + dx)
    } else {
        (x + dx) - hi[i]
    };
    let toward = if b.lower { dx < 0.0 } else { dx > 0.0 };
    toward && over >= 0.0 && over <= put_back_margin(base[i]) && held_at_base(b, base, lo, hi)
}

fn fraction_to_boundary(val: &[Number], dir: &[Number], skip: &[usize]) -> Number {
    let mut a = 1.0;
    for (k, (&v, &d)) in val.iter().zip(dir).enumerate() {
        if d < 0.0 && !skip.contains(&k) {
            let lim = -TAU * v / d;
            if lim < a {
                a = lim;
            }
        }
    }
    a.max(0.0)
}

/// The slacks a primal point sits at, per bound row, and the direction
/// those slacks move under a primal direction.
///
/// The bound rows carry the variable each one constrains and its side,
/// which is what turns a primal vector into the per-bound quantity the
/// fraction rule needs.
fn slacks_and_directions(
    rows: &[crate::backsolver::BoundRow],
    x: &[Number],
    dx: &[Number],
    lo: &[Number],
    hi: &[Number],
    lower: bool,
) -> (Vec<Number>, Vec<Number>) {
    let mut s = Vec::new();
    let mut ds = Vec::new();
    for b in rows.iter().filter(|b| b.lower == lower) {
        let i = b.var_row;
        if lower {
            s.push(x[i] - lo[i]);
            ds.push(dx[i]);
        } else {
            s.push(hi[i] - x[i]);
            ds.push(-dx[i]);
        }
    }
    (s, ds)
}

/// The bounds the step takes out of the active set.
///
/// A bound the solve held tightly contributes `z / s` to the barrier
/// diagonal, which at a small `mu` is a very large number, and the
/// held factorization carries it. If the perturbation moves that
/// variable off its bound, iterating against that operator cannot
/// follow, because the stiffness the base point had is still there.
/// The way out is to take the bound out of the operator once, before
/// iterating, which is what `solve_released` does.
///
/// Which bounds those are is the predictor's answer, read off the step
/// it produced rather than decided here. A bound is released when the
/// solve held it, meaning its barrier diagonal is above one, and the
/// step carries the variable off it by more than roundoff. Reading the
/// primal endpoint works for every mode: `fix_relax` and `path` have
/// already applied their releases by the time the step is handed over,
/// and the plain step shows the same crossing in the coordinate it
/// carries past the bound.
fn released_rows(
    rows: &[crate::backsolver::BoundRow],
    base: &[Number],
    end: &[Number],
    lo: &[Number],
    hi: &[Number],
) -> Vec<usize> {
    let mut out = Vec::new();
    for b in rows {
        let i = b.var_row;
        let (s_base, s_end) = if b.lower {
            (base[i] - lo[i], end[i] - lo[i])
        } else {
            (hi[i] - base[i], hi[i] - end[i])
        };
        let z_base = base[b.row];
        if s_base <= 0.0 || z_base / s_base <= 1.0 {
            continue; // the solve did not hold this bound
        }
        // Off the bound by more than the slack it sat at, and by more
        // than roundoff against the variable's own size.
        if s_end > 10.0 * s_base && s_end > 1e-9 * (1.0 + base[i].abs()) {
            out.push(b.row);
        }
    }
    out
}

/// Give a bound the step holds a working multiplier back, where the step
/// extrapolated its multiplier clearly below zero: the base multiplier,
/// capped at `mu / s`.
///
/// The cap is what usually binds. Near a converged solve the base
/// multiplier is about `mu / s_base`, so the base value is carried whole
/// only when the slack shrank along the step. Every firing in the
/// `pounce-sens-core` and `pounce-sensitivity` suites carried `mu / s`
/// (41 of 41, counted in review of gh#1445); the uncapped case is pinned
/// by `a_held_bound_whose_slack_shrank_keeps_its_base_multiplier`.
///
/// The barrier diagonal is built from the predicted multipliers, `z / s`.
/// A step that holds a bound can still carry its multiplier through zero:
/// the multipliers are a linear extrapolation over the whole perturbation.
/// Floored at the positivity limit, such a multiplier leaves a bound the predictor decided
/// to hold with next to no stiffness, and the iterations walk the variable
/// off it while the residual falls (gh#1443: notebook 36 at 10 percent,
/// `v1[8]` held at 0.1667 by the step and by a re-solve, corrected to
/// 0.2230). The base multiplier is what the solve held the bound with, so
/// the predictor's decision and the operator agree again, and the
/// iterations are free to move it from there.
///
/// It is carried up to `mu / s`, what the barrier assigns at the slack the
/// step ends at. The two agree at a converged solve. They part where the
/// multiplier split is not unique and the solve finished on a very large
/// one: `corrector_ceiling.rs`'s base multiplier is near `1e9`, and starting
/// from it whole puts that much into stationarity.
///
/// The test is the multiplier's sign, so no length enters. The sign has to
/// be one the extrapolation can resolve: `base + step` cancels to roundoff
/// where the multiplier lands on zero, so it counts as negative only past
/// [`Z_SIGN_RTOL`] of the base multiplier, a ratio. A positive multiplier is
/// left as predicted: at a slack of order `mu / z` even a small one is
/// stiff, and carrying the base value where the prediction is good would
/// cost accuracy on every small step. A bound the step releases is skipped,
/// since [`released_rows`] takes it out of the operator.
///
/// What this gives up is a release the step's endpoint hides. Such a bound
/// stays held, and `mode="fix_relax"` or `mode="path"` is what applies it.
/// The two cases look the same from here, and the predictor's decision is the
/// only information there is to separate them.
fn hold_what_the_step_holds(
    rows: &[crate::backsolver::BoundRow],
    base: &[Number],
    iterate: &mut [Number],
    lo: &[Number],
    hi: &[Number],
    mu: Number,
) {
    let released: std::collections::HashSet<usize> = released_rows(rows, base, iterate, lo, hi)
        .into_iter()
        .collect();
    for b in rows {
        let i = b.var_row;
        let s = if b.lower {
            iterate[i] - lo[i]
        } else {
            hi[i] - iterate[i]
        };
        if iterate[b.row] < -Z_SIGN_RTOL * base[b.row]
            && s > 0.0
            && held_at_base(b, base, lo, hi)
            && !released.contains(&b.row)
        {
            iterate[b.row] = base[b.row].min(mu / s);
        }
    }
}

/// The bounds the step brings into the active set, with the barrier
/// stiffness each one needs.
///
/// A variable the solve left interior contributes almost nothing to
/// the barrier diagonal, `mu / s²` at a slack of order one, so the
/// held factorization treats it as free. If the step carries it onto a
/// bound, iterating against that operator pushes it straight back out
/// and the fraction-to-boundary rule refuses the step, which is the
/// same failure a released bound causes, in the other direction.
///
/// The stiffness a bound at slack `s` carries is `mu / s²`, which is
/// what the barrier itself would assign there, so that is what goes on
/// the diagonal. The variable sits at the margin the start put it at.
fn pinned_rows(
    rows: &[crate::backsolver::BoundRow],
    base: &[Number],
    end: &[Number],
    lo: &[Number],
    hi: &[Number],
    mu: Number,
) -> Vec<(usize, Number)> {
    let mut out = Vec::new();
    for b in rows {
        let i = b.var_row;
        let (s_base, s_end) = if b.lower {
            (base[i] - lo[i], end[i] - lo[i])
        } else {
            (hi[i] - base[i], hi[i] - end[i])
        };
        let z_base = base[b.row];
        if s_base <= 0.0 || z_base / s_base > 1.0 {
            continue; // the solve already held this bound
        }
        // On the bound now, and it was not before.
        if s_end > 0.0 && s_end < 0.1 * s_base && s_end < 1e-6 * (1.0 + base[i].abs()) {
            out.push((i, mu / (s_end * s_end)));
        }
    }
    out
}

/// Hold every bound multiplier within a band of what its slack
/// implies, the way the algorithm does after each accepted step.
///
/// `kappa_sigma_clamp` in the solver puts each multiplier into
/// `[mu / (kappa · s), kappa · mu / s]`, so one can never drift
/// arbitrarily far from `mu / s`. The corrector needs it in two
/// places the solver does not: the multipliers arrive from the
/// predictor, extrapolated across the whole perturbation and never
/// passed through this, and each iteration produces new ones.
fn clamp_multipliers(
    rows: &[crate::backsolver::BoundRow],
    iterate: &mut [Number],
    lo: &[Number],
    hi: &[Number],
    mu: Number,
) {
    const KAPPA_SIGMA: Number = 1e10;
    for b in rows {
        let i = b.var_row;
        let s = if b.lower {
            iterate[i] - lo[i]
        } else {
            hi[i] - iterate[i]
        };
        if s <= 0.0 || !s.is_finite() {
            continue;
        }
        let z = &mut iterate[b.row];
        if *z <= 0.0 {
            continue; // released, and held there deliberately
        }
        *z = z.clamp(mu / (KAPPA_SIGMA * s), KAPPA_SIGMA * mu / s);
    }
}

/// Sets the multiplier of every bound the step keeps or puts on its limit
/// from the stationarity row of its variable.
///
/// A variable on a bound has one free multiplier in its stationarity row,
/// the bound's own, so the other multipliers and the gradients at the
/// predicted point determine it. `resid` is the barrier residual at
/// `at`, in the engine's scaled frame, and `factor` is the engine's
/// natural-units factor. `at` and `iterate` are the same point and may
/// differ in their multipliers. The stationarity row of a variable reads
/// `... - z_L + z_U`, so the residual `r` there moves a lower bound's
/// multiplier to `z_L + r` and an upper bound's to `z_U - r`.
///
/// The modes enforce the bounds they add through extra rows of the
/// linear system, and the multipliers of those rows are not in the step
/// vector. To first order the residual at such a variable's row equals
/// that multiplier, so this recovers it for every mode in one place.
///
/// The estimate replaces the multiplier where the bound can be active
/// with it, which is where the slack that complementarity gives, `mu / z`,
/// is small enough to count as on the limit. A smaller or negative
/// estimate says that the bound is weakly active or should leave the
/// active set. The corrector does not decide that. A bound that was active
/// at the base point then keeps the multiplier
/// [`hold_what_the_step_holds`] left it, and a bound the step newly
/// brings onto its limit gets at least `mu / s`, the multiplier the
/// barrier problem assigns at its slack.
///
/// A coordinate the corrector put back sits at the put-back margin, which
/// is the corrector's own choice of slack. With the multiplier known,
/// complementarity gives the slack, `mu / z`, and the coordinate moves
/// there when that is further inside the bound than the margin. Left at
/// the margin, the first iteration moves the multiplier to fit the slack,
/// and the stationarity row then loses what the estimate gave it. The
/// coordinate never moves closer to the bound than the margin: the
/// step-length rule reads a crossing of up to the margin as roundoff
/// ([`grazes`]), and from a smaller slack an ordinary Newton step crosses
/// by more than that and cuts the whole step (notebook 41's reactor,
/// `mu / z = 1e-12` against a margin of `1e-10`, stopped at the fourth
/// iteration). A slack the step itself produced stays where the step put
/// it.
///
/// `released` names the multiplier rows the step takes out of the active
/// set, which stay at zero, `pinned` the primal rows the step brings onto
/// a bound, and `put_back` the multiplier rows of the bounds whose
/// coordinate the corrector put back. A variable with both of its bounds
/// in the active set is skipped, since one row cannot determine two
/// multipliers.
#[allow(clippy::too_many_arguments)]
fn estimate_active_multipliers(
    rows: &[crate::backsolver::BoundRow],
    base: &[Number],
    at: &[Number],
    iterate: &mut [Number],
    resid: &[Number],
    factor: Option<&[Number]>,
    lo: &[Number],
    hi: &[Number],
    mu: Number,
    released: &[usize],
    pinned: &[(usize, Number)],
    put_back: &std::collections::HashSet<usize>,
) {
    use std::collections::{HashMap, HashSet};
    let released: HashSet<usize> = released.iter().copied().collect();
    let pinned: HashSet<usize> = pinned.iter().map(|&(i, _)| i).collect();
    let slack = |b: &crate::backsolver::BoundRow, x: &[Number]| {
        if b.lower {
            x[b.var_row] - lo[b.var_row]
        } else {
            hi[b.var_row] - x[b.var_row]
        }
    };
    // Close enough to its limit to count as on it, the test `pinned_rows`
    // applies to the step's endpoint.
    let on_bound = |i: usize| 1e-6 * (1.0 + base[i].abs());
    let active: Vec<crate::backsolver::BoundRow> = rows
        .iter()
        .filter(|b| !released.contains(&b.row))
        .filter(|b| {
            let s = slack(b, iterate);
            s > 0.0
                && s.is_finite()
                && (held_at_base(b, base, lo, hi)
                    || (pinned.contains(&b.var_row) && s < on_bound(b.var_row)))
        })
        .copied()
        .collect();
    let mut bounds_of: HashMap<usize, usize> = HashMap::new();
    for b in &active {
        *bounds_of.entry(b.var_row).or_default() += 1;
    }
    for b in &active {
        let i = b.var_row;
        if bounds_of[&i] > 1 || !resid[i].is_finite() {
            continue;
        }
        let f = factor.map_or(1.0, |f| f[b.row]);
        let shift = if b.lower { resid[i] } else { -resid[i] };
        let estimate = at[b.row] + shift * f;
        // The bound can be active with this multiplier when the slack
        // complementarity gives it, `mu / z`, still counts as on the limit.
        if estimate > 0.0 && mu / estimate <= on_bound(i) {
            iterate[b.row] = estimate;
            let s_new = mu / estimate;
            if put_back.contains(&b.row) && s_new > slack(b, iterate) {
                iterate[i] = if b.lower {
                    lo[i] + s_new
                } else {
                    hi[i] - s_new
                };
            }
        } else if !held_at_base(b, base, lo, hi) {
            iterate[b.row] = estimate.max(mu / slack(b, iterate));
        }
    }
}

/// Lowers the diagonal term of each pinned row by the bound's own term.
///
/// The term `mu / s^2` of a pinned row stands in for the bound's own term
/// `z / s`, which is small while the multiplier is. Once
/// [`estimate_active_multipliers`] has set the multiplier, the bound row
/// carries that term itself. Adding `mu / s^2` on top doubles the
/// stiffness, and the chord iteration then converges linearly at a rate
/// near one half.
fn reduce_pinned_terms(
    rows: &[crate::backsolver::BoundRow],
    iterate: &[Number],
    pinned: &mut [(usize, Number)],
    lo: &[Number],
    hi: &[Number],
    mu: Number,
) {
    for p in pinned.iter_mut() {
        let i = p.0;
        let mut own: Number = 0.0;
        let mut s_min = Number::INFINITY;
        for b in rows.iter().filter(|b| b.var_row == i) {
            let s = if b.lower {
                iterate[i] - lo[i]
            } else {
                hi[i] - iterate[i]
            };
            if s > 0.0 {
                own = own.max(iterate[b.row] / s);
                s_min = s_min.min(s);
            }
        }
        if s_min.is_finite() {
            p.1 = (mu / (s_min * s_min) - own).max(0.0);
        }
    }
}

/// Runs the corrector from `start` at the engine's own converged point and
/// barrier level, which it reads through [`BarrierIterate::converged_iterate`]
/// and [`BarrierIterate::barrier_mu`]. See [`run`] for the rest.
#[allow(clippy::too_many_arguments)]
pub fn correct<E: BarrierIterate + ?Sized>(
    bs: &E,
    start: &[Number],
    pin_rows: &[usize],
    deltas: &[Number],
    lo: &[Number],
    hi: &[Number],
    max_iter: usize,
    exact_hessian: bool,
) -> Result<(Vec<Number>, CorrectorReport), CorrectorError> {
    // `>= 0`, not `> 0`: a point whose bound multipliers a terminating
    // path set to zero sits at barrier level exactly zero, and that is a
    // barrier level, not a missing one. The complementarity rows are then
    // already satisfied where they stand, which is what the corrector
    // should measure.
    let mu = bs.barrier_mu();
    if !(mu >= 0.0 && mu.is_finite()) {
        return Err(CorrectorError::Failed(
            "corrector: the solve reported no barrier parameter".into(),
        ));
    }
    let mut base = vec![0.0; bs.dim()];
    bs.converged_iterate(&mut base)
        .map_err(|_| CorrectorError::Failed("corrector: converged iterate unavailable".into()))?;
    run(
        bs,
        &base,
        start,
        pin_rows,
        deltas,
        lo,
        hi,
        mu,
        max_iter,
        exact_hessian,
    )
}

/// Run the corrector.
///
/// `start` is the caller's compound step, `base` the converged
/// iterate, both in the compound layout. Returns the corrected step
/// and what the iterations did.
///
/// The loop keeps the iterate with the smallest residual seen and
/// stops when an iteration fails to improve on it. That one comparison
/// covers all three ways the iteration ends: reaching the accuracy the
/// held operator supports, making no progress at all because a bound
/// must leave, and settling into a cycle where the fraction rule
/// alternates between two points.
#[allow(clippy::too_many_arguments)]
pub fn run<E: BarrierIterate + ?Sized>(
    bs: &E,
    base_scaled: &[Number],
    start: &[Number],
    pin_rows: &[usize],
    deltas: &[Number],
    lo: &[Number],
    hi: &[Number],
    mu: Number,
    max_iter: usize,
    exact_hessian: bool,
) -> Result<(Vec<Number>, CorrectorReport), CorrectorError> {
    let dim = bs.dim();
    if base_scaled.len() != dim || start.len() != dim {
        return Err(CorrectorError::Failed(format!(
            "corrector: the step is {} long and the converged iterate {}, but the KKT \
             system is {dim}",
            start.len(),
            base_scaled.len()
        )));
    }
    let off = bs.offsets();
    let n_x = bs.block_dims()[0];
    // The primal prefix: `x` then `s`, contiguous. Bound rows carry a
    // primal KKT row, so a constraint's own limit lands in the second
    // half, and `bound_context`'s box spans exactly this range.
    let n_p = n_x + bs.block_dims()[1];
    if lo.len() != n_p || hi.len() != n_p {
        return Err(CorrectorError::Failed(format!(
            "corrector: the box spans {} entries, but the primal prefix (x then s) \
             is {n_p}. The bound rows carry primal KKT rows, so the box must cover \
             both blocks.",
            lo.len()
        )));
    }
    let rows = bs
        .bound_rows()
        .ok_or_else(|| CorrectorError::Failed("corrector: no bound rows".into()))?
        .to_vec();

    // The barrier needs every bounded coordinate strictly inside its
    // bound and every multiplier strictly positive. A step that
    // carries one past is put back just inside, since the residual is
    // undefined outside and the fraction rule cannot recover from a
    // point that is already out.
    // Everything below works in natural units: the step, the bounds
    // from `bound_context`, and what `solve` returns are all in that
    // frame, while the algorithm's own iterate is scaled. Converting
    // the base once here is what keeps them addable. `residual_at`
    // converts back before reading the calculated quantities.
    let base: Vec<Number> = match bs.natural_units_factor() {
        None => base_scaled.to_vec(),
        Some(f) => base_scaled.iter().zip(f).map(|(&v, &s)| v * s).collect(),
    };
    let base = &base[..];
    let mut iterate: Vec<Number> = base.iter().zip(start).map(|(&b, &s)| b + s).collect();
    // The multiplier rows of the bounds whose coordinate this moves.
    let mut put_back = std::collections::HashSet::new();
    for b in &rows {
        let i = b.var_row;
        let margin = put_back_margin(base[i]);
        let inside = if b.lower {
            iterate[i].max(lo[i] + margin)
        } else {
            iterate[i].min(hi[i] - margin)
        };
        if inside != iterate[i] {
            put_back.insert(b.row);
            iterate[i] = inside;
        }
    }
    // The step as handed in, for the baseline the report is measured
    // against. The iterations start from `iterate`, which differs from it
    // in the multipliers `hold_what_the_step_holds` carries over.
    let mut handed = iterate.clone();
    hold_what_the_step_holds(&rows, base, &mut iterate, lo, hi, mu);
    for v in [&mut handed, &mut iterate] {
        for z in v[off[4]..off[8]].iter_mut() {
            *z = z.max(1e-12);
        }
        clamp_multipliers(&rows, v, lo, hi, mu);
    }

    // The bounds the step takes out of the active set, decided once
    // here and held for every iteration. Their barrier terms come out
    // of the operator, their multipliers are held at zero, and their
    // complementarity rows leave the system, which is what an inactive
    // bound means. Every other row carries the predicted point's own term.
    let released = released_rows(&rows, base, &iterate, lo, hi);
    let mut pinned = pinned_rows(&rows, base, &iterate, lo, hi, mu);
    for &r in &released {
        handed[r] = 0.0;
        iterate[r] = 0.0;
    }
    // A released bound has no equation left, so its row does not count
    // toward the residual the stopping rule reads.
    let clear = |v: &mut [Number]| {
        for &r in &released {
            v[r] = 0.0;
        }
    };

    // The baseline is the caller's step, not the point the iterations
    // start from. A multiplier carried over from the base adds
    // stationarity error of its own there, and measuring against that
    // would report its removal as progress on a step that got no better.
    let mut resid = vec![0.0; dim];
    residual_at(bs, &handed, pin_rows, deltas, mu, &mut resid)?;
    clear(&mut resid);
    let norm = residual_norm;
    let initial_residual = norm(&resid);
    if !initial_residual.is_finite() {
        // The starting point itself is outside the domain of the
        // model's own functions, so there is no residual to reduce and
        // nothing to hand back. Say so rather than iterate on NaN.
        return Err(CorrectorError::Failed(
            "corrector: the barrier residual is not finite at the point the \
             iterations start from, so the predicted point is outside the \
             domain of the model's functions (an unbounded variable driven \
             into a log, a sqrt or a reciprocal, say). Bound the variable or \
             take a smaller perturbation."
                .into(),
        ));
    }

    // The multipliers of the bounds the step keeps or puts on their
    // limits, from the stationarity rows of their variables. The residual
    // of the handed step serves: a stationarity row is linear in the
    // bound's multiplier, so the row gives the same estimate from either
    // set of multipliers.
    // A budget of zero measures the caller's step, so it keeps the
    // multipliers that step came with.
    if max_iter > 0 {
        estimate_active_multipliers(
            &rows,
            base,
            &handed,
            &mut iterate,
            &resid,
            bs.natural_units_factor(),
            lo,
            hi,
            mu,
            &released,
            &pinned,
            &put_back,
        );
        clamp_multipliers(&rows, &mut iterate, lo, hi, mu);
        reduce_pinned_terms(&rows, &iterate, &mut pinned, lo, hi, mu);
    }
    // The operator is assembled at the PREDICTED point: the Hessian and
    // the constraint Jacobians at the stepped point with the step's own
    // multipliers as clamped above, the bound rows with the stepped
    // slacks and multipliers, and the barrier diagonal from the same
    // frame, so the one factorization the correction pays is of one
    // consistent operator. A chord iteration contracts at the rate the
    // distance between its operator and the true Jacobian sets, and the
    // predicted point is where the truth is. The clamp above bounds every
    // multiplier into the kappa-sigma band at the stepped slacks, and the
    // box put-back leaves a positive margin on every coordinate, so the
    // diagonal is large exactly where the step holds a coordinate on a
    // bound and finite everywhere.
    //
    // The operator is held to the end of this function. An engine that
    // moved its own state to build it restores that state when it drops.
    let op = bs
        .corrector_operator(&iterate, &pinned, exact_hessian)
        .map_err(CorrectorError::Failed)?;
    let solve = |rhs: &[Number], lhs: &mut [Number]| -> bool { op.solve(rhs, lhs) };

    let mut best_residual = initial_residual;
    if handed != iterate {
        residual_at(bs, &iterate, pin_rows, deltas, mu, &mut resid)?;
        clear(&mut resid);
        best_residual = norm(&resid);
    }
    let mut best = iterate.clone();
    let mut iterations = 0usize;
    let mut converged = false;

    // The released rows as positions inside the dual slice the fraction
    // rule reads, since they are held at zero and must not bound it.
    let released_dual: Vec<usize> = released.iter().map(|&r| r - off[4]).collect();

    let mut rhs = vec![0.0; dim];
    let mut dir = vec![0.0; dim];
    while iterations < max_iter {
        // `resid` came off the calculated quantities, so it is in the
        // algorithm's scaled frame, and `solve` pre-multiplies its
        // right-hand side by `E` because it expects natural units.
        // `r_scaled = E r_nat`, so undo it here; passing the scaled
        // residual straight in applies `E` twice and leaves a
        // diagonally mis-scaled direction that under-corrects
        // stationarity wherever a variable factor is not one.
        match bs.scaled_rhs_factor() {
            None => {
                for (r, s) in rhs.iter_mut().zip(&resid) {
                    *r = -s;
                }
            }
            Some(e) => {
                for ((r, s), &ev) in rhs.iter_mut().zip(&resid).zip(e) {
                    *r = if ev == 0.0 { -s } else { -s / ev };
                }
            }
        }
        if !solve(&rhs, &mut dir) {
            return Err(CorrectorError::Backsolve);
        }
        iterations += 1;

        // The whole primal prefix, not just `x`: a bound row's
        // `var_row` reaches into the `s` block when the limit is
        // written as a constraint row, and `lo`/`hi` from
        // `bound_context` span the same (x, s) prefix (gh#928).
        // Truncating at `n_x` would index past the end for those rows.
        //
        // A bound the base solve held, which the full step only grazes --
        // carries past by no more than the put-back margin -- does not cut
        // the step. The iterate sits on it, with a slack of order `mu / z`
        // that the linearized `s · z = mu` lands a hair past zero. Letting it set `alpha_p` shortens EVERY primal
        // coordinate while the duals take the full step, and the mismatch
        // lands in stationarity: on notebook 41's process model a held
        // row cut the second step to 0.953, stationarity rose 1.04 ->
        // 2.21, and the loop stopped there with the plan $0.71/h off a
        // re-solve it otherwise reaches to $0.013/h. That surfaced when
        // gh#928 brought constraint-row limits into `rows`, and a held
        // variable bound reaches the same branch (`corrector_ceiling.rs`).
        // The grazing coordinate is held back on its own, by its own
        // fraction to the boundary, below. Any other bound the step
        // reaches still cuts the whole step, so no limit is walked past.
        let grazing: Vec<(usize, bool, Number)> = rows
            .iter()
            .filter(|b| grazes(b, iterate[b.var_row], dir[b.var_row], base, lo, hi))
            .map(|b| {
                let i = b.var_row;
                let slack = if b.lower {
                    iterate[i] - lo[i]
                } else {
                    hi[i] - iterate[i]
                };
                (i, b.lower, slack)
            })
            .collect();
        let cutting: Vec<crate::backsolver::BoundRow> = rows
            .iter()
            .filter(|b| !grazes(b, iterate[b.var_row], dir[b.var_row], base, lo, hi))
            .copied()
            .collect();
        let (sl, dsl) = slacks_and_directions(&cutting, &iterate[..n_p], &dir[..n_p], lo, hi, true);
        let (su, dsu) =
            slacks_and_directions(&cutting, &iterate[..n_p], &dir[..n_p], lo, hi, false);
        let alpha_p =
            fraction_to_boundary(&sl, &dsl, &[]).min(fraction_to_boundary(&su, &dsu, &[]));
        let alpha_d = fraction_to_boundary(
            &iterate[off[4]..off[8]],
            &dir[off[4]..off[8]],
            &released_dual,
        );

        for i in 0..off[4] {
            iterate[i] += alpha_p * dir[i];
        }
        // Each grazing coordinate keeps the fraction of its own slack the
        // global rule would have kept, and no more is cut.
        for &(i, lower, slack) in &grazing {
            let floor = (1.0 - TAU) * slack;
            if lower {
                iterate[i] = iterate[i].max(lo[i] + floor);
            } else {
                iterate[i] = iterate[i].min(hi[i] - floor);
            }
        }
        for i in off[4]..off[8] {
            iterate[i] = (iterate[i] + alpha_d * dir[i]).max(1e-14);
        }
        // A released multiplier stays at zero: the bound is out of the
        // active set for the whole correction, not something the
        // iterations decide again each step.
        for &r in &released {
            iterate[r] = 0.0;
        }
        clamp_multipliers(&rows, &mut iterate, lo, hi, mu);

        residual_at(bs, &iterate, pin_rows, deltas, mu, &mut resid)?;
        clear(&mut resid);
        let now = norm(&resid);
        if now < best_residual {
            best_residual = now;
            best.copy_from_slice(&iterate);
        } else {
            // An iteration that did not improve on the best residual
            // seen ends the loop, and the best point is what the
            // caller gets.
            converged = true;
            break;
        }
    }

    // Iterations that started from carried multipliers can end worse than
    // the step handed in. The caller then gets that step back. A NaN best
    // residual cannot reach here: `residual_norm` maps it to infinity.
    if best_residual >= initial_residual {
        best_residual = initial_residual;
        best.copy_from_slice(&handed);
    }

    // the returned point's residual, split by what each block means
    residual_at(bs, &best, pin_rows, deltas, mu, &mut resid)?;
    clear(&mut resid);
    let part = |a: usize, b: usize| norm(&resid[off[a]..off[b]]);
    let (stationarity, feasibility, complementarity) = (part(0, 2), part(2, 4), part(4, 8));

    let step: Vec<Number> = best.iter().zip(base).map(|(&v, &b)| v - b).collect();
    // Stated as a promise rather than inferred from the residual: the
    // point handed back is finite. With `residual_norm` in place a NaN
    // iterate can no longer win the `now < best_residual` comparison,
    // so `best` is the caller's own clamped step at worst -- but the
    // whole of gh#845 was a NaN reaching a caller wearing a report that
    // said it had not, and a screen here is one pass over `dim`.
    if !step.iter().all(|v| v.is_finite()) {
        return Err(CorrectorError::Failed(
            "corrector: the corrected step is not finite. The predicted \
             point is outside the domain of the model's functions (an \
             unbounded variable driven into a log, a sqrt or a reciprocal, \
             say). Bound the variable or take a smaller perturbation."
                .into(),
        ));
    }
    Ok((
        step,
        CorrectorReport {
            iterations,
            residual: best_residual,
            initial_residual,
            converged,
            released: released.len(),
            pinned: pinned.len(),
            stationarity,
            feasibility,
            complementarity,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backsolver::BoundRow;

    const MU: Number = 1e-8;

    /// gh#845 at the arithmetic. `residual_at` produces the residual
    /// this norms, and a fixture that goes non-finite only *inside* the
    /// loop -- rather than at the point the iterations start from, which
    /// `tests/issue_845_nonfinite_residual.rs` reaches -- is hard to
    /// build on purpose, since the models that leave a domain leave it
    /// at the predicted point. The branch is one line either way, so it
    /// is pinned here instead of through a model.
    #[test]
    fn a_non_finite_entry_norms_to_infinity_rather_than_being_swallowed() {
        // The historical defect: `fold(0.0, f64::max)` returns the other
        // operand at a NaN, so this vector normed to 0.0 and beat every
        // finite residual the loop had seen.
        assert_eq!(residual_norm(&[Number::NAN; 4]), Number::INFINITY);
        assert_eq!(
            residual_norm(&[1e-3, Number::NAN, 2e-3]),
            Number::INFINITY,
            "one NaN among finite entries is still no residual"
        );
        assert_eq!(residual_norm(&[Number::INFINITY, 0.0]), Number::INFINITY);
        assert_eq!(residual_norm(&[Number::NEG_INFINITY]), Number::INFINITY);
        // and the ordinary case is unchanged.
        assert_eq!(residual_norm(&[]), 0.0);
        assert_eq!(residual_norm(&[-3.0, 1.0, 2.0]), 3.0);
        // The consequence the stopping rule cares about: infinity never
        // wins `now < best_residual`, where 0.0 always did.
        let beats_the_best_seen = residual_norm(&[Number::NAN]) < 1e-30;
        assert!(!beats_the_best_seen);
    }

    /// `hold_what_the_step_holds`, one branch per case, on one lower bound
    /// on `x0` that the base solve held: slack `1e-3`, multiplier `10`,
    /// so `z / s = 1e4` and, at `mu = 1e-2`, the multiplier is `mu / s`.
    /// The suites reach only the capped case (gh#1445 review), so the
    /// rest are pinned here.
    fn hold_at(x0: Number, z0: Number) -> Number {
        let rows = [BoundRow {
            row: 2,
            var_row: 0,
            lower: true,
        }];
        let base = [1e-3, 0.0, 10.0, 0.0];
        let mut it = [x0, 0.0, z0, 0.0];
        let lo = [0.0, Number::NEG_INFINITY];
        let hi = [Number::INFINITY, Number::INFINITY];
        hold_what_the_step_holds(&rows, &base, &mut it, &lo, &hi, 1e-2);
        it[2]
    }

    #[test]
    fn a_held_bound_whose_slack_shrank_keeps_its_base_multiplier() {
        // s = 5e-4: mu / s = 20 is above the base 10, so the base binds.
        assert_eq!(hold_at(5e-4, -0.1), 10.0);
    }

    #[test]
    fn a_held_bound_whose_slack_grew_is_capped_at_mu_over_s() {
        // s = 2e-3, still inside the release test's 10 * s_base: mu / s = 5.
        assert_eq!(hold_at(2e-3, -0.1), 1e-2 / 2e-3);
    }

    #[test]
    fn a_roundoff_negative_or_positive_multiplier_is_left_as_predicted() {
        assert_eq!(hold_at(2e-3, -1e-12), -1e-12);
        assert_eq!(hold_at(2e-3, 0.3), 0.3);
    }

    #[test]
    fn a_bound_the_step_releases_is_left_to_released_rows() {
        // s = 0.1 > 10 * s_base: released, so its multiplier is not carried.
        assert_eq!(hold_at(0.1, -0.1), -0.1);
    }

    /// Two variables, one bound row each: a lower bound on `x0` and an
    /// upper bound on `x1`. The compound layout puts the multipliers
    /// after the primal block, which is all `clamp_multipliers` needs.
    fn rows() -> Vec<BoundRow> {
        vec![
            BoundRow {
                row: 2,
                var_row: 0,
                lower: true,
            },
            BoundRow {
                row: 3,
                var_row: 1,
                lower: false,
            },
        ]
    }

    /// `[x0, x1, z0, z1]` with both variables a unit inside their
    /// bounds, so each band is `[mu / kappa, kappa * mu]`.
    fn iterate(z0: Number, z1: Number) -> Vec<Number> {
        vec![1.0, 9.0, z0, z1]
    }

    const LO: [Number; 2] = [0.0, 0.0];
    const HI: [Number; 2] = [10.0, 10.0];

    #[test]
    fn a_multiplier_inside_the_band_is_left_alone() {
        let mut it = iterate(1.0, 2.0);
        clamp_multipliers(&rows(), &mut it, &LO, &HI, MU);
        assert_eq!((it[2], it[3]), (1.0, 2.0));
    }

    #[test]
    fn a_multiplier_above_the_band_comes_down_to_it() {
        // the slack is 1.0 on both, so the ceiling is kappa * mu
        let ceiling = 1e10 * MU;
        let mut it = iterate(1e6, 1e6);
        clamp_multipliers(&rows(), &mut it, &LO, &HI, MU);
        assert_eq!(
            (it[2], it[3]),
            (ceiling, ceiling),
            "both should land on the ceiling {ceiling}",
        );
    }

    #[test]
    fn a_multiplier_below_the_band_comes_up_to_it() {
        let floor = MU / 1e10;
        let mut it = iterate(1e-30, 1e-30);
        clamp_multipliers(&rows(), &mut it, &LO, &HI, MU);
        assert_eq!((it[2], it[3]), (floor, floor));
    }

    #[test]
    fn the_band_moves_with_the_slack() {
        // x0 a hundredth off its lower bound, x1 a hundredth off its
        // upper. Both bands are a hundred times higher than at a slack
        // of one, and the upper bound reads its slack from the other
        // side.
        let mut it = vec![0.01, 9.99, 1e6, 1e6];
        clamp_multipliers(&rows(), &mut it, &LO, &HI, MU);
        let ceiling = 1e10 * MU / 0.01;
        assert!(
            (it[2] - ceiling).abs() < 1e-9 * ceiling && (it[3] - ceiling).abs() < 1e-9 * ceiling,
            "want {ceiling} on both, got {} and {}",
            it[2],
            it[3],
        );
    }

    #[test]
    fn a_released_multiplier_stays_at_zero() {
        // A released bound is held at zero for the whole correction,
        // so the clamp must not lift it back into the band.
        let mut it = iterate(0.0, -1.0);
        clamp_multipliers(&rows(), &mut it, &LO, &HI, MU);
        assert_eq!((it[2], it[3]), (0.0, -1.0));
    }

    #[test]
    fn a_coordinate_outside_its_bound_is_skipped() {
        // No positive slack means no band to clamp into, and dividing
        // by it would produce a sign the barrier cannot use.
        let mut it = vec![-1.0, 11.0, 1e6, 1e6];
        clamp_multipliers(&rows(), &mut it, &LO, &HI, MU);
        assert_eq!((it[2], it[3]), (1e6, 1e6));
    }

    #[test]
    fn the_fraction_rule_stops_short_of_zero() {
        // A direction that would drive an entry to zero is cut to TAU
        // of the way, and one that only increases is taken whole.
        assert_eq!(fraction_to_boundary(&[1.0], &[-1.0], &[]), TAU);
        assert_eq!(fraction_to_boundary(&[1.0], &[1.0], &[]), 1.0);
        assert_eq!(fraction_to_boundary(&[2.0, 1.0], &[-1.0, -1.0], &[]), TAU);
        // the tightest entry decides
        assert_eq!(fraction_to_boundary(&[1.0], &[-4.0], &[]), TAU / 4.0);
        // a zero entry would set the step to zero, and a skipped one
        // must not: this is what freezes every multiplier once a bound
        // is released (gh#733 review)
        assert_eq!(fraction_to_boundary(&[0.0, 1.0], &[-1.0, -1.0], &[]), 0.0);
        assert_eq!(fraction_to_boundary(&[0.0, 1.0], &[-1.0, -1.0], &[0]), TAU);
    }

    /// The base point of the tests below. The solve left `x0` on its lower
    /// bound, slack `1e-9` against a multiplier of `9`, and `x1` one unit
    /// inside its upper bound with a multiplier of `1e-8`.
    const ACTIVE_BASE: [Number; 4] = [1e-9, 9.0, 9.0, 1e-8];

    /// `estimate_active_multipliers` on [`ACTIVE_BASE`] at `it`, with the
    /// stationarity residuals `r0` and `r1` at the two variables.
    fn estimated(
        mut it: Vec<Number>,
        r0: Number,
        r1: Number,
        released: &[usize],
        pinned: &[(usize, Number)],
        put_back: &[usize],
        factor: Option<&[Number]>,
    ) -> Vec<Number> {
        let put_back = put_back.iter().copied().collect();
        estimate_active_multipliers(
            &rows(),
            &ACTIVE_BASE,
            &it.clone(),
            &mut it,
            &[r0, r1, 0.0, 0.0],
            factor,
            &LO,
            &HI,
            MU,
            released,
            pinned,
            &put_back,
        );
        it
    }

    #[test]
    fn an_active_bound_takes_the_multiplier_its_stationarity_row_gives() {
        // A lower bound: the residual adds to the multiplier. The slack is
        // the step's own, so the coordinate stays where the step put it.
        let it = estimated(vec![5e-10, 9.0, 3.0, 1e-8], -1.0, 0.0, &[], &[], &[], None);
        assert_eq!((it[0], it[2]), (5e-10, 2.0));
        // x1's bound is inactive, so nothing reads the residual at x1.
        let it = estimated(vec![5e-10, 9.0, 3.0, 1e-8], 0.0, 7.0, &[], &[], &[], None);
        assert_eq!((it[1], it[3]), (9.0, 1e-8));
    }

    #[test]
    fn the_estimate_is_in_natural_units() {
        // The residual is in the engine's scaled frame, and the factor at
        // the multiplier's row converts it.
        let f = [1.0, 1.0, 4.0, 1.0];
        let it = estimated(
            vec![5e-10, 9.0, 3.0, 1e-8],
            0.5,
            0.0,
            &[],
            &[],
            &[],
            Some(&f),
        );
        assert_eq!(it[2], 5.0);
    }

    #[test]
    fn an_estimate_too_small_for_an_active_bound_leaves_the_multiplier() {
        // Negative: the bound should leave the active set, which the
        // corrector does not decide.
        let it = estimated(vec![5e-10, 9.0, 3.0, 1e-8], -5.0, 0.0, &[], &[], &[], None);
        assert_eq!(it[2], 3.0);
        // Positive, and `mu / z = 1e-4` is far inside the bound.
        let it = estimated(
            vec![5e-10, 9.0, 3.0, 1e-8],
            -3.0 + 1e-4,
            0.0,
            &[],
            &[],
            &[],
            None,
        );
        assert_eq!(it[2], 3.0);
    }

    #[test]
    fn a_coordinate_the_corrector_put_back_takes_the_slack_complementarity_gives() {
        let margin = put_back_margin(ACTIVE_BASE[0]);
        let it = estimated(vec![margin, 9.0, 3.0, 1e-8], 1.0, 0.0, &[], &[], &[2], None);
        assert_eq!((it[0], it[2]), (MU / 4.0, 4.0));
    }

    #[test]
    fn a_coordinate_the_corrector_put_back_never_moves_closer_to_its_bound() {
        // A multiplier of 1e3 gives `mu / z = 1e-11`, inside the margin.
        let margin = put_back_margin(ACTIVE_BASE[0]);
        let it = estimated(
            vec![margin, 9.0, 3.0, 1e-8],
            997.0,
            0.0,
            &[],
            &[],
            &[2],
            None,
        );
        assert_eq!((it[0], it[2]), (margin, 1e3));
    }

    #[test]
    fn a_released_bound_keeps_its_zero_multiplier() {
        let it = estimated(vec![0.5, 9.0, 0.0, 1e-8], 2.0, 0.0, &[2], &[], &[], None);
        assert_eq!((it[0], it[2]), (0.5, 0.0));
    }

    #[test]
    fn a_bound_the_step_brings_onto_its_limit_gets_a_multiplier() {
        // An upper bound: the residual subtracts from the multiplier. The
        // step carried x1 past its bound, and the corrector put it back.
        let s = 1e-9;
        let on = vec![5e-10, HI[1] - s, 3.0, 1e-8];
        let it = estimated(on.clone(), 0.0, -2.0, &[], &[(1, 0.0)], &[3], None);
        assert_eq!(it[3], 2.0 + 1e-8);
        assert!(
            (HI[1] - it[1] - MU / it[3]).abs() < 1e-14,
            "{}",
            HI[1] - it[1]
        );
        // With no multiplier in the stationarity row to read, the bound
        // gets what the barrier problem assigns at its slack.
        let it = estimated(on.clone(), 0.0, 0.0, &[], &[(1, 0.0)], &[3], None);
        assert_eq!(it[1], on[1]);
        let s_on = HI[1] - on[1];
        assert_eq!(it[3], MU / s_on);
    }

    #[test]
    fn a_variable_with_both_bounds_active_is_skipped() {
        // x0 between two bounds that are both active at the base point.
        let rows = [
            BoundRow {
                row: 2,
                var_row: 0,
                lower: true,
            },
            BoundRow {
                row: 3,
                var_row: 0,
                lower: false,
            },
        ];
        let base = [1e-9, 0.0, 9.0, 9.0];
        let mut it = [1e-9, 0.0, 3.0, 3.0];
        estimate_active_multipliers(
            &rows,
            &base,
            &it.clone(),
            &mut it,
            &[1.0, 0.0, 0.0, 0.0],
            None,
            &[0.0, 0.0],
            &[2e-9, 10.0],
            MU,
            &[],
            &[],
            &std::collections::HashSet::new(),
        );
        assert_eq!((it[2], it[3]), (3.0, 3.0));
    }

    #[test]
    fn a_pinned_row_loses_the_term_its_bound_row_carries() {
        // s = 1e-9 on x1's upper bound, where `mu / s^2 = 1e10`.
        let s = 1e-9;
        let x1 = HI[1] - s;
        let s = HI[1] - x1;
        let whole = MU / (s * s);
        // A multiplier of zero leaves the whole term.
        let mut pinned = [(1, whole)];
        reduce_pinned_terms(&rows(), &[1.0, x1, 1.0, 0.0], &mut pinned, &LO, &HI, MU);
        assert_eq!(pinned[0].1, whole);
        // The multiplier complementarity gives, `mu / s`, takes all of it.
        let mut pinned = [(1, whole)];
        reduce_pinned_terms(&rows(), &[1.0, x1, 1.0, MU / s], &mut pinned, &LO, &HI, MU);
        assert!(pinned[0].1 <= 1e-6 * whole, "{}", pinned[0].1);
        // A larger one leaves nothing, and the term never goes negative.
        let mut pinned = [(1, whole)];
        reduce_pinned_terms(&rows(), &[1.0, x1, 1.0, 1e3], &mut pinned, &LO, &HI, MU);
        assert_eq!(pinned[0].1, 0.0);
    }

    #[test]
    fn a_step_toward_the_bound_from_zero_slack_grazes() {
        // x0 sits exactly on its lower bound. A step of 2e-26 toward the
        // bound leaves `x + dx` equal to the bound in floating point, so
        // the overshoot reads zero, and the coordinate is still exempt
        // from the fraction-to-boundary rule.
        let r = rows();
        assert!(grazes(&r[0], 0.0, -2e-26, &ACTIVE_BASE, &LO, &HI));
        // A step away from the bound is not a crossing.
        assert!(!grazes(&r[0], 0.0, 2e-26, &ACTIVE_BASE, &LO, &HI));
        // A step past the margin still cuts the step.
        assert!(!grazes(&r[0], 0.0, -1e-3, &ACTIVE_BASE, &LO, &HI));
        // x1's bound is inactive at the base point, so it never qualifies.
        assert!(!grazes(&r[1], 10.0, 2e-26, &ACTIVE_BASE, &LO, &HI));
    }
}
