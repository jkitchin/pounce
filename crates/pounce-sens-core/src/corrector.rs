//! Newton iterations on the barrier system, against the held factor.
//!
//! A parametric step is the first-order prediction of where the
//! solution moves. It leaves a residual in the barrier KKT system at
//! the perturbed parameter values, and that residual can be driven
//! down by Newton iterations that reuse the converged factorization,
//! so each one costs two back-solves rather than a factorization.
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

use crate::backsolver::BoundRow;
use crate::barrier::{BarrierIterate, HELD_EXPONENT, slack_exponents};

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
/// caller handed in. When they are equal the corrector made no progress,
/// which happens when the perturbation needs a bound the base point held
/// to leave. Each is the largest entry of a vector whose rows carry
/// different units, so what the iterations bought is `reduction`, which
/// carries none.
#[derive(Debug, Clone, PartialEq)]
pub struct CorrectorReport {
    /// Iterations taken. Each costs a back-solve for its direction and one
    /// for how far it left the model's equations from met.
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
    /// The share of the handed step's residual left at the returned point,
    /// 1 when that step is what came back.
    ///
    /// It starts as the smaller of two ratios. One is `residual` over
    /// `initial_residual`. The other weighs each row before taking the
    /// largest ([`work_norm`]). The first alone compares a stationarity row
    /// with a feasibility row in whatever units the model has, and with one
    /// variable in units `1e6` times smaller it threw away a correction
    /// that took the error from `0.48` to `1.9e-4` (gh#1450). The second
    /// alone says nothing where every multiplier is zero, as in a square
    /// system with no objective.
    ///
    /// Neither says anything about one equation whose multiplier is zero
    /// among others whose are not, such as the one that defines a state the
    /// objective does not see. So this is never below the share left of how
    /// far the model's equations still ask a variable to move
    /// ([`need_norm`]), once that is worth counting.
    pub reduction: Number,
    /// True when the loop stopped because an iteration failed to
    /// improve on the best residual seen, by the measures
    /// [`Self::reduction`] takes, rather than because it ran out of
    /// budget.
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
        self.reduction < 1.0
    }
}

/// `now / before`, and 1 where that is no reduction: `now` is not smaller,
/// or `before` is already zero.
fn share(now: Number, before: Number) -> Number {
    if now < before { now / before } else { 1.0 }
}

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

/// The largest entry of a residual with every row in the objective's units,
/// so that a change of units leaves it alone.
///
/// A stationarity or feasibility row is weighed by how far the unknown it
/// pairs with moved from `base`, at whichever of `points` moved it furthest.
/// The product is the objective's change along that row, the unit a
/// complementarity row already has. Two residuals compare only under the
/// same `points`.
///
/// `rows` is the engine's row factor, and `n` the length of the primal and
/// equality multiplier blocks, the rows that get weighed.
fn work_norm(
    resid: &[Number],
    rows: Option<&[Number]>,
    base: &[Number],
    points: &[&[Number]],
    n: usize,
) -> Number {
    let weighed: Vec<Number> = resid
        .iter()
        .enumerate()
        .map(|(i, &r)| {
            let e = rows.map_or(1.0, |e| e[i]);
            let r = if e == 0.0 { r } else { r / e };
            if i < n {
                let moved = |p: &&[Number]| (p[i] - base[i]).abs();
                r * points.iter().map(moved).fold(0.0, Number::max)
            } else {
                r
            }
        })
        .collect();
    residual_norm(&weighed)
}

/// How far the model's equations still ask a coordinate to move, as the
/// largest share of what it has moved already.
///
/// `need` is the primal part of the operator's answer to the feasibility rows
/// alone. Both lengths are in the coordinate's own units, so the share has
/// none. A coordinate that moved less than [`RESOLVED`] of its size is
/// measured against that, and one that is zero and did not move has no length
/// to be measured against and is left out. `held` names the coordinates the correction holds
/// on a bound, which complementarity places and not the equations.
fn need_norm(
    need: &[Number],
    base: &[Number],
    points: &[&[Number]],
    held: &std::collections::HashSet<usize>,
) -> Number {
    let shares: Vec<Number> = need
        .iter()
        .enumerate()
        .filter(|&(i, &d)| d != 0.0 && !held.contains(&i))
        .map(|(i, &d)| {
            let span = points.iter().fold(0.0_f64, |a, p| {
                a.max((p[i] - base[i]).abs()).max(RESOLVED * p[i].abs())
            });
            if span > 0.0 { d / span } else { 0.0 }
        })
        .collect();
    residual_norm(&shares)
}

/// The barrier residual's blocks, in the compound layout's order.
///
/// Assembled from the trial iterate's calculated quantities, with the
/// parametric shift applied to the equality rows the caller pinned:
/// the corrector is aiming at the perturbed problem, whose equality
/// constraints sit at the shifted right-hand side.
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

/// One bound of the corrected point, with what the base point says about it.
///
/// Every length the corrector compares a slack against comes from here, and
/// each is a multiple of the bound's own base slack. A slack carries the
/// units of its variable, so a fixed length, or one scaled by `1 + |x|`,
/// decides differently for the same model in other units: at a variable
/// measured in units `1e3` times smaller the corrector kept a bound's old
/// multiplier, and stopped 1.6 from a re-solve it otherwise reaches to
/// `1e-9` (gh#1450). The base slack changes with the units exactly as the
/// slack it is compared with does.
#[derive(Clone, Copy, Debug)]
struct Bound {
    /// Bound-multiplier row in the compound vector.
    row: usize,
    /// Primal row of the coordinate it bounds.
    var_row: usize,
    lower: bool,
    /// Where the bound sits.
    limit: Number,
    /// The slack the solve left, and the multiplier.
    s_base: Number,
    z_base: Number,
    /// Whether the converged factor holds the coordinate on this bound. See
    /// [`slack_exponents`].
    held: bool,
    /// The barrier level in natural units, `s · z` on the central path. See
    /// [`BarrierIterate::natural_mu`].
    mu: Number,
}

impl Bound {
    /// The slack `x` leaves.
    fn slack(&self, x: &[Number]) -> Number {
        self.slack_at(x[self.var_row])
    }

    /// The slack at the coordinate value `v`.
    fn slack_at(&self, v: Number) -> Number {
        if self.lower {
            v - self.limit
        } else {
            self.limit - v
        }
    }

    /// The coordinate value at slack `s`.
    fn at_slack(&self, s: Number) -> Number {
        if self.lower {
            self.limit + s
        } else {
            self.limit - s
        }
    }

    /// The smallest slack floating point resolves here: a few units in the
    /// last place of the bound and of the coordinate. It is a property of
    /// the numbers and not a tolerance, and it is zero at a bound of zero
    /// the coordinate sits on.
    fn roundoff(&self) -> Number {
        8.0 * Number::EPSILON * self.limit.abs().max(self.at_slack(self.s_base).abs())
    }

    /// How far inside the bound the corrector holds a coordinate it puts
    /// back.
    ///
    /// A bound the solve held gets [`HELD_MARGIN`] of the slack it had. One
    /// it did not hold starts from a slack of the variable's own size, and
    /// gets [`FREE_MARGIN`] of that.
    fn put_back_margin(&self) -> Number {
        let share = if self.held { HELD_MARGIN } else { FREE_MARGIN };
        (share * self.s_base).max(self.roundoff())
    }

    /// The largest slack at which a bound the solve held still counts as on
    /// its limit.
    fn reach(&self) -> Number {
        (OFF_BOUND * self.s_base).max(self.roundoff())
    }

    /// Whether a multiplier `z` puts the coordinate on the bound: whether the
    /// slack complementarity gives it, `mu / z`, is one the bound can have
    /// while it is active.
    fn active_with(&self, z: Number) -> bool {
        let share = if self.held { SAME_BOUND } else { NEW_BOUND };
        z > 0.0 && self.mu / z <= (share * self.s_base).max(self.roundoff())
    }

    /// A multiplier large enough to hold the coordinate on a bound the step
    /// carried it `past`, where the step did `work` on the objective.
    ///
    /// Moving the coordinate the whole way, `D = s_base + past`, took at
    /// most about that work, so its curvature is at most `work / D²`, and
    /// bringing it back `past` takes a force of `past · work / D²`. That is
    /// a scale and not a bound, since a coordinate can be tied to the
    /// perturbation more tightly than to the objective, and
    /// [`FORCE_MARGIN`] leaves room.
    ///
    /// The barrier's own multiplier at the put-back slack, `mu / s`, is
    /// usually far above this. It is not where the solve ended at a very
    /// small `mu`: at gh#1450's `c = 1e6` the engine multiplied the
    /// objective by `5e9` and `mu` is `1.8e-19` in the model's units. The
    /// bound then carried `3e-8` against a force of `3.1`, the operator let
    /// the coordinate through it, and the first iteration was cut to
    /// `1e-8` of its length.
    fn holding_force(&self, past: Number, work: Number) -> Number {
        let travel = self.s_base + past;
        if past > 0.0 && travel > 0.0 {
            FORCE_MARGIN * work * past / (travel * travel)
        } else {
            0.0
        }
    }
}

/// How far the corrector moved each coordinate it put back inside a bound,
/// by the bound's multiplier row.
type PutBack = std::collections::HashMap<usize, Number>;

// The thresholds below were measured over the corrected steps of
// `corrector_ceiling.rs`, `notebook_calcs_over_engines.rs`,
// `sens_resolve_oracle.rs`, `sens_invariance_legs.rs`,
// `issue_1450_change_of_variables.rs`, `issue_828_capped_bound_multipliers.rs`
// and `corrector_predicted_operator.rs`: about 11000 bounds, 2100 of them
// with a multiplier estimate. Lengths are in base slacks.

/// How many base slacks a held coordinate has to end from its bound to have
/// left it, and how many the full step may land past it and still count as
/// on it.
///
/// Measured: the ones that stay end at `3.4` or less and the ones that leave
/// at `87` or more.
const OFF_BOUND: Number = 10.0;
/// How far the model's equations may still ask a coordinate to move, as a
/// share of what it has moved ([`need_norm`]), before an iteration that
/// raised it is refused.
///
/// Measured over the 8401 iterations of the `pounce-sensitivity` suites:
/// where an iteration raises it, it ends at `2.8e-8` or less, or at `0.27` or
/// more. All of the second kind are on the `unseen_state` fixture of
/// `issue_1450_change_of_variables.rs`, at iterations that carry the state
/// away.
const STILL_ASKED: Number = 1e-2;
/// The share of its size below which a coordinate's movement is not what its
/// need is measured by ([`need_norm`]). With [`STILL_ASKED`] it lets an
/// equation be off by `1e-8` of the coordinate, about what a solve leaves.
///
/// It is for a coordinate that a constraint row holds. `pur` of the `recycle`
/// fixture moves `1e-12` there, and asks for `2e-9` more after an iteration
/// that is otherwise good, because the ceiling on that row's stiffness lets
/// it give. Measured against `1e-12` or `1.5e-8` that refused the iteration
/// and left the answer `1.2e-2` off.
const RESOLVED: Number = 1e-6;
/// See [`Bound::put_back_margin`].
const HELD_MARGIN: Number = 1e-2;
/// See [`Bound::put_back_margin`].
const FREE_MARGIN: Number = 1e-10;
/// See [`Bound::active_with`]. Measured: a held bound's estimate gives it a
/// slack of `2.0` or less where it is positive, and nothing measured reaches
/// the other side.
const SAME_BOUND: Number = 100.0;
/// See [`Bound::active_with`]. Measured: the estimate for a bound the step
/// newly reaches gives it a slack of `1.9e-6` or less, or of `1.8e-2` or
/// more, and a bound the step does not reach keeps `0.10` or more.
const NEW_BOUND: Number = 1e-4;
/// How far above its scale [`Bound::holding_force`] puts a multiplier. The
/// force needed read `0.5` to `34` times the scale on gh#1450's model. Short
/// of it the coordinate walks through its bound. Too large costs nothing
/// until the multiplier is `1 / (1 - TAU) = 2000` times the force, where
/// bringing it down in one iteration starts to cut the dual step.
const FORCE_MARGIN: Number = 1e3;

/// The bounds of a solve, read once at its converged point.
///
/// `base`, `lo` and `hi` are in natural units.
fn bounds_at<E: BarrierIterate + ?Sized>(
    bs: &E,
    rows: &[BoundRow],
    base: &[Number],
    lo: &[Number],
    hi: &[Number],
) -> Option<Vec<Bound>> {
    let exponents = slack_exponents(bs, rows, base, lo, hi)?;
    Some(
        rows.iter()
            .zip(exponents)
            .map(|(b, t)| {
                let limit = if b.lower {
                    lo[b.var_row]
                } else {
                    hi[b.var_row]
                };
                let x = base[b.var_row];
                let (z_base, mu) = (base[b.row], bs.natural_mu(b.row));
                let mut s_base = if b.lower { x - limit } else { limit - x };
                if s_base <= 0.0 && z_base > 0.0 {
                    // an engine that reports its point clipped onto the
                    // bound: the slack its multiplier implies
                    s_base = mu / z_base;
                }
                Bound {
                    row: b.row,
                    var_row: b.var_row,
                    lower: b.lower,
                    limit,
                    s_base,
                    z_base,
                    held: t >= HELD_EXPONENT,
                    mu,
                }
            })
            .collect(),
    )
}

/// Whether the full step `x + dx` carries the coordinate past its bound by
/// too little to cut the step for. The iterate sits on such a bound, and
/// the Newton step lands it a hair past because it linearizes `s · z = mu`
/// around a slack of order `mu / z`.
///
/// A bound the base solve held may be past by [`Bound::reach`]. One the
/// step newly brings onto its limit may be past by [`Bound::roundoff`]
/// alone, which is where a landing on the limit itself reads when `mu / z`
/// is below it, and otherwise keeps cutting the step: where the predictor
/// hands over several such crossings the operator is the wrong system, and
/// a full step on it moves the answer away from the re-solve while the
/// residual falls (notebook 36, case B: `mode="linear"` went from 0.564
/// uncorrected to 0.72 after one iteration when those bounds were exempted
/// too).
///
/// A coordinate with exactly zero slack counts when the step points at its
/// bound, however small the step. In floating point `x + dx` then equals
/// the bound and the overshoot reads zero, and without this case the
/// fraction-to-boundary rule returns a step length of zero for the whole
/// iteration.
fn grazes(b: &Bound, x: Number, dx: Number) -> bool {
    let toward = if b.lower { dx < 0.0 } else { dx > 0.0 };
    let past = -b.slack_at(x + dx);
    let allowed = if b.held { b.reach() } else { b.roundoff() };
    toward && past >= 0.0 && past <= allowed
}

/// Moves the coordinate of each bound the correction holds by what the
/// bound's own complementarity row says, `z ds + s dz = mu - s z` with `z`
/// and `s` on the left from `at`, the point the operator was assembled at.
///
/// The step satisfies that row already, unless the engine lowered `z / s` to
/// what its factorization can represent. The coordinate then moves too far
/// by the ratio of the two. On notebook 41's `purity_spec`, where `z / s` is
/// 33 times over the ceiling, a slack that belongs at `1.0e-12` went to
/// `3.5e-11` on one iteration and `1.1e-9` past the limit on the next.
/// Neither length means anything to the model, but the overshoot cut every
/// other coordinate to 0.03 of its step, and at `dq = -3` the correction
/// stopped `5.6e-3` from the re-solve it now reaches to `4.6e-10`
/// (`test_corrector_grazing_bound.py`).
///
/// `held` names the multiplier rows of the bounds the correction holds
/// from the base point. A variable with two of them is left alone.
fn follow_held_rows(
    bounds: &[Bound],
    held: &std::collections::HashSet<usize>,
    at: &[Number],
    iterate: &[Number],
    dir: &mut [Number],
) {
    let on: Vec<&Bound> = bounds.iter().filter(|b| held.contains(&b.row)).collect();
    let mut bounds_of: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    for b in &on {
        *bounds_of.entry(b.var_row).or_default() += 1;
    }
    for b in on {
        let (s0, z0) = (b.slack(at), at[b.row]);
        if bounds_of[&b.var_row] > 1 || !(z0 > 0.0) {
            continue;
        }
        let ds = (b.mu - b.slack(iterate) * iterate[b.row] - s0 * dir[b.row]) / z0;
        if ds.is_finite() {
            dir[b.var_row] = if b.lower { ds } else { -ds };
        }
    }
}

/// The largest step from `val` along `dir` that keeps every entry of a
/// positive quantity at or above `1 - TAU` of where it started.
/// `skip` names entries to leave out, by position in `val`. A released
/// multiplier is held at zero for the whole correction, and zero is not
/// a positive quantity: `-TAU * 0 / d` is exactly zero, so leaving one
/// in with a negative direction sets the step length to zero and
/// freezes every other entry with it.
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

/// The slacks a primal point sits at, per bound, and the direction those
/// slacks move under a primal direction.
fn slacks_and_directions(
    bounds: &[Bound],
    x: &[Number],
    dx: &[Number],
) -> (Vec<Number>, Vec<Number>) {
    bounds
        .iter()
        .map(|b| {
            let d = dx[b.var_row];
            (b.slack(x), if b.lower { d } else { -d })
        })
        .unzip()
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
/// solve held it and the step ends the variable more than
/// [`Bound::reach`] from it. Reading the
/// primal endpoint works for every mode: `fix_relax` and `path` have
/// already applied their releases by the time the step is handed over,
/// and the plain step shows the same crossing in the coordinate it
/// carries past the bound.
fn released_rows(bounds: &[Bound], end: &[Number]) -> Vec<usize> {
    bounds
        .iter()
        .filter(|b| b.held && b.s_base > 0.0 && b.slack(end) > b.reach())
        .map(|b| b.row)
        .collect()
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
/// Floored at the positivity limit, such a multiplier leaves a bound the
/// predictor decided to hold with next to no stiffness, and the iterations
/// walk the variable off it while the residual falls (gh#1443: notebook 36
/// at 10 percent, `v1[8]` held at 0.1667 by the step and by a re-solve,
/// corrected to 0.2230). The base multiplier is what the solve held the bound with, so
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
fn hold_what_the_step_holds(bounds: &[Bound], iterate: &mut [Number]) {
    let released: std::collections::HashSet<usize> =
        released_rows(bounds, iterate).into_iter().collect();
    for b in bounds {
        let s = b.slack(iterate);
        if iterate[b.row] < -Z_SIGN_RTOL * b.z_base
            && s > 0.0
            && b.held
            && !released.contains(&b.row)
        {
            iterate[b.row] = b.z_base.min(b.mu / s);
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
///
/// The stiffness is in natural units, like the slack it comes from. The
/// caller takes it into the engine frame for
/// [`BarrierIterate::corrector_operator`].
fn pinned_rows(bounds: &[Bound], end: &[Number], put_back: &PutBack) -> Vec<(usize, Number)> {
    let mut out = Vec::new();
    for b in bounds {
        if b.held {
            continue; // the solve already held this bound
        }
        let s = b.slack(end);
        // On the bound now, and it was not before.
        if s > 0.0 && (put_back.contains_key(&b.row) || s < NEW_BOUND * b.s_base) {
            out.push((b.var_row, b.mu / (s * s)));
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
fn clamp_multipliers(bounds: &[Bound], iterate: &mut [Number]) {
    const KAPPA_SIGMA: Number = 1e10;
    for b in bounds {
        let s = b.slack(iterate);
        if s <= 0.0 || !s.is_finite() {
            continue;
        }
        let z = &mut iterate[b.row];
        if *z <= 0.0 {
            continue; // released, and held there deliberately
        }
        *z = z.clamp(b.mu / (KAPPA_SIGMA * s), KAPPA_SIGMA * b.mu / s);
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
/// is small enough to count as on the limit ([`Bound::active_with`]). A
/// smaller or negative estimate says that the bound is weakly active or
/// should leave the active set. The corrector does not decide that. A bound that was active
/// at the base point then keeps the multiplier
/// [`hold_what_the_step_holds`] left it, and a bound the step newly
/// brings onto its limit gets at least `mu / s`, the multiplier the
/// barrier problem assigns at its slack, and at least what holds it there
/// against a step that did `work` ([`Bound::holding_force`]).
///
/// A coordinate the corrector put back sits at the put-back margin, which
/// is the corrector's own choice of slack. With the multiplier known,
/// complementarity gives the slack, `mu / z`, and the coordinate moves
/// there when that is further inside the bound than the margin. Left at
/// the margin, the first iteration moves the multiplier to fit the slack,
/// and the stationarity row then loses what the estimate gave it. The
/// coordinate never moves closer to the bound than the margin. A slack
/// the step itself produced stays where the step put it.
///
/// `released` names the multiplier rows the step takes out of the active
/// set, which stay at zero, `pinned` the primal rows the step brings onto
/// a bound, and `put_back` the bounds whose coordinate the corrector put
/// back, with how far. A variable with both of its bounds
/// in the active set is skipped, since one row cannot determine two
/// multipliers.
#[allow(clippy::too_many_arguments)]
fn estimate_active_multipliers(
    bounds: &[Bound],
    at: &[Number],
    iterate: &mut [Number],
    resid: &[Number],
    factor: Option<&[Number]>,
    released: &[usize],
    pinned: &[(usize, Number)],
    put_back: &PutBack,
    work: Number,
) {
    use std::collections::{HashMap, HashSet};
    let released: HashSet<usize> = released.iter().copied().collect();
    let pinned: HashSet<usize> = pinned.iter().map(|&(i, _)| i).collect();
    let active: Vec<Bound> = bounds
        .iter()
        .filter(|b| !released.contains(&b.row))
        .filter(|b| {
            let s = b.slack(iterate);
            s > 0.0
                && s.is_finite()
                && (b.held
                    || (pinned.contains(&b.var_row)
                        && (put_back.contains_key(&b.row) || s < NEW_BOUND * b.s_base)))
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
        if b.active_with(estimate) {
            iterate[b.row] = estimate;
            let s_new = b.mu / estimate;
            if put_back.contains_key(&b.row) && s_new > b.slack(iterate) {
                iterate[i] = b.at_slack(s_new);
            }
        } else if !b.held {
            let past = put_back.get(&b.row).copied().unwrap_or(0.0);
            iterate[b.row] = estimate
                .max(b.mu / b.slack(iterate))
                .max(b.holding_force(past, work));
        }
    }
}

/// Gives each variable on an active bound the multiplier that closes its
/// stationarity row, and moves the error into the complementarity row, where
/// it is `s` times as large.
///
/// The row is linear in the bound's own multiplier and nothing else reads
/// that multiplier, so no function of the model is evaluated again: `resid`,
/// the residual at `iterate`, is updated in place. The iterations measure
/// their progress by the largest entry of `resid`, whose rows carry
/// different units. In a stationarity row the unit is the objective's over
/// the variable's, and with a variable in units `1e6` times larger an error
/// that only moves its multiplier in the eleventh digit outweighed every
/// other row and ended the iterations on the point before (gh#1450).
///
/// `active` names the rows of the bounds the correction holds. A row whose
/// multiplier would not come out positive is left alone, since its bound is
/// asking to leave, and so is a variable with two bounds in the set.
fn close_active_rows(
    bounds: &[Bound],
    active: &std::collections::HashSet<usize>,
    iterate: &mut [Number],
    resid: &mut [Number],
    factors: Option<(&[Number], &[Number])>,
) {
    let on: Vec<&Bound> = bounds.iter().filter(|b| active.contains(&b.row)).collect();
    let mut bounds_of: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    for b in &on {
        *bounds_of.entry(b.var_row).or_default() += 1;
    }
    for b in on {
        let r = resid[b.var_row];
        let s = b.slack(iterate);
        if bounds_of[&b.var_row] > 1 || !r.is_finite() || !(s > 0.0) {
            continue;
        }
        let (e, f) = factors.map_or((1.0, 1.0), |(e, f)| (e[b.row], f[b.row]));
        let dz = if b.lower { r * f } else { -r * f };
        if iterate[b.row] + dz > 0.0 {
            iterate[b.row] += dz;
            resid[b.var_row] = 0.0;
            resid[b.row] += e * s * dz;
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
fn reduce_pinned_terms(bounds: &[Bound], iterate: &[Number], pinned: &mut [(usize, Number)]) {
    for p in pinned.iter_mut() {
        let mut own: Number = 0.0;
        let mut term = 0.0;
        let mut s_min = Number::INFINITY;
        for b in bounds.iter().filter(|b| b.var_row == p.0) {
            let s = b.slack(iterate);
            if s > 0.0 {
                own = own.max(iterate[b.row] / s);
                if s < s_min {
                    s_min = s;
                    term = b.mu / (s * s);
                }
            }
        }
        if s_min.is_finite() {
            p.1 = (term - own).max(0.0);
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
    let Some(view) = crate::sense::Minimized::of(bs) else {
        return iterate_from(
            bs,
            base_scaled,
            start,
            pin_rows,
            deltas,
            lo,
            hi,
            mu,
            max_iter,
            exact_hessian,
        );
    };
    let (step, report) = iterate_from(
        &view,
        base_scaled,
        &view.turned(start),
        pin_rows,
        deltas,
        lo,
        hi,
        mu,
        max_iter,
        exact_hessian,
    )?;
    Ok((view.turned(&step), report))
}

/// The body of [`run`], for an engine whose multipliers are positive in the
/// model's units as they are in its own.
#[allow(clippy::too_many_arguments)]
fn iterate_from<E: BarrierIterate + ?Sized>(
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
    let bounds = bounds_at(bs, &rows, base, lo, hi).ok_or(CorrectorError::Backsolve)?;
    let mut iterate: Vec<Number> = base.iter().zip(start).map(|(&b, &s)| b + s).collect();
    let mut put_back = PutBack::new();
    for b in &bounds {
        let margin = b.put_back_margin();
        // Not `slack < margin`: a coordinate that is not a number goes back
        // inside its box too.
        let slack = b.slack(&iterate);
        if !(slack >= margin) {
            put_back.insert(b.row, margin - slack);
            iterate[b.var_row] = b.at_slack(margin);
        }
    }
    // The step as handed in, for the baseline the report is measured
    // against. The iterations start from `iterate`, which differs from it
    // in the multipliers `hold_what_the_step_holds` carries over.
    let mut handed = iterate.clone();
    hold_what_the_step_holds(&bounds, &mut iterate);
    for v in [&mut handed, &mut iterate] {
        for z in v[off[4]..off[8]].iter_mut() {
            *z = z.max(Number::MIN_POSITIVE);
        }
        clamp_multipliers(&bounds, v);
    }

    // The bounds the step takes out of the active set, decided once
    // here and held for every iteration. Their barrier terms come out
    // of the operator, their multipliers are held at zero, and their
    // complementarity rows leave the system, which is what an inactive
    // bound means. Every other row carries the predicted point's own term.
    let released = released_rows(&bounds, &iterate);
    let mut pinned = pinned_rows(&bounds, &iterate, &put_back);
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

    let handed_resid = resid.clone();

    // The multipliers of the bounds the step keeps or puts on their
    // limits, from the stationarity rows of their variables. The residual
    // of the handed step serves: a stationarity row is linear in the
    // bound's multiplier, so the row gives the same estimate from either
    // set of multipliers.
    // A budget of zero measures the caller's step, so it keeps the
    // multipliers that step came with.
    if max_iter > 0 {
        // What the perturbation did to the objective to second order, the
        // moved right-hand sides against the change of their multipliers.
        // `deltas` are in the engine's scaled block and `start` is natural.
        // The parameters are summed by size, so two that pull the objective
        // opposite ways do not read as a step that cost nothing.
        let work: Number = pin_rows
            .iter()
            .zip(deltas)
            .map(|(&r, &d)| (d / bs.scaled_rhs_factor().map_or(1.0, |e| e[r]) * start[r]).abs())
            .sum();
        estimate_active_multipliers(
            &bounds,
            &handed,
            &mut iterate,
            &resid,
            bs.natural_units_factor(),
            &released,
            &pinned,
            &put_back,
            work,
        );
        clamp_multipliers(&bounds, &mut iterate);
        reduce_pinned_terms(&bounds, &iterate, &mut pinned);
    }
    // The stiffness of a pin was formed from natural slacks and multipliers,
    // and the operator takes it in the engine frame. `K̃ = E K F` there, row
    // by row and column by column, so a diagonal entry takes both factors.
    if let (Some(e), Some(f)) = (bs.scaled_rhs_factor(), bs.natural_units_factor()) {
        for (i, add) in pinned.iter_mut() {
            *add *= e[*i] * f[*i];
        }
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
    let assembled_at = iterate.clone();

    let mut best_residual = initial_residual;
    if handed != iterate {
        residual_at(bs, &iterate, pin_rows, deltas, mu, &mut resid)?;
        clear(&mut resid);
        best_residual = norm(&resid);
    }
    let mut best = iterate.clone();
    let mut best_resid = resid.clone();
    let work = |resid: &[Number], points: &[&[Number]]| {
        work_norm(resid, bs.scaled_rhs_factor(), base, points, off[4])
    };
    let mut iterations = 0usize;
    let mut converged = false;

    // The primal movement the feasibility rows of a residual ask for.
    let need_of = |resid: &[Number]| -> Result<Vec<Number>, CorrectorError> {
        let mut rhs = vec![0.0; dim];
        let e = bs.scaled_rhs_factor();
        for r in off[2]..off[4] {
            let e = e.map_or(1.0, |e| e[r]);
            rhs[r] = if e == 0.0 { resid[r] } else { resid[r] / e };
        }
        let mut need = vec![0.0; dim];
        if !solve(&rhs, &mut need) {
            return Err(CorrectorError::Backsolve);
        }
        need.truncate(n_p);
        Ok(need)
    };

    // The released rows as positions inside the dual slice the fraction
    // rule reads, since they are held at zero and must not bound it.
    let released_dual: Vec<usize> = released.iter().map(|&r| r - off[4]).collect();

    // The multiplier rows of the bounds the correction holds: the ones the
    // step keeps, and the ones it newly brings onto their limits.
    let active: std::collections::HashSet<usize> = bounds
        .iter()
        .filter(|b| {
            if b.held {
                !released.contains(&b.row)
            } else {
                b.slack(&iterate) < NEW_BOUND * b.s_base
                    && pinned.iter().any(|&(i, _)| i == b.var_row)
            }
        })
        .map(|b| b.row)
        .collect();
    let kept: std::collections::HashSet<usize> = bounds
        .iter()
        .filter(|b| b.held && active.contains(&b.row))
        .map(|b| b.row)
        .collect();
    let on_a_bound: std::collections::HashSet<usize> = bounds
        .iter()
        .filter(|b| active.contains(&b.row))
        .map(|b| b.var_row)
        .collect();
    // The handed step and the point the iterations start from differ in the
    // multipliers alone, so one answer serves both.
    let handed_need = if max_iter > 0 {
        need_of(&resid)?
    } else {
        Vec::new()
    };
    let mut best_need = handed_need.clone();
    let asked = |need: &[Number], points: &[&[Number]]| need_norm(need, base, points, &on_a_bound);
    let factors = bs.scaled_rhs_factor().zip(bs.natural_units_factor());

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
        follow_held_rows(&bounds, &kept, &assembled_at, &iterate, &mut dir);

        // The whole primal prefix, not just `x`: a bound row's
        // `var_row` reaches into the `s` block when the limit is
        // written as a constraint row, and `lo`/`hi` from
        // `bound_context` span the same (x, s) prefix (gh#928).
        // Truncating at `n_x` would index past the end for those rows.
        //
        // A bound the full step only grazes does not cut the step. The
        // coordinate sits on it, with a slack of order `mu / z` that the
        // linearized `s · z = mu` lands a hair past zero. Letting it set
        // `alpha_p` shortens EVERY primal coordinate while the duals take
        // the full step, and the mismatch lands in stationarity: on
        // notebook 41's process model a held row cut the second step to
        // 0.953, stationarity rose 1.04 -> 2.21, and the loop stopped
        // there with the plan $0.71/h off a re-solve it otherwise reaches
        // to $0.013/h. That surfaced when
        // gh#928 brought constraint-row limits into `rows`, and a held
        // variable bound reaches the same branch (`corrector_ceiling.rs`).
        // The grazing coordinate is held back on its own, by its own
        // fraction to the boundary, below. Any other bound the step
        // reaches still cuts the whole step, so no limit is walked past.
        let (grazing, cutting): (Vec<Bound>, Vec<Bound>) = bounds
            .iter()
            .partition(|b| grazes(b, iterate[b.var_row], dir[b.var_row]));
        // Each one's slack before the step, which its floor is a share of.
        let grazing: Vec<(Bound, Number)> = grazing
            .into_iter()
            .map(|b| (b, b.slack(&iterate)))
            .collect();
        let (s, ds) = slacks_and_directions(&cutting, &iterate[..n_p], &dir[..n_p]);
        let alpha_p = fraction_to_boundary(&s, &ds, &[]);
        let alpha_d = fraction_to_boundary(
            &iterate[off[4]..off[8]],
            &dir[off[4]..off[8]],
            &released_dual,
        );

        for i in 0..off[4] {
            iterate[i] += alpha_p * dir[i];
        }
        // Each grazing coordinate keeps the fraction of its own slack the
        // global rule would have kept, and no more is cut. It keeps a slack
        // floating point can resolve, too: at a slack of zero the
        // complementarity row holds the multiplier where it is.
        for (b, slack) in &grazing {
            let floor = ((1.0 - TAU) * slack).max(b.roundoff());
            if b.slack(&iterate) < floor {
                iterate[b.var_row] = b.at_slack(floor);
            }
        }
        for i in off[4]..off[8] {
            iterate[i] = (iterate[i] + alpha_d * dir[i]).max(Number::MIN_POSITIVE);
        }
        // A released multiplier stays at zero: the bound is out of the
        // active set for the whole correction, not something the
        // iterations decide again each step.
        for &r in &released {
            iterate[r] = 0.0;
        }
        clamp_multipliers(&bounds, &mut iterate);

        residual_at(bs, &iterate, pin_rows, deltas, mu, &mut resid)?;
        clear(&mut resid);
        close_active_rows(&bounds, &active, &mut iterate, &mut resid, factors);
        // The largest entry alone is not a measure of progress, since its
        // row changes with the units. On notebook 41's model at `dq = -3`
        // the second iteration takes it from 11.6 to 11.1. With one flow in
        // other units it rises instead, and ending the loop there left the
        // answer `4.7e-3` from the re-solve (gh#1450). An iteration has to
        // fail by both measures to end the loop, or to leave the model's
        // equations further from met. Neither measure sees that one in
        // every units: the first where the row's own unit is small, the
        // second where its multiplier is zero.
        let now = norm(&resid);
        let points: [&[Number]; 3] = [&handed, &best, &iterate];
        let mut better = now < best_residual || work(&resid, &points) < work(&best_resid, &points);
        if better {
            let need = need_of(&resid)?;
            let left = asked(&need, &points);
            if left > STILL_ASKED && left > asked(&best_need, &points) {
                better = false;
            } else {
                best_need = need;
            }
        }
        if better {
            best_residual = now;
            best_resid.copy_from_slice(&resid);
            best.copy_from_slice(&iterate);
        } else {
            // An iteration that did not improve on the best residual
            // seen ends the loop, and the best point is what the
            // caller gets.
            converged = true;
            break;
        }
    }

    // the returned point's residual, split by what each block means below
    residual_at(bs, &best, pin_rows, deltas, mu, &mut resid)?;
    clear(&mut resid);

    // Iterations that started from carried multipliers can end worse than
    // the step handed in. The caller then gets that step back. A NaN best
    // residual cannot reach here: `residual_norm` maps it to infinity.
    // See [`CorrectorReport::reduction`] for the three ratios.
    let mut reduction = share(best_residual, initial_residual);
    if iterations > 0 && best_residual.is_finite() {
        let points: [&[Number]; 2] = [&handed, &best];
        reduction = reduction.min(share(work(&resid, &points), work(&handed_resid, &points)));
        let (left, before) = (asked(&best_need, &points), asked(&handed_need, &points));
        if left.max(before) > STILL_ASKED {
            reduction = reduction.max(share(left, before));
        }
    }
    if reduction >= 1.0 {
        best_residual = initial_residual;
        best.copy_from_slice(&handed);
        resid.copy_from_slice(&handed_resid);
    }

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
            reduction,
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

    const MU: Number = 1e-8;

    /// [`need_norm`] is a share, so the units of a coordinate cancel, and each
    /// of its exceptions changes the answer.
    #[test]
    fn what_the_equations_ask_for_is_a_share_of_what_has_moved() {
        let none = std::collections::HashSet::new();
        // The first coordinate moved by 2 and is asked for 1 more, the second
        // by 4 and is asked for 1 more.
        for c in [1.0, 1e-6, 1e6] {
            let (need, base, at) = ([c, -1.0], [10.0 * c, 0.0], [12.0 * c, 4.0]);
            let share = need_norm(&need, &base, &[&at], &none);
            assert!((share - 0.5).abs() < 1e-9, "in units {c:e}: {share}");
            // on a bound, where complementarity places it
            let held = std::collections::HashSet::from([0]);
            assert_eq!(need_norm(&need, &base, &[&at], &held), 0.25);
        }
        // The furthest of the points counts, so an iteration back towards the
        // base does not shrink what the others are measured against.
        let share = need_norm(&[1.0], &[10.0], &[&[11.0], &[14.0]], &none);
        assert_eq!(share, 0.25);
        // Nothing moved: measured against the coordinate's size, or left out.
        let still = need_norm(&[1e-7], &[10.0], &[&[10.0]], &none);
        assert!((still - 1e-8 / RESOLVED).abs() < 1e-9, "{still}");
        assert_eq!(need_norm(&[1.0], &[0.0], &[&[0.0]], &none), 0.0);
        // A back-solve that overflowed asks for everything.
        let nan = need_norm(&[Number::NAN, 1.0], &[0.0; 2], &[&[1.0; 2]], &none);
        assert_eq!(nan, Number::INFINITY);
    }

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

    /// A bound at `limit` whose base slack is `s_base`.
    fn bound(
        (row, var_row, lower): (usize, usize, bool),
        limit: Number,
        s_base: Number,
        z_base: Number,
        held: bool,
        mu: Number,
    ) -> Bound {
        Bound {
            row,
            var_row,
            lower,
            limit,
            s_base,
            z_base,
            held,
            mu,
        }
    }

    /// `hold_what_the_step_holds`, one branch per case, on one lower bound
    /// on `x0` that the base solve held: slack `1e-3`, multiplier `10`,
    /// at `mu = 1e-2`, so the multiplier is `mu / s`.
    /// The suites reach only the capped case (gh#1445 review), so the
    /// rest are pinned here.
    fn hold_at(x0: Number, z0: Number) -> Number {
        let bounds = [bound((2, 0, true), 0.0, 1e-3, 10.0, true, 1e-2)];
        let mut it = [x0, 0.0, z0, 0.0];
        hold_what_the_step_holds(&bounds, &mut it);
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

    #[test]
    fn a_bound_the_solve_did_not_hold_carries_nothing() {
        let bounds = [bound((2, 0, true), 0.0, 1e-3, 10.0, false, 1e-2)];
        let mut it = [2e-3, 0.0, -0.1, 0.0];
        hold_what_the_step_holds(&bounds, &mut it);
        assert_eq!(it[2], -0.1);
    }

    /// Two variables, one bound row each: a lower bound of 0 on `x0` and an
    /// upper bound of 10 on `x1`. The solve left `x0` on its bound, slack
    /// `1e-9` against a multiplier of `9`, and `x1` one unit inside its own
    /// with a multiplier of `1e-8`. The compound layout puts the
    /// multipliers after the primal block, which is all these functions
    /// need.
    fn bounds() -> [Bound; 2] {
        [
            bound((2, 0, true), 0.0, 1e-9, 9.0, true, MU),
            bound((3, 1, false), HI1, 1.0, 1e-8, false, MU),
        ]
    }

    /// `[x0, x1, z0, z1]` with both variables a unit inside their
    /// bounds, so each band is `[mu / kappa, kappa * mu]`.
    fn iterate(z0: Number, z1: Number) -> Vec<Number> {
        vec![1.0, 9.0, z0, z1]
    }

    const HI1: Number = 10.0;

    #[test]
    fn a_multiplier_inside_the_band_is_left_alone() {
        let mut it = iterate(1.0, 2.0);
        clamp_multipliers(&bounds(), &mut it);
        assert_eq!((it[2], it[3]), (1.0, 2.0));
    }

    #[test]
    fn a_multiplier_above_the_band_comes_down_to_it() {
        // the slack is 1.0 on both, so the ceiling is kappa * mu
        let ceiling = 1e10 * MU;
        let mut it = iterate(1e6, 1e6);
        clamp_multipliers(&bounds(), &mut it);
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
        clamp_multipliers(&bounds(), &mut it);
        assert_eq!((it[2], it[3]), (floor, floor));
    }

    #[test]
    fn the_band_moves_with_the_slack() {
        // x0 a hundredth off its lower bound, x1 a hundredth off its
        // upper. Both bands are a hundred times higher than at a slack
        // of one, and the upper bound reads its slack from the other
        // side.
        let mut it = vec![0.01, 9.99, 1e6, 1e6];
        clamp_multipliers(&bounds(), &mut it);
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
        clamp_multipliers(&bounds(), &mut it);
        assert_eq!((it[2], it[3]), (0.0, -1.0));
    }

    #[test]
    fn a_coordinate_outside_its_bound_is_skipped() {
        // No positive slack means no band to clamp into, and dividing
        // by it would produce a sign the barrier cannot use.
        let mut it = vec![-1.0, 11.0, 1e6, 1e6];
        clamp_multipliers(&bounds(), &mut it);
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

    /// `estimate_active_multipliers` on [`bounds`] at `it`, with the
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
        let put_back = put_back.iter().map(|&r| (r, 0.0)).collect();
        estimate_active_multipliers(
            &bounds(),
            &it.clone(),
            &mut it,
            &[r0, r1, 0.0, 0.0],
            factor,
            released,
            pinned,
            &put_back,
            0.0,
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
        // Positive, and `mu / z = 1e-4` is far inside the bound, `1e5`
        // times the slack the solve left.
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
        let margin = bounds()[0].put_back_margin();
        let it = estimated(vec![margin, 9.0, 3.0, 1e-8], 1.0, 0.0, &[], &[], &[2], None);
        assert_eq!((it[0], it[2]), (MU / 4.0, 4.0));
    }

    #[test]
    fn a_coordinate_the_corrector_put_back_never_moves_closer_to_its_bound() {
        // A multiplier of 1e4 gives `mu / z = 1e-12`, inside the margin of
        // `1e-11`.
        let margin = bounds()[0].put_back_margin();
        let it = estimated(
            vec![margin, 9.0, 3.0, 1e-8],
            9997.0,
            0.0,
            &[],
            &[],
            &[2],
            None,
        );
        assert_eq!((it[0], it[2]), (margin, 1e4));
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
        let on = vec![5e-10, HI1 - s, 3.0, 1e-8];
        let it = estimated(on.clone(), 0.0, -2.0, &[], &[(1, 0.0)], &[3], None);
        assert_eq!(it[3], 2.0 + 1e-8);
        assert!((HI1 - it[1] - MU / it[3]).abs() < 1e-14, "{}", HI1 - it[1]);
        // With no multiplier in the stationarity row to read, the bound
        // gets what the barrier problem assigns at its slack.
        let it = estimated(on.clone(), 0.0, 0.0, &[], &[(1, 0.0)], &[3], None);
        assert_eq!(it[1], on[1]);
        let s_on = HI1 - on[1];
        assert_eq!(it[3], MU / s_on);
    }

    #[test]
    fn a_variable_with_both_bounds_active_is_skipped() {
        // x0 between two bounds that are both active at the base point.
        let bounds = [
            bound((2, 0, true), 0.0, 1e-9, 9.0, true, MU),
            bound((3, 0, false), 2e-9, 1e-9, 9.0, true, MU),
        ];
        let mut it = [1e-9, 0.0, 3.0, 3.0];
        estimate_active_multipliers(
            &bounds,
            &it.clone(),
            &mut it,
            &[1.0, 0.0, 0.0, 0.0],
            None,
            &[],
            &[],
            &PutBack::new(),
            0.0,
        );
        assert_eq!((it[2], it[3]), (3.0, 3.0));
    }

    #[test]
    fn a_pinned_row_loses_the_term_its_bound_row_carries() {
        // s = 1e-9 on x1's upper bound, where `mu / s^2 = 1e10`.
        let s = 1e-9;
        let x1 = HI1 - s;
        let s = HI1 - x1;
        let whole = MU / (s * s);
        // A multiplier of zero leaves the whole term.
        let mut pinned = [(1, whole)];
        reduce_pinned_terms(&bounds(), &[1.0, x1, 1.0, 0.0], &mut pinned);
        assert_eq!(pinned[0].1, whole);
        // The multiplier complementarity gives, `mu / s`, takes all of it.
        let mut pinned = [(1, whole)];
        reduce_pinned_terms(&bounds(), &[1.0, x1, 1.0, MU / s], &mut pinned);
        assert!(pinned[0].1 <= 1e-6 * whole, "{}", pinned[0].1);
        // A larger one leaves nothing, and the term never goes negative.
        let mut pinned = [(1, whole)];
        reduce_pinned_terms(&bounds(), &[1.0, x1, 1.0, 1e3], &mut pinned);
        assert_eq!(pinned[0].1, 0.0);
    }

    #[test]
    fn a_step_toward_the_bound_from_zero_slack_grazes() {
        // x0 sits exactly on its lower bound. A step of 2e-26 toward the
        // bound leaves `x + dx` equal to the bound in floating point, so
        // the overshoot reads zero, and the coordinate is still exempt
        // from the fraction-to-boundary rule.
        let r = bounds();
        assert!(grazes(&r[0], 0.0, -2e-26));
        // A step away from the bound is not a crossing.
        assert!(!grazes(&r[0], 0.0, 2e-26));
        // A step past ten base slacks still cuts the step.
        assert!(grazes(&r[0], 0.0, -9e-9));
        assert!(!grazes(&r[0], 0.0, -1.1e-8));
        // The solve did not hold x1's bound, so a step past it cuts by
        // more than roundoff, 1.8e-14 here.
        assert!(!grazes(&r[1], 10.0 - 1e-9, 1e-9 + 1e-13));
        assert!(grazes(&r[1], 10.0 - 1e-9, 1e-9 + 3e-15));
    }

    /// A held bound at slack 1e-12 with multiplier 2500, `mu = 2.5e-9`, and
    /// an iterate that has drifted to a slack of 3.5e-11.
    fn follow(var_row_dir: Number, both: bool) -> Number {
        let mut bounds = vec![bound((2, 0, false), 0.0, 1e-12, 2500.0, true, 2.5e-9)];
        let mut held: std::collections::HashSet<usize> = [2].into();
        if both {
            bounds.push(bound((3, 0, true), -1e-12, 1e-12, 2500.0, true, 2.5e-9));
            held.insert(3);
        }
        let at = [-1e-12, 0.0, 2500.0, 2500.0];
        let iterate = [-3.5e-11, 0.0, 2500.0, 2500.0];
        let mut dir = [var_row_dir, 7.0, 25.0, 0.0];
        follow_held_rows(&bounds, &held, &at, &iterate, &mut dir);
        assert_eq!(&dir[1..], &[7.0, 25.0, 0.0], "nothing else moves");
        dir[0]
    }

    #[test]
    fn a_held_coordinate_moves_as_its_complementarity_row_says() {
        // z ds + s dz = mu - s z: 2500 ds + 1e-12 * 25 = 2.5e-9 - 8.75e-8,
        // so the slack closes by 3.401e-11 and x rises by that.
        let want = 3.401e-11;
        // A direction 33 times too long, as a factor whose ceiling binds
        // gives it.
        assert!((follow(33.0 * want, false) / want - 1.0).abs() < 1e-12);
        // One that satisfies the row already is left where it was.
        assert!((follow(want, false) / want - 1.0).abs() < 1e-12);
        // Two held bounds give one coordinate two rows, so it is left alone.
        assert_eq!(follow(33.0 * want, true), 33.0 * want);
    }

    #[test]
    fn every_length_is_a_share_of_the_base_slack() {
        // gh#1450: the same bound measured in units `c` times smaller has
        // every one of its lengths `c` times larger, the bound at zero and
        // off it. Its multiplier is `c` times smaller.
        for limit in [0.0, 3.0] {
            for held in [true, false] {
                let at = |c: Number| bound((2, 0, true), c * limit, c * 1e-6, 1.0 / c, held, MU);
                for c in [1e-6, 1e-3, 1e3, 1e6] {
                    let (one, b) = (at(1.0), at(c));
                    for (a, w) in [
                        (b.put_back_margin(), one.put_back_margin()),
                        (b.reach(), one.reach()),
                        (b.roundoff(), one.roundoff()),
                    ] {
                        assert!(
                            (a - c * w).abs() <= 1e-9 * c * w,
                            "limit {limit}, held {held}, c {c}: {a} against {w}"
                        );
                    }
                    for z in [1e-9, 1e-6, 1e-3, 1.0, 1e3] {
                        assert_eq!(b.active_with(z / c), one.active_with(z), "c {c}, z {z}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_length_is_never_below_what_floating_point_resolves() {
        // A base slack of 1e-14 at a bound of 10: a hundredth of it is below
        // the spacing of the numbers there, so the coordinate would land on
        // the bound exactly and its slack would read zero.
        let b = bound((2, 0, true), 10.0, 1e-14, 1.0, true, MU);
        assert_eq!(b.put_back_margin(), b.roundoff());
        assert!(b.slack_at(b.at_slack(b.put_back_margin())) > 0.0);
        assert_eq!(b.reach(), 10.0 * 1e-14_f64.max(b.roundoff() / 10.0));
        // Well above it, the share decides.
        let b = bound((2, 0, true), 10.0, 1e-9, 1.0, true, MU);
        assert_eq!(b.put_back_margin(), HELD_MARGIN * 1e-9);
    }

    #[test]
    fn a_held_bound_and_a_free_one_are_put_back_at_their_own_margins() {
        let b = bounds();
        assert_eq!(b[0].put_back_margin(), 1e-2 * 1e-9);
        assert_eq!(b[1].put_back_margin(), 1e-10);
    }

    #[test]
    fn a_new_bound_needs_a_multiplier_that_puts_it_on_its_limit() {
        // x1 has a base slack of 1. `mu / z` is `1e-4` of it at `z = 1e-4`,
        // the most a bound the step newly reaches may have.
        let b = bounds()[1];
        assert!(b.active_with(1.1e-4));
        assert!(!b.active_with(0.9e-4));
        assert!(!b.active_with(0.0));
        assert!(!b.active_with(-1.0));
    }

    #[test]
    fn the_step_brings_a_free_bound_in_and_never_a_held_one() {
        let b = bounds();
        let none = PutBack::new();
        // x1 ends 1e-5 from its limit, below 1e-4 of its base slack.
        let end = [1e-9, HI1 - 1e-5, 9.0, 1e-8];
        let s = HI1 - end[1];
        assert_eq!(pinned_rows(&b, &end, &none), [(1, MU / (s * s))]);
        // Short of that it stays free, unless the corrector put it there.
        let end = [1e-9, HI1 - 1e-3, 9.0, 1e-8];
        assert!(pinned_rows(&b, &end, &none).is_empty());
        let put_back = [(3, 0.5)].into_iter().collect();
        assert_eq!(pinned_rows(&b, &end, &put_back).len(), 1);
        // x0 was held already.
        assert!(pinned_rows(&b, &end, &[(2, 0.5)].into_iter().collect()).is_empty());
    }

    #[test]
    fn a_bound_carried_past_its_limit_gets_what_holds_it_there() {
        // x1 started one unit inside its limit, the step carried it 3 past,
        // and the step did a work of 8: a curvature of at most 8 / 4^2, and
        // 3 times that to bring it back.
        let b = bounds()[1];
        assert_eq!(b.holding_force(3.0, 8.0), FORCE_MARGIN * 1.5);
        // Nothing carried past needs nothing.
        assert_eq!(b.holding_force(0.0, 8.0), 0.0);
        // In units `c` times smaller the lengths grow and the force shrinks.
        for c in [1e-6, 1e6] {
            let b = Bound {
                s_base: c * b.s_base,
                ..b
            };
            let f = b.holding_force(c * 3.0, 8.0);
            assert!((f * c / (FORCE_MARGIN * 1.5) - 1.0).abs() < 1e-12, "{f}");
        }
        // It decides where `mu / s` falls below it, and only there.
        for (mu, want) in [
            (1e-4, 1e-4 / b.put_back_margin()),
            (1e-19, FORCE_MARGIN * 1.5),
        ] {
            let mut bounds = bounds();
            bounds[1].mu = mu;
            let s = bounds[1].put_back_margin();
            let mut it = [1e-9, HI1 - s, 9.0, 0.0];
            estimate_active_multipliers(
                &bounds,
                &it.clone(),
                &mut it,
                &[0.0; 4],
                None,
                &[],
                &[(1, 0.0)],
                &[(3, 3.0)].into_iter().collect(),
                8.0,
            );
            assert!((it[3] / want - 1.0).abs() < 1e-4, "mu {mu}: {}", it[3]);
        }
    }

    #[test]
    fn a_held_bound_is_released_past_ten_base_slacks() {
        let b = bounds();
        assert!(released_rows(&b, &[0.9e-8, 0.0]).is_empty());
        assert_eq!(released_rows(&b, &[1.1e-8, 0.0]), [2]);
    }
}
