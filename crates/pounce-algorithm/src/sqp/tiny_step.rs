//! Steps below round-off in `x`, for both globalizations.
//!
//! Neither the filter ([`crate::sqp::filter`]) nor the ℓ1 merit function
//! ([`crate::sqp::line_search`]) can judge such a step: every comparison of
//! `f` and of the violation is evaluation noise. What the step carries is the
//! QP's multipliers, which is how an SQP finishes at a primal that is already
//! optimal, so [`tiny_step`] takes it unjudged, up to the stall limit that
//! [`TinyStepGuard`] keeps.

use crate::sqp::line_search::LineSearchResult;
use crate::sqp::problem::SqpProblemSpec;
use pounce_common::Number;

/// A step is *tiny* when `|p_i| ≤ TINY_STEP_TOL·(1 + |x_i|)` in every
/// component (Ipopt's `tiny_step_tol`, `10·ε`): below round-off in `x`.
pub(crate) const TINY_STEP_TOL: Number = 10.0 * Number::EPSILON;
/// Consecutive tiny steps after which the search reports failure.
const MAX_TINY_STEPS: u32 = 2;
/// A run of tiny steps that brings the stationarity residual to at most
/// this fraction of the run's best is progress, not a stall (see
/// [`TinyStepGuard::observe_stationarity`]). A 10% margin, not a halving:
/// `hs99exp`'s endgame bounces at the noise floor
/// (`2.96e-8 → 6.98e-8 → 1.71e-8 → 2.40e-9`), and its third step beats the
/// run's best by 0.58×, which a halving rule refuses one step before
/// convergence. An oscillation never beats its best at any margin.
const TINY_STEP_PROGRESS: Number = 0.9;

/// The stall limit on steps taken unjudged.
#[derive(Debug, Clone, Default)]
pub struct TinyStepGuard {
    /// Consecutive steps taken unjudged; reset by any judged step that is
    /// accepted, and by [`TinyStepGuard::observe_stationarity`] when an
    /// unjudged one made progress.
    count: u32,
    /// Stationarity residual of the previous outer iterate, as reported to
    /// [`TinyStepGuard::observe_stationarity`].
    last_stationarity: Option<Number>,
    /// Smallest stationarity residual seen since the current run of tiny
    /// steps began, starting from the iterate the first one was taken at.
    /// Progress is measured against it, not against the previous iterate.
    streak_best: Option<Number>,
}

impl TinyStepGuard {
    /// Report the stationarity residual of the iterate the next search
    /// starts from. A run of tiny steps that has cut it to at most
    /// `TINY_STEP_PROGRESS` of the smallest residual seen since the run
    /// began made progress, and its count toward the `MAX_TINY_STEPS` stall
    /// limit starts over (gh#1191).
    ///
    /// The limit's premise is that a step below round-off in `x` repeated
    /// without convergence means the iteration has stalled. That is true of
    /// `jit1_node`, whose tiny steps leave the residual where it was, and
    /// false of `hs99exp` (limited-memory): its variables reach `1e7`, so
    /// the last steps of a superlinear endgame are below round-off in `x`
    /// while each still divides the residual by four
    /// (`5.8e-7 → 1.4e-7 → 3.0e-8`). The limit ended that run
    /// `Search_Direction_Becomes_Too_Small` one step short of `tol`.
    ///
    /// The reference is the run's best residual, not the previous iterate's:
    /// against the previous iterate, a residual that bounces by more than 2×
    /// (`1e-7 → 3e-7 → 1e-7 → …`) would reset the count on every down-swing,
    /// and the limit would never fire on the oscillation it exists to stop.
    pub(crate) fn observe_stationarity(&mut self, stationarity: Number) {
        let finite = stationarity.is_finite().then_some(stationarity);
        if self.count > 0
            && let Some(s) = finite
        {
            match self.streak_best {
                Some(best) if s <= TINY_STEP_PROGRESS * best => {
                    self.count = 0;
                    self.streak_best = None;
                }
                Some(best) => self.streak_best = Some(best.min(s)),
                None => {}
            }
        }
        self.last_stationarity = finite;
    }

    /// May the search take one more tiny step unjudged?
    pub(crate) fn allowed(&self) -> bool {
        self.count < MAX_TINY_STEPS
    }

    /// Count a tiny step taken unjudged. The first of a run records the
    /// residual of the iterate it starts from as the run's best.
    pub(crate) fn take(&mut self) {
        if self.count == 0 {
            self.streak_best = self.last_stationarity;
        }
        self.count += 1;
    }

    /// An accepted, judged step ends any run of tiny steps.
    pub(crate) fn reset(&mut self) {
        self.count = 0;
        self.streak_best = None;
    }
}

/// Is `α·p` below round-off relative to `x` in every component?
pub(crate) fn step_is_tiny(x: &[Number], p: &[Number], alpha: Number) -> bool {
    x.iter()
        .zip(p.iter())
        .all(|(&xi, &pi)| (alpha * pi).abs() <= TINY_STEP_TOL * (1.0 + xi.abs()))
}

/// Take the full step `p` unjudged when it is tiny (Ipopt's `tiny_step_tol`
/// rule). `None` when it is not, and the search must judge it.
///
/// Two in a row that neither converge nor cut the stationarity residual
/// below the run's best (see [`TinyStepGuard::observe_stationarity`]) mean the
/// iteration has stalled, and the result reports failure rather than repeating
/// it: `jit1_node` (limited-memory) otherwise sat at the interior point's
/// objective for 160 iterations of `‖αp‖ ≈ 2e-19`.
pub(crate) fn tiny_step<N: SqpProblemSpec>(
    nlp: &mut N,
    guard: &mut TinyStepGuard,
    x: &[Number],
    p: &[Number],
    f_curr: Number,
    c_curr: &[Number],
    nu: Number,
) -> Option<LineSearchResult> {
    if !step_is_tiny(x, p, 1.0) {
        return None;
    }
    if guard.allowed() {
        guard.take();
        let x_new: Vec<Number> = x.iter().zip(p.iter()).map(|(a, d)| a + d).collect();
        let f_new = nlp.eval_f(&x_new);
        let c_new = nlp.eval_c(&x_new);
        if !f_new.is_nan() && !c_new.iter().any(|v| v.is_nan()) {
            return Some(LineSearchResult {
                alpha: 1.0,
                nu,
                x_new,
                f_new,
                c_new,
                success: true,
                soc_duals: None,
            });
        }
    }
    Some(LineSearchResult {
        alpha: 1.0,
        nu,
        x_new: x.to_vec(),
        f_new: f_curr,
        c_new: c_curr.to_vec(),
        success: false,
        soc_duals: None,
    })
}

#[cfg(test)]
mod tests {
    //! The stall limit on tiny steps, driven by a scripted residual sequence
    //! (gh#1191 review). The CLI fixtures reach a monotone endgame
    //! (`hs99exp`) and a flat one (`jit1_node`), not an oscillating one.
    use super::*;

    /// Feed `residuals[0]` as the iterate a tiny step is taken from, then
    /// each later entry as the iterate it lands on, taking another tiny step
    /// while the limit allows. Returns the number of tiny steps taken before
    /// the limit refused one (or all of them, if it never did).
    fn tiny_steps_taken(residuals: &[Number]) -> usize {
        let mut f = TinyStepGuard::default();
        for (k, &s) in residuals.iter().enumerate() {
            f.observe_stationarity(s);
            if !f.allowed() {
                return k;
            }
            f.take();
        }
        residuals.len()
    }

    #[test]
    fn an_oscillating_residual_trips_the_limit() {
        // Against the previous iterate, every down-swing to 1e-7 more than
        // halves 3e-7 and reset the count, so this ran to `max_iter`.
        let bounce: Vec<Number> = (0..20)
            .map(|k| if k % 2 == 0 { 1e-7 } else { 3e-7 })
            .collect();
        assert_eq!(tiny_steps_taken(&bounce), MAX_TINY_STEPS as usize);
    }

    #[test]
    fn a_flat_residual_trips_the_limit() {
        assert_eq!(tiny_steps_taken(&[2e-7; 20]), MAX_TINY_STEPS as usize);
    }

    #[test]
    fn a_residual_that_keeps_falling_never_trips_it() {
        // `hs99exp`'s endgame divides it by about four per step.
        let fall: Vec<Number> = (0..20).map(|k| 1e-6 * 0.25_f64.powi(k)).collect();
        assert_eq!(tiny_steps_taken(&fall), fall.len());
    }

    #[test]
    fn a_dip_below_the_run_best_resets_it_and_starts_a_new_run() {
        // 1e-6 → 9.5e-7 (count 2, best 9.5e-7) would be refused next;
        // instead the landing point 4e-7 beats 0.9 × the best, so the run
        // starts over from it, and two flat steps later the limit fires.
        let seq = [1e-6, 9.5e-7, 4e-7, 4e-7, 4e-7, 4e-7];
        assert_eq!(tiny_steps_taken(&seq), 4);
    }

    #[test]
    fn hs99exp_noise_floor_bounce_is_progress() {
        // `hs99exp`'s measured endgame residuals from iteration 55. Its last
        // tiny steps rise and fall at the noise floor; `tol = 1e-8` is
        // reached at the last entry.
        let seq = [5.81e-7, 1.37e-7, 2.96e-8, 6.98e-8, 1.71e-8, 2.40e-9];
        assert_eq!(tiny_steps_taken(&seq), seq.len());
    }
}
