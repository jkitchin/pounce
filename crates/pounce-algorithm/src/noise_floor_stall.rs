//! When a noise-limited solve has stopped making progress (gh#1373).
//!
//! gh#1016's noise-limited line-search mode turns on when the objective's
//! evaluation noise exceeds the decrease a step can deliver. When the
//! gradient is noisy too, the iterate reaches the minimum and then hops
//! around it: each Newton step is the Hessian's inverse applied to a fresh
//! draw of gradient noise. The NLP error at the minimum is that noise. If
//! the noise is above `acceptable_tol`, no iterate enters the acceptable
//! band, so neither convergence test can fire, and the solve runs to its
//! iteration or time limit at the right point.
//!
//! The case: an ODE-backed 2-parameter least-squares fit whose gradient
//! scattered with `|g|_inf` median 0.14 at the scipy TRF minimum (the
//! adaptive ODE solve inside the residuals), five orders above
//! `acceptable_tol`. It matched the TRF minimum to every printed digit and
//! ran on to its 300 s limit, about 100 iterations, from either start.
//!
//! [`NoiseFloorStall`] ends such a run. Fed one observation per iteration,
//! it counts consecutive iterations, with the objective noise-limited and
//! the iterate outside the acceptable band, in which the NLP error has not
//! fallen below `0.99` times its best value since the mode turned on.
//! After `max_iters` of them the run stops with `StopAtTinyStep`
//! (`Search_Direction_Becomes_Too_Small`), the status upstream gives a solve
//! stopped at the best accuracy its evaluations allow. It does not claim the
//! error met any tolerance, and the mu-strategy fallback does not retry it.
//!
//! What keeps it off a solve that is still converging is the error's own
//! record. A solve whose error still falls sets a new 1% low within the
//! window and resets the count. When the error is noise, a new 1% low is a
//! record of a noise draw, and records of independent draws thin out as the
//! run goes on, so a window without one arrives soon after the minimum.
//!
//! **Exact second derivatives only.** Near a minimum, Newton's method with
//! the exact Hessian converges quadratically, so a window of 15 iterations
//! without a 1% better error is not convergence. A quasi-Newton error is
//! different: gh#1016's own case, an L-BFGS dense quadratic whose objective
//! is round-off-limited and whose gradient is exact, enters the
//! noise-limited mode and then goes 12 iterations at `n = 10`, and more than
//! 15 at `n = 20` and `40`, without a 1% new low while its curvature pairs
//! rebuild, before converging to a strict certificate
//! (`issue_1016_lbfgs_dense_quadratic.rs`). The error record cannot tell
//! that from noise, so the stop is off unless `hessian_approximation` is
//! `exact`. The other discriminator tried, the slope test reading a trial
//! steeper than the start (impossible along a convex ray with an exact
//! gradient), was never seen on that quadratic but was seen only 3 times
//! across four noisy-gradient runs: too rare to gate on.

use pounce_common::types::Number;

/// Relative decrease of the NLP error that counts as progress. The same
/// constant as `tiny_step_stall`'s.
const PROGRESS: Number = 0.99;

#[derive(Debug, Clone)]
pub struct NoiseFloorStall {
    /// `noise_floor_stall_iters`; `0` disables the stop.
    pub max_iters: usize,
    count: usize,
    best: Number,
    fired: bool,
}

impl NoiseFloorStall {
    pub fn new(max_iters: usize) -> Self {
        Self {
            max_iters,
            count: 0,
            best: Number::INFINITY,
            fired: false,
        }
    }

    /// One iteration. `noise_limited`: the line search has found the
    /// objective noise-limited (sticky within a solve, so the count starts
    /// when the mode turns on). `acceptable`: the iterate passes the
    /// acceptable-level test, so it has an exit of its own and is left to
    /// it: such an iterate neither counts nor resets the count. `nlp_err`:
    /// the scaled NLP error at the iterate. Returns whether the run should
    /// stop.
    pub fn observe(&mut self, noise_limited: bool, acceptable: bool, nlp_err: Number) -> bool {
        if !noise_limited || self.max_iters == 0 {
            return false;
        }
        if nlp_err.is_finite() && nlp_err < PROGRESS * self.best {
            self.best = nlp_err;
            self.count = 0;
            return false;
        }
        if acceptable {
            return false;
        }
        self.count += 1;
        if self.count >= self.max_iters {
            self.fired = true;
        }
        self.fired
    }

    /// Whether the stop fired in this solve.
    pub fn fired(&self) -> bool {
        self.fired
    }

    /// The lowest NLP error seen since the noise-limited mode turned on.
    pub fn best(&self) -> Number {
        self.best
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A noise cycle that set its low early stops after the window.
    #[test]
    fn a_cycle_without_new_lows_stops_after_the_window() {
        let mut s = NoiseFloorStall::new(4);
        let cycle = [2.0e-4, 1.1e-4, 3.4e-4, 2.6e-4];
        let mut stopped_at = None;
        for (k, &e) in cycle.iter().cycle().take(20).enumerate() {
            if s.observe(true, false, e) {
                stopped_at = Some(k);
                break;
            }
        }
        // The low, 1.1e-4, is set at k = 1; four iterations without a 1% new
        // low end at k = 5.
        assert_eq!(stopped_at, Some(5));
        assert!(s.fired());
    }

    /// An error still falling by 1% within each window never stops.
    #[test]
    fn a_falling_error_never_stops() {
        let mut s = NoiseFloorStall::new(4);
        let mut e = 1e-2;
        for k in 0..200 {
            // A bounce every other iteration, a 5% new low on the others.
            let v = if k % 2 == 0 { e } else { 3.0 * e };
            assert!(!s.observe(true, false, v), "iteration {k}");
            if k % 2 == 0 {
                e *= 0.95;
            }
        }
    }

    /// Off the noise-limited mode, and with the option at 0, nothing counts.
    #[test]
    fn inert_without_the_mode_or_with_zero() {
        let mut s = NoiseFloorStall::new(4);
        for _ in 0..20 {
            assert!(!s.observe(false, false, 1e-3));
        }
        let mut s = NoiseFloorStall::new(0);
        for _ in 0..20 {
            assert!(!s.observe(true, false, 1e-3));
        }
    }

    /// Acceptable iterates belong to the acceptable-level exit: they neither
    /// count toward the stop nor reset it.
    #[test]
    fn acceptable_iterates_are_left_to_the_acceptable_exit() {
        let mut s = NoiseFloorStall::new(3);
        assert!(!s.observe(true, false, 1e-3));
        assert!(!s.observe(true, false, 2e-3));
        for _ in 0..10 {
            assert!(!s.observe(true, true, 5e-3));
        }
        assert!(!s.observe(true, false, 2e-3));
        assert!(s.observe(true, false, 2e-3));
    }
}
