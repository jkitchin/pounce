//! Stop a solve that has stopped making progress (gh#1373).
//!
//! Upstream Ipopt has two ways to stop at a point it cannot certify: the
//! acceptable-level count, which needs the NLP error under `acceptable_tol`,
//! and the tiny-step stop, which needs steps at round-off. A model whose
//! derivatives carry evaluation noise meets neither. Its iterate reaches the
//! minimum and then hops around it: each Newton step is the Hessian's
//! inverse applied to a fresh draw of gradient noise, so the steps are not
//! tiny, and the NLP error at the minimum is that noise, so it need not be
//! under `acceptable_tol`. The solve runs to its iteration or time limit at
//! the right point.
//!
//! The case: an ODE-backed 2-parameter least-squares fit whose gradient
//! scattered with `|g|_inf` median 0.14 at the minimum (the adaptive ODE
//! solve inside the residuals), five orders above `acceptable_tol`, while
//! its objective scattered by a relative 4e-9. It matched scipy's TRF minimum
//! to every printed digit and ran on to its 300 s limit from either start.
//! TRF stopped in 18 evaluations, on `ftol`: the cost had stopped changing.
//!
//! [`StallStop`] is that test for the interior-point method. Fed one
//! observation per iteration, it counts consecutive iterations, outside the
//! acceptable band, in which **neither** of these made progress:
//!
//! - the NLP error, by falling below `0.99` times its best value in the run;
//! - the objective, by falling below its best value by more than `1e-9` of
//!   its magnitude.
//!
//! After `max_iters` of them the solve stops with `StopAtTinyStep`
//! (`Search_Direction_Becomes_Too_Small`), the status upstream gives a solve
//! stopped at the best accuracy its evaluations allow. It claims no
//! tolerance, and the mu-strategy fallback does not retry it.
//!
//! **Why both signals.** A solve still converging lowers its error: near a
//! minimum, Newton's method with exact second derivatives does so by orders
//! per iteration. A solve still descending lowers its objective, even while
//! its error wanders, as it does far from a minimum. Only a solve doing
//! neither for a whole window is stopped. With noise, a new low of either is
//! a record of a noise draw, and records of independent draws thin out as the
//! run goes on, so a window without one arrives soon after the minimum.
//!
//! **Why `1e-9` for the objective.** It sits between the reported model's
//! objective noise (relative 4e-9: a record by more than that is real
//! progress or a rare draw) and the last digits a converging Newton tail
//! still moves (`f - f*` falls as the square of the error, so it is under
//! `1e-9` long before the error stops falling, and the error signal carries
//! the tail).
//!
//! **Scope: exact second derivatives, no constraint rows.** Both are
//! required, and the application turns the stop off otherwise:
//!
//! - With constraints, the objective can stay flat, and the scaled error
//!   too, while the iterate trades feasibility against optimality; stalled
//!   values there do not mean a stalled solve.
//! - With a quasi-Newton Hessian the error can stall while the curvature
//!   pairs rebuild. gh#1016's own case, an L-BFGS dense quadratic, goes 12
//!   iterations at `n = 10`, and more than 15 at `n = 20` and `40`, without a
//!   1% new low in its error before converging to a strict certificate
//!   (`issue_1016_lbfgs_dense_quadratic.rs`).
//!
//! Bounds are allowed: they are what the reported model has.

use pounce_common::types::Number;

/// Relative decrease of the NLP error that counts as progress. The same
/// constant as `tiny_step_stall`'s.
const ERR_PROGRESS: Number = 0.99;

/// Relative decrease of the objective that counts as progress. See the
/// module documentation.
const OBJ_PROGRESS: Number = 1e-9;

#[derive(Debug, Clone)]
pub struct StallStop {
    /// `stall_stop_iters`; `0` disables the stop.
    pub max_iters: usize,
    count: usize,
    quiet: usize,
    best_err: Number,
    best_obj: Number,
    fired: bool,
}

impl StallStop {
    pub fn new(max_iters: usize) -> Self {
        Self {
            max_iters,
            count: 0,
            quiet: 0,
            best_err: Number::INFINITY,
            best_obj: Number::INFINITY,
            fired: false,
        }
    }

    /// One iteration. `acceptable`: the iterate passes the acceptable-level
    /// test, so it has an exit of its own and is left to it: such an iterate
    /// neither counts nor resets the count. `nlp_err`: the scaled NLP error
    /// at the iterate. `obj`: the scaled objective. Returns whether the solve
    /// should stop.
    pub fn observe(&mut self, acceptable: bool, nlp_err: Number, obj: Number) -> bool {
        if self.max_iters == 0 {
            return false;
        }
        let mut progress = false;
        if nlp_err.is_finite() && nlp_err < ERR_PROGRESS * self.best_err {
            self.best_err = nlp_err;
            progress = true;
        }
        if obj.is_finite() {
            if !self.best_obj.is_finite() {
                self.best_obj = obj;
                progress = true;
            } else if obj < self.best_obj - OBJ_PROGRESS * self.best_obj.abs() {
                // The reference moves only on progress, so a drift too slow
                // to count in one step counts once it has accumulated.
                self.best_obj = obj;
                progress = true;
            }
        }
        if progress {
            self.count = 0;
            self.quiet = 0;
            return false;
        }
        self.quiet += 1;
        if acceptable {
            return false;
        }
        self.count += 1;
        if self.count >= self.max_iters {
            self.fired = true;
        }
        self.fired
    }

    /// Consecutive iterations so far without progress, acceptable ones
    /// included (the stop's own count leaves those out). The line search's
    /// warm start reads it: a stall inside the band costs the same sweeps.
    pub fn quiet_iters(&self) -> usize {
        self.quiet
    }

    /// Whether the stop fired in this solve.
    pub fn fired(&self) -> bool {
        self.fired
    }

    /// The lowest NLP error seen in the solve.
    pub fn best_err(&self) -> Number {
        self.best_err
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A cycle at the minimum: neither the error nor the objective sets a new
    /// low after the first pass, so the solve stops after the window.
    #[test]
    fn a_cycle_at_the_minimum_stops_after_the_window() {
        let mut s = StallStop::new(4);
        let cycle = [
            (2.0e-4, 1.0e-3),
            (1.1e-4, 1.0e-3),
            (3.4e-4, 1.000_001e-3),
            (2.6e-4, 1.0e-3),
        ];
        let mut stopped_at = None;
        for (k, &(e, f)) in cycle.iter().cycle().take(20).enumerate() {
            if s.observe(false, e, f) {
                stopped_at = Some(k);
                break;
            }
        }
        // The last progress is the error's low at k = 1; four iterations
        // without progress end at k = 5.
        assert_eq!(stopped_at, Some(5));
        assert!(s.fired());
    }

    /// The other branch, a converging solve: an error falling by 1% within
    /// each window, with the objective flat, never stops.
    #[test]
    fn a_falling_error_never_stops() {
        let mut s = StallStop::new(4);
        let mut e = 1e-2;
        for k in 0..200 {
            let v = if k % 2 == 0 { e } else { 3.0 * e };
            assert!(!s.observe(false, v, 5.0), "iteration {k}");
            if k % 2 == 0 {
                e *= 0.95;
            }
        }
    }

    /// The other branch, a descending solve: an objective still falling, with
    /// the error wandering and never setting a new low, never stops.
    #[test]
    fn a_descending_objective_never_stops() {
        let mut s = StallStop::new(4);
        let mut f = 10.0;
        for k in 0..200 {
            let e = if k == 0 {
                1e-3
            } else {
                2e-3 + 1e-3 * (k % 3) as f64
            };
            assert!(!s.observe(false, e, f), "iteration {k}");
            f -= 1e-6;
        }
    }

    /// A descent too slow to count in one step (2e-10 per iteration against
    /// the 1e-9 threshold) counts once it has accumulated, so it never stops
    /// a window of 15.
    #[test]
    fn a_slow_descent_accumulates_into_progress() {
        let mut s = StallStop::new(15);
        let mut f = 1.0;
        for k in 0..500 {
            assert!(!s.observe(false, 1.0, f), "iteration {k}");
            f -= 2e-10;
        }
    }

    /// With the option at 0, nothing counts.
    #[test]
    fn inert_with_zero() {
        let mut s = StallStop::new(0);
        for _ in 0..20 {
            assert!(!s.observe(false, 1e-3, 1.0));
        }
    }

    /// Acceptable iterates belong to the acceptable-level exit: they neither
    /// count toward the stop nor reset it.
    #[test]
    fn acceptable_iterates_are_left_to_the_acceptable_exit() {
        let mut s = StallStop::new(3);
        assert!(!s.observe(false, 1e-3, 1.0));
        assert!(!s.observe(false, 2e-3, 1.0));
        for _ in 0..10 {
            assert!(!s.observe(true, 5e-3, 1.0));
        }
        assert!(!s.observe(false, 2e-3, 1.0));
        assert!(s.observe(false, 2e-3, 1.0));
    }
}
