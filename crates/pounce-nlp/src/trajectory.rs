//! Which interior-point (or SQP) trajectory of the current solve is running
//! (gh#1291 item 3).
//!
//! Upstream Ipopt runs one trajectory per `OptimizeTNLP` call. POUNCE can run
//! several inside one call: the second-opinion ladder and its square-system
//! stage, the `mu_strategy_fallback` re-solve, `dual_divergence_retry`, the
//! `solve_quality_audit` re-scale re-solve, the ℓ₁ fallback's outer loop.
//! Each of them starts the algorithm afresh (iteration counter at 0, new
//! iterate), through the *same* user TNLP. A caller that keeps state across
//! `eval_*` calls on the assumption that one call is one trajectory — a
//! quasi-Newton block built inside `eval_h` from successive iterates, say —
//! needs to know when that assumption broke.
//!
//! [`current`] answers it: `0` during the first trajectory of a solve, and
//! one more for every trajectory the solve starts after it. It is valid inside
//! any callback the solve makes (`eval_*`, `intermediate_callback`,
//! `finalize_solution`); a change of value between two calls is a new
//! trajectory. The restoration phase is part of the trajectory it rescues, so
//! it does not move the index.
//!
//! `second_opinion=single-trajectory` switches every such re-solve off, which
//! keeps the index at `0` for the whole call, as upstream behaves.
//!
//! Thread-local, like [`crate::live_iterate`]: a solve runs on one thread, and
//! the frontends' callbacks run on that thread. A solve started from inside
//! another solve's callback shares the counter with it.

use pounce_common::types::Index;
use std::cell::Cell;

thread_local! {
    /// `-1` before the first trajectory of a solve has started.
    static TRAJECTORY: Cell<Index> = const { Cell::new(-1) };
}

/// The index of the trajectory now running: `0` for a solve's first, `k` for
/// the `k`-th re-solve after it. `0` before the first solve on this thread;
/// after a solve, its last trajectory's index until the next solve starts.
pub fn current() -> Index {
    TRAJECTORY.with(|t| t.get().max(0))
}

/// A solve is starting: the next [`begin`] is trajectory `0`.
///
/// Called by the application at the top of a run — not by a re-solve the run
/// itself makes, which continues the count.
pub fn reset() {
    TRAJECTORY.with(|t| t.set(-1));
}

/// A trajectory is starting; returns its index.
pub fn begin() -> Index {
    TRAJECTORY.with(|t| {
        let next = t.get().max(-1) + 1;
        t.set(next);
        next
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_from_zero_after_a_reset() {
        reset();
        assert_eq!(current(), 0);
        assert_eq!(begin(), 0);
        assert_eq!(current(), 0);
        assert_eq!(begin(), 1);
        assert_eq!(begin(), 2);
        assert_eq!(current(), 2);
        reset();
        assert_eq!(current(), 0);
        assert_eq!(begin(), 0);
    }
}
