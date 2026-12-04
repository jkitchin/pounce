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
//! keeps the index at `0` for the whole call, as upstream behaves. The
//! complementarity driver (declared pairs) is not covered: it is a sequence of
//! lowered solves by design, and each is one more trajectory.
//!
//! Thread-local, like [`crate::live_iterate`]: a solve runs on one thread, and
//! the frontends' callbacks run on that thread. A run holds a [`RunScope`],
//! which puts the counter back as it found it when the run ends, so a solve
//! started from inside another solve's callback (a bilevel or surrogate model
//! calling `solve` from `eval_f`) counts its own trajectories from `0` and
//! leaves the outer solve's index as it was. After the outermost solve
//! returns, the index reads `0` again.

use pounce_common::types::Index;
use std::cell::Cell;

thread_local! {
    /// `-1` before the first trajectory of a solve has started.
    static TRAJECTORY: Cell<Index> = const { Cell::new(-1) };
    /// The index the last run on this thread ended on, for [`resume_last_run`].
    static LAST_RUN_END: Cell<Index> = const { Cell::new(-1) };
}

/// The index of the trajectory now running: `0` for a solve's first, `k` for
/// the `k`-th re-solve after it. `0` outside any solve.
pub fn current() -> Index {
    TRAJECTORY.with(|t| t.get().max(0))
}

/// A run is starting: the next [`begin`] is trajectory `0`, until the
/// returned scope drops and the counter goes back to what it was.
///
/// Taken by the application at the top of a run, not by a re-solve the run
/// itself makes, which continues the count. Hold the scope for the whole run:
/// it restores the enclosing value on every exit, a panic's included.
#[must_use = "the run's count ends when the scope drops"]
pub fn start_run() -> RunScope {
    let saved = TRAJECTORY.with(|t| t.replace(-1));
    RunScope { saved }
}

/// Restores the trajectory counter of the enclosing run (or of no run) when
/// dropped. See [`start_run`].
#[derive(Debug)]
pub struct RunScope {
    saved: Index,
}

impl Drop for RunScope {
    fn drop(&mut self) {
        let end = TRAJECTORY.with(|t| t.replace(self.saved));
        LAST_RUN_END.with(|l| l.set(end));
    }
}

/// Continue the count of the run that last ended on this thread: the next
/// [`begin`] is one past its last trajectory.
///
/// For a driver that re-solves a run after the run's own entry point has
/// returned: the second-opinion ladder runs its rungs after the base solve's
/// `optimize_tnlp` came back, and they are trajectories `1, 2, ...` of the
/// same call. Restores like [`start_run`] when dropped.
#[must_use = "the resumed count ends when the scope drops"]
pub fn resume_last_run() -> RunScope {
    let last = LAST_RUN_END.with(Cell::get);
    let saved = TRAJECTORY.with(|t| t.replace(last));
    RunScope { saved }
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
    fn a_run_counts_from_zero_and_restores_on_exit() {
        assert_eq!(current(), 0, "no run yet");
        {
            let _run = start_run();
            assert_eq!(current(), 0);
            assert_eq!(begin(), 0);
            assert_eq!(begin(), 1);
            assert_eq!(current(), 1);
        }
        assert_eq!(current(), 0, "after a run, back to no run");
    }

    #[test]
    fn a_nested_run_leaves_the_outer_count_alone() {
        let _outer = start_run();
        assert_eq!(begin(), 0);
        {
            // A solve started from inside the outer solve's callback.
            let _inner = start_run();
            assert_eq!(begin(), 0);
            assert_eq!(begin(), 1);
            assert_eq!(current(), 1);
        }
        assert_eq!(current(), 0, "the outer run's first trajectory still");
        assert_eq!(begin(), 1, "the outer run's re-solve is its second");
    }

    #[test]
    fn a_resumed_run_continues_where_the_last_one_ended() {
        {
            let _base = start_run();
            begin();
        }
        assert_eq!(current(), 0);
        {
            // The ladder, after the base solve returned.
            let _ladder = resume_last_run();
            assert_eq!(begin(), 1);
            assert_eq!(begin(), 2);
        }
        assert_eq!(current(), 0);
    }

    #[test]
    fn a_panicking_run_still_restores() {
        let r = std::panic::catch_unwind(|| {
            let _run = start_run();
            begin();
            begin();
            panic!("solve panicked");
        });
        assert!(r.is_err());
        assert_eq!(current(), 0);
    }
}
