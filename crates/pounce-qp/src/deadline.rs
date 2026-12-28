//! Solve-wide budgets for the active-set solver: a monotonic wall-clock
//! deadline ([`QpOptions::time_limit`]), a cap on working-set changes
//! ([`QpOptions::max_working_set_changes`]) and a cap on pivot-loop
//! iterations ([`QpOptions::max_total_iter`]).
//!
//! One budget per *top-level* solve: the nested stages a solve can reach —
//! homotopy, elastic phase-1 and its penalty passes, feasibility/recovery
//! solves, seeded retries — share the outer budget instead of each restarting
//! it. `max_iter`, by contrast, is a per-pass cap that every one of those
//! stages gets afresh.
//!
//! Running out of any budget is the same event to the solver: every check
//! that stops a solve on its deadline — inside the pivot loops and at the
//! decision points between passes, where a truncated pass must not be read as
//! a verdict — stops it on a spent change budget too. Only the reported
//! status differs ([`cut_off_status`]).
//!
//! [`QpOptions::time_limit`]: crate::QpOptions::time_limit
//! [`QpOptions::max_working_set_changes`]: crate::QpOptions::max_working_set_changes
//! [`QpOptions::max_total_iter`]: crate::QpOptions::max_total_iter

use std::cell::Cell;
use std::time::{Duration, Instant};

use crate::error::QpStatus;

thread_local! {
    static DEADLINE: Cell<Option<Instant>> = const { Cell::new(None) };
    /// Working-set changes the current top-level solve may still make;
    /// `None` when it has no such cap (or there is no scope).
    static CHANGES_LEFT: Cell<Option<u32>> = const { Cell::new(None) };
    /// Pivot-loop iterations the current top-level solve may still start;
    /// `None` when it has no such cap (or there is no scope).
    static ITERS_LEFT: Cell<Option<u32>> = const { Cell::new(None) };
    /// Whether an iteration past that budget has been asked for.
    static ITERS_SPENT: Cell<bool> = const { Cell::new(false) };
    /// When the owning scope started. Used only to report how long a
    /// cancelled solve actually ran (`QpStats::time`), so a timeout is not
    /// recorded as an instantaneous solve.
    static SCOPE_START: Cell<Option<Instant>> = const { Cell::new(None) };
    /// The inertia-shift rung that last factored with the right inertia in
    /// the current top-level solve, with the ladder it was a rung of; `None`
    /// when there is no scope, no factorization has needed a shift yet, or
    /// the last one needed none. Not a budget: it lives here because it has
    /// exactly a budget's lifetime, one top-level solve, shared by its nested
    /// stages. See [`last_inertia_rung`].
    static LAST_INERTIA_RUNG: Cell<Option<InertiaRung>> = const { Cell::new(None) };
}

#[cfg(test)]
thread_local! {
    /// Test-only: when set, `expired` reports `true` once it has been asked
    /// this many more times, inside a scope or not. Lets a test cut a solve
    /// off at a chosen point instead of racing a wall clock.
    static EXPIRE_AFTER_CHECKS: Cell<Option<u64>> = const { Cell::new(None) };
    /// Test-only: whether a check has reported the `EXPIRE_AFTER_CHECKS`
    /// expiry since it was last armed.
    static EXPIRY_FIRED: Cell<bool> = const { Cell::new(false) };
}

/// Test-only: make the deadline expire on the `n`-th next check (`None`
/// clears it). See `EXPIRE_AFTER_CHECKS`.
#[cfg(test)]
pub(crate) fn expire_after_checks(n: Option<u64>) {
    EXPIRE_AFTER_CHECKS.with(|c| c.set(n));
    EXPIRY_FIRED.with(|c| c.set(false));
}

/// Test-only: whether any check has seen the expiry armed by
/// [`expire_after_checks`] since it was armed — that is, whether the solve
/// was actually cut off rather than finishing inside its check budget.
#[cfg(test)]
pub(crate) fn expiry_fired() -> bool {
    EXPIRY_FIRED.with(Cell::get)
}

/// A remembered inertia-shift rung and the ladder it belongs to. A rung index
/// names a shift only together with `(inertia_shift_initial,
/// inertia_shift_factor)`: rung 5 is `δ = 1` under the defaults and `δ =
/// 1e-3` under factor 10. Every ladder in a scope shares the memory, and a
/// nested stage may run with other options, so it is read back only by a
/// ladder with the same parameters (compared bitwise).
#[derive(Clone, Copy)]
struct InertiaRung {
    rung: u32,
    initial_bits: u64,
    factor_bits: u64,
}

pub(crate) struct Guard {
    owner: bool,
}

/// Open the solve-wide scope, unless one is already open — a nested entry
/// point shares the outer solve's budgets and its own `time_limit`,
/// `max_working_set_changes` and `max_total_iter` are ignored.
pub(crate) fn enter(opts: &crate::QpOptions) -> Guard {
    let owner = SCOPE_START.with(|start| {
        if start.get().is_some() {
            false
        } else {
            let now = Instant::now();
            DEADLINE.with(|slot| slot.set(opts.time_limit.and_then(|d| now.checked_add(d))));
            CHANGES_LEFT.with(|slot| slot.set(opts.max_working_set_changes));
            ITERS_LEFT.with(|slot| slot.set(opts.max_total_iter));
            ITERS_SPENT.with(|slot| slot.set(false));
            LAST_INERTIA_RUNG.with(|slot| slot.set(None));
            start.set(Some(now));
            true
        }
    });
    Guard { owner }
}

impl Drop for Guard {
    fn drop(&mut self) {
        if self.owner {
            DEADLINE.with(|slot| slot.set(None));
            CHANGES_LEFT.with(|slot| slot.set(None));
            ITERS_LEFT.with(|slot| slot.set(None));
            ITERS_SPENT.with(|slot| slot.set(false));
            LAST_INERTIA_RUNG.with(|slot| slot.set(None));
            SCOPE_START.with(|s| s.set(None));
        }
    }
}

/// The inertia-shift rung (`0` = `inertia_shift_initial`) that last factored
/// with the right inertia in the current top-level solve, if the last
/// inertia-controlled factorization needed a shift at all and its ladder had
/// these parameters; `None` otherwise, and outside a scope.
///
/// `factorize_with_inertia_control` and `SchurState::reset` start their ladder
/// one rung below this instead of at the bottom. On an indefinite reduced
/// Hessian every active-set step used to climb the same rungs from `δ = 1e-8`:
/// on `eigena2` under `algorithm=active-set-sqp`, 30 370 calls in one solve,
/// each failing rungs 0-4 and factoring at rung 5, about 214 000
/// factorizations for a 110-variable model (the bulk of the coverage job's
/// slow mode).
pub(crate) fn last_inertia_rung(initial: f64, factor: f64) -> Option<u32> {
    SCOPE_START.with(Cell::get)?;
    LAST_INERTIA_RUNG
        .with(Cell::get)
        .filter(|m| m.initial_bits == initial.to_bits() && m.factor_bits == factor.to_bits())
        .map(|m| m.rung)
}

/// Record the outcome of an inertia-controlled factorization: `Some(rung)`
/// when a shifted factor succeeded at `rung`, `None` when the unshifted one
/// did. Forgetting on an unshifted success is what keeps the memory local: a
/// large shift needed once must not set the starting point of an indefinite
/// step hundreds of PD steps later, which may need only `δ = 1e-8`. A no-op
/// outside a scope, so code that factors without one behaves exactly as
/// before.
pub(crate) fn record_inertia_rung(rung: Option<u32>, initial: f64, factor: f64) {
    if SCOPE_START.with(Cell::get).is_some() {
        LAST_INERTIA_RUNG.with(|slot| {
            slot.set(rung.map(|rung| InertiaRung {
                rung,
                initial_bits: initial.to_bits(),
                factor_bits: factor.to_bits(),
            }))
        });
    }
}

#[inline]
pub(crate) fn expired() -> bool {
    #[cfg(test)]
    if let Some(k) = EXPIRE_AFTER_CHECKS.with(Cell::get) {
        if k == 0 {
            EXPIRY_FIRED.with(|c| c.set(true));
            return true;
        }
        EXPIRE_AFTER_CHECKS.with(|c| c.set(Some(k - 1)));
    }
    changes_spent() || iters_spent() || time_passed()
}

/// The current solve's wall-clock deadline, if it has one. The rank probe
/// takes it (gh#1206 B5): the test-only check counter and the change and
/// iteration budgets do not reach it, so the probe never spends them.
pub(crate) fn wall_deadline() -> Option<Instant> {
    DEADLINE.with(Cell::get)
}

/// The wall-clock deadline has passed, or the caller asked to stop
/// ([`crate::stop_check`]).
pub(crate) fn time_passed() -> bool {
    DEADLINE.with(|slot| {
        slot.get()
            .is_some_and(|deadline| Instant::now() >= deadline)
    }) || crate::stop_check::stop_requested()
}

/// The working-set change budget is used up.
fn changes_spent() -> bool {
    CHANGES_LEFT.with(|slot| slot.get() == Some(0))
}

/// The pivot-loop iteration budget is used up: an iteration past it was
/// asked for.
fn iters_spent() -> bool {
    ITERS_SPENT.with(Cell::get)
}

/// Charge one pivot-loop iteration to the solve-wide budget. Every pivot loop
/// calls it at the top of each iteration, just before its own expiry check, so
/// the budget counts the iterations each pass's `max_iter` counts, summed over
/// every pass of the solve. An iteration within the budget runs to completion;
/// the first one past it marks the budget spent, and the check right after
/// stops the solve there.
#[inline]
pub(crate) fn charge_iteration() {
    ITERS_LEFT.with(|slot| match slot.get() {
        Some(0) => ITERS_SPENT.with(|spent| spent.set(true)),
        Some(left) => slot.set(Some(left - 1)),
        None => {}
    });
}

/// Charge one working-set change to the solve-wide budget. Every site that
/// counts a change in `QpStats::n_working_set_changes` calls this, so the
/// budget and the reported count measure the same thing.
#[inline]
pub(crate) fn charge_working_set_change() {
    CHANGES_LEFT.with(|slot| {
        if let Some(left) = slot.get() {
            slot.set(Some(left.saturating_sub(1)));
        }
    });
}

/// The status a solve cut off by [`expired`] reports: `MaxIter` when the
/// working-set change or iteration budget ran out (the solve-wide forms of
/// `max_iter`), and `TimeLimit` when only the clock did.
pub(crate) fn cut_off_status() -> QpStatus {
    if (changes_spent() || iters_spent()) && !time_passed() {
        QpStatus::MaxIter
    } else {
        QpStatus::TimeLimit
    }
}

/// A pass that ended with `status` was cut off by a solve-wide budget, so its
/// result is not a verdict: it reports `TimeLimit`, or a budget is now
/// spent (a change- or iteration-budget cut reports `MaxIter`, which a pass
/// also reports when only its own per-pass `max_iter` ran out). Every decision point
/// between passes tests this, never the status alone.
pub(crate) fn cut_off(status: QpStatus) -> bool {
    status == QpStatus::TimeLimit || expired()
}

/// Wall-clock time spent inside the current top-level solve, or
/// [`Duration::ZERO`] when there is no active scope.
pub(crate) fn scope_elapsed() -> Duration {
    SCOPE_START.with(|s| s.get().map_or(Duration::ZERO, |start| start.elapsed()))
}
