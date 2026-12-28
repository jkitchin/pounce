//! End a solve from outside: a check that the solver asks wherever it asks
//! whether its `time_limit` has passed.
//!
//! For a caller that has to end a solve for a reason the solver cannot see, such
//! as a Ctrl-C that Python has received but handles on one thread only. The solve
//! stops as it does at its `time_limit`, with status `TimeLimit`; the caller
//! knows better why, and is expected to discard the result.

use std::cell::RefCell;
use std::sync::Arc;

/// Returns `true` once the solve is to end, and from then on. It is called often
/// (at every iteration, and at every pivot of the active-set solver).
pub type StopCheck = Arc<dyn Fn() -> bool + Send + Sync>;

thread_local! {
    static CHECK: RefCell<Option<StopCheck>> = const { RefCell::new(None) };
}

/// Run `f`, and end every solve in it early once `check` returns `true`. It
/// holds on this thread; one that hands solves to other threads passes on
/// [`current`]. `None` runs `f` without a check, also inside another call.
pub fn with_stop_check<T>(check: Option<StopCheck>, f: impl FnOnce() -> T) -> T {
    struct Restore(Option<StopCheck>);
    impl Drop for Restore {
        fn drop(&mut self) {
            CHECK.with(|slot| *slot.borrow_mut() = self.0.take());
        }
    }
    let _restore = Restore(CHECK.with(|slot| slot.replace(check)));
    f()
}

/// The check of the innermost [`with_stop_check`] on this thread.
pub fn current() -> Option<StopCheck> {
    CHECK.with(|slot| slot.borrow().clone())
}

/// Whether the solves on this thread are to end.
#[inline]
pub fn stop_requested() -> bool {
    // Called outside the borrow: a signal handler may start a solve of its own.
    current().is_some_and(|check| check())
}
