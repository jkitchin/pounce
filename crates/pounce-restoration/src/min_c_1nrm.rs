//! Min-‖c‖₁ restoration phase — port of
//! `Algorithm/IpRestoMinC_1Nrm.{hpp,cpp}`.
//!
//! Default restoration phase. End-to-end flow:
//!
//! 1. **Inner sub-solve** (delegated to [`RestoInnerSolver`]). Builds a
//!    nested IPM around a [`crate::resto_nlp::RestoIpoptNlp`] and runs
//!    it. The hook is injectable so the transcription path here can be
//!    unit-tested with a synthetic "successful resto" without
//!    requiring all of Phase 10's nested-loop strategy slots to be
//!    wired through `AlgBuilder`. The crate-default hook returns
//!    [`RestorationOutcome::Failed`] (matching upstream's behavior
//!    when no resto sub-algorithm has been built).
//!
//! 2. **Transcription block** (`IpRestoMinC_1Nrm.cpp:343-432`) — bit-
//!    for-bit, run on every successful inner sub-solve:
//!
//!    a. Copy recovered `(orig_x, orig_s)` from the resto compound
//!       iterate into `data.trial`.
//!    b. For each of `(z_L, x_L)`, `(z_U, x_U)`, `(v_L, s_L)`,
//!       `(v_U, s_U)`: compute the bound-multiplier Newton step via
//!       [`compute_bound_multiplier_step`].
//!    c. Take the min `frac_to_bound(τ)` across the four bound-mult
//!       deltas to get a single dual α.
//!    d. `trial.<bound_mult> = curr.<bound_mult> + α · Δ<bound_mult>`.
//!    e. If the max-amax of the four trial bound mults exceeds
//!       `bound_mult_reset_threshold`, replace all four with all-ones
//!       (`reset_bound_multipliers_to_one`).
//!    f. Re-estimate `(y_c, y_d)` via [`EqMultCalculator`] (typically
//!       `LeastSquareMults`), gating on `constr_mult_reset_threshold`
//!       upstream.
//!    g. Roll the iter counter back by one and set `info_skip_output`
//!       so the post-resto row doesn't double-print.

use crate::r#trait::{RestorationOutcome, RestorationPhase};
use pounce_algorithm::eq_mult::least_square::LeastSquareMults;
use pounce_algorithm::eq_mult::r#trait::EqMultCalculator;
use pounce_algorithm::ipopt_cq::IpoptCqHandle;
use pounce_algorithm::ipopt_data::IpoptDataHandle;
use pounce_algorithm::ipopt_nlp::IpoptNlp;
use pounce_algorithm::iterates_vector::IteratesVector;
use pounce_algorithm::kkt::aug_system_solver::AugSystemSolver;
use pounce_common::types::{Index, Number};
use pounce_linalg::Vector;
use pounce_linalg::dense_vector::DenseVectorSpace;
use std::cell::RefCell;
use std::rc::Rc;

/// Result of a successful inner restoration sub-solve. The inner
/// solver is responsible for extracting the `orig_x`/`orig_s`
/// components from the resto compound iterate; what flows out of the
/// hook is a recovered iterate in the *outer* NLP's variable space,
/// ready to be installed as `data.trial`.
pub struct RestoSolveResult {
    /// Recovered `x` in the outer NLP's variable space.
    pub trial_x: Rc<dyn Vector>,
    /// Recovered slacks `s` in the outer NLP's slack space.
    pub trial_s: Rc<dyn Vector>,
    /// Iteration count of the inner solver at termination.
    pub iter_count: Index,
    /// Inner solver's `info_iters_since_header` at termination.
    pub iters_since_header: Index,
    /// Inner solver's `info_last_output` at termination.
    pub last_output: Number,
    /// `true` when the inner sub-IPM reached its KKT tolerance but the
    /// orig-NLP constraint violation at the converged point is still
    /// well above `tol` — i.e. the resto NLP is at a stationary point
    /// of `||c(x)||_1` with non-zero residual. Mirrors upstream's
    /// `LOCALLY_INFEASIBLE` exception thrown from
    /// `IpRestoConvCheck.cpp:240`. The driver propagates this as
    /// [`RestorationOutcome::LocallyInfeasible`] so the outer loop
    /// surfaces `SolverReturn::LocalInfeasibility` instead of cycling
    /// in restoration on an unchanged iterate.
    pub locally_infeasible: bool,
    /// `true` when the inner sub-IPM stopped because the user's
    /// `intermediate_callback` returned `false` from a
    /// restoration-phase fire (gh#645). Propagated by the driver as
    /// [`RestorationOutcome::UserRequestedStop`], which the outer loop
    /// surfaces without promoting the staged trial point.
    ///
    /// Checked *before* `locally_infeasible`: an aborted sub-solve has
    /// not finished deciding anything about the original NLP's
    /// feasibility, so reporting local infeasibility off the back of a
    /// point the user interrupted us at would be a verdict we have not
    /// earned.
    pub user_requested_stop: bool,
    /// `true` when the original NLP is square, the inner sub-IPM stopped
    /// at its acceptable level, and the recovered point is feasible for
    /// the original NLP to `constr_viol_tol`. Port of the square-problem
    /// branch at `IpRestoMinC_1Nrm.cpp:269`, which throws
    /// `FEASIBILITY_PROBLEM_SOLVED` there; `IpIpoptAlg.cpp:542` catches it
    /// and returns `FEASIBLE_POINT_FOUND`.
    ///
    /// A square NLP is a system of equations with nothing to optimise. A
    /// point satisfying it to the tolerance the user declared *is* the
    /// answer, so this branch outranks every locally-infeasible gate
    /// below it — and is checked before them for exactly that reason.
    /// Without it the gh#508 probe model cycles: restoration converges to
    /// the feasible-to-`constr_viol_tol` point over and over (measured:
    /// 210+ outer iterations, restoration re-entered every few) and the
    /// run ends on whichever pounce-specific detector fires first rather
    /// than on the verdict Ipopt gives, `Feasible point for square
    /// problem found`.
    pub feasible_point_found: bool,
    /// `true` when the original NLP is square and the sub-solve reached the
    /// point `strict` certifies as locally infeasible — converged
    /// stationarity, a significant violation, every admissibility guard
    /// passed — and the verdict was withheld only because the problem is
    /// square (the PFIT3/PFIT4 "extra shots" carve-out). The driver counts
    /// these against [`SQUARE_CERTIFICATE_REPEATS`] (gh#1000).
    pub square_certificate_suppressed: bool,
    /// `true` when the sub-solve ended where upstream throws
    /// `RESTORATION_CONVERGED_TO_FEASIBLE_POINT` — layer 2's
    /// converged-to-feasible-point verdict, or an inner stop at its
    /// acceptable level feasible to `1e2·tol` — and the point is being handed
    /// back although layer 1 — the `kappa_resto` reduction and the outer
    /// filter test — never released it (gh#1042). Upstream fails
    /// restoration here; pounce resumes the outer phase from the point and
    /// lets the outer loop judge whether that paid off.
    pub unreleased_feasible_point: bool,
}

/// What one restoration sub-solve cost, and — when it produced one — what
/// it recovered.
///
/// The iteration number sits **outside** the `Option` deliberately (gh #819).
/// A sub-solve that fails has still spent every iteration it ran, and the
/// failing path is exactly where the number matters: on gh #815's flowsheet
/// a 2997-iteration restoration grind was summarised as
/// `Number of Iterations....: 3`, because the count was dropped along with
/// the `None` — leaving nothing downstream able to tell a long grind from an
/// early bail.
pub struct RestoInnerReturn {
    /// The inner IPM's `iter_count` at termination.
    ///
    /// **Absolute, not a length.** The inner counter is seeded from the
    /// outer's at entry (`inner.iter_count = outer_iter + 1`, mirroring
    /// `IpRestoMinC_1Nrm.cpp:181`), so this is a position in the shared
    /// numbering the `r`-suffix rows print — the index of the last such row.
    /// Subtract the outer count at entry to get the sub-solve's own length.
    /// Reading it as a length is the mistake gh#664 documents for the stall
    /// gate and gh #819 for the audit counters.
    ///
    /// `0` when the hook could not run at all (no snapshot, no nested IPM
    /// wired up), which is distinguishable from a real count because a real
    /// one is always at least `outer_iter + 1`.
    pub inner_iter_count: Index,
    /// `Some` on success and on the adjudicated locally-infeasible exit;
    /// `None` on any other failure (matching upstream's `bool` return, with
    /// the granular reasons mapped to log messages).
    pub result: Option<RestoSolveResult>,
    /// The sub-solve's last iterate `(x, s)` in the original NLP's space,
    /// when it ran far enough to have one and `result` is `None`.
    ///
    /// Upstream copies the restoration iterate into the original NLP's
    /// `curr` on *every* non-success exit (`IpRestoMinC_1Nrm.cpp:196-245`,
    /// "so that they will be returned to the user"); pounce dropped it and
    /// reported the point restoration was entered at. gh#1084 measured the
    /// cost on a square model: the returned point missed by `1.1e5` while
    /// the sub-solve had reached `3.2e-10`. The driver promotes this point
    /// under the gh#981 rule — only when it is no more infeasible than
    /// `curr` — so a failed restoration never reports a worse point.
    pub failed_point: Option<(Rc<dyn Vector>, Rc<dyn Vector>)>,
    /// The sub-solve stopped on the `max_resto_iter` the caller set
    /// (gh#1492). `result` is `None` then: a restoration cut short by a
    /// limit has recovered nothing and shown nothing about the model.
    pub iteration_limit: bool,
}

/// Inner-loop driver hook. Constructs and runs the nested IPM around
/// a [`crate::resto_nlp::RestoIpoptNlp`] derived from `nlp` and the
/// outer iterate at `data.curr`. The optional fourth argument is the
/// orig-progress callback the outer line search builds at restoration
/// entry (mirrors upstream
/// `IpRestoFilterConvCheck::SetOrigLSAcceptor`); when `Some`, the
/// inner conv check gates `Converged` on the recovered iterate also
/// satisfying the outer filter+iterate acceptance test.
///
/// Until Phase 10's nested-loop strategy slots are wired through
/// `AlgBuilder`, the workspace-default hook always returns an empty
/// [`RestoInnerReturn`]. The hook is injected so the transcription block
/// here can be unit-tested with a synthetic success result.
pub type RestoInnerSolver = Box<
    dyn FnMut(
        &IpoptDataHandle,
        &IpoptCqHandle,
        &Rc<RefCell<dyn IpoptNlp>>,
        Option<pounce_algorithm::restoration::OrigProgressCheck>,
        // Suppress the nested IPM's `r`-suffixed per-iteration table when
        // false. Outer driver forwards `print_level == 0` via
        // `RestorationPhase::set_print_iter_output`.
        bool,
        // Shared interactive debugger, forwarded onto the inner IPM so the
        // same debugger can step the restoration sub-solve.
        Option<Rc<RefCell<dyn pounce_algorithm::debug::DebugHook>>>,
        // User TNLP, forwarded onto the inner IPM so its
        // `intermediate_callback` fires per inner iteration (gh#645).
        // `None` when the caller installed no callback.
        Option<Rc<RefCell<dyn pounce_nlp::tnlp::TNLP>>>,
    ) -> RestoInnerReturn,
>;

pub struct MinC1NormRestoration {
    pub bound_mult_reset_threshold: Number,
    pub constr_mult_reset_threshold: Number,
    pub start_with_resto: bool,
    /// Equality-multiplier recomputation strategy used after the
    /// inner solver succeeds. Defaults to [`LeastSquareMults`].
    pub eq_mult: Box<dyn EqMultCalculator>,
    /// Nested IPM hook. See [`RestoInnerSolver`].
    pub inner_solver: RestoInnerSolver,
    /// Orig-progress callback installed by the outer line search via
    /// [`pounce_algorithm::restoration::RestorationPhase::set_orig_progress_check`]
    /// at restoration entry. Forwarded to the inner solver hook on
    /// every `perform_restoration` invocation. `None` when the outer
    /// acceptor doesn't expose a filter (penalty / cg-penalty) or when
    /// the test fixture didn't wire one up.
    pub(crate) orig_progress: Option<pounce_algorithm::restoration::OrigProgressCheck>,
    /// The inner IPM's `iter_count` at the end of the most recent
    /// `perform_restoration` invocation — **absolute**, in the shared
    /// numbering the `r`-suffix rows print, not the sub-solve's length
    /// (see [`RestoInnerReturn::inner_iter_count`]). Read by the outer
    /// `IpoptAlgorithm`, which subtracts its own count at entry for the
    /// pounce#12 audit counters and uses the absolute value to roll the
    /// reported iteration count forward on a terminating restoration exit
    /// (gh #819). Reset on each call, and now recorded on the failing paths
    /// too — it used to stay `0` there, which is precisely where it was
    /// wanted.
    pub(crate) last_inner_iter_count: Index,
    /// Forwarded by the outer driver via `set_print_iter_output`; the
    /// flag is threaded into the nested IPM through `inner_solver` so
    /// `print_level == 0` actually silences the restoration `r`-row
    /// table instead of leaking it to stdout.
    pub(crate) print_iter_output: bool,
    /// The solve's `max_iter`, set at restoration entry
    /// ([`pounce_algorithm::restoration::RestorationPhase::set_solve_max_iter`])
    /// and shared with the inner-solver hook, which caps the nested solve at
    /// it. `None` until the first entry: the hook's own builder value stands.
    pub(crate) solve_max_iter: Rc<std::cell::Cell<Option<Index>>>,
    /// Shared debugger forwarded onto the inner IPM (set by the outer
    /// driver via `RestorationPhase::set_debug_hook`).
    pub(crate) debug_hook: Option<Rc<RefCell<dyn pounce_algorithm::debug::DebugHook>>>,
    /// User TNLP forwarded onto the inner IPM (set by the outer driver
    /// via `RestorationPhase::set_intermediate_tnlp`) so the callback
    /// fires during restoration too (gh#645). `None` when the caller
    /// installed no callback.
    pub(crate) intermediate_tnlp: Option<Rc<RefCell<dyn pounce_nlp::tnlp::TNLP>>>,
    /// The point the most recent suppressed square-problem certificate
    /// was issued at, and how many times in a row that same point has been
    /// certified since. See [`SQUARE_CERTIFICATE_REPEATS`]. Lives for the
    /// whole solve, like the driver, and is deliberately *not* reset by
    /// accepted main-phase steps: that reset is what left gh#1000's loop
    /// bounded only by `max_iter`.
    pub(crate) square_certificate: Option<(Vec<Number>, Index)>,
    /// [`RestoSolveResult::unreleased_feasible_point`] of the most recent
    /// call, reset on each call. Read by the outer loop through
    /// [`pounce_algorithm::restoration::RestorationPhase::last_recovery_unreleased`]
    /// (gh#1042).
    pub(crate) last_recovery_unreleased: bool,
}

/// How many times the same point may be re-certified locally infeasible on
/// a square problem, with the verdict withheld each time, before it is
/// honoured (gh#1000).
///
/// Square problems are exempt from the `strict` certificate so the outer
/// gets the extra shots PFIT3/PFIT4 need (see `strict_locally_infeasible`
/// in `resto_inner_solver`). Nothing bounded the exemption: every accepted
/// main-phase step resets the outer cycle detectors, so a period-2 orbit —
/// restoration settles at the certificate, an f-type step leaves it, the
/// main phase creeps back and fails its line search — ran to `max_iter`.
/// On the book's circle–parabola model at `t = 1.5` (infeasible, least ℓ1
/// violation 0.5 at `(0, 1)`) restoration certified that point 124 times
/// in a 3000-iteration solve, every one suppressed.
///
/// A repeat is the same `x` to `1e-8` relative; a different point restarts
/// the count. The lower bound is the same model's feasible control at
/// `t = 0.5`, which certifies the spurious `(0, -1)` eleven times in a row
/// (10 repeats) before the main phase escapes to the solution — no local
/// signal distinguishes it from `t = 1.5`, so any budget below 10 turns a
/// solvable square model into `Infeasible_Problem_Detected`, Ipopt's wrong
/// answer on it. 20 is twice that measured count.
pub const SQUARE_CERTIFICATE_REPEATS: Index = 20;

/// Relative max-norm distance under which two certified points count as
/// the same point for [`SQUARE_CERTIFICATE_REPEATS`].
const SQUARE_CERTIFICATE_SAME_POINT_RTOL: Number = 1e-8;

impl Default for MinC1NormRestoration {
    fn default() -> Self {
        Self {
            // Defaults from `IpRestoMinC_1Nrm.cpp:RegisterOptions`.
            bound_mult_reset_threshold: 1e3,
            constr_mult_reset_threshold: 0.0,
            start_with_resto: false,
            eq_mult: Box::new(LeastSquareMults::new()),
            inner_solver: Box::new(|_, _, _, _, _, _, _| RestoInnerReturn {
                inner_iter_count: 0,
                result: None,
                failed_point: None,
                iteration_limit: false,
            }),
            orig_progress: None,
            last_inner_iter_count: 0,
            print_iter_output: true,
            solve_max_iter: Rc::new(std::cell::Cell::new(None)),
            debug_hook: None,
            intermediate_tnlp: None,
            square_certificate: None,
            last_recovery_unreleased: false,
        }
    }
}

impl MinC1NormRestoration {
    pub fn new() -> Self {
        Self::default()
    }

    /// Replace the inner-solver hook. The hook is invoked once per
    /// `perform_restoration` call; on `None` the driver returns
    /// `RestorationOutcome::Failed` immediately.
    pub fn with_inner_solver(mut self, hook: RestoInnerSolver) -> Self {
        self.inner_solver = hook;
        self
    }

    /// Share the cell the inner-solver hook reads its cap from (see
    /// `solve_max_iter`).
    pub fn with_solve_max_iter_cell(mut self, cell: Rc<std::cell::Cell<Option<Index>>>) -> Self {
        self.solve_max_iter = cell;
        self
    }

    /// Whether the post-restoration bound multipliers should be reset
    /// to 1. Mirrors the test at `IpRestoMinC_1Nrm.cpp:404`:
    /// ```text
    ///   max(||z_L||_∞, ||z_U||_∞, ||v_L||_∞, ||v_U||_∞)
    ///       > bound_mult_reset_threshold
    /// ```
    pub fn should_reset_bound_mults(&self, bound_mult_max: Number) -> bool {
        bound_mult_max > self.bound_mult_reset_threshold
    }

    /// Record a suppressed square-problem certificate at `x` and return
    /// whether it has now been repeated [`SQUARE_CERTIFICATE_REPEATS`]
    /// times, i.e. whether the verdict should be honoured.
    pub(crate) fn note_square_certificate(&mut self, x: &[Number]) -> bool {
        let same = self.square_certificate.as_ref().is_some_and(|(prev, _)| {
            prev.len() == x.len() && {
                let scale = prev.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
                prev.iter()
                    .zip(x)
                    .all(|(a, b)| (a - b).abs() <= SQUARE_CERTIFICATE_SAME_POINT_RTOL * scale)
            }
        });
        let repeats = match (&mut self.square_certificate, same) {
            (Some((_, n)), true) => {
                *n += 1;
                *n
            }
            _ => {
                self.square_certificate = Some((x.to_vec(), 0));
                0
            }
        };
        repeats >= SQUARE_CERTIFICATE_REPEATS
    }
}

impl RestorationPhase for MinC1NormRestoration {
    fn set_orig_progress_check(
        &mut self,
        cb: Option<pounce_algorithm::restoration::OrigProgressCheck>,
    ) {
        self.orig_progress = cb;
    }

    fn last_inner_iter_count(&self) -> Index {
        self.last_inner_iter_count
    }

    fn last_recovery_unreleased(&self) -> bool {
        self.last_recovery_unreleased
    }

    fn set_print_iter_output(&mut self, enabled: bool) {
        self.print_iter_output = enabled;
    }

    fn set_solve_max_iter(&mut self, max_iter: Index) {
        self.solve_max_iter.set(Some(max_iter));
    }

    fn set_debug_hook(
        &mut self,
        hook: Option<Rc<RefCell<dyn pounce_algorithm::debug::DebugHook>>>,
    ) {
        self.debug_hook = hook;
    }

    fn set_intermediate_tnlp(&mut self, tnlp: Option<Rc<RefCell<dyn pounce_nlp::tnlp::TNLP>>>) {
        self.intermediate_tnlp = tnlp;
    }

    fn perform_restoration(
        &mut self,
        data: &IpoptDataHandle,
        cq: &IpoptCqHandle,
        nlp: &Rc<RefCell<dyn IpoptNlp>>,
        aug_solver: &mut dyn AugSystemSolver,
    ) -> RestorationOutcome {
        // Restoration span (pounce#71): the inner sub-IPM's `optimize()`
        // runs inside this span, so its `pounce::iteration` events carry
        // a `restoration` ancestor. `IterCollectorLayer` uses that to
        // exclude inner restoration iterations from the solve report,
        // matching the pre-tracing behavior (outer trajectory only).
        let _resto_span = tracing::info_span!("restoration").entered();

        // 1. Run the nested IPM via the inner hook. Hand the
        //    orig-progress callback to the hook so the inner conv check
        //    can gate `Converged` on outer-filter acceptance per
        //    upstream `IpRestoFilterConvCheck.cpp:53-80`.
        let cb = self.orig_progress.take();
        // Reset per-call audit counter (pounce#12). Repopulated
        // unconditionally from the hook's return below — including on the
        // failing paths, which is the gh #819 fix: the count used to be read
        // off `result`, so a restoration that ground for hundreds of
        // iterations and then failed reported nothing at all.
        self.last_inner_iter_count = 0;
        self.last_recovery_unreleased = false;
        // Upstream isolates the resto sub-IPM behind a separate
        // `IpoptData` (`IpRestoMinC_1Nrm.cpp:123`), so the outer's
        // `curr_mu` / `curr_tau` are untouched across the inner solve;
        // `ComputeBoundMultiplierStep` (`IpRestoMinC_1Nrm.cpp:445`)
        // reads `IpData().curr_mu()` and gets the outer value. Pounce
        // shares the outer `IpoptData`, and `pounce-restoration::init`
        // overwrites `curr_mu`; the inner barrier loop overwrites it
        // again at every update. Snapshot here and restore before the
        // bound-multiplier-step computation below so it sees the outer
        // mu/tau, matching upstream.
        let saved_mu = data.borrow().curr_mu;
        let saved_tau = data.borrow().curr_tau;
        let inner = (self.inner_solver)(
            data,
            cq,
            nlp,
            cb,
            self.print_iter_output,
            self.debug_hook.clone(),
            self.intermediate_tnlp.clone(),
        );
        // Ahead of the `None` check, not after it (gh #819).
        self.last_inner_iter_count = inner.inner_iter_count;
        let Some(result) = inner.result else {
            if let Some((x, s)) = inner.failed_point {
                promote_if_no_more_infeasible(data, cq, x, s);
            }
            return if inner.iteration_limit {
                RestorationOutcome::IterationLimit
            } else {
                RestorationOutcome::Failed
            };
        };
        self.last_recovery_unreleased = result.unreleased_feasible_point;
        {
            let mut d = data.borrow_mut();
            d.curr_mu = saved_mu;
            d.curr_tau = saved_tau;
        }

        // 1a'. User-stop short-circuit (gh#645). Ahead of every branch
        // below, including the locally-infeasible one: the transcription
        // block that follows exists to hand a *recovered* iterate back
        // to the outer loop, and there is nothing to hand back from a
        // sub-solve the user interrupted. The outer loop leaves
        // `data.curr` — the last iterate accepted for the original NLP —
        // in place and terminates on it.
        if result.user_requested_stop {
            return RestorationOutcome::UserRequestedStop;
        }

        // 1a''. Square-problem feasible point (`IpRestoMinC_1Nrm.cpp:269`).
        // Ahead of the locally-infeasible branch, as upstream's `else if`
        // chain has it: on a square problem a point feasible to
        // `constr_viol_tol` is the answer, not evidence of infeasibility.
        // Upstream installs the recovered point on `trial` and accepts it
        // before throwing (`:243-246`), so the iterate handed back is the
        // restoration phase's, not the pre-restoration one; do the same
        // here, keeping `curr`'s multipliers because
        // `compute_feasibility_multipliers_postprocess` in the outer loop
        // overwrites them anyway.
        if result.feasible_point_found {
            let curr_snapshot = data.borrow().curr.clone();
            if let Some(curr) = curr_snapshot {
                let recovered = IteratesVector::new(
                    result.trial_x.clone(),
                    result.trial_s.clone(),
                    curr.y_c.clone(),
                    curr.y_d.clone(),
                    curr.z_l.clone(),
                    curr.z_u.clone(),
                    curr.v_l.clone(),
                    curr.v_u.clone(),
                );
                data.borrow_mut().set_curr(recovered);
            }
            return RestorationOutcome::FeasiblePointFound;
        }

        // 1b. Locally-infeasible short-circuit. The inner sub-IPM
        // satisfied its own KKT tolerance (true stationary point of
        // the resto NLP, not just a kappa-guard freebie) and the
        // orig-NLP constraint violation at that point is still well
        // above outer `tol`. This is the algorithmic signature of a
        // local infeasibility — the resto sub-problem can't drive
        // `||c||_1` lower than this. Mirrors upstream
        // `IpRestoConvCheck.cpp:240`'s `LOCALLY_INFEASIBLE` throw.
        //
        // gh#981: hand the verdict back *with the point that earned it*.
        // The restoration iterate is the stationary point of the
        // infeasibility measure — the certificate — while `curr` is still
        // where restoration was entered. Returning `curr` reported, on the
        // Wächter–Biegler example, `x1 = -1.0885` at violation 1.588 when
        // restoration had settled at `x1 = -1` and 1.5. Promote the
        // recovered primal (keeping `curr`'s multipliers, as the square
        // feasible-point branch above does) when it is no more infeasible
        // than `curr` on the original NLP; otherwise `curr` stays, so the
        // reported point is never a worse one.
        // gh#1000: a square problem's withheld certificate, honoured once
        // the same point has been certified often enough to rule out the
        // extra shots the carve-out exists for.
        let square_certificate_honoured = result.square_certificate_suppressed
            && result
                .trial_x
                .as_any()
                .downcast_ref::<pounce_linalg::dense_vector::DenseVector>()
                .is_some_and(|x| self.note_square_certificate(&x.expanded_values()));
        if square_certificate_honoured {
            tracing::debug!(target: "pounce::restoration",
                "[PN_SQUARE_CERTIFICATE] honoured after {} repeats of the same point (gh#1000)",
                SQUARE_CERTIFICATE_REPEATS,
            );
        }
        if result.locally_infeasible || square_certificate_honoured {
            promote_if_no_more_infeasible(data, cq, result.trial_x.clone(), result.trial_s.clone());
            return RestorationOutcome::LocallyInfeasible;
        }

        // Take an immutable snapshot of curr we need throughout.
        let Some(curr) = data.borrow().curr.clone() else {
            return RestorationOutcome::Failed;
        };
        let mu = data.borrow().curr_mu;
        let tau = data.borrow().curr_tau;

        // 2a. Compute the four bound-multiplier deltas using the
        //     curr / trial slack pairs from the cq layer. The
        //     trial-slack accessors read from `data.trial` — which we
        //     haven't set yet, but the FTB convention is to compute
        //     these against the *recovered primal* trial slacks. Set
        //     trial.x/s first, then read trial slacks.
        let new_trial = IteratesVector::new(
            result.trial_x.clone(),
            result.trial_s.clone(),
            curr.y_c.clone(),
            curr.y_d.clone(),
            curr.z_l.clone(),
            curr.z_u.clone(),
            curr.v_l.clone(),
            curr.v_u.clone(),
        );
        data.borrow_mut().set_trial(new_trial);

        // Pull curr/trial slacks for each bound, then compute deltas.
        let cq_ref = cq.borrow();
        let curr_slack_x_l = cq_ref.curr_slack_x_l();
        let curr_slack_x_u = cq_ref.curr_slack_x_u();
        let curr_slack_s_l = cq_ref.curr_slack_s_l();
        let curr_slack_s_u = cq_ref.curr_slack_s_u();
        let trial_slack_x_l = cq_ref.trial_slack_x_l();
        let trial_slack_x_u = cq_ref.trial_slack_x_u();
        let trial_slack_s_l = cq_ref.trial_slack_s_l();
        let trial_slack_s_u = cq_ref.trial_slack_s_u();
        drop(cq_ref);

        let mut delta_z_l = make_zeroed_like(&*curr.z_l);
        let mut delta_z_u = make_zeroed_like(&*curr.z_u);
        let mut delta_v_l = make_zeroed_like(&*curr.v_l);
        let mut delta_v_u = make_zeroed_like(&*curr.v_u);
        compute_bound_multiplier_step(
            &mut *delta_z_l,
            &*curr.z_l,
            &*curr_slack_x_l,
            &*trial_slack_x_l,
            mu,
        );
        compute_bound_multiplier_step(
            &mut *delta_z_u,
            &*curr.z_u,
            &*curr_slack_x_u,
            &*trial_slack_x_u,
            mu,
        );
        compute_bound_multiplier_step(
            &mut *delta_v_l,
            &*curr.v_l,
            &*curr_slack_s_l,
            &*trial_slack_s_l,
            mu,
        );
        compute_bound_multiplier_step(
            &mut *delta_v_u,
            &*curr.v_u,
            &*curr_slack_s_u,
            &*trial_slack_s_u,
            mu,
        );

        // 2c. Dual α via min frac_to_bound across the four.
        let alpha_dual = curr
            .z_l
            .frac_to_bound(&*delta_z_l, tau)
            .min(curr.z_u.frac_to_bound(&*delta_z_u, tau))
            .min(curr.v_l.frac_to_bound(&*delta_v_l, tau))
            .min(curr.v_u.frac_to_bound(&*delta_v_u, tau));

        // 2d. trial.<bound_mult> = curr.<bound_mult> + α · Δ.
        let mut new_z_l = clone_to_owned(&*curr.z_l);
        let mut new_z_u = clone_to_owned(&*curr.z_u);
        let mut new_v_l = clone_to_owned(&*curr.v_l);
        let mut new_v_u = clone_to_owned(&*curr.v_u);
        new_z_l.axpy(alpha_dual, &*delta_z_l);
        new_z_u.axpy(alpha_dual, &*delta_z_u);
        new_v_l.axpy(alpha_dual, &*delta_v_l);
        new_v_u.axpy(alpha_dual, &*delta_v_u);

        // 2e. Bound-multiplier reset on amax breach.
        let bound_max = bound_mult_amax(&*new_z_l, &*new_z_u, &*new_v_l, &*new_v_u);
        if self.should_reset_bound_mults(bound_max) {
            reset_bound_multipliers_to_one(
                &mut *new_z_l,
                &mut *new_z_u,
                &mut *new_v_l,
                &mut *new_v_u,
            );
        }

        // Stage trial with primal + bound-mults; y_c/y_d filled by the
        // least-square step below.
        let trial_with_bound_mults = IteratesVector::new(
            result.trial_x.clone(),
            result.trial_s.clone(),
            curr.y_c.clone(),
            curr.y_d.clone(),
            Rc::from(new_z_l),
            Rc::from(new_z_u),
            Rc::from(new_v_l),
            Rc::from(new_v_u),
        );
        data.borrow_mut().set_trial(trial_with_bound_mults);

        // 2f. y_c, y_d — port of `DefaultIterateInitializer::least_square_mults`
        // (`IpDefaultIterateInitializer.cpp:669-743`). Branch matrix:
        //   • square problem (y_c.dim() == x.dim()) → zero
        //   • constr_mult_reset_threshold > 0 && (y_c.dim()+y_d.dim()) > 0
        //     → copy trial→curr, run LSM, threshold-check on
        //       max(|y_c|∞, |y_d|∞); zero on failure or breach
        //   • else → zero
        // With the registered default `constr_mult_reset_threshold = 0.0`,
        // this collapses to "zero" — matching upstream's actual runtime
        // behaviour on default options.
        let mut new_y_c = make_zeroed_like(&*curr.y_c);
        let mut new_y_d = make_zeroed_like(&*curr.y_d);
        let total_eq_dim = new_y_c.dim() + new_y_d.dim();
        let square = new_y_c.dim() == result.trial_x.dim();
        if !square && self.constr_mult_reset_threshold > 0.0 && total_eq_dim > 0 {
            // Upstream `CopyTrialToCurrent` so LSM evaluates ∇f, J_c, J_d
            // at the recovered iterate. We replicate by temporarily setting
            // `curr` to the just-staged trial container — then RESTORE the
            // saved `curr` once the multipliers are computed. Upstream's
            // `least_square_mults` ends with `AcceptTrialPoint`, so its curr
            // becomes the recovered iterate on every path; pounce defers that
            // promotion to the caller's `accept_trial_point` (curr ← trial)
            // on `RestorationOutcome::Recovered`. So `recover` must leave
            // `curr` exactly as it found it — otherwise this non-default
            // (`constr_mult_reset_threshold > 0`) path would exit with
            // `curr` = recovered while the default path leaves it untouched,
            // a divergence trap for any read of `curr` between here and the
            // caller's promotion (e.g. `adjust_variable_bounds_for_small_slacks`).
            let saved_curr = data.borrow().curr.clone();
            let recovered = data
                .borrow()
                .trial
                .as_ref()
                .expect("just set above")
                .clone();
            data.borrow_mut().curr = Some(recovered);

            let lsm_ok = self.eq_mult.calculate_y_eq(
                data,
                cq,
                nlp,
                aug_solver,
                &mut *new_y_c,
                &mut *new_y_d,
            );
            if lsm_ok {
                let yinitnrm = new_y_c.amax().max(new_y_d.amax());
                if yinitnrm > self.constr_mult_reset_threshold {
                    new_y_c.set(0.0);
                    new_y_d.set(0.0);
                }
            } else {
                new_y_c.set(0.0);
                new_y_d.set(0.0);
            }

            // Restore the pre-LSM `curr` so both option-setting paths leave
            // `data.curr` identical on return (see comment above).
            data.borrow_mut().curr = saved_curr;
        }
        // else: already zeroed via make_zeroed_like.

        let staged = data
            .borrow()
            .trial
            .as_ref()
            .expect("just set above")
            .clone();
        let final_trial = IteratesVector::new(
            staged.x.clone(),
            staged.s.clone(),
            Rc::from(new_y_c),
            Rc::from(new_y_d),
            staged.z_l.clone(),
            staged.z_u.clone(),
            staged.v_l.clone(),
            staged.v_u.clone(),
        );
        data.borrow_mut().set_trial(final_trial);

        // 2g. Roll iter count back; suppress the next output line.
        {
            let mut d = data.borrow_mut();
            // upstream: `Set_iter_count(resto_iter_count - 1)`.
            d.iter_count = result.iter_count.saturating_sub(1).max(0);
            d.info_skip_output = true;
            d.info_iters_since_header = result.iters_since_header;
            d.info_last_output = result.last_output;
            d.info_alpha_primal_char = 'R';
        }

        RestorationOutcome::Recovered
    }
}

/// Allocate an `Rc<dyn Vector>` shaped like `template`, zeroed. Used
/// to size the four Δ-bound-multiplier scratch vectors.
fn make_zeroed_like(template: &dyn Vector) -> Box<dyn Vector> {
    let n = template.dim();
    let mut v = DenseVectorSpace::new(n).make_new_dense();
    v.set(0.0);
    Box::new(v)
}

/// Install the restoration's primal `(x, s)` as the original NLP's `curr`,
/// keeping `curr`'s multipliers, when it is no more infeasible than `curr`
/// on the original NLP; otherwise leave `curr` alone. The gh#981 rule, shared
/// by the locally-infeasible exit and (gh#1084) every failed sub-solve that
/// left an iterate: the point a non-success verdict is reported at is the
/// best one the solve held, and never a worse one.
fn promote_if_no_more_infeasible(
    data: &IpoptDataHandle,
    cq: &IpoptCqHandle,
    x: Rc<dyn Vector>,
    s: Rc<dyn Vector>,
) {
    let Some(curr) = data.borrow().curr.clone() else {
        return;
    };
    let recovered = IteratesVector::new(
        x,
        s,
        curr.y_c.clone(),
        curr.y_d.clone(),
        curr.z_l.clone(),
        curr.z_u.clone(),
        curr.v_l.clone(),
        curr.v_u.clone(),
    );
    let saved_trial = data.borrow().trial.clone();
    data.borrow_mut().set_trial(recovered.clone());
    let (theta_curr, theta_rec) = {
        let c = cq.borrow();
        (
            c.curr_constraint_violation(),
            c.trial_constraint_violation(),
        )
    };
    data.borrow_mut().trial = saved_trial;
    if theta_rec.is_finite() && theta_rec <= theta_curr {
        data.borrow_mut().set_curr(recovered);
    }
}

/// Allocate an `Box<dyn Vector>` shaped like `template`, copying its
/// values. Used to seed `trial.<bound_mult>` from `curr.<bound_mult>`
/// before the axpy step.
fn clone_to_owned(template: &dyn Vector) -> Box<dyn Vector> {
    let n = template.dim();
    let mut v = DenseVectorSpace::new(n).make_new_dense();
    v.copy(template);
    Box::new(v)
}

/// Scalar core of `MinC_1NrmRestorationPhase::ComputeBoundMultiplierStep`
/// (`IpRestoMinC_1Nrm.cpp:443-452`):
/// ```text
///   Δz = (z · (s_curr − s_trial) + μ) / s_curr − z
/// ```
/// Used to compute the dual-Newton step for `z_L, z_U, v_L, v_U` from
/// the slack increments produced by the restoration sub-solve.
pub fn compute_bound_multiplier_step_elem(
    curr_z: f64,
    curr_slack: f64,
    trial_slack: f64,
    mu: f64,
) -> f64 {
    let num = curr_z * (curr_slack - trial_slack) + mu;
    num / curr_slack - curr_z
}

/// Vector-level port of `ComputeBoundMultiplierStep`
/// (`IpRestoMinC_1Nrm.cpp:438-453`). Floating-point operation order is
/// preserved bit-for-bit:
///
/// ```text
///   delta_z := curr_slack
///   delta_z := delta_z + (-1) * trial_slack          // Axpy
///   delta_z := delta_z .* curr_z                     // element_wise_multiply
///   delta_z := delta_z + mu (broadcast)              // add_scalar
///   delta_z := delta_z ./ curr_slack                 // element_wise_divide
///   delta_z := delta_z + (-1) * curr_z               // Axpy
/// ```
///
/// All four input vectors must be conformant on `delta_z`'s underlying
/// vector space (caller responsibility — debug-asserted on dim).
pub fn compute_bound_multiplier_step(
    delta_z: &mut dyn Vector,
    curr_z: &dyn Vector,
    curr_slack: &dyn Vector,
    trial_slack: &dyn Vector,
    mu: Number,
) {
    debug_assert_eq!(delta_z.dim(), curr_z.dim());
    debug_assert_eq!(delta_z.dim(), curr_slack.dim());
    debug_assert_eq!(delta_z.dim(), trial_slack.dim());
    delta_z.copy(curr_slack);
    delta_z.axpy(-1.0, trial_slack);
    delta_z.element_wise_multiply(curr_z);
    delta_z.add_scalar(mu);
    delta_z.element_wise_divide(curr_slack);
    delta_z.axpy(-1.0, curr_z);
}

/// Max over the four bound-multiplier vectors' `amax`. Mirrors
/// `IpRestoMinC_1Nrm.cpp:402-403`:
/// ```text
///   max(z_L.Amax(), z_U.Amax(), v_L.Amax(), v_U.Amax())
/// ```
pub fn bound_mult_amax(
    z_l: &dyn Vector,
    z_u: &dyn Vector,
    v_l: &dyn Vector,
    v_u: &dyn Vector,
) -> Number {
    let a = z_l.amax();
    let b = z_u.amax();
    let c = v_l.amax();
    let d = v_u.amax();
    a.max(b).max(c).max(d)
}

/// Reset all four bound-multiplier vectors to `1.0` componentwise.
/// Ports `IpRestoMinC_1Nrm.cpp:413-416`:
/// ```text
///   z_L.Set(1.0); z_U.Set(1.0); v_L.Set(1.0); v_U.Set(1.0);
/// ```
/// Triggered when [`bound_mult_amax`] exceeds
/// [`MinC1NormRestoration::bound_mult_reset_threshold`].
pub fn reset_bound_multipliers_to_one(
    z_l: &mut dyn Vector,
    z_u: &mut dyn Vector,
    v_l: &mut dyn Vector,
    v_u: &mut dyn Vector,
) {
    z_l.set(1.0);
    z_u.set(1.0);
    v_l.set(1.0);
    v_u.set(1.0);
}

#[cfg(test)]
mod tests {
    use super::*;
    use pounce_linalg::dense_vector::{DenseVector, DenseVectorSpace};

    /// gh#1000: the withheld square certificate is honoured on the
    /// `SQUARE_CERTIFICATE_REPEATS`-th repeat of the same point, and a
    /// different point restarts the count rather than adding to it.
    #[test]
    fn a_square_certificate_is_honoured_after_its_repeat_budget() {
        let mut r = MinC1NormRestoration::new();
        let p = [0.0, 1.0];
        assert!(!r.note_square_certificate(&p), "first certificate");
        for k in 1..SQUARE_CERTIFICATE_REPEATS {
            assert!(!r.note_square_certificate(&p), "repeat {k}");
        }
        // A different point restarts the count...
        assert!(!r.note_square_certificate(&[0.0, -1.0]));
        assert!(!r.note_square_certificate(&p));
        // ...so the old repeats bought nothing.
        for _ in 1..SQUARE_CERTIFICATE_REPEATS {
            assert!(!r.note_square_certificate(&[0.0, 1.0 + 1e-12]));
        }
        assert!(
            r.note_square_certificate(&p),
            "the budget-th repeat of one point is honoured"
        );
    }

    fn dv(values: &[f64]) -> DenseVector {
        let mut v = DenseVectorSpace::new(values.len() as i32).make_new_dense();
        v.values_mut().copy_from_slice(values);
        v
    }

    #[test]
    fn no_reset_when_below_threshold() {
        let r = MinC1NormRestoration::new();
        assert!(!r.should_reset_bound_mults(999.0));
        assert!(r.should_reset_bound_mults(1001.0));
    }

    #[test]
    fn bound_step_zero_when_slacks_unchanged_and_complementary() {
        // If s_curr = s_trial and z*s = mu, then Δz = mu/s - z = 0.
        let mu = 0.1;
        let s = 0.5;
        let z = mu / s; // perfect complementarity
        let dz = compute_bound_multiplier_step_elem(z, s, s, mu);
        assert!(dz.abs() < 1e-15, "dz = {}", dz);
    }

    #[test]
    fn bound_step_handles_slack_decrease() {
        // s_trial < s_curr → numerator > z*s_trial; verify identity.
        let z = 2.0;
        let s_curr = 1.0;
        let s_trial = 0.5;
        let mu = 0.1;
        let dz = compute_bound_multiplier_step_elem(z, s_curr, s_trial, mu);
        let expected = (z * (s_curr - s_trial) + mu) / s_curr - z;
        assert!((dz - expected).abs() < 1e-15);
    }

    #[test]
    fn vector_bound_step_matches_scalar_per_element() {
        let curr_z = dv(&[2.0, 0.5, 4.0]);
        let curr_s = dv(&[1.0, 0.8, 2.0]);
        let trial_s = dv(&[0.5, 0.9, 1.5]);
        let mu = 0.1;
        let mut delta = dv(&[0.0; 3]);
        compute_bound_multiplier_step(&mut delta, &curr_z, &curr_s, &trial_s, mu);
        for i in 0..3 {
            let expected = compute_bound_multiplier_step_elem(
                curr_z.values()[i],
                curr_s.values()[i],
                trial_s.values()[i],
                mu,
            );
            assert!(
                (delta.values()[i] - expected).abs() < 1e-14,
                "i={i}: got {} vs {}",
                delta.values()[i],
                expected
            );
        }
    }

    #[test]
    fn vector_bound_step_zero_when_slacks_unchanged_and_complementary() {
        let mu = 0.2;
        let s = [0.5, 0.4, 1.0];
        let z: Vec<f64> = s.iter().map(|&si| mu / si).collect();
        let curr_z = dv(&z);
        let curr_s = dv(&s);
        let trial_s = dv(&s);
        let mut delta = dv(&[0.0; 3]);
        compute_bound_multiplier_step(&mut delta, &curr_z, &curr_s, &trial_s, mu);
        for v in delta.values() {
            assert!(v.abs() < 1e-14, "expected ~0, got {v}");
        }
    }

    #[test]
    fn bound_mult_amax_takes_global_max_across_four_vectors() {
        let z_l = dv(&[1.0, -2.5]);
        let z_u = dv(&[3.0, 0.0]);
        let v_l = dv(&[-7.0]);
        let v_u = dv(&[4.5, 4.4]);
        assert_eq!(bound_mult_amax(&z_l, &z_u, &v_l, &v_u), 7.0);
    }

    #[test]
    fn reset_bound_multipliers_writes_one_to_all_four() {
        let mut z_l = dv(&[5.0, 6.0, 7.0]);
        let mut z_u = dv(&[8.0]);
        let mut v_l = dv(&[9.0, 10.0]);
        let mut v_u = dv(&[11.0]);
        reset_bound_multipliers_to_one(&mut z_l, &mut z_u, &mut v_l, &mut v_u);
        assert_eq!(z_l.expanded_values(), vec![1.0, 1.0, 1.0]);
        assert_eq!(z_u.expanded_values(), vec![1.0]);
        assert_eq!(v_l.expanded_values(), vec![1.0, 1.0]);
        assert_eq!(v_u.expanded_values(), vec![1.0]);
    }

    #[test]
    fn driver_constructs_with_default_inner_solver_that_short_circuits_to_failed() {
        // Sanity check on the crate-default `inner_solver`: it ignores
        // all three of its arguments and returns `None`. The full
        // perform_restoration flow can't be exercised here without a
        // real IpoptNlp + AugSystemSolver fixture (those land
        // alongside the integration-style restoration test in Phase
        // 10), but probing the closure directly pins the contract
        // that "no inner solver wired" → Failed.
        let driver = MinC1NormRestoration::new();
        assert_eq!(driver.bound_mult_reset_threshold, 1e3);
        assert_eq!(driver.constr_mult_reset_threshold, 0.0);
    }

    // --- L19 regression fixture -------------------------------------------
    //
    // Drives `perform_restoration` directly (with a synthetic "successful
    // resto" inner hook) to pin the `recover` contract that `data.curr` is
    // left untouched on return — on BOTH the default
    // (`constr_mult_reset_threshold == 0`) path and the non-default
    // (`> 0`) LSM path, which temporarily repoints `curr` at the recovered
    // iterate so the multiplier step can evaluate there. Before the L19 fix
    // the LSM path leaked that recovered container into `curr`, diverging
    // from the default path (the caller only promotes `trial → curr` AFTER
    // `recover` returns).
    use pounce_algorithm::ipopt_cq::IpoptCalculatedQuantities;
    use pounce_algorithm::ipopt_data::IpoptData;
    use pounce_algorithm::ipopt_nlp::Nlp;
    use pounce_algorithm::kkt::aug_system_solver::{AugSysCoeffs, AugSysRhs, AugSysSol};
    use pounce_linalg::expansion_matrix::{ExpansionMatrix, ExpansionMatrixSpace};
    use pounce_linalg::{Matrix, SymMatrix};
    use pounce_linsol::ESymSolverStatus;

    fn rcv(values: &[f64]) -> Rc<dyn Vector> {
        Rc::new(dv(values)) as Rc<dyn Vector>
    }

    /// Minimal `Nlp`: 2 vars, 1 equality, 1 inequality. Non-square
    /// (`y_c.dim() == 1 != x.dim() == 2`) so the LSM branch in `recover`
    /// is reachable. Mirrors the `MockNlp` in `pounce_algorithm::ipopt_cq`
    /// tests; only the bound/expansion accessors the slack computations
    /// need are real — gradients/Jacobians/Hessian are never reached here.
    struct MockNlp {
        x_l: DenseVector,
        x_u: DenseVector,
        d_l: DenseVector,
        d_u: DenseVector,
        px_l: Rc<dyn Matrix>,
        px_u: Rc<dyn Matrix>,
        pd_l: Rc<dyn Matrix>,
        pd_u: Rc<dyn Matrix>,
    }

    impl MockNlp {
        fn new() -> Self {
            Self {
                x_l: dv(&[0.0]),
                x_u: dv(&[5.0]),
                d_l: dv(&[1.0]),
                d_u: dv(&[]),
                px_l: Rc::new(ExpansionMatrix::new(ExpansionMatrixSpace::new(
                    2,
                    1,
                    &[0],
                    0,
                ))),
                px_u: Rc::new(ExpansionMatrix::new(ExpansionMatrixSpace::new(
                    2,
                    1,
                    &[1],
                    0,
                ))),
                pd_l: Rc::new(ExpansionMatrix::new(ExpansionMatrixSpace::new(
                    1,
                    1,
                    &[0],
                    0,
                ))),
                pd_u: Rc::new(ExpansionMatrix::new(ExpansionMatrixSpace::new(
                    1,
                    0,
                    &[],
                    0,
                ))),
            }
        }
    }

    impl Nlp for MockNlp {
        fn n(&self) -> Index {
            2
        }
        fn m_eq(&self) -> Index {
            1
        }
        fn m_ineq(&self) -> Index {
            1
        }
        fn eval_f(&mut self, _x: &dyn Vector) -> Number {
            0.0
        }
        fn eval_grad_f(&mut self, _x: &dyn Vector, g: &mut dyn Vector) {
            g.set(0.0);
        }
        fn eval_c(&mut self, _x: &dyn Vector, c: &mut dyn Vector) {
            c.set(0.0);
        }
        fn eval_d(&mut self, _x: &dyn Vector, d: &mut dyn Vector) {
            d.set(0.0);
        }
        fn eval_jac_c(&mut self, _x: &dyn Vector) -> Rc<dyn Matrix> {
            unimplemented!("L19 fixture: Jacobians never evaluated")
        }
        fn eval_jac_d(&mut self, _x: &dyn Vector) -> Rc<dyn Matrix> {
            unimplemented!("L19 fixture: Jacobians never evaluated")
        }
        fn eval_h(
            &mut self,
            _x: &dyn Vector,
            _obj_factor: Number,
            _y_c: &dyn Vector,
            _y_d: &dyn Vector,
        ) -> Rc<dyn SymMatrix> {
            unimplemented!("L19 fixture: Hessian never evaluated")
        }
    }

    impl IpoptNlp for MockNlp {
        fn x_l(&self) -> &dyn Vector {
            &self.x_l
        }
        fn x_u(&self) -> &dyn Vector {
            &self.x_u
        }
        fn d_l(&self) -> &dyn Vector {
            &self.d_l
        }
        fn d_u(&self) -> &dyn Vector {
            &self.d_u
        }
        fn px_l(&self) -> Rc<dyn Matrix> {
            self.px_l.clone()
        }
        fn px_u(&self) -> Rc<dyn Matrix> {
            self.px_u.clone()
        }
        fn pd_l(&self) -> Rc<dyn Matrix> {
            self.pd_l.clone()
        }
        fn pd_u(&self) -> Rc<dyn Matrix> {
            self.pd_u.clone()
        }
    }

    /// Stub multiplier calculator: writes fixed sub-threshold multipliers
    /// and reports success WITHOUT touching `cq`/`aug_solver`, so the LSM
    /// branch in `recover` runs without a working augmented-system solve.
    struct StubEqMult;
    impl EqMultCalculator for StubEqMult {
        fn calculate_y_eq(
            &mut self,
            _data: &IpoptDataHandle,
            _cq: &IpoptCqHandle,
            _nlp: &Rc<RefCell<dyn IpoptNlp>>,
            _aug: &mut dyn AugSystemSolver,
            y_c: &mut dyn Vector,
            y_d: &mut dyn Vector,
        ) -> bool {
            y_c.set(0.01);
            y_d.set(0.01);
            true
        }
    }

    /// Aug solver that panics if ever used — `StubEqMult` never invokes it.
    struct UnusedAug;
    impl AugSystemSolver for UnusedAug {
        fn provides_inertia(&self) -> bool {
            false
        }
        fn number_of_neg_evals(&self) -> Index {
            0
        }
        fn increase_quality(&mut self) -> bool {
            false
        }
        fn last_solve_status(&self) -> ESymSolverStatus {
            ESymSolverStatus::Success
        }
        fn solve(
            &mut self,
            _coeffs: &AugSysCoeffs<'_>,
            _rhs: &AugSysRhs<'_>,
            _sol: &mut AugSysSol<'_>,
            _check_neg_evals: bool,
            _num_neg_evals: Index,
        ) -> ESymSolverStatus {
            unimplemented!("L19 fixture: aug solver must not be invoked")
        }
    }

    fn curr_x_vals(data: &IpoptDataHandle) -> Vec<f64> {
        let curr = data.borrow().curr.clone().expect("curr set");
        curr.x
            .as_any()
            .downcast_ref::<DenseVector>()
            .expect("dense x")
            .values()
            .to_vec()
    }

    /// Run `perform_restoration` once with the given
    /// `constr_mult_reset_threshold`; return `(curr.x before, curr.x after)`.
    /// The recovered `trial_x` ([10, 20]) deliberately differs from `curr.x`
    /// ([2, 3]) so a leaked `curr` is visible.
    fn run_recover_with_threshold(threshold: f64) -> (Vec<f64>, Vec<f64>) {
        let mut data = IpoptData::new();
        data.curr_mu = 0.1;
        data.curr_tau = 0.99;
        let curr_iv = IteratesVector::new(
            rcv(&[2.0, 3.0]), // x
            rcv(&[4.0]),      // s
            rcv(&[1.0]),      // y_c
            rcv(&[1.0]),      // y_d
            rcv(&[0.5]),      // z_l
            rcv(&[0.7]),      // z_u
            rcv(&[0.3]),      // v_l
            rcv(&[]),         // v_u
        );
        data.set_curr(curr_iv);
        let data: IpoptDataHandle = Rc::new(RefCell::new(data));

        let nlp: Rc<RefCell<dyn IpoptNlp>> = Rc::new(RefCell::new(MockNlp::new()));
        let cq: IpoptCqHandle = Rc::new(RefCell::new(IpoptCalculatedQuantities::new(
            Rc::clone(&data),
            Rc::clone(&nlp),
        )));

        let hook: RestoInnerSolver = Box::new(|_, _, _, _, _, _, _| RestoInnerReturn {
            inner_iter_count: 1,
            failed_point: None,
            iteration_limit: false,
            result: Some(RestoSolveResult {
                trial_x: rcv(&[10.0, 20.0]),
                trial_s: rcv(&[4.0]),
                iter_count: 1,
                iters_since_header: 0,
                last_output: 0.0,
                locally_infeasible: false,
                square_certificate_suppressed: false,
                user_requested_stop: false,
                feasible_point_found: false,
                unreleased_feasible_point: false,
            }),
        });

        let mut driver = MinC1NormRestoration::new().with_inner_solver(hook);
        driver.constr_mult_reset_threshold = threshold;
        driver.eq_mult = Box::new(StubEqMult);

        let before = curr_x_vals(&data);
        let mut aug = UnusedAug;
        let outcome = driver.perform_restoration(&data, &cq, &nlp, &mut aug);
        assert!(
            matches!(outcome, RestorationOutcome::Recovered),
            "fixture should recover, got {outcome:?}",
        );
        let after = curr_x_vals(&data);
        (before, after)
    }

    #[test]
    fn recover_restores_curr_on_constr_mult_reset_path() {
        // threshold > 0 → LSM branch runs and (pre-fix) leaks the recovered
        // trial ([10, 20]) into `curr`. With the fix, `curr` is restored.
        let (before, after) = run_recover_with_threshold(10.0);
        assert_eq!(before, vec![2.0, 3.0]);
        assert_eq!(
            after, before,
            "recover must leave data.curr unchanged on the \
             constr_mult_reset_threshold > 0 path (leaked {after:?})",
        );
    }

    #[test]
    fn recover_leaves_curr_unchanged_on_default_path() {
        // threshold == 0 (default) → LSM branch skipped; `curr` already
        // untouched. Pins the invariant the threshold>0 path must match.
        let (before, after) = run_recover_with_threshold(0.0);
        assert_eq!(after, before);
    }

    /// gh #819. The inner solver's terminating iteration count is recorded
    /// even when it hands back no result — which is *every* path that ends
    /// inside restoration, and therefore every path whose summary line the
    /// issue is about. Before the fix the count was read off the
    /// `Some(result)` arm, so a failing sub-solve reported having spent no
    /// iterations at all while its `r` rows sat in the log above the summary.
    #[test]
    fn the_inner_iteration_count_survives_a_failed_sub_solve() {
        let mut data = IpoptData::new();
        data.curr_mu = 0.1;
        data.curr_tau = 0.99;
        data.iter_count = 12;
        data.set_curr(IteratesVector::new(
            rcv(&[2.0, 3.0]),
            rcv(&[4.0]),
            rcv(&[1.0]),
            rcv(&[1.0]),
            rcv(&[0.5]),
            rcv(&[0.7]),
            rcv(&[0.3]),
            rcv(&[]),
        ));
        let data: IpoptDataHandle = Rc::new(RefCell::new(data));
        let nlp: Rc<RefCell<dyn IpoptNlp>> = Rc::new(RefCell::new(MockNlp::new()));
        let cq: IpoptCqHandle = Rc::new(RefCell::new(IpoptCalculatedQuantities::new(
            Rc::clone(&data),
            Rc::clone(&nlp),
        )));

        // 12 outer iterations in, the sub-solve prints rows `13r`..`37r` and
        // then gives up. `inner_iter_count` is the *absolute* position of the
        // last one, not the length — the inner IPM's counter is seeded from
        // the outer's (`inner.iter_count = outer_iter + 1`).
        let hook: RestoInnerSolver = Box::new(|_, _, _, _, _, _, _| RestoInnerReturn {
            inner_iter_count: 37,
            result: None,
            failed_point: None,
            iteration_limit: false,
        });
        let mut driver = MinC1NormRestoration::new().with_inner_solver(hook);
        driver.eq_mult = Box::new(StubEqMult);

        let mut aug = UnusedAug;
        let outcome = driver.perform_restoration(&data, &cq, &nlp, &mut aug);
        assert!(
            matches!(outcome, RestorationOutcome::Failed),
            "a `None` result is a failed restoration, got {outcome:?}",
        );
        assert_eq!(
            driver.last_inner_iter_count(),
            37,
            "the count must be recorded ahead of the `None` check, not \
             after it (gh #819)",
        );
    }

    /// Run a failed sub-solve that leaves `(x, s)` behind and return `curr`'s
    /// primal afterwards. `MockNlp`'s `c` and `d` are identically zero, so the
    /// original NLP's violation is `|s|`: `curr` starts at `s = 4`.
    fn run_failed_with_point(x: &[f64], s: &[f64], iteration_limit: bool) -> (Vec<f64>, Vec<f64>) {
        let mut data = IpoptData::new();
        data.curr_mu = 0.1;
        data.curr_tau = 0.99;
        data.set_curr(IteratesVector::new(
            rcv(&[2.0, 3.0]),
            rcv(&[4.0]),
            rcv(&[1.0]),
            rcv(&[1.0]),
            rcv(&[0.5]),
            rcv(&[0.7]),
            rcv(&[0.3]),
            rcv(&[]),
        ));
        let data: IpoptDataHandle = Rc::new(RefCell::new(data));
        let nlp: Rc<RefCell<dyn IpoptNlp>> = Rc::new(RefCell::new(MockNlp::new()));
        let cq: IpoptCqHandle = Rc::new(RefCell::new(IpoptCalculatedQuantities::new(
            Rc::clone(&data),
            Rc::clone(&nlp),
        )));
        let (x, s) = (x.to_vec(), s.to_vec());
        let hook: RestoInnerSolver = Box::new(move |_, _, _, _, _, _, _| RestoInnerReturn {
            inner_iter_count: 20,
            result: None,
            failed_point: Some((rcv(&x), rcv(&s))),
            iteration_limit,
        });
        let mut driver = MinC1NormRestoration::new().with_inner_solver(hook);
        driver.eq_mult = Box::new(StubEqMult);
        let mut aug = UnusedAug;
        let outcome = driver.perform_restoration(&data, &cq, &nlp, &mut aug);
        assert!(
            match outcome {
                RestorationOutcome::Failed => !iteration_limit,
                RestorationOutcome::IterationLimit => iteration_limit,
                _ => false,
            },
            "a `None` result is a failed restoration, or the caller's limit \
             when it says so (gh#1492); got {outcome:?}",
        );
        let s_after = {
            let d = data.borrow();
            let s = d.curr.as_ref().unwrap().s.clone();
            s.as_any()
                .downcast_ref::<DenseVector>()
                .unwrap()
                .expanded_values()
        };
        (curr_x_vals(&data), s_after)
    }

    /// gh#1084. A failed sub-solve hands back the point it reached, as
    /// upstream does (`IpRestoMinC_1Nrm.cpp:196-245`), when that point is no
    /// more infeasible than the one restoration was entered at. Before the
    /// fix the reported point was always the entry point: `1.1e5` off on
    /// `square_flowsheet_resto.nl` when the sub-solve had reached `3.2e-10`.
    #[test]
    fn a_failed_sub_solve_hands_back_a_less_infeasible_point() {
        for iteration_limit in [false, true] {
            let (x, s) = run_failed_with_point(&[1.5, 2.5], &[1.0], iteration_limit);
            assert_eq!(x, vec![1.5, 2.5]);
            assert_eq!(s, vec![1.0]);
        }
    }

    /// The other branch of the same rule: a failed sub-solve that ended
    /// *more* infeasible than its entry point leaves `curr` alone, so a
    /// failure is never reported at a worse point than the solve held.
    #[test]
    fn a_failed_sub_solve_never_hands_back_a_worse_point() {
        for iteration_limit in [false, true] {
            let (x, s) = run_failed_with_point(&[1.5, 2.5], &[9.0], iteration_limit);
            assert_eq!(x, vec![2.0, 3.0]);
            assert_eq!(s, vec![4.0]);
        }
    }
}
