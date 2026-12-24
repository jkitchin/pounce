//! Mutable algorithm state — port of `Algorithm/IpIpoptData.{hpp,cpp}`.
//!
//! Holds the iterate trio (`curr` / `trial` / `delta`), the affine
//! step `delta_aff`, current barrier parameter `mu`, fraction-to-the-
//! boundary `tau`, iteration count, tolerances, and the four PD
//! perturbations. No additional-data plug in v1.0 (CG penalty is
//! deferred to Phase 10).
//!
//! Phase 5 ships the full state holder; concrete strategies (line
//! search, mu update, etc.) read/write fields here as their inputs
//! and outputs.

use crate::inf_pr_floor::InfPrFloor;
use crate::init::warm_start::WarmStartDiagnostics;
use crate::iterates_vector::IteratesVector;
use pounce_common::timing::{Deadline, TimingStatistics};
use pounce_common::types::{Index, Number};
use pounce_linalg::SymMatrix;
use std::cell::RefCell;
use std::rc::Rc;

/// Primal-dual perturbation triple (`delta_x`, `delta_s`, `delta_c`,
/// `delta_d`) — port of the four `current_perturbation` fields in
/// `IpIpoptData.hpp`.
#[derive(Debug, Default, Clone, Copy)]
pub struct PdPerturbations {
    pub delta_x: Number,
    pub delta_s: Number,
    pub delta_c: Number,
    pub delta_d: Number,
}

/// KKT-factorization diagnostics captured for the interactive debugger
/// after a search-direction solve. Only populated when a debugger is
/// installed (see `IpoptAlgorithm`); inspected via `DebugCtx::kkt`.
#[derive(Clone, Debug, Default)]
pub struct KktDebug {
    /// The outer iteration this factorization was assembled at. Lets the
    /// debugger label `viz kkt` / `viz L` with the iteration the system
    /// actually came from — at an `iter_start` pause that's the *previous*
    /// iteration (the step that produced the current point), not the
    /// iterate you're standing on.
    pub iter: i32,
    /// Dimension of the augmented system (n + m).
    pub dim: i32,
    /// Negative eigenvalues reported by the factorization (-1 if the
    /// backend doesn't provide inertia).
    pub n_neg: i32,
    /// Whether the backend reports inertia at all.
    pub provides_inertia: bool,
    /// Debug string of the last factorization status.
    pub status: String,
    /// Assembled KKT triplets `(dim, irn, jcn, vals)`, 1-based lower
    /// triangle — for `viz kkt`. Captured when a debugger is attached.
    pub matrix: Option<(i32, Vec<i32>, Vec<i32>, Vec<f64>)>,
    /// `LDLᵀ` factor pattern (+ values) — for `viz L`. Captured only
    /// after the debugger opts in (it's the expensive piece).
    pub l_factor: Option<pounce_linsol::FactorPattern>,
}

/// Mutable state passed down through the algorithm. Owned by
/// `IpoptAlgorithm`; strategies access via `Rc<RefCell<IpoptData>>`.
pub struct IpoptData {
    pub curr: Option<IteratesVector>,
    pub trial: Option<IteratesVector>,
    pub delta: Option<IteratesVector>,
    pub delta_aff: Option<IteratesVector>,
    /// Pure centering step — solution of the primal-dual system with
    /// RHS `(0, 0, 0, 0, μ̄·1, μ̄·1, μ̄·1, μ̄·1)` (where μ̄ = avrg_compl)
    /// per upstream `IpQualityFunctionMuOracle.cpp:227-247`. Used by
    /// the quality-function oracle to assemble σ-step trial points
    /// without re-factorising for each candidate σ.
    pub delta_cen: Option<IteratesVector>,

    /// Hessian of the Lagrangian for the *current* iterate. Set by
    /// `HessianUpdater` (exact or quasi-Newton). Mirrors `IpIpoptData::W_`.
    pub w: Option<Rc<dyn SymMatrix>>,

    pub iter_count: Index,
    pub curr_mu: Number,
    pub curr_tau: Number,
    pub tol: Number,
    /// Lower barrier-parameter floor requested by the convergence check's
    /// relative duality-gap gate (`relative_gap_tol`). `None` (the default)
    /// leaves the μ updates' own floors untouched. When the gate refuses a
    /// certificate because `Σ complementarity` is still too large relative to
    /// the objective, it sets this so μ can be driven below the
    /// `tol/(barrier_tol_factor+1)` and `mu_min` floors — otherwise the
    /// gate could never be met (every product sits at ≈ μ on the central
    /// path, so the gap is ≈ N·μ).
    pub gap_mu_floor: Option<Number>,

    /// The floor the monotone μ update computed on its last call
    /// (`max(mu_target, certificate-safe mu_min, min(tol, compl_inf_tol) /
    /// (barrier_tol_factor + 1))`, possibly lowered by
    /// [`Self::gap_mu_floor`]). `None` until a monotone update has run, and
    /// always `None` under the adaptive strategy, which has no fixed floor.
    /// Read through [`Self::mu_at_floor`]; gates the tail second-order
    /// correction (gh#1211) to the last barrier problem.
    pub monotone_mu_floor: Option<Number>,

    pub perturbations: PdPerturbations,

    /// KKT-factorization diagnostics for the debugger (set after a
    /// search-direction solve when a debugger is installed). The full
    /// matrix triplets and `LDLᵀ` factor are captured here whenever the
    /// debugger is stepping (see `DebugHook::wants_kkt_capture`) and
    /// dropped when it detaches, so `viz kkt` / `viz L` always have the
    /// previous iteration's system to look back at without paying the
    /// O(nnz) assembly during a free run.
    pub kkt_debug: Option<KktDebug>,

    /// Set after a successful trial-acceptance step in the line
    /// search. Cleared on accept.
    pub info_alpha_primal: Number,
    pub info_alpha_dual: Number,

    /// Mirrors `IpIpoptData::info_regu_x_`.
    pub info_regu_x: Number,

    /// Mirrors `IpIpoptData::info_skip_output_`.
    pub info_skip_output: bool,

    /// Mirrors `IpIpoptData::info_string_`. Free-form text the
    /// iteration output appends to its line.
    pub info_string: String,

    /// Mirrors `IpIpoptData::tiny_step_flag_`. Set by the line search
    /// when an alpha→0 trial is detected; the main loop reads it on
    /// the next pass to decide between "tiny step accept" and bail.
    pub tiny_step_flag: bool,

    /// gh#1373: the line search has entered gh#1016's noise-limited mode on
    /// this solve (the objective's evaluation noise exceeds the decrease a
    /// step can deliver). Set by `BacktrackingLineSearch` when its own sticky
    /// flag turns on, never cleared within the solve. Read by the convergence
    /// check: once the objective cannot resolve progress, the gh#533 test
    /// that an acceptable-level streak has *flattened* measures noise, not
    /// progress, and it stands aside.
    pub objective_noise_limited: bool,

    /// gh#1373: consecutive iterations without progress, acceptable ones
    /// included (`StallStop::quiet_iters`), 0 where the stall stop does not
    /// run. Read by
    /// the line search, which warm-starts a sweep inside a stall.
    pub stall_iters: usize,

    /// Emergency restoration request from the μ-update layer. Set by
    /// [`AdaptiveMuUpdate`] when the probing oracle's input iterate
    /// is corrupted (`curr_avrg_compl` ≫ `curr_mu`) so the main loop
    /// invokes restoration instead of letting the oracle snap μ up
    /// many orders of magnitude. Pounce-specific guard; no upstream
    /// counterpart. See pounce#58.
    pub request_resto: bool,

    /// The main loop answered [`Self::request_resto`] with a restoration,
    /// and no μ update has run since. The next one consumes it: if the
    /// guard would still fire there, no step was taken in between and the
    /// restoration did not help, so the guard turns off (gh#1437). Not set
    /// when no restoration phase is configured, where the loop steps on
    /// instead.
    pub mu_guard_resto_done: bool,

    /// How long this solve has sat at a constraint violation it could
    /// not get below (gh#661, gh#664). Fed once per outer iteration from
    /// the `inf_pr` the iteration output already computes.
    ///
    /// Read by restoration's divergence guard, which needs to know
    /// whether the solve had *demonstrated* a floor before its
    /// restoration sub-solve blew up — the premise the reconstructed
    /// locally-infeasible gates assert and never tested. The evidence
    /// lives here rather than in restoration because the trajectory that
    /// carries it is the outer one: the sub-solves themselves run a
    /// handful of iterations. Pounce-specific; no upstream counterpart.
    pub inf_pr_floor: InfPrFloor,

    /// What the warm-start initializer accepted, reconstructed, or
    /// discarded from the supplied iterate, and the residuals it based
    /// those calls on (gh#606). `None` on the cold path, which has no
    /// supplied iterate to report on. Read back after a solve through
    /// [`crate::application::IpoptApplication::warm_start_diagnostics`].
    pub warm_start_diagnostics: Option<WarmStartDiagnostics>,

    /// `curr` was installed by the post-convergence crossover phase
    /// (gh#612) rather than produced by the interior iteration.
    ///
    /// The distinction is not bookkeeping: a crossed-over point sits
    /// *on* the bounds the user declared, which is `bound_relax_factor`
    /// **inside** the widened box the barrier quantities are measured
    /// against, so every slack at an active bound reads exactly `δ`
    /// where an interior iterate would have carried `μ/z` (gh#646,
    /// gh#654). Anything that reads `curr` through the barrier — the
    /// residual report, the sensitivity path's `Σ = z/s` — has to know
    /// which of the two frames the iterate belongs to before it can
    /// pick the bounds to measure against. Nothing inside the
    /// algorithm reads this: the flag is set after `optimize()` has
    /// returned and no further step is taken.
    pub curr_from_crossover: bool,

    /// Identifies this attempt's firing of the post-optimal
    /// `IpoptApplication::set_on_converged` hook: `Some(id)` while the hook
    /// runs, `None` before it. Ids are unique over the application's life.
    ///
    /// A hook fires once per converged *attempt*, and a solve can spend
    /// several (the `mu_strategy_fallback` re-solve, the gh#884 retry, the
    /// gh#983 scale audit). When a later attempt loses, the reported answer is
    /// replayed from an earlier one, so "the last firing" is not necessarily
    /// the answer. A consumer that keeps state from the hook records this id
    /// beside it and, after the solve, keeps the firing
    /// `IpoptApplication::reported_on_converged_id` names.
    pub on_converged_id: Option<u64>,

    /// Line-search reset request from the μ-update layer (pounce#510).
    /// Upstream's μ updates hold a `linesearch_` handle and call
    /// `linesearch_->Reset()` themselves at fixed points
    /// (`IpAdaptiveMuUpdate.cpp:339, 386, 431`,
    /// `IpMonotoneMuUpdate.cpp:165`); pounce's [`MuUpdate`] trait has no
    /// such handle, so the updates raise this flag instead and the main
    /// loop performs the reset immediately after
    /// `update_barrier_parameter` returns. Consuming the flag clears it.
    ///
    /// [`MuUpdate`]: crate::mu::MuUpdate
    pub request_ls_reset: bool,

    /// Tiny-step termination request from the μ-update layer (pounce#512).
    /// Upstream signals "problem solved to best possible numerical
    /// accuracy" by throwing `TINY_STEP_DETECTED` from inside
    /// `UpdateBarrierParameter`; a Rust port returns a μ instead, so the
    /// two throw sites in `IpAdaptiveMuUpdate.cpp` (`:330-333` fixed
    /// mode, `:377-380` on the free→fixed switch) raise this flag and
    /// the main loop turns it into `SolverReturn::StopAtTinyStep`.
    ///
    /// The flag exists because the throw's exact branch matters:
    /// "a tiny step was flagged and μ came back unchanged" is also true
    /// on adaptive paths where upstream does *not* throw (the no-bounds
    /// short-circuit, and a free-mode oracle that happens to re-pick the
    /// current μ), so it cannot be reconstructed from the μ values alone.
    /// [`MonotoneMuUpdate`](crate::mu::monotone::MonotoneMuUpdate) has a
    /// single throw site covering its whole update and is served by the
    /// main loop's `terminates_on_tiny_step()` μ-comparison instead.
    pub request_tiny_step_stop: bool,

    /// One-char marker the iteration output puts in front of
    /// `alpha_primal` (e.g. `'f'` for filter, `'r'` for restoration,
    /// `'h'` for the very first iterate). Mirrors
    /// `IpIpoptData::info_alpha_primal_char_`.
    pub info_alpha_primal_char: char,

    /// Number of trial points evaluated in the most recent line
    /// search. Mirrors `IpIpoptData::info_ls_count_`.
    pub info_ls_count: Index,

    /// The wall-clock at the last `OrigIterationOutput::WriteOutput`
    /// pass. Phase 7 uses this to decide whether to re-print the
    /// header. Mirrors `IpIpoptData::info_last_output_`.
    pub info_last_output: Number,

    /// Iterations since the iteration header was last printed. Phase
    /// 7 reprints every `print_frequency_iter` lines. Mirrors
    /// `IpIpoptData::info_iters_since_header_`.
    pub info_iters_since_header: Index,

    /// Shared per-subsystem timing accumulator. Mirrors upstream's
    /// `IpoptData::TimingStats_`. `IpoptApplication` constructs a single
    /// instance per solve and shares it (via `Rc`) with the algorithm,
    /// NLP, and KKT solver so each can record its own contribution.
    /// Defaults to a fresh empty instance for the structural unit tests
    /// that don't go through `IpoptApplication`.
    pub timing: Rc<TimingStatistics>,

    /// Shared wall/CPU-time deadline for the whole solve (pounce#242).
    /// `IpoptApplication` installs one at solve start from the
    /// `max_wall_time` / `max_cpu_time` options, and the restoration inner
    /// IPM copies the *same* deadline onto its own `IpoptData` so the
    /// nested solve is bounded by the caller's global budget rather than
    /// running unbounded (its fresh `timing.overall_alg` is never
    /// started). When present it is the authoritative time gate — checked
    /// at the granularity of the expensive inner steps (KKT factorization,
    /// each line-search trial), not only between outer iterations. `None`
    /// for direct-driver / unit-test paths, which fall back to the
    /// `overall_alg` timer in [`crate::conv_check`].
    pub deadline: Option<Deadline>,
}

impl Default for IpoptData {
    fn default() -> Self {
        Self::new()
    }
}

impl IpoptData {
    pub fn new() -> Self {
        Self {
            curr: None,
            trial: None,
            delta: None,
            delta_aff: None,
            delta_cen: None,
            w: None,
            iter_count: 0,
            curr_mu: 0.1,
            curr_tau: 0.99,
            tol: 1e-8,
            gap_mu_floor: None,
            monotone_mu_floor: None,
            perturbations: PdPerturbations::default(),
            kkt_debug: None,
            info_alpha_primal: 0.0,
            info_alpha_dual: 0.0,
            info_regu_x: 0.0,
            info_skip_output: false,
            info_string: String::new(),
            tiny_step_flag: false,
            objective_noise_limited: false,
            stall_iters: 0,
            request_resto: false,
            mu_guard_resto_done: false,
            inf_pr_floor: InfPrFloor::default(),
            warm_start_diagnostics: None,
            curr_from_crossover: false,
            on_converged_id: None,
            request_ls_reset: false,
            request_tiny_step_stop: false,
            info_alpha_primal_char: ' ',
            info_ls_count: 0,
            info_last_output: -1.0,
            info_iters_since_header: 0,
            timing: Rc::new(TimingStatistics::new()),
            deadline: None,
        }
    }

    /// True iff the monotone μ update has reached the floor it computes,
    /// i.e. the solve is in its last barrier problem. Compares the live
    /// `curr_mu` against the recorded floor rather than caching a flag, so
    /// a writer of `curr_mu` other than the monotone update cannot leave a
    /// stale "at floor" behind. Always false under the adaptive strategy.
    pub fn mu_at_floor(&self) -> bool {
        self.monotone_mu_floor
            .is_some_and(|floor| floor.is_finite() && self.curr_mu <= floor)
    }

    /// Append text to `info_string`. Mirrors `IpIpoptData::Append_info_string`.
    pub fn append_info_string(&mut self, s: &str) {
        self.info_string.push_str(s);
    }

    /// Reset per-iteration info fields. Mirrors the top of
    /// `IpoptAlgorithm::Optimize`'s loop body.
    pub fn reset_info(&mut self) {
        self.info_string.clear();
        self.info_skip_output = false;
        self.info_alpha_primal_char = ' ';
        self.info_ls_count = 0;
        self.info_regu_x = 0.0;
    }

    /// Replace `curr` with the previously-set `trial`. Mirrors
    /// `IpIpoptData::AcceptTrialPoint`, which `DBG_ASSERT`s a trial is
    /// staged before promoting it (upstream always runs a line search that
    /// stages one). pounce additionally supports a bookkeeping-only
    /// `iterate()` path (no NLP + no search_dir, per the module docs) that
    /// runs the per-iteration bookkeeping without computing a step, so
    /// `trial` may be unset here. Promoting `None` would null out `curr`
    /// and make the next iteration's CQ accessor (`IpoptCq::curr_iv`) hit
    /// `unreachable!`; preserve `curr` when nothing is staged.
    pub fn accept_trial_point(&mut self) {
        if let Some(trial) = self.trial.take() {
            self.curr = Some(trial);
        }
        // Upstream `IpoptData::AcceptTrialPoint` frees the affine-scaling
        // step with the trial point: it was computed at the iterate just
        // left, and the Mehrotra corrector (`pd_search_dir_calc.rs`) reads it
        // whenever it is present. pounce only ever set it, so any iteration
        // whose oracle did not recompute it -- the probing guard's recentre
        // (gh#986 review item 8), a fixed-mu iteration of the adaptive
        // strategy, an oracle that fell back to LOQO -- fed the PREVIOUS
        // iterate's predictor into the corrector.
        self.delta_aff = None;
    }

    /// Set the trial iterate from a primal step `delta_x`/`delta_s`
    /// scaled by `alpha_p` and a dual step scaled by `alpha_d`.
    /// Phase 5 ships only the structural plumbing; the actual
    /// arithmetic is implemented once the line search lands in
    /// Phase 7.
    pub fn set_trial(&mut self, trial: IteratesVector) {
        self.trial = Some(trial);
    }

    pub fn set_curr(&mut self, curr: IteratesVector) {
        self.curr = Some(curr);
    }

    pub fn set_delta(&mut self, d: IteratesVector) {
        self.delta = Some(d);
    }

    pub fn set_delta_aff(&mut self, d: IteratesVector) {
        self.delta_aff = Some(d);
    }

    pub fn set_delta_cen(&mut self, d: IteratesVector) {
        self.delta_cen = Some(d);
    }
}

/// Convenience handle. Mirrors how upstream passes the data object
/// around as `SmartPtr<IpoptData>`.
pub type IpoptDataHandle = Rc<RefCell<IpoptData>>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iterates_vector::IteratesVector;
    use pounce_linalg::Vector;
    use pounce_linalg::dense_vector::DenseVectorSpace;
    use std::rc::Rc as StdRc;

    fn zero_iv() -> IteratesVector {
        let z = |n| StdRc::new(DenseVectorSpace::new(n).make_new_dense()) as StdRc<dyn Vector>;
        IteratesVector::new(z(2), z(1), z(1), z(1), z(2), z(2), z(1), z(1))
    }

    #[test]
    fn accept_trial_point_drops_the_affine_step() {
        // gh#986 review item 8: the predictor belongs to the iterate it was
        // computed at; a corrector at the next iterate must not read it.
        let mut d = IpoptData::new();
        d.set_delta_aff(zero_iv());
        d.set_trial(zero_iv());
        d.accept_trial_point();
        assert!(d.delta_aff.is_none());
    }

    #[test]
    fn accept_trial_point_promotes_trial_to_curr() {
        let mut d = IpoptData::new();
        d.set_trial(zero_iv());
        assert!(d.curr.is_none());
        d.accept_trial_point();
        assert!(d.curr.is_some());
        assert!(d.trial.is_none());
    }

    // Regression for M2 (dev-notes/code-review-2026-06.md): in the
    // bookkeeping-only `iterate()` path (no NLP + no search_dir), step 5
    // is skipped so no trial is staged, yet `accept_trial_point()` is still
    // called. The old `curr = trial.take()` then nulled out `curr`, and the
    // next iteration's CQ accessor (`ipopt_cq.rs` `curr_iv`) hit
    // `unreachable!`. With no trial staged, `curr` must be preserved.
    #[test]
    fn accept_trial_point_preserves_curr_when_no_trial_staged() {
        let mut d = IpoptData::new();
        d.set_curr(zero_iv());
        assert!(d.curr.is_some());
        assert!(d.trial.is_none());
        d.accept_trial_point();
        // Must NOT destroy the current iterate when nothing is staged.
        assert!(
            d.curr.is_some(),
            "accept_trial_point() nulled curr with no trial staged"
        );
        assert!(d.trial.is_none());
    }
}
