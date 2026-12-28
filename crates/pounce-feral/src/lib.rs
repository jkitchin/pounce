//! FERAL backend — pure-Rust sparse symmetric LDL^T factor.
//!
//! Implements [`SparseSymLinearSolverInterface`] over [`feral::Solver`].
//! The lifecycle mirrors `pounce_hsl::Ma57SolverInterface`:
//!
//! * `matrix_format()` returns [`EMatrixFormat::TripletFormat`] (1-based,
//!   lower-triangle COO) so the IPM `TSymLinearSolver` wrapper requires
//!   no changes versus the MA57 path.
//! * `initialize_structure` caches the 0-based row/col arrays needed by
//!   FERAL's [`CscMatrix::from_triplets`] and allocates the values
//!   buffer.
//! * `multi_solve` refreshes the `CscMatrix` from the cached pattern +
//!   caller-filled values and dispatches to [`feral::Solver::factor`] /
//!   [`feral::Solver::solve_many`]. The CSC is built once per pattern; later
//!   factorizations scatter the new values through a cached triplet → slot
//!   permutation instead of re-running `from_triplets` (gh#562). FERAL's
//!   pattern-fingerprint cache likewise reuses the symbolic factorization
//!   across iterates with identical structure (the IPM common case).
//! * `increase_quality` delegates to [`feral::Solver::increase_quality`]
//!   and uses MA57's `pivtol_changed` / `CallAgain` protocol so the
//!   upper-layer reload-and-retry semantics line up.

use std::sync::{Arc, Mutex};

pub mod schur;
pub use schur::FeralSchurSolver;

use feral::symbolic::SupernodeParams;
use feral::{
    CscMatrix, FactorStats, FactorStatus, FeralError, NumericParams, RefineOptions, Solver,
};

/// Re-export so option-aware callers can construct a
/// [`FeralConfig`] without taking a direct dependency on `feral`.
pub use feral::EarlyAssembly;
pub use feral::scaling::ScalingStrategy;
pub use feral::symbolic::OrderingMethod;
pub use feral::symbolic::OrderingPreprocess;

pub mod block;
pub use block::FeralBlockSolver;
pub mod dependent_rows;
pub mod preanalysis;
pub use dependent_rows::{
    DEFAULT_PROBE_MAX_WORK, DependentRowsBudget, ProbeBailout, RankProbeDeadline,
    default_max_active_bytes, last_probe_bailout, rank_probe_deadline,
};
use pounce_common::types::{Index, Number};
use pounce_linsol::summary::{FactorRecord, LinearSolverSummary};
use pounce_linsol::{
    EMatrixFormat, ESymSolverStatus, FactorPattern, SparseSymLinearSolverInterface,
};
pub use preanalysis::{
    BudgetRefusal, FactorDeadline, SymbolicReport, budget_refusal, clear_budget_refusal,
    factor_deadline, factor_deadline_passed,
};

/// Largest `nrhs` at which feral's blocked back-substitution is still
/// **bit-identical** to looping one column at a time — the ceiling
/// [`FeralSolverInterface::multi_solve_matches_single_solve`] reports.
///
/// feral routes a multi-RHS solve two ways (feral#57): below its
/// private `BLAS3_NRHS_THRESHOLD` each column runs the same rank-1
/// cascade a single-RHS solve would, in the same order, so no sum is
/// reassociated; at or above it a register-blocked TRSM/GEMM panel
/// kernel runs, which reassociates and is therefore only
/// tolerance-equal. That threshold is `32` in feral 0.17.0 and is not
/// exported, so this is our own conservative floor under it rather than
/// a mirror of it.
///
/// `multi_solve_bitwise_matches_single_solve_at_the_documented_ceiling`
/// is the guard: it exercises a real factor at exactly this width and
/// fails if feral ever lowers its threshold to or below it. Without
/// that test this constant is an assumption about another crate's
/// private internals, which is the shape of defect
/// `dev-notes/trajectory-regressions-and-the-fixture-sweep.md`
/// is about.
const FERAL_BITWISE_MULTI_SOLVE_MAX_NRHS: usize = 16;

/// FERAL solver implementing the IPM-side sparse symmetric backend
/// contract.
pub struct FeralSolverInterface {
    solver: Solver,

    initialized: bool,
    pivtol_changed: bool,
    refactorize: bool,
    refine: bool,
    /// See [`FeralConfig::increase_quality`].
    increase_quality: bool,
    /// See [`FeralConfig::refine_max_steps`].
    refine_max_steps: usize,
    /// See [`FeralConfig::refine_target`]. `0.0` disables the pre-check.
    refine_target: f64,

    /// Destination buffer for the in-place solve entry points, grown once
    /// and reused. feral's allocating entry points return an owned `Vec`
    /// per call — `dim * nrhs` doubles, ~946 KB per back-solve on the
    /// 118 276-dimension KKT of gh#698 — and the `_into` forms
    /// (feral#178) exist to take that back. Held here rather than
    /// allocated per call because `solve` is the hot path: an IPM does two
    /// of these per iteration for hundreds of iterations.
    ///
    /// It is a separate buffer rather than `rhs_vals` itself because
    /// feral makes aliasing `rhs` with `x_out` unrepresentable in safe
    /// Rust; the copy back into the caller's slice stays, the allocation
    /// does not.
    x_scratch: Vec<Number>,

    /// Residual buffer for the [`FeralConfig::refine_target`] pre-check,
    /// grown once and reused on the same terms as `x_scratch`. Unused
    /// (and never grown) when the target is disabled.
    resid_scratch: Vec<Number>,

    dim: Index,
    nonzeros: Index,

    /// 0-based row indices, fixed by `initialize_structure`. Released in
    /// release builds once `slot` is recorded (gh#1243).
    rows_0: Vec<usize>,
    /// 0-based column indices, fixed by `initialize_structure`.
    cols_0: Vec<usize>,
    /// Staging array behind `values_array_mut`, in the same order as
    /// `(rows_0, cols_0)`. Allocated on the first call to it, and released
    /// by `set_values`, which writes into `matrix` directly: the interior
    /// point uses only the latter and never holds this array (gh#1441).
    values: Vec<Number>,
    /// Whether `values`, rather than `matrix`, holds the caller's current
    /// nonzeros. Set by `values_array_mut`, cleared by `set_values`.
    values_staged: bool,
    /// `set_values` was given a triplet set `from_triplets` rejects. The
    /// next `factor` reports it, since `set_values` returns no status.
    triplets_rejected: bool,

    /// Last factored matrix, retained so `backsolve` can run iterative
    /// refinement against it (feral's `solve_*_refined` requires `A`), and
    /// re-used as the destination of the values refill (see [`Self::slot`]).
    matrix: Option<CscMatrix>,

    /// Triplet → CSC slot permutation: `slot[k]` is the index into
    /// `matrix.values` that triplet `k` of `(rows_0, cols_0)` lands in.
    ///
    /// The sparsity pattern is fixed by `initialize_structure` and only the
    /// values change between IPM iterations, so the bucket-count / place /
    /// sort / sum-duplicates pass inside `CscMatrix::from_triplets`
    /// reproduces the same `col_ptr` and `row_idx` on every factorization —
    /// at the cost of one `Vec<(usize, f64)>` allocation and one sort *per
    /// column* (gh#562: 2.7 ms per factor on clnlbeam, 16.5 ms on dtoc2).
    /// Recorded on the first `factor()` after an `initialize_structure` and
    /// replayed as an allocation-free O(nnz) scatter thereafter; `None`
    /// until then, and reset to `None` by `initialize_structure` — the only
    /// place the pattern can change.
    ///
    /// `u32` is wide enough: the triplet count is an [`Index`] (`i32`), and
    /// the matrix stores at most one entry per triplet.
    slot: Option<Vec<u32>>,

    negevals: Index,

    /// gh#981: the most recent `Singular` report came from a zero pivot
    /// the factorization found (`inertia.zero > 0`, or feral's own
    /// `FactorStatus::Singular`), not from an inertia count the
    /// gh#540 trust floor declined to read. See
    /// [`SparseSymLinearSolverInterface::singularity_certified`].
    last_singular_certified: bool,

    /// gh#1460: the last factorization matched the requested number of
    /// negative eigenvalues, but by the gh#540 trust test the count is
    /// noise. See
    /// [`SparseSymLinearSolverInterface::inertia_match_is_noise`].
    last_match_is_noise: bool,

    /// gh#1076: refactor under a fresh MC64 scaling when a zero pivot was
    /// read under a reused one. On by default; the active-set QP turns it
    /// off. See
    /// [`SparseSymLinearSolverInterface::set_reused_scaling_zero_pivot_recheck`].
    reused_scaling_zero_pivot_recheck: bool,

    /// Fill-reducing ordering configured at construction; surfaced on
    /// the `linear_solve` tracing span after each factorization
    /// (pounce#71).
    ordering: OrderingMethod,

    /// Absolute near-singularity floor; see
    /// [`FeralConfig::singular_pivot_floor`].
    singular_pivot_floor: f64,

    /// Floor under which a mismatching inertia count is treated as
    /// noise; `None` selects the dimension-aware default. See
    /// [`FeralConfig::inertia_pivot_floor`] and
    /// [`inertia_trust_floor`].
    inertia_pivot_floor: Option<f64>,

    /// Running aggregate updated after every successful `factor()`.
    /// Exposed via [`Self::summary`] and (mirrored to) the optional
    /// `sink` so an out-of-band consumer can read it post-solve
    /// without plumbing through the algorithm's wrapper layers.
    summary: LinearSolverSummary,

    /// Optional shared sink updated alongside `summary`. Decouples
    /// the algorithm-internal solver lifecycle from CLI / report
    /// consumers — pounce-cli installs an `Arc<Mutex<...>>` via
    /// [`Self::with_summary_sink`] and reads it after
    /// `optimize_tnlp` returns.
    sink: Option<Arc<Mutex<LinearSolverSummary>>>,

    /// gh#1249: the symbolic pre-analysis ([`crate::preanalysis`]). `None`
    /// unless [`FeralConfig::report_symbolic`] asks for it.
    preanalysis: Option<Preanalysis>,

    /// [`FeralConfig::max_factor_bytes`], also handed to the solver
    /// (`Solver::with_max_factor_bytes`). Kept to know whether a latched
    /// [`budget_refusal`] governs this backend.
    max_factor_bytes: Option<u64>,

    /// What the solver analyses with, for `predict_factor_flops`.
    snode_params: SupernodeParams,

    /// The parts of a factor record that change only with the symbolic
    /// analysis, from the last factorization that called
    /// `last_factor_stats` (gh#965). See [`Self::record_factor`].
    analysis_record: Option<AnalysisRecord>,

    /// How many factorizations [`Self::record_factor`] recorded by
    /// [`reused_analysis_record`], so a test can tell the fast path was
    /// taken and not just that its conditions held.
    #[cfg(test)]
    fast_records: usize,
}

/// What identifies the symbolic analysis a FERAL solver holds: its analysis
/// count, and the address and length of its supernode list. The count alone
/// misses an analysis adopted from an ordering race or a re-analysis, which
/// replace the held one without counting.
type AnalysisKey = (usize, usize, usize);

fn analysis_key(solver: &Solver) -> Option<AnalysisKey> {
    let sym = solver.symbolic()?;
    Some((
        solver.symbolic_call_count(),
        sym.supernodes.as_ptr() as usize,
        sym.supernodes.len(),
    ))
}

/// The fields of a [`FactorRecord`] that depend only on the symbolic
/// analysis and the matrix pattern (gh#965), so a factorization that reuses
/// both can be recorded without `Solver::last_factor_stats`. That call scans
/// every entry of `L` for `max_abs_l`, which no record reads, and rebuilds
/// the work estimate from the elimination tree: about 5% of a serial solve
/// on a 900 k-row OPF model, 2% on `case10000_goc`.
#[derive(Debug, Clone)]
struct AnalysisRecord {
    key: AnalysisKey,
    nnz_a: usize,
    factor_flops: Option<f64>,
    peak_bytes: Option<usize>,
    n_supernodes: Option<usize>,
    max_front_rows: Option<usize>,
    ordering: Option<String>,
    ordering_preprocess: Option<String>,
}

impl AnalysisRecord {
    fn new(key: AnalysisKey, record: &FactorRecord) -> Self {
        Self {
            key,
            nnz_a: record.nnz_a,
            factor_flops: record.factor_flops,
            peak_bytes: record.peak_bytes,
            n_supernodes: record.n_supernodes,
            max_front_rows: record.max_front_rows,
            ordering: record.ordering.clone(),
            ordering_preprocess: record.ordering_preprocess.clone(),
        }
    }
}

/// [`factor_record`] for a factorization that reused the analysis `analysis`
/// was taken from, field for field what `last_factor_stats` would give: the
/// pattern was reused, `nnz_a` and the analysis-level fields are unchanged,
/// and the rest is read from the factor by the same accessors
/// `last_factor_stats` uses, without its scan of `L`.
fn reused_analysis_record(
    solver: &Solver,
    analysis: &AnalysisRecord,
    min_pivot: Option<f64>,
    factor_secs: f64,
) -> Option<FactorRecord> {
    let factors = solver.factors()?;
    let inertia = solver.inertia()?;
    let nnz_l = factors.factor_nnz();
    let pivots = pivot_counts(solver);
    Some(FactorRecord {
        pattern_reused: true,
        fill_ratio: if analysis.nnz_a == 0 {
            0.0
        } else {
            nnz_l as f64 / analysis.nnz_a as f64
        },
        min_abs_pivot: min_pivot.unwrap_or(0.0),
        max_abs_pivot: factors.max_pivot_magnitude().unwrap_or(0.0),
        inertia: (inertia.positive, inertia.negative, inertia.zero),
        nnz_a: analysis.nnz_a,
        nnz_l,
        factor_secs,
        factor_flops: analysis.factor_flops,
        peak_bytes: analysis.peak_bytes,
        n_supernodes: analysis.n_supernodes,
        max_front_rows: analysis.max_front_rows,
        delayed_cols: pivots.map(|p| p.0),
        two_by_two: pivots.map(|p| p.1),
        n_tiny: Some(factors.n_tiny()),
        ordering: analysis.ordering.clone(),
        ordering_preprocess: analysis.ordering_preprocess.clone(),
    })
}

/// Configuration and per-pattern state of the gh#1249 pre-analysis.
struct Preanalysis {
    params: SupernodeParams,
    state: PreanalysisState,
    last: Option<SymbolicReport>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PreanalysisState {
    /// The current pattern has not been analysed yet.
    Pending,
    /// Analysed; the factorization goes ahead.
    Done,
}

/// Construction-time configuration for [`FeralSolverInterface`].
///
/// Mirrors the pounce-extension options registered in
/// `pounce-algorithm`'s `upstream_options::register_all_options`
/// (`feral_cascade_break`, `feral_fma`, `feral_refine`,
/// `feral_singular_pivot_floor`). The IPM
/// caller reads those off its `OptionsList`, builds a `FeralConfig`,
/// and passes it to [`FeralSolverInterface::with_config`]. For
/// non-option callers (tests, standalone use, the env-only legacy
/// path), [`FeralSolverInterface::new`] keeps reading the
/// `POUNCE_FERAL_*` env vars to preserve the historic defaults.
/// Effective inertia-trust floor for a factorization of order `dim`.
///
/// `configured` is [`FeralConfig::inertia_pivot_floor`]: `Some(v)` pins
/// an absolute floor (`Some(0.0)` disables the trigger), `None` selects
/// the dimension-aware default.
///
/// That default is `n · eps`, the backward-error bound on the smallest
/// pivot of an equilibrated matrix of order `n`: below it a pivot's
/// sign is a rounding artefact, above it the sign is a measurement.
/// Before pounce gh#592 this was the fixed `1e-12` that sits mid-range
/// over `n = 10 … 10^6`, but a constant cannot be right at both ends of
/// six orders of magnitude in `n`, and at the small-to-middling
/// dimensions an IPM actually factors (`n` in the hundreds, `n · eps`
/// ≈ 5e-14) `1e-12` is more than an order of magnitude too generous.
/// It then convicts pivots whose sign is perfectly good, spends `δ_c`
/// on a constraint Jacobian that has full rank, and — because `δ_c`
/// persists once switched on — makes the inertia *harder* to hit for
/// the rest of the solve. See `dev-notes/issue-592-restart-non-idempotence.md`.
pub fn inertia_trust_floor(configured: Option<f64>, dim: usize) -> f64 {
    match configured {
        Some(v) => v,
        None => dim as f64 * f64::EPSILON,
    }
}

/// Whether an inertia mismatch on a factor whose smallest pivot sits
/// under [`inertia_trust_floor`] should be read as noise (reported
/// `Singular`, so the IPM reaches for `δ_c`) rather than as a count
/// (reported `WrongInertia`, so it reaches for `δ_x`).
///
/// A sub-floor pivot alone used to settle it (gh#540), and that is
/// what made two algebraically equivalent models take different
/// perturbations (pounce gh#1003: `column25_integral` vs
/// `column25_derivative`, same KKT up to rounding, one rerouted to
/// `δ_c` at iteration 37 and diverged). The rule now needs evidence
/// that the count, and not just the smallest pivot, is unreliable.
/// Any one of these suffices:
///
/// * **Too few negatives** (`got < expected`). `δ_c` adds `-δ_c I` to
///   the (2,2) block, which can only *raise* the negative count, so it
///   is the right remedy for a deficit whether or not the count is
///   noise. `pooling_rt2stp` (gh#592) is this case.
/// * **feral flagged the factor**: a pivot was floored (`n_tiny`) or
///   accepted after failing the threshold test
///   (`n_threshold_fail_accepts`). Either one means the sign of some
///   pivot is not a measurement.
/// * **The sub-floor pivots are an isolated cluster**: none of the
///   pivots lies in `[floor, 100·floor)`, so the small ones are
///   separated from the rest of the spectrum by two orders. That is
///   numerical rank deficiency — eigenb2 (gh#540) carries 36 of them
///   and nothing above — and its signs are rounding.
///
/// What is left is an *excess* count (`got > expected`) on a clean
/// factor whose small pivots grade continuously into the healthy
/// spectrum. `δ_c` cannot remove a surplus negative, so rerouting it
/// spends a persistent perturbation on a Jacobian that does not need
/// it; `δ_x` is the remedy that can. On column25 that population was
/// one surplus negative over 1–7 sub-floor pivots with 32–141 under
/// `100·floor`. Measured: eigena2, eigenb2 and `pooling_rt2stp` take
/// the same iterations on both Hessian legs as before, and the two
/// column25 forms both solve in 95.
pub fn sub_floor_count_is_noise(
    got: Index,
    expected: Index,
    feral_flagged: bool,
    below: usize,
    below_100x: usize,
) -> bool {
    got < expected || feral_flagged || below == below_100x
}

/// Number of pivot eigenvalues of the last factor with magnitude under
/// `floor` and under `100 · floor`, counting each eigenvalue of a 2×2
/// block separately. Magnitudes are computed exactly as feral's
/// `min_pivot_magnitude` computes them, so `below > 0` whenever that
/// minimum is under `floor`. Only called when it is.
fn sub_floor_pivot_counts(solver: &Solver, floor: f64) -> (usize, usize) {
    let Some(factors) = solver.factors() else {
        return (0, 0);
    };
    let (mut below, mut below_100x) = (0, 0);
    let mut tally = |m: f64| {
        below += usize::from(m < floor);
        below_100x += usize::from(m < 100.0 * floor);
    };
    for nf in &factors.node_factors {
        let ff = &nf.frontal_factors;
        let mut k = 0;
        while k < ff.nelim {
            if k + 1 < ff.nelim && ff.d_subdiag[k] != 0.0 {
                let (a, b, c) = (ff.d_diag[k], ff.d_subdiag[k], ff.d_diag[k + 1]);
                let trace = a + c;
                let det = a * c - b * b;
                let larger = (trace.abs() + (trace * trace - 4.0 * det).max(0.0).sqrt()) * 0.5;
                tally(larger);
                tally(if larger > 0.0 {
                    det.abs() / larger
                } else {
                    0.0
                });
                k += 2;
            } else {
                tally(ff.d_diag[k].abs());
                k += 1;
            }
        }
    }
    (below, below_100x)
}

#[derive(Debug, Clone)]
pub struct FeralConfig {
    /// Tri-state. `None` (the pounce default) inherits whatever FERAL's
    /// `NumericParams::default()` ships with — as of FERAL Phase B
    /// (issue #55, commit 7554a78) that is CB armed with
    /// `ratio = 0.5, eps = 1e-10` and a symbolic-time delay budget.
    /// `Some(true)` explicitly arms with the same constants (matches
    /// the FERAL default; useful when a caller wants the intent
    /// recorded). `Some(false)` explicitly disarms by setting both
    /// `cascade_break_ratio` and `cascade_break_eps` to `None`; this
    /// is what enables FERAL's `DelayBudgetExceeded` path for non-root
    /// cascade victims and should only be used to reproduce the
    /// pre-Phase-B behaviour.
    pub cascade_break: Option<bool>,
    pub fma: bool,
    /// Whether every back-solve runs feral's own iterative refinement
    /// (`solve_refined` / `solve_many_refined` rather than `solve` /
    /// `solve_many`). Defaults to `true`, which is right for callers
    /// driving feral directly: nothing else is correcting the residual.
    ///
    /// Under pounce's IPM it is a **nested** loop, and that is worth
    /// knowing before tuning it. `PdFullSpaceSolver` runs Ipopt's own
    /// refinement (`min/max_refinement_steps`, `residual_ratio_max`) over
    /// the augmented system, and feral's inner loop runs up to
    /// [`Self::refine_max_steps`] correction steps plus the initial solve
    /// inside *each* of those — at feral's own default of 10 that is up
    /// to 10x11 substitution passes for one aug-system solve, each
    /// preceded by a matvec against the original matrix. The outer loop
    /// is the one that measures the residual ratio and decides; the
    /// inner one drives a residual nobody consults to a tolerance nobody
    /// set. `Ma57SolverInterface` and `TSymLinearSolver` have no
    /// in-backend refinement, so this is feral-only.
    ///
    /// Measured on a 118 276-dimension KKT (gh#698): `feral_refine = no`
    /// cut back-solve time 60% and wall time 20% and still converged.
    ///
    /// **This default is `true`, and the NLP solver's is `false` on the
    /// limited-memory path only (gh#710, reported as gh#698 observation
    /// 5; scoped by gh#909). The split is deliberate.** An earlier
    /// revision of this paragraph said the NLP solver's default was
    /// `false` full stop, which was true of the intent and never of the
    /// binary: `feral_config_from_options` clears the flag only under
    /// `hessian_approximation=limited-memory`, so the exact-Hessian path
    /// — the default path — has always run with the loop **on**. That is
    /// now what the registry reports, and it is a deliberate choice
    /// rather than an accident: turning it off on the exact path is a
    /// two-sided trade (favourable across the CLI fixture corpus and
    /// AC-OPF, and worth 400 -> 630 iterations on `NARX_CFy`), measured
    /// in `feral_config_from_options`. Turning the loop off is
    /// only safe for a caller that does two things Ipopt's architecture
    /// assumes of one: refine the *unreduced* system itself, and ask the
    /// backend for a better factorization when that stalls. Refinement
    /// is needed at all because feral's
    /// `ZeroPivotAction::ForceAccept` can leave real residual against
    /// the system it factorized — something Ipopt assumes a backend does
    /// not do — and with nothing to catch it, gh#590's data-scale-1e11
    /// LP exits `RestorationFailed`. Ipopt's own answer to a
    /// factorization that cannot deliver is not backend refinement; it
    /// is `IncreaseQuality` (`IpPDFullSpaceSolver.cpp:296`), which
    /// [`FeralSolverInterface::increase_quality`] now implements. So
    /// `pounce_algorithm::application::feral_config_from_options` turns
    /// this off for the IPM's **limited-memory** path — `PdFullSpaceSolver`
    /// does both halves — and on the 126 028-dimension `laptime` KKT
    /// under limited-memory the pair is 68.9 s -> 18.8 s, against MA57's
    /// 10.7 s. That measurement is a limited-memory one throughout, which
    /// is why the carve-out it justifies is scoped to that path.
    ///
    /// It stays `true` here because every other caller of
    /// [`FeralSolverInterface::new`] — `pounce-convex`'s HSDE / SOS /
    /// active-set solvers, `pounce-rs`, `pounce-py`'s QP and SOS
    /// entry points — has the first half (`hsde::IR_MAX_PASSES`) but
    /// not the second: none of them calls `increase_quality`. Flipping
    /// the library default instead of the IPM's took backend
    /// refinement away from them with nothing in its place, and the
    /// Motzkin SOS relaxation at its minimal order went from `Optimal`
    /// to `IterationLimit` — a rank-deficient, non-strictly-feasible
    /// SDP is exactly the case that needs it. Wire `increase_quality`
    /// into a caller before turning this off for it.
    ///
    /// The grounds it used to stand on were already gone before that.
    /// That was pinene_3200, said to stall in the IPM tail when
    /// the cascade-break residual floor is left uncorrected, and never
    /// re-measured against the outer loop alone. It has now been measured
    /// (gh#710) and it does not stall: at 64 000 variables it converges to
    /// the same objective in 12 iterations with `feral_refine = no`, and
    /// in 13 at every budget from 0 to 10, in about two seconds either
    /// way. For what the fixture corpus says about the budget, and why
    /// it now defaults to 0, see [`Self::refine_max_steps`].
    ///
    /// This knob is no longer all-or-nothing. feral 0.17.0 shipped
    /// `RefineOptions { max_steps }` (feral#178), so the inner budget is
    /// now [`Self::refine_max_steps`], which defaults to 0 — so the
    /// inner loop already does the initial solve and stops, and `false`
    /// buys only the entry point. See that field.
    ///
    /// Worth knowing before retuning this: feral#179 measured that
    /// nothing merely ill-conditioned reaches the 10-step budget at all
    /// (Hilbert n = 8..40 stops at 3-7, ill-conditioned bordered KKTs at
    /// 1). It is only reachable when the factor is a genuinely perturbed
    /// approximate inverse — which is pounce's case, because pounce
    /// perturbs the L-factor. The full budget was therefore the normal
    /// case here, not the tail — which is what made it expensive.
    ///
    /// Tracked as gh#710, which carries the acceptance criteria.
    pub refine: bool,

    /// Whether [`FeralSolverInterface::increase_quality`] may escalate the
    /// factorization, or must decline the rung (gh #850).
    ///
    /// `true` here — the library default — because a caller that has no other
    /// recourse when a factorization cannot deliver wants the ladder, and the
    /// NLP binding **leaves it there**: `feral_config_from_options` overrides
    /// this field only when `feral_increase_quality` was explicitly set, and
    /// that option's own default is `yes`.
    ///
    /// This doc read "the NLP binding sets it `false`" until gh#857, which is
    /// what gh#850 originally proposed and not what shipped — gh#850 landed the
    /// escalation on by default with an option to decline it, because it is
    /// two-sided (it buys 15–25% of the iterations on `deb7` and loses whole
    /// solves on `square_flowsheet_resto`). `feral_config_from_options` carries
    /// the measurement; `feral_increase_quality` is the option that turns it
    /// off, and `feral_increase_quality_retry` is the rung that undoes it
    /// automatically when it is what walked a solve into a wall.
    pub increase_quality: bool,
    /// How many correction steps feral's inner refinement may take per
    /// back-solve, when [`Self::refine`] is on. Passed straight through
    /// as `feral::RefineOptions::with_max_steps`.
    ///
    /// This is the knob [`Self::refine`]'s documentation asks for, and it
    /// is the reason feral 0.17.0 exists (feral#178, from pounce gh#698
    /// observation 5, tracked as gh#710). Before it, the budget was
    /// hard-coded at 10 and pounce's only choice was 10 or nothing —
    /// and it can use neither. Ten is the wrong number for a caller that
    /// runs its own refinement over the same system, which
    /// `PdFullSpaceSolver` does.
    ///
    /// The cap is an upper bound only. feral's `eps*sqrt(n)` residual
    /// target, its 100x divergence guard and its 2-strike plateau exit
    /// all keep priority, and the best-iterate contract holds at every
    /// value, so no cap returns an answer worse than the unrefined
    /// solve.
    ///
    /// **Defaults to feral's own 10, and no smaller constant is safe.**
    /// This is not a number anyone chose for pounce; it is the cap that
    /// happens to survive the corpus. The three obvious alternatives each
    /// lose something different, and they do not lose the same thing:
    ///
    /// | budget | gh#590 LP (scale 1e11) | `deb7` exact | `cresc4` lbfgs | `laptime` wall |
    /// |--------|------------------------|--------------|----------------|----------------|
    /// | 0      | **RestorationFailed**  | ok, 146 it   | ok, 105 it     | 16.7 s |
    /// | 1      | ok                     | **Error, 183** | **Infeasible, 32** | 26.1 s |
    /// | 2      | ok                     | **Error, 258** | ok, but 997 it | 33.9 s |
    /// | 10     | ok                     | ok, 171 it   | ok, 143 it     | 61.7 s |
    ///
    /// **Why it is chaotic rather than monotone.** feral's convergence
    /// test is `‖r‖₂/‖b‖₂ < ε·√n` — machine precision — and on a
    /// 118276-dimension near-singular KKT that target is simply not
    /// reachable. The loop therefore runs to the cap on every back-solve,
    /// and the best-iterate contract returns whichever of the `k+1`
    /// iterates had the smallest `‖r‖₂`. Those iterates are bouncing
    /// around the precision floor without converging, and smallest `‖r‖₂`
    /// on the condensed system has no relationship to which gives the
    /// better Newton step. So the verdict at each cap is close to a
    /// lottery draw, which is what the table above is showing. Ten is a
    /// lucky ticket, not a quality property: `eigena2` under
    /// limited-memory is `Optimal` at 5, `SolvedToAcceptableLevel` at 10,
    /// and `ErrorInStepComputation` at 0, 1, 2, 3 and 4.
    ///
    /// **It is not cascade-break.** The claim that the full budget is only
    /// reachable because pounce perturbs the L-factor does not hold here:
    /// `laptime` with `feral_cascade_break=no` runs 62.113 s against
    /// 61.741 s armed, to a bit-identical objective. The budget is
    /// exhausted because the target is unreachable, not because of CB.
    ///
    /// **Why Ipopt does not have this problem.** It disables
    /// backend-internal refinement on every direct solver it ships: MA27
    /// has no such routine, MA57's `MA57D` is never declared or called
    /// (`IpMa57TSolverInterface.cpp:785` calls only `ma57c`), MUMPS sets
    /// `icntl[9] = 0` under the comment "no iterative refinement
    /// iterations", and Pardiso Project registers a default of 0; only MKL
    /// Pardiso (1) and WSMP (`IPARM(3)=5`) opt in. Wächter-Biegler §3.10
    /// gives the reason — refinement is applied to the **unreduced**
    /// non-symmetric Newton system, because the condensation `Σ = S⁻¹Z`
    /// destroys information as `μ → 0` and a residual measured on the
    /// condensed system is blind to that loss. A backend can only refine
    /// the condensed system it factorized, so its inner loop drives the
    /// wrong residual. `PdFullSpaceSolver::compute_residuals` is the
    /// unreduced one, so pounce already refines the right system in the
    /// right place; the inner loop is redundant *and* aimed at the wrong
    /// target.
    ///
    /// **Why pounce cannot just follow Ipopt and pass 0.** feral's
    /// factorization defaults to `ZeroPivotAction::ForceAccept`, so unlike
    /// MA27/MA57/MUMPS its raw solve can return a non-trivial residual
    /// against the very system it factorized. Ipopt's architecture assumes
    /// a backend hands back an honest solve; feral needs *some* inner
    /// refinement to meet that assumption, which is why 0 loses the
    /// gh#590 badly-scaled LP outright. MA57 under pounce runs with no
    /// inner refinement at all and keeps that LP, which is the control.
    ///
    /// **What the actual fix is.** The inner loop should stop when it
    /// reaches what the host needs — `PdFullSpaceSolver`'s
    /// `residual_ratio_max` of 1e-10 on the unreduced system — rather than
    /// chasing machine precision on the condensed one. feral cannot
    /// express that: `RefineOptions` carries `max_steps` and nothing else,
    /// and the tolerance is hard-wired. That is filed as feral#190, in the
    /// same shape as feral#178 which produced this knob. Until it lands,
    /// [`Self::refine_target`] is pounce's own approximation of it — a
    /// pre-check that decides *whether* to refine rather than for how
    /// long, which is the discrimination this cap cannot make at any
    /// value. Of the caps, 10 remains the only one the corpus does not
    /// reject.
    ///
    /// Cost of leaving it at 10, on the 58014-variable `laptime`
    /// benchmark under limited-memory: `LinearSystemBackSolve` 48.962 s of
    /// a 61.741 s solve, against 7.443 s of 16.728 s at a cap of 0 —
    /// 45 seconds, 73% of wall time, for a residual nobody consults. Lower
    /// it per problem when back-solve dominates the timing report, and
    /// re-check the answer; it is not safe to lower globally.
    pub refine_max_steps: usize,
    /// Residual level at which the inner refinement is skipped entirely,
    /// as a relative 2-norm `‖b − A·x‖₂ / ‖b‖₂` measured on the
    /// *unrefined* solve. `0.0` (the default) disables the check and
    /// every back-solve takes the refined entry point, which is the
    /// behaviour every release through 0.10.0 shipped.
    ///
    /// This exists because feral's refinement has a step cap but no
    /// target: `RefineOptions` carries only `max_steps`, and the
    /// convergence test is hard-wired to `‖r‖₂/‖b‖₂ < ε·√n`
    /// (`feral-0.17.0/src/numeric/solve.rs:2574`). That is the tightest
    /// residual the arithmetic admits — and roughly 300× tighter than
    /// anything the caller reads. `PdFullSpaceSolver` accepts a solve at
    /// `residual_ratio_max = 1e-10`, on the *unreduced* system at that,
    /// so the digits feral works for are discarded on arrival.
    ///
    /// Traced on the 126028-dimension KKT of the `laptime` benchmark
    /// (target `ε·√n` = 7.88e-14), the unrefined solve already lands at
    /// 1.5e-11 and 2.3e-11 — two orders inside what the outer loop asks
    /// for — and the loop then spends four to five steps chasing the last
    /// two digits, at 48.962 s of a 61.741 s solve. One of the two traced
    /// calls never reaches the hard-wired target at all: it plateaus at
    /// 8.19e-14 against 7.88e-14 and exits on the stagnation rule, having
    /// paid two full steps to notice a bit-identical residual.
    ///
    /// So the pre-check: solve once without refinement, measure, and take
    /// the refined path only if the answer is not already good enough.
    /// The cheap path costs one sparse matvec against the four-to-five
    /// matvec-plus-substitution passes it replaces; the expensive path
    /// pays one extra substitution, since the refined entry point redoes
    /// the initial solve internally.
    ///
    /// The upstream fix is feral#190 — a residual target on
    /// `RefineOptions`, so the loop stops when the caller's tolerance is
    /// met rather than when the arithmetic runs out. This field is the
    /// pounce-side prototype that establishes what that number should be;
    /// it goes away when feral#190 lands.
    ///
    /// Not a substitute for [`Self::refine_max_steps`] `= 0`: the check
    /// still runs refinement on the back-solves that need it, which is
    /// what keeps the gh#590 noise-floor LP (data scale 1e11) solving.
    /// Consulted only when [`Self::refine`] is on.
    pub refine_target: f64,
    /// Near-singularity trigger: if the smallest accepted D-block pivot
    /// magnitude `min|λ(D)|` (scaled space) falls below this absolute
    /// floor, `factor()` returns [`ESymSolverStatus::Singular`] even
    /// though feral force-accepted the pivot and reported `Success`.
    /// This is pounce's analog of MA57's `CNTL(2)` small-pivot
    /// threshold — an absolute magnitude on the *scaled* pivot, not a
    /// ratio: a genuinely rank-deficient pivot sits at the working-
    /// precision floor regardless of the rest of the spectrum, whereas
    /// `min/max` ≈ 1/κ(D) collapses on any healthy interior-point KKT
    /// as `μ→0`. Routes into the IPM's `PerturbForSingularity` branch
    /// so `δ_w` is bumped. `0` disables the trigger. See
    /// `dev/research/near-singularity-signal.md` (feral) §4.
    pub singular_pivot_floor: f64,
    /// Floor below which a *negative-eigenvalue count* is treated as
    /// noise rather than as evidence (pounce gh#540). Applies only
    /// when the count already disagrees with what the caller asked
    /// for: if the smallest accepted pivot magnitude (scaled space) is
    /// under this floor, `factor()` reports
    /// [`ESymSolverStatus::Singular`] instead of
    /// [`ESymSolverStatus::WrongInertia`], so the IPM adds `δ_c` to
    /// de-singularize the system before it starts escalating `δ_w`.
    ///
    /// A factorization whose smallest pivot sits at the working-
    /// precision floor of an equilibrated matrix has no reliable sign
    /// on that pivot, so the inertia it reports is not a measurement.
    /// Escalating `δ_w` against such a reading multiplies the Hessian
    /// perturbation by 8 per retry and damps the Newton step to
    /// nothing, while the perturbation that actually repairs a
    /// rank-deficient constraint Jacobian is `δ_c`. This trigger
    /// can only fire on a factorization the caller was already going
    /// to reject, so it never turns a usable factor into a failure —
    /// it only changes *which* perturbation is reached for first.
    /// Necessarily larger than [`Self::singular_pivot_floor`], which
    /// governs factors that are unusable outright.
    ///
    /// A sub-floor pivot is necessary, not sufficient (pounce gh#1003):
    /// a *surplus* negative on a clean factor whose small pivots grade
    /// into the rest of the spectrum is still reported `WrongInertia`,
    /// because `δ_c` can only add negatives. See
    /// [`sub_floor_count_is_noise`].
    ///
    /// The same test is applied to a count that *agrees* (pounce gh#1460).
    /// That factor is still reported as a success, but
    /// [`SparseSymLinearSolverInterface::inertia_match_is_noise`] says so,
    /// and the IPM then refuses it if the step has almost no curvature.
    ///
    /// `None` — the default — selects the dimension-aware floor
    /// `n * f64::EPSILON` computed by [`inertia_trust_floor`], where
    /// `n` is the order of the factored matrix. `Some(v)` pins an
    /// absolute floor for every dimension; `Some(0.0)` disables the
    /// trigger.
    pub inertia_pivot_floor: Option<f64>,
    /// Relative Bunch-Kaufman partial-pivoting threshold `u`: a
    /// candidate diagonal pivot is rejected when `|d| < u * col_max`.
    /// Direct analog of Ipopt's `ma27_pivtol` / `ma57_pivtol`. Smaller
    /// `u` preserves the AMD ordering and keeps `L` sparse; larger
    /// `u` rejects more candidates, delaying pivots / forcing 2x2
    /// blocks for accuracy. LAPACK's textbook maximum-stability value
    /// is `0.5`. Default `1e-8` matches feral's `NumericParams`.
    pub pivtol: f64,
    /// Fill-reducing ordering method passed to
    /// [`feral::Solver::with_ordering`]. Default
    /// [`OrderingMethod::Auto`]: the adaptive dispatcher picks a
    /// concrete method per matrix from cheap pattern features (very-
    /// large-and-sparse → AMD; everything else → AMF — feral's
    /// `choose_adaptive` never selects nested dissection, so
    /// collocation / optimal-control / PDE-in-time models need
    /// `metis` set explicitly; see `docs/src/options.md`).
    /// Override via the `feral_ordering` OptionsList option
    /// or the `POUNCE_FERAL_ORDERING` env var when a specific
    /// concrete method (`amd`, `amf`, `metis`, `scotch`, `kahip`) or
    /// the symbolic-time race (`auto_race`) is wanted. See
    /// `feral/src/symbolic/mod.rs::OrderingMethod` for the
    /// per-variant rationale.
    pub ordering: OrderingMethod,
    /// Ordering-stage preprocessing ([`feral::symbolic::SupernodeParams::preprocess`]).
    /// `LdltCompress` is the Duff-Pralet symmetric matching plus
    /// quotient-graph compression (MUMPS `ICNTL(12)=2`): each matched pair
    /// of a KKT system -- typically a variable and the constraint it pivots
    /// with -- is ordered as one super-variable, so the fill-reducing method
    /// never separates a 2x2 pivot. Default [`OrderingPreprocess::Auto`]
    /// (feral's shape predicate decides). Override via the
    /// `feral_ordering_preprocess` option or `POUNCE_FERAL_ORDERING_PREPROCESS`.
    pub ordering_preprocess: OrderingPreprocess,
    /// Contribution-block assembly scheme
    /// ([`feral::NumericParams::early_assembly`], feral#231).
    /// [`EarlyAssembly::Off`] holds every child's block until its parent is
    /// assembled. [`EarlyAssembly::WideParents`] folds the children of a
    /// parent whose blocks outweigh its front twice over into that front as
    /// they arrive: a QP with many inequality rows over a few shared
    /// variables puts thousands of leaves under one small front, and the
    /// classic scheme holds all their blocks at once.
    /// [`EarlyAssembly::Auto`], the default here and in feral since 0.29.0,
    /// does so only where the blocks add up to at least 8 times the front,
    /// which also saves time (feral#278). Factors are bit-identical under
    /// every setting, and feral bounds the peak live heap of both at `Off`'s
    /// plus bookkeeping. feral's sequential and Schur drivers honour it; its
    /// parallel task-graph driver ignores it. Override via the
    /// `feral_early_assembly` option or `POUNCE_FERAL_EARLY_ASSEMBLY`.
    pub early_assembly: EarlyAssembly,
    /// Diagonal scaling strategy passed to
    /// [`feral::Solver::with_scaling`]. Default
    /// [`ScalingStrategy::Auto`]: FERAL's adaptive shape-based router
    /// picks `Mc64Symmetric` on arrow-KKT signatures and `InfNorm`
    /// otherwise. Override via the `feral_scaling` OptionsList option
    /// or the `POUNCE_FERAL_SCALING` env var. The opt-in choices are
    /// `infnorm` (Knight-Ruiz ∞-norm equilibration), `mc64`
    /// (MC64-style symmetric matching — MUMPS SYM=2 / SSIDS default,
    /// recovers exact inertia on some ill-conditioned KKTs where
    /// `Auto` mis-pivots; see feral#65), and `identity` (no-op, for
    /// regression testing). See `feral/src/scaling/mod.rs::
    /// ScalingStrategy` for the per-variant rationale.
    pub scaling: ScalingStrategy,
    /// Per-backend internal-parallelism toggle (tri-state). `None` (the
    /// default) leaves feral's `Solver` at its own default and lets the
    /// legacy `FERAL_PARALLEL` env var force it either way (`1|on|true|yes`
    /// / `0|off|false|no`); `Some(false)`
    /// builds an explicitly **serial** factor; `Some(true)` forces feral's
    /// internal rayon parallelism on. This is the first-class lever for
    /// outer-parallel / inner-serial batched solving — each rayon worker
    /// builds its own `Some(false)` backend, with no global state (pounce
    /// issue #79). feral reads `Solver::use_parallel` fresh on every
    /// `factor()`, so two backends with different settings never interfere.
    pub parallel: Option<bool>,
    /// FERAL's parallel-dispatch flop gate (`min_parallel_flops`,
    /// feral#19). A supernode tree is only handed to rayon once its
    /// estimated flop count clears this threshold. `None` (the pounce
    /// default) inherits feral's `NumericParams::default()` value
    /// (10^8). `Some(0)` fires the gate on every multi-child tree ≥
    /// `N_PAR_MIN` supernodes; `Some(u64::MAX)` rejects all
    /// tree-level parallel dispatch. Overridable via the
    /// `feral_min_par_flops` OptionsList option or the
    /// `POUNCE_FERAL_MIN_PAR_FLOPS` env var.
    pub min_par_flops: Option<u64>,
    /// Worker threads in this backend's own FERAL pool
    /// ([`feral::Solver::with_num_threads`], gh#965). `None` and `Some(0)`
    /// derive the count: `RAYON_NUM_THREADS` if set, else one per core. A
    /// non-zero count wins over both, so two backends in one process can use
    /// different counts. It changes scheduling only; factors and solutions
    /// are bit-identical at every count. Unused when the factor is serial
    /// ([`Self::parallel`]). Overridable via the `feral_num_threads`
    /// OptionsList option or the `POUNCE_FERAL_NUM_THREADS` env var.
    pub num_threads: Option<usize>,
    /// FERAL static-pivoting toggle (tri-state), i.e.
    /// `NumericParams::allow_delayed_pivots = false` via
    /// [`feral::Solver::with_static_pivoting`]. `None` (default) inherits
    /// feral's SSIDS-style delayed pivoting. `Some(true)` runs every
    /// supernode as the root does — a pivot that fails the threshold is
    /// force-accepted in place (`ZeroPivotAction::ForceAccept`) with
    /// iterative refinement recovering the residual, instead of being
    /// delayed up the elimination tree. This is feral's analogue of
    /// MA57's `cntl[4]` static-pivoting fallback and the fast path out of
    /// the delayed-pivot cascade of feral#8 (pinene_3200: an 87 s factor
    /// on an otherwise sub-second problem). `Some(false)` explicitly keeps
    /// delayed pivoting on.
    ///
    /// Deliberately an **explicit, opt-in** knob (`feral_static_pivoting`
    /// OptionsList option / `POUNCE_FERAL_STATIC_PIVOTING` env var), never
    /// triggered implicitly by a tight `max_wall_time`: a budget-coupled
    /// numeric switch would make a solve's result — and, for a
    /// branch-and-bound host, a node's dual bound — depend on the clock,
    /// so the accuracy/speed trade is the caller's to make deliberately.
    /// The empirical motivation is pounce#254 (emfl050's ~44 s single
    /// factorization); see `dev-notes/feral-factor-interrupt.md`.
    pub static_pivoting: Option<bool>,
    /// Log FERAL's predicted fill before the numeric factor (gh#1249).
    ///
    /// On each new sparsity pattern, run the symbolic analysis on its own
    /// first ([`crate::preanalysis`]) and log, at `info` on the
    /// `pounce::linsol` target, one line as it starts and one with the
    /// resolved ordering, the predicted `nnz(L)`, the factor and
    /// contribution-block bytes and the largest front as it ends. The
    /// symbolic phase then runs twice per pattern, so it is off by default.
    /// Environment: `POUNCE_FERAL_REPORT_SYMBOLIC`.
    pub report_symbolic: bool,
    /// Refuse a factorization FERAL predicts will need more than this many
    /// bytes at its peak (`WorkEstimate::peak_bytes`, from the symbolic
    /// analysis), reporting `FatalError` with a message instead of running
    /// into an out-of-memory kill (gh#1249). FERAL checks it inside its own
    /// analysis (`Solver::with_max_factor_bytes`, gh#1265), so it costs no
    /// second symbolic pass; an ordering race skips arms over budget, and a
    /// parallel factor whose larger peak is over budget runs sequentially.
    /// `None` (the default) never refuses. Environment:
    /// `POUNCE_FERAL_MAX_FACTOR_BYTES` (scientific notation accepted,
    /// e.g. `3e10`).
    pub max_factor_bytes: Option<u64>,
}

impl Default for FeralConfig {
    fn default() -> Self {
        Self {
            cascade_break: None,
            fma: false,
            // On -- see the field doc. The NLP solver turns it off in
            // `feral_config_from_options` on the LIMITED-MEMORY path,
            // because it refines the unreduced system itself *and*
            // escalates through `increase_quality`; a caller doing only
            // the first still needs this. The qualifier is load-bearing
            // and was missing until gh#909: the exact-Hessian path
            // inherits this `true`, which is the shipped behaviour and
            // now also the registered default.
            refine: true,
            increase_quality: true,
            refine_max_steps: feral::DEFAULT_REFINE_MAX_STEPS,
            // Disabled: every back-solve refines, as it always has.
            refine_target: 0.0,
            // MA57 `CNTL(2)` default — an absolute small-pivot
            // magnitude on the scaled matrix. Only pivots essentially
            // at the working-precision floor are flagged singular.
            singular_pivot_floor: 1e-20,
            // Dimension-aware: `n · eps`, the level at which a pivot
            // of an equilibrated matrix of order `n` stops carrying a
            // trustworthy sign. Only consulted when the inertia
            // already mismatched (pounce gh#540, gh#592).
            inertia_pivot_floor: None,
            pivtol: 1e-8,
            ordering: OrderingMethod::Auto,
            ordering_preprocess: OrderingPreprocess::Auto,
            early_assembly: EarlyAssembly::Auto,
            scaling: ScalingStrategy::Auto,
            parallel: None,
            min_par_flops: None,
            num_threads: None,
            static_pivoting: None,
            report_symbolic: false,
            max_factor_bytes: None,
        }
    }
}

/// Parse a boolean env value in the grammar every knob in this file shares:
/// `1|on|true|yes` → `Some(true)`, `0|off|false|no` → `Some(false)`, and
/// anything else (including unset) → `None`, meaning "leave the default
/// alone". Kept as a pure helper so the vocabulary is unit-testable without
/// mutating the process environment (a data race under rayon-parallel
/// solves — the hazard behind L9/L12).
fn parse_bool_env(v: Option<&str>) -> Option<bool> {
    match v {
        Some("1") | Some("on") | Some("true") | Some("yes") => Some(true),
        Some("0") | Some("off") | Some("false") | Some("no") => Some(false),
        _ => None,
    }
}

/// Resolve the feral pivot-threshold env override from its two accepted
/// variable names. The documented `POUNCE_FERAL_PIVTOL` — the
/// `POUNCE_FERAL_*` convention shared by every other knob in
/// [`FeralConfig::from_env`] — takes precedence; the bare `FERAL_PIVTOL` is
/// retained as a deprecated legacy alias for back-compatibility. An unset or
/// unparseable value falls through to the next source, and with neither set
/// to the `1e-8` default (matching [`FeralConfig::default`]).
fn resolve_pivtol_env(pounce: Option<&str>, legacy: Option<&str>) -> f64 {
    pounce
        .and_then(|s| s.parse::<f64>().ok())
        .or_else(|| legacy.and_then(|s| s.parse::<f64>().ok()))
        .unwrap_or(1e-8)
}

impl FeralConfig {
    /// Read the knobs from `POUNCE_FERAL_CASCADE_BREAK`,
    /// `POUNCE_FERAL_FMA`, `POUNCE_FERAL_REFINE`,
    /// `POUNCE_FERAL_SINGULAR_PIVOT_FLOOR`, `POUNCE_FERAL_PIVTOL`,
    /// `POUNCE_FERAL_ORDERING`, `POUNCE_FERAL_SCALING`,
    /// `POUNCE_FERAL_MIN_PAR_FLOPS`, `POUNCE_FERAL_NUM_THREADS` environment
    /// variables. Used as a fallback when the IPM has no `OptionsList` to
    /// consult (tests, legacy callers). The pivot threshold also accepts the
    /// deprecated bare `FERAL_PIVTOL` as a legacy alias (see
    /// [`resolve_pivtol_env`]).
    pub fn from_env() -> Self {
        Self {
            cascade_break: parse_bool_env(
                std::env::var("POUNCE_FERAL_CASCADE_BREAK").ok().as_deref(),
            ),
            fma: parse_bool_env(std::env::var("POUNCE_FERAL_FMA").ok().as_deref()).unwrap_or(false),
            refine: parse_bool_env(std::env::var("POUNCE_FERAL_REFINE").ok().as_deref())
                .unwrap_or(true),
            increase_quality: parse_bool_env(
                std::env::var("POUNCE_FERAL_INCREASE_QUALITY")
                    .ok()
                    .as_deref(),
            )
            .unwrap_or(true),
            // `feral::env` rather than a local parse: see the
            // `min_par_flops` note below for why every numeric knob here
            // goes through it now.
            refine_max_steps: feral::env::usize_var("POUNCE_FERAL_REFINE_STEPS")
                .unwrap_or(feral::DEFAULT_REFINE_MAX_STEPS),
            refine_target: feral::env::f64_var_where(
                "POUNCE_FERAL_REFINE_TARGET",
                ">= 0 and finite",
                |v| v >= 0.0,
            )
            .unwrap_or(0.0),
            singular_pivot_floor: feral::env::f64_var_where(
                "POUNCE_FERAL_SINGULAR_PIVOT_FLOOR",
                ">= 0 and finite",
                |v| v >= 0.0,
            )
            .unwrap_or(1e-20),
            inertia_pivot_floor: feral::env::f64_var_where(
                "POUNCE_FERAL_INERTIA_PIVOT_FLOOR",
                ">= 0 and finite",
                |v| v >= 0.0,
            ),
            pivtol: resolve_pivtol_env(
                std::env::var("POUNCE_FERAL_PIVTOL").ok().as_deref(),
                std::env::var("FERAL_PIVTOL").ok().as_deref(),
            ),
            ordering: std::env::var("POUNCE_FERAL_ORDERING")
                .ok()
                .as_deref()
                .and_then(parse_ordering_method)
                .unwrap_or(OrderingMethod::Auto),
            ordering_preprocess: std::env::var("POUNCE_FERAL_ORDERING_PREPROCESS")
                .ok()
                .as_deref()
                .and_then(parse_ordering_preprocess)
                .unwrap_or(OrderingPreprocess::Auto),
            early_assembly: std::env::var("POUNCE_FERAL_EARLY_ASSEMBLY")
                .ok()
                .as_deref()
                .and_then(parse_early_assembly)
                .unwrap_or(EarlyAssembly::Auto),
            scaling: std::env::var("POUNCE_FERAL_SCALING")
                .ok()
                .as_deref()
                .and_then(parse_scaling_strategy)
                .unwrap_or(ScalingStrategy::Auto),
            // Left `None` so the legacy `FERAL_PARALLEL` env var still acts
            // as the fallback on/off switch in `with_config`; callers that
            // want an explicit per-backend setting use `FeralConfig.parallel`
            // directly (e.g. `FeralSolverInterface::serial`).
            parallel: None,
            // `None` inherits feral's built-in `min_parallel_flops`
            // default; an unset or unparseable env value falls through
            // to it. A `u64` so the `u64::MAX` reject-all sentinel and
            // large flop counts stay representable.
            //
            // Read through `feral::env::u64_var`, not `parse::<u64>()`.
            // `"1e8".parse::<u64>()` fails — scientific notation is not an
            // integer literal — so the documented default for this very
            // knob, which `docs/src/options.md` and the option help both
            // print as `1e8`, was silently discarded here and replaced by
            // feral's built-in. The option spelling
            // (`feral_min_par_flops`) is registered as a *number* option
            // and accepted `1e8` all along, so the same knob accepted a
            // value one way and dropped it the other, without a word.
            // This is feral#176's defect, in pounce; `feral::env` is the
            // policy that release made public precisely so a caller
            // reading its own knobs gets the same rules — scientific
            // notation accepted, an over-range magnitude clamped rather
            // than dropped (it means "switch this off"), and anything
            // refused warned about once instead of vanishing.
            min_par_flops: feral::env::u64_var("POUNCE_FERAL_MIN_PAR_FLOPS"),
            num_threads: feral::env::usize_var("POUNCE_FERAL_NUM_THREADS"),
            // Tri-state, mirroring `cascade_break`: an unset or
            // unrecognized value leaves `None` (inherit feral's
            // delayed-pivot default); only an explicit on/off token forces
            // the override.
            static_pivoting: parse_bool_env(
                std::env::var("POUNCE_FERAL_STATIC_PIVOTING")
                    .ok()
                    .as_deref(),
            ),
            report_symbolic: parse_bool_env(
                std::env::var("POUNCE_FERAL_REPORT_SYMBOLIC")
                    .ok()
                    .as_deref(),
            )
            .unwrap_or(false),
            max_factor_bytes: feral::env::u64_var("POUNCE_FERAL_MAX_FACTOR_BYTES"),
        }
    }
}

/// Parse a case-insensitive ordering tag (the values accepted by the
/// `feral_ordering` OptionsList option and the `POUNCE_FERAL_ORDERING`
/// env var) into the corresponding [`OrderingMethod`]. Returns `None`
/// for unrecognized tags so the caller can fall back to the default.
pub fn parse_ordering_method(s: &str) -> Option<OrderingMethod> {
    match s.trim().to_ascii_lowercase().as_str() {
        "auto" => Some(OrderingMethod::Auto),
        "auto_race" | "autorace" | "race" => Some(OrderingMethod::AutoRace),
        "amd" => Some(OrderingMethod::Amd),
        "amf" => Some(OrderingMethod::Amf),
        "metis" | "metis_nd" | "metisnd" => Some(OrderingMethod::MetisND),
        "scotch" | "scotch_nd" | "scotchnd" => Some(OrderingMethod::ScotchND),
        "kahip" | "kahip_nd" | "kahipnd" => Some(OrderingMethod::KahipND),
        _ => None,
    }
}

/// The `feral_ordering` token for a concrete ordering method, so a
/// reported ordering reads the way the option that selects it is
/// spelled. Variants without a token fall back to their lowercased
/// `Debug` form.
pub(crate) fn ordering_label(m: &OrderingMethod) -> String {
    match m {
        OrderingMethod::Amd => "amd".into(),
        OrderingMethod::Amf => "amf".into(),
        OrderingMethod::MetisND => "metis".into(),
        OrderingMethod::ScotchND => "scotch".into(),
        OrderingMethod::KahipND => "kahip".into(),
        OrderingMethod::External(_) => "external".into(),
        other => format!("{other:?}").to_ascii_lowercase(),
    }
}

/// Pivoting counts read off a completed factorization:
/// `(delayed-column entries, 2×2 pivot blocks)`. `None` when the solver
/// holds no multifrontal factors (e.g. its dense fast path ran).
///
/// Delayed entries are summed per node, so a column delayed `k` levels
/// counts `k` times. 2×2 blocks are counted with the same walk feral's
/// solve uses: a nonzero `d_subdiag[k]` opens a block over `k, k+1`.
pub(crate) fn pivot_counts(solver: &Solver) -> Option<(usize, usize)> {
    let factors = solver.factors()?;
    let mut delayed = 0usize;
    let mut two_by_two = 0usize;
    for node in &factors.node_factors {
        delayed += node.n_delayed_in;
        let ff = &node.frontal_factors;
        let mut k = 0;
        while k < ff.nelim {
            if k + 1 < ff.nelim && ff.d_subdiag[k] != 0.0 {
                two_by_two += 1;
                k += 2;
            } else {
                k += 1;
            }
        }
    }
    Some((delayed, two_by_two))
}

/// The tightest convex-IPM `tol` for which [`FeralSolverInterface::for_convex_ipm`]
/// turns static pivoting on; see there.
pub const STATIC_PIVOT_MIN_TOL: f64 = 1e-8;

/// The largest fraction of free columns for which
/// [`FeralSolverInterface::for_convex_ipm`] turns static pivoting on; see
/// there.
pub const STATIC_PIVOT_MAX_FREE_FRACTION: f64 = 0.01;

/// The static-pivoting decision of [`FeralSolverInterface::for_convex_ipm`],
/// apart from the environment: an explicit setting wins; otherwise on exactly
/// when `tol >= STATIC_PIVOT_MIN_TOL` and at most
/// `STATIC_PIVOT_MAX_FREE_FRACTION` of the columns are free.
pub fn convex_ipm_static_pivoting(
    explicit: Option<bool>,
    tol: f64,
    free_fraction: f64,
) -> Option<bool> {
    explicit.or_else(|| {
        (tol >= STATIC_PIVOT_MIN_TOL && free_fraction <= STATIC_PIVOT_MAX_FREE_FRACTION)
            .then_some(true)
    })
}

/// Everything POUNCE records about one successful factorization. Shared
/// by the monolithic backend and the Schur backend's eliminated block.
/// Every read is `O(n)` or cheaper — negligible next to the factor.
pub(crate) fn factor_record(
    solver: &Solver,
    stats: &FactorStats,
    factor_secs: f64,
) -> FactorRecord {
    let work = solver.work_estimate();
    let pivots = pivot_counts(solver);
    FactorRecord {
        pattern_reused: stats.pattern_reused,
        fill_ratio: stats.fill_ratio,
        min_abs_pivot: stats.min_abs_pivot,
        max_abs_pivot: stats.max_abs_pivot,
        inertia: (
            stats.inertia.positive,
            stats.inertia.negative,
            stats.inertia.zero,
        ),
        nnz_a: stats.nnz_a,
        nnz_l: stats.nnz_l,
        factor_secs,
        factor_flops: work.as_ref().map(|w| w.factor_flops),
        peak_bytes: work.as_ref().map(|w| w.peak_bytes),
        n_supernodes: Some(stats.ordering_info.n_supernodes),
        max_front_rows: Some(stats.ordering_info.max_front_rows),
        delayed_cols: pivots.map(|p| p.0),
        two_by_two: pivots.map(|p| p.1),
        n_tiny: Some(stats.n_tiny),
        ordering: Some(ordering_label(&stats.ordering_info.used)),
        ordering_preprocess: Some(
            match stats.ordering_info.preprocess {
                OrderingPreprocess::None => "none",
                OrderingPreprocess::LdltCompress => "ldlt_compress",
                OrderingPreprocess::Auto => "auto",
            }
            .to_string(),
        ),
    }
}

/// Whether any value is NaN or infinite.
fn has_non_finite(values: &[f64]) -> bool {
    values.iter().any(|v| !v.is_finite())
}

/// Parse a `feral_ordering_preprocess` tag. `None` for an unrecognized one.
pub fn parse_ordering_preprocess(s: &str) -> Option<OrderingPreprocess> {
    match s.trim().to_ascii_lowercase().as_str() {
        "auto" => Some(OrderingPreprocess::Auto),
        "none" => Some(OrderingPreprocess::None),
        "ldlt_compress" | "ldlt-compress" | "compress" => Some(OrderingPreprocess::LdltCompress),
        _ => None,
    }
}

/// Parse a `feral_early_assembly` tag. `None` for an unrecognized one.
pub fn parse_early_assembly(s: &str) -> Option<EarlyAssembly> {
    match s.trim().to_ascii_lowercase().as_str() {
        "auto" => Some(EarlyAssembly::Auto),
        "off" => Some(EarlyAssembly::Off),
        "wide_parents" | "wide-parents" => Some(EarlyAssembly::WideParents),
        _ => None,
    }
}

/// The symbolic-phase parameters [`configure_solver`] hands feral, shared
/// with the pre-analysis (gh#1249) so its prediction is of the analysis the
/// solver will actually compute.
///
/// `merge_zero_fill` is FERAL 0.28's extra amalgamation rule, on by default
/// there. The factors are as accurate with it, but the pivot order changes, and
/// `discs` then takes 907 iterations instead of 177. Off, the pivots are those
/// of FERAL 0.27.
pub(crate) fn supernode_params(cfg: &FeralConfig) -> SupernodeParams {
    SupernodeParams {
        preprocess: cfg.ordering_preprocess,
        merge_zero_fill: false,
        ..SupernodeParams::default()
    }
}

/// [`FeralConfig::max_factor_bytes`] as FERAL takes it.
fn solver_budget(cfg: &FeralConfig) -> Option<usize> {
    cfg.max_factor_bytes
        .map(|b| usize::try_from(b).unwrap_or(usize::MAX))
}

/// Build a configured `feral::Solver` from a [`FeralConfig`]. Extracted from
/// [`FeralSolverInterface::with_config`] so the Schur backend
/// ([`crate::schur::FeralSchurSolver`]) configures its per-block solvers
/// identically (same pivot threshold, cascade-break, parallelism, ordering,
/// scaling) as the monolithic path.
pub(crate) fn configure_solver(cfg: &FeralConfig) -> Solver {
    let mut np = NumericParams {
        early_assembly: cfg.early_assembly,
        ..NumericParams::default()
    };
    // FERAL's parallel-dispatch flop gate (`feral_min_par_flops` option /
    // `POUNCE_FERAL_MIN_PAR_FLOPS` env, resolved into `cfg.min_par_flops`).
    // feral#19, default 10^8. `Some(0)` fires the gate on every multi-child
    // tree ≥ N_PAR_MIN supernodes; `Some(u64::MAX)` rejects all parallel
    // dispatch at the tree level. `None` inherits feral's own default.
    if let Some(v) = cfg.min_par_flops {
        np.min_parallel_flops = Some(v);
    }
    // Relative Bunch-Kaufman partial-pivoting threshold — the analog of
    // Ipopt's `ma27_pivtol` / `ma57_pivtol` (`feral_pivtol` option /
    // `POUNCE_FERAL_PIVTOL` env, read in `FeralConfig::from_env`).
    np.bk.pivot_threshold = cfg.pivtol;
    // Cascade-break (FERAL issue #55 Phase B). `NumericParams::default()`
    // arms CB; the tri-state `cfg.cascade_break` only intervenes on an
    // explicit set: None inherits the FERAL default (on), Some(true)
    // re-arms explicitly, Some(false) disarms (reproduces pre-Phase-B).
    match cfg.cascade_break {
        None => {}
        Some(true) => {
            np.cascade_break_ratio = Some(0.5);
            // FERAL's own default floor, so an explicit `yes` re-arms
            // exactly what `None` inherits (it moved 1e-10 -> 1e-14 in 0.21).
            np.cascade_break_eps = Some(feral::numeric::factorize::DEFAULT_CASCADE_BREAK_EPS);
        }
        Some(false) => {
            np.cascade_break_ratio = None;
            np.cascade_break_eps = None;
        }
    }
    let mut solver = Solver::with_params(np, supernode_params(cfg));
    // Internal-parallelism toggle. Explicit `cfg.parallel` is the primary
    // per-backend lever; when unset, fall back to the legacy process-wide
    // `FERAL_PARALLEL` env var. The env var is bidirectional and uses the
    // same `1|on|true|yes` / `0|off|false|no` grammar as every other knob
    // here and as feral's own C-ABI shim (`feral/src/capi.rs`) — an
    // unset or unrecognized value leaves feral's default in place. The
    // force-*on* direction matters because feral derives its default from
    // the platform and falls back to sequential when the rayon pool fails
    // to build (feral#156): on hosts where that autodetection is wrong
    // (threaded wasm), `FERAL_PARALLEL=1` is the only escape hatch a
    // CLI/Python/NL caller has — `FeralConfig.parallel` is Rust-API-only.
    match cfg.parallel {
        Some(p) => solver = solver.with_parallel(p),
        None => {
            if let Some(p) = parse_bool_env(std::env::var("FERAL_PARALLEL").ok().as_deref()) {
                solver = solver.with_parallel(p);
            }
        }
    }
    if let Some(n) = cfg.num_threads {
        solver = solver.with_num_threads(n);
    }
    if cfg.fma {
        solver = solver.with_fma(true);
    }
    // Static pivoting (feral#8 delayed-pivot-cascade breaker;
    // `feral_static_pivoting` option / `POUNCE_FERAL_STATIC_PIVOTING` env).
    // Only intervene on an explicit set — `None` inherits feral's
    // delayed-pivot default. `Some(true)` disables delayed pivoting
    // (`allow_delayed_pivots = false`) so a failing pivot is force-accepted
    // in place with refinement recovering the residual, keeping a
    // pathological factorization cheap. See pounce#254.
    if let Some(on) = cfg.static_pivoting {
        solver = solver.with_static_pivoting(on);
    }
    // Fill-reducing ordering (`feral_ordering` / `POUNCE_FERAL_ORDERING`),
    // and diagonal scaling (`feral_scaling` / `POUNCE_FERAL_SCALING`).
    // `.clone()` since FERAL 0.13's `OrderingMethod` / `ScalingStrategy`
    // carry heap `External` variants and are no longer `Copy`.
    solver = solver.with_ordering(cfg.ordering.clone());
    solver = solver.with_scaling(cfg.scaling.clone());
    solver
}

/// Parse a case-insensitive scaling tag (the values accepted by the
/// `feral_scaling` OptionsList option and the `POUNCE_FERAL_SCALING`
/// env var) into the corresponding [`ScalingStrategy`]. Returns `None`
/// for unrecognized tags (and for `external`, which carries a vector
/// that cannot be supplied via a string option) so the caller can fall
/// back to the default.
pub fn parse_scaling_strategy(s: &str) -> Option<ScalingStrategy> {
    match s.trim().to_ascii_lowercase().as_str() {
        "auto" => Some(ScalingStrategy::Auto),
        "infnorm" | "inf_norm" | "inf" => Some(ScalingStrategy::InfNorm),
        "mc64" | "mc64symmetric" | "mc64_symmetric" => Some(ScalingStrategy::Mc64Symmetric),
        "identity" | "none" => Some(ScalingStrategy::Identity),
        _ => None,
    }
}

/// Record where each triplet landed in a matrix just built from it by
/// [`CscMatrix::from_triplets`] — `slot[k]` is the index into
/// `matrix.values` holding triplet `k`'s contribution (gh#562).
///
/// `from_triplets` leaves each column's `row_idx` sorted and duplicate-free,
/// so the slot is a binary search inside the column's range. Returns `None`
/// if any triplet cannot be located, which is a contradiction of
/// `from_triplets`'s own postcondition; the caller then keeps rebuilding
/// from scratch, so an unexpected feral-side change degrades to the old
/// behavior rather than to a wrong matrix.
fn slot_map(matrix: &CscMatrix, rows: &[usize], cols: &[usize]) -> Option<Vec<u32>> {
    let mut slot = Vec::with_capacity(rows.len());
    for (&r, &c) in rows.iter().zip(cols.iter()) {
        let start = *matrix.col_ptr.get(c)?;
        let end = *matrix.col_ptr.get(c + 1)?;
        let within = matrix.row_idx.get(start..end)?.binary_search(&r).ok()?;
        slot.push(u32::try_from(start + within).ok()?);
    }
    Some(slot)
}

impl FeralSolverInterface {
    /// Construct with config read from environment variables. Retained
    /// for legacy callers (tests, anything without an IPM options
    /// list). Prefer [`Self::with_config`] from option-aware sites so
    /// the `.opt`-file knobs take effect.
    pub fn new() -> Self {
        Self::with_config(FeralConfig::from_env())
    }

    /// Construct a backend with feral's internal parallelism **disabled**
    /// (inheriting all other env-driven config). Each rayon worker in an
    /// outer-parallel / inner-serial batch builds one of these directly, so
    /// the only parallelism is across instances — no global `FERAL_PARALLEL`
    /// mutation (pounce issue #79).
    pub fn serial() -> Self {
        Self::with_config(FeralConfig {
            parallel: Some(false),
            ..FeralConfig::from_env()
        })
    }

    /// Backend for the convex LP/QP interior point (`pounce-convex`).
    ///
    /// Identical to [`Self::new`] except that static pivoting defaults
    /// **on** when `tol >= STATIC_PIVOT_MIN_TOL` (an explicit
    /// `POUNCE_FERAL_STATIC_PIVOTING` still wins). The convex KKT is
    /// quasi-definite by construction — `P + δ_w` on `(x, x)`, `-(W² + δ)` on
    /// the cone block, `-δ_c` on `(y, y)` — so an `LDLᵀ` with 1×1 pivots
    /// exists for every symmetric permutation and delaying a pivot buys no
    /// stability, while near convergence the `-s/z` pivots of active bound
    /// rows fall below `pivtol · |offdiag|` and delayed pivoting cascades them
    /// into a dense root front that feral factors with its scalar kernel.
    /// Measured on MIPLIB `rmatr200-p5`: one late factorization grows from
    /// `nnz(L)` 3.0e6 / 0.02 s to 2.0e8 / 266 s (62 041 delayed columns), and
    /// the solve goes from ~300 s to 10.5 s with static pivoting.
    ///
    /// Static pivoting perturbs tiny pivots, which costs accuracy at tight
    /// tolerances, so below `STATIC_PIVOT_MIN_TOL` (`1e-8`, the default
    /// `tol`) delayed pivoting stays. The threshold was `1e-10` first, and that
    /// was measured too loose: `lp_israel` at `tol = 1e-16` goes from 1.9e-16
    /// to 2.0e-13, and the gh#1000 blend LP with its objective scaled by 1e-6
    /// (`test_blend_lp_certifies_at_every_objective_scale`) ends
    /// `optimal_inaccurate` after 200 iterations at `tol = 1e-10`, against 68
    /// delayed. At `1e-9` the same LP fails at scale 1e-7 (delayed: 118); at
    /// `1e-8` static was as good as or better than delayed at every scale from
    /// 1e-10 to 1e6.
    ///
    /// It also stays when more than `STATIC_PIVOT_MAX_FREE_FRACTION` of the
    /// columns are free (`free_fraction`, from
    /// `QpProblem::free_column_fraction`). A free column's `(x, x)` pivot has
    /// no barrier term — on an LP it is the regularization alone — so the
    /// quasi-definite margin there is `δ_w`, and force-accepting it in place
    /// is exactly what static pivoting does. Measured on the DC-OPF models,
    /// whose bus angles are ~89% of the columns: `case_ACTIVSg10k` 15 s → 57
    /// s and `case_ACTIVSg25k` 23 s → 74 s (both handed to the NLP fallback),
    /// `case_ACTIVSg70k` 97 s → over 300 s, and the infeasible
    /// `case_SyntheticUSA` lost its certificate (112 s → 200 iterations, KKT
    /// error 1.4e9). Delayed pivoting does not cascade on them (nnz(L) within
    /// 1.09× of the first factorization through SyntheticUSA's solve, against
    /// 11–69× on rmatr200-p5 and waihi, which have no free column).
    pub fn for_convex_ipm(tol: f64, free_fraction: f64) -> Self {
        Self::for_convex_ipm_with(None, tol, free_fraction)
    }

    /// [`Self::for_convex_ipm`] with the caller's explicit
    /// `feral_static_pivoting` setting, which wins over the
    /// `POUNCE_FERAL_STATIC_PIVOTING` environment variable and over the
    /// convex rule. `None` is exactly [`Self::for_convex_ipm`].
    pub fn for_convex_ipm_with(
        static_pivoting: Option<bool>,
        tol: f64,
        free_fraction: f64,
    ) -> Self {
        let mut cfg = FeralConfig::from_env();
        let explicit = static_pivoting.or(cfg.static_pivoting);
        cfg.static_pivoting = convex_ipm_static_pivoting(explicit, tol, free_fraction);
        Self::with_config(cfg)
    }

    /// Set this backend's thread count (the `feral_num_threads` option),
    /// winning over `POUNCE_FERAL_NUM_THREADS`. `None` changes nothing; for
    /// `Some`, see [`FeralConfig::num_threads`]. For callers that construct
    /// from the environment and so never see the OptionsList.
    pub fn with_num_threads(mut self, num_threads: Option<usize>) -> Self {
        if let Some(n) = num_threads {
            self.solver.set_num_threads(n);
        }
        self
    }

    /// Construct with explicit configuration. Cascade-break
    /// (`ratio=0.5, eps=1e-10`) was off by default in pounce for a
    /// period after the issue-17/issue-18 inertia investigations,
    /// when the FERAL Bunch-Kaufman heuristic could not bound the
    /// per-supernode delayed-pivot catchment and spurious
    /// `WrongInertia` returns on borderline iterates (robot_1600
    /// iter-3, NARX_CFy iters 1+, ~250 spurious records — feral
    /// journal 2026-05-16 21:30) cost more than CB's per-factor
    /// speedup (pinene_3200_0009: 33 ms cb-on vs 94 s cb-off).
    /// FERAL issue #55 Phase B (commit 7554a78) bounds the catchment
    /// at symbolic-analysis time and arms CB out of the box, so
    /// pounce now inherits the FERAL default (CB on) when the
    /// `feral_cascade_break` option is left unset. See
    /// [`FeralConfig::cascade_break`] for the tri-state semantics.
    pub fn with_config(cfg: FeralConfig) -> Self {
        // gh#1265: FERAL enforces the budget inside its own analysis. Only the
        // monolithic backend takes it: the Schur and block backends have no
        // refusal path to latch it on.
        let solver = configure_solver(&cfg).with_max_factor_bytes(solver_budget(&cfg));
        // The pre-analysis carries the budget too, so with both set it is
        // refused at the same point as the solver's own analysis — FERAL's
        // `"factor"` check comes before the supernodal finish, whose memory
        // is what a budget most needs to stop (gh#1249's `L1_sixm1000obs`).
        let snode_params = SupernodeParams {
            max_factor_bytes: solver_budget(&cfg),
            ..supernode_params(&cfg)
        };
        let preanalysis = cfg.report_symbolic.then(|| Preanalysis {
            params: snode_params.clone(),
            state: PreanalysisState::Pending,
            last: None,
        });
        Self {
            solver,
            initialized: false,
            pivtol_changed: false,
            refactorize: false,
            refine: cfg.refine,
            increase_quality: cfg.increase_quality,
            refine_max_steps: cfg.refine_max_steps,
            refine_target: cfg.refine_target,
            x_scratch: Vec::new(),
            resid_scratch: Vec::new(),
            dim: 0,
            nonzeros: 0,
            rows_0: Vec::new(),
            cols_0: Vec::new(),
            values_staged: false,
            triplets_rejected: false,
            values: Vec::new(),
            matrix: None,
            slot: None,
            negevals: 0,
            last_singular_certified: false,
            last_match_is_noise: false,
            reused_scaling_zero_pivot_recheck: true,
            ordering: cfg.ordering,
            singular_pivot_floor: cfg.singular_pivot_floor,
            inertia_pivot_floor: cfg.inertia_pivot_floor,
            summary: LinearSolverSummary {
                solver_name: "feral".to_string(),
                ..Default::default()
            },
            sink: None,
            preanalysis,
            max_factor_bytes: cfg.max_factor_bytes,
            snode_params,
            analysis_record: None,
            #[cfg(test)]
            fast_records: 0,
        }
    }

    /// The fill-reducing ordering this backend analyses with.
    pub fn ordering(&self) -> &OrderingMethod {
        &self.ordering
    }

    /// What the gh#1249 pre-analysis predicted for the current pattern, if
    /// it is enabled and has run.
    pub fn symbolic_report(&self) -> Option<&SymbolicReport> {
        self.preanalysis.as_ref().and_then(|p| p.last.as_ref())
    }

    /// Run the gh#1249 pre-analysis if the current pattern needs one.
    /// `Some(status)` stops the factorization with that status.
    fn run_preanalysis(
        &mut self,
        interrupt: Option<&feral::Interrupt>,
    ) -> Option<ESymSolverStatus> {
        let pre = self.preanalysis.as_mut()?;
        if pre.state == PreanalysisState::Done {
            return None;
        }
        let matrix = self.matrix.as_ref()?;
        // A non-finite value is rejected by `factor` itself, with its own
        // message; MC64 preprocessing should not see one first.
        if has_non_finite(&matrix.values) {
            return None;
        }
        pre.params.interrupt = interrupt.cloned();
        let (report, verdict) = preanalysis::preanalyze(matrix, &pre.params, &self.ordering, true);
        pre.last = report;
        match verdict {
            preanalysis::Verdict::Proceed | preanalysis::Verdict::AnalysisFailed => {
                pre.state = PreanalysisState::Done;
                None
            }
            // The analysis is known, and a later call (in a later deadline
            // scope) factors without repeating it.
            preanalysis::Verdict::DeadlinePassed => {
                pre.state = PreanalysisState::Done;
                Some(ESymSolverStatus::FatalError)
            }
            // Nothing was learned: a later call analyses again.
            preanalysis::Verdict::Interrupted => Some(ESymSolverStatus::FatalError),
            preanalysis::Verdict::OverBudget {
                predicted_bytes,
                budget_bytes,
                stage,
            } => {
                self.latch_refusal(predicted_bytes, budget_bytes, stage);
                Some(ESymSolverStatus::FatalError)
            }
        }
    }

    /// gh#1249: latch and report an over-budget refusal from FERAL's own
    /// analysis (gh#1265).
    fn latch_refusal(&self, predicted_bytes: usize, budget_bytes: usize, stage: &'static str) {
        let what = if stage == "factor" {
            "a factor alone of"
        } else {
            "a peak of"
        };
        tracing::warn!(
            target: "pounce::linsol",
            predicted_bytes, budget_bytes, stage, dim = self.dim,
            ordering = %ordering_label(&self.ordering),
            "FERAL factorization refused: the {} ordering predicts {what} {}, over the \
             max_factor_bytes budget of {}. A different feral_ordering may need less \
             (POUNCE_FERAL_REPORT_SYMBOLIC=1 prints the prediction); raise \
             POUNCE_FERAL_MAX_FACTOR_BYTES to try anyway",
            ordering_label(&self.ordering),
            preanalysis::human_bytes(predicted_bytes),
            preanalysis::human_bytes(budget_bytes),
        );
        preanalysis::latch_budget_refusal(preanalysis::BudgetRefusal {
            peak_bytes: predicted_bytes,
            budget: budget_bytes as u64,
            stage,
        });
    }

    /// Install a shared summary sink. The interface updates the sink
    /// (and the internal `summary`) after every successful
    /// `factor()`. Default is no sink — calls then go only to the
    /// internal `summary`.
    pub fn with_summary_sink(mut self, sink: Arc<Mutex<LinearSolverSummary>>) -> Self {
        self.sink = Some(sink);
        self
    }

    /// Snapshot of the post-solve aggregate. Always populated (no
    /// opt-in needed for the always-on Phase A stats from feral 0.7).
    pub fn summary(&self) -> LinearSolverSummary {
        self.summary.clone()
    }

    /// Fold a single feral `FactorStats` into the running summary,
    /// then fold the same record into the shared sink if one is
    /// installed. Folding into the sink, rather than overwriting it with
    /// this instance's summary, is what keeps the totals right when two
    /// backends share one sink (see [`LinearSolverSummary::record`]).
    fn record_factor_stats(&mut self, stats: FactorStats, factor_secs: f64) {
        let record = factor_record(&self.solver, &stats, factor_secs);
        self.analysis_record = analysis_key(&self.solver).map(|k| AnalysisRecord::new(k, &record));
        self.fold_factor_record(&record);
    }

    /// Record the factorization just made (gh#965). One that reused the
    /// analysis the last full record was taken from (no analysis ran since
    /// `calls_before` was read, and the solver still holds that analysis) is
    /// recorded by [`reused_analysis_record`]; any other goes through
    /// `last_factor_stats`, as every factorization did before.
    ///
    /// Returns `Solver::min_pivot_magnitude`, a pass over every pivot, so
    /// the singularity checks that follow do not make it again.
    fn record_factor(&mut self, calls_before: usize, factor_secs: f64) -> Option<f64> {
        let min_pivot = self.solver.min_pivot_magnitude();
        let fast = self
            .analysis_record
            .as_ref()
            .filter(|a| {
                self.solver.symbolic_call_count() == calls_before
                    && analysis_key(&self.solver) == Some(a.key)
            })
            .and_then(|a| reused_analysis_record(&self.solver, a, min_pivot, factor_secs));
        match fast {
            Some(record) => {
                #[cfg(test)]
                {
                    self.fast_records += 1;
                }
                self.fold_factor_record(&record);
            }
            None => {
                if let Some(stats) = self.solver.last_factor_stats() {
                    self.record_factor_stats(stats, factor_secs);
                } else {
                    self.analysis_record = None;
                }
            }
        }
        min_pivot
    }

    fn fold_factor_record(&mut self, record: &FactorRecord) {
        self.summary.record(record);
        if let Some(sink) = self.sink.as_ref() {
            if let Ok(mut guard) = sink.lock() {
                if guard.solver_name.is_empty() {
                    guard.solver_name = self.summary.solver_name.clone();
                }
                guard.record(record);
            }
        }

        // Surface the linear-solve characteristics on the enclosing
        // `linear_solve` tracing span (pounce#71). A no-op unless that
        // span is active and declared these fields, so non-IPM callers
        // and the no-subscriber case pay nothing. Re-factorizations
        // (regularization retries) overwrite with last-wins, so the
        // span reflects the accepted factorization.
        let span = tracing::Span::current();
        span.record("n", self.dim);
        span.record("matrix_nnz", record.nnz_a);
        span.record("factor_nnz", record.nnz_l);
        span.record("inertia_neg", record.inertia.1);
        span.record("fill_ratio", record.fill_ratio);
        // Borrow rather than move: `OrderingMethod` is no longer `Copy`
        // (FERAL 0.13). FERAL's hand-written `Debug` prints the `External`
        // arm compactly as `External { len: N }`, so this stays a
        // one-liner even for a caller-supplied permutation.
        span.record("ordering", tracing::field::debug(&self.ordering));
    }

    /// Bring `matrix` up to date with the staging array, if that is where
    /// the caller put the current nonzeros. After `set_values` the matrix is
    /// already current, and there is nothing to do.
    fn refresh_staged(&mut self) -> bool {
        if self.triplets_rejected {
            return false;
        }
        // A factorization asked for before any values were supplied reads the
        // zeros of a fresh staging array.
        if self.matrix.is_none() {
            self.stage_values();
        }
        if !self.values_staged {
            return true;
        }
        let values = std::mem::take(&mut self.values);
        let ok = self.refresh_matrix(&values);
        self.values = values;
        ok
    }

    /// Allocate the staging array if there is none, and make it the source
    /// of the next factorization.
    fn stage_values(&mut self) {
        if self.values.len() != self.nonzeros as usize {
            self.values = vec![0.0; self.nonzeros as usize];
        }
        self.values_staged = true;
    }

    /// Build the CSC view of the triplet `values`, ready to hand to
    /// `feral`. The first call after an `initialize_structure` goes through
    /// [`CscMatrix::from_triplets`] and records the triplet → slot
    /// permutation; every later call replays that permutation into the
    /// retained matrix (gh#562).
    ///
    /// Returns `false` on a structurally invalid triplet set (the
    /// `from_triplets` error paths: out-of-range index, upper-triangle
    /// entry, length mismatch), leaving `self.matrix` untouched.
    fn refresh_matrix(&mut self, values: &[Number]) -> bool {
        let n = self.dim as usize;

        // Fast path: the pattern is unchanged, so `col_ptr` / `row_idx`
        // already hold the answer `from_triplets` would recompute. Zero the
        // values and scatter the caller's triplets through the cached
        // permutation. The `+=` (rather than a plain store) reproduces
        // `from_triplets`'s duplicate-summing semantics for the case where
        // several triplets share one (row, col) slot.
        if let (Some(slot), Some(matrix)) = (self.slot.as_ref(), self.matrix.as_mut()) {
            debug_assert_eq!(slot.len(), values.len());
            debug_assert_eq!(matrix.n, n);
            matrix.values.fill(0.0);
            for (&s, &v) in slot.iter().zip(values.iter()) {
                matrix.values[s as usize] += v;
            }
            // Correctness net: in debug builds redo the full rebuild and
            // check that the scatter landed on the same structure and the
            // same numbers. This is also the assertion that the pattern
            // really is immutable — a mutation of `rows_0` / `cols_0` behind
            // `initialize_structure`'s back shows up here as a `col_ptr` /
            // `row_idx` mismatch rather than as silent wrong arithmetic.
            #[cfg(debug_assertions)]
            self.assert_refill_matches_rebuild(values);
            return true;
        }

        // Hand the KKT to feral with its structure intact. Where a
        // constraint multiplier is zero (e.g. the initial point) the
        // (2,2) diagonal lands as structurally-present exact `0.0`
        // values; feral handles those explicit zeros correctly and
        // without a delayed-pivot penalty, so pounce must NOT strip
        // them — dropping them leaves the constraint columns with no
        // diagonal, which is the structurally-absent-(2,2) cascade
        // (feral#46) the strip was meant to avoid. The permutation
        // replay above inherits that property by construction: it keeps
        // every slot this build created, whatever the values do later.
        let matrix = match CscMatrix::from_triplets(n, &self.rows_0, &self.cols_0, values) {
            Ok(m) => m,
            Err(_) => return false,
        };
        self.slot = slot_map(&matrix, &self.rows_0, &self.cols_0);
        self.matrix = Some(matrix);
        // gh#1243: once the slot permutation exists, nothing in a release
        // build reads the 0-based triplets again: the fast path above scatters
        // through `slot`, and the pattern can only change through
        // `initialize_structure`, which rebuilds them. They are two `usize`
        // per KKT nonzero (≈ 0.3 GB on an 8.8 M-row LP KKT), held for the
        // whole solve. Debug builds keep them for
        // `assert_refill_matches_rebuild`, and unit tests read them.
        #[cfg(not(any(debug_assertions, test)))]
        if self.slot.is_some() {
            self.rows_0 = Vec::new();
            self.cols_0 = Vec::new();
        }
        true
    }

    /// Debug-only cross-check of the [`Self::refresh_matrix`] fast path
    /// against a fresh [`CscMatrix::from_triplets`].
    ///
    /// Values are compared with a relative tolerance rather than bit-wise:
    /// where duplicate triplets are summed, the rebuild adds them in
    /// row-sorted order and the scatter adds them in triplet order, and
    /// floating-point addition is not associative. The structure
    /// (`col_ptr`, `row_idx`) is compared exactly — that is the part the
    /// permutation is asserting.
    #[cfg(debug_assertions)]
    fn assert_refill_matches_rebuild(&self, values: &[Number]) {
        let matrix = self.matrix.as_ref().expect("fast path holds a matrix");
        let rebuilt =
            CscMatrix::from_triplets(self.dim as usize, &self.rows_0, &self.cols_0, values)
                .expect("pattern factored once already, so the triplets are structurally valid");
        assert_eq!(
            matrix.col_ptr, rebuilt.col_ptr,
            "cached CSC slot permutation is stale: col_ptr changed since \
             initialize_structure (gh#562)"
        );
        assert_eq!(
            matrix.row_idx, rebuilt.row_idx,
            "cached CSC slot permutation is stale: row_idx changed since \
             initialize_structure (gh#562)"
        );
        for (i, (&got, &want)) in matrix.values.iter().zip(rebuilt.values.iter()).enumerate() {
            if got == want || (got.is_nan() && want.is_nan()) {
                continue;
            }
            let scale = 1.0f64.max(got.abs()).max(want.abs());
            assert!(
                (got - want).abs() <= 1e-12 * scale,
                "refilled value at CSC slot {i} is {got}, rebuild says {want} (gh#562)"
            );
        }
    }

    /// Build the CSC view, factor it, and stash the
    /// strict-negative-eigenvalue count (IPOPT / MA57 `INFO(24)`
    /// convention). Rank deficiency (zero pivots) is reported as
    /// `Singular` so the outer loop routes to `perturb_for_singular`.
    fn factor(&mut self, check_neg_evals: bool, number_of_neg_evals: Index) -> ESymSolverStatus {
        self.last_match_is_noise = false;
        // The matrix is retained across calls for refinement in backsolve
        // and as the refill destination, so it is in place before the
        // factorization rather than after it — the caller may still issue
        // solves against a stale factor in some restart paths, and this
        // keeps that matrix consistent with the values just supplied
        // regardless of the factor outcome.
        if !self.refresh_staged() {
            return ESymSolverStatus::FatalError;
        }
        // gh#1249: a budget refusal earlier in this solve is terminal for all
        // of it: refuse this pattern too, without paying for its analysis.
        if self.max_factor_bytes.is_some()
            && let Some(r) = preanalysis::budget_refusal()
        {
            tracing::debug!(
                target: "pounce::linsol",
                dim = self.dim, peak_bytes = r.peak_bytes, budget = r.budget,
                "FERAL factorization refused: an earlier factorization in this solve \
                 was over max_factor_bytes"
            );
            return ESymSolverStatus::FatalError;
        }
        // gh#1265 / gh#1325: the wall-clock deadline in force stops FERAL's
        // symbolic analysis and, since feral 0.26 (feral#257), its numeric
        // factorization, each at its next safe point: a supernode boundary,
        // or a dense panel boundary inside a front. A deadline is absolute,
        // so it is installed afresh on every call.
        let interrupt = preanalysis::current_factor_deadline().map(feral::Interrupt::at);
        // gh#1249: FERAL's prediction for a new pattern, logged before the
        // numeric factor (off unless `report_symbolic` is set).
        if let Some(status) = self.run_preanalysis(interrupt.as_ref()) {
            return status;
        }
        // gh#1325: once the deadline has passed, no new factorization
        // starts. FERAL would stop it at its first poll, but only after the
        // numeric scaling (MC64 matching included) and the value permute,
        // which run before the first check. The status is the one an
        // interrupt gives; the caller's own deadline check turns it into a
        // time-limit exit.
        if preanalysis::factor_deadline_passed() {
            tracing::info!(
                target: "pounce::linsol",
                dim = self.dim,
                "FERAL factorization not started: the wall-clock deadline passed"
            );
            return ESymSolverStatus::FatalError;
        }
        self.solver.set_interrupt(interrupt);
        let matrix = self.matrix.as_ref().expect("refresh_matrix stored one");

        let t0 = std::time::Instant::now();
        let hits_before = self.solver.mc64_cache_hit_count();
        let calls_before = self.solver.symbolic_call_count();
        let mut status = self.solver.factor(matrix, None);
        // gh#1076: a zero pivot read under a *reused* MC64 scaling is
        // confirmed under the matrix's own scaling before it is reported.
        //
        // feral's value-bounded cache lets a `factor()` whose `Auto` scaling
        // resolved to MC64 reuse the scaling vector of an earlier matrix on
        // the same pattern, whenever an O(nnz) diagonal-dominance check
        // passes. The result then depends on the solve's history and not
        // only on the matrix in hand, and the two are not interchangeable:
        // on `pooling_rt2stp` (feral 0.22, arm64), 44 of the 47
        // factorizations that read one zero pivot under a reused scaling
        // read the exact inertia `(78, 72, 0)` when the same matrix was
        // factored with the same configuration and pivot threshold by a
        // solver computing its scaling afresh. Reported as `Singular`, each
        // sent the perturbation handler up the `δ_x` ladder, which cannot
        // remove a pivot that is an artefact of the scaling: it ran to
        // `max_hessian_perturbation = 1e20` six times and the base solve
        // ended `Error_In_Step_Computation` at iteration 157.
        //
        // Upstream Ipopt has no such cache — MA27/MA57 scale from the
        // values on every factorization — so this restores its verdict
        // exactly where the verdict moves the IPM. Turning the cache off
        // outright does the same, but costs a Hungarian matching on every
        // factorization: over the Vanderbei corpus it took `brainpc0` and
        // `brainpc2` past a 600 s budget they otherwise meet in about a
        // minute (that run was on a loaded machine, so the factor is loose,
        // but the direction is not). Here the extra factorization is paid
        // only on a zero pivot that came from a cache hit; timed
        // sequentially, `brainpc0..2`, `cresc132` and the `fletch*` models
        // run within 1% of before.
        if self.reused_scaling_zero_pivot_recheck
            && self.solver.mc64_cache_hit_count() > hits_before
            && matches!(status, FactorStatus::Success)
            && self.solver.inertia().is_some_and(|i| i.zero > 0)
        {
            tracing::debug!(
                target: "pounce::linsol",
                zero = self.solver.inertia().map_or(0, |i| i.zero), dim = self.dim,
                "zero pivot under a reused MC64 scaling; refactoring with a fresh one"
            );
            // Toggling the cache off drops the cached vector (and nothing
            // else); back on, the refactor below recomputes and re-caches.
            self.solver = std::mem::take(&mut self.solver)
                .with_mc64_cache(false)
                .with_mc64_cache(true);
            status = self.solver.factor(matrix, None);
        }
        let factor_secs = t0.elapsed().as_secs_f64();
        match status {
            FactorStatus::Success => {
                let min_pivot = self.record_factor(calls_before, factor_secs);
                // IPOPT / MA57 convention: `number_of_neg_evals` is the
                // count of strict negative pivots (MA57's INFO(24)). Zero
                // pivots are reported separately by signalling `Singular`,
                // which routes the outer loop to `perturb_for_singular`
                // (bumping δ_c on rank-deficient constraint rows) instead
                // of `perturb_for_wrong_inertia` (bumping δ_x). Folding
                // zero into negevals — the SSIDS bookkeeping convention —
                // is correct for spectral accounting but breaks IPOPT's
                // singularity branch on LP-shaped KKTs whose (3,3) block
                // is structurally zero. See pounce gh#52 / feral gh#54.
                let (neg, zero) = match self.solver.inertia() {
                    Some(i) => (i.negative, i.zero),
                    None => (self.solver.num_negative_eigenvalues(), 0),
                };
                self.negevals = neg as Index;
                self.last_singular_certified = false;
                if zero > 0 {
                    self.last_singular_certified = true;
                    tracing::debug!(
                        target: "pounce::linsol",
                        neg, zero, expected = number_of_neg_evals, dim = self.dim,
                        "inertia singular"
                    );
                    return ESymSolverStatus::Singular;
                }
                if check_neg_evals && self.negevals != number_of_neg_evals {
                    // pounce gh#540: a count read off a factorization whose
                    // smallest pivot sits at the working-precision floor is
                    // noise, not a measurement — on eigena2 the same
                    // factorization returns 64/58/62 negatives for the same
                    // 55 the caller wants, and LAPACK's exact count on the
                    // dumped matrices agrees with none of them. Reporting
                    // `WrongInertia` sends the IPM up the `δ_w` ladder (×8 per
                    // retry), which damps the Newton step to nothing; the
                    // perturbation that actually repairs the rank-deficient
                    // constraint Jacobian underneath is `δ_c`, which is what
                    // `Singular` reaches for. Upstream's MA27/MA57/MUMPS
                    // interfaces likewise test singularity *before* comparing
                    // the count.
                    //
                    // A pivot under the floor is necessary but not sufficient
                    // (pounce gh#1003): see [`sub_floor_count_is_noise`].
                    let floor = inertia_trust_floor(self.inertia_pivot_floor, self.dim as usize);
                    if floor > 0.0 {
                        if let Some(min_piv) = min_pivot {
                            if min_piv < floor {
                                let flagged = self.solver.factors().is_some_and(|f| {
                                    f.n_tiny() > 0 || f.n_threshold_fail_accepts() > 0
                                });
                                let (below, below_100x) =
                                    sub_floor_pivot_counts(&self.solver, floor);
                                if sub_floor_count_is_noise(
                                    self.negevals,
                                    number_of_neg_evals,
                                    flagged,
                                    below,
                                    below_100x,
                                ) {
                                    tracing::debug!(
                                        target: "pounce::linsol",
                                        got_neg = self.negevals, expected = number_of_neg_evals,
                                        min_piv, floor, flagged, below, below_100x, dim = self.dim,
                                        "inertia untrustworthy; reporting singular"
                                    );
                                    return ESymSolverStatus::Singular;
                                }
                                tracing::debug!(
                                    target: "pounce::linsol",
                                    got_neg = self.negevals, expected = number_of_neg_evals,
                                    min_piv, floor, below, below_100x, dim = self.dim,
                                    "inertia excess trusted despite sub-floor pivots"
                                );
                            }
                        }
                    }
                    tracing::debug!(
                        target: "pounce::linsol",
                        got_neg = self.negevals, expected = number_of_neg_evals, dim = self.dim,
                        min_piv = min_pivot, floor,
                        "inertia mismatch"
                    );
                    return ESymSolverStatus::WrongInertia;
                }
                // Near-singularity (MA57 CNTL(2) analog). feral's default
                // `ZeroPivotAction::ForceAccept` completes the factorization
                // and reports `Success` even on a pivot at the working-
                // precision floor. We flag `Singular` only when the smallest
                // accepted D-block pivot magnitude drops below an absolute
                // floor — the literal `CNTL(2)` quantity. A ratio test
                // `min/max` ≈ 1/κ(D) is wrong here: an interior-point KKT
                // is *designed* to become ill-conditioned as `μ→0`, so the
                // ratio collapses on healthy full-rank systems near the
                // solution. The absolute floor moves with neither `μ` nor
                // the spectral spread. See
                // `dev/research/near-singularity-signal.md` (feral) §4.
                if self.singular_pivot_floor > 0.0 {
                    if let Some(min_piv) = min_pivot {
                        if min_piv < self.singular_pivot_floor {
                            return ESymSolverStatus::Singular;
                        }
                    }
                }
                // gh#1460: the count is the one asked for, but on such a
                // factor it can be right by chance. The factor is usable, so
                // it is not refused here; the caller is told that the match
                // is no evidence and judges the step instead.
                if check_neg_evals {
                    let floor = inertia_trust_floor(self.inertia_pivot_floor, self.dim as usize);
                    if min_pivot.is_some_and(|m| m < floor) {
                        let flagged = self
                            .solver
                            .factors()
                            .is_some_and(|f| f.n_tiny() > 0 || f.n_threshold_fail_accepts() > 0);
                        let (below, below_100x) = sub_floor_pivot_counts(&self.solver, floor);
                        self.last_match_is_noise = sub_floor_count_is_noise(
                            self.negevals,
                            number_of_neg_evals,
                            flagged,
                            below,
                            below_100x,
                        );
                    }
                }
                ESymSolverStatus::Success
            }
            FactorStatus::Singular => {
                self.last_singular_certified = true;
                // No inertia was measured on this factor. Leaving the last
                // successful count in place let a caller that reads
                // `number_of_neg_evals()` after `Singular` see the previous
                // matrix's inertia as this one's (gh#1219 §3.1); `-1` is the
                // "unknown" value no real count can take.
                self.negevals = -1;
                ESymSolverStatus::Singular
            }
            FactorStatus::WrongInertia { .. } => {
                // Should not occur — we passed `None` for check_inertia.
                ESymSolverStatus::FatalError
            }
            FactorStatus::FatalError(FeralError::MemoryBudgetExceeded {
                predicted_bytes,
                budget_bytes,
                stage,
            }) => {
                self.latch_refusal(predicted_bytes, budget_bytes, stage);
                ESymSolverStatus::FatalError
            }
            // `stage` names the symbolic stage, or `numeric` / `numeric_front`
            // for the numeric factorization (feral 0.26, gh#1325). No factor is
            // stored; the cached analysis stays valid for the next call.
            FactorStatus::FatalError(FeralError::Interrupted { stage }) => {
                tracing::info!(
                    target: "pounce::linsol",
                    dim = self.dim,
                    stage,
                    "FERAL factorization interrupted ({stage}): the wall-clock deadline passed"
                );
                ESymSolverStatus::FatalError
            }
            FactorStatus::FatalError(_) => ESymSolverStatus::FatalError,
        }
    }

    fn backsolve(&mut self, nrhs: Index, rhs_vals: &mut [Number]) -> ESymSolverStatus {
        let n = self.dim as usize;
        let nrhs = nrhs as usize;
        debug_assert_eq!(rhs_vals.len(), n * nrhs);

        // feral#178 shipped the `_into` forms in 0.17.0, so the owned
        // `Vec` every entry point used to return — and the allocation
        // behind it — is gone. `x_scratch` is grown once and reused;
        // `resize` is a no-op after the first call at a given shape.
        // A non-finite right-hand side has no finite solution. feral 0.27
        // refuses it with `InvalidInput`; pounce's callers expect what they
        // got before, a non-finite answer they detect themselves (see
        // [`non_finite_solution`]).
        if rhs_vals.iter().any(|v| !v.is_finite()) {
            return non_finite_solution(rhs_vals);
        }

        self.x_scratch.resize(n * nrhs, 0.0);
        let x_out = &mut self.x_scratch[..n * nrhs];

        // See `FeralConfig::refine` and `refine_max_steps`: under the IPM
        // this inner refinement is nested inside `PdFullSpaceSolver`'s own
        // loop (gh#698, gh#710), so the budget is ours to set rather than
        // feral's to assume.
        let opts = RefineOptions::with_max_steps(self.refine_max_steps);
        // `FeralConfig::refine_target`: solve once without refinement and
        // measure, so the refined entry point is only reached on the
        // back-solves that are not already inside the caller's tolerance.
        // feral's own convergence test cannot do this — `RefineOptions`
        // has no target, only a step cap (feral#190).
        if self.refine
            && self.refine_target > 0.0
            && let Some(m) = self.matrix.as_ref()
        {
            let first = if nrhs == 1 {
                self.solver.solve_into(rhs_vals, x_out)
            } else {
                self.solver.solve_many_into(rhs_vals, nrhs, x_out)
            };
            match first {
                Err(FeralError::NumericalOverflow(_)) => return non_finite_solution(rhs_vals),
                Err(_) => return ESymSolverStatus::FatalError,
                Ok(()) => {
                    self.resid_scratch.resize(n, 0.0);
                    // Every column has to clear the target: a back-solve
                    // is one solve as far as the caller is concerned, and
                    // refinement is all-or-nothing per call.
                    let good = (0..nrhs).all(|col| {
                        let lo = col * n;
                        relative_residual(
                            m,
                            &rhs_vals[lo..lo + n],
                            &x_out[lo..lo + n],
                            &mut self.resid_scratch,
                        )
                        .is_some_and(|r| r <= self.refine_target)
                    });
                    if good {
                        rhs_vals.copy_from_slice(x_out);
                        return ESymSolverStatus::Success;
                    }
                }
            }
            // Fall through: the unrefined answer is not good enough, so
            // pay for the refined path. It redoes the initial solve
            // internally — one wasted substitution on this branch, against
            // the four-to-five passes the branch above skips entirely.
        }

        let solved = match (self.refine, self.matrix.as_ref(), nrhs == 1) {
            (true, Some(m), true) => self.solver.solve_refined_into(m, rhs_vals, x_out, opts),
            (true, Some(m), false) => self
                .solver
                .solve_many_refined_into(m, rhs_vals, nrhs, x_out, opts),
            (_, _, true) => self.solver.solve_into(rhs_vals, x_out),
            (_, _, false) => self.solver.solve_many_into(rhs_vals, nrhs, x_out),
        };
        match solved {
            Ok(()) => {
                // The copy back stays: feral makes aliasing `rhs` with
                // `x_out` unrepresentable in safe Rust, so the solve
                // cannot write through the caller's slice directly.
                rhs_vals.copy_from_slice(x_out);
                ESymSolverStatus::Success
            }
            Err(FeralError::NumericalOverflow(_)) => non_finite_solution(rhs_vals),
            Err(_) => ESymSolverStatus::FatalError,
        }
    }
}

/// The back-solve's answer when the solution leaves the double range: every
/// entry `NaN`, reported as `Success`.
///
/// feral 0.27 (feral#262) refuses such a solve with `NumericalOverflow`
/// instead of returning `inf` or `NaN` as `Success`. Mapping that to
/// `FatalError` turned a recoverable event into a hard failure for every
/// caller: the active-set QP's proximal steps on a QP whose reduced Hessian is
/// negative definite grow geometrically until they overflow, and its guard
/// (`step_inf_norm`, gh#1295) reports that as `NumericalError`. With
/// `FatalError` the whole QP solve ended in `LinearSolverFailure` before the
/// guard could see the step. The IPM's non-finite step checks are in the same
/// position. So the overflow is handed back the way those guards read it, as a
/// solution that is visibly not finite. That is not the wrong *finite* answer
/// feral#262 is about: `NaN` cannot be mistaken for a result.
///
/// Only the solve is treated this way. A factorization that overflows still
/// fails: feral stores no factor, and there is nothing to solve against.
fn non_finite_solution(rhs_vals: &mut [Number]) -> ESymSolverStatus {
    rhs_vals.fill(Number::NAN);
    ESymSolverStatus::Success
}

/// Relative residual `‖b − A·x‖₂ / ‖b‖₂` of a single solve, for the
/// [`FeralConfig::refine_target`] pre-check.
///
/// `a` holds the **lower** triangle of a symmetric matrix — that is what
/// `factor()` builds and what feral's refinement is handed — so each
/// stored entry off the diagonal contributes to two rows of the product.
///
/// `scratch` is the residual accumulator, sized `a.n` by the caller;
/// taken as a parameter so the hot path allocates nothing.
///
/// Returns `None` when `‖b‖₂` is zero (the ratio is undefined and there
/// is nothing to refine) or when any norm is not finite, which reads as
/// "cannot certify this solve" and sends the caller down the refined
/// path.
fn relative_residual(
    a: &CscMatrix,
    b: &[Number],
    x: &[Number],
    scratch: &mut [Number],
) -> Option<f64> {
    let n = a.n;
    debug_assert_eq!(b.len(), n);
    debug_assert_eq!(x.len(), n);
    scratch[..n].copy_from_slice(&b[..n]);
    for j in 0..n {
        for k in a.col_ptr[j]..a.col_ptr[j + 1] {
            let i = a.row_idx[k];
            let v = a.values[k];
            scratch[i] -= v * x[j];
            if i != j {
                scratch[j] -= v * x[i];
            }
        }
    }
    let r_norm = scratch[..n].iter().map(|v| v * v).sum::<f64>().sqrt();
    let b_norm = b.iter().map(|v| v * v).sum::<f64>().sqrt();
    if !r_norm.is_finite() || !b_norm.is_finite() || b_norm == 0.0 {
        return None;
    }
    Some(r_norm / b_norm)
}

/// Find the dependent rows of a constraint Jacobian `J` (an
/// `n_rows × n_cols` matrix given as a 1-based triplet) by
/// rank-revealing the scaled augmented system
///
/// ```text
///     M = [ s·I_n   Jᵀ ]    s = max(1, max|J|),  d = n_cols + n_rows
///         [   J     0  ]
/// ```
///
/// `M` is symmetric with `rank(M) = n_cols + rank(J)`, so it has
/// exactly `n_rows − rank(J)` singular pivots — one per dependent
/// row. Scaling the identity block by `s ≥ max|J|` keeps every
/// `x`-column's diagonal an acceptable pivot, so the singular pivots
/// fall in the `J`-row block `[n_cols, d)` and `perm[k] − n_cols` is
/// the dependent row for each singular pivot position `k`. Working off
/// the well-conditioned augmented system (rather than `JJᵀ`, whose
/// squared conditioning blurs near-dependent rows) is the standard
/// Ipopt `DetermineDependentRows` recipe.
///
/// The LU is threshold-Markowitz at feral's default `u = 0.1` (gh#1061).
/// It was Gilbert–Peierls in an AMD order with strict partial pivoting,
/// which on the step QPs of 10⁴-row NLPs filled the factor 400–1000× (26–89
/// million entries from 60–83 thousand) and took 1.7–24 s a call — the whole
/// budget of the IPM→SQP handover's step-3 QP. And it was wrong as well as
/// slow: against dense SVD of guard Jacobians captured from `brainpc2` it
/// dropped 165 rows of which 90 were dependent and still left the kept set
/// singular, and on another it dropped 2 of 3. On 660 generated
/// dynamic-optimization Jacobians with dependencies built in it was wrong on
/// about two thirds, over- and under-dropping both. Markowitz on the same
/// corpus: no under-drop, one over-drop, at 0.07–0.25 s on the captured ones.
/// `determine_dependent_rows_on_recurrence_jacobians_matches_dense_rank`
/// pins 60 more of that shape (the old probe gets 47 of them wrong).
///
/// What Markowitz gives up is the partial-pivoting argument above: it picks
/// pivot columns by fill, so a dependency's singular pivot *can* land on an
/// `x`-row, and is then skipped (an under-report). Measured, that is the
/// `u = 0.01` failure mode (0.3–15% of the corpus by size) and not
/// `u = 0.1`'s; it is the reason the threshold is not lowered for sparsity. The extra rows
/// `u = 0.1` drops on real Jacobians are rows whose singular value sits
/// below ~3·10⁻⁵ of the largest, which is the band `dep_tol` below already
/// calls dependent (a pivot scales like `σ²/s`).
///
/// Independent of any factorization state, so it is a free function: the
/// active-set QP calls it directly when its KKT backend (MA57) has no sparse
/// rank-reveal, instead of falling back to `O(k²·n)` dense Gram-Schmidt
/// (gh#1061).
///
/// **Budgeted (gh#1206 B5).** The elimination runs under
/// [`DependentRowsBudget::from_scope`]: this thread's
/// [`rank_probe_deadline`] (the active-set QP sets it from its
/// `time_limit`), a cap on the active submatrix's storage, and a work cap.
/// Past any of them it returns `FatalError` at once, with the reason in
/// [`last_probe_bailout`], and the caller is told the rank test could not run.
/// One unbudgeted call on a 1.8·10⁵-dimension augmented system ran for more
/// than 2 400 s of CPU and 11.6 GB. Why it is still an unsymmetric LU and not
/// FERAL's symmetric LDLᵀ: see the [`dependent_rows`] module doc.
pub fn determine_dependent_rows(
    n_rows: Index,
    n_cols: Index,
    irn: &[Index],
    jcn: &[Index],
    vals: &[Number],
    c_deps: &mut Vec<Index>,
) -> ESymSolverStatus {
    determine_dependent_rows_budgeted(
        n_rows,
        n_cols,
        irn,
        jcn,
        vals,
        c_deps,
        &DependentRowsBudget::from_scope(),
    )
}

/// [`determine_dependent_rows`] under an explicit `budget`. On an input it
/// finishes it flags exactly the rows the unbudgeted probe flags: the
/// elimination is the same, step for step (see [`dependent_rows`]).
pub fn determine_dependent_rows_budgeted(
    n_rows: Index,
    n_cols: Index,
    irn: &[Index],
    jcn: &[Index],
    vals: &[Number],
    c_deps: &mut Vec<Index>,
    budget: &DependentRowsBudget,
) -> ESymSolverStatus {
    use dependent_rows::ProbeError;

    dependent_rows::note_bailout(None);
    c_deps.clear();
    let n_cols_u = n_cols as usize;
    let Some((m, s)) = dependent_rows_augmented_system(n_rows, n_cols, irn, jcn, vals) else {
        return ESymSolverStatus::FatalError;
    };
    if m.m == n_cols_u {
        return ESymSolverStatus::Success; // n_rows == 0
    }
    // feral computes its singularity floor as ztol = zero_pivot_tol·max|M|
    // (= zero_pivot_tol·s, since the identity scale dominates J) and
    // perturbs singular pivots up to `abs_floor`; setting abs_floor = ztol
    // keeps a perturbed pivot at the floor so it is detectable below.
    let zero_pivot_tol = 1e-13;
    let ztol = zero_pivot_tol * s;
    // Threshold-Markowitz at feral's default `markowitz_threshold` (0.1) and
    // search cutoff: see the function doc for what this replaced and why the
    // threshold is not lower.
    let lu_defaults = feral::LuParams::default();
    let piv = match dependent_rows::markowitz_pivots(
        &m,
        lu_defaults.markowitz_threshold,
        lu_defaults.markowitz_max_search,
        zero_pivot_tol,
        ztol,
        budget,
    ) {
        Ok(p) => p,
        Err(ProbeError::Failed) => return ESymSolverStatus::FatalError,
        Err(ProbeError::OverBudget(why)) => {
            tracing::debug!(
                target: "pounce::feral",
                ?why,
                dim = m.m,
                nnz = m.nnz(),
                "dependent-row probe stopped on its budget"
            );
            dependent_rows::note_bailout(Some(why));
            return ESymSolverStatus::FatalError;
        }
    };

    // A pivot position is singular when its U diagonal sits at/below the
    // detection floor; independent pivots are O(s) ≫ this floor. The
    // s-scaling normally maps singular pivots to J-rows (perm[k] ≥
    // n_cols), but a near-zero pivot can land on an x-row (see the
    // function doc). We only collect J-row dependencies, so an x-row
    // singular pivot is skipped, and that is an under-report: the pruning
    // callers re-prune, but `factor_pinned_primal`'s masked-deficiency
    // guard reads "nothing dropped" as full rank, so it is not free.
    let dep_tol = 1e-9 * s;
    for (&r, &pv) in piv.perm.iter().zip(&piv.value) {
        if pv.abs() <= dep_tol && r >= n_cols_u {
            c_deps.push((r - n_cols_u) as Index);
        }
    }
    c_deps.sort_unstable();
    ESymSolverStatus::Success
}

/// The scaled augmented system `M = [s·I Jᵀ; J 0]` of
/// [`determine_dependent_rows`] and its scale `s`, or `None` on a malformed
/// triplet or a matrix feral rejects.
fn dependent_rows_augmented_system(
    n_rows: Index,
    n_cols: Index,
    irn: &[Index],
    jcn: &[Index],
    vals: &[Number],
) -> Option<(feral::SparseColMatrix, f64)> {
    let n_rows = n_rows as usize;
    let n_cols = n_cols as usize;
    if n_rows == 0 {
        // Nothing to factor; the caller reports "no dependent rows".
        let empty = feral::SparseColMatrix {
            m: n_cols,
            col_ptr: vec![0; n_cols + 1],
            row_idx: Vec::new(),
            values: Vec::new(),
        };
        return Some((empty, 1.0));
    }
    let nnz = vals.len();
    if irn.len() != nnz || jcn.len() != nnz {
        return None;
    }

    // Identity-block scale: dominate every J entry so the x-columns
    // pivot on their own diagonal (see method doc).
    let a_max = vals.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
    let s = a_max.max(1.0);

    // Build M column-by-column: cols[col] = list of (row, value).
    let d = n_cols + n_rows;
    let mut cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); d];
    for (c, col) in cols.iter_mut().enumerate().take(n_cols) {
        col.push((c, s)); // s·I_n on the leading x-columns
    }
    for t in 0..nnz {
        if irn[t] < 1 || jcn[t] < 1 {
            return None;
        }
        let i = (irn[t] - 1) as usize; // 0-based J row
        let c = (jcn[t] - 1) as usize; // 0-based J col
        if i >= n_rows || c >= n_cols {
            return None; // malformed triplet
        }
        let v = vals[t];
        cols[c].push((n_cols + i, v)); // J in the bottom-left block
        cols[n_cols + i].push((c, v)); // Jᵀ in the top-right block
    }
    let m = feral::SparseColMatrix::from_sparse_columns(d, &cols).ok()?;
    Some((m, s))
}

/// The probe as it was before gh#1206: the same system through
/// `feral::SparseLu::factor_markowitz`, unbudgeted. The oracle the budgeted
/// elimination is held to.
#[cfg(test)]
pub(crate) fn determine_dependent_rows_reference(
    n_rows: Index,
    n_cols: Index,
    irn: &[Index],
    jcn: &[Index],
    vals: &[Number],
    c_deps: &mut Vec<Index>,
) -> ESymSolverStatus {
    use feral::{LuParams, LuPivoting, LuScaling, LuSingularAction, SparseLu};

    c_deps.clear();
    let n_cols_u = n_cols as usize;
    let Some((m, s)) = dependent_rows_augmented_system(n_rows, n_cols, irn, jcn, vals) else {
        return ESymSolverStatus::FatalError;
    };
    if m.m == n_cols_u {
        return ESymSolverStatus::Success;
    }
    let zero_pivot_tol = 1e-13;
    let ztol = zero_pivot_tol * s;
    let params = LuParams {
        on_singular: LuSingularAction::PerturbToEps { abs_floor: ztol },
        scaling: LuScaling::None,
        zero_pivot_tol,
        pivoting: LuPivoting::Markowitz,
        ..LuParams::default()
    };
    let lu = match SparseLu::factor_markowitz(&m, params) {
        Ok(lu) => lu,
        Err(_) => return ESymSolverStatus::FatalError,
    };
    let dep_tol = 1e-9 * s;
    for (k, &r) in lu.perm().iter().enumerate() {
        if lu.u_dense(k, k).abs() <= dep_tol && r >= n_cols_u {
            c_deps.push((r - n_cols_u) as Index);
        }
    }
    c_deps.sort_unstable();
    ESymSolverStatus::Success
}

impl Default for FeralSolverInterface {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for FeralSolverInterface {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FeralSolverInterface")
            .field("dim", &self.dim)
            .field("nonzeros", &self.nonzeros)
            .field("initialized", &self.initialized)
            .field("negevals", &self.negevals)
            .finish_non_exhaustive()
    }
}

impl SparseSymLinearSolverInterface for FeralSolverInterface {
    fn multi_solve_matches_single_solve(&self, nrhs: usize) -> bool {
        nrhs <= FERAL_BITWISE_MULTI_SOLVE_MAX_NRHS
    }

    fn disable_inner_refinement(&mut self) {
        self.refine = false;
    }

    fn matrix_arrives_scaled(&mut self) {
        // An explicit strategy is the user's, or a second-opinion rung's.
        if matches!(self.solver.scaling_strategy(), ScalingStrategy::Auto) {
            self.solver = std::mem::take(&mut self.solver).with_scaling(ScalingStrategy::Identity);
        }
    }

    fn initialize_structure(
        &mut self,
        dim: Index,
        nonzeros: Index,
        ia: &[Index],
        ja: &[Index],
    ) -> ESymSolverStatus {
        assert_eq!(ia.len(), nonzeros as usize);
        assert_eq!(ja.len(), nonzeros as usize);

        // The count is invisible in the answer (results are bit-identical),
        // so this is how to tell which one a solve was given; 0 is derived.
        tracing::debug!(
            target: "pounce::linsol",
            dim, num_threads = self.solver.num_threads(),
            "FERAL thread count requested (0 = automatic)"
        );

        self.dim = dim;
        self.nonzeros = nonzeros;
        self.values = Vec::new();
        self.values_staged = false;
        self.triplets_rejected = false;

        // This is the only place the sparsity pattern can change, so it is
        // the only place the cached triplet → CSC permutation (and the
        // matrix it indexes into) has to be invalidated. The next `factor`
        // rebuilds both from scratch. gh#562.
        self.slot = None;
        self.matrix = None;
        if let Some(pre) = self.preanalysis.as_mut() {
            pre.state = PreanalysisState::Pending;
            pre.last = None;
        }

        // Convert 1-based MA57-style indices to 0-based for FERAL, and
        // canonicalize each entry to the lower triangle. MA57 accepts
        // either triangle of a symmetric COO; pounce's KKT assembly
        // takes advantage of that and emits a mix of lower- and
        // upper-triangle entries. FERAL's `CscMatrix::from_triplets`
        // documents "Entries must be lower-triangle (row >= col)" but
        // does NOT check it — upper-triangle entries get stored in the
        // CSC structure where the LDL^T factorization ignores them,
        // silently dropping them from the factored matrix.
        self.rows_0 = Vec::with_capacity(nonzeros as usize);
        self.cols_0 = Vec::with_capacity(nonzeros as usize);
        for k in 0..nonzeros as usize {
            let i = (ia[k] - 1) as usize;
            let j = (ja[k] - 1) as usize;
            if i >= j {
                self.rows_0.push(i);
                self.cols_0.push(j);
            } else {
                self.rows_0.push(j);
                self.cols_0.push(i);
            }
        }

        self.initialized = true;
        ESymSolverStatus::Success
    }

    fn values_array_mut(&mut self) -> &mut [Number] {
        debug_assert!(self.initialized);
        self.stage_values();
        self.triplets_rejected = false;
        &mut self.values
    }

    fn set_values(&mut self, vals: &[Number]) {
        debug_assert!(self.initialized);
        assert_eq!(vals.len(), self.nonzeros as usize);
        self.values = Vec::new();
        self.values_staged = false;
        self.triplets_rejected = !self.refresh_matrix(vals);
    }

    fn multi_solve(
        &mut self,
        new_matrix: bool,
        _ia: &[Index],
        _ja: &[Index],
        nrhs: Index,
        rhs_vals: &mut [Number],
        check_neg_evals: bool,
        number_of_neg_evals: Index,
    ) -> ESymSolverStatus {
        // Quality was bumped since the last factor → caller must refill
        // values and we'll re-factor. Mirrors MA57's protocol.
        if self.pivtol_changed {
            self.pivtol_changed = false;
            if !new_matrix {
                self.refactorize = true;
                return ESymSolverStatus::CallAgain;
            }
        }

        if new_matrix || self.refactorize {
            let status = self.factor(check_neg_evals, number_of_neg_evals);
            if status != ESymSolverStatus::Success {
                return status;
            }
            self.refactorize = false;
        }

        self.backsolve(nrhs, rhs_vals)
    }

    fn number_of_neg_evals(&self) -> Index {
        debug_assert!(self.initialized);
        self.negevals
    }

    fn increase_quality(&mut self) -> bool {
        // Ipopt's `IncreaseQuality` contract: when `PdFullSpaceSolver`'s
        // refinement loop stagnates it asks the backend for a better
        // factorization before falling back on `pretend_singular` and the
        // perturbation handler (`IpPDFullSpaceSolver.cpp:296`). Every
        // upstream backend that can escalate does — MA57 raises `pivtol`
        // to `min(pivtolmax, pivtol^0.75)` (`IpMa57TSolverInterface.cpp:832`),
        // and `Ma57SolverInterface::increase_quality` mirrors it.
        //
        // feral has the same ladder (scaling Identity → InfNorm, then
        // `pivot_threshold^0.75`); this hands it the rung. The earlier
        // `false` here cited the ipopt-feral shim, but that shim's own
        // comment reads "POC: no escalation" — a proof-of-concept
        // shortcut, not a design.
        //
        // Wiring it is what lets `refine` default off (as it is for every
        // other backend, upstream and here): with the escalation missing,
        // feral's unconditional inner refinement was the only thing
        // standing between a hard KKT and `RestorationFailed`, at ~4x the
        // back-solve cost. Measured on gh#590's data-scale-1e11 LP,
        // `refine = no` fails `RestorationFailed` with this returning
        // `false` and succeeds with it wired; on the 126028-dimension
        // `laptime` KKT (L-BFGS leg) the pair is 68.9s -> 18.8s against
        // MA57's 10.7s.
        // gh #850: declined unless the caller asked for it. See
        // `FeralConfig::increase_quality` and the option's own help text --
        // the rung is a *lateral* move in trajectory terms, not a monotone
        // one, and on the models where it costs a verdict it costs the whole
        // solve.
        if !self.increase_quality {
            return false;
        }
        if self.solver.increase_quality() {
            self.pivtol_changed = true;
            true
        } else {
            false
        }
    }

    fn provides_inertia(&self) -> bool {
        true
    }

    fn set_reused_scaling_zero_pivot_recheck(&mut self, on: bool) {
        self.reused_scaling_zero_pivot_recheck = on;
    }

    fn factor_nnz(&self) -> Option<usize> {
        self.summary.last_nnz_l
    }

    fn reports_factor_nnz(&self) -> bool {
        true
    }

    fn factor_flops(&self) -> Option<f64> {
        self.summary.last_factor_flops
    }

    fn predict_factor_flops(&mut self) -> Option<f64> {
        if !self.refresh_staged() {
            return None;
        }
        let matrix = self.matrix.as_ref()?;
        if has_non_finite(&matrix.values) {
            return None;
        }
        let params = SupernodeParams {
            interrupt: preanalysis::current_factor_deadline().map(feral::Interrupt::at),
            ..self.snode_params.clone()
        };
        let (report, _) = preanalysis::preanalyze(matrix, &params, &self.ordering, false);
        report.map(|r| r.work.factor_flops)
    }

    fn set_static_pivoting(&mut self, on: bool) {
        // `with_static_pivoting` is a builder; it only sets a numeric
        // parameter, so the cached symbolic analysis and scaling survive.
        let solver = std::mem::take(&mut self.solver);
        self.solver = solver.with_static_pivoting(on);
    }

    fn singularity_certified(&self) -> bool {
        self.last_singular_certified
    }

    fn inertia_match_is_noise(&self) -> bool {
        self.last_match_is_noise
    }

    fn matrix_format(&self) -> EMatrixFormat {
        EMatrixFormat::TripletFormat
    }

    fn provides_degeneracy_detection(&self) -> bool {
        true
    }

    /// See [`determine_dependent_rows`] — stateless; the free function is
    /// what backends without a rank-reveal of their own borrow (gh#1061).
    fn determine_dependent_rows(
        &mut self,
        n_rows: Index,
        n_cols: Index,
        irn: &[Index],
        jcn: &[Index],
        vals: &[Number],
        c_deps: &mut Vec<Index>,
    ) -> ESymSolverStatus {
        determine_dependent_rows(n_rows, n_cols, irn, jcn, vals, c_deps)
    }

    /// Walk feral's per-supernode `NodeFactors` to assemble the LDLᵀ
    /// factor's strict-lower nonzero pattern in *permuted*
    /// coordinates. `perm` is feral's global fill-reducing
    /// permutation (new-to-old). When `want_values` is true the
    /// per-supernode `l` block is also gathered into `l_vals` —
    /// indexed by the post-BK pivot perm so the order matches the
    /// (irn, jcn) arrays.
    ///
    /// Returns `None` before the first successful factor (`factors()`
    /// returns `None`).
    fn factor_pattern(&self, want_values: bool) -> Option<FactorPattern> {
        let factors = self.solver.factors()?;

        // Conservative upper bound on nnz_L (strict-lower): per-supernode
        //   nelim*(nelim-1)/2 + (nrow - nelim) * nelim
        // (the diagonal is excluded). Doubles as a single allocation
        // for both irn and jcn, plus l_vals when requested.
        let mut nnz_upper: usize = 0;
        for nf in &factors.node_factors {
            let ff = &nf.frontal_factors;
            let nelim = ff.nelim;
            let nrow = ff.nrow;
            let trailing = nrow.saturating_sub(nelim) * nelim;
            nnz_upper += nelim * nelim.saturating_sub(1) / 2 + trailing;
        }

        let mut l_irn: Vec<Index> = Vec::with_capacity(nnz_upper);
        let mut l_jcn: Vec<Index> = Vec::with_capacity(nnz_upper);
        let mut l_vals: Option<Vec<Number>> = if want_values {
            Some(Vec::with_capacity(nnz_upper))
        } else {
            None
        };

        for nf in &factors.node_factors {
            let ff = &nf.frontal_factors;
            let nelim = ff.nelim;
            let nrow = ff.nrow;
            // `pivot_row(i)` is the global row at pivot position i < nelim;
            // rows [nelim, nrow) are not permuted.
            let l = &ff.l;
            for j in 0..nelim {
                // Column j of L: global col index in permuted coords.
                let col_global = nf.pivot_row(j);
                let col1 = (col_global as Index) + 1;
                // Strict-lower entries: rows i in (j, nrow).
                for i in (j + 1)..nrow {
                    let row_global = if i < nelim {
                        nf.pivot_row(i)
                    } else {
                        nf.row_indices[i] as usize
                    };
                    l_irn.push((row_global as Index) + 1);
                    l_jcn.push(col1);
                    if let Some(vals) = l_vals.as_mut() {
                        vals.push(l[j * nrow + i]);
                    }
                }
            }
        }

        Some(FactorPattern {
            n: factors.n,
            perm: factors.perm.clone(),
            l_irn,
            l_jcn,
            l_vals,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every boolean env knob in this crate speaks one grammar, in both
    /// directions. `FERAL_PARALLEL` used to be the outlier: it parsed only
    /// `0|false|off`, so it was missing `no` (which feral's own C-ABI shim
    /// accepts) and had no force-*on* spelling at all — `FERAL_PARALLEL=1`
    /// silently did nothing, leaving CLI/Python/NL callers with no way to
    /// override feral's platform-derived default (feral#156), since
    /// `FeralConfig.parallel` is reachable only from the Rust API.
    #[test]
    fn parse_bool_env_accepts_the_full_grammar_both_ways() {
        for on in ["1", "on", "true", "yes"] {
            assert_eq!(parse_bool_env(Some(on)), Some(true), "on-token {on:?}");
        }
        for off in ["0", "off", "false", "no"] {
            assert_eq!(parse_bool_env(Some(off)), Some(false), "off-token {off:?}");
        }
        // Unset and unrecognized both mean "leave the default alone" — the
        // tri-state `None`, not a silent `false`.
        assert_eq!(parse_bool_env(None), None);
        for other in ["", "2", "TRUE", "yep", "off ", "disabled"] {
            assert_eq!(parse_bool_env(Some(other)), None, "unrecognized {other:?}");
        }
    }

    /// L12: the pivot-threshold env override honors the documented
    /// `POUNCE_FERAL_*` convention (`POUNCE_FERAL_PIVTOL`) and keeps the bare
    /// `FERAL_PIVTOL` only as a deprecated legacy alias. Tested on the pure
    /// `resolve_pivtol_env` helper so it never mutates the process
    /// environment (which would be a data race under the rayon-parallel
    /// solves — the same hazard fixed in L9).
    #[test]
    fn resolve_pivtol_env_honors_pounce_convention() {
        // The documented POUNCE_FERAL_* name is read (this is the bug: the
        // old code only looked at the bare FERAL_PIVTOL, so this was ignored).
        assert_eq!(resolve_pivtol_env(Some("0.3"), None), 0.3);
        // Legacy FERAL_PIVTOL is still honored when the convention var is unset.
        assert_eq!(resolve_pivtol_env(None, Some("0.4")), 0.4);
        // Both set: the convention name takes precedence over the legacy alias.
        assert_eq!(resolve_pivtol_env(Some("0.3"), Some("0.4")), 0.3);
        // Neither set: the 1e-8 default (matches FeralConfig::default).
        assert_eq!(resolve_pivtol_env(None, None), 1e-8);
        // Unparseable convention value falls through to the legacy alias...
        assert_eq!(resolve_pivtol_env(Some("garbage"), Some("0.4")), 0.4);
        // ...and, with no legacy value, to the default.
        assert_eq!(resolve_pivtol_env(Some("garbage"), None), 1e-8);
    }

    /// 2x2 SPD matrix `[[2,1],[1,3]]`. Lower-triangle 1-based triplets.
    /// Solving against (3, 4) gives x = (1, 1).
    #[test]
    fn factor_and_solve_spd_2x2() {
        let mut s = FeralSolverInterface::new();
        let irn: [Index; 3] = [1, 2, 2];
        let jcn: [Index; 3] = [1, 1, 2];

        assert_eq!(
            s.initialize_structure(2, 3, &irn, &jcn),
            ESymSolverStatus::Success
        );
        s.values_array_mut().copy_from_slice(&[2.0, 1.0, 3.0]);

        let mut rhs = [3.0, 4.0];
        assert_eq!(
            s.multi_solve(true, &irn, &jcn, 1, &mut rhs, false, 0),
            ESymSolverStatus::Success
        );
        assert!((rhs[0] - 1.0).abs() < 1e-12, "x0 = {}", rhs[0]);
        assert!((rhs[1] - 1.0).abs() < 1e-12, "x1 = {}", rhs[1]);
        assert_eq!(s.number_of_neg_evals(), 0);
        assert!(s.provides_inertia());
        assert_eq!(s.matrix_format(), EMatrixFormat::TripletFormat);
    }

    /// Factor `[[0,1],[1,0]]` (a zero diagonal forces a 2×2 pivot) through
    /// an interface, optionally with a shared sink.
    fn factor_swap_2x2(sink: Option<Arc<Mutex<LinearSolverSummary>>>) -> FeralSolverInterface {
        let mut s = FeralSolverInterface::new();
        if let Some(sink) = sink {
            s = s.with_summary_sink(sink);
        }
        let irn: [Index; 3] = [1, 2, 2];
        let jcn: [Index; 3] = [1, 1, 2];
        assert_eq!(
            s.initialize_structure(2, 3, &irn, &jcn),
            ESymSolverStatus::Success
        );
        s.values_array_mut().copy_from_slice(&[0.0, 1.0, 0.0]);
        let mut rhs = [1.0, 2.0];
        assert_eq!(
            s.multi_solve(true, &irn, &jcn, 1, &mut rhs, true, 1),
            ESymSolverStatus::Success
        );
        s
    }

    /// The Phase-0a fields are populated by a real factorization, and the
    /// 2×2 count matches the pivot the zero diagonal forces.
    #[test]
    fn summary_records_work_and_pivoting_stats() {
        let s = factor_swap_2x2(None);
        let sum = s.summary();
        assert_eq!(sum.solver_name, "feral");
        assert_eq!(sum.n_factors, 1);
        assert_eq!(sum.last_inertia, Some((1, 1, 0)));
        assert!(sum.total_factor_secs >= 0.0);
        let ordering = sum.last_ordering.as_deref().expect("ordering recorded");
        assert_ne!(ordering, "auto", "must report the resolved method");
        assert!(sum.last_n_supernodes.is_some());
        assert!(sum.last_max_front_rows.is_some());
        assert_eq!(sum.last_n_tiny, Some(0));
        assert_eq!(sum.last_delayed_cols, Some(0));
        assert!(sum.last_factor_flops.is_some_and(|f| f > 0.0));
        assert_eq!(
            sum.last_two_by_two,
            Some(1),
            "the zero-diagonal swap matrix needs one 2x2 pivot"
        );
        assert_eq!(sum.total_two_by_two, 1);
    }

    /// Two interfaces sharing one sink (the L-BFGS layout: the low-rank
    /// solver's backend and its bypass) must *sum* into it. Before the fold,
    /// each overwrote the sink with its own running summary, so the sink
    /// read `n_factors == 1` here.
    #[test]
    fn two_backends_sharing_a_sink_accumulate() {
        let sink = Arc::new(Mutex::new(LinearSolverSummary::default()));
        let a = factor_swap_2x2(Some(Arc::clone(&sink)));
        let b = factor_swap_2x2(Some(Arc::clone(&sink)));
        assert_eq!(a.summary().n_factors, 1);
        assert_eq!(b.summary().n_factors, 1);
        let shared = sink.lock().unwrap().clone();
        assert_eq!(shared.n_factors, 2);
        assert_eq!(shared.solver_name, "feral");
        assert_eq!(
            shared.total_two_by_two,
            a.summary().total_two_by_two + b.summary().total_two_by_two
        );
    }

    /// 2x2 indefinite `[[1,2],[2,1]]` — eigenvalues 3, -1.
    #[test]
    fn detects_one_negative_eigenvalue() {
        let mut s = FeralSolverInterface::new();
        let irn: [Index; 3] = [1, 2, 2];
        let jcn: [Index; 3] = [1, 1, 2];

        assert_eq!(
            s.initialize_structure(2, 3, &irn, &jcn),
            ESymSolverStatus::Success
        );
        s.values_array_mut().copy_from_slice(&[1.0, 2.0, 1.0]);

        let mut rhs = [3.0, 3.0];
        assert_eq!(
            s.multi_solve(true, &irn, &jcn, 1, &mut rhs, true, 1),
            ESymSolverStatus::Success
        );
        assert_eq!(s.number_of_neg_evals(), 1);
        assert!((rhs[0] - 1.0).abs() < 1e-12);
        assert!((rhs[1] - 1.0).abs() < 1e-12);
    }

    /// gh#1219 §3.1: a `Singular` factor must not leave the previous
    /// factor's inertia readable through `number_of_neg_evals()`.
    #[test]
    fn singular_factor_does_not_report_stale_inertia() {
        // MC64 so that a numerically empty row is left unmatched and feral
        // itself returns `FactorStatus::Singular`; under the default scaling
        // the same matrix factors `Success` with a zero pivot, which takes the
        // other arm (whose count is fresh) and would not test this one.
        let mut s = FeralSolverInterface::with_config(FeralConfig {
            scaling: ScalingStrategy::Mc64Symmetric,
            ..FeralConfig::default()
        });
        let irn: [Index; 3] = [1, 2, 2];
        let jcn: [Index; 3] = [1, 1, 2];
        assert_eq!(
            s.initialize_structure(2, 3, &irn, &jcn),
            ESymSolverStatus::Success
        );
        s.values_array_mut().copy_from_slice(&[1.0, 2.0, 1.0]);
        let mut rhs = [3.0, 3.0];
        assert_eq!(
            s.multi_solve(true, &irn, &jcn, 1, &mut rhs, true, 1),
            ESymSolverStatus::Success
        );
        assert_eq!(s.number_of_neg_evals(), 1);

        // Row 2 is numerically empty: MC64 leaves it unmatched.
        s.values_array_mut().copy_from_slice(&[1.0, 0.0, 0.0]);
        let mut rhs = [1.0, 1.0];
        let status = s.multi_solve(true, &irn, &jcn, 1, &mut rhs, false, 0);
        assert_eq!(status, ESymSolverStatus::Singular);
        assert_ne!(
            s.number_of_neg_evals(),
            1,
            "the indefinite matrix's count survived a singular refactor"
        );
    }

    /// Wrong expected inertia → `WrongInertia` (and no solve).
    #[test]
    fn check_neg_evals_mismatch_returns_wrong_inertia() {
        let mut s = FeralSolverInterface::new();
        let irn: [Index; 3] = [1, 2, 2];
        let jcn: [Index; 3] = [1, 1, 2];
        assert_eq!(
            s.initialize_structure(2, 3, &irn, &jcn),
            ESymSolverStatus::Success
        );
        s.values_array_mut().copy_from_slice(&[2.0, 1.0, 3.0]); // SPD
        let mut rhs = [3.0, 4.0];
        assert_eq!(
            s.multi_solve(true, &irn, &jcn, 1, &mut rhs, true, 1),
            ESymSolverStatus::WrongInertia
        );
    }

    /// gh#540: when the inertia count disagrees *and* the factorization's
    /// smallest pivot is at the working-precision floor, the count is noise
    /// and the factor is reported `Singular` — so the IPM raises `δ_c`
    /// (which repairs a rank-deficient constraint block) instead of walking
    /// the `δ_w` ladder against a reading that does not respond to it.
    ///
    /// `[[1, 1], [1, 1 + 2^-50]]` is positive definite by a hair: its
    /// eigenvalues are ≈ 2 and ≈ 4.4e-16, so no diagonal equilibration can
    /// lift the small one — it is near-singular, not merely badly scaled.
    ///
    /// The floor is pinned explicitly here. Since gh#592 the default is
    /// `n · eps`, and at `n = 2` that is 4.4e-16 — under this matrix's
    /// 8.9e-16 pivot, so the *default* declines to fire on it (which is
    /// the point of the dimension-aware floor and is asserted below).
    /// A 2x2 cannot exhibit a floor that scales with `n`; the routing it
    /// does pin is exercised at solver scale by the `eigena2` / `eigenb2`
    /// CLI regressions.
    #[test]
    fn untrustworthy_inertia_is_reported_singular_not_wrong() {
        let irn: [Index; 3] = [1, 2, 2];
        let jcn: [Index; 3] = [1, 1, 2];
        let vals = [1.0, 1.0, 1.0 + f64::powi(2.0, -50)];

        let mut s = FeralSolverInterface::with_config(FeralConfig {
            inertia_pivot_floor: Some(1e-12),
            ..FeralConfig::default()
        });
        assert_eq!(
            s.initialize_structure(2, 3, &irn, &jcn),
            ESymSolverStatus::Success
        );
        s.values_array_mut().copy_from_slice(&vals);
        let mut rhs = [1.0, 1.0];
        assert_eq!(
            s.multi_solve(true, &irn, &jcn, 1, &mut rhs, true, 1),
            ESymSolverStatus::Singular,
            "a count read off a pivot at the working-precision floor was \
             passed on as evidence",
        );

        // gh#592: the dimension-aware default is 2 * eps = 4.4e-16 here,
        // and this pivot (8.9e-16) clears it — so the same factorization
        // is reported `WrongInertia` under defaults. A 2x2's pivots are
        // measurable at a level a 300x300's are not, and the floor now
        // says so instead of applying a 1e-12 constant to both.
        let mut s = FeralSolverInterface::new();
        assert_eq!(
            s.initialize_structure(2, 3, &irn, &jcn),
            ESymSolverStatus::Success
        );
        s.values_array_mut().copy_from_slice(&vals);
        let mut rhs = [1.0, 1.0];
        assert_eq!(
            s.multi_solve(true, &irn, &jcn, 1, &mut rhs, true, 1),
            ESymSolverStatus::WrongInertia,
            "the n * eps floor convicted a pivot three orders of magnitude \
             above it",
        );

        // Disabling the trigger restores the pre-#540 verdict, which is what
        // makes this a routing change and not a new failure mode: the same
        // factorization is still rejected, just with the other status.
        let mut s = FeralSolverInterface::with_config(FeralConfig {
            inertia_pivot_floor: Some(0.0),
            ..FeralConfig::default()
        });
        assert_eq!(
            s.initialize_structure(2, 3, &irn, &jcn),
            ESymSolverStatus::Success
        );
        s.values_array_mut().copy_from_slice(&vals);
        let mut rhs = [1.0, 1.0];
        assert_eq!(
            s.multi_solve(true, &irn, &jcn, 1, &mut rhs, true, 1),
            ESymSolverStatus::WrongInertia
        );
    }

    /// gh#1460: a count that agrees with the caller is not refused, but it
    /// is flagged when the pivots it was read from are noise.
    #[test]
    fn a_matching_count_read_from_noise_is_flagged() {
        let irn: [Index; 3] = [1, 2, 2];
        let jcn: [Index; 3] = [1, 1, 2];
        // `near`: the matrix of the test above, positive definite by a hair.
        let near = [1.0, 1.0, 1.0 + f64::powi(2.0, -50)];
        let sound = [2.0, 1.0, 2.0];
        let flag = |floor: f64, vals: &[f64; 3], check: bool| {
            let mut s = FeralSolverInterface::with_config(FeralConfig {
                inertia_pivot_floor: Some(floor),
                ..FeralConfig::default()
            });
            assert_eq!(
                s.initialize_structure(2, 3, &irn, &jcn),
                ESymSolverStatus::Success
            );
            s.values_array_mut().copy_from_slice(vals);
            let mut rhs = [1.0, 1.0];
            assert_eq!(
                s.multi_solve(true, &irn, &jcn, 1, &mut rhs, check, 0),
                ESymSolverStatus::Success
            );
            let flagged = s.inertia_match_is_noise();
            // The flag belongs to one factorization: a sound one clears it.
            s.values_array_mut().copy_from_slice(&sound);
            assert_eq!(
                s.multi_solve(true, &irn, &jcn, 1, &mut rhs, true, 0),
                ESymSolverStatus::Success
            );
            assert!(!s.inertia_match_is_noise());
            flagged
        };
        assert!(flag(1e-12, &near, true));
        assert!(!flag(1e-12, &sound, true), "a sound factor was flagged");
        assert!(!flag(0.0, &near, true), "a zero floor disables the test");
        assert!(!flag(1e-12, &near, false), "no count was asked for");
    }

    /// gh#592: the floor the trigger consults is `n · eps`, not a
    /// constant. The option's own rationale always named `n · eps` as the
    /// level at which an equilibrated pivot loses its sign; the constant
    /// `1e-12` it shipped with corresponds to `n ≈ 4500`, so on the
    /// few-hundred-order KKTs an IPM actually factors it convicted pivots
    /// more than an order of magnitude above the noise. Explicit settings
    /// are still absolute, and `0` still disables.
    #[test]
    fn inertia_trust_floor_is_dimension_aware_unless_pinned() {
        // Auto: `n · eps`, so it tracks the matrix it is judging.
        assert_eq!(inertia_trust_floor(None, 1), f64::EPSILON);
        assert_eq!(inertia_trust_floor(None, 311), 311.0 * f64::EPSILON);
        assert!(inertia_trust_floor(None, 311) < 1e-13);
        assert!(inertia_trust_floor(None, 311) > 1e-14);
        // ...and the old constant is only right around n ≈ 4500.
        assert!((inertia_trust_floor(None, 4503) - 1e-12).abs() < 1e-14);

        // Explicit: absolute at every dimension.
        assert_eq!(inertia_trust_floor(Some(1e-12), 2), 1e-12);
        assert_eq!(inertia_trust_floor(Some(1e-12), 100_000), 1e-12);

        // Explicit zero disables the trigger (the pre-#540 routing).
        assert_eq!(inertia_trust_floor(Some(0.0), 100_000), 0.0);
    }

    /// gh#592, the mechanism, at the dimension the constant got wrong.
    ///
    /// Order 400, identity but for one diagonal entry at `2e-13`. That
    /// pivot is measured, not noise: it is more than twice `n · eps`
    /// (8.9e-14 here), and its sign is as trustworthy as the other 399.
    /// The requested count is deliberately wrong, so the trigger is
    /// consulted — and must decline, leaving `WrongInertia` and the
    /// `δ_w` ladder that answers a genuine curvature mismatch.
    ///
    /// Under the pre-#592 constant the same pivot is under `1e-12` and
    /// the factor was reported `Singular`, which spends `δ_c` on a
    /// constraint Jacobian that has full rank and then keeps it switched
    /// on. Both verdicts are asserted, so this test says which floor is
    /// in force rather than merely that some floor is.
    #[test]
    fn a_measurable_pivot_at_solver_scale_is_not_convicted_by_the_floor() {
        const N: usize = 400;
        const SMALL: f64 = 2e-13;
        assert!(
            SMALL > N as f64 * f64::EPSILON && SMALL < 1e-12,
            "the pivot must sit between the two floors for this test to \
             distinguish them",
        );

        // Identity on the first N-2 rows, then a 2x2 block
        // `[[1, 1], [1, 1 + SMALL]]` whose Schur pivot is `SMALL`. A bare
        // small *diagonal* entry would not do: equilibration lifts it back
        // to 1, which is the whole point of `feral_scaling`. This block is
        // near-singular after any diagonal scaling.
        let mut irn: Vec<Index> = (1..=(N - 2) as Index).collect();
        let mut jcn = irn.clone();
        let mut vals = vec![1.0; N - 2];
        let (a, b) = ((N - 1) as Index, N as Index);
        irn.extend_from_slice(&[a, b, b]);
        jcn.extend_from_slice(&[a, a, b]);
        vals.extend_from_slice(&[1.0, 1.0, 1.0 + SMALL]);
        let nnz = irn.len() as Index;

        // The IPM asks for one negative eigenvalue; the matrix has none,
        // so the count mismatches and the floor is consulted.
        let mut solve_with = |cfg: FeralConfig| {
            let mut s = FeralSolverInterface::with_config(cfg);
            assert_eq!(
                s.initialize_structure(N as Index, nnz, &irn, &jcn),
                ESymSolverStatus::Success
            );
            s.values_array_mut().copy_from_slice(&vals);
            let mut rhs = vec![1.0; N];
            s.multi_solve(true, &irn, &jcn, 1, &mut rhs, true, 1)
        };

        assert_eq!(
            solve_with(FeralConfig::default()),
            ESymSolverStatus::WrongInertia,
            "the n * eps floor convicted a pivot above it, so delta_c is \
             being spent on a full-rank constraint Jacobian (gh#592)",
        );
        assert_eq!(
            solve_with(FeralConfig {
                inertia_pivot_floor: Some(1e-12),
                ..FeralConfig::default()
            }),
            ESymSolverStatus::Singular,
            "the pre-#592 constant no longer reproduces the misrouting, so \
             the assertion above is no longer pinning the fix it describes",
        );
    }

    /// gh#965: a factorization that reuses the analysis is recorded without
    /// `last_factor_stats`, and the record is the one that call would give,
    /// field for field. The fixture is indefinite (a `[[0, 1], [1, 0]]` block,
    /// so 2x2 pivots), refactored on the same pattern with new values.
    #[test]
    fn a_reused_analysis_is_recorded_as_last_factor_stats_would() {
        let irn: [Index; 6] = [1, 2, 2, 3, 4, 4];
        let jcn: [Index; 6] = [1, 1, 2, 3, 3, 4];
        let mut s = FeralSolverInterface::new();
        assert_eq!(
            s.initialize_structure(4, 6, &irn, &jcn),
            ESymSolverStatus::Success
        );
        let mut solve = |s: &mut FeralSolverInterface, v: [f64; 6]| {
            s.values_array_mut().copy_from_slice(&v);
            let mut rhs = [1.0; 4];
            s.multi_solve(true, &irn, &jcn, 1, &mut rhs, false, 0)
        };
        assert_eq!(
            solve(&mut s, [0.0, 1.0, 0.0, 1.0, 1.0, 2.0]),
            ESymSolverStatus::Success
        );
        let first = s
            .analysis_record
            .clone()
            .expect("the first factorization is recorded in full");
        let calls = s.solver.symbolic_call_count();
        for v in [
            [1e-3, 2.0, -1e-3, 3.0, 1.5, 4.0],
            [0.0, -1.0, 0.0, 1.0, 1.0, 1.0 + 1e-9],
        ] {
            assert_eq!(solve(&mut s, v), ESymSolverStatus::Success);
            assert_eq!(
                s.solver.symbolic_call_count(),
                calls,
                "the pattern was re-analysed"
            );
            assert_eq!(
                analysis_key(&s.solver),
                Some(first.key),
                "the fast path was not taken"
            );
            let fast =
                reused_analysis_record(&s.solver, &first, s.solver.min_pivot_magnitude(), 0.0)
                    .expect("factored");
            let stats = s.solver.last_factor_stats().expect("factored");
            assert!(stats.pattern_reused);
            let full = factor_record(&s.solver, &stats, 0.0);
            assert_eq!(format!("{fast:?}"), format!("{full:?}"));
            assert_eq!(
                fast.two_by_two,
                Some(1),
                "the fixture is meant to take a 2x2 pivot"
            );
        }
        assert_eq!(s.summary.n_factors, 3);
        assert_eq!(s.summary.n_pattern_reuse, 2);
        assert_eq!(
            s.fast_records, 2,
            "record_factor did not take the fast path on the refactorizations"
        );
    }

    /// Factor two decoupled 2x2 blocks `[[1, 1], [1, 1 + t]]` — whose pivots
    /// are `1` and `t` — against an expected count of zero negatives, with
    /// the trust floor pinned at `1e-12`. Returns the verdict and the
    /// sub-floor census of the factor it was read from.
    fn verdict_on_two_blocks(t0: f64, t1: f64) -> (ESymSolverStatus, (usize, usize)) {
        let irn: [Index; 6] = [1, 2, 2, 3, 4, 4];
        let jcn: [Index; 6] = [1, 1, 2, 3, 3, 4];
        let mut s = FeralSolverInterface::with_config(FeralConfig {
            inertia_pivot_floor: Some(1e-12),
            ..FeralConfig::default()
        });
        assert_eq!(
            s.initialize_structure(4, 6, &irn, &jcn),
            ESymSolverStatus::Success
        );
        s.values_array_mut()
            .copy_from_slice(&[1.0, 1.0, 1.0 + t0, 1.0, 1.0, 1.0 + t1]);
        let mut rhs = [1.0; 4];
        let status = s.multi_solve(true, &irn, &jcn, 1, &mut rhs, true, 0);
        let stats = s.solver.last_factor_stats().expect("factored");
        assert_eq!(
            (stats.n_tiny, stats.n_threshold_fail_accepts),
            (0, 0),
            "fixture meant to be a clean factor was flagged by feral"
        );
        (status, sub_floor_pivot_counts(&s.solver, 1e-12))
    }

    /// gh#1003: one surplus negative pivot under the floor, with a second
    /// small pivot just above it, is the column25 shape — an excess count
    /// on a clean factor whose small pivots grade into the spectrum. `δ_c`
    /// can only add negatives, so it cannot repair this; the verdict must
    /// stay `WrongInertia`.
    #[test]
    fn a_graded_excess_count_is_trusted() {
        let (status, census) = verdict_on_two_blocks(-1e-13, 5e-12);
        assert_eq!(
            census,
            (1, 2),
            "fixture no longer reaches the graded branch"
        );
        assert_eq!(
            status,
            ESymSolverStatus::WrongInertia,
            "a surplus negative was rerouted to δ_c, which cannot remove it",
        );
    }

    /// gh#540 / eigenb2: the same surplus negative, but nothing between the
    /// floor and `100 · floor` — an isolated cluster, i.e. numerical rank
    /// deficiency. Its sign is rounding and the count is noise.
    #[test]
    fn an_isolated_sub_floor_cluster_is_noise() {
        let (status, census) = verdict_on_two_blocks(-1e-13, 1.0);
        assert_eq!(
            census,
            (1, 1),
            "fixture no longer reaches the isolated branch"
        );
        assert_eq!(status, ESymSolverStatus::Singular);
    }

    /// The branch table itself, including the feral-flagged branch that a
    /// small hand-built matrix cannot be made to reach.
    #[test]
    fn sub_floor_count_is_noise_branches() {
        // Deficit: δ_c raises the count, so it is the remedy regardless.
        assert!(sub_floor_count_is_noise(1, 2, false, 1, 9));
        // Flagged factor: some pivot's sign is not a measurement.
        assert!(sub_floor_count_is_noise(3, 2, true, 1, 9));
        // Isolated cluster.
        assert!(sub_floor_count_is_noise(3, 2, false, 4, 4));
        // Excess, clean, graded: the count is trusted.
        assert!(!sub_floor_count_is_noise(3, 2, false, 1, 9));
    }

    /// ...and a healthy factor with a mismatching count keeps reporting
    /// `WrongInertia`: the floor must not swallow the ordinary
    /// negative-curvature signal the `δ_w` ladder exists to answer.
    /// `[[2, 1], [1, 3]]` is SPD with pivots ≈ 2 and 2.5.
    #[test]
    fn well_conditioned_inertia_mismatch_still_reports_wrong_inertia() {
        let mut s = FeralSolverInterface::new();
        let irn: [Index; 3] = [1, 2, 2];
        let jcn: [Index; 3] = [1, 1, 2];
        assert_eq!(
            s.initialize_structure(2, 3, &irn, &jcn),
            ESymSolverStatus::Success
        );
        s.values_array_mut().copy_from_slice(&[2.0, 1.0, 3.0]);
        let mut rhs = [3.0, 4.0];
        assert_eq!(
            s.multi_solve(true, &irn, &jcn, 1, &mut rhs, true, 1),
            ESymSolverStatus::WrongInertia
        );
    }

    /// The W=0 saddle-point shape, unregularized: feral reports the
    /// inertia correctly, flags a wrong count, and calls a structurally
    /// singular system singular rather than inventing a count.
    ///
    /// This is the structure review item M3 was concerned about — the
    /// least-squares multiplier system `[A Bᵀ; B 0]` with a
    /// structurally-zero `(2,2)` block and `δ = 0` — and the reason it
    /// is pinned here is #688, which removed M3's blanket `1e-8`
    /// perturbation from the `recalc_y` caller. M3's justification was
    /// that feral mis-reports the inertia of exactly this shape (0
    /// negatives on `nuffield2_trap` against a true `n_c + n_d`). That
    /// matrix is not in this repo, so the claim cannot be reproduced
    /// directly; what can be established is the well-conditioned case,
    /// which is where a defect would be unambiguous.
    ///
    /// `[[1,0,1],[0,1,1],[1,1,0]]`: `A = I` (SPD, n=2), `B = [1 1]`
    /// (full row rank, m=1). Saddle-point inertia theory gives exactly
    /// `n` positive and `m` negative, so the true negative count is 1.
    /// Eigenvalues are 1, 2 and −1 — no pivot anywhere near the
    /// working-precision floor, so the count is a measurement rather
    /// than noise, and `inertia_trust_floor` has nothing to say about
    /// it.
    ///
    /// A failure here would mean feral cannot count the inertia of a
    /// healthy saddle-point system, which would be a defect worth its
    /// own issue. It passes, which is evidence the other way: whatever
    /// M3 saw was on a factorization whose pivots had lost their sign,
    /// the case gh#540 and gh#592 addressed at source by routing to
    /// `Singular` and `δ_c`.
    #[test]
    fn saddle_point_inertia_is_correct_without_regularization() {
        let mut s = FeralSolverInterface::new();
        let irn: [Index; 5] = [1, 2, 3, 3, 3];
        let jcn: [Index; 5] = [1, 2, 1, 2, 3];
        assert_eq!(
            s.initialize_structure(3, 5, &irn, &jcn),
            ESymSolverStatus::Success
        );
        s.values_array_mut()
            .copy_from_slice(&[1.0, 1.0, 1.0, 1.0, 0.0]);
        let mut rhs = [1.0, 1.0, 1.0];
        assert_eq!(
            s.multi_solve(true, &irn, &jcn, 1, &mut rhs, true, 1),
            ESymSolverStatus::Success,
            "feral disagreed with the true saddle-point inertia (n=2, m=1) \
             on a well-conditioned system — that would be a real defect",
        );

        // The check is live, not vacuously passing.
        let mut s2 = FeralSolverInterface::new();
        assert_eq!(
            s2.initialize_structure(3, 5, &irn, &jcn),
            ESymSolverStatus::Success
        );
        s2.values_array_mut()
            .copy_from_slice(&[1.0, 1.0, 1.0, 1.0, 0.0]);
        let mut rhs2 = [1.0, 1.0, 1.0];
        assert_eq!(
            s2.multi_solve(true, &irn, &jcn, 1, &mut rhs2, true, 2),
            ESymSolverStatus::WrongInertia,
        );

        // And a structurally singular system is called singular rather
        // than answered with a fabricated count.
        let mut s3 = FeralSolverInterface::new();
        let irn3: [Index; 3] = [1, 2, 3];
        let jcn3: [Index; 3] = [1, 2, 3];
        assert_eq!(
            s3.initialize_structure(3, 3, &irn3, &jcn3),
            ESymSolverStatus::Success
        );
        s3.values_array_mut().copy_from_slice(&[1.0, 1.0, 0.0]);
        let mut rhs3 = [1.0, 1.0, 1.0];
        assert_eq!(
            s3.multi_solve(true, &irn3, &jcn3, 1, &mut rhs3, true, 1),
            ESymSolverStatus::Singular,
        );
    }

    /// `increase_quality` then resolve with `new_matrix=false`
    /// returns `CallAgain`; refilling values and retrying succeeds.
    #[test]
    fn increase_quality_then_resolve_triggers_call_again() {
        let mut s = FeralSolverInterface::new();
        let irn: [Index; 3] = [1, 2, 2];
        let jcn: [Index; 3] = [1, 1, 2];
        assert_eq!(
            s.initialize_structure(2, 3, &irn, &jcn),
            ESymSolverStatus::Success
        );
        s.values_array_mut().copy_from_slice(&[2.0, 1.0, 3.0]);
        let mut rhs = [3.0, 4.0];
        assert_eq!(
            s.multi_solve(true, &irn, &jcn, 1, &mut rhs, false, 0),
            ESymSolverStatus::Success
        );

        if s.increase_quality() {
            // Quality bumped; new_matrix=false → CallAgain.
            let mut rhs = [3.0, 4.0];
            assert_eq!(
                s.multi_solve(false, &irn, &jcn, 1, &mut rhs, false, 0),
                ESymSolverStatus::CallAgain
            );
            // Refill values and retry.
            s.values_array_mut().copy_from_slice(&[2.0, 1.0, 3.0]);
            let mut rhs = [3.0, 4.0];
            assert_eq!(
                s.multi_solve(false, &irn, &jcn, 1, &mut rhs, false, 0),
                ESymSolverStatus::Success
            );
            assert!((rhs[0] - 1.0).abs() < 1e-12);
            assert!((rhs[1] - 1.0).abs() < 1e-12);
        }
    }

    /// Issue #79: the first-class per-backend `parallel` toggle builds a
    /// serial factor without touching any global state, and its result is
    /// bit-identical to the parallel driver (feral guarantees parity).
    #[test]
    fn per_backend_parallel_toggle_serial_matches_parallel() {
        let irn: [Index; 3] = [1, 2, 2];
        let jcn: [Index; 3] = [1, 1, 2];
        let solve = |mut s: FeralSolverInterface| -> [f64; 2] {
            assert_eq!(
                s.initialize_structure(2, 3, &irn, &jcn),
                ESymSolverStatus::Success
            );
            s.values_array_mut().copy_from_slice(&[2.0, 1.0, 3.0]);
            let mut rhs = [3.0, 4.0];
            assert_eq!(
                s.multi_solve(true, &irn, &jcn, 1, &mut rhs, false, 0),
                ESymSolverStatus::Success
            );
            rhs
        };
        let par = solve(FeralSolverInterface::with_config(FeralConfig {
            parallel: Some(true),
            ..FeralConfig::default()
        }));
        let ser = solve(FeralSolverInterface::serial());
        // [[2,1],[1,3]] x = [3,4] ⇒ x = [1, 1], same both ways.
        assert!((par[0] - 1.0).abs() < 1e-12 && (par[1] - 1.0).abs() < 1e-12);
        assert_eq!(
            par, ser,
            "serial and parallel factors must agree bit-for-bit"
        );
    }

    /// gh#965: the count reaches feral's `Solver` from the config, and
    /// `with_num_threads` overrides it only when given one.
    #[test]
    fn num_threads_reaches_the_solver() {
        let build = |num_threads| {
            FeralSolverInterface::with_config(FeralConfig {
                num_threads,
                ..FeralConfig::default()
            })
        };
        assert_eq!(build(None).solver.num_threads(), 0);
        assert_eq!(build(Some(3)).solver.num_threads(), 3);
        let count = |s: FeralSolverInterface, n| s.with_num_threads(n).solver.num_threads();
        assert_eq!(count(build(Some(3)), None), 3);
        assert_eq!(count(build(Some(3)), Some(2)), 2);
        // An explicit 0 goes back to deriving the count.
        assert_eq!(count(build(Some(3)), Some(0)), 0);
    }

    /// Pounce emits some symmetric entries as upper-triangle
    /// `(i, j)` with `i < j` because MA57 accepts either half. The
    /// FERAL wrapper must canonicalize to lower triangle (row >= col)
    /// before handing entries to `CscMatrix::from_triplets`, which
    /// silently drops upper-triangle entries during LDL^T. A regression
    /// in this canonicalization would corrupt residuals and inertia
    /// (see jkitchin/feral#6).
    #[test]
    fn upper_triangle_entries_are_canonicalized() {
        let mut s = FeralSolverInterface::new();
        // Same matrix as `factor_and_solve_spd_2x2`, but the (2,1)
        // off-diagonal is given as upper-triangle (1,2).
        let irn: [Index; 3] = [1, 1, 2];
        let jcn: [Index; 3] = [1, 2, 2];
        s.initialize_structure(2, 3, &irn, &jcn);
        s.values_array_mut().copy_from_slice(&[2.0, 1.0, 3.0]);

        let mut rhs = [3.0, 4.0];
        assert_eq!(
            s.multi_solve(true, &irn, &jcn, 1, &mut rhs, false, 0),
            ESymSolverStatus::Success
        );
        assert!((rhs[0] - 1.0).abs() < 1e-12, "x0 = {}", rhs[0]);
        assert!((rhs[1] - 1.0).abs() < 1e-12, "x1 = {}", rhs[1]);
    }

    /// `factor_pattern` returns the L sparsity (strict-lower) after a
    /// successful factor. For the SPD 2x2 above, L has exactly one
    /// strict-lower entry (the single off-diagonal), and `perm` is a
    /// permutation of `0..n`.
    #[test]
    fn factor_pattern_returns_l_after_factor() {
        let mut s = FeralSolverInterface::new();
        let irn: [Index; 3] = [1, 2, 2];
        let jcn: [Index; 3] = [1, 1, 2];
        s.initialize_structure(2, 3, &irn, &jcn);
        s.values_array_mut().copy_from_slice(&[2.0, 1.0, 3.0]);
        let mut rhs = [3.0, 4.0];
        s.multi_solve(true, &irn, &jcn, 1, &mut rhs, false, 0);

        // Pattern-only.
        let pat = s.factor_pattern(false).expect("factors present");
        assert_eq!(pat.n, 2);
        assert_eq!(pat.perm.len(), 2);
        assert!(pat.perm.contains(&0) && pat.perm.contains(&1));
        assert_eq!(pat.l_irn.len(), 1, "L strict-lower nnz = 1 for SPD 2x2");
        assert_eq!(pat.l_jcn.len(), 1);
        assert!(pat.l_vals.is_none(), "values not requested");

        // With values.
        let pat = s.factor_pattern(true).expect("factors present");
        let vals = pat.l_vals.as_ref().expect("values requested");
        assert_eq!(vals.len(), pat.l_irn.len());
        // The single strict-lower L entry should be finite.
        assert!(vals[0].is_finite());
    }

    /// The exported L belongs to the rows its front pivoted on. With `L` taken
    /// from the export, `L^-1 A L^-T` must be the block diagonal `D`: at most
    /// one off-diagonal per row, from a 2x2 pivot. The 2x2 matrix above never
    /// permutes a front, so it cannot see a row read at the wrong position.
    #[test]
    fn factor_pattern_follows_the_pivot_order_inside_a_front() {
        const N: usize = 6;
        // Dense and indefinite, with diagonals too small to pivot on first.
        let mut a = [[0.0f64; N]; N];
        let (mut irn, mut jcn, mut vals) = (vec![], vec![], vec![]);
        for i in 0..N {
            for j in 0..=i {
                let v = if i == j {
                    [1e-9, 0.0, 5.0, -1e-9, 7.0, -3.0][i]
                } else {
                    1.0 + ((3 * i + 5 * j) % 7) as f64
                };
                a[i][j] = v;
                a[j][i] = v;
                irn.push(i as Index + 1);
                jcn.push(j as Index + 1);
                vals.push(v);
            }
        }
        let mut s = FeralSolverInterface::with_config(FeralConfig {
            scaling: ScalingStrategy::Identity,
            ..FeralConfig::default()
        });
        s.initialize_structure(N as Index, irn.len() as Index, &irn, &jcn);
        s.values_array_mut().copy_from_slice(&vals);
        let mut rhs = [1.0; N];
        assert_eq!(
            s.multi_solve(true, &irn, &jcn, 1, &mut rhs, false, 0),
            ESymSolverStatus::Success
        );
        let permuted = s.solver.factors().unwrap().node_factors.iter().any(|nf| {
            let ff = &nf.frontal_factors;
            (0..ff.nelim).any(|i| ff.perm[i] as usize != i)
        });
        assert!(permuted, "the fixture must permute a front");

        let pat = s.factor_pattern(true).expect("factors present");
        let perm: Vec<usize> = pat.perm.iter().map(|&p| p as usize).collect();
        let mut l = [[0.0f64; N]; N];
        for (i, row) in l.iter_mut().enumerate() {
            row[i] = 1.0;
        }
        let l_vals = pat.l_vals.as_ref().unwrap();
        for ((&i, &j), &v) in pat.l_irn.iter().zip(&pat.l_jcn).zip(l_vals) {
            l[i as usize - 1][j as usize - 1] = v;
        }
        // Solve L X = B by elimination with row swaps: in these coordinates L
        // is a permuted triangle, not a triangle.
        let solve = |b: [[f64; N]; N]| {
            let (mut m, mut x) = (l, b);
            for c in 0..N {
                let p = (c..N)
                    .max_by(|&i, &k| m[i][c].abs().total_cmp(&m[k][c].abs()))
                    .unwrap();
                m.swap(c, p);
                x.swap(c, p);
                for r in (0..N).filter(|&r| r != c) {
                    let f = m[r][c] / m[c][c];
                    for k in 0..N {
                        m[r][k] -= f * m[c][k];
                        x[r][k] -= f * x[c][k];
                    }
                }
            }
            for r in 0..N {
                for k in 0..N {
                    x[r][k] /= m[r][r];
                }
            }
            x
        };
        let transpose =
            |b: [[f64; N]; N]| std::array::from_fn(|i| std::array::from_fn(|j| b[j][i]));
        let ap = std::array::from_fn(|i| std::array::from_fn(|j| a[perm[i]][perm[j]]));
        let d = solve(transpose(solve(ap)));
        for (i, row) in d.iter().enumerate() {
            let off = (0..N).filter(|&j| j != i && row[j].abs() > 1e-9).count();
            assert!(off <= 1, "row {i} of L^-1 A L^-T is not from D: {row:?}");
        }
    }

    /// Before any factor, `factor_pattern` returns `None`.
    #[test]
    fn factor_pattern_none_before_factor() {
        let s = FeralSolverInterface::new();
        assert!(s.factor_pattern(false).is_none());
        assert!(s.factor_pattern(true).is_none());
    }

    /// Two-RHS solve via `solve_many`.
    #[test]
    fn multi_rhs_solve() {
        let mut s = FeralSolverInterface::new();
        let irn: [Index; 3] = [1, 2, 2];
        let jcn: [Index; 3] = [1, 1, 2];
        assert_eq!(
            s.initialize_structure(2, 3, &irn, &jcn),
            ESymSolverStatus::Success
        );
        s.values_array_mut().copy_from_slice(&[2.0, 1.0, 3.0]);

        // Column 1: A x = (3, 4) → x = (1, 1)
        // Column 2: A x = (4, 5) → x = (7/5, 6/5)
        let mut rhs = [3.0, 4.0, 4.0, 5.0];
        assert_eq!(
            s.multi_solve(true, &irn, &jcn, 2, &mut rhs, false, 0),
            ESymSolverStatus::Success
        );
        assert!((rhs[0] - 1.0).abs() < 1e-10);
        assert!((rhs[1] - 1.0).abs() < 1e-10);
        assert!((rhs[2] - 7.0 / 5.0).abs() < 1e-10);
        assert!((rhs[3] - 6.0 / 5.0).abs() < 1e-10);
    }

    /// `parse_scaling_strategy` accepts every documented tag (in either
    /// case / with aliases) and rejects unknown ones. `external` is not
    /// reachable from a string tag (it carries a vector).
    #[test]
    fn parse_scaling_strategy_accepts_documented_tags() {
        use ScalingStrategy::*;
        let cases: &[(&str, ScalingStrategy)] = &[
            ("auto", Auto),
            ("AUTO", Auto),
            ("infnorm", InfNorm),
            ("inf_norm", InfNorm),
            ("inf", InfNorm),
            ("mc64", Mc64Symmetric),
            ("MC64", Mc64Symmetric),
            ("mc64symmetric", Mc64Symmetric),
            ("mc64_symmetric", Mc64Symmetric),
            ("identity", Identity),
            ("none", Identity),
        ];
        for (tag, expected) in cases {
            assert_eq!(
                parse_scaling_strategy(tag),
                Some(expected.clone()),
                "tag {tag:?} should parse"
            );
        }
        assert_eq!(parse_scaling_strategy("external"), None);
        assert_eq!(parse_scaling_strategy("not_a_strategy"), None);
        assert_eq!(parse_scaling_strategy(""), None);
    }

    /// The pounce default is FERAL's default — `ScalingStrategy::Auto` —
    /// so behaviour is unchanged when the option is left unset.
    #[test]
    fn default_scaling_is_auto() {
        assert_eq!(FeralConfig::default().scaling, ScalingStrategy::Auto);
    }

    /// FERAL 0.28 turned `merge_zero_fill` on by default, and it stays off here
    /// (see [`supernode_params`]). The second assertion says when this can be revisited:
    /// if FERAL's own default goes back to off, the override is redundant.
    #[test]
    fn the_zero_fill_merge_rule_stays_off() {
        assert!(!supernode_params(&FeralConfig::default()).merge_zero_fill);
        assert!(SupernodeParams::default().merge_zero_fill);
    }

    /// Only the automatic choice gives way to a matrix the caller scaled.
    #[test]
    fn a_scaled_matrix_replaces_only_automatic_scaling() {
        for (asked, runs) in [
            (ScalingStrategy::Auto, ScalingStrategy::Identity),
            (ScalingStrategy::InfNorm, ScalingStrategy::InfNorm),
            (
                ScalingStrategy::Mc64Symmetric,
                ScalingStrategy::Mc64Symmetric,
            ),
        ] {
            let mut s = FeralSolverInterface::with_config(FeralConfig {
                scaling: asked,
                ..FeralConfig::default()
            });
            s.matrix_arrives_scaled();
            assert_eq!(s.solver.scaling_strategy(), &runs);
        }
    }

    /// `with_config` actually propagates the configured scaling strategy
    /// into the underlying FERAL solver (and each variant still
    /// constructs + factors a tiny SPD system).
    #[test]
    fn every_scaling_propagates_and_factors() {
        use ScalingStrategy::*;
        for strategy in [Auto, InfNorm, Mc64Symmetric, Identity] {
            let cfg = FeralConfig {
                scaling: strategy.clone(),
                ..FeralConfig::default()
            };
            let mut s = FeralSolverInterface::with_config(cfg);
            assert_eq!(
                s.solver.scaling_strategy(),
                &strategy,
                "configured strategy should reach the solver for {strategy:?}"
            );
            let irn: [Index; 3] = [1, 2, 2];
            let jcn: [Index; 3] = [1, 1, 2];
            assert_eq!(
                s.initialize_structure(2, 3, &irn, &jcn),
                ESymSolverStatus::Success,
                "structure init for {strategy:?}"
            );
            s.values_array_mut().copy_from_slice(&[2.0, 1.0, 3.0]);
            let mut rhs = [3.0, 4.0];
            assert_eq!(
                s.multi_solve(true, &irn, &jcn, 1, &mut rhs, false, 0),
                ESymSolverStatus::Success,
                "solve for {strategy:?}"
            );
            assert!((rhs[0] - 1.0).abs() < 1e-10, "x0 for {strategy:?}");
            assert!((rhs[1] - 1.0).abs() < 1e-10, "x1 for {strategy:?}");
        }
    }

    /// Every branch of the convex-IPM rule: on only when the tolerance is
    /// loose enough *and* the free columns are few; an explicit setting wins
    /// both ways; the boundaries are inclusive.
    #[test]
    fn convex_ipm_static_pivoting_rule() {
        let f = convex_ipm_static_pivoting;
        assert_eq!(f(None, 1e-8, 0.0), Some(true));
        assert_eq!(
            f(None, STATIC_PIVOT_MIN_TOL, STATIC_PIVOT_MAX_FREE_FRACTION),
            Some(true)
        );
        // tol tighter than the default 1e-8: delayed pivoting.
        assert_eq!(f(None, 1e-9, 0.0), None);
        assert_eq!(f(None, 1e-12, 0.0), None);
        // DC-OPF-like: most columns free → delayed pivoting.
        assert_eq!(f(None, 1e-8, 0.887), None);
        assert_eq!(f(None, 1e-8, 0.0101), None);
        // Explicit setting wins in both directions.
        assert_eq!(f(Some(false), 1e-8, 0.0), Some(false));
        assert_eq!(f(Some(true), 1e-12, 0.9), Some(true));
    }

    /// The pounce default leaves static pivoting unset (`None`), so the
    /// backend inherits feral's SSIDS-style delayed-pivot default and the
    /// numeric path is unchanged unless a caller opts in.
    #[test]
    fn default_static_pivoting_is_none() {
        assert_eq!(FeralConfig::default().static_pivoting, None);
    }

    /// Both explicit static-pivoting settings still construct, factor, and
    /// solve a tiny SPD system exactly — the `with_static_pivoting` builder
    /// call is wired through `configure_solver` and does not break solving.
    /// (feral exposes no public getter for `allow_delayed_pivots`, so the
    /// propagation is exercised through an end-to-end solve rather than a
    /// state assertion.)
    #[test]
    fn static_pivoting_settings_propagate_and_factor() {
        for on in [true, false] {
            let cfg = FeralConfig {
                static_pivoting: Some(on),
                ..FeralConfig::default()
            };
            let mut s = FeralSolverInterface::with_config(cfg);
            let irn: [Index; 3] = [1, 2, 2];
            let jcn: [Index; 3] = [1, 1, 2];
            assert_eq!(
                s.initialize_structure(2, 3, &irn, &jcn),
                ESymSolverStatus::Success,
                "structure init for static_pivoting={on}"
            );
            s.values_array_mut().copy_from_slice(&[2.0, 1.0, 3.0]);
            let mut rhs = [3.0, 4.0];
            assert_eq!(
                s.multi_solve(true, &irn, &jcn, 1, &mut rhs, false, 0),
                ESymSolverStatus::Success,
                "solve for static_pivoting={on}"
            );
            assert!((rhs[0] - 1.0).abs() < 1e-10, "x0 for static_pivoting={on}");
            assert!((rhs[1] - 1.0).abs() < 1e-10, "x1 for static_pivoting={on}");
        }
    }

    /// `parse_ordering_method` accepts every documented tag (in either
    /// case) and rejects unknown ones.
    #[test]
    fn parse_ordering_method_accepts_documented_tags() {
        use OrderingMethod::*;
        let cases: &[(&str, OrderingMethod)] = &[
            ("auto", Auto),
            ("AUTO", Auto),
            ("auto_race", AutoRace),
            ("autorace", AutoRace),
            ("race", AutoRace),
            ("amd", Amd),
            ("AMD", Amd),
            ("amf", Amf),
            ("metis", MetisND),
            ("metis_nd", MetisND),
            ("MetisND", MetisND),
            ("scotch", ScotchND),
            ("kahip", KahipND),
        ];
        for (tag, expected) in cases {
            assert_eq!(
                parse_ordering_method(tag),
                Some(expected.clone()),
                "tag {tag:?} should parse"
            );
        }
        assert_eq!(parse_ordering_method("not_a_method"), None);
        assert_eq!(parse_ordering_method(""), None);
    }

    #[test]
    fn parse_ordering_preprocess_accepts_documented_tags() {
        use OrderingPreprocess::*;
        for (tag, expected) in [
            ("auto", Auto),
            ("none", None),
            ("NONE", None),
            ("ldlt_compress", LdltCompress),
            ("ldlt-compress", LdltCompress),
            ("compress", LdltCompress),
        ] {
            assert_eq!(parse_ordering_preprocess(tag), Some(expected), "{tag:?}");
        }
        assert_eq!(parse_ordering_preprocess("mc64"), Option::None);
    }

    #[test]
    fn parse_early_assembly_accepts_documented_tags() {
        for (tag, expected) in [
            ("auto", EarlyAssembly::Auto),
            ("off", EarlyAssembly::Off),
            ("OFF", EarlyAssembly::Off),
            ("wide_parents", EarlyAssembly::WideParents),
            ("wide-parents", EarlyAssembly::WideParents),
        ] {
            assert_eq!(parse_early_assembly(tag), Some(expected), "{tag:?}");
        }
        assert_eq!(parse_early_assembly("always"), None);
    }

    /// A forced preprocessing choice reaches FERAL and is what the summary
    /// reports back; `Auto` reports the concrete choice it resolved to.
    #[test]
    fn ordering_preprocess_setting_reaches_the_factorization() {
        for (setting, expect) in [
            (OrderingPreprocess::None, Some("none")),
            (OrderingPreprocess::LdltCompress, Some("ldlt_compress")),
            (OrderingPreprocess::Auto, Option::None),
        ] {
            let mut s = FeralSolverInterface::with_config(FeralConfig {
                ordering_preprocess: setting,
                ..FeralConfig::default()
            });
            let irn: [Index; 3] = [1, 2, 2];
            let jcn: [Index; 3] = [1, 1, 2];
            assert_eq!(
                s.initialize_structure(2, 3, &irn, &jcn),
                ESymSolverStatus::Success
            );
            s.values_array_mut().copy_from_slice(&[0.0, 1.0, 0.0]);
            let mut rhs = [1.0, 2.0];
            assert_eq!(
                s.multi_solve(true, &irn, &jcn, 1, &mut rhs, true, 1),
                ESymSolverStatus::Success
            );
            let got = s.summary().last_ordering_preprocess;
            match expect {
                Some(e) => assert_eq!(got.as_deref(), Some(e), "{setting:?}"),
                // Auto resolves to a concrete choice, never "auto"
                Option::None => assert!(
                    matches!(got.as_deref(), Some("none") | Some("ldlt_compress")),
                    "Auto reported {got:?}"
                ),
            }
        }
    }

    /// Each `OrderingMethod` variant constructs a usable solver and
    /// can factor a tiny SPD system.
    #[test]
    fn every_ordering_constructs_and_factors() {
        use OrderingMethod::*;
        for method in [Auto, AutoRace, Amd, Amf, MetisND, ScotchND, KahipND] {
            let cfg = FeralConfig {
                // `.clone()` — `OrderingMethod` is no longer `Copy` (FERAL
                // 0.13); `method` is reused in the assert messages below.
                ordering: method.clone(),
                ..FeralConfig::default()
            };
            let mut s = FeralSolverInterface::with_config(cfg);
            let irn: [Index; 3] = [1, 2, 2];
            let jcn: [Index; 3] = [1, 1, 2];
            assert_eq!(
                s.initialize_structure(2, 3, &irn, &jcn),
                ESymSolverStatus::Success,
                "structure init for {method:?}"
            );
            s.values_array_mut().copy_from_slice(&[2.0, 1.0, 3.0]);
            let mut rhs = [3.0, 4.0];
            assert_eq!(
                s.multi_solve(true, &irn, &jcn, 1, &mut rhs, false, 0),
                ESymSolverStatus::Success,
                "solve for {method:?}"
            );
            assert!((rhs[0] - 1.0).abs() < 1e-10, "x0 for {method:?}");
            assert!((rhs[1] - 1.0).abs() < 1e-10, "x1 for {method:?}");
        }
    }

    /// A caller-supplied `OrderingMethod::External` permutation (pounce#180
    /// item 1 / FERAL#107) factors and solves correctly. Both the identity
    /// and a swapped permutation are valid bijections, so each must recover
    /// the same solution as every built-in ordering does above.
    #[test]
    fn external_ordering_solves_correctly() {
        for perm in [vec![0usize, 1], vec![1usize, 0]] {
            let cfg = FeralConfig {
                ordering: OrderingMethod::External(perm.clone()),
                ..FeralConfig::default()
            };
            let mut s = FeralSolverInterface::with_config(cfg);
            // [[2,1],[1,3]] x = [3,4]  →  x = [1,1].
            let irn: [Index; 3] = [1, 2, 2];
            let jcn: [Index; 3] = [1, 1, 2];
            assert_eq!(
                s.initialize_structure(2, 3, &irn, &jcn),
                ESymSolverStatus::Success,
                "structure init for perm {perm:?}"
            );
            s.values_array_mut().copy_from_slice(&[2.0, 1.0, 3.0]);
            let mut rhs = [3.0, 4.0];
            assert_eq!(
                s.multi_solve(true, &irn, &jcn, 1, &mut rhs, false, 0),
                ESymSolverStatus::Success,
                "solve for perm {perm:?}"
            );
            assert!((rhs[0] - 1.0).abs() < 1e-10, "x0 for perm {perm:?}");
            assert!((rhs[1] - 1.0).abs() < 1e-10, "x1 for perm {perm:?}");
        }
    }

    /// feral 0.27 refuses a solve whose answer leaves the double range
    /// (feral#262). The back-solve hands that back as `Success` with every
    /// entry `NaN`, which the callers' non-finite guards read (gh#1295's
    /// `step_inf_norm` in pounce-qp), never as a hard `FatalError`.
    #[test]
    fn an_overflowing_solve_returns_a_non_finite_answer() {
        let mut s = FeralSolverInterface::new();
        let irn: [Index; 2] = [1, 2];
        let jcn: [Index; 2] = [1, 2];
        assert_eq!(
            s.initialize_structure(2, 2, &irn, &jcn),
            ESymSolverStatus::Success
        );
        s.values_array_mut().copy_from_slice(&[1e-10, 1.0]);
        let mut rhs = [1e307, 1.0];
        let st = s.multi_solve(true, &irn, &jcn, 1, &mut rhs, false, 0);
        assert_eq!(st, ESymSolverStatus::Success);
        assert!(rhs.iter().all(|v| v.is_nan()), "rhs = {rhs:?}");
        // The factor is intact: an ordinary right-hand side still solves.
        let mut rhs = [1e-10, 1.0];
        let st = s.multi_solve(false, &irn, &jcn, 1, &mut rhs, false, 0);
        assert_eq!(st, ESymSolverStatus::Success);
        assert!(
            (rhs[0] - 1.0).abs() < 1e-10 && (rhs[1] - 1.0).abs() < 1e-10,
            "{rhs:?}"
        );
    }

    /// A non-finite right-hand side, which feral 0.27 rejects with
    /// `InvalidInput`, likewise comes back non-finite rather than fatal.
    #[test]
    fn a_non_finite_right_hand_side_returns_a_non_finite_answer() {
        let mut s = FeralSolverInterface::new();
        let irn: [Index; 2] = [1, 2];
        let jcn: [Index; 2] = [1, 2];
        assert_eq!(
            s.initialize_structure(2, 2, &irn, &jcn),
            ESymSolverStatus::Success
        );
        s.values_array_mut().copy_from_slice(&[2.0, 3.0]);
        let mut rhs = [f64::INFINITY, 1.0];
        let st = s.multi_solve(true, &irn, &jcn, 1, &mut rhs, false, 0);
        assert_eq!(st, ESymSolverStatus::Success);
        assert!(rhs.iter().all(|v| v.is_nan()), "rhs = {rhs:?}");
    }

    /// A wrong-length / non-bijection `External` permutation is rejected
    /// by FERAL as `InvalidInput` and surfaces as a non-`Success` status —
    /// never a panic and never a silently-wrong solve. Here a length-3
    /// permutation is supplied for a 2×2 matrix.
    #[test]
    fn external_ordering_wrong_length_fails_without_panic() {
        let cfg = FeralConfig {
            ordering: OrderingMethod::External(vec![0, 1, 2]),
            ..FeralConfig::default()
        };
        let mut s = FeralSolverInterface::with_config(cfg);
        let irn: [Index; 3] = [1, 2, 2];
        let jcn: [Index; 3] = [1, 1, 2];
        // The validation can fire at symbolic (structure init) or at the
        // first factor (solve); either way the status must not be Success.
        let init_st = s.initialize_structure(2, 3, &irn, &jcn);
        if init_st == ESymSolverStatus::Success {
            s.values_array_mut().copy_from_slice(&[2.0, 1.0, 3.0]);
            let mut rhs = [3.0, 4.0];
            let solve_st = s.multi_solve(true, &irn, &jcn, 1, &mut rhs, false, 0);
            assert_ne!(
                solve_st,
                ESymSolverStatus::Success,
                "wrong-length external ordering must fail the solve"
            );
        }
    }

    /// Rank-deficient J: rows 1,2 over 3 cols with row 2 = 2·row 1.
    /// `determine_dependent_rows` must flag exactly the *one* redundant
    /// row, and (per the s-scaling argument) it must be a real J-row
    /// index in `[0, n_rows)`. Pins R2: the singular-pivot → row map.
    #[test]
    fn determine_dependent_rows_flags_the_redundant_row() {
        let mut s = FeralSolverInterface::new();
        assert!(s.provides_degeneracy_detection());
        // J = [[1,1,1],[2,2,2]] as a 1-based triplet.
        let irn: [Index; 6] = [1, 1, 1, 2, 2, 2];
        let jcn: [Index; 6] = [1, 2, 3, 1, 2, 3];
        let vals = [1.0, 1.0, 1.0, 2.0, 2.0, 2.0];
        let mut c_deps = Vec::new();
        let st = s.determine_dependent_rows(2, 3, &irn, &jcn, &vals, &mut c_deps);
        assert_eq!(st, ESymSolverStatus::Success);
        assert_eq!(c_deps.len(), 1, "exactly one dependent row, got {c_deps:?}");
        assert!(
            c_deps[0] == 0 || c_deps[0] == 1,
            "dep row in range: {c_deps:?}"
        );
    }

    /// Full-rank J (identity rows): no dependent rows.
    #[test]
    fn determine_dependent_rows_full_rank_reports_none() {
        let mut s = FeralSolverInterface::new();
        // J = I_3.
        let irn: [Index; 3] = [1, 2, 3];
        let jcn: [Index; 3] = [1, 2, 3];
        let vals = [1.0, 1.0, 1.0];
        let mut c_deps = Vec::new();
        let st = s.determine_dependent_rows(3, 3, &irn, &jcn, &vals, &mut c_deps);
        assert_eq!(st, ESymSolverStatus::Success);
        assert!(c_deps.is_empty(), "full-rank J has no deps, got {c_deps:?}");
    }

    /// Three rows, rank 2: row 3 = row 1 + row 2. Exactly one dependency,
    /// and dropping it must leave the other two independent.
    #[test]
    fn determine_dependent_rows_rank_two_of_three() {
        let mut s = FeralSolverInterface::new();
        // r1=[1,0,1], r2=[0,1,1], r3=r1+r2=[1,1,2].
        let irn: [Index; 7] = [1, 1, 2, 2, 3, 3, 3];
        let jcn: [Index; 7] = [1, 3, 2, 3, 1, 2, 3];
        let vals = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0];
        let mut c_deps = Vec::new();
        let st = s.determine_dependent_rows(3, 3, &irn, &jcn, &vals, &mut c_deps);
        assert_eq!(st, ESymSolverStatus::Success);
        assert_eq!(
            c_deps.len(),
            1,
            "one dependency among 3 rows, got {c_deps:?}"
        );
        assert!(c_deps[0] <= 2, "row index in range: {c_deps:?}");
    }

    /// gh#1061: dynamic-optimization-shaped Jacobians with dependencies built
    /// in — an `ns`-state recurrence over `steps` steps with one control, plus
    /// rows that sum long runs of it (long-range dependents), scaled
    /// duplicates and unit (bound) rows, which is what an SQP step QP's active
    /// set looks like on a collocation model. Against an exact dense rank,
    /// the dropped rows must be exactly the surplus and the kept rows
    /// independent.
    ///
    /// Gilbert–Peierls in an AMD order with strict partial pivoting — what
    /// this probe was before gh#1061 — gets 47 of these 60 wrong: 33
    /// over-drops, 8 under-drops, and 6 with the right count but a kept set
    /// that is still singular, which is the one thing the guard is for.
    /// Threshold-Markowitz at `u = 0.1` gets none wrong.
    #[test]
    fn determine_dependent_rows_on_recurrence_jacobians_matches_dense_rank() {
        let mut wrong = Vec::new();
        for seed in 1..=60u64 {
            let (n_rows, n_cols, rows) = recurrence_jacobian(seed, 4, 25);
            let (mut irn, mut jcn, mut vals) = (Vec::new(), Vec::new(), Vec::new());
            for (i, row) in rows.iter().enumerate() {
                for &(c, v) in row {
                    irn.push(i as Index + 1);
                    jcn.push(c as Index + 1);
                    vals.push(v);
                }
            }
            let mut deps = Vec::new();
            let st = determine_dependent_rows(
                n_rows as Index,
                n_cols as Index,
                &irn,
                &jcn,
                &vals,
                &mut deps,
            );
            assert_eq!(st, ESymSolverStatus::Success, "seed {seed}");
            let surplus = n_rows - dense_rank(n_cols, &rows);
            let kept: Vec<Vec<(usize, f64)>> = (0..n_rows)
                .filter(|i| !deps.contains(&(*i as Index)))
                .map(|i| rows[i].clone())
                .collect();
            if deps.len() != surplus || dense_rank(n_cols, &kept) != kept.len() {
                wrong.push((seed, deps.len(), surplus));
            }
        }
        assert!(
            wrong.is_empty(),
            "(seed, dropped, surplus) where the probe was wrong: {wrong:?}"
        );
    }

    /// Rows `(col, value)` of the gh#1061 recurrence Jacobian for `seed`.
    fn recurrence_jacobian(
        seed: u64,
        ns: usize,
        steps: usize,
    ) -> (usize, usize, Vec<Vec<(usize, f64)>>) {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut unit = || (next() % 1_000_000) as f64 / 1_000_000.0;
        let nx = ns * (steps + 1);
        let n_cols = nx + steps;
        let x = |t: usize, s: usize| t * ns + s;
        let mut rows: Vec<Vec<(usize, f64)>> = Vec::new();
        for t in 0..steps {
            for s in 0..ns {
                rows.push(vec![
                    (x(t + 1, s), 1.0),
                    (x(t, s), -1.0 - 0.1 * unit()),
                    (x(t, (s + 1) % ns), -0.1 * unit()),
                    (nx + t, -0.05 - 0.1 * unit()),
                ]);
            }
        }
        let base = rows.len();
        let pick = |u: f64, n: usize| ((u * n as f64) as usize).min(n - 1);
        let n_agg = 1 + pick(unit(), 6);
        let n_dup = pick(unit(), 8);
        let n_bnd = pick(unit(), ns * steps / 4 + 1);
        for _ in 0..n_agg {
            let start = pick(unit(), base / 2);
            let len = base / 4 + pick(unit(), base / 4);
            let mut acc = std::collections::BTreeMap::<usize, f64>::new();
            for row in &rows[start..(start + len).min(base)] {
                let w = 0.5 + unit();
                for &(c, v) in row {
                    *acc.entry(c).or_default() += w * v;
                }
            }
            rows.push(acc.into_iter().filter(|e| e.1 != 0.0).collect());
        }
        for _ in 0..n_dup {
            let i = pick(unit(), base);
            let w = 1.0 + 3.0 * unit();
            let row = rows[i].iter().map(|&(c, v)| (c, w * v)).collect();
            rows.push(row);
        }
        for _ in 0..n_bnd {
            rows.push(vec![(pick(unit(), n_cols), 1.0)]);
        }
        (rows.len(), n_cols, rows)
    }

    /// Numerical rank of `rows` by modified Gram-Schmidt with one
    /// reorthogonalization pass.
    fn dense_rank(n_cols: usize, rows: &[Vec<(usize, f64)>]) -> usize {
        let scale = rows
            .iter()
            .flat_map(|r| r.iter().map(|e| e.1.abs()))
            .fold(1.0_f64, f64::max);
        let mut basis: Vec<Vec<f64>> = Vec::new();
        for r in rows {
            let mut v = vec![0.0; n_cols];
            for &(c, x) in r {
                v[c] += x;
            }
            for _ in 0..2 {
                for q in &basis {
                    let d: f64 = q.iter().zip(&v).map(|(a, b)| a * b).sum();
                    v.iter_mut().zip(q).for_each(|(a, b)| *a -= d * b);
                }
            }
            let nv = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            if nv > 1e-9 * scale {
                v.iter_mut().for_each(|x| *x /= nv);
                basis.push(v);
            }
        }
        basis.len()
    }

    // ---------------------------------------------------------------
    // gh#1206 B5: the dependent-row probe is budgeted.

    /// 1-based triplet of `rows`.
    fn triplet(rows: &[Vec<(usize, f64)>]) -> (Vec<Index>, Vec<Index>, Vec<Number>) {
        let (mut irn, mut jcn, mut vals) = (Vec::new(), Vec::new(), Vec::new());
        for (i, row) in rows.iter().enumerate() {
            for &(c, v) in row {
                irn.push(i as Index + 1);
                jcn.push(c as Index + 1);
                vals.push(v);
            }
        }
        (irn, jcn, vals)
    }

    /// `n_rows` rows of `per_row` random columns of `n_cols`, the last
    /// `n_dep` of them random combinations of three earlier rows, and a few
    /// entries far below the rest, so both the regular and the perturbed
    /// singular pivots are reached.
    fn random_jacobian(
        seed: u64,
        n_cols: usize,
        n_rows: usize,
        per_row: usize,
        n_dep: usize,
    ) -> Vec<Vec<(usize, f64)>> {
        let mut state = seed.wrapping_mul(0x2545_F491_4F6C_DD1D) | 1;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut rows: Vec<Vec<(usize, f64)>> = Vec::new();
        for _ in 0..n_rows - n_dep {
            let mut row: Vec<(usize, f64)> = (0..per_row)
                .map(|_| {
                    let c = (next() % n_cols as u64) as usize;
                    let mut v = (next() % 2000) as f64 / 1000.0 - 1.0;
                    if next() % 50 == 0 {
                        v *= 1e-12;
                    }
                    (c, v)
                })
                .collect();
            row.sort_by_key(|e| e.0);
            rows.push(row);
        }
        let base = rows.len();
        for _ in 0..n_dep {
            let mut acc = std::collections::BTreeMap::<usize, f64>::new();
            for _ in 0..3 {
                let r = (next() % base as u64) as usize;
                let w = (next() % 1000) as f64 / 500.0 + 0.1;
                for &(c, v) in &rows[r] {
                    *acc.entry(c).or_default() += w * v;
                }
            }
            rows.push(acc.into_iter().collect());
        }
        rows
    }

    /// The budgeted elimination is feral's threshold-Markowitz LU, step for
    /// step: same pivot rows, the same `U` diagonal to the bit, and so the
    /// same dependent rows, on the gh#1061 recurrence corpus and on random
    /// Jacobians with built-in dependencies (which reach the perturbed
    /// singular-pivot branch). This is what makes the budget a non-event on
    /// every probe that finishes inside it.
    #[test]
    fn budgeted_elimination_matches_feral_markowitz() {
        use feral::{LuParams, LuPivoting, LuScaling, LuSingularAction, SparseLu};

        type Rows = Vec<Vec<(usize, f64)>>;
        let mut cases: Vec<(usize, Rows)> = Vec::new();
        for seed in 1..=60u64 {
            let (_, n_cols, rows) = recurrence_jacobian(seed, 4, 25);
            cases.push((n_cols, rows));
        }
        for seed in 1..=10u64 {
            let (_, n_cols, rows) = recurrence_jacobian(seed, 6, 120);
            cases.push((n_cols, rows));
        }
        for seed in 1..=40u64 {
            let n_cols = 30 + (seed as usize * 7) % 90;
            let n_rows = n_cols * 3 / 4;
            let rows = random_jacobian(seed, n_cols, n_rows, 2 + seed as usize % 5, n_rows / 6);
            cases.push((n_cols, rows));
        }
        // A variable in every row (a free final time, a design parameter):
        // a long column, which the elimination indexes by row.
        for seed in 1..=20u64 {
            let n_cols = 150 + seed as usize * 11;
            let mut rows = random_jacobian(seed, n_cols, n_cols * 4 / 5, 3, 25);
            for (i, row) in rows.iter_mut().enumerate() {
                if !(i as u64 + seed).is_multiple_of(3) {
                    row.push((n_cols, 0.5 + (i % 7) as f64 / 7.0));
                }
            }
            cases.push((n_cols + 1, rows));
        }
        // Small-integer entries, a variable in most rows, and dependent rows
        // that are exact sums: exact cancellations inside long (indexed)
        // columns, and exact ties in the pivot search, which is where the
        // order the removals leave a column in decides the pivot.
        for seed in 1..=40u64 {
            let n_cols = 40 + seed as usize * 3;
            let mut state = seed.wrapping_mul(0xD6E8_FEB8_6659_FD93) | 1;
            let mut next = move || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            };
            let mut rows: Vec<Vec<(usize, f64)>> = Vec::new();
            for i in 0..n_cols * 2 / 3 {
                let mut row = std::collections::BTreeMap::<usize, f64>::new();
                for _ in 0..3 {
                    let v = [1.0, -1.0, 2.0][(next() % 3) as usize];
                    row.insert((next() % n_cols as u64) as usize, v);
                }
                if i % 4 != 0 {
                    row.insert(n_cols, 1.0);
                }
                rows.push(row.into_iter().collect());
            }
            let base = rows.len();
            for _ in 0..base / 5 {
                let (a, b) = (
                    (next() % base as u64) as usize,
                    (next() % base as u64) as usize,
                );
                let mut acc = std::collections::BTreeMap::<usize, f64>::new();
                for &(c, v) in rows[a].iter().chain(&rows[b]) {
                    *acc.entry(c).or_default() += v;
                }
                rows.push(acc.into_iter().filter(|e| e.1 != 0.0).collect());
            }
            cases.push((n_cols + 1, rows));
        }
        // Rows numerically zero against the rest (entries ~1e-15 of the
        // largest): their columns of `M` are numerically empty from the start
        // but long, so they sit among the live candidates by count, and the
        // search can stop on one of them while parked.
        for seed in 1..=30u64 {
            let n_cols = 60 + seed as usize * 5;
            let mut rows = random_jacobian(seed, n_cols, n_cols * 3 / 4, 3 + seed as usize % 4, 8);
            let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            for _ in 0..(4 + seed as usize % 6) {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let len = 3 + (state % 8) as usize;
                let row = (0..len)
                    .map(|t| {
                        (
                            (state as usize >> 8).wrapping_add(t * 13) % n_cols,
                            1e-15 * (1.0 + t as f64),
                        )
                    })
                    .collect::<std::collections::BTreeMap<_, _>>()
                    .into_iter()
                    .collect();
                rows.insert((state % rows.len() as u64) as usize, row);
            }
            cases.push((n_cols, rows));
        }
        let mut saw_dependent = 0;
        let mut saw_perturbed = 0;
        dependent_rows::INDEXED_UPDATES.with(|c| c.set(0));
        dependent_rows::PARKED.with(|c| c.set(0));
        dependent_rows::PARKED_STOPS.with(|c| c.set(0));
        for (case, (n_cols, rows)) in cases.iter().enumerate() {
            let (irn, jcn, vals) = triplet(rows);
            let n_rows = rows.len() as Index;
            let n_cols_i = *n_cols as Index;
            let (mut got, mut want) = (Vec::new(), Vec::new());
            let st = determine_dependent_rows(n_rows, n_cols_i, &irn, &jcn, &vals, &mut got);
            let st_ref =
                determine_dependent_rows_reference(n_rows, n_cols_i, &irn, &jcn, &vals, &mut want);
            assert_eq!(st, ESymSolverStatus::Success, "case {case}");
            assert_eq!(st_ref, ESymSolverStatus::Success, "case {case}");
            assert_eq!(got, want, "case {case}: dependent rows differ");
            saw_dependent += usize::from(!got.is_empty());

            // Pivot for pivot.
            let Some((m, s)) = dependent_rows_augmented_system(n_rows, n_cols_i, &irn, &jcn, &vals)
            else {
                panic!("case {case}: augmented system");
            };
            let ztol = 1e-13 * s;
            let d = LuParams::default();
            let piv = dependent_rows::markowitz_pivots(
                &m,
                d.markowitz_threshold,
                d.markowitz_max_search,
                1e-13,
                ztol,
                &DependentRowsBudget::unlimited(),
            )
            .unwrap_or_else(|e| panic!("case {case}: {e:?}"));
            let lu = match SparseLu::factor_markowitz(
                &m,
                LuParams {
                    on_singular: LuSingularAction::PerturbToEps { abs_floor: ztol },
                    scaling: LuScaling::None,
                    zero_pivot_tol: 1e-13,
                    pivoting: LuPivoting::Markowitz,
                    ..LuParams::default()
                },
            ) {
                Ok(lu) => lu,
                Err(e) => panic!("case {case}: {e:?}"),
            };
            assert_eq!(piv.perm, lu.perm(), "case {case}: pivot rows");
            for k in 0..m.m {
                assert_eq!(
                    piv.value[k].to_bits(),
                    lu.u_dense(k, k).to_bits(),
                    "case {case}: pivot {k}"
                );
            }
            saw_perturbed += usize::from(piv.value.iter().any(|v| v.abs() == ztol));
        }
        assert!(
            saw_dependent > 60,
            "corpus reaches dependent rows: {saw_dependent}"
        );
        assert!(saw_perturbed > 0, "corpus reaches perturbed pivots");
        let indexed = dependent_rows::INDEXED_UPDATES.with(std::cell::Cell::get);
        assert!(indexed > 1000, "corpus reaches indexed updates: {indexed}");
        let parked = dependent_rows::PARKED.with(std::cell::Cell::get);
        let stops = dependent_rows::PARKED_STOPS.with(std::cell::Cell::get);
        assert!(parked > 100, "corpus parks empty columns: {parked}");
        assert!(
            stops > 0,
            "corpus stops a search on a parked entry: {stops}"
        );
    }

    /// A probe whose deadline has passed returns at once, with "could not
    /// determine" (`FatalError`) and the reason, through the free function,
    /// through `FeralSolverInterface`'s trait method under a
    /// [`rank_probe_deadline`] scope, and through an explicit budget. Before
    /// gh#1206 the probe had no deadline: the same calls ran the whole LU.
    #[test]
    fn a_probe_past_its_deadline_returns_could_not_determine() {
        let (_, n_cols, rows) = recurrence_jacobian(7, 8, 400);
        let (irn, jcn, vals) = triplet(&rows);
        let (n_rows, n_cols) = (rows.len() as Index, n_cols as Index);
        let mut deps = Vec::new();

        // Control: no deadline, the probe answers.
        let st = determine_dependent_rows(n_rows, n_cols, &irn, &jcn, &vals, &mut deps);
        assert_eq!(st, ESymSolverStatus::Success);
        assert_eq!(last_probe_bailout(), None);

        let past = std::time::Instant::now();
        {
            let _g = rank_probe_deadline(Some(past));
            let st = determine_dependent_rows(n_rows, n_cols, &irn, &jcn, &vals, &mut deps);
            assert_eq!(st, ESymSolverStatus::FatalError);
            assert_eq!(last_probe_bailout(), Some(ProbeBailout::Deadline));
            assert!(deps.is_empty());

            let mut s = FeralSolverInterface::new();
            let st = s.determine_dependent_rows(n_rows, n_cols, &irn, &jcn, &vals, &mut deps);
            assert_eq!(st, ESymSolverStatus::FatalError);
            assert_eq!(last_probe_bailout(), Some(ProbeBailout::Deadline));

            // A nested scope cannot loosen the deadline.
            let _later = rank_probe_deadline(Some(past + std::time::Duration::from_secs(3600)));
            let st = determine_dependent_rows(n_rows, n_cols, &irn, &jcn, &vals, &mut deps);
            assert_eq!(st, ESymSolverStatus::FatalError);
        }
        // The scope is lifted on drop.
        let st = determine_dependent_rows(n_rows, n_cols, &irn, &jcn, &vals, &mut deps);
        assert_eq!(st, ESymSolverStatus::Success);

        let budget = DependentRowsBudget {
            deadline: Some(past),
            ..DependentRowsBudget::from_scope()
        };
        let st = determine_dependent_rows_budgeted(
            n_rows, n_cols, &irn, &jcn, &vals, &mut deps, &budget,
        );
        assert_eq!(st, ESymSolverStatus::FatalError);
        assert_eq!(last_probe_bailout(), Some(ProbeBailout::Deadline));
    }

    /// The deadline is checked *during* the elimination, not only before it:
    /// a deadline that falls part-way through stops a long probe early.
    #[test]
    fn a_long_probe_stops_at_a_deadline_inside_the_elimination() {
        let rows = random_jacobian(11, 3000, 2600, 4, 200);
        let (irn, jcn, vals) = triplet(&rows);
        let n_rows = rows.len() as Index;
        let mut deps = Vec::new();

        let started = std::time::Instant::now();
        let st = determine_dependent_rows_budgeted(
            n_rows,
            3000,
            &irn,
            &jcn,
            &vals,
            &mut deps,
            &DependentRowsBudget::unlimited(),
        );
        let unbudgeted = started.elapsed();
        assert_eq!(st, ESymSolverStatus::Success);

        let limit = unbudgeted / 10;
        let budget = DependentRowsBudget {
            deadline: Some(std::time::Instant::now() + limit),
            ..DependentRowsBudget::unlimited()
        };
        let started = std::time::Instant::now();
        let st =
            determine_dependent_rows_budgeted(n_rows, 3000, &irn, &jcn, &vals, &mut deps, &budget);
        let took = started.elapsed();
        assert_eq!(
            st,
            ESymSolverStatus::FatalError,
            "unbudgeted {unbudgeted:?}"
        );
        assert_eq!(last_probe_bailout(), Some(ProbeBailout::Deadline));
        assert!(
            took < unbudgeted / 2,
            "stopped after {took:?}, deadline {limit:?}, whole probe {unbudgeted:?}"
        );
    }

    /// An elimination that fills past its storage cap, or that does more work
    /// than its work cap, stops with "could not determine" rather than
    /// growing; with the caps lifted the same input is answered, as the
    /// reference LU answers it.
    #[test]
    fn a_probe_stops_at_its_fill_and_work_caps() {
        let rows = random_jacobian(5, 1500, 1300, 4, 100);
        let (irn, jcn, vals) = triplet(&rows);
        let (n_rows, n_cols) = (rows.len() as Index, 1500 as Index);
        let mut deps = Vec::new();
        // The active submatrix's storage at the start: 2·nnz(J) + n entries.
        let input_bytes = (irn.len() * 2 + 1500) * 24;

        let fill = DependentRowsBudget {
            max_active_bytes: Some(3 * input_bytes),
            ..DependentRowsBudget::unlimited()
        };
        let st =
            determine_dependent_rows_budgeted(n_rows, n_cols, &irn, &jcn, &vals, &mut deps, &fill);
        assert_eq!(st, ESymSolverStatus::FatalError);
        assert_eq!(last_probe_bailout(), Some(ProbeBailout::Fill));

        let work = DependentRowsBudget {
            max_work: 10 * irn.len() as u64,
            ..DependentRowsBudget::unlimited()
        };
        let st =
            determine_dependent_rows_budgeted(n_rows, n_cols, &irn, &jcn, &vals, &mut deps, &work);
        assert_eq!(st, ESymSolverStatus::FatalError);
        assert_eq!(last_probe_bailout(), Some(ProbeBailout::Work));

        let st = determine_dependent_rows_budgeted(
            n_rows,
            n_cols,
            &irn,
            &jcn,
            &vals,
            &mut deps,
            &DependentRowsBudget::unlimited(),
        );
        assert_eq!(st, ESymSolverStatus::Success);
        assert_eq!(last_probe_bailout(), None);
        let mut want = Vec::new();
        determine_dependent_rows_reference(n_rows, n_cols, &irn, &jcn, &vals, &mut want);
        assert_eq!(deps, want);
        assert!(deps.len() >= 100, "{} dependent rows", deps.len());
    }

    // ---------------------------------------------------------------
    // gh#562: cached triplet → CSC slot permutation.
    //
    // A 3×3 pattern chosen to exercise every branch `from_triplets`
    // takes: an upper-triangle entry that `initialize_structure` must
    // canonicalize, rows arriving out of order within a column, and a
    // duplicate pair that has to be summed — plus a (3,3) diagonal
    // standing in for the KKT's (2,2) multiplier block, which the
    // refill tests drive to an explicit structural zero.
    //
    //   k:      0      1      2      3      4      5      6
    //   1-based (1,1)  (3,1)  (2,2)  (1,2)  (3,3)  (3,1)  (3,2)
    //   0-based (0,0)  (2,0)  (1,1)  (1,0)  (2,2)  (2,0)  (2,1)
    //                                 ^ canonicalized from (0,1)
    //
    // Lower triangle: col 0 = rows {0,1,2}, col 1 = rows {1,2},
    // col 2 = row {2} — six stored nonzeros from seven triplets.
    // ---------------------------------------------------------------

    const SLOT_IRN: [Index; 7] = [1, 3, 2, 1, 3, 3, 3];
    const SLOT_JCN: [Index; 7] = [1, 1, 2, 2, 3, 1, 2];

    /// Dense symmetric expansion of the triplet set above, for residual
    /// checks. Values are the caller-supplied `values_array` order.
    fn dense_from_triplets(vals: &[Number; 7]) -> [[f64; 3]; 3] {
        let mut a = [[0.0f64; 3]; 3];
        for k in 0..7 {
            let i = (SLOT_IRN[k] - 1) as usize;
            let j = (SLOT_JCN[k] - 1) as usize;
            a[i][j] += vals[k];
            if i != j {
                a[j][i] += vals[k];
            }
        }
        a
    }

    /// `slot_map` locates every triplet — including the duplicate pair
    /// and the canonicalized upper-triangle entry — at the CSC position
    /// `from_triplets` actually used.
    #[test]
    fn slot_map_matches_from_triplets_layout() {
        let rows = vec![0usize, 2, 1, 1, 2, 2, 2];
        let cols = vec![0usize, 0, 1, 0, 2, 0, 1];
        let vals = vec![4.0, 1.0, 5.0, 1.0, 3.0, 1.0, 1.0];
        let m = CscMatrix::from_triplets(3, &rows, &cols, &vals).unwrap();

        assert_eq!(m.col_ptr, vec![0, 3, 5, 6]);
        assert_eq!(m.row_idx, vec![0, 1, 2, 1, 2, 2]);

        let slot = slot_map(&m, &rows, &cols).expect("every triplet is locatable");
        assert_eq!(slot, vec![0, 2, 3, 1, 5, 2, 4]);

        // Replaying the permutation reproduces the built values exactly,
        // duplicate summing included (slot 2 takes triplets 1 and 5).
        let mut refilled = vec![0.0f64; m.nnz()];
        for (&s, &v) in slot.iter().zip(vals.iter()) {
            refilled[s as usize] += v;
        }
        assert_eq!(refilled, m.values);
    }

    /// The load-bearing property from gh#562: a values refill that drives
    /// the (2,2)-block diagonal to an explicit `0.0` must not drop that
    /// slot. The refilled matrix has to be structurally bit-identical to a
    /// fresh `from_triplets` over the same values — same `nnz`, same
    /// `col_ptr`, same `row_idx` — or the feral#46 structurally-absent
    /// diagonal cascade comes back.
    #[test]
    fn refill_preserves_structure_when_a_diagonal_goes_to_zero() {
        let mut s = FeralSolverInterface::new();
        assert_eq!(
            s.initialize_structure(3, 7, &SLOT_IRN, &SLOT_JCN),
            ESymSolverStatus::Success
        );

        // First factorization: builds the CSC and records the permutation.
        let first = [4.0, 1.0, 5.0, 1.0, 3.0, 1.0, 1.0];
        s.values_array_mut().copy_from_slice(&first);
        let mut rhs = [1.0, 1.0, 1.0];
        assert_eq!(
            s.multi_solve(true, &SLOT_IRN, &SLOT_JCN, 1, &mut rhs, false, 0),
            ESymSolverStatus::Success
        );
        assert!(s.slot.is_some(), "first factor must record the permutation");
        let built = s.matrix.as_ref().unwrap();
        let (col_ptr, row_idx, nnz) = (built.col_ptr.clone(), built.row_idx.clone(), built.nnz());

        // Second factorization, same pattern, (3,3) now an exact zero.
        let second = [4.0, 1.0, 5.0, 1.0, 0.0, 1.0, 1.0];
        s.values_array_mut().copy_from_slice(&second);
        let mut rhs = [1.0, 1.0, 1.0];
        assert_eq!(
            s.multi_solve(true, &SLOT_IRN, &SLOT_JCN, 1, &mut rhs, false, 0),
            ESymSolverStatus::Success
        );

        let refilled = s.matrix.as_ref().unwrap();
        let rebuilt =
            CscMatrix::from_triplets(3, &s.rows_0, &s.cols_0, &s.values).expect("valid triplets");
        assert_eq!(
            refilled.nnz(),
            nnz,
            "the zeroed diagonal's slot was dropped by the refill"
        );
        assert_eq!(refilled.col_ptr, col_ptr, "col_ptr moved under the refill");
        assert_eq!(refilled.row_idx, row_idx, "row_idx moved under the refill");
        assert_eq!(refilled.col_ptr, rebuilt.col_ptr);
        assert_eq!(refilled.row_idx, rebuilt.row_idx);
        // Integer-valued and exactly representable, so the duplicate sum is
        // order-independent and this can be a bit-wise comparison.
        assert_eq!(refilled.values, rebuilt.values);
        assert_eq!(
            refilled.values[5], 0.0,
            "the (3,3) entry must still be stored, as an explicit zero"
        );
    }

    /// The refilled matrix is not just structurally right — the second
    /// solve answers the second matrix. Guards against a permutation that
    /// scatters values into the wrong slots (a transposed or stale map
    /// would still pass the structural check above).
    #[test]
    fn refill_solves_the_new_matrix_not_the_old_one() {
        let mut s = FeralSolverInterface::new();
        assert_eq!(
            s.initialize_structure(3, 7, &SLOT_IRN, &SLOT_JCN),
            ESymSolverStatus::Success
        );

        let first = [4.0, 1.0, 5.0, 1.0, 3.0, 1.0, 1.0];
        s.values_array_mut().copy_from_slice(&first);
        let mut rhs = [7.0, 7.0, 6.0];
        assert_eq!(
            s.multi_solve(true, &SLOT_IRN, &SLOT_JCN, 1, &mut rhs, false, 0),
            ESymSolverStatus::Success
        );
        check_residual(&dense_from_triplets(&first), &rhs, &[7.0, 7.0, 6.0]);

        // Zeroing the (3,3) diagonal flips this to an indefinite matrix,
        // so a stale factor cannot pass by accident.
        let second = [4.0, 1.0, 5.0, 1.0, 0.0, 1.0, 1.0];
        s.values_array_mut().copy_from_slice(&second);
        let b = [1.0, -2.0, 3.0];
        let mut rhs = b;
        assert_eq!(
            s.multi_solve(true, &SLOT_IRN, &SLOT_JCN, 1, &mut rhs, false, 0),
            ESymSolverStatus::Success
        );
        check_residual(&dense_from_triplets(&second), &rhs, &b);
    }

    /// gh#1441: `set_values` reads the caller's slice straight into the
    /// matrix. It must give the same matrix, bit for bit, as going through
    /// the staging array, on the first (`from_triplets`) call and on a
    /// refill, and it must not leave a staging array behind.
    #[test]
    fn set_values_matches_the_staging_array_and_does_not_keep_one() {
        let init = || {
            let mut s = FeralSolverInterface::new();
            assert_eq!(
                s.initialize_structure(3, 7, &SLOT_IRN, &SLOT_JCN),
                ESymSolverStatus::Success
            );
            s
        };
        let (mut staged, mut direct) = (init(), init());
        for vals in [
            [4.1, 1.3, 5.7, 1.1, 3.9, 0.7, 1.9],
            [4.3, 0.9, 5.1, 1.7, 0.0, 0.3, 1.1],
        ] {
            let b = [1.0, -2.0, 3.0];
            let (mut x_staged, mut x_direct) = (b, b);
            staged.values_array_mut().copy_from_slice(&vals);
            direct.set_values(&vals);
            for (s, x) in [(&mut staged, &mut x_staged), (&mut direct, &mut x_direct)] {
                assert_eq!(
                    s.multi_solve(true, &SLOT_IRN, &SLOT_JCN, 1, x, false, 0),
                    ESymSolverStatus::Success
                );
            }
            assert_eq!(
                staged.matrix.as_ref().unwrap().values,
                direct.matrix.as_ref().unwrap().values
            );
            assert_eq!(x_staged, x_direct);
            check_residual(&dense_from_triplets(&vals), &x_direct, &b);
            assert_eq!(direct.values.capacity(), 0, "a staging array was kept");
        }
    }

    /// The two ways of supplying values can be mixed on one interface; the
    /// later one is what gets factored, in both directions.
    #[test]
    fn the_last_values_supplied_win_whichever_way_they_came() {
        let first = [4.0, 1.0, 5.0, 1.0, 3.0, 1.0, 1.0];
        let second = [6.0, 1.0, 7.0, 2.0, 9.0, 1.0, 1.0];
        let b = [1.0, 2.0, 3.0];
        let mut s = FeralSolverInterface::new();
        s.initialize_structure(3, 7, &SLOT_IRN, &SLOT_JCN);
        for (vals, direct) in [(first, true), (second, false), (first, true)] {
            if direct {
                s.set_values(&vals);
            } else {
                s.values_array_mut().copy_from_slice(&vals);
            }
            // Twice: a second factorization without new values sees the same.
            for _ in 0..2 {
                let mut x = b;
                assert_eq!(
                    s.multi_solve(true, &SLOT_IRN, &SLOT_JCN, 1, &mut x, false, 0),
                    ESymSolverStatus::Success
                );
                check_residual(&dense_from_triplets(&vals), &x, &b);
            }
        }
    }

    /// `set_values` has no status to return, so a triplet set `from_triplets`
    /// rejects surfaces at the factorization, as it does through the staging
    /// array.
    #[test]
    fn set_values_reports_an_invalid_pattern_at_the_factorization() {
        let (irn, jcn): ([Index; 2], [Index; 2]) = ([1, 5], [1, 1]);
        for direct in [false, true] {
            let mut s = FeralSolverInterface::new();
            s.initialize_structure(2, 2, &irn, &jcn);
            if direct {
                s.set_values(&[1.0, 1.0]);
            } else {
                s.values_array_mut().copy_from_slice(&[1.0, 1.0]);
            }
            let mut rhs = [1.0, 1.0];
            assert_eq!(
                s.multi_solve(true, &irn, &jcn, 1, &mut rhs, false, 0),
                ESymSolverStatus::FatalError,
                "direct = {direct}"
            );
        }
    }

    /// `A x` must reproduce `b`.
    fn check_residual(a: &[[f64; 3]; 3], x: &[Number], b: &[f64; 3]) {
        for i in 0..3 {
            let ax: f64 = (0..3).map(|j| a[i][j] * x[j]).sum();
            assert!(
                (ax - b[i]).abs() < 1e-9,
                "row {i}: A·x = {ax}, b = {} (x = {x:?})",
                b[i]
            );
        }
    }

    /// `initialize_structure` is the only place the pattern can change, so
    /// it must drop the cached permutation. Re-initializing with a
    /// *different* pattern and solving proves the stale map is gone — a
    /// retained one would index into the previous matrix's slots.
    #[test]
    fn re_initializing_the_structure_invalidates_the_cached_permutation() {
        let mut s = FeralSolverInterface::new();
        assert_eq!(
            s.initialize_structure(3, 7, &SLOT_IRN, &SLOT_JCN),
            ESymSolverStatus::Success
        );
        s.values_array_mut()
            .copy_from_slice(&[4.0, 1.0, 5.0, 1.0, 3.0, 1.0, 1.0]);
        let mut rhs = [1.0, 1.0, 1.0];
        assert_eq!(
            s.multi_solve(true, &SLOT_IRN, &SLOT_JCN, 1, &mut rhs, false, 0),
            ESymSolverStatus::Success
        );
        assert!(s.slot.is_some());

        // A different pattern (and a different dimension) on the same
        // interface: the 2×2 SPD `[[2,1],[1,3]]`, solved against (3, 4).
        let irn: [Index; 3] = [1, 2, 2];
        let jcn: [Index; 3] = [1, 1, 2];
        assert_eq!(
            s.initialize_structure(2, 3, &irn, &jcn),
            ESymSolverStatus::Success
        );
        assert!(s.slot.is_none(), "stale permutation survived re-init");
        assert!(s.matrix.is_none(), "stale matrix survived re-init");

        s.values_array_mut().copy_from_slice(&[2.0, 1.0, 3.0]);
        let mut rhs = [3.0, 4.0];
        assert_eq!(
            s.multi_solve(true, &irn, &jcn, 1, &mut rhs, false, 0),
            ESymSolverStatus::Success
        );
        assert!((rhs[0] - 1.0).abs() < 1e-12, "x0 = {}", rhs[0]);
        assert!((rhs[1] - 1.0).abs() < 1e-12, "x1 = {}", rhs[1]);
    }

    /// Many refills in a row stay correct — the fast path is idempotent
    /// and does not accumulate across calls (the `fill(0.0)` before the
    /// scatter is what makes the `+=` duplicate-summing safe to repeat).
    #[test]
    fn repeated_refills_do_not_accumulate() {
        let mut s = FeralSolverInterface::new();
        assert_eq!(
            s.initialize_structure(3, 7, &SLOT_IRN, &SLOT_JCN),
            ESymSolverStatus::Success
        );
        let vals = [4.0, 1.0, 5.0, 1.0, 3.0, 1.0, 1.0];
        for i in 0..4 {
            s.values_array_mut().copy_from_slice(&vals);
            let b = [1.0, 2.0, 3.0];
            let mut rhs = b;
            assert_eq!(
                s.multi_solve(true, &SLOT_IRN, &SLOT_JCN, 1, &mut rhs, false, 0),
                ESymSolverStatus::Success,
                "factorization {i}"
            );
            let rebuilt = CscMatrix::from_triplets(3, &s.rows_0, &s.cols_0, &s.values).unwrap();
            assert_eq!(
                s.matrix.as_ref().unwrap().values,
                rebuilt.values,
                "values drifted on factorization {i}"
            );
            check_residual(&dense_from_triplets(&vals), &rhs, &b);
        }
    }

    /// gh#710 acceptance (b): the `feral_refine_steps` cap has to reach the
    /// **multi-RHS** back-solve, not only the single-RHS one.
    ///
    /// This matters because of where the IPM actually spends its solves.
    /// `PdFullSpaceSolver`'s predictor-corrector step hands the augmented
    /// system two right-hand sides at once, and feral routes wide and narrow
    /// `nrhs` through different entry points — `solve_many_refined_into` vs
    /// `solve_refined_into` — with a further BLAS3 dispatch inside the wide
    /// one (feral#179 found the narrow arm had duplicated that dispatch). A
    /// cap plumbed into only one arm would leave the path that carries the
    /// IPM's step uncapped, and the back-solve time gh#698 measured would not
    /// move where it was measured.
    ///
    /// The check is behavioural rather than a spy on the call count: on a
    /// system whose corrections are large enough to see, the residual must
    /// fall as the budget rises, and must fall on both columns of an
    /// `nrhs = 2` solve, not just the first.
    #[test]
    fn refine_steps_cap_reaches_the_two_rhs_path() {
        // Hilbert n=8: symmetric, dense, condition ~1e10 — one back-solve
        // lands around 1e-7 and refinement still has several digits to
        // recover. Deliberately not larger: past n≈16 Hilbert is numerically
        // singular in double precision, refinement stops improving on the
        // first step, and the test would pass vacuously.
        const N: usize = 8;
        let a = |i: usize, j: usize| 1.0 / ((i + j + 1) as f64);
        let (mut irn, mut jcn, mut vals) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..N {
            for j in 0..=i {
                irn.push((i + 1) as Index);
                jcn.push((j + 1) as Index);
                vals.push(a(i, j));
            }
        }
        // Two distinct right-hand sides, column-major, exactly as
        // `multi_solve` takes them on the predictor-corrector path.
        let rhs0: Vec<Number> = (0..2 * N).map(|k| ((k % 7) as f64) - 3.0).collect();

        // Residual against the *original* matrix, per column, infinity norm.
        let resid = |x: &[Number], nrhs: usize| -> Vec<f64> {
            (0..nrhs)
                .map(|c| {
                    let (xc, bc) = (&x[c * N..(c + 1) * N], &rhs0[c * N..(c + 1) * N]);
                    (0..N)
                        .map(|i| ((0..N).map(|j| a(i, j) * xc[j]).sum::<f64>() - bc[i]).abs())
                        .fold(0.0, f64::max)
                })
                .collect()
        };

        let solve_with_cap = |k: usize, nrhs: Index| -> Vec<Number> {
            let mut s = FeralSolverInterface::with_config(FeralConfig {
                refine: true,
                refine_max_steps: k,
                ..FeralConfig::default()
            });
            assert_eq!(
                s.initialize_structure(N as Index, vals.len() as Index, &irn, &jcn),
                ESymSolverStatus::Success
            );
            s.values_array_mut().copy_from_slice(&vals);
            let mut rhs = rhs0[..N * nrhs as usize].to_vec();
            assert_eq!(
                s.multi_solve(true, &irn, &jcn, nrhs, &mut rhs, false, 0),
                ESymSolverStatus::Success
            );
            rhs
        };

        // Both arms: nrhs=1 is the single-RHS entry point, nrhs=2 is the one
        // the predictor-corrector step actually uses.
        for nrhs in [1usize, 2] {
            let budgets = [0usize, 1, 2, 3, feral::DEFAULT_REFINE_MAX_STEPS];
            let curves: Vec<Vec<f64>> = budgets
                .iter()
                .map(|&k| resid(&solve_with_cap(k, nrhs as Index), nrhs))
                .collect();
            for col in 0..nrhs {
                // Monotone in the budget — feral's best-iterate contract says
                // a larger cap can never return a worse answer.
                for w in curves.windows(2) {
                    assert!(
                        w[1][col] <= w[0][col],
                        "nrhs={nrhs} column {col}: raising the refinement \
                         budget made the residual worse ({:e} -> {:e}); the \
                         best-iterate contract is not holding",
                        w[0][col],
                        w[1][col],
                    );
                }
                // ...and the cap is not being ignored: the full budget must
                // actually beat the zero budget on *every* column, or the
                // knob is not reaching this arm at all.
                let (first, last) = (curves[0][col], curves[curves.len() - 1][col]);
                assert!(
                    last < first,
                    "nrhs={nrhs} column {col}: a {}-step budget left the same \
                     residual as a 0-step one ({first:e} vs {last:e}) — \
                     `refine_max_steps` is not reaching this back-solve arm \
                     (gh#710)",
                    feral::DEFAULT_REFINE_MAX_STEPS,
                );
            }
        }
    }

    /// `relative_residual` reads the **lower** triangle of a symmetric
    /// matrix, so every stored off-diagonal has to land in two rows of the
    /// product. Checked against a dense reference rather than a
    /// hand-computed number, so the mirroring is what is being tested and
    /// not an arithmetic transcription.
    #[test]
    fn the_residual_probe_mirrors_the_stored_lower_triangle() {
        // [[4, 1, 1], [1, 5, 1], [1, 1, 3]], lower triangle only.
        let dense = [[4.0, 1.0, 1.0], [1.0, 5.0, 1.0], [1.0, 1.0, 3.0]];
        let rows = [0usize, 1, 1, 2, 2, 2];
        let cols = [0usize, 0, 1, 0, 1, 2];
        let vals = [4.0, 1.0, 5.0, 1.0, 1.0, 3.0];
        let a = CscMatrix::from_triplets(3, &rows, &cols, &vals).unwrap();

        let b = [1.0, -2.0, 3.0];
        // A deliberately wrong `x`, so the residual is large and a probe
        // that dropped the mirrored half would land somewhere else.
        let x = [0.5, 0.25, -1.0];
        let mut scratch = vec![0.0; 3];
        let got = relative_residual(&a, &b, &x, &mut scratch).expect("finite, b nonzero");

        let r: Vec<f64> = (0..3)
            .map(|i| b[i] - (0..3).map(|j| dense[i][j] * x[j]).sum::<f64>())
            .collect();
        let want = r.iter().map(|v| v * v).sum::<f64>().sqrt()
            / b.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(
            (got - want).abs() <= 1e-15 * want,
            "probe {got:e} vs dense reference {want:e}",
        );

        // An exact solve reads as ~0, which is what makes the comparison
        // against a target meaningful in the first place.
        let x_exact = [0.12000000000000005, -0.6599999999999999, 1.1799999999999997];
        let got = relative_residual(&a, &b, &x_exact, &mut scratch).expect("finite");
        assert!(got < 1e-15, "exact solve read as {got:e}");

        // `b = 0` makes the ratio undefined; the caller reads `None` as
        // "cannot certify" and refines.
        assert!(relative_residual(&a, &[0.0; 3], &x, &mut scratch).is_none());
    }

    /// gh#710 follow-on: `FeralConfig::refine_target` decides *whether* the
    /// refinement runs, where `refine_max_steps` only decides how long it
    /// runs once started. Both back-solve arms have to honour it — the
    /// predictor-corrector step is the `nrhs = 2` one, and a target plumbed
    /// into only the narrow arm would leave the IPM's hot path refining
    /// unconditionally.
    ///
    /// Behavioural, and bit-exact on purpose: the check is not "the answer
    /// got worse" (which is a tolerance argument) but "this is *the same
    /// answer* the unrefined path returns", which can only be true if the
    /// refinement was skipped outright.
    #[test]
    fn the_refine_target_decides_whether_refinement_runs_on_both_arms() {
        // Hilbert n=8 again: conditioned so one back-solve lands around
        // 1e-7 and refinement has digits left to recover, so "refined" and
        // "unrefined" are distinguishable answers rather than the same one.
        const N: usize = 8;
        let a = |i: usize, j: usize| 1.0 / ((i + j + 1) as f64);
        let (mut irn, mut jcn, mut vals) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..N {
            for j in 0..=i {
                irn.push((i + 1) as Index);
                jcn.push((j + 1) as Index);
                vals.push(a(i, j));
            }
        }
        let rhs0: Vec<Number> = (0..2 * N).map(|k| ((k % 7) as f64) - 3.0).collect();

        let solve_with = |cfg: FeralConfig, nrhs: Index| -> Vec<Number> {
            let mut s = FeralSolverInterface::with_config(cfg);
            assert_eq!(
                s.initialize_structure(N as Index, vals.len() as Index, &irn, &jcn),
                ESymSolverStatus::Success
            );
            s.values_array_mut().copy_from_slice(&vals);
            let mut rhs = rhs0[..N * nrhs as usize].to_vec();
            assert_eq!(
                s.multi_solve(true, &irn, &jcn, nrhs, &mut rhs, false, 0),
                ESymSolverStatus::Success
            );
            rhs
        };

        for nrhs in [1 as Index, 2] {
            let refined = solve_with(FeralConfig::default(), nrhs);
            let unrefined = solve_with(
                FeralConfig {
                    refine: false,
                    ..FeralConfig::default()
                },
                nrhs,
            );
            assert_ne!(
                refined, unrefined,
                "nrhs={nrhs}: refinement changed nothing on this matrix, so \
                 the test cannot tell the two paths apart",
            );

            // A target of 0 is the shipped default and must be inert: the
            // pre-check is skipped entirely and every back-solve refines.
            assert_eq!(
                solve_with(
                    FeralConfig {
                        refine_target: 0.0,
                        ..FeralConfig::default()
                    },
                    nrhs
                ),
                refined,
                "nrhs={nrhs}: a target of 0 changed the answer — the default \
                 is not inert",
            );

            // A target no solve can miss accepts the first answer, so the
            // result is the unrefined one, bit for bit.
            assert_eq!(
                solve_with(
                    FeralConfig {
                        refine_target: 1.0,
                        ..FeralConfig::default()
                    },
                    nrhs
                ),
                unrefined,
                "nrhs={nrhs}: an unmissable target still refined — \
                 `refine_target` is not reaching this back-solve arm",
            );

            // ...and a target no solve can meet must still refine, which is
            // what keeps the check from being a disguised `refine = no`
            // (pounce gh#590: the noise-floor LP needs the refinement it
            // asks for, and gets it, because its residuals sit above any
            // target worth setting).
            assert_eq!(
                solve_with(
                    FeralConfig {
                        refine_target: f64::MIN_POSITIVE,
                        ..FeralConfig::default()
                    },
                    nrhs
                ),
                refined,
                "nrhs={nrhs}: an unreachable target skipped the refinement",
            );
        }
    }

    /// Guard for [`FERAL_BITWISE_MULTI_SOLVE_MAX_NRHS`].
    ///
    /// `LowRankAugSystemSolver` batches its SMW correction columns into one
    /// `multi_solve` purely to save time (gh#729). That is only sound while
    /// the batched answer is *bit-identical* to the per-column one: the
    /// batch sits inside an iteration whose trajectory must not move, and a
    /// tolerance-legal perturbation there can select a different local
    /// optimum on a nonconvex problem. MA57 reassociates and does move
    /// `pooling_rt2stp` to an objective 25% worse while still reporting
    /// `Optimal Solution Found`, which is why the batching is gated on this
    /// predicate rather than applied unconditionally.
    ///
    /// feral is bit-identical only below its private
    /// `BLAS3_NRHS_THRESHOLD` (32 in 0.17.0); above it a blocked TRSM/GEMM
    /// panel kernel runs. Our ceiling is a conservative 16, and this test is
    /// what keeps that an argument rather than a hope — it fails if feral
    /// ever lowers the threshold to or below our ceiling, or changes the
    /// narrow arm to reassociate. Run at the **default** config, refinement
    /// included, because that is the configuration the gate actually admits.
    #[test]
    fn multi_solve_bitwise_matches_single_solve_at_the_documented_ceiling() {
        // A 2-D 5-point Laplacian, NOT a tridiagonal band. Bandwidth is
        // what decides whether this test can see anything: a tridiagonal
        // matrix eliminates one row per supernode, so feral's blocked
        // TRSM/GEMM panel degenerates to the same scalar operations as the
        // rank-1 cascade and the two paths agree bit-for-bit at *every*
        // `nrhs` — the guard would pass with the ceiling set anywhere.
        // Nested dissection on a 2-D grid produces genuinely wide
        // separators, so the panel kernel runs as itself.
        const K: usize = 24;
        const N: usize = K * K;
        let (mut irn, mut jcn, mut vals) = (Vec::new(), Vec::new(), Vec::new());
        let mut push = |i: usize, j: usize, v: Number| {
            irn.push((i + 1) as Index);
            jcn.push((j + 1) as Index);
            vals.push(v);
        };
        for r in 0..K {
            for c in 0..K {
                let i = r * K + c;
                push(i, i, 4.0 + ((r + c) % 5) as Number * 0.25);
                if c + 1 < K {
                    push(i + 1, i, -1.0 - (r % 3) as Number * 0.125);
                }
                if r + 1 < K {
                    push(i + K, i, -1.0 - (c % 3) as Number * 0.125);
                }
            }
        }
        let nrhs_max = FERAL_BITWISE_MULTI_SOLVE_MAX_NRHS;
        // Irrational-ish, non-repeating entries: a right-hand side of small
        // integers can be reassociation-insensitive by luck and pass a
        // bit-identity check that a real RHS would fail.
        let rhs_all: Vec<Number> = (0..N * nrhs_max)
            .map(|k| ((k as Number) * 0.7390851332151607).sin() * 3.0 + 0.5)
            .collect();

        let solve = |nrhs: usize, rhs: &[Number], refine: bool| -> Vec<Number> {
            let mut s = FeralSolverInterface::with_config(FeralConfig {
                refine,
                ..FeralConfig::default()
            });
            assert_eq!(
                s.initialize_structure(N as Index, vals.len() as Index, &irn, &jcn),
                ESymSolverStatus::Success
            );
            s.values_array_mut().copy_from_slice(&vals);
            let mut buf = rhs.to_vec();
            assert_eq!(
                s.multi_solve(true, &irn, &jcn, nrhs as Index, &mut buf, false, 0),
                ESymSolverStatus::Success
            );
            buf
        };

        // `refine = false` isolates the substitution kernel, which is what
        // the ceiling is a statement about; the default arm is the
        // configuration the gate actually admits in production. Refinement
        // could in principle drive two differing solves back onto the same
        // answer, so checking only the default arm would be a weaker claim
        // than the constant makes.
        for refine in [false, true] {
            for nrhs in 2..=nrhs_max {
                let rhs = &rhs_all[..N * nrhs];
                let batched = solve(nrhs, rhs, refine);
                let looped: Vec<Number> = (0..nrhs)
                    .flat_map(|c| solve(1, &rhs[c * N..(c + 1) * N], refine))
                    .collect();
                assert_eq!(
                    batched, looped,
                    "feral's nrhs={nrhs} solve (refine={refine}) is no longer \
                     bit-identical to looping single-RHS; \
                     FERAL_BITWISE_MULTI_SOLVE_MAX_NRHS \
                     ({FERAL_BITWISE_MULTI_SOLVE_MAX_NRHS}) is too high and the \
                     gh#729 SMW batching is silently perturbing trajectories"
                );
            }
        }

        // The predicate must actually say `false` past the ceiling, or the
        // constant is documentation and the gate admits everything.
        let s = FeralSolverInterface::default();
        assert!(s.multi_solve_matches_single_solve(nrhs_max));
        assert!(!s.multi_solve_matches_single_solve(nrhs_max + 1));
    }
}
