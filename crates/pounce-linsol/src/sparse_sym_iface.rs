//! Low-level sparse-symmetric backend interface — port of
//! `IpSparseSymLinearSolverInterface.hpp`.
//!
//! Concrete implementors:
//! * `pounce_hsl::Ma57SolverInterface` (v1.0).
//! * Future: MUMPS, FERAL.

use crate::status::ESymSolverStatus;
use pounce_common::types::{Index, Number};

/// Snapshot of the most recent LDLᵀ factor's sparsity pattern (and
/// optionally values) plus the fill-reducing permutation. Backends
/// produce this on demand from [`SparseSymLinearSolverInterface::factor_pattern`]
/// — it is purely diagnostic and is not part of the solve / refine
/// hot path.
///
/// All `irn` / `jcn` indices are **1-based** in *permuted* coordinates
/// (i.e. they reference the matrix `Pᵀ K P` that the backend actually
/// factored, not the original-variable ordering). The `perm` array
/// closes the loop: `perm[k] = original_row` for the k-th permuted
/// row, so a consumer can render the L pattern in either coordinate
/// system. `perm` is **0-based** to keep the array directly indexable.
///
/// Only the **strict lower triangle** of L is populated — the unit
/// diagonal is implicit (`L_ii = 1`).
#[derive(Debug, Clone)]
pub struct FactorPattern {
    /// Matrix dimension (rows = cols).
    pub n: usize,
    /// Fill-reducing permutation, 0-based, length `n`. `perm[k]` is
    /// the original-variable row that landed at permuted-row `k`.
    pub perm: Vec<usize>,
    /// Row indices of L's strict-lower nonzeros, 1-based, permuted
    /// coordinates.
    pub l_irn: Vec<Index>,
    /// Column indices of L's strict-lower nonzeros, 1-based, permuted
    /// coordinates. Same length as `l_irn`.
    pub l_jcn: Vec<Index>,
    /// Optional numerical values aligned with `l_irn` / `l_jcn`. `None`
    /// when only the pattern was requested.
    pub l_vals: Option<Vec<Number>>,
}

/// Sparse matrix format that a backend wants its triplet/CSR data in.
/// Mirrors `SparseSymLinearSolverInterface::EMatrixFormat`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EMatrixFormat {
    /// Triplet (COO) of the lower triangle, 1-based indices
    /// (MA27 / MA57 / MUMPS convention).
    TripletFormat,
    /// CSR of the upper triangle, 0-based indices.
    CsrFormat0Offset,
    /// CSR of the upper triangle, 1-based indices.
    CsrFormat1Offset,
    /// Full CSR (lower + upper), 0-based indices.
    CsrFullFormat0Offset,
    /// Full CSR (lower + upper), 1-based indices.
    CsrFullFormat1Offset,
}

/// Backend-side trait. The lifecycle mirrors upstream's narrative
/// comment in `IpSparseSymLinearSolverInterface.hpp`:
///
/// 1. caller asks [`Self::matrix_format`].
/// 2. caller calls [`Self::initialize_structure`] once with `(ia, ja)`.
/// 3. caller takes the values pointer from
///    [`Self::values_array_mut`], fills it.
/// 4. caller calls [`Self::multi_solve`] with `new_matrix=true` for
///    each new value pattern.
/// 5. caller may query [`Self::number_of_neg_evals`] /
///    [`Self::increase_quality`] between solves.
///
/// `new_matrix=false` requests a back-substitution against the
/// existing factorization.
pub trait SparseSymLinearSolverInterface {
    /// Initialize backend internal structures for a matrix of given
    /// dimension and pattern.
    fn initialize_structure(
        &mut self,
        dim: Index,
        nonzeros: Index,
        ia: &[Index],
        ja: &[Index],
    ) -> ESymSolverStatus;

    /// Slice into which the caller writes the matrix nonzeros (in the
    /// same order as `ja` from [`Self::initialize_structure`]).
    fn values_array_mut(&mut self) -> &mut [Number];

    /// Hand the backend a complete set of nonzeros, in the same order as
    /// [`Self::values_array_mut`]. Equivalent to copying `vals` into that
    /// array, which is what the default does.
    ///
    /// gh#1441: a backend that keeps its own copy of the matrix can
    /// override this to read `vals` straight into it, and so never hold
    /// the staging array `values_array_mut` returns. Only that array is
    /// saved; the call order around [`Self::multi_solve`] is unchanged.
    fn set_values(&mut self, vals: &[Number]) {
        self.values_array_mut()[..vals.len()].copy_from_slice(vals);
    }

    /// Factor (if `new_matrix`) and back-substitute against `nrhs`
    /// right-hand sides packed in `rhs_vals` (length `nrhs * dim`).
    /// Solutions overwrite `rhs_vals`.
    #[allow(clippy::too_many_arguments)]
    fn multi_solve(
        &mut self,
        new_matrix: bool,
        ia: &[Index],
        ja: &[Index],
        nrhs: Index,
        rhs_vals: &mut [Number],
        check_neg_evals: bool,
        number_of_neg_evals: Index,
    ) -> ESymSolverStatus;

    /// Number of negative eigenvalues found in the most recent
    /// factorization. Caller must check [`Self::provides_inertia`]
    /// first.
    fn number_of_neg_evals(&self) -> Index;

    /// Ask the backend to use a more accurate (but slower) pivot
    /// strategy on the next solve. Returns `false` if the maximum
    /// quality is already reached.
    fn increase_quality(&mut self) -> bool;

    /// Whether this backend reports the number of negative
    /// eigenvalues post-factor.
    fn provides_inertia(&self) -> bool;

    /// gh#981: whether the most recent `Singular` report is one the
    /// factorization can vouch for — a pivot it found to be zero, i.e.
    /// a rank deficiency it measured — as opposed to an inertia count it
    /// declined to trust because the smallest pivot sat at the
    /// working-precision floor (pounce gh#540). The two call for
    /// different answers from the perturbation handler: `δ_c` repairs
    /// the first and is withdrawn when it fails to help with the second
    /// (gh#592). Defaults to `false` — the conservative answer, under
    /// which the handler behaves exactly as before this method existed.
    fn singularity_certified(&self) -> bool {
        false
    }

    /// gh#1460: whether the last factorization reported the number of
    /// negative eigenvalues it was asked for although that count is noise,
    /// by the same test that turns a *wrong* count into `Singular`
    /// (gh#540). The status is `Success` all the same. Only set when the
    /// factorization was asked to check the count. Defaults to `false`.
    fn inertia_match_is_noise(&self) -> bool {
        false
    }

    /// gh#1076: whether a zero pivot read under a *reused* scaling is
    /// confirmed by refactoring under a fresh one before it is reported.
    ///
    /// A backend that caches its scaling across factorizations on one
    /// pattern (feral's MC64 cache) can report a zero pivot that is an
    /// artefact of the cached vector rather than of the matrix. An IPM
    /// answers a `Singular` report by perturbing, which cannot remove such
    /// a pivot, so for it the re-check is right and is the default. The
    /// active-set QP factors deliberately rank-deficient working sets and
    /// repairs them itself; there the re-check is an extra factorization
    /// on every expected zero pivot and a moved trajectory, and it turns
    /// the check off. Defaults to a no-op: a backend without a scaling
    /// cache has nothing to re-check.
    fn set_reused_scaling_zero_pivot_recheck(&mut self, _on: bool) {}

    /// gh#1345: `nnz(L)` of the last successful factorization, if the
    /// backend reports it. `pounce-qp`'s Schur path compares its
    /// pattern-stable K_max against the compact one with it, and gives the
    /// stable layout up when its fill is out of proportion. Defaults to
    /// `None`. A backend that overrides it overrides
    /// [`Self::reports_factor_nnz`] too.
    fn factor_nnz(&self) -> Option<usize> {
        None
    }

    /// Whether [`Self::factor_nnz`] reports anything. Asked before the
    /// comparison's extra factorization, so a backend that cannot report
    /// fill is never asked to pay for one. Defaults to `false`.
    fn reports_factor_nnz(&self) -> bool {
        false
    }

    /// Floating-point operations of the last factorization, as the symbolic
    /// analysis counted them. `None` when the backend does not report it.
    fn factor_flops(&self) -> Option<f64> {
        None
    }

    /// What [`Self::factor_flops`] would be for the values now staged, from a
    /// symbolic analysis alone: no factorization, and nothing kept from it.
    /// `None` when the backend cannot say. `kkt_system=auto` compares two
    /// forms of the KKT system with it.
    fn predict_factor_flops(&mut self) -> Option<f64> {
        None
    }

    /// gh#1244: switch static pivoting (force-accepting a failing pivot in
    /// place instead of delaying it) on or off for the factorizations that
    /// follow.
    ///
    /// Static pivoting is safe for the convex interior point, whose reduced
    /// KKT is quasi-definite, and is what the convex IPM's backend turns on
    /// (pounce-feral's `for_convex_ipm`). It is not safe for a consumer that
    /// reads inertia off the factorization of an indefinite matrix: a
    /// force-accepted pivot can carry the wrong sign, so the inertia count is
    /// wrong. LP crossover hands the IPM's backend factory to the active-set
    /// bridge, and with static pivoting on every bridge solve of gh#1244's LP
    /// ended in exhausted inertia control. The bridge turns it off here.
    /// Defaults to a no-op: a backend without static pivoting has nothing to
    /// switch.
    fn set_static_pivoting(&mut self, _on: bool) {}

    /// Whether a blocked `multi_solve` of `nrhs` columns returns
    /// **bit-identical** results to `nrhs` separate `nrhs = 1` calls
    /// against the same factor.
    ///
    /// Backends that block the triangular substitution across columns
    /// reassociate the floating-point sums, so their batched answer is
    /// tolerance-equal but not bit-equal to the per-column one. That is
    /// fine for a caller that only wants *a* solution, and not fine for
    /// a caller batching purely to save time inside an iteration whose
    /// trajectory must not move: on a nonconvex problem the perturbation
    /// can select a different local optimum. `pooling_rt2stp` under MA57
    /// does exactly that (gh#729), landing on an objective 25% worse
    /// while still reporting `Optimal Solution Found`.
    ///
    /// Defaults to `false` — the conservative answer, so a new backend
    /// has to opt in deliberately rather than inherit a trajectory
    /// change by omission. This gates only opportunistic batching;
    /// callers that batch for their own reasons (`pounce-sensitivity`'s
    /// `jacrev` backward, where each cotangent is an independent
    /// question) do not consult it.
    /// The answer is allowed to depend on `nrhs`: a backend may run a
    /// bit-identical rank-1 cascade for narrow blocks and switch to a
    /// reassociating BLAS-3 panel kernel once the block is wide enough
    /// to pay for it. feral does exactly that.
    fn multi_solve_matches_single_solve(&self, _nrhs: usize) -> bool {
        false
    }

    /// Turn off any iterative refinement the backend does inside a solve.
    /// For a caller that factors a deliberately modified matrix and refines
    /// against the one it means, refining against the factored matrix only
    /// costs time. Default no-op, for backends that do none.
    fn disable_inner_refinement(&mut self) {}

    /// The caller scales every matrix it hands over, so the backend need not
    /// pick a scaling of its own. One the user asked for stays. Default no-op.
    fn matrix_arrives_scaled(&mut self) {}

    /// Required matrix layout. Caller marshals data into this format.
    fn matrix_format(&self) -> EMatrixFormat;

    /// Downcast seam: the concrete backend behind the trait object, for
    /// callers that need to inspect how it was configured.
    ///
    /// Defaults to `None`, so a backend is invisible here until it opts
    /// in; nothing in the solve path consults this.
    ///
    /// It exists because gh#825 had no observable symptom. A factory
    /// built its MA57 backend with `Ma57SolverInterface::new()` —
    /// hard-coded defaults — so all nine `ma57_*` options were accepted
    /// and discarded, and every arm of every solve came out identical to
    /// all seventeen digits. Configuration reaching a backend is not
    /// checkable through the rest of this trait: two differently
    /// configured factorizations are both just "a solution". This gives
    /// a test somewhere to stand. See
    /// `pounce-algorithm/tests/ma57_options_reach_the_backend.rs`.
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        None
    }

    /// Whether [`Self::determine_dependent_rows`] is supported.
    fn provides_degeneracy_detection(&self) -> bool {
        false
    }

    /// Find the linearly dependent rows of a constraint Jacobian `J`
    /// (the Ipopt-style degeneracy probe). `J` is `n_rows × n_cols`,
    /// supplied as a **1-based triplet** `(irn, jcn, vals)`; on
    /// success `c_deps` is filled with the **0-based** indices of a
    /// set of rows whose removal leaves `J` full row rank (each
    /// dropped row is a linear combination of the retained ones).
    ///
    /// Callers must check [`Self::provides_degeneracy_detection`]
    /// first. The default returns `FatalError`, matching upstream's
    /// "not supported" default; backends that implement this set
    /// `provides_degeneracy_detection() -> true`.
    fn determine_dependent_rows(
        &mut self,
        _n_rows: Index,
        _n_cols: Index,
        _irn: &[Index],
        _jcn: &[Index],
        _vals: &[Number],
        _c_deps: &mut Vec<Index>,
    ) -> ESymSolverStatus {
        ESymSolverStatus::FatalError
    }

    /// Snapshot of the most recent factor's L pattern and permutation.
    /// Backends that expose their factor data structures (e.g. feral)
    /// return `Some(_)`; backends that don't (e.g. MA57, which keeps
    /// its factors inside opaque Fortran work arrays) return `None`.
    /// Diagnostic-only — consumed by the `--dump kkt:*+L` path. Set
    /// `want_values=true` to populate [`FactorPattern::l_vals`].
    fn factor_pattern(&self, _want_values: bool) -> Option<FactorPattern> {
        None
    }
}
