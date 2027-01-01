//! `PdSensBacksolver` — `SensBacksolver` adapter over the converged
//! `PdFullSpaceSolver` from `pounce-algorithm`.
//!
//! This is the Phase B.2 piece tracked in
//! [pounce#16](https://github.com/jkitchin/pounce/issues/16): it lets
//! `pounce-sensitivity` drive backsolves against the real converged
//! KKT factor, replacing the synthetic [`crate::DenseLuBacksolver`]
//! used by Phase B.1 unit tests.
//!
//! # Use
//!
//! 1. Register an `on_converged` callback on `IpoptApplication` via
//!    [`pounce_algorithm::application::IpoptApplication::set_on_converged`].
//! 2. Inside the callback, build a `PdSensBacksolver` from the four
//!    handles passed in (`data`, `cq`, `nlp`, `&mut pd_solver`).
//! 3. Hand it to [`crate::SensApplication`] / a `SensStepCalc` /
//!    [`crate::compute_reduced_hessian`] like any other
//!    [`SensBacksolver`].
//!
//! Upstream `SensSimpleBacksolver`
//! ([`ref/Ipopt/contrib/sIPOPT/src/SensSimpleBacksolver.cpp`](../../../ref/Ipopt/contrib/sIPOPT/src/SensSimpleBacksolver.cpp))
//! is the analogous wrapper around `IpoptCalculatedQuantities` +
//! `PDSystemSolver` upstream.
//!
//! # Flat-slice ↔ `IteratesVector` mapping
//!
//! The full primal-dual state of pounce's IPM is the eight-block
//! compound `(x, s, λ_c, λ_d, z_l, z_u, v_l, v_u)` (see
//! [`pounce_algorithm::iterates_vector::IteratesVector`]). This
//! adapter packs / unpacks the flat slices that
//! [`crate::SensBacksolver`] takes as the concatenation
//! `x || s || λ_c || λ_d || z_l || z_u || v_l || v_u`, mirroring
//! upstream's `CompoundVector` layout (`IpCompoundVector.hpp`).
//!
//! # Reference
//!
//! Pirnay, H.; López-Negrete, R.; Biegler, L. T. (2012). *Optimal
//! sensitivity based on IPOPT*. Mathematical Programming Computation,
//! **4**(4), 307–331. DOI:
//! [10.1007/s12532-012-0043-2](https://doi.org/10.1007/s12532-012-0043-2).
//! Verified via Crossref on 2026-05-13.

use std::cell::RefCell;
use std::rc::Rc;

use pounce_algorithm::ipopt_cq::IpoptCqHandle;
use pounce_algorithm::ipopt_data::IpoptDataHandle;
use pounce_algorithm::iterates_vector::{IteratesVector, IteratesVectorMut};
use pounce_algorithm::kkt::pd_full_space_solver::{PdFullSpaceSolver, SigmaOverride};
use pounce_common::tagged::Tag;
use pounce_common::types::{Index, Number};
use pounce_linalg::dense_vector::DenseVector;
use pounce_nlp::ipopt_nlp::IpoptNlp;

use crate::backsolver::SensBacksolver;

/// Adapter from `PdFullSpaceSolver` to [`SensBacksolver`]. Holds
/// owning clones of the four pieces of the algorithm's converged
/// state, plus the 8-block iterate template used to allocate fresh
/// RHS / LHS vectors.
///
/// The PD solver lives behind an `Rc<RefCell<…>>` because
/// [`SensBacksolver::solve`] is `&self` but the upstream signature
/// for `PdFullSpaceSolver::solve` is `&mut self` (it caches the
/// last-solve dependency tags and the augsys-improved flag). The
/// `RefCell` is single-thread-only, single-borrow, exactly matching
/// the call pattern from `pounce-sensitivity`'s pipeline.
///
/// Owning (rather than borrowing) the four handles is what lets a
/// `PdSensBacksolver` outlive the `on_converged` callback frame —
/// required by the public `Solver` session API in `pounce-algorithm`,
/// which retains the backsolver for repeated `parametric_step` /
/// `kkt_solve` / `compute_reduced_hessian` calls after the IPM has
/// returned. The data, cq, and nlp handles are already
/// `Rc<RefCell<…>>` cheap-clone handles upstream, so this carries no
/// allocation overhead.
#[derive(Clone)]
pub struct PdSensBacksolver {
    /// Shared, interior-mutable handle to the converged PD solver.
    /// Cloned from `PdSearchDirCalc::pd_solver_rc()` at construction.
    pd: Rc<RefCell<PdFullSpaceSolver>>,
    data: IpoptDataHandle,
    cq: IpoptCqHandle,
    nlp: Rc<RefCell<dyn IpoptNlp>>,
    /// Block dimensions in `(x, s, y_c, y_d, z_l, z_u, v_l, v_u)` order.
    dims: [usize; 8],
    /// 8-block prototype used to mint fresh vectors with the same
    /// `VectorSpace`s as the converged iterate; cloned from
    /// `data.borrow().curr`.
    template: IteratesVector,
    /// Natural-units row/column scaling pair (pounce#128). The IPM's
    /// KKT factor is held in the NLP's internally **scaled** space
    /// (objective factor `df`, per-row constraint factors `dc` / `dd`
    /// from `nlp_scaling_method`; scaled multipliers `ỹ = (df/dc)·y`,
    /// `z̃ = df·z`, `ṽ = (df/dd)·v`, scaled slack `s̃ = dd·s`). The
    /// scaled 8-block primal-dual system is the two-sided diagonal
    /// scaling `K̃ = E K F` of the natural-units system, with
    /// per-block entries
    ///
    /// ```text
    ///        x      s        y_c      y_d     z_l/z_u   v_l/v_u
    /// E  =   df     df/dd_i  dc_i     dd_i    df        df
    /// F  =   1      1/dd_i   dc_i/df  dd_i/df 1/df      dd_r(j)/df
    /// ```
    ///
    /// (`dd_r(j)` = the d-row scaling of the j-th finite d-bound,
    /// through the `pd_l` / `pd_u` expansion). Hence
    /// `K⁻¹ = F K̃⁻¹ E`: scale the RHS by `E`, back-solve against the
    /// held factor, scale the result by `F`. Unlike a symmetric
    /// congruence this needs no square root, so it covers a negative
    /// `obj_scaling_factor` (maximization) and covers the z/v
    /// bound-multiplier rows exactly (those rows admit no symmetric
    /// diagonal: `K̃_{z,x} = df·Z·Pᵀ` but `K̃_{z,z} = X − x_L` is
    /// unscaled). `None` ⇔ scaling inactive, identity.
    ///
    /// **Variable scaling** (gh#486 stage 3) multiplies into the same
    /// pair. A change of variables `x̃ = d ⊙ x` contributes
    ///
    /// ```text
    ///        x      z_l/z_u          everything else
    /// E  =   1/d    1                1
    /// F  =   1/d    d_{px(j)}        1
    /// ```
    ///
    /// (`d_{px(j)}` = the factor of the variable carrying the j-th
    /// finite bound, through the `px_l` / `px_u` expansion). The `s`,
    /// `y_c`, `y_d`, `v_l` and `v_u` blocks are untouched because the
    /// substitution leaves `c`, `d` and their multipliers alone. The
    /// two contributions compose by elementwise product, in either
    /// order, because both are diagonal.
    conj: Option<Rc<ConjPair>>,
    /// Per-variable factors `d` the solve ran under (gh#486), in the
    /// algorithm's **var-x** space — i.e. already projected through
    /// the fixed-variable map, so entry `i` matches KKT row `i`.
    /// `None` ⇔ no variable scaling. Folded into [`Self::conj`] for
    /// the back-solves; kept here for the consumers that read the
    /// converged iterate and the model's matrices directly rather than
    /// through the factor (see [`crate::activity`]).
    d_var: Option<Rc<Vec<Number>>>,
    /// The same factors in the user TNLP's **full-x** space, the shape
    /// `finalize_solution_z_l` / `n_full_x`-length reports come in.
    /// `None` alongside [`Self::d_var`].
    d_full: Option<Rc<Vec<Number>>>,
    /// Var-x row of the variable each bound multiplier constrains,
    /// `z_l` entries then `z_u` entries, read off the `px_l` / `px_u`
    /// expansions. `None` when either expansion is not an
    /// `ExpansionMatrix` and the map cannot be recovered.
    bound_vars: Option<Rc<Vec<crate::backsolver::BoundRow>>>,
    /// The barrier geometry re-measured against the bounds the model
    /// declares, for a held iterate that came from crossover. `None` —
    /// meaning "read the calculated quantities as they stand" — on
    /// every solve that ended on an interior point. See
    /// [`DeclaredFrameBarrier`].
    declared: Option<Rc<DeclaredFrameBarrier>>,
    /// The barrier diagonals every sensitivity solve actually factors
    /// with: [`Self::declared`]'s pair when there is one, the
    /// calculated quantities otherwise, with [`sigma_pin_caps`]
    /// applied to both (gh#737). See [`EffectiveSigma`].
    sigma: EffectiveSigma,
    /// The diagonals [`Self::active_set_sigmas`] built last, kept so a
    /// repeated call with the same arguments hands back the same
    /// vectors. The factorization cache keys on the diagonal's tag, so
    /// a vector rebuilt on every call re-factors on every call, even
    /// when its values are unchanged. Shared between clones, which
    /// hold the same converged state.
    last_active_set: Rc<RefCell<Option<ActiveSetSigmas>>>,
}

/// The `x`-block diagonal and, when a slack bound is released, the
/// `s`-block one.
type PrimalDiagonals = (
    Rc<dyn pounce_linalg::Vector>,
    Option<Rc<dyn pounce_linalg::Vector>>,
);

/// One pair of diagonals [`PdSensBacksolver::active_set_sigmas`] built,
/// with the arguments and the iterate it was built from.
///
/// The build also reads [`PdSensBacksolver::declared`],
/// [`PdSensBacksolver::sigma`] and the slacks the cq computes from the
/// NLP's bounds. The key leaves them out because none of them changes
/// while a backsolver exists. A change that lets one of them change in
/// place has to add it to the key.
struct ActiveSetSigmas {
    /// Tags of the iterate's `x`, `s`, `z_l`, `z_u`, `v_l` and `v_u`,
    /// the vectors the diagonals and their slacks are computed from. A
    /// new iterate carries new tags, so the entry stops matching.
    iterate: [Tag; 6],
    /// The `released` argument, sorted, so the same set in another
    /// order matches.
    released: Vec<usize>,
    /// The `pinned` argument, sorted by row and then by value.
    pinned: Vec<(usize, Number)>,
    sigma_x: Rc<dyn pounce_linalg::Vector>,
    sigma_s: Option<Rc<dyn pounce_linalg::Vector>>,
}

/// Which of the four bound-multiplier blocks a compound KKT row falls
/// in. Produced by [`PdSensBacksolver::bound_block_of`], which is the
/// only place the block offsets are computed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BoundBlock {
    /// `z_l`: lower bound on a variable.
    ZL,
    /// `z_u`: upper bound on a variable.
    ZU,
    /// `v_l`: lower limit on an inequality row, carried by its slack.
    VL,
    /// `v_u`: upper limit on an inequality row, likewise.
    VU,
}

/// The barrier diagonals the sensitivity path factors with, after both
/// corrections that stand between the calculated quantities and the
/// matrix: gh#654's choice of *frame*, and gh#737's ceiling on how
/// stiff a pin the frame is allowed to report.
///
/// `None` in a block means "the calculated quantity as it stands" —
/// no crossover frame to substitute and nothing over the ceiling — so
/// an ordinary solve still factors against the cached `Σ` object and
/// keeps the tag-keyed factorization cache warm.
#[derive(Clone)]
struct EffectiveSigma {
    /// `x`-block diagonal, or `None` for `cq.curr_sigma_x()`.
    x: Option<Rc<dyn pounce_linalg::Vector>>,
    /// `s`-block diagonal, or `None` for `cq.curr_sigma_s()`.
    s: Option<Rc<dyn pounce_linalg::Vector>>,
    /// The gh#737 ceiling per var-x row, `INFINITY` where none applies.
    /// Kept because a *released* solve rebuilds one variable's `Σ`
    /// entry from the bounds that stay active, and a rebuilt entry has
    /// to land under the same ceiling the rest of the diagonal did.
    cap_x: Rc<Vec<Number>>,
    /// The same ceiling per entry of the `s` block, [`row_pin_caps`].
    cap_s: Rc<Vec<Number>>,
    /// `Σ_used / Σ_base` per var-x row — how much of each variable's
    /// barrier stiffness survived the ceiling. `1.0` wherever the
    /// ceiling did not bind, which is every entry of an uncapped
    /// solve. Read by
    /// [`PdSensBacksolver::rescale_bound_multipliers`] (gh#828); see
    /// there for why the multiplier block has to know.
    ratio_x: Rc<Vec<Number>>,
    /// [`Self::ratio_x`] for the `s` block.
    ratio_s: Rc<Vec<Number>>,
}

/// The operator a correction factors: both barrier diagonals built at
/// the predicted point, plus how much of each entry survived the
/// gh#737 ceiling.
///
/// The two ratios travel with the diagonals because they answer the
/// same question about the same operator — a solve that eliminates a
/// bound row into a *capped* diagonal has to read that row back
/// through the same cap, and separating the two is exactly the gh#828
/// defect. See [`PdSensBacksolver::rescale_bound_multipliers`].
pub(crate) struct CorrectorSigma {
    /// `x`-block diagonal at the predicted point.
    pub(crate) sigma_x: Rc<dyn pounce_linalg::Vector>,
    /// `s`-block diagonal at the predicted point.
    pub(crate) sigma_s: Rc<dyn pounce_linalg::Vector>,
    /// Per var-x row, the fraction of the uncapped diagonal the
    /// ceiling left standing; `1.0` where it did not bind.
    pub(crate) ratio_x: Vec<Number>,
    /// [`Self::ratio_x`] for the `s` block.
    pub(crate) ratio_s: Vec<Number>,
}

/// `Σ` and the active-bound slacks of a **crossed-over** iterate,
/// measured against the bounds the user declared rather than the ones
/// the barrier ran against (gh#654).
///
/// `bound_relax_factor` (default `1e-8`) widens every bound by `δ`
/// before the solve, and crossover (gh#612) then parks the iterate
/// exactly on the *declared* bound — a full `δ` inside the live relaxed
/// one. So the calculated quantities report a slack of exactly `δ` at
/// every active bound, where an interior iterate would have carried
/// `μ/z`, and the barrier diagonal `Σ = z/s` comes out as `z/δ` instead
/// of `z²/μ`. Since `δ` is capped at `constr_viol_tol` and `μ` ends near
/// `tol/(barrier_tol_factor+1)`, that is *looser* whenever `z·δ/μ > 1`,
/// which is the ordinary case.
///
/// `Σ` is the stiffness with which the barrier holds a bounded variable,
/// and a reduced Hessian read off the held factor carries a residual
/// error of exactly `O(1/Σ)` — the leftover of that pin being finite. So
/// the looser reading is a measurably less accurate covariance: on the
/// gh#654 fixture, `18x` at a bound multiplier of `4.5` and `396x` at
/// `994.5`, tracking `z·δ/μ` exactly.
///
/// The correction is the same one gh#646 applied to the reported
/// residuals: measure the crossed-over point in the frame it was solved
/// in. Nothing on the live iterate is touched — the relaxed bounds are
/// still what the algorithm ran against, and un-relaxing them after the
/// fact would mean replacing the NLP's bound `Rc`s and invalidating
/// every tag-keyed cache built on them. This is the consumer boundary
/// instead, where the question "how stiffly is this point held" is
/// actually being asked.
struct DeclaredFrameBarrier {
    /// Variable-bound contribution to the `x` diagonal.
    sigma_x: Rc<dyn pounce_linalg::Vector>,
    /// Inequality-row-bound contribution to the `s` diagonal. Relaxation
    /// widens `d_L` / `d_U` too, and crossover puts `s = d(x)` on the
    /// declared row bounds, so the row half of the defect is identical
    /// to the variable half.
    sigma_s: Rc<dyn pounce_linalg::Vector>,
    /// The declared-frame `x` slacks behind `sigma_x`, compressed in the
    /// `px_l` / `px_u` spaces. Kept because a *released* solve rebuilds
    /// one variable's `Σ` entry from the sides that stay active and has
    /// to rebuild it in the same frame.
    slack_x_l: Vec<Number>,
    slack_x_u: Vec<Number>,
    /// The same two, for the `s` block and the `pd_l` / `pd_u` spaces.
    /// A released **constraint** limit rebuilds its slack's `Σ` entry
    /// exactly as a released variable bound does, and a rebuild that
    /// reached for the live relaxed slacks while the diagonal it was
    /// patching came from the declared frame would mix the two frames
    /// in one vector -- the gh#654 defect, one block over.
    slack_s_l: Vec<Number>,
    slack_s_u: Vec<Number>,
}

/// Left/right diagonal pair for the natural-units back-solve; see the
/// `conj` field doc on [`PdSensBacksolver`]. Both vectors are
/// flat-KKT-length, in the `x‖s‖y_c‖y_d‖z_l‖z_u‖v_l‖v_u` packing.
struct ConjPair {
    /// `E`: multiplied into the RHS before the scaled-space solve.
    e: Vec<Number>,
    /// `F`: multiplied into the solution after the scaled-space solve.
    f: Vec<Number>,
}

impl PdSensBacksolver {
    /// The retained handles the activity classifier reads
    /// (crate-internal; see [`crate::activity`]).
    pub(crate) fn activity_handles(
        &self,
    ) -> (&IpoptDataHandle, &IpoptCqHandle, &Rc<RefCell<dyn IpoptNlp>>) {
        (&self.data, &self.cq, &self.nlp)
    }

    /// The barrier level the **reported point** sits on.
    ///
    /// Normally that is `IpoptData::curr_mu`: the solve stops on the
    /// `mu = 0` error with `mu` already driven to the floor, so the
    /// driver's last barrier parameter still describes the iterate it
    /// stopped at, and every complementarity product is within
    /// tolerance of it.
    ///
    /// It stops describing the iterate when a terminating path
    /// installs multipliers of its own. `ComputeFeasibilityMultipliers`
    /// (`IpIpoptAlg.cpp:893`, ported in gh#508) is the one that bites:
    /// on a square NLP -- `dim(x) == dim(y_c)`, so the objective is
    /// decorative and the answer is just the feasible point -- it zeroes
    /// all four bound-multiplier blocks, solves for the feasibility
    /// multipliers, and converges the check outright. A square problem
    /// can therefore be *reported solved at `mu = mu_init`* with every
    /// complementarity product identically zero, on iteration 1, having
    /// never reduced the barrier at all.
    ///
    /// Everything downstream that reads `curr_mu` then measures the
    /// point against a barrier it is not on. It is not cosmetic: the
    /// equation-11 barrier correction injects `mu` into the
    /// complementarity rows, and on such a point that term is pure
    /// error -- on the `cd_split_pin_mapping` fixture it flips the sign
    /// of the returned bound-multiplier step (`-1.004e-4` against a
    /// true `+1.004e-4`).
    ///
    /// Detected from the point, never from the problem's dimensions:
    /// bound rows present with every bound multiplier exactly zero is a
    /// state no barrier iterate can be in -- the algorithm holds
    /// `z > 0` strictly -- and is exactly what that path leaves behind.
    /// The barrier level there is `0`: the equation-11 correction has
    /// nothing to carry the step off, and the complementarity rows are
    /// already satisfied where they stand.
    ///
    /// The test is exact equality rather than a threshold on purpose.
    /// `curr_avrg_compl` was measured as the alternative and rejected:
    /// across the `pounce-sensitivity` suite it disagrees with
    /// `curr_mu` by up to 4.7x on ordinary terminations, so reading the
    /// barrier level off it would move every sensitivity result to fix
    /// one. The zeroing, by contrast, is assignment, not arithmetic.
    pub(crate) fn barrier_mu(&self) -> Number {
        let d = self.data.borrow();
        let mu = d.curr_mu;
        let Some(curr) = d.curr.as_ref() else {
            return mu;
        };
        let blocks = [&curr.z_l, &curr.z_u, &curr.v_l, &curr.v_u];
        let n_bound: Index = blocks.iter().map(|v| v.dim()).sum();
        if n_bound == 0 {
            // No bounds at all: there is no barrier either way, and the
            // complementarity blocks the caller would shift are empty.
            return mu;
        }
        if blocks.iter().all(|v| v.amax() == 0.0) {
            return 0.0;
        }
        mu
    }

    /// Construct from the four handles handed in by the `on_converged`
    /// callback. Errors if `data` has no `curr` (i.e. the algorithm
    /// never reached an iterate — should not happen on
    /// `SolveSucceeded`) or the NLP reports scaling data inconsistent
    /// with the converged iterate (see [`Self::natural_units_conj`]).
    pub fn new(
        data: &IpoptDataHandle,
        cq: &IpoptCqHandle,
        nlp: &Rc<RefCell<dyn IpoptNlp>>,
        pd: Rc<RefCell<PdFullSpaceSolver>>,
    ) -> Result<Self, String> {
        let curr = data
            .borrow()
            .curr
            .clone()
            .ok_or_else(|| "no current iterate at convergence".to_string())?;
        let dims = [
            curr.x.dim() as usize,
            curr.s.dim() as usize,
            curr.y_c.dim() as usize,
            curr.y_d.dim() as usize,
            curr.z_l.dim() as usize,
            curr.z_u.dim() as usize,
            curr.v_l.dim() as usize,
            curr.v_u.dim() as usize,
        ];
        let (d_var, d_full) = Self::variable_factors(nlp, &dims)?;
        let conj = Self::natural_units_conj(nlp, &dims, d_var.as_ref().map(|v| v.as_slice()))?;
        let bound_vars = Self::bound_variable_rows(nlp, &dims);
        let declared = Self::declared_frame_barrier(data, nlp, &dims);
        // read out first: the Jacobians the ceiling takes borrow the NLP
        let df = nlp.borrow().obj_scaling_factor();
        let sigma = Self::effective_sigma(cq, declared.as_ref(), &dims, df);
        Ok(Self {
            pd,
            data: Rc::clone(data),
            cq: Rc::clone(cq),
            nlp: Rc::clone(nlp),
            dims,
            template: curr,
            conj,
            d_var,
            d_full,
            bound_vars,
            declared,
            sigma,
            last_active_set: Rc::new(RefCell::new(None)),
        })
    }

    /// Pick the frame (gh#654) and apply the ceiling (gh#737), once,
    /// at construction: both diagonals are functions of the converged
    /// state alone, and every solve has to factor against the same
    /// object for the factorization cache to hold.
    fn effective_sigma(
        cq: &IpoptCqHandle,
        declared: Option<&Rc<DeclaredFrameBarrier>>,
        dims: &[usize; 8],
        df: Number,
    ) -> EffectiveSigma {
        let cap_x = Rc::new(sigma_pin_caps(cq, dims[0], df));
        let base_x = match declared {
            Some(d) => Rc::clone(&d.sigma_x),
            None => cq.borrow().curr_sigma_x(),
        };
        let base_s = match declared {
            Some(d) => Rc::clone(&d.sigma_s),
            None => cq.borrow().curr_sigma_s(),
        };
        let cap_s = Rc::new(row_pin_caps(cq, dims[1], df));
        let cap_of_s = |i: usize| cap_s.get(i).copied().unwrap_or(Number::INFINITY);
        let cap_of_x = |i: usize| cap_x.get(i).copied().unwrap_or(Number::INFINITY);
        let ratio_x = Rc::new(cap_ratio(&base_x, &cap_of_x));
        let ratio_s = Rc::new(cap_ratio(&base_s, &cap_of_s));
        let x = cap_sigma(&base_x, &cap_of_x).or_else(|| declared.map(|d| Rc::clone(&d.sigma_x)));
        let s = cap_sigma(&base_s, &cap_of_s).or_else(|| declared.map(|d| Rc::clone(&d.sigma_s)));
        EffectiveSigma {
            x,
            s,
            cap_x,
            cap_s,
            ratio_x,
            ratio_s,
        }
    }

    /// Re-measure `Σ` against the declared bounds when the held iterate
    /// came from crossover; `None` otherwise, and `None` whenever the
    /// NLP does not report its declared box (the fallback is then the
    /// calculated quantities, i.e. the pre-gh#654 behaviour).
    ///
    /// Deliberately gated on crossover rather than applied everywhere:
    /// an *interior* iterate is not near the declared bounds in any
    /// useful sense — it can sit up to `δ` **outside** one — and its
    /// `μ/z` standoff is the barrier's own geometry, which is the right
    /// thing to read. Only a purified point has the declared frame as
    /// its own.
    fn declared_frame_barrier(
        data: &IpoptDataHandle,
        nlp: &Rc<RefCell<dyn IpoptNlp>>,
        dims: &[usize; 8],
    ) -> Option<Rc<DeclaredFrameBarrier>> {
        let (curr, from_crossover) = {
            let d = data.borrow();
            (d.curr.clone()?, d.curr_from_crossover)
        };
        if !from_crossover {
            return None;
        }
        let nlp_ref = nlp.borrow();
        let (x_l, x_u) = nlp_ref.declared_x_bounds()?;
        let (d_l, d_u) = nlp_ref.declared_d_bounds()?;
        if x_l.len() != dims[4]
            || x_u.len() != dims[5]
            || d_l.len() != dims[6]
            || d_u.len() != dims[7]
        {
            return None;
        }
        let (sigma_x, slack_x_l, slack_x_u) = declared_frame_sigma(
            &*nlp_ref.px_l(),
            &*nlp_ref.px_u(),
            &*curr.x,
            &x_l,
            &x_u,
            &*curr.z_l,
            &*curr.z_u,
            dims[0],
        );
        let (sigma_s, slack_s_l, slack_s_u) = declared_frame_sigma(
            &*nlp_ref.pd_l(),
            &*nlp_ref.pd_u(),
            &*curr.s,
            &d_l,
            &d_u,
            &*curr.v_l,
            &*curr.v_u,
            dims[1],
        );
        Some(Rc::new(DeclaredFrameBarrier {
            sigma_x,
            sigma_s,
            slack_x_l,
            slack_x_u,
            slack_s_l,
            slack_s_u,
        }))
    }

    /// The barrier diagonals to factor with — [`Self::sigma`], which
    /// is the declared-frame pair when the held iterate came from
    /// crossover and the calculated quantities otherwise, either way
    /// under gh#737's ceiling. A block that needed neither correction
    /// stays `None`, which is what [`SigmaOverride::default`] carries
    /// and what leaves the cached diagonal in place.
    fn sigma_override(&self) -> SigmaOverride {
        SigmaOverride {
            x: self.sigma.x.clone(),
            s: self.sigma.s.clone(),
        }
    }

    /// Put the four bound-multiplier blocks of a scaled-space solution
    /// into the same frame the operator was factored in (gh#828).
    ///
    /// `PdFullSpaceSolver` eliminates the bound rows into the `x` / `s`
    /// diagonal and recovers them afterwards as
    /// `dz = r_z/s − (z/s)·dx`. That recovery re-derives `z/s` straight
    /// off the iterate, which is right exactly when the diagonal it
    /// eliminated into *was* `Σ = Σ z/s` — and under the gh#737 ceiling
    /// it is not. The solve then holds the capped bound softly and
    /// reads its multiplier back stiffly, and the two disagree by the
    /// cap ratio.
    ///
    /// The measured cost is not subtle. On gh#828's fixture a strongly
    /// active bound with `Σ = 2.5e12` capped to `7.0e5` came back with
    /// `dz = 1.78e7` against a true `0`, growing as `A⁻²` as the row
    /// coefficient shrank — enough that `correct_step` opened on a
    /// stationarity residual of `1.78e7`, failed to improve it in one
    /// chord step, and handed the caller back its own uncorrected
    /// input at every budget.
    ///
    /// Consistency asks for the capped bound's complementarity row to
    /// read `s·dz + r·z·dx = r_z` — the same `r` the diagonal was
    /// scaled by — so the fix adds `(1 − r)·(z/s)·dx` back onto each
    /// affected row. `r == 1` wherever the ceiling did not bind, which
    /// is every row of an uncapped solve, so this is exactly a no-op
    /// off the capped path.
    ///
    /// Scoped to the solves that carry [`Self::sigma_override`]. A
    /// *released* or *pinned* diagonal is not a rescaling of the base
    /// one — a released entry is rebuilt from the bounds that stay
    /// active and a pinned entry is raised by an addend — so no single
    /// per-variable ratio describes it, and those paths are left in the
    /// frame they already had.
    ///
    /// Returns `false` when a ratio is in force and the correction
    /// could **not** be applied — an unexpected vector or matrix type
    /// behind a block, a missing iterate — and every caller fails the
    /// solve on it. Skipping quietly would put back exactly the defect
    /// this exists to fix, with no signal: `Σ` capped, the multiplier
    /// rows read back uncapped, and an answer that looks like every
    /// other. `true` whenever every ratio is `1.0`, which is the whole
    /// of an uncapped solve and costs one pass over two slices.
    #[must_use]
    pub(crate) fn rescale_bound_multipliers(
        &self,
        lhs: &mut [Number],
        ratio_x: &[Number],
        ratio_s: &[Number],
    ) -> bool {
        let unit = |r: &[Number]| r.iter().all(|&v| v == 1.0);
        if unit(ratio_x) && unit(ratio_s) {
            return true;
        }
        let off = self.offsets();
        let d = self.data.borrow();
        let Some(curr) = d.curr.as_ref() else {
            return false;
        };
        let cq_ref = self.cq.borrow();
        let nlp_ref = self.nlp.borrow();
        let dense = |v: &dyn pounce_linalg::Vector| -> Option<Vec<Number>> {
            v.as_any()
                .downcast_ref::<DenseVector>()
                .map(|d| d.expanded_values())
        };
        let rows = |m: &dyn pounce_linalg::Matrix| -> Option<Vec<usize>> {
            m.as_any()
                .downcast_ref::<pounce_linalg::expansion_matrix::ExpansionMatrix>()
                .map(|e| {
                    e.expanded_pos_indices()
                        .iter()
                        .map(|&i| i as usize)
                        .collect()
                })
        };
        // `sign` is the one the expansion carries: a lower bound folds
        // in as `−z·dx` and an upper one as `+z·dx`.
        let mut fix = |p: &dyn pounce_linalg::Matrix,
                       z: &dyn pounce_linalg::Vector,
                       slack: &dyn pounce_linalg::Vector,
                       ratio: &[Number],
                       primal_lo: usize,
                       block_lo: usize,
                       block_hi: usize,
                       sign: Number|
         -> bool {
            if block_hi == block_lo || ratio.iter().all(|&v| v == 1.0) {
                return true;
            }
            let (Some(pos), Some(zv), Some(sv)) = (rows(p), dense(z), dense(slack)) else {
                return false;
            };
            // The expansion's rows ARE the block, one per bound; a
            // mismatch means the index arithmetic below is against the
            // wrong layout, so say so rather than scatter into it.
            if pos.len() != block_hi - block_lo {
                return false;
            }
            for (k, &i) in pos.iter().enumerate() {
                let (Some(&r), Some(&zk), Some(&sk)) = (ratio.get(i), zv.get(k), sv.get(k)) else {
                    return false;
                };
                if r == 1.0 || sk == 0.0 || !sk.is_finite() {
                    continue;
                }
                let dx = lhs[primal_lo + i];
                lhs[block_lo + k] += sign * (1.0 - r) * (zk / sk) * dx;
            }
            true
        };
        fix(
            &*nlp_ref.px_l(),
            &*curr.z_l,
            &*cq_ref.curr_slack_x_l(),
            ratio_x,
            off[0],
            off[4],
            off[5],
            1.0,
        ) && fix(
            &*nlp_ref.px_u(),
            &*curr.z_u,
            &*cq_ref.curr_slack_x_u(),
            ratio_x,
            off[0],
            off[5],
            off[6],
            -1.0,
        ) && fix(
            &*nlp_ref.pd_l(),
            &*curr.v_l,
            &*cq_ref.curr_slack_s_l(),
            ratio_s,
            off[1],
            off[6],
            off[7],
            1.0,
        ) && fix(
            &*nlp_ref.pd_u(),
            &*curr.v_u,
            &*cq_ref.curr_slack_s_u(),
            ratio_s,
            off[1],
            off[7],
            off[8],
            -1.0,
        )
    }

    /// Whether the held-factor back-solve may run
    /// `PdFullSpaceSolver`'s iterative refinement.
    ///
    /// Refinement iterates `x += K^-1 r` and measures `r` against the
    /// system it thinks it is solving. That is only the system this
    /// factor factors when no `SigmaOverride` is in play: after
    /// crossover (gh#654) the barrier diagonal is replaced with the
    /// declared-frame one, so the residual is taken against a matrix
    /// the held factor does not decompose, the loop cannot converge,
    /// and it escalates instead of improving anything. Same reason the
    /// release path (`solve_released_inner`) never refines.
    ///
    /// So the test is on the override itself and not on where it came
    /// from. It read `declared.is_none()` while crossover was the only
    /// thing that could produce one; gh#737's ceiling is a second, and
    /// it fires on an ordinary solve with `declared` empty. On the
    /// gh#737 fixture that combination returned `7.97e22` for a step of
    /// `-0.21` -- refinement escalating against the uncapped matrix,
    /// exactly the failure this predicate exists to prevent. Declared
    /// still implies an override, so this stays equivalent wherever it
    /// was already right.
    fn may_refine(&self) -> bool {
        self.sigma.x.is_none() && self.sigma.s.is_none()
    }

    /// The `x`-block barrier diagonal in the frame the held iterate
    /// belongs to, under the [`sigma_pin_caps`] ceiling. Crate-internal
    /// because [`crate::activity`] reads `Σ` straight off the iterate
    /// rather than through the factor, and the two must not disagree
    /// about which bounds the point is measured against or about how
    /// stiffly it is held there.
    pub(crate) fn barrier_sigma_x(&self) -> Rc<dyn pounce_linalg::Vector> {
        match self.sigma.x.as_ref() {
            Some(v) => Rc::clone(v),
            None => self.cq.borrow().curr_sigma_x(),
        }
    }

    /// [`Self::barrier_sigma_x`] for the `s` block.
    pub(crate) fn barrier_sigma_s(&self) -> Rc<dyn pounce_linalg::Vector> {
        match self.sigma.s.as_ref() {
            Some(v) => Rc::clone(v),
            None => self.cq.borrow().curr_sigma_s(),
        }
    }

    /// Shared body of the two released solves. `shift` moves the
    /// released multipliers onto their x rows, which the step needs and
    /// a Schur complement's unit vectors must not get.
    fn solve_released_inner(
        &self,
        released: &[usize],
        rhs: &[Number],
        lhs: &mut [Number],
        shift: bool,
    ) -> bool {
        if rhs.len() != self.dim() || lhs.len() != self.dim() {
            return false;
        }
        // Nothing released is an ordinary solve. Taking this early lets
        // callers route every solve through here without paying a
        // re-factorization for a step that releases nothing.
        if released.is_empty() {
            let scaled = self.engine_rhs(rhs);
            return self.solve_scaled_space(&scaled, lhs)
                && self.bound_multipliers_of_released(released, &[], &scaled, lhs)
                && self.to_natural_units(lhs);
        }
        // Both diagonals: a released row can bound a slack rather than
        // a variable, and taking its `z / s` off the `x` block would
        // leave the constraint limit still enforced (gh#928). `None`
        // in the `s` slot is the ordinary case and keeps the cached
        // factorization key.
        let Some((sigma, sigma_s)) = self.released_sigmas(released) else {
            return false;
        };
        self.solve_released_prebuilt(released, &[], sigma, sigma_s, None, rhs, lhs, shift)
    }

    /// [`Self::solve_released_inner`] with the released `Σ` supplied by
    /// the caller. Repeated solves against ONE released operator must
    /// pass the same `Rc` every time: the factorization cache keys on
    /// the sigma object's tag, so a sigma rebuilt per call forces a
    /// re-factorization per call, while a held one factorizes once and
    /// back-solves thereafter.
    ///
    /// `raised` names the primal rows whose diagonal carries a path pin's
    /// addend, see [`Self::bound_multipliers_of_released`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn solve_released_prebuilt(
        &self,
        released: &[usize],
        raised: &[usize],
        sigma: Rc<dyn pounce_linalg::Vector>,
        sigma_s: Option<Rc<dyn pounce_linalg::Vector>>,
        ratios: Option<(&[Number], &[Number])>,
        rhs: &[Number],
        lhs: &mut [Number],
        shift: bool,
    ) -> bool {
        if rhs.len() != self.dim() || lhs.len() != self.dim() {
            return false;
        }
        let mut scaled = self.engine_rhs(rhs);
        // A released bound's multiplier is fixed at zero, so its row
        // has no equation and the right-hand side there is meaningless.
        // It is also dangerous: the elimination folds a multiplier
        // row's entry in as r_z / s, and at a tightly active bound the
        // barrier-correction term every parametric right-hand side
        // carries, -mu on each bound row, folds to -mu / s = -z by
        // complementarity, an order-one injection into the released
        // variable's equation. Measured on a two-variable QP that bent
        // the released direction from the analytic [1.227, 0.454] to
        // [1.154, 0.194].
        for &r in released {
            if r < scaled.len() {
                scaled[r] = 0.0;
            }
        }
        if shift && !self.shift_released_rhs(released, &mut scaled) {
            return false;
        }
        if !self.solve_released_scaled(sigma, sigma_s, &scaled, lhs) {
            return false;
        }
        match ratios {
            None => {
                if !self.bound_multipliers_of_released(released, raised, &scaled, lhs) {
                    return false;
                }
            }
            // In scaled space, before the natural-units conjugation: the
            // ceiling ratio is a property of the operator that was
            // factored, and `z / s` is read off the iterate in the frame
            // that operator lives in (gh#828).
            Some((rx, rs)) => {
                if !self.rescale_bound_multipliers(lhs, rx, rs) {
                    return false;
                }
            }
        }
        self.to_natural_units(lhs)
    }

    /// A right-hand side in natural units, in the frame the factor is in.
    fn engine_rhs(&self, rhs: &[Number]) -> Vec<Number> {
        match self.conj.as_ref() {
            Some(c) => rhs.iter().zip(c.e.iter()).map(|(&r, &e)| r * e).collect(),
            None => rhs.to_vec(),
        }
    }

    /// The inverse for a solution, in place. Always `true`, so it chains.
    fn to_natural_units(&self, lhs: &mut [Number]) -> bool {
        if let Some(c) = self.conj.as_ref() {
            for (l, &f) in lhs.iter_mut().zip(c.f.iter()) {
                *l *= f;
            }
        }
        true
    }

    /// Write the bound-multiplier rows of a released solve, read off the
    /// stationarity rows rather than the complementarity ones.
    ///
    /// The solver recovers a multiplier as `dz = (r_z - z dx) / s`. Where
    /// the bound is held tightly `z / s` is `1e10` and up, `dx` is what
    /// is left of a cancellation, and this solve cannot be refined (see
    /// [`Self::solve_released_scaled`]), so the product is the rounding
    /// error of `dx` carried up by `z / s`. It is also the wrong factor
    /// where the diagonal went under the stiffness ceiling (gh#828). The
    /// walk takes its breakpoints from these rows, so after one release
    /// the next one was placed by noise: a rate of `-37` came back as
    /// `+29`.
    ///
    /// The row of the variable says the same thing with no large factor
    /// in it: `dz_L - dz_U = (W + delta) dx + J' dy - r`. Where both
    /// sides of a variable are bounded, the side with the smaller
    /// multiplier keeps its complementarity value, which is accurate
    /// there, and the other takes the rest. The row of a released bound is
    /// left as it came: `-(z/s) dx`, whose sign tells the refinement that
    /// the step takes the variable off that bound.
    ///
    /// `raised` rows are left as they are. Their diagonal carries an
    /// addend that belongs to no bound.
    fn bound_multipliers_of_released(
        &self,
        released: &[usize],
        raised: &[usize],
        rhs: &[Number],
        lhs: &mut [Number],
    ) -> bool {
        let Some(rows) = self.bound_vars.as_deref() else {
            return false;
        };
        let off = self.offsets();
        let [delta_x, delta_s, _, _] = self.kkt_perturbations();
        let mut x = self.template.x.make_new();
        let mut y_c = self.template.y_c.make_new();
        let mut y_d = self.template.y_d.make_new();
        let mut row = self.template.x.make_new();
        if !(write_rhs_box(&mut x, &lhs[off[0]..off[1]])
            && write_rhs_box(&mut y_c, &lhs[off[2]..off[3]])
            && write_rhs_box(&mut y_d, &lhs[off[3]..off[4]]))
        {
            return false;
        }
        let multiplier = {
            let data = self.data.borrow();
            let (Some(w), Some(curr)) = (data.w.as_ref(), data.curr.as_ref()) else {
                return false;
            };
            w.mult_vector(1.0, &*x, 0.0, &mut *row);
            let cq = self.cq.borrow();
            cq.curr_jac_c()
                .trans_mult_vector(1.0, &*y_c, 1.0, &mut *row);
            cq.curr_jac_d()
                .trans_mult_vector(1.0, &*y_d, 1.0, &mut *row);
            let mut z = vec![0.0; off[8] - off[4]];
            let at = |k: usize| off[k] - off[4]..off[k + 1] - off[4];
            if !(read_res_block(&*curr.z_l, &mut z[at(4)])
                && read_res_block(&*curr.z_u, &mut z[at(5)])
                && read_res_block(&*curr.v_l, &mut z[at(6)])
                && read_res_block(&*curr.v_u, &mut z[at(7)]))
            {
                return false;
            }
            z
        };
        // What the two sides of each primal row have to add up to,
        // lower minus upper.
        let mut balance = vec![0.0; off[2]];
        if !read_res_block(&*row, &mut balance[off[0]..off[1]]) {
            return false;
        }
        for i in off[0]..off[1] {
            balance[i] += delta_x * lhs[i] - rhs[i];
        }
        for (k, i) in (off[1]..off[2]).enumerate() {
            balance[i] = delta_s * lhs[i] - lhs[off[3] + k] - rhs[i];
        }
        // The held side of each primal row: the larger multiplier of the
        // ones that stay.
        let mut held: Vec<Option<usize>> = vec![None; off[2]];
        for (k, b) in rows.iter().enumerate() {
            if b.var_row >= off[2] || !(off[4]..off[8]).contains(&b.row) {
                return false;
            }
            if released.contains(&b.row) {
                continue;
            }
            let z = |k: usize| multiplier[rows[k].row - off[4]];
            if held[b.var_row].is_none_or(|h| z(h) < z(k)) {
                held[b.var_row] = Some(k);
            }
        }
        for (k, b) in rows.iter().enumerate() {
            if held[b.var_row] != Some(k) && !released.contains(&b.row) {
                balance[b.var_row] -= if b.lower { lhs[b.row] } else { -lhs[b.row] };
            }
        }
        for (i, k) in held.iter().enumerate() {
            if let Some(k) = k
                && !raised.contains(&i)
            {
                let b = &rows[*k];
                lhs[b.row] = if b.lower { balance[i] } else { -balance[i] };
            }
        }
        true
    }

    /// The diagonal a *path* pin puts on one primal KKT row: the
    /// stiffest entry the row's own couplings still survive, which is
    /// [`sigma_pin_cap`] of the largest constraint coefficient the row
    /// carries.
    ///
    /// A variable in no constraint row reports no ceiling at all
    /// (gh#653), and `INFINITY` here is not a stiffer pin but a `NaN`
    /// in the factorization. Those get [`sigma_pin_cap`] at a unit
    /// coefficient -- a pin the coordinate moves under by
    /// `eps * SIGMA_PIN_HEADROOM` per unit of force, which is roundoff.
    ///
    /// The addend is the ceiling itself rather than something under
    /// it, so [`pinned_entry`] returns the ceiling exactly and the
    /// capped diagonal differs from the uncapped one by the factor
    /// `cap / (had + cap)`. On a bound the walk *reaches* -- the only
    /// kind it pins -- `had` is the base point's barrier term for a
    /// bound that was inactive there, order one against a ceiling of
    /// order `1e13`, so that factor is `1 - 1e-13` and the multiplier
    /// rows need no [`Self::rescale_bound_multipliers`] pass.
    fn path_pin_add(&self, row: usize) -> Number {
        let cap = match row.checked_sub(self.dims[0]) {
            None => self.sigma.cap_x.get(row),
            Some(k) => self.sigma.cap_s.get(k),
        };
        match cap {
            Some(&cap) if cap.is_finite() => cap,
            _ => sigma_pin_cap(1.0, self.obj_scaling_factor()),
        }
    }

    /// Body of [`SensBacksolver::solve_released_pinned`]: the
    /// released solve, with each pinned primal row's diagonal raised
    /// to [`Self::path_pin_add`].
    ///
    /// # Why raising the diagonal costs nothing in accuracy
    ///
    /// This is the *operator*, not the pin. The caller applies the
    /// same exact Schur row on top of it -- `K w - E du = r`,
    /// `Eᵀ w = 0` -- and `Eᵀ w = 0` says every pinned coordinate of
    /// `w` is zero, so the term this function added,
    /// `Σ_pin E Eᵀ w`, is identically zero at the solution. The
    /// system actually solved is the released one, and `du` comes back
    /// in the very same frame and units the unregularized pin reports
    /// it in. Nothing has to be converted, and a walk that takes the
    /// plain operator on one segment and this one on the next keeps
    /// accumulating a single `h.mult`.
    ///
    /// What the added diagonal buys is that `K⁻¹` exists at all.
    /// Releasing a bound takes its `Sigma` off the diagonal; on a
    /// model with no curvature two released variables sharing a
    /// constraint row are left with linearly dependent stationarity
    /// rows, and a Schur complement `-Eᵀ K⁻¹ E` cannot be built from a
    /// singular `K` (gh#930). The diagonal has to be reachable, not
    /// merely large -- [`Self::path_pin_add`] is the gh#737 ceiling,
    /// the stiffest entry the row's own couplings survive.
    ///
    /// `issue_930_two_curvature_free_releases.rs` measures the two
    /// operators against each other on a fixture where both run, and
    /// the answer against a re-solve at the perturbed parameter.
    fn solve_released_pinned_inner(
        &self,
        released: &[usize],
        pinned: &[usize],
        rhs: &[Number],
        lhs: &mut [Number],
    ) -> bool {
        if pinned.is_empty() {
            return false;
        }
        let n_p = self.dims[0] + self.dims[1];
        // A pin is a primal row by contract; anything past the `s`
        // block is a multiplier row and has no diagonal to raise.
        if pinned.iter().any(|&r| r >= n_p) {
            return false;
        }
        let pins: Vec<(usize, Number)> =
            pinned.iter().map(|&r| (r, self.path_pin_add(r))).collect();
        let Some((sigma_x, sigma_s)) = self.active_set_sigmas(released, &pins) else {
            return false;
        };
        self.solve_released_prebuilt(released, pinned, sigma_x, sigma_s, None, rhs, lhs, false)
    }

    /// The barrier's **primal** diagonals with each released bound's
    /// own `z / s` taken off the quantity it constrains -- rebuilt
    /// rather than subtracted, since a quantity bounded on both sides
    /// contributes twice and only one side is being released.
    ///
    /// The second slot is the `s`-block diagonal a released
    /// **constraint** limit needs, and is `None` when nothing in
    /// `released` bounds a slack.
    ///
    /// Both the starting diagonal and the slacks the surviving sides are
    /// rebuilt from come from the frame the held iterate belongs to
    /// (gh#654): mixing a declared-frame `Σ` with relaxed-frame slacks
    /// would leave the released variable pinned in one frame and its
    /// neighbours in the other.
    ///
    /// `None` is load-bearing rather than a shortcut: the
    /// factorization cache keys on the diagonal object's tag, so
    /// handing back a freshly built `s` vector that is numerically
    /// identical to the cached one would re-factorize every solve.
    pub(crate) fn released_sigmas(
        &self,
        released: &[usize],
    ) -> Option<(
        Rc<dyn pounce_linalg::Vector>,
        Option<Rc<dyn pounce_linalg::Vector>>,
    )> {
        self.active_set_sigmas(released, &[])
    }

    /// Which bound block a multiplier row falls in, and its index
    /// inside that block's compressed vector.
    ///
    /// `bound_variable_rows` emits the four groups in block order and
    /// records only the compound row, so this is where a row is turned
    /// back into "the `k`th entry of `z_u`". Doing that arithmetic at
    /// the use site is what the `z`-only version did -- `row -
    /// base_row - dims[4]` -- and that expression silently returns a
    /// `z_u` index for a `v_l` row, which is a real number that
    /// indexes a real vector and is wrong.
    fn bound_block_of(&self, row: usize) -> Option<(BoundBlock, usize)> {
        let z_l = self.dims[0] + self.dims[1] + self.dims[2] + self.dims[3];
        let z_u = z_l + self.dims[4];
        let v_l = z_u + self.dims[5];
        let v_u = v_l + self.dims[6];
        let end = v_u + self.dims[7];
        if row >= z_l && row < z_u {
            Some((BoundBlock::ZL, row - z_l))
        } else if row >= z_u && row < v_l {
            Some((BoundBlock::ZU, row - z_u))
        } else if row >= v_l && row < v_u {
            Some((BoundBlock::VL, row - v_l))
        } else if row >= v_u && row < end {
            Some((BoundBlock::VU, row - v_u))
        } else {
            None
        }
    }

    /// [`Self::released_sigmas`], also raising the diagonal on
    /// variables a step brings onto a bound.
    ///
    /// The two directions an active set can move are the same
    /// modification to one diagonal. A bound that leaves has its
    /// `z / s` taken off the quantity it constrains, and a bound that
    /// becomes active has one put on, so a single vector describes
    /// both and a single factorization serves the whole correction.
    /// The two arguments are in different index spaces and both are
    /// `usize`: `released` holds compound KKT rows of bound
    /// multipliers, `pinned` holds var-x rows. Passing one where the
    /// other belongs is not a type error and will not be caught here.
    ///
    /// Returns both primal diagonals, because a released row can bound
    /// a slack rather than a variable (gh#928): `g(x) <= cap` puts its
    /// multiplier in `v_u` and its `z / s` on the `s` diagonal, and
    /// releasing it has to come off the block it was added to. The `s`
    /// half is `None` whenever `released` touches no slack bound,
    /// which is every call this had before constraint rows were
    /// reported and every call on a model with no inequality limits.
    ///
    /// `pinned` is a **primal** KKT row, not a var-x row, and the two
    /// spaces coincide only below `dims[0]`. A constraint's own limit
    /// is a bound on its slack (gh#928), so its pin belongs on the `s`
    /// diagonal; writing it into the `x` diagonal at whatever index it
    /// happens to equal is the gh#450 neighbouring-variable hazard one
    /// block over. The loop below decides the block rather than
    /// assuming it.
    ///
    /// A call with the same `released` set, the same `pinned` set and
    /// the same iterate as the previous one returns the vectors that
    /// call built, so the solves along one stretch of a path factor
    /// once and back-solve after that. The order of either argument
    /// does not matter.
    fn active_set_sigmas(
        &self,
        released: &[usize],
        pinned: &[(usize, Number)],
    ) -> Option<PrimalDiagonals> {
        let iterate = {
            let d = self.data.borrow();
            let c = d.curr.as_ref()?;
            [
                c.x.get_tag(),
                c.s.get_tag(),
                c.z_l.get_tag(),
                c.z_u.get_tag(),
                c.v_l.get_tag(),
                c.v_u.get_tag(),
            ]
        };
        let mut released_key = released.to_vec();
        released_key.sort_unstable();
        let mut pinned_key = pinned.to_vec();
        pinned_key.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
        if let Some(last) = self.last_active_set.borrow().as_ref()
            && last.iterate == iterate
            && last.released == released_key
            && last.pinned == pinned_key
        {
            return Some((Rc::clone(&last.sigma_x), last.sigma_s.clone()));
        }
        let (sigma_x, sigma_s) = self.build_active_set_sigmas(released, pinned)?;
        *self.last_active_set.borrow_mut() = Some(ActiveSetSigmas {
            iterate,
            released: released_key,
            pinned: pinned_key,
            sigma_x: Rc::clone(&sigma_x),
            sigma_s: sigma_s.clone(),
        });
        Some((sigma_x, sigma_s))
    }

    /// The body of [`Self::active_set_sigmas`], which builds new vectors
    /// on every call.
    fn build_active_set_sigmas(
        &self,
        released: &[usize],
        pinned: &[(usize, Number)],
    ) -> Option<PrimalDiagonals> {
        use pounce_linalg::dense_vector::DenseVectorSpace;
        let rows = self.bound_vars.as_deref()?;
        let dense = |v: Rc<dyn pounce_linalg::Vector>| -> Option<Vec<Number>> {
            v.as_any()
                .downcast_ref::<DenseVector>()
                .map(|d| d.expanded_values())
        };
        let n_x = self.dims[0];
        let mut sigma_x = dense(self.barrier_sigma_x())?;
        // Built only if a slack bound is actually released; see
        // `released_sigmas` on why an untouched `None` matters.
        let mut sigma_s: Option<Vec<Number>> = None;
        let (slack_x_l, slack_x_u, slack_s_l, slack_s_u) = match self.declared.as_ref() {
            Some(d) => (
                d.slack_x_l.clone(),
                d.slack_x_u.clone(),
                d.slack_s_l.clone(),
                d.slack_s_u.clone(),
            ),
            None => {
                let cq_ref = self.cq.borrow();
                (
                    dense(cq_ref.curr_slack_x_l())?,
                    dense(cq_ref.curr_slack_x_u())?,
                    dense(cq_ref.curr_slack_s_l())?,
                    dense(cq_ref.curr_slack_s_u())?,
                )
            }
        };
        let (z_l, z_u, v_l, v_u) = {
            let d = self.data.borrow();
            let curr = d.curr.as_ref()?;
            (
                dense(Rc::clone(&curr.z_l))?,
                dense(Rc::clone(&curr.z_u))?,
                dense(Rc::clone(&curr.v_l))?,
                dense(Rc::clone(&curr.v_u))?,
            )
        };
        // Rebuild each released quantity's entry from its bounds that
        // stay active, rather than subtracting the released bound's
        // `z / s` from the cached total. The subtraction differences
        // two numbers of order `z / s`, 1e7 and up at a tightly
        // active bound, and its correctness rests on the cache having
        // built its total from bitwise-identical products. Rebuilding
        // makes the released side an exact zero by construction and
        // depends on nothing about the cache.
        for &r in released {
            let br = rows.iter().find(|b| b.row == r)?;
            let mut fresh = 0.0;
            for other in rows.iter().filter(|b| b.var_row == br.var_row) {
                if released.contains(&other.row) {
                    continue;
                }
                let (blk, k) = self.bound_block_of(other.row)?;
                let (z, s) = match blk {
                    BoundBlock::ZL => (*z_l.get(k)?, *slack_x_l.get(k)?),
                    BoundBlock::ZU => (*z_u.get(k)?, *slack_x_u.get(k)?),
                    BoundBlock::VL => (*v_l.get(k)?, *slack_s_l.get(k)?),
                    BoundBlock::VU => (*v_u.get(k)?, *slack_s_u.get(k)?),
                };
                if s == 0.0 || !s.is_finite() {
                    return None;
                }
                fresh += z / s;
            }
            // Under the same ceiling the rest of the diagonal is held
            // to (gh#737): a rebuilt entry is `z/s` off the iterate
            // like any other, and a released variable is the one most
            // likely to be reached through a constraint row.
            if br.var_row < n_x {
                let cap = self
                    .sigma
                    .cap_x
                    .get(br.var_row)
                    .copied()
                    .unwrap_or(Number::INFINITY);
                *sigma_x.get_mut(br.var_row)? = fresh.min(cap);
            } else {
                let ss = match sigma_s.as_mut() {
                    Some(v) => v,
                    None => sigma_s.insert(dense(self.barrier_sigma_s())?),
                };
                let k = br.var_row - n_x;
                *ss.get_mut(k)? = fresh.min(*self.sigma.cap_s.get(k)?);
            }
        }
        for &(var_row, add) in pinned {
            // `var_row` is a *primal* KKT row, so it reaches past the
            // `x` block into `s` for a constraint's own limit. Writing
            // one into the `x` diagonal at whatever index it happens
            // to equal is the gh#450 neighbouring-variable hazard, so
            // the block is decided here rather than assumed.
            if var_row < n_x {
                let cap = self
                    .sigma
                    .cap_x
                    .get(var_row)
                    .copied()
                    .unwrap_or(Number::INFINITY);
                let slot = sigma_x.get_mut(var_row)?;
                *slot = pinned_entry(*slot, add, cap);
            } else {
                // Same ceiling the `s` diagonal was built under.
                let ss = match sigma_s.as_mut() {
                    Some(v) => v,
                    None => sigma_s.insert(dense(self.barrier_sigma_s())?),
                };
                let k = var_row - n_x;
                let slot = ss.get_mut(k)?;
                *slot = pinned_entry(*slot, add, *self.sigma.cap_s.get(k)?);
            }
        }
        let pack = |vals: &[Number]| -> Rc<dyn pounce_linalg::Vector> {
            let space = DenseVectorSpace::new(vals.len() as Index);
            let mut out = DenseVector::new(space);
            out.values_mut().copy_from_slice(vals);
            Rc::new(out) as Rc<dyn pounce_linalg::Vector>
        };
        Some((pack(&sigma_x), sigma_s.as_deref().map(pack)))
    }

    /// Zero the released multipliers' own rows of a scaled-space
    /// right-hand side and move each multiplier onto its variable's x
    /// row.
    ///
    /// Dropping `sigma` gives the released *matrix*; the released
    /// right-hand side still wants the multiplier moved across. The
    /// elimination folds a multiplier row in as `r_z / s`, so zeroing
    /// that row and adding the multiplier to the x row directly reaches
    /// the same place without `s` appearing at all -- which is the
    /// whole point of re-factoring rather than downdating.
    fn shift_released_rhs(&self, released: &[usize], rhs: &mut [Number]) -> bool {
        let Some(rows) = self.bound_vars.as_deref() else {
            return false;
        };
        if rows.is_empty() {
            return false;
        }
        let d = self.data.borrow();
        let Some(curr) = d.curr.as_ref() else {
            return false;
        };
        let dense = |v: &Rc<dyn pounce_linalg::Vector>| -> Option<Vec<Number>> {
            v.as_any()
                .downcast_ref::<DenseVector>()
                .map(|x| x.expanded_values())
        };
        let (Some(z_l), Some(z_u), Some(v_l), Some(v_u)) = (
            dense(&curr.z_l),
            dense(&curr.z_u),
            dense(&curr.v_l),
            dense(&curr.v_u),
        ) else {
            return false;
        };
        for &r in released {
            let Some(br) = rows.iter().find(|b| b.row == r) else {
                return false;
            };
            // Which block the row lives in decides which multiplier
            // vector to read; `br.var_row` is already the compound row
            // of the primal quantity that carries it, `x` block or `s`
            // block, so the shift below needs no second case.
            let Some((blk, k)) = self.bound_block_of(r) else {
                return false;
            };
            let Some(&z) = (match blk {
                BoundBlock::ZL => z_l.get(k),
                BoundBlock::ZU => z_u.get(k),
                BoundBlock::VL => v_l.get(k),
                BoundBlock::VU => v_u.get(k),
            }) else {
                return false;
            };
            if r >= rhs.len() || br.var_row >= rhs.len() {
                return false;
            }
            rhs[r] = 0.0;
            // the sign the primal row carries this side's multiplier with
            rhs[br.var_row] += if br.lower { -z } else { z };
        }
        true
    }

    /// One back-solve against the re-factored system, in the solver's
    /// internal scaled space.
    fn solve_released_scaled(
        &self,
        sigma: Rc<dyn pounce_linalg::Vector>,
        sigma_s: Option<Rc<dyn pounce_linalg::Vector>>,
        rhs: &[Number],
        lhs: &mut [Number],
    ) -> bool {
        let off = self.offsets();
        let rhs_mut0 = self.template.make_new_zeroed();
        let mut rhs_iv = rhs_mut0.freeze();
        let mut res_iv = self.template.make_new_zeroed();
        if !(write_rhs_block(&mut rhs_iv.x, &rhs[off[0]..off[1]])
            && write_rhs_block(&mut rhs_iv.s, &rhs[off[1]..off[2]])
            && write_rhs_block(&mut rhs_iv.y_c, &rhs[off[2]..off[3]])
            && write_rhs_block(&mut rhs_iv.y_d, &rhs[off[3]..off[4]])
            && write_rhs_block(&mut rhs_iv.z_l, &rhs[off[4]..off[5]])
            && write_rhs_block(&mut rhs_iv.z_u, &rhs[off[5]..off[6]])
            && write_rhs_block(&mut rhs_iv.v_l, &rhs[off[6]..off[7]])
            && write_rhs_block(&mut rhs_iv.v_u, &rhs[off[7]..off[8]]))
        {
            return false;
        }
        if !self.pd.borrow_mut().solve_with_sigma(
            &self.data,
            &self.cq,
            &self.nlp,
            1.0,
            0.0,
            &rhs_iv,
            &mut res_iv,
            // NOT refined: the release path asks the held factor
            // for the solution of a *different* system (one bound
            // released), so the refinement loop would measure a
            // residual against a matrix this factor does not factor,
            // stagnate, and escalate. See `solve_scaled_space` for
            // why the ordinary back-solves do refine.
            /* allow_inexact = */
            true,
            /* improve_solution = */ false,
            SigmaOverride {
                x: Some(sigma),
                // The release is an x-block operation; the row block
                // keeps whichever frame the held iterate belongs to,
                // unless the caller built its own (the corrector's
                // predicted-point pair).
                s: sigma_s.or_else(|| self.sigma_override().s),
            },
        ) {
            return false;
        }
        read_res_block(&*res_iv.x, &mut lhs[off[0]..off[1]])
            && read_res_block(&*res_iv.s, &mut lhs[off[1]..off[2]])
            && read_res_block(&*res_iv.y_c, &mut lhs[off[2]..off[3]])
            && read_res_block(&*res_iv.y_d, &mut lhs[off[3]..off[4]])
            && read_res_block(&*res_iv.z_l, &mut lhs[off[4]..off[5]])
            && read_res_block(&*res_iv.z_u, &mut lhs[off[5]..off[6]])
            && read_res_block(&*res_iv.v_l, &mut lhs[off[6]..off[7]])
            && read_res_block(&*res_iv.v_u, &mut lhs[off[7]..off[8]])
    }

    /// The corrector's barrier diagonals, both blocks, built at the
    /// CURRENT iterate, which during a correction is the predicted
    /// point. The stored [`Self::sigma`] pair is deliberately not
    /// consulted: it is frozen at the base point for the back-solves
    /// through the held factor, and a correction factors its own
    /// operator, so the frame rule and the ceiling are re-derived
    /// where that operator lives. Declared-frame slacks when the held
    /// iterate came from crossover (gh#654; the declared bounds are
    /// constants, so the frame follows the iterate), the calculated
    /// quantities otherwise, and the gh#737 ceiling applied from the
    /// Jacobians at the same point. Released rows need no handling:
    /// the correction zeroes their multipliers in the packed iterate,
    /// so their sides contribute nothing. Pinned rows are raised
    /// under the same ceiling. Always fresh objects, because the
    /// factorization cache keys on their tags and a cached vector
    /// could resolve to a factor built at another iterate. How much of
    /// each entry the ceiling left standing comes back with them, in
    /// the same [`CorrectorSigma`], because the solve that folds a
    /// bound row into one of these diagonals has to read that row back
    /// through the same cap (gh#828).
    pub(crate) fn corrector_sigma(&self, pinned: &[(usize, Number)]) -> Option<CorrectorSigma> {
        use pounce_linalg::dense_vector::DenseVectorSpace;
        let dense = |v: Rc<dyn pounce_linalg::Vector>| -> Option<Vec<Number>> {
            v.as_any()
                .downcast_ref::<DenseVector>()
                .map(|d| d.expanded_values())
        };
        let (live_x, live_s) = if self.declared.is_some() {
            let nlp_ref = self.nlp.borrow();
            let (x_l, x_u) = nlp_ref.declared_x_bounds()?;
            let (d_l, d_u) = nlp_ref.declared_d_bounds()?;
            let d = self.data.borrow();
            let curr = d.curr.as_ref()?;
            let (sx, _, _) = declared_frame_sigma(
                &*nlp_ref.px_l(),
                &*nlp_ref.px_u(),
                &*curr.x,
                &x_l,
                &x_u,
                &*curr.z_l,
                &*curr.z_u,
                self.dims[0],
            );
            let (ss, _, _) = declared_frame_sigma(
                &*nlp_ref.pd_l(),
                &*nlp_ref.pd_u(),
                &*curr.s,
                &d_l,
                &d_u,
                &*curr.v_l,
                &*curr.v_u,
                self.dims[1],
            );
            (sx, ss)
        } else {
            let c = self.cq.borrow();
            (c.curr_sigma_x(), c.curr_sigma_s())
        };
        let caps = sigma_pin_caps(&self.cq, self.dims[0], self.obj_scaling_factor());
        let caps_s = row_pin_caps(&self.cq, self.dims[1], self.obj_scaling_factor());
        let mut x = dense(live_x)?;
        // What the diagonal would have been with no ceiling, kept
        // entry by entry so the multiplier rows can be read back in
        // the frame the operator is actually built in (gh#828).
        let mut base_x = x.clone();
        for (i, v) in x.iter_mut().enumerate() {
            let c = caps.get(i).copied().unwrap_or(Number::INFINITY);
            if *v > c {
                *v = c;
            }
        }
        let mut s = dense(live_s)?;
        let mut base_s = s.clone();
        for (v, &c) in s.iter_mut().zip(&caps_s) {
            if *v > c {
                *v = c;
            }
        }
        // `var_row` is a *primal* KKT row and the primal blocks are
        // `x` then `s`, so a pin on a constraint's own limit lands in
        // the second diagonal. Indexing `x` with it would be the
        // gh#450 neighbouring-entry hazard one block over.
        for &(var_row, add) in pinned {
            if var_row < self.dims[0] {
                let c = caps.get(var_row).copied().unwrap_or(Number::INFINITY);
                let slot = x.get_mut(var_row)?;
                *slot = pinned_entry(*slot, add, c);
                *base_x.get_mut(var_row)? += add;
            } else {
                let k = var_row - self.dims[0];
                let slot = s.get_mut(k)?;
                *slot = pinned_entry(*slot, add, *caps_s.get(k)?);
                *base_s.get_mut(k)? += add;
            }
        }
        let pack = |vals: Vec<Number>| -> Rc<dyn pounce_linalg::Vector> {
            let mut out = DenseVector::new(DenseVectorSpace::new(vals.len() as Index));
            out.values_mut().copy_from_slice(&vals);
            Rc::new(out) as Rc<dyn pounce_linalg::Vector>
        };
        Some(CorrectorSigma {
            ratio_x: surviving_fraction(&base_x, &x),
            ratio_s: surviving_fraction(&base_s, &s),
            sigma_x: pack(x),
            sigma_s: pack(s),
        })
    }

    /// The solver's inertia-correction handler, for a caller that factors
    /// its own matrix and has to put the handler back after.
    pub(crate) fn perturbation_handler(
        &self,
    ) -> Rc<RefCell<pounce_algorithm::kkt::perturbation_handler::PdPerturbationHandler>> {
        self.pd.borrow().perturbation_handler()
    }

    /// A natural-units compound vector, packed as a frozen
    /// `IteratesVector` in the algorithm's scaled frame, so a caller
    /// can install it as the current iterate. The corrector uses this
    /// to assemble its operator at the predicted point.
    pub(crate) fn pack_natural(
        &self,
        flat: &[Number],
    ) -> Option<pounce_algorithm::iterates_vector::IteratesVector> {
        let scaled: Vec<Number> = match self.natural_units_factor() {
            None => flat.to_vec(),
            Some(f) => flat
                .iter()
                .zip(f)
                .map(|(&v, &s)| if s == 0.0 { v } else { v / s })
                .collect(),
        };
        self.pack_public(&scaled).ok().map(|iv| iv.freeze())
    }

    /// The primal KKT row behind every bound multiplier: `z_l`, `z_u`
    /// through the `px_l` / `px_u` expansions into the `x` block, then
    /// `v_l`, `v_u` through `pd_l` / `pd_u` into the `s` block.
    /// `None` when any of the four is not an `ExpansionMatrix` or
    /// reports the wrong length -- the release half then stays off
    /// rather than guessing a mapping.
    ///
    /// The `v` half is here because a limit written as a **constraint
    /// row** -- `g(x) <= cap` -- is a bound like any other, on the
    /// slack rather than on a variable, and reporting only the `z`
    /// half left every such limit watched by nothing: no breakpoint,
    /// no release, and a step straight through the cap with an empty
    /// record (gh#928). The `s` block sits immediately after `x` in
    /// the compound vector, so the (x, s) prefix is one contiguous box
    /// and the walk needs no second index space to cover it -- which
    /// is exactly why `var_row` is documented as a primal KKT row
    /// rather than a var-x one.
    ///
    /// The four groups are emitted in block order, so
    /// [`Self::bound_row_offsets`] can recover which block a row
    /// belongs to and its position within that block without this
    /// function storing either.
    fn bound_variable_rows(
        nlp: &Rc<RefCell<dyn IpoptNlp>>,
        dims: &[usize; 8],
    ) -> Option<Rc<Vec<crate::backsolver::BoundRow>>> {
        let nlp_ref = nlp.borrow();
        let z_l_off = dims[0] + dims[1] + dims[2] + dims[3];
        let v_l_off = z_l_off + dims[4] + dims[5];
        let mut out = Vec::with_capacity(dims[4] + dims[5] + dims[6] + dims[7]);
        // (expansion, block width, multiplier-row offset, lower?,
        //  primal-block base, primal-block width)
        for (pm, n_v, off, lower, base, width) in [
            (nlp_ref.px_l(), dims[4], z_l_off, true, 0, dims[0]),
            (
                nlp_ref.px_u(),
                dims[5],
                z_l_off + dims[4],
                false,
                0,
                dims[0],
            ),
            (nlp_ref.pd_l(), dims[6], v_l_off, true, dims[0], dims[1]),
            (
                nlp_ref.pd_u(),
                dims[7],
                v_l_off + dims[6],
                false,
                dims[0],
                dims[1],
            ),
        ] {
            if n_v == 0 {
                continue;
            }
            let em = pm
                .as_any()
                .downcast_ref::<pounce_linalg::expansion_matrix::ExpansionMatrix>()?;
            let pos = em.expanded_pos_indices();
            if pos.len() != n_v {
                return None;
            }
            for (k, &p) in pos.iter().enumerate() {
                let p = p as usize;
                if p >= width {
                    return None;
                }
                out.push(crate::backsolver::BoundRow {
                    row: off + k,
                    var_row: base + p,
                    lower,
                });
            }
        }
        Some(Rc::new(out))
    }

    /// Read the variable factors the solve ran under off the NLP and
    /// project them into the algorithm's var-x space (gh#486 stage 3).
    ///
    /// Returns `(None, None)` when no variable scaling is active.
    /// Errors when the reported vector does not match the NLP's own
    /// full-x width, or when the projection does not fill the `x`
    /// block: either would silently mis-pair a factor with a variable,
    /// which is the whole failure mode this plumbing exists to avoid.
    #[allow(clippy::type_complexity)]
    fn variable_factors(
        nlp: &Rc<RefCell<dyn IpoptNlp>>,
        dims: &[usize; 8],
    ) -> Result<(Option<Rc<Vec<Number>>>, Option<Rc<Vec<Number>>>), String> {
        let nlp_ref = nlp.borrow();
        let Some(d_full) = nlp_ref.variable_scaling() else {
            return Ok((None, None));
        };
        let n_full = nlp_ref.n_full_x() as usize;
        if d_full.len() != n_full {
            return Err(format!(
                "variable scaling length {} != n_full_x {}",
                d_full.len(),
                n_full
            ));
        }
        // NaN is not a "no-op" factor and neither is zero; the wrapper
        // refuses both at setup, so seeing one here means the vector
        // did not come from the wrapper that ran.
        if let Some(bad) = d_full.iter().find(|v| !v.is_finite() || **v <= 0.0) {
            return Err(format!(
                "variable scaling factor {bad} is not finite and positive"
            ));
        }
        let mut d_var = vec![Number::NAN; dims[0]];
        for (full, &factor) in d_full.iter().enumerate() {
            if let Some(var) = nlp_ref.full_x_to_var_x(full as Index) {
                let slot = d_var.get_mut(var as usize).ok_or_else(|| {
                    format!("var-x index {var} outside x block of width {}", dims[0])
                })?;
                *slot = factor;
            }
        }
        if let Some(pos) = d_var.iter().position(|v| v.is_nan()) {
            return Err(format!(
                "variable scaling left var-x column {pos} of {} unmapped",
                dims[0]
            ));
        }
        Ok((Some(Rc::new(d_var)), Some(Rc::new(d_full))))
    }

    /// The per-variable factors the held solve ran under, in the
    /// algorithm's **var-x** space (one entry per `x`-block KKT row),
    /// or `None` when no variable scaling was active (gh#486).
    pub fn variable_scaling(&self) -> Option<&[Number]> {
        self.d_var.as_deref().map(|v| v.as_slice())
    }

    /// [`Self::variable_scaling`] in the user TNLP's **full-x** space:
    /// the shape of an `n_full_x`-length report, with the columns the
    /// solve dropped as fixed still present.
    pub fn variable_scaling_full(&self) -> Option<&[Number]> {
        self.d_full.as_deref().map(|v| v.as_slice())
    }

    /// Build the natural-units scaling pair `(E, F)` from the NLP's
    /// effective scaling and the variable factors `d_var` the solve
    /// ran under (see the field doc on [`Self::conj`]).
    /// Returns `Ok(None)` when no scaling is active. Errors when the
    /// NLP reports scaling data inconsistent with the converged
    /// iterate's block dimensions (would silently corrupt every
    /// back-solve) or a zero/non-finite `df`.
    fn natural_units_conj(
        nlp: &Rc<RefCell<dyn IpoptNlp>>,
        dims: &[usize; 8],
        d_var: Option<&[Number]>,
    ) -> Result<Option<Rc<ConjPair>>, String> {
        let nlp_ref = nlp.borrow();
        let df = nlp_ref.obj_scaling_factor();
        let dc = nlp_ref.c_scale_vec();
        let dd = nlp_ref.d_scale_vec();
        // `d_var` counts as active scaling on its own: a solve with
        // unit objective and row factors but a change of variables
        // still holds its factor in scaled coordinates.
        if df == 1.0 && dc.is_none() && dd.is_none() && d_var.is_none() {
            return Ok(None);
        }
        // df may be negative (obj_scaling_factor < 0 means maximize);
        // the two-sided scaling needs no square root, only df ≠ 0.
        if !df.is_finite() || df == 0.0 {
            return Err(format!("invalid obj_scaling_factor {df}"));
        }
        if let Some(v) = &dc {
            if v.len() != dims[2] {
                return Err(format!("c_scale length {} != y_c dim {}", v.len(), dims[2]));
            }
        }
        if let Some(v) = &dd {
            if v.len() != dims[3] || dims[1] != dims[3] {
                return Err(format!(
                    "d_scale length {} != y_d dim {} (s dim {})",
                    v.len(),
                    dims[3],
                    dims[1]
                ));
            }
        }
        if let Some(d) = d_var {
            if d.len() != dims[0] {
                return Err(format!(
                    "variable scaling length {} != x dim {}",
                    d.len(),
                    dims[0]
                ));
            }
        }
        // Per-entry source scale for a compressed bound-multiplier
        // block: entry j of z_l / v_l covers the row
        // `px_l.expanded_pos[j]` / `pd_l.expanded_pos[j]` of `src`.
        // Used for the v blocks (source `d_scale`, indexed by
        // inequality row) and the z blocks (source `d_var`, indexed by
        // var-x column).
        let bound_row_scale = |pm: Rc<dyn pounce_linalg::matrix::Matrix>,
                               src: Option<&[Number]>,
                               n_v: usize,
                               which: &str|
         -> Result<Vec<Number>, String> {
            let Some(vals) = src else {
                return Ok(vec![1.0; n_v]);
            };
            if n_v == 0 {
                return Ok(Vec::new());
            }
            let Some(em) = pm
                .as_any()
                .downcast_ref::<pounce_linalg::expansion_matrix::ExpansionMatrix>()
            else {
                return Err(format!("{which} is not an ExpansionMatrix"));
            };
            let pos = em.expanded_pos_indices();
            if pos.len() != n_v {
                return Err(format!(
                    "{which} expansion length {} != {} block dim {}",
                    pos.len(),
                    which,
                    n_v
                ));
            }
            pos.iter()
                .map(|&r| {
                    vals.get(r as usize).copied().ok_or_else(|| {
                        format!(
                            "{which} expansion row {r} out of scale-vector range {}",
                            vals.len()
                        )
                    })
                })
                .collect()
        };
        let vl_dd = bound_row_scale(nlp_ref.pd_l(), dd.as_deref(), dims[6], "pd_l")?;
        let vu_dd = bound_row_scale(nlp_ref.pd_u(), dd.as_deref(), dims[7], "pd_u")?;
        // The variable factor carried by each finite x-bound, through
        // the same expansion (gh#486). `d_var` indexes var-x columns,
        // and `px_l` / `px_u` say which column each z entry belongs to.
        let zl_dx = bound_row_scale(nlp_ref.px_l(), d_var, dims[4], "px_l")?;
        let zu_dx = bound_row_scale(nlp_ref.px_u(), d_var, dims[5], "px_u")?;
        drop(nlp_ref);

        let total: usize = dims.iter().sum();
        let mut e = Vec::with_capacity(total);
        let mut f = Vec::with_capacity(total);
        // x block: E = df/d_i, F = 1/d_i. `df` is the objective scale;
        // the `1/d_i` on both sides is the change of variables —
        // `∇f̃ = ∇f ⊘ d` puts the RHS in scaled units and `x = x̃ ⊘ d`
        // brings the solution back.
        match d_var {
            Some(d) => {
                e.extend(d.iter().map(|&di| df / di));
                f.extend(d.iter().map(|&di| 1.0 / di));
            }
            None => {
                e.extend(std::iter::repeat_n(df, dims[0]));
                f.extend(std::iter::repeat_n(1.0, dims[0]));
            }
        }
        // s block: E = df/dd_i, F = 1/dd_i (slacks live in scaled d-space).
        match &dd {
            Some(v) => {
                e.extend(v.iter().map(|&ddi| df / ddi));
                f.extend(v.iter().map(|&ddi| 1.0 / ddi));
            }
            None => {
                e.extend(std::iter::repeat_n(df, dims[1]));
                f.extend(std::iter::repeat_n(1.0, dims[1]));
            }
        }
        // y_c block: E = dc_i, F = dc_i/df.
        match &dc {
            Some(v) => {
                e.extend(v.iter().copied());
                f.extend(v.iter().map(|&dci| dci / df));
            }
            None => {
                e.extend(std::iter::repeat_n(1.0, dims[2]));
                f.extend(std::iter::repeat_n(1.0 / df, dims[2]));
            }
        }
        // y_d block: E = dd_i, F = dd_i/df.
        match &dd {
            Some(v) => {
                e.extend(v.iter().copied());
                f.extend(v.iter().map(|&ddi| ddi / df));
            }
            None => {
                e.extend(std::iter::repeat_n(1.0, dims[3]));
                f.extend(std::iter::repeat_n(1.0 / df, dims[3]));
            }
        }
        // z_l / z_u blocks: E = df, F = d_{px(j)}/df (z̃ = (df/d)·z,
        // and the slack diagonal x̃ − x̃_L = d·(x − x_L) carries the
        // variable factor, so the two cancel in the row and leave it
        // identical to the natural one — E takes no `d` at all).
        // Without variable scaling this is the pre-#486 `F = 1/df`:
        // bounds on x are unscaled and the slack diagonal is shared.
        e.extend(std::iter::repeat_n(df, dims[4] + dims[5]));
        f.extend(zl_dx.iter().map(|&dx| dx / df));
        f.extend(zu_dx.iter().map(|&dx| dx / df));
        // v_l / v_u blocks: E = df, F = dd_r/df (ṽ = (df/dd)·v and the
        // slack diagonal s̃ − d̃_l = dd·(s − d_l) carries the d-row
        // scale).
        e.extend(std::iter::repeat_n(df, dims[6] + dims[7]));
        f.extend(vl_dd.iter().map(|&ddr| ddr / df));
        f.extend(vu_dd.iter().map(|&ddr| ddr / df));
        Ok(Some(Rc::new(ConjPair { e, f })))
    }

    /// Effective objective scaling factor `df` of the converged NLP
    /// (1.0 when no scaling is active).
    pub fn obj_scaling_factor(&self) -> Number {
        self.nlp.borrow().obj_scaling_factor()
    }

    /// Effective NLP scaling at convergence:
    /// `(obj_scaling_factor, c_scale, d_scale)`. The vectors are
    /// `None` when the corresponding block carries no row scaling.
    pub fn nlp_scaling(&self) -> (Number, Option<Vec<Number>>, Option<Vec<Number>>) {
        let n = self.nlp.borrow();
        (
            n.obj_scaling_factor(),
            n.c_scale_vec().map(|v| v.to_vec()),
            n.d_scale_vec().map(|v| v.to_vec()),
        )
    }

    /// Inertia-correction perturbations `(δ_x, δ_s, δ_c, δ_d)` baked
    /// into the held KKT factor (the IPM's `current_perturbation`
    /// state at convergence). All zero ⇔ the final factorization was
    /// unregularized and the natural-units back-solves invert the
    /// exact KKT matrix. Nonzero ⇔ the factor carries a (scaled-space)
    /// regularization, so sensitivity outputs — covariance in
    /// particular — are perturbed and no longer exactly
    /// scaling-invariant; consumers should check this before trusting
    /// `-inv(reduced_hessian)` on ill-conditioned problems
    /// (pounce#128 follow-up).
    pub fn kkt_perturbations(&self) -> [Number; 4] {
        let p = self.data.borrow().perturbations;
        [p.delta_x, p.delta_s, p.delta_c, p.delta_d]
    }

    /// Map user-facing 0-based `g(x)` indices of parameter-pin
    /// equality constraints to flat KKT rows **and** the pin rows'
    /// `dc_i` scaling factors, in one pass. The KKT row of pin `i` is
    /// `n_x + n_s + c_block_idx`, i.e. the matching `y_c` slot, found
    /// through `IpoptNlp::full_g_to_c_block` so the c/d split's row
    /// permutation is honored (pounce#128 follow-up: the previous
    /// direct `n_x + n_s + g_idx` mapping silently picked wrong rows
    /// when inequalities preceded the pins). The scales are 1.0 when
    /// no constraint scaling is active; they relate the natural and
    /// solver-space reduced Hessians via
    /// `H̃_ij = (df / (dc_i·dc_j)) · H_ij`. Errors when a pin index
    /// is out of range or refers to an inequality row.
    pub fn pin_rows_and_c_scales(
        &self,
        pin_g_indices: &[Index],
    ) -> Result<(Vec<Index>, Vec<Number>), String> {
        let y_c_offset = (self.dims[0] + self.dims[1]) as Index;
        let nlp = self.nlp.borrow();
        let dc = nlp.c_scale_vec();
        let n_full_g = nlp.n_full_g();
        let mut rows = Vec::with_capacity(pin_g_indices.len());
        let mut scales = Vec::with_capacity(pin_g_indices.len());
        for &gi in pin_g_indices {
            // n_full_g() defaults to 0 for IpoptNlp impls that don't
            // report it; only range-check when it's meaningful.
            if gi < 0 || (n_full_g > 0 && gi >= n_full_g) {
                return Err(format!(
                    "pin constraint index {gi} out of range [0, m={n_full_g})"
                ));
            }
            let Some(ci) = nlp.full_g_to_c_block(gi) else {
                return Err(format!(
                    "pin constraint index {gi} is an inequality (not an equality row); \
                     parameter pins must be exact equalities"
                ));
            };
            rows.push(y_c_offset + ci);
            scales.push(dc.as_ref().map(|v| v[ci as usize]).unwrap_or(1.0));
        }
        Ok((rows, scales))
    }

    /// KKT-row half of [`Self::pin_rows_and_c_scales`].
    pub fn map_pin_g_to_kkt_rows(&self, pin_g_indices: &[Index]) -> Result<Vec<Index>, String> {
        Ok(self.pin_rows_and_c_scales(pin_g_indices)?.0)
    }

    /// Scaling half of [`Self::pin_rows_and_c_scales`].
    pub fn pin_c_scales(&self, pin_g_indices: &[Index]) -> Result<Vec<Number>, String> {
        Ok(self.pin_rows_and_c_scales(pin_g_indices)?.1)
    }

    /// Block dimensions of the compound KKT vector at convergence, in
    /// `(x, s, y_c, y_d, z_l, z_u, v_l, v_u)` order. Sum equals
    /// [`SensBacksolver::dim`]. Useful when a caller needs to compute
    /// the flat offset of a non-x block (e.g. `n_x + n_s` for the
    /// start of the equality-multiplier `y_c` block).
    pub fn block_dims(&self) -> [usize; 8] {
        self.dims
    }

    /// Map a 0-based **full-g** index (user-TNLP `g(x)` order) to its
    /// 0-based position in the equality-multiplier `y_c` block, or
    /// `None` when the constraint is an inequality (it lives in the `d`
    /// block, not `y_c`). Delegates to the held NLP's c/d-split map.
    ///
    /// Pin-row construction must route through this: the flat KKT row of
    /// a pinned equality is `n_x + n_s + full_g_to_c_block(g)`, NOT
    /// `n_x + n_s + g` — those differ whenever any inequality precedes
    /// the pinned equality in `g(x)`.
    pub fn full_g_to_c_block(&self, full_idx: Index) -> Option<Index> {
        self.nlp.borrow().full_g_to_c_block(full_idx)
    }

    /// Map a 0-based **full-g** index to its 0-based position in the
    /// inequality-multiplier `y_d` block, or `None` when the
    /// constraint is an equality (it lives in `y_c`). The exact
    /// complement of [`Self::full_g_to_c_block`], and the map gh#910
    /// added so an inequality's multiplier row can be addressed.
    ///
    /// The flat KKT row is `n_x + n_s + n_y_c + full_g_to_d_block(g)`,
    /// and the caveat is the same one `full_g_to_c_block` carries: it
    /// is NOT `g`, and it is not `g` offset by a constant either —
    /// each equality ahead of the row shifts it by one.
    pub fn full_g_to_d_block(&self, full_idx: Index) -> Option<Index> {
        self.nlp.borrow().full_g_to_d_block(full_idx)
    }

    /// Map a 0-based **full-x** index (user-TNLP variable order) to its
    /// 0-based position in the algorithm-side `x` block, or `None` when
    /// the solve removed the column because `x_l == x_u` under
    /// `fixed_variable_treatment = make_parameter`. Delegates to the
    /// held NLP's fixed-variable map.
    ///
    /// The `x` counterpart of [`Self::full_g_to_c_block`], and it must
    /// be routed through for the same reason: the flat KKT row of a
    /// user variable is `full_x_to_var_x(i)`, NOT `i` — those differ
    /// whenever any fixed variable precedes it in the user's `x`.
    /// Reports and iterates are in full-x, the factor is in var-x, and
    /// nothing about the two spaces is distinguishable by length alone
    /// on a model that happens to have no fixed variables.
    pub fn full_x_to_var_x(&self, full_idx: Index) -> Option<Index> {
        self.nlp.borrow().full_x_to_var_x(full_idx)
    }

    /// The user TNLP's variable count, the domain of
    /// [`Self::full_x_to_var_x`]. Distinct from the `x` block width
    /// whenever the solve removed a fixed variable.
    pub fn n_full_x(&self) -> Index {
        self.nlp.borrow().n_full_x()
    }

    /// The user TNLP's constraint count, the `g` counterpart of
    /// [`Self::n_full_x`]: the length of a full-g report and the
    /// domain of [`Self::full_g_to_c_block`]. Distinct from either
    /// KKT row block's width, since the c/d split sends equalities to
    /// `y_c` and inequalities to `s`/`y_d`.
    pub fn n_full_g(&self) -> Index {
        self.nlp.borrow().n_full_g()
    }

    /// `E` itself, the vector [`Self::solve`] pre-multiplies its
    /// right-hand side by.
    ///
    /// The counterpart of [`SensBacksolver::natural_units_factor`],
    /// which reports `F`. A caller holding a residual it assembled from
    /// the algorithm's own calculated quantities holds it in the scaled
    /// frame, and `solve` wants its right-hand side in natural units:
    /// `K̃ = E K F` with `v_scaled = F⁻¹ v_nat` gives
    /// `r_scaled = E r_nat`, so that caller divides by this before
    /// handing the residual over. Passing `r_scaled` straight in applies
    /// `E` twice and leaves a diagonally mis-scaled Newton direction.
    pub(crate) fn scaled_rhs_factor(&self) -> Option<&[Number]> {
        self.conj.as_ref().map(|c| c.e.as_slice())
    }

    /// [`Self::offsets`], for the corrector's residual assembly, which
    /// writes one calculated-quantity block at a time.
    pub(crate) fn offsets_public(&self) -> [usize; 9] {
        self.offsets()
    }

    /// [`Self::pack`], for the corrector, which builds a trial iterate
    /// from the flat point it is stepping.
    pub(crate) fn pack_public(&self, flat: &[Number]) -> Result<IteratesVectorMut, ()> {
        self.pack(flat)
    }

    /// The converged iterate, flattened into the compound layout.
    ///
    /// The corrector steps a point rather than a step, so it needs the
    /// iterate the step is measured from, in the same layout the step
    /// arrives in.
    pub(crate) fn curr_flat(&self, out: &mut [Number]) -> Result<(), ()> {
        if out.len() != self.dim() {
            return Err(());
        }
        let curr = {
            let d = self.data.borrow();
            d.curr.clone().ok_or(())?
        };
        let off = self.offsets();
        let blocks: [&Rc<dyn pounce_linalg::vector::Vector>; 8] = [
            &curr.x, &curr.s, &curr.y_c, &curr.y_d, &curr.z_l, &curr.z_u, &curr.v_l, &curr.v_u,
        ];
        for (i, b) in blocks.iter().enumerate() {
            let vals = crate::vec_util::dense_to_vec(&***b);
            let (a, e) = (off[i], off[i + 1]);
            if vals.len() != e - a {
                return Err(());
            }
            out[a..e].copy_from_slice(&vals);
        }
        Ok(())
    }

    /// Cumulative block offsets: `offset(i)` is the start index of
    /// block `i` in the flat slice.
    fn offsets(&self) -> [usize; 9] {
        let mut o = [0usize; 9];
        for i in 0..8 {
            o[i + 1] = o[i] + self.dims[i];
        }
        o
    }

    /// Pack a flat slice into a freshly-allocated `IteratesVectorMut`
    /// shaped like the converged iterate.
    fn pack(&self, flat: &[Number]) -> Result<IteratesVectorMut, ()> {
        let mut out = self.template.make_new_zeroed();
        let off = self.offsets();
        let blocks: [&mut Box<dyn pounce_linalg::vector::Vector>; 8] = [
            &mut out.x,
            &mut out.s,
            &mut out.y_c,
            &mut out.y_d,
            &mut out.z_l,
            &mut out.z_u,
            &mut out.v_l,
            &mut out.v_u,
        ];
        for (i, blk) in blocks.into_iter().enumerate() {
            let slice = &flat[off[i]..off[i + 1]];
            let dv = blk.as_any_mut().downcast_mut::<DenseVector>().ok_or(())?;
            dv.set_values(slice);
        }
        Ok(out)
    }

    /// Read an `IteratesVectorMut` into a flat slice. Uses
    /// [`DenseVector::expanded_values`] rather than `values()` so
    /// blocks that the IPM left in homogeneous-scalar form (typical
    /// for empty z_l/z_u/v_l/v_u when the TNLP has no bounds) are
    /// materialized rather than panicking.
    fn unpack(&self, iv: &IteratesVectorMut, out: &mut [Number]) -> Result<(), ()> {
        let off = self.offsets();
        let blocks: [&Box<dyn pounce_linalg::vector::Vector>; 8] = [
            &iv.x, &iv.s, &iv.y_c, &iv.y_d, &iv.z_l, &iv.z_u, &iv.v_l, &iv.v_u,
        ];
        for (i, blk) in blocks.into_iter().enumerate() {
            let dst = &mut out[off[i]..off[i + 1]];
            if dst.is_empty() {
                continue;
            }
            let dv = (**blk).as_any().downcast_ref::<DenseVector>().ok_or(())?;
            let ev = dv.expanded_values();
            dst.copy_from_slice(&ev);
        }
        Ok(())
    }
}

impl PdSensBacksolver {
    /// Batched-RHS back-solve over the held factor. `rhs_flat` and
    /// `lhs_flat` are row-major `(n_rhs, dim)` buffers. Equivalent to
    /// looping [`SensBacksolver::solve`] over each row but reuses one
    /// frozen `IteratesVector` for the RHS and one `IteratesVectorMut`
    /// for the result across all `n_rhs` calls into
    /// [`PdFullSpaceSolver::solve`]. The pack step writes into the
    /// existing `DenseVector` storage via `Rc::get_mut` +
    /// `set_values`, and the unpack step reads it back via `values()`
    /// /`scalar()` — skipping the per-call 8-block `make_new_zeroed`
    /// (Box alloc) in `pack` and the per-block `expanded_values()` Vec
    /// alloc in `unpack` that otherwise dominate the held-factor
    /// back-solve cost under `jax.jacrev` over a JaxProblem solve
    /// (pounce#77 follow-up).
    ///
    /// The matrix and perturbation state inside `PdFullSpaceSolver`
    /// are unchanged across calls, so each iteration hits the cached
    /// fast path in `solve_once` (`uptodate && !pretend_singular`).
    ///
    /// Like [`SensBacksolver::solve`], results are in **natural
    /// (unscaled) units** — see [`Self::solve_many_scaled_space`] for
    /// the raw solver-space back-solve.
    pub fn solve_many(&self, rhs_flat: &[Number], lhs_flat: &mut [Number], n_rhs: usize) -> bool {
        match &self.conj {
            None => self.solve_many_scaled_space(rhs_flat, lhs_flat, n_rhs),
            Some(c) => {
                let total = self.dim();
                if rhs_flat.len() != n_rhs * total || lhs_flat.len() != n_rhs * total {
                    return false;
                }
                let mut rhs_scaled = rhs_flat.to_vec();
                for row in rhs_scaled.chunks_mut(total) {
                    for (r, &ei) in row.iter_mut().zip(c.e.iter()) {
                        *r *= ei;
                    }
                }
                if !self.solve_many_scaled_space(&rhs_scaled, lhs_flat, n_rhs) {
                    return false;
                }
                for row in lhs_flat.chunks_mut(total) {
                    for (l, &fi) in row.iter_mut().zip(c.f.iter()) {
                        *l *= fi;
                    }
                }
                true
            }
        }
    }

    /// Batched-RHS back-solve against the held factor in the solver's
    /// internal **scaled** space (no natural-units conjugation). Same
    /// buffer contract as [`Self::solve_many`].
    pub fn solve_many_scaled_space(
        &self,
        rhs_flat: &[Number],
        lhs_flat: &mut [Number],
        n_rhs: usize,
    ) -> bool {
        let total = self.dim();
        self.solve_many_scaled_space_once(rhs_flat, lhs_flat, n_rhs)
            && (rhs_flat.chunks(total).zip(lhs_flat.chunks_mut(total)))
                .all(|(rhs, lhs)| self.settle_rows(rhs, lhs))
    }

    fn solve_many_scaled_space_once(
        &self,
        rhs_flat: &[Number],
        lhs_flat: &mut [Number],
        n_rhs: usize,
    ) -> bool {
        let total = self.dim();
        if rhs_flat.len() != n_rhs * total || lhs_flat.len() != n_rhs * total {
            return false;
        }
        if n_rhs == 0 {
            return true;
        }
        let off = self.offsets();

        // Both cached tiers below assemble their elimination from the
        // *calculated* `Σ` and slacks, and fire against whatever factor
        // the last solve left behind. Neither is the right system when
        // the held iterate came from crossover and the declared-frame
        // diagonal is in force (gh#654), and the tag check cannot be
        // relied on to decline: on the first call after convergence the
        // cached tags are the algorithm's own final solve, which used
        // exactly the diagonal being corrected. So skip them outright
        // and take the per-RHS path, which carries the override. That
        // costs the batched path its inlining on a crossed-over solve —
        // one factorization, then a back-substitution per RHS, against
        // the tag cache that the shared override vector keeps warm.
        let sigma = self.sigma_override();
        // Refined, for the reason spelled out in `solve_scaled_space`:
        // one shot, no outer loop.
        let allow_inexact = !self.may_refine();
        // Any override at all, not just crossover's: gh#737's ceiling
        // is a second one, it fires with `declared` empty, and these
        // tiers fold the bound rows in from the *calculated* `z / s`
        // against whatever factor was left behind — which on the first
        // call after convergence is the algorithm's own uncapped one.
        // Same predicate, same reason, as `may_refine` (gh#828).
        let corrected = !self.may_refine();

        // Tier 1: fully-inline flat-slice path. `PdFullSpaceSolver::
        // solve_many_cached_flat` downcasts the slack / z / v vectors to
        // `DenseVector` and the bound-expansion matrices to
        // `ExpansionMatrix` once at the top, then runs Phase 1 / Phase 3
        // as raw scatter-add / divide loops on flat slices with no dyn
        // dispatch in the per-RHS inner loops. Returns `None` if a
        // downcast fails (homogeneous-on-non-empty block, unusual matrix
        // type) — we fall to Tier 2.
        if !corrected {
            let mut pd_ref = self.pd.borrow_mut();
            let fast_flat = pd_ref.solve_many_cached_flat(
                &self.data, &self.cq, &self.nlp, n_rhs, rhs_flat, lhs_flat, self.dims,
            );
            match fast_flat {
                Some(true) => return true,
                Some(false) => return false,
                None => { /* fall through to Tier 2 */ }
            }
        }

        // Tier 2: closure-based cached-factor path. Same single
        // back-substitution through the linsol, but Phase 1 / Phase 3
        // go through `dyn Vector` / `dyn Matrix` ops on a per-RHS
        // `IteratesVectorMut`. Slower than Tier 1 but correct for
        // homogeneous DenseVectors and non-`ExpansionMatrix` bound
        // expansions.
        if !corrected {
            let mut pd_ref = self.pd.borrow_mut();
            let fast = pd_ref.solve_many_cached(
                &self.data,
                &self.cq,
                &self.nlp,
                n_rhs,
                |k, iv| {
                    let row = &rhs_flat[k * total..(k + 1) * total];
                    let _ = write_rhs_box(&mut iv.x, &row[off[0]..off[1]])
                        && write_rhs_box(&mut iv.s, &row[off[1]..off[2]])
                        && write_rhs_box(&mut iv.y_c, &row[off[2]..off[3]])
                        && write_rhs_box(&mut iv.y_d, &row[off[3]..off[4]])
                        && write_rhs_box(&mut iv.z_l, &row[off[4]..off[5]])
                        && write_rhs_box(&mut iv.z_u, &row[off[5]..off[6]])
                        && write_rhs_box(&mut iv.v_l, &row[off[6]..off[7]])
                        && write_rhs_box(&mut iv.v_u, &row[off[7]..off[8]]);
                },
                |k, iv| {
                    let row = &mut lhs_flat[k * total..(k + 1) * total];
                    let _ = read_res_block(&*iv.x, &mut row[off[0]..off[1]])
                        && read_res_block(&*iv.s, &mut row[off[1]..off[2]])
                        && read_res_block(&*iv.y_c, &mut row[off[2]..off[3]])
                        && read_res_block(&*iv.y_d, &mut row[off[3]..off[4]])
                        && read_res_block(&*iv.z_l, &mut row[off[4]..off[5]])
                        && read_res_block(&*iv.z_u, &mut row[off[5]..off[6]])
                        && read_res_block(&*iv.v_l, &mut row[off[6]..off[7]])
                        && read_res_block(&*iv.v_u, &mut row[off[7]..off[8]]);
                },
            );
            match fast {
                Some(true) => return true,
                Some(false) => return false,
                None => { /* fall through to per-RHS loop */ }
            }
        }

        // Per-RHS fallback: reuse one frozen rhs and one mut sol across
        // all n_rhs `solve` calls.
        let rhs_mut0 = self.template.make_new_zeroed();
        let mut rhs_iv = rhs_mut0.freeze();
        let mut res_iv = self.template.make_new_zeroed();

        let mut pd_ref = self.pd.borrow_mut();
        for k in 0..n_rhs {
            let rhs_row = &rhs_flat[k * total..(k + 1) * total];
            let lhs_row = &mut lhs_flat[k * total..(k + 1) * total];

            if !write_rhs_block(&mut rhs_iv.x, &rhs_row[off[0]..off[1]])
                || !write_rhs_block(&mut rhs_iv.s, &rhs_row[off[1]..off[2]])
                || !write_rhs_block(&mut rhs_iv.y_c, &rhs_row[off[2]..off[3]])
                || !write_rhs_block(&mut rhs_iv.y_d, &rhs_row[off[3]..off[4]])
                || !write_rhs_block(&mut rhs_iv.z_l, &rhs_row[off[4]..off[5]])
                || !write_rhs_block(&mut rhs_iv.z_u, &rhs_row[off[5]..off[6]])
                || !write_rhs_block(&mut rhs_iv.v_l, &rhs_row[off[6]..off[7]])
                || !write_rhs_block(&mut rhs_iv.v_u, &rhs_row[off[7]..off[8]])
            {
                return false;
            }

            let ok = pd_ref.solve_with_sigma(
                &self.data,
                &self.cq,
                &self.nlp,
                1.0,
                0.0,
                &rhs_iv,
                &mut res_iv,
                allow_inexact,
                /* improve_solution = */ false,
                sigma.clone(),
            );
            if !ok {
                return false;
            }

            if !read_res_block(&*res_iv.x, &mut lhs_row[off[0]..off[1]])
                || !read_res_block(&*res_iv.s, &mut lhs_row[off[1]..off[2]])
                || !read_res_block(&*res_iv.y_c, &mut lhs_row[off[2]..off[3]])
                || !read_res_block(&*res_iv.y_d, &mut lhs_row[off[3]..off[4]])
                || !read_res_block(&*res_iv.z_l, &mut lhs_row[off[4]..off[5]])
                || !read_res_block(&*res_iv.z_u, &mut lhs_row[off[5]..off[6]])
                || !read_res_block(&*res_iv.v_l, &mut lhs_row[off[6]..off[7]])
                || !read_res_block(&*res_iv.v_u, &mut lhs_row[off[7]..off[8]])
            {
                return false;
            }

            if !self.rescale_bound_multipliers(lhs_row, &self.sigma.ratio_x, &self.sigma.ratio_s) {
                return false;
            }
        }
        true
    }
}

/// Headroom on the representability half of [`declared_slack_floor`],
/// matching `ipopt_cq`'s `SIGMA_OVERFLOW_HEADROOM` (gh#655) because it
/// bounds the same quantity for the same reason: `Σ_x` sums a lower and
/// an upper ratio into one diagonal entry, so bounding each by `MAX/4`
/// bounds the sum by `MAX/2` with room for the rounding in the divide.
const SIGMA_OVERFLOW_HEADROOM: Number = 4.0;

/// The smallest offset from a bound that the declared-frame slack is
/// allowed to be: the larger of what double precision tells apart from
/// the bound itself, and what keeps `Σ = z/s` inside the double range.
///
/// A crossed-over point is *on* its active bounds, so its declared-frame
/// slack is the residual of the QP step and the line search — measured
/// around `1.8e-12` (gh#653), comfortably above both, so this does
/// nothing on the ordinary path. Each half covers a different corner:
///
/// * **`eps·max(1,|bound|)`** — a pivot landing on the bound exactly.
///   `Σ = z/0` is not a stiffer pin, it is a `NaN` in the KKT matrix.
///   Flooring says the honest thing instead: below this distance the
///   point *is* the bound, and the slack carries no further information
///   about how far inside it sits.
/// * **`z_max/(f64::MAX/4)`** — a multiplier large enough that `z/s`
///   leaves the double range even at a slack this frame considers
///   resolvable. This is gh#655's floor, which the live path gained in
///   `CalculateSafeSlack`; the declared frame does not go through that
///   function, so without carrying the bound here explicitly the
///   guarantee would stop at the frame boundary. It takes `max_i z_i`
///   over the block rather than each bound's own `z`, matching gh#655
///   and conservative in the harmless direction — raising a slack only
///   lowers `Σ`. A non-finite `z` leaves the floor alone; the iterate
///   finiteness checks own that case.
///
/// What is deliberately *not* borrowed is the rest of
/// `CalculateSafeSlack`: it raises a below-floor slack to
/// `max(μ/z, s_min)`, i.e. straight back to the `μ/z` standoff crossover
/// exists to remove (the same reason gh#646 declined it for the residual
/// report). Only the representability bound crosses over, because that
/// one is about what a double can hold, not about where the barrier
/// would have put the point.
fn declared_slack_floor(bound: Number, z_max: Number) -> Number {
    let resolvable = Number::EPSILON * bound.abs().max(1.0);
    if z_max.is_finite() && z_max > 0.0 {
        // Divide before multiplying so a `z_max` near `f64::MAX` cannot
        // overflow the floor itself.
        resolvable.max(z_max / (Number::MAX / SIGMA_OVERFLOW_HEADROOM))
    } else {
        resolvable
    }
}

/// Headroom on [`sigma_pin_caps`]' representability bound: how far
/// above one ulp the surviving Schur contribution `a²/Σ` is required to
/// stay.
///
/// The bound itself is where that contribution reaches exactly one ulp
/// of unity, which is the edge rather than a safe distance from it, and
/// the edge is where measurement puts the failure: on the gh#737
/// fixture `Σ = 3.6e22` still returns the exact step and `6.9e27`
/// returns none of it, while the issue's own bracket runs from `7.1e14`
/// correct to `3.4e23` zero. Backing off is nearly free — the ceiling
/// only ever binds on an entry that would have been capped anyway, and
/// dropping it from `1/eps` to `1/(64·eps)` moves the pin's residual
/// leak from `2e-16` to `1.4e-14`, still an order under the roundoff a
/// back-solve on any real model carries. The cost of the other
/// direction is the defect surviving between the ceiling and the
/// failure.
const SIGMA_PIN_HEADROOM: Number = 64.0;

/// The largest barrier diagonal each variable may carry and still be
/// reachable through the constraint rows it appears in, one entry per
/// var-x row; `INFINITY` for a variable in no constraint row, and an
/// all-`INFINITY` vector when the Jacobians are not triplet matrices
/// and the column magnitudes cannot be read.
///
/// # What the ceiling is
///
/// `Σ_i` sits on the diagonal of KKT row `i`, alongside that variable's
/// Jacobian entries `a_ji` in the constraint columns. Eliminating the
/// variable through its own diagonal leaves each constraint row `j`
/// holding `a_ji²/Σ_i` — the whole of what row `j` still knows about
/// variable `i`. Once that quantity falls below the roundoff of the
/// row it lands in, the constraint is no longer represented: the
/// factorization sees a row it cannot pivot on, and what comes back is
/// whatever the singularity handling substitutes.
///
/// Requiring `a²/Σ` to stay at or above one ulp is therefore the
/// ceiling `Σ_i ≤ a_i²/eps`, with `a_i` the largest of the variable's
/// constraint coefficients, and [`SIGMA_PIN_HEADROOM`] backing off from
/// the edge. The quadratic form is the scale-invariant one: a change of
/// variables `x_i → c·x_i` sends `Σ_i → Σ_i/c²` and `a_ji → a_ji/c`, so
/// the ceiling tracks the diagonal it bounds. Both quantities are read
/// in the solver's own scaled space, which is the space the factor
/// lives in.
///
/// # The objective's factor
///
/// One ulp of what is the other half of the rule. The row also holds
/// `a_jk²/H_kk` from each variable `k` its curvature carries, and the
/// ulp is of that. Read as one ulp of unity it assumes curvatures of
/// order one, and a solver that multiplied the objective by `df`
/// multiplied every curvature and every `Σ` by it. At `df = 5e9`, which
/// is what the solver chose for gh#1450's model at `c = 1e6`, the row's
/// other entries are `5e9` times below unity. The ceiling was `5e9`
/// times too low there: the bounds the corrector held gave way under the
/// operator, and its first iteration was cut to `2.6e-8` of its length.
/// So `df` multiplies the ceiling where it is above one. A factor below
/// one leaves the ceiling where it was, which is the direction that
/// keeps a held bound as stiff as before.
///
/// # What it is not
///
/// It is not a release. A capped bound is still a bound, and still
/// pinned about as hard as double precision expresses: at the ceiling
/// the variable moves by `eps·SIGMA_PIN_HEADROOM/a²` per unit of force,
/// which for a constraint coefficient of order one is roundoff.
/// Zeroing the entry
/// instead would let a genuinely held variable off its bound entirely
/// and answer a different question. The rule is only that a pin the
/// matrix cannot represent is not a stiffer pin — the same argument
/// [`declared_slack_floor`] makes one step further down, where `z/0` is
/// not an infinitely stiff pin but a `NaN`.
///
/// A variable in no constraint row is left alone: there is no row for
/// its diagonal to swamp, and that is the gh#653 / gh#654 case, where a
/// bound-pinned variable coupled to the rest of the model only through
/// the Hessian wants every digit of stiffness it has.
fn sigma_pin_caps(cq: &IpoptCqHandle, n_x: usize, df: Number) -> Vec<Number> {
    use pounce_linalg::triplet::GenTMatrix;

    let mut a_max: Vec<Number> = vec![0.0; n_x];
    let (jac_c, jac_d) = {
        let c = cq.borrow();
        (c.curr_jac_c(), c.curr_jac_d())
    };
    for jac in [jac_c, jac_d] {
        let Some(t) = jac.as_any().downcast_ref::<GenTMatrix>() else {
            return vec![Number::INFINITY; n_x];
        };
        for (&col, &v) in t.jcols().iter().zip(t.values().iter()) {
            let j = (col - 1) as usize;
            if let Some(slot) = a_max.get_mut(j) {
                *slot = slot.max(v.abs());
            }
        }
    }
    a_max
        .into_iter()
        .map(|a| {
            if a > 0.0 && a.is_finite() {
                sigma_pin_cap(a, df)
            } else {
                Number::INFINITY
            }
        })
        .collect()
}

/// [`sigma_pin_caps`] for the slacks of the inequality rows.
///
/// A slack meets the model in one place, the `-I` that ties it to its row,
/// so eliminating it leaves `1/Σ` in that row. What the row holds besides
/// is `a_jk²/H_kk` from each of its variables, and one ulp is of that. With
/// a largest coefficient `a_j` of one the ceiling is [`sigma_pin_cap`] at a
/// unit coefficient. A row in units `1e3` times larger has an `a_j` of
/// `1e-3`, a slack `1e3` times smaller and a multiplier `1e3` times larger:
/// `Σ` grows by `1e6` and so does what the row can represent. Held to the
/// unit ceiling, the bound gave way under forces it carries in the row's
/// other units, and an uncorrected step went from `4.6e-9` of the re-solve
/// to `4.7e-3` (gh#1450, `purity_spec` of the `recycle` fixture).
///
/// Like the objective's factor, `a_j` only ever raises the ceiling. A row
/// with a coefficient above one keeps the pin it had.
fn row_pin_caps(cq: &IpoptCqHandle, n_s: usize, df: Number) -> Vec<Number> {
    use pounce_linalg::triplet::GenTMatrix;

    let mut a_max: Vec<Number> = vec![0.0; n_s];
    let jac_d = cq.borrow().curr_jac_d();
    if let Some(t) = jac_d.as_any().downcast_ref::<GenTMatrix>() {
        for (&row, &v) in t.irows().iter().zip(t.values().iter()) {
            if let Some(slot) = a_max.get_mut((row - 1) as usize) {
                *slot = slot.max(v.abs());
            }
        }
    }
    a_max.into_iter().map(|a| row_pin_cap(a, df)).collect()
}

/// One entry of [`row_pin_caps`]. A row with no coefficient has nothing to
/// be measured against and gets the ceiling of a unit one.
fn row_pin_cap(a: Number, df: Number) -> Number {
    let unit = sigma_pin_cap(1.0, df);
    let raised = unit / (a * a);
    if a > 0.0 && a < 1.0 && raised.is_finite() {
        raised
    } else {
        unit
    }
}

/// [`sigma_pin_caps`]' ceiling for one coefficient magnitude, `a²/eps`
/// backed off by [`SIGMA_PIN_HEADROOM`].
///
/// Grouped as two divides so a large `a` overflows to `INFINITY` — no
/// ceiling, which is right, since no representable `Σ` reaches it — in
/// place of a spurious finite product. The floor at the other end is
/// the one that matters: for a coefficient small enough that the
/// ceiling underflows, *no* positive `Σ` keeps that coefficient
/// representable, and a ceiling at or below `1` would not be a looser
/// pin but a released bound. There is nothing to buy there, so those
/// report no ceiling too and leave the diagonal as it stands.
///
/// `df` is the factor the solver multiplied the objective by. Its sign
/// is the objective's sense and not a scale.
fn sigma_pin_cap(a: Number, df: Number) -> Number {
    let cap = (a / Number::EPSILON) * (a / SIGMA_PIN_HEADROOM);
    if cap > 1.0 {
        cap * df.abs().max(1.0)
    } else {
        Number::INFINITY
    }
}

/// One diagonal entry after a step brings a bound onto its variable:
/// the entry it had, plus the newly active bound's contribution, held
/// under that variable's ceiling.
///
/// The corrector's pinned contribution (gh#733) is `mu / s²` off the
/// slack the *endpoint* has, landing on a variable the corrector has
/// just decided sits on a bound -- gh#737's own case, reached through
/// a second door. The ceiling is a property of the entry rather than
/// of where the entry came from, so it applies to the sum and not to
/// the addend: two contributions that are individually representable
/// can still swamp the row together.
///
/// # How far the addend can actually reach
///
/// `pinned_rows` itself bounds that slack from below by nothing beyond
/// `> 0`, but the caller does: `corrector::run` puts a coordinate back
/// at `1e-10` of the slack the bound had at the base point, `s_base`,
/// before measuring it. So the addend reaches `mu / (1e-10 · s_base)²`.
/// At a converged `mu` of `1e-9` and `s_base` of order one that is
/// `1e11`, two orders under the `7.0e13` a unit Jacobian coefficient
/// allows. It meets that ceiling at `s_base` near `0.04`, and a bound
/// that started closer than that brings an addend over it.
///
/// The margin was `1e-10 · (1 + |base|)` before gh#1450, a length no
/// smaller than `1e-10` whatever the variable's units, and the ceiling
/// was then prophylaxis at a unit coefficient. PR #738 measured it on
/// that margin with coefficients of `1e-3` and `1e-4`: two of twelve
/// corrections moved, one from 12 iterations to 1 at an identical
/// residual and one in the residual's fifth digit.
fn pinned_entry(had: Number, add: Number, cap: Number) -> Number {
    (had + add).min(cap)
}

/// How much of each entry of `sigma` survives `cap` — `min(Σ, cap)/Σ`,
/// and exactly `1.0` wherever the ceiling does not bind (gh#828).
///
/// [`cap_sigma`] builds the *operator's* diagonal; this builds the
/// factor the bound-multiplier rows have to be read back through, so
/// the two describe the same system. Non-positive and non-finite
/// entries get `1.0`: there is no ratio to take, and the capping loop
/// leaves them alone too.
fn cap_ratio(sigma: &Rc<dyn pounce_linalg::Vector>, cap: &dyn Fn(usize) -> Number) -> Vec<Number> {
    let Some(dv) = sigma.as_any().downcast_ref::<DenseVector>() else {
        return Vec::new();
    };
    let base = dv.expanded_values();
    let used: Vec<Number> = base
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let c = cap(i);
            if v > c { c } else { v }
        })
        .collect();
    surviving_fraction(&base, &used)
}

/// `used / base` entrywise, and `1.0` wherever the two agree or the
/// base carries no ratio to take (gh#828). The shared kernel behind
/// [`cap_ratio`] and [`CorrectorSigma::ratio_x`].
fn surviving_fraction(base: &[Number], used: &[Number]) -> Vec<Number> {
    base.iter()
        .zip(used)
        .map(|(&b, &u)| {
            if u < b && b > 0.0 && b.is_finite() {
                u / b
            } else {
                1.0
            }
        })
        .collect()
}

/// `min(Σ, cap)` entrywise, or the input unchanged (and `None`) when no
/// entry is over its ceiling.
///
/// Returning `None` rather than an equal copy is what keeps an ordinary
/// solve factoring against the object the calculated quantities already
/// cache: the factorization cache keys on the `Σ` object's tag, and a
/// fresh vector per construction would cost a re-factorization for a
/// diagonal that is bit-identical.
fn cap_sigma(
    sigma: &Rc<dyn pounce_linalg::Vector>,
    cap: &dyn Fn(usize) -> Number,
) -> Option<Rc<dyn pounce_linalg::Vector>> {
    use pounce_linalg::dense_vector::DenseVectorSpace;

    let dv = sigma.as_any().downcast_ref::<DenseVector>()?;
    let mut vals = dv.expanded_values();
    let mut hit = false;
    for (i, v) in vals.iter_mut().enumerate() {
        let c = cap(i);
        if *v > c {
            *v = c;
            hit = true;
        }
    }
    if !hit {
        return None;
    }
    let mut out = DenseVector::new(DenseVectorSpace::new(vals.len() as Index));
    out.values_mut().copy_from_slice(&vals);
    Some(Rc::new(out) as Rc<dyn pounce_linalg::Vector>)
}

/// `Σ = Σ_l z_l/s_l + Σ_u z_u/s_u` for one primal block, with the slacks
/// taken against `b_l` / `b_u` instead of the NLP's live (relaxed)
/// bounds. Returns the diagonal plus the two slack vectors it was built
/// from, compressed in the `p_l` / `p_u` spaces.
///
/// Mirrors `IpoptCalculatedQuantities`' own `curr_sigma_x` /
/// `curr_sigma_s` — the same `Pᵀx − b` slack and the same
/// `add_m_sinv_z` accumulation — so the only difference between this and
/// the cached value is which bounds it measured against, and the floor
/// above in place of the safe-slack correction.
#[allow(clippy::too_many_arguments)]
fn declared_frame_sigma(
    p_l: &dyn pounce_linalg::Matrix,
    p_u: &dyn pounce_linalg::Matrix,
    primal: &dyn pounce_linalg::Vector,
    b_l: &[Number],
    b_u: &[Number],
    z_l: &dyn pounce_linalg::Vector,
    z_u: &dyn pounce_linalg::Vector,
    n: usize,
) -> (Rc<dyn pounce_linalg::Vector>, Vec<Number>, Vec<Number>) {
    use pounce_linalg::Vector;
    use pounce_linalg::dense_vector::DenseVectorSpace;

    // One scalar over both sides of the block, as gh#655 does: the two
    // ratios land in the same `Σ` entry, so the bound that keeps their
    // sum representable has to be taken over both.
    let z_max = z_l.amax().max(z_u.amax());

    // `lower`: s = Pᵀx − b_l. Otherwise: s = b_u − Pᵀx.
    let slack = |p: &dyn pounce_linalg::Matrix, b: &[Number], lower: bool| -> DenseVector {
        let mut v = DenseVector::new(DenseVectorSpace::new(b.len() as Index));
        if !b.is_empty() {
            v.values_mut().copy_from_slice(b);
        }
        let (alpha, beta) = if lower { (1.0, -1.0) } else { (-1.0, 1.0) };
        p.trans_mult_vector(alpha, primal, beta, &mut v);
        for (s, &bi) in v.values_mut().iter_mut().zip(b.iter()) {
            *s = s.max(declared_slack_floor(bi, z_max));
        }
        v
    };
    let s_l = slack(p_l, b_l, true);
    let s_u = slack(p_u, b_u, false);

    let mut sigma = DenseVector::new(DenseVectorSpace::new(n as Index));
    sigma.set(0.0);
    p_l.add_m_sinv_z(1.0, &s_l, z_l, &mut sigma);
    p_u.add_m_sinv_z(1.0, &s_u, z_u, &mut sigma);
    (
        Rc::new(sigma) as Rc<dyn pounce_linalg::Vector>,
        s_l.expanded_values(),
        s_u.expanded_values(),
    )
}

/// Write `slice` into the `DenseVector` behind `b` in place. Used by
/// the fast path's `write_rhs` closure, where the new
/// `PdFullSpaceSolver::solve_many_cached` API hands back an
/// `IteratesVectorMut` (Box-backed blocks).
fn write_rhs_box(b: &mut Box<dyn pounce_linalg::vector::Vector>, slice: &[Number]) -> bool {
    if slice.is_empty() {
        return true;
    }
    let Some(dv) = b.as_any_mut().downcast_mut::<DenseVector>() else {
        return false;
    };
    dv.set_values(slice);
    true
}

/// Write `slice` into the `DenseVector` behind `rc` in place. Returns
/// `false` if the Rc is unexpectedly shared (would indicate a bug in
/// `PdFullSpaceSolver::solve`'s borrow discipline — it should never
/// `Rc::clone` from the rhs vector) or if the block is not a
/// `DenseVector`.
fn write_rhs_block(rc: &mut Rc<dyn pounce_linalg::vector::Vector>, slice: &[Number]) -> bool {
    if slice.is_empty() {
        return true;
    }
    let Some(v) = Rc::get_mut(rc) else {
        return false;
    };
    let Some(dv) = v.as_any_mut().downcast_mut::<DenseVector>() else {
        return false;
    };
    dv.set_values(slice);
    true
}

/// Read the `DenseVector` behind `blk` into `dst`. Handles the
/// homogeneous case (empty z/v blocks for a TNLP with no bounds) by
/// broadcasting the scalar rather than calling `expanded_values()`,
/// which would allocate a fresh `Vec<Number>` every call.
fn read_res_block(blk: &dyn pounce_linalg::vector::Vector, dst: &mut [Number]) -> bool {
    if dst.is_empty() {
        return true;
    }
    let Some(dv) = blk.as_any().downcast_ref::<DenseVector>() else {
        return false;
    };
    if dv.is_homogeneous() {
        let s = dv.scalar();
        for x in dst.iter_mut() {
            *x = s;
        }
    } else {
        dst.copy_from_slice(dv.values());
    }
    true
}

impl PdSensBacksolver {
    /// Single-RHS back-solve against the held factor in the solver's
    /// internal **scaled** space (no natural-units conjugation). This
    /// is the value [`SensBacksolver::solve`] returned before
    /// pounce#128; kept for callers that want the raw factor.
    pub fn solve_scaled_space(&self, rhs: &[Number], lhs: &mut [Number]) -> bool {
        self.solve_scaled_space_once(rhs, lhs) && self.settle_rows(rhs, lhs)
    }

    /// Refine `lhs` until the constraint rows of `K · lhs = rhs` hold by
    /// themselves; `false` if they cannot be made to.
    ///
    /// The refinement of the solve below stops at a residual of `1e-10` of the
    /// largest entry of the solution, whichever block that is in. With the
    /// objective scaled up by `1e9`, as it is for a variable in units of `1e4`
    /// its size, the multipliers are that much larger than the step, and an
    /// equality row off by a tenth passes: a step came back wrong by `1e6` of
    /// its size.
    fn settle_rows(&self, rhs: &[Number], lhs: &mut [Number]) -> bool {
        /// Residual at which a row holds, relative to the largest right-hand
        /// side of a row.
        const HOLDS: Number = 1e-10;
        /// The same where the rows have none, relative to the largest term they
        /// can have. A right-hand side below this counts as none: it is what is
        /// left of zeros, and no solution holds to a fraction of it.
        const ROUNDING: Number = 1e-12;
        /// Residual above which a solution is refused, relative to the same.
        ///
        /// Measured on 113,000 back-solves of random models in units of
        /// `10^±4`, and of the Python suite: right-hand sides end at `1e-13` of
        /// the largest term where they are round-off and start at `1e-12`
        /// where they are not. The first residual is below `1e-13` in 98.4% of
        /// the solves, up to `1e-5` in the others, and all of them hold after
        /// refinement. What `BROKEN` is for, a row off by a tenth and
        /// more, is `test_a_sensitivity_step_with_a_large_objective_factor`.
        const BROKEN: Number = 1e-3;
        /// Residual at which the rows hold with a step of zero, relative to
        /// the largest term they could have at the first residual. A force on
        /// a variable the rows decide moves nothing, and what the first solve
        /// returns is round-off of zero. It is as large as its own residual,
        /// and both fall by full precision with every correction, so neither
        /// is ever small beside the other.
        const VANISHED: Number = ROUNDING * ROUNDING;
        const MAX_STEPS: usize = 5;

        let off = self.offsets();
        let rows = off[2]..off[4];
        let largest = |v: &[Number]| v.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let given = largest(&rhs[rows.clone()]);
        let mut resid = vec![0.0; rhs.len()];
        let mut correction = vec![0.0; rhs.len()];
        let mut last = Number::INFINITY;
        let mut allowed = 0.0;
        let mut first_term = None;
        for _ in 0..=MAX_STEPS {
            let Some(term) = self.row_residual(rhs, lhs, &mut resid[rows.clone()]) else {
                return true;
            };
            let size = largest(&resid[rows.clone()]);
            let rounding = ROUNDING * term;
            let (holds, broken) = if given > rounding {
                let reach = 4.0 * Number::EPSILON * term;
                ((HOLDS * given).max(reach), (BROKEN * given).max(rounding))
            } else {
                (rounding, BROKEN * term)
            };
            if size <= holds || size <= VANISHED * *first_term.get_or_insert(term) {
                return true;
            }
            if !(size < 0.5 * last) {
                if size > last {
                    // The last correction made it worse.
                    (lhs.iter_mut().zip(&correction)).for_each(|(l, c)| *l -= c);
                }
                break;
            }
            (last, allowed) = (size, broken);
            if !self.solve_scaled_space_once(&resid, &mut correction) {
                return false;
            }
            (lhs.iter_mut().zip(&correction)).for_each(|(l, c)| *l += c);
        }
        last <= allowed
    }

    /// `rhs − K · lhs` in the constraint rows, and the largest term one of them
    /// can have. `None` if a block is not dense.
    fn row_residual(&self, rhs: &[Number], lhs: &[Number], resid: &mut [Number]) -> Option<Number> {
        let off = self.offsets();
        let largest = |v: &[Number]| v.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let [_, _, delta_c, delta_d] = self.kkt_perturbations();
        let (jac_c, jac_d) = {
            let cq = self.cq.borrow();
            (cq.curr_jac_c(), cq.curr_jac_d())
        };
        let (dx, ds) = (&lhs[off[0]..off[1]], &lhs[off[1]..off[2]]);
        let mut x = self.template.x.make_new();
        if !write_rhs_box(&mut x, dx) {
            return None;
        }
        // `J · v` and the largest entry of each row of `J`.
        let rows = |jac: &dyn pounce_linalg::Matrix, like: &dyn pounce_linalg::Vector, m: usize| {
            let (mut product, mut row_max) = (vec![0.0; m], vec![0.0; m]);
            let mut v = like.make_new();
            jac.mult_vector(1.0, &*x, 0.0, &mut *v);
            let ok = read_res_block(&*v, &mut product);
            jac.compute_row_amax(&mut *v, true);
            (ok && read_res_block(&*v, &mut row_max)).then(|| (product, largest(&row_max)))
        };
        let (c, d) = (off[2]..off[3], off[3]..off[4]);
        let (c_dx, c_max) = rows(&*jac_c, &*self.template.y_c, c.len())?;
        let (d_dx, d_max) = rows(&*jac_d, &*self.template.y_d, d.len())?;
        let (resid_c, resid_d) = resid.split_at_mut(c.len());
        for (k, r) in resid_c.iter_mut().enumerate() {
            let i = c.start + k;
            *r = rhs[i] - (c_dx[k] - delta_c * lhs[i]);
        }
        for (k, r) in resid_d.iter_mut().enumerate() {
            let i = d.start + k;
            *r = rhs[i] - (d_dx[k] - ds[k] - delta_d * lhs[i]);
        }
        Some((c_max.max(d_max) * largest(dx)).max(largest(ds)))
    }

    /// The solve [`Self::solve_scaled_space`] refines further.
    fn solve_scaled_space_once(&self, rhs: &[Number], lhs: &mut [Number]) -> bool {
        let total = self.dim();
        if rhs.len() != total || lhs.len() != total {
            return false;
        }
        // Pack rhs into block form.
        let rhs_mut = match self.pack(rhs) {
            Ok(v) => v,
            Err(()) => return false,
        };
        let rhs_iv = rhs_mut.freeze();
        // Fresh result slot, zeroed.
        let mut res_iv = self.template.make_new_zeroed();

        // K · lhs = rhs   ⇒   solve(α=1, β=0, rhs, res) writes
        // res = K⁻¹ · rhs.
        //
        // `allow_inexact = false`: run `PdFullSpaceSolver`'s
        // iterative-refinement loop (`min_refinement_steps = 1`,
        // `residual_ratio_max = 1e-10`) on the held-factor back-solve
        // too, rather than accepting the first substitution the way
        // upstream sIPOPT's `SensSimpleBacksolver` does.
        //
        // It used to be `true`, on the argument that refinement is
        // there to clean up noise during *forward* IPM steps and that
        // the residual it removes here is below `tol` (pounce#77
        // follow-up, where the per-call cost showed up under
        // `jax.jacrev` over a batched `JaxProblem` solve). Two things
        // are wrong with that argument.
        //
        // The first is that "below `tol`" is not the property the
        // callers need. A sens back-solve has no outer loop to
        // self-correct — it is one shot, and its answer is read as a
        // *derivative*, not as a step. `pyomo-pounce`'s covariance /
        // information machinery then asks rank questions about blocks
        // of `K⁻¹`, and `np.linalg.matrix_rank` thresholds the
        // correlation-scaled block at `n · eps` — around `1e-15` for a
        // 2x2. Two coordinates that are exactly dependent (a
        // duplicated design point) produce two rows that agree to
        // whatever accuracy the back-solve has: at `1e-16` they read
        // as dependent and the caller gets its refusal, at `1e-12`
        // they read as independent and it silently gets a covariance
        // for a block that has none. Refinement is what buys those
        // digits.
        //
        // The second is that the premise had a hidden dependency. The
        // unrefined substitution was accurate enough only because the
        // *backend* was refining underneath (`feral_refine` defaulted
        // on); with MA57 — whose `icntl[9] = 0` disables its own
        // refinement — the hole was already open, and turning the feral
        // default off opened it for everyone on that path. "That path"
        // is the qualifier gh#909 added: the turn-off is scoped to
        // `hessian_approximation=limited-memory`, so on the exact
        // Hessian path the backend is still refining underneath. This
        // layer refines regardless, which is the point — it must not
        // depend on which path the base solve took.
        //
        // The cost the original comment was avoiding is not there to
        // avoid: measured on `kkt_solve_many` with 32 RHS against
        // held factors of dimension 120k/150k/300k (poisson,
        // optcontrol, sparseqp), refined vs unrefined is 0.136/0.120/
        // 0.217 s against 0.138/0.123/0.215 s — inside the noise. The
        // extra substitution runs against the cached matrix, so it
        // never refactorizes, and the pack/unpack around it dominates.
        let allow_inexact = !self.may_refine();
        let ok = {
            let mut pd_ref = self.pd.borrow_mut();
            pd_ref.solve_with_sigma(
                &self.data,
                &self.cq,
                &self.nlp,
                1.0,
                0.0,
                &rhs_iv,
                &mut res_iv,
                allow_inexact,
                /* improve_solution = */ false,
                // Identity on every ordinary solve; the declared-frame
                // diagonal when the held iterate came from crossover
                // (gh#654).
                self.sigma_override(),
            )
        };
        if !ok {
            return false;
        }
        if self.unpack(&res_iv, lhs).is_err() {
            return false;
        }
        self.rescale_bound_multipliers(lhs, &self.sigma.ratio_x, &self.sigma.ratio_s)
    }
}

impl SensBacksolver for PdSensBacksolver {
    fn dim(&self) -> usize {
        self.dims.iter().sum()
    }

    fn solve_many(&self, rhs: &[Number], lhs: &mut [Number], n_rhs: usize) -> bool {
        PdSensBacksolver::solve_many(self, rhs, lhs, n_rhs)
    }

    /// `F` itself, the vector [`Self::solve`] post-multiplies its
    /// result by, so a caller converting an iterate quantity uses the
    /// same numbers the back-solve used.
    fn natural_units_factor(&self) -> Option<&[Number]> {
        self.conj.as_ref().map(|c| c.f.as_slice())
    }

    fn bound_rows(&self) -> Option<&[crate::backsolver::BoundRow]> {
        self.bound_vars.as_deref().map(|v| v.as_slice())
    }

    fn supports_release(&self) -> bool {
        self.bound_vars.is_some()
    }

    fn solve_released(&self, released: &[usize], rhs: &[Number], lhs: &mut [Number]) -> bool {
        self.solve_released_inner(released, rhs, lhs, false)
    }

    fn solve_released_step(&self, released: &[usize], rhs: &[Number], lhs: &mut [Number]) -> bool {
        self.solve_released_inner(released, rhs, lhs, true)
    }

    /// The constraint rows, which neither a release nor a pin changes.
    fn residual(
        &self,
        _released: &[usize],
        rhs: &[Number],
        lhs: &[Number],
        out: &mut [Number],
    ) -> bool {
        if [rhs.len(), lhs.len(), out.len()] != [self.dim(); 3] {
            return false;
        }
        let off = self.offsets();
        let rhs = self.engine_rhs(rhs);
        let mut lhs = lhs.to_vec();
        if let Some(c) = &self.conj {
            lhs.iter_mut().zip(c.f.iter()).for_each(|(l, f)| *l /= f);
        }
        out.fill(0.0);
        if (self.row_residual(&rhs, &lhs, &mut out[off[2]..off[4]])).is_none() {
            return false;
        }
        if let Some(c) = &self.conj {
            out.iter_mut().zip(c.e.iter()).for_each(|(o, e)| *o /= e);
        }
        true
    }

    fn solve_released_pinned(
        &self,
        released: &[usize],
        pinned: &[usize],
        rhs: &[Number],
        lhs: &mut [Number],
    ) -> bool {
        self.bound_vars.is_some() && self.solve_released_pinned_inner(released, pinned, rhs, lhs)
    }

    /// Solve `K · lhs = rhs` against the converged factor, in
    /// **natural (unscaled) units** (pounce#128): when the NLP carries
    /// active scaling (`nlp_scaling_method`, `obj_scaling_factor`,
    /// user scaling) the RHS is pre-multiplied by `E` and the result
    /// post-multiplied by `F` (see the `conj` field doc), so
    /// `lhs = K_natural⁻¹ rhs` for **all eight blocks** — including
    /// the z/v bound-multiplier rows. Use
    /// [`Self::solve_scaled_space`] for the raw factor.
    fn solve(&self, rhs: &[Number], lhs: &mut [Number]) -> bool {
        if rhs.len() != self.dim() || lhs.len() != self.dim() {
            return false;
        }
        self.solve_scaled_space(&self.engine_rhs(rhs), lhs) && self.to_natural_units(lhs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pounce_linalg::dense_vector::DenseVectorSpace;

    fn dense(vals: &[Number]) -> Rc<dyn pounce_linalg::Vector> {
        let mut v = DenseVector::new(DenseVectorSpace::new(vals.len() as Index));
        v.values_mut().copy_from_slice(vals);
        Rc::new(v) as Rc<dyn pounce_linalg::Vector>
    }

    /// The ceiling is where the surviving Schur contribution `a²/Σ`
    /// reaches [`SIGMA_PIN_HEADROOM`] ulps, which is what the whole
    /// rule says it is.
    #[test]
    fn the_ceiling_leaves_the_schur_contribution_representable() {
        for a in [1.0, 3.5, 1e-3, 1e6] {
            let ratio = a * a / sigma_pin_cap(a, 1.0);
            assert!(
                (ratio / (Number::EPSILON * SIGMA_PIN_HEADROOM) - 1.0).abs() < 1e-12,
                "a={a:e}: a²/cap = {ratio:e}, want {:e}",
                Number::EPSILON * SIGMA_PIN_HEADROOM,
            );
        }
    }

    /// A change of variables `x → c·x` sends `Σ → Σ/c²` and `a → a/c`,
    /// so a diagonal that was over its ceiling has to still be over it
    /// afterwards, and one under it has to stay under. Anything keyed
    /// on `a` linearly instead of quadratically fails this.
    ///
    /// The range stops where the ceiling itself saturates — past
    /// `c = 1e3` here the rescaled coefficient is small enough that
    /// [`sigma_pin_cap`] reports no ceiling at all, which is the
    /// deliberate refusal documented there rather than a break in the
    /// invariance.
    #[test]
    fn the_ceiling_is_invariant_to_rescaling_the_variable() {
        for c in [1e-3, 1e-1, 1.0, 1e1, 1e3] {
            let over = 1e27 / (c * c) > sigma_pin_cap(1.0 / c, 1.0);
            assert!(over, "c={c:e}: rescaling moved the entry under its ceiling");
            let under = 1e6 / (c * c) > sigma_pin_cap(1.0 / c, 1.0);
            assert!(
                !under,
                "c={c:e}: rescaling moved the entry over its ceiling"
            );
        }
    }

    /// Neither end of the coefficient range may produce a ceiling that
    /// caps something it should not. Huge: no representable `Σ` reaches
    /// the ceiling, so it is no ceiling. Tiny: the ceiling underflows,
    /// and a `Σ` capped at or below `1` is a released bound rather than
    /// a looser pin, so that is no ceiling either.
    #[test]
    fn a_ceiling_that_cannot_help_is_no_ceiling() {
        for a in [Number::MAX, 1e200, 1e-9, 1e-200, Number::MIN_POSITIVE] {
            let cap = sigma_pin_cap(a, 1.0);
            assert!(
                cap.is_infinite() || cap > 1.0,
                "a={a:e} produced a ceiling of {cap:e}, which would release the bound",
            );
        }
    }

    /// Nothing over its ceiling returns `None`, so an ordinary solve
    /// keeps factoring against the object the calculated quantities
    /// cache rather than an equal copy with a fresh tag.
    #[test]
    fn a_newly_pinned_bound_lands_under_the_ceiling_too() {
        // An addend over the ceiling is held at it, wherever it came
        // from.
        let cap = sigma_pin_cap(1.0, 1.0);
        let add = 1e-9 / (1e-14 * 1e-14);
        assert!(add > cap, "the fixture needs an addend over the ceiling");
        assert_eq!(pinned_entry(1e6, add, cap), cap);
    }

    /// Where the corrector's addend stands against the ceiling once
    /// `corrector::run`'s own clamp is accounted for. Both numbers live
    /// elsewhere (`corrector.rs` sets the margin, `pinned_rows` the form
    /// of the addend), so this reads as documentation until one of them
    /// moves, which is the point.
    #[test]
    fn the_correctors_addend_meets_a_unit_ceiling_at_a_small_base_slack() {
        let mu = 1e-9;
        // `Bound::put_back_margin` of a bound the solve did not hold.
        let addend = |s_base: Number| mu / (1e-10 * s_base).powi(2);

        // A slack of order one leaves the addend clear of the ceiling,
        // and `pinned_entry` is a pass-through.
        let unit = sigma_pin_cap(1.0, 1.0);
        let most = addend(1.0);
        assert!(most < unit, "{most:e} should sit under {unit:e}");
        assert_eq!(pinned_entry(0.0, most, unit), most);

        // A bound that started nearer brings more than the row can
        // represent, and lands on the ceiling.
        assert!(addend(1e-2) > unit);
        assert_eq!(pinned_entry(0.0, addend(1e-2), unit), unit);

        // The crossover between the two, which is what would move if
        // either the margin or the headroom were retuned.
        let crossover = (mu * Number::EPSILON * SIGMA_PIN_HEADROOM).sqrt() / 1e-10;
        assert!(
            (3e-2..5e-2).contains(&crossover),
            "the ceiling binds below a base slack of {crossover:e}",
        );
    }

    /// The objective's factor multiplies every curvature and every `Σ`, so
    /// the ceiling follows it up (gh#1450). It does not follow it down, a
    /// negative factor is a maximization of the same scale, and "no
    /// ceiling" stays that.
    #[test]
    fn the_ceiling_follows_the_objectives_factor_up() {
        let unit = sigma_pin_cap(1.0, 1.0);
        for (df, want) in [(5e9, 5e9 * unit), (-5e9, 5e9 * unit), (1e-3, unit)] {
            assert_eq!(sigma_pin_cap(1.0, df), want, "df = {df:e}");
        }
        assert!(sigma_pin_cap(1e-9, 5e9).is_infinite());
        // gh#1450 at c = 1e6: the `cap` row's Σ of 1.5e20 is `3e10` in the
        // model's units, which the ceiling has to leave standing.
        assert!(1.5e20 < sigma_pin_cap(1.0, 5e9) && 1.5e20 > unit);
    }

    /// gh#1450: a constraint row multiplied by `r` has a slack `r` times as
    /// large, a multiplier `1/r` times and a coefficient `r` times, so `Σ`
    /// is on the same side of the ceiling for every `r` below one.
    #[test]
    fn a_rows_ceiling_follows_its_coefficients_up() {
        let unit = sigma_pin_cap(1.0, 1.0);
        for r in [1.0, 1e-1, 1e-3, 1e-6] {
            for sigma in [1e-3 * unit, 1e3 * unit] {
                assert_eq!(sigma / (r * r) > row_pin_cap(r, 1.0), sigma > unit, "{r:e}");
            }
        }
        for a in [0.0, 1.0, 1e3, 1e-200] {
            assert_eq!(row_pin_cap(a, 1.0), unit, "a = {a:e}");
        }
    }

    #[test]
    fn two_representable_contributions_can_swamp_a_row_together() {
        // Neither half is over the ceiling; their sum is. Capping the
        // addend alone would let this through, which is why the
        // ceiling is applied to the entry.
        let cap = sigma_pin_cap(1.0, 1.0);
        let (had, add) = (0.7 * cap, 0.7 * cap);
        assert!(had < cap && add < cap && had + add > cap);
        assert_eq!(pinned_entry(had, add, cap), cap);
    }

    #[test]
    fn a_pinned_entry_under_the_ceiling_is_just_the_sum() {
        let cap = sigma_pin_cap(1.0, 1.0);
        assert_eq!(pinned_entry(2.0, 3.0, cap), 5.0);
        // A variable in no constraint row has no ceiling, so the
        // corrector's pin reaches the diagonal whole.
        assert_eq!(pinned_entry(2.0, 1e30, Number::INFINITY), 1e30 + 2.0);
    }

    #[test]
    fn a_diagonal_under_its_ceiling_is_left_alone() {
        let sigma = dense(&[1.0, 1e6, 0.0, 1e12]);
        assert!(cap_sigma(&sigma, &|_| sigma_pin_cap(1.0, 1.0)).is_none());
    }

    /// Over the ceiling, only the offending entries move.
    #[test]
    fn only_the_entries_over_their_ceiling_move() {
        let cap = sigma_pin_cap(1.0, 1.0);
        let sigma = dense(&[1.0, 1e27, 1e6, Number::INFINITY]);
        let capped = cap_sigma(&sigma, &|i| if i == 2 { Number::INFINITY } else { cap })
            .expect("two entries are over their ceiling");
        let got = capped
            .as_any()
            .downcast_ref::<DenseVector>()
            .expect("dense")
            .expanded_values();
        assert_eq!(got, vec![1.0, cap, 1e6, cap]);
    }
}
