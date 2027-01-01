//! Cone abstraction for the convex IPM.
//!
//! Phase 2 of the LP/QP plan builds the interior-point iteration over a
//! `Cone` abstraction with only the nonnegative orthant implemented, so
//! that Phases 4–6 (SOCP / exponential / power / PSD) are cone
//! *extensions* rather than a rewrite (see `dev-notes/lp-qp-routing.md`).
//!
//! A cone owns everything the IPM needs that is cone-specific:
//! - the central-path measure `μ = ⟨s, z⟩ / degree`,
//! - the scaling block that enters the KKT system,
//! - the complementarity residual `s ∘ z - σμ e`,
//! - the fraction-to-boundary step length keeping `(s, z)` in the cone.
//!
//! The IPM driver (`crate::ipm`) is otherwise cone-agnostic. For the
//! nonnegative orthant (LP/QP) the "∘" product is elementwise and the
//! scaling block is the diagonal `s ⊘ z`; richer cones override these
//! with their Nesterov–Todd scaling.

pub mod chordal;
pub mod composite;
pub mod exp;
pub mod nonneg;
pub mod nonsym;
pub mod power;
pub mod psd;
pub mod soc;

pub use composite::{CompositeCone, ConeKind, ConeSpec};
pub use exp::ExponentialCone;
pub use nonneg::NonnegCone;
pub use nonsym::NonsymScaling;
pub use power::PowerCone;
pub use psd::PsdCone;
pub use soc::SecondOrderCone;

/// Barrier oracles for a convex cone — the interface a **non-symmetric**
/// cone (exponential, power) exposes to the homogeneous self-dual embedding
/// driver ([`crate::hsde`]).
///
/// Symmetric cones (orthant, second-order, PSD) are self-scaled and the IPM
/// drives them with a single Nesterov–Todd scaling point (`W²`, via
/// [`Cone::kkt_block`]). Non-symmetric cones have **no** such point; the
/// path-following method instead uses the logarithmically-homogeneous
/// self-concordant barrier `f` directly (Nesterov–Todd 1997; Skajaa–Ye
/// 2015): the central path is `z = −μ ∇f(s)`, and the Hessian `∇²f` plays
/// the role `W²` plays for symmetric cones.
///
/// A valid degree-`ν` log-homogeneous barrier satisfies, for all `t > 0`
/// and interior `p`:
/// - `f(t·p) = f(p) − ν·log t`,
/// - `⟨∇f(p), p⟩ = −ν`,
/// - `∇²f(p)·p = −∇f(p)`.
///
/// These identities are exact and are used as validation invariants
/// (see the `exp` cone tests) in addition to finite-difference checks.
pub trait BarrierCone {
    /// Barrier parameter `ν` (the exponential cone's is 3).
    fn barrier_degree(&self) -> f64;

    /// The barrier value `f(p)`. `NAN`/`+∞` outside the (open) cone.
    fn barrier(&self, point: &[f64]) -> f64;

    /// Gradient `∇f(p)` (writes `dim` values).
    fn barrier_grad(&self, point: &[f64], out: &mut [f64]);

    /// Hessian `∇²f(p)`, lower triangle row-major
    /// (`[ (0,0); (1,0),(1,1); … ]`, `dim·(dim+1)/2` values).
    fn barrier_hess_lower(&self, point: &[f64], out: &mut [f64]);

    /// Solve `∇²f(p)·v = b` for a 3-D barrier. In closed form: the Hessian's
    /// condition number grows like `1/ψ²` towards the boundary, and a
    /// factorization of it is noise long before the solution is.
    fn barrier_hess_solve(&self, point: &[f64], b: &[f64; 3]) -> [f64; 3];

    /// The shadow point `−∇f*(d)` of a dual point: the `p ∈ int K` with
    /// `∇f(p) = −d`, for a 3-D barrier. `None` unless `d ∈ int K*`.
    fn conjugate_point(&self, d: &[f64]) -> Option<[f64; 3]>;

    /// The third-order directional term `∇³f(p)[u, v]` of a 3-D barrier.
    fn barrier_third(&self, point: &[f64], u: &[f64; 3], v: &[f64; 3]) -> [f64; 3];

    /// Whether `point` is in the strict interior of the primal cone, to a
    /// relative tolerance `tol`.
    fn in_primal_cone(&self, point: &[f64], tol: f64) -> bool;

    /// Whether `point` is in the strict interior of the dual cone.
    fn in_dual_cone(&self, point: &[f64], tol: f64) -> bool;

    /// A fixed strictly-interior reference point that lies in **both** the
    /// primal cone `K` and the dual cone `K*` (writes `dim` values): the
    /// starting iterate `s = z = e` of the non-symmetric HSDE driver.
    fn interior_reference(&self, out: &mut [f64]);
}

/// The `(z, z)` scaling block a cone contributes to the symmetric KKT
/// system. The driver places `-(block) - reg·I` at the cone's diagonal /
/// dense positions. The nonnegative orthant is [`ConeBlock::Diagonal`]
/// (`sᵢ/zᵢ`); the second-order cone is [`ConeBlock::DenseLower`] (its
/// Nesterov–Todd Hessian `W²`, dense within the cone).
#[derive(Debug, Clone, PartialEq)]
pub enum ConeBlock {
    /// One value per row — the `(z, z)` diagonal (orthant: `sᵢ/zᵢ`).
    Diagonal(Vec<f64>),
    /// Dense symmetric `dim × dim` block, lower triangle row-major
    /// (`[ (0,0); (1,0),(1,1); (2,0),(2,1),(2,2); … ]`).
    DenseLower { dim: usize, lower: Vec<f64> },
    /// A `diag(d) + u uᵀ` block — the second-order cone's Nesterov–Todd
    /// Hessian in **diagonal-plus-rank-1** form (`d = η²·diag(−1,1,…,1)`,
    /// `u = √2 η w̄`). The KKT assembly represents the rank-1 update with a
    /// single auxiliary variable per cone (the ECOS/Clarabel "sparse SOC"
    /// trick), keeping the factorization sparse for large cones instead of
    /// an `O(m²)` dense block.
    DiagPlusRank1 { diag: Vec<f64>, u: Vec<f64> },
}

/// A symmetric cone over which the IPM maintains a primal slack `s` and
/// dual `z`. Phase 2 ships only [`NonnegCone`]; the trait exists so the
/// driver code does not bake in the orthant.
pub trait Cone {
    /// Barrier degree (the orthant's is its dimension). Used to form the
    /// central-path parameter `μ = ⟨s, z⟩ / degree`.
    fn degree(&self) -> usize;

    /// The cone's identity element `e` (the well-centered interior point
    /// used to cold-start `s` and `z`). Orthant: all ones; second-order
    /// cone: `(1, 0, …, 0)`. Writes `dim` values.
    fn identity(&self, out: &mut [f64]);

    /// Dimension of the slack/dual vectors this cone owns.
    fn dim(&self) -> usize;

    /// Duality measure `⟨s, z⟩ / degree`.
    fn mu(&self, s: &[f64], z: &[f64]) -> f64;

    /// Diagonal of the cone's scaling block as it enters the (z, z)
    /// position of the symmetric KKT system. For the nonnegative orthant
    /// this is `s ⊘ z`; the IPM places `-scaling` on that diagonal.
    fn scaling_diag(&self, s: &[f64], z: &[f64], out: &mut [f64]);

    /// Complementarity residual `r = s ∘ z - σμ e`. With `sigma_mu = 0`
    /// this is the affine (predictor) target; with `σμ > 0` it is the
    /// centered path-following target.
    fn comp_residual(&self, s: &[f64], z: &[f64], sigma_mu: f64, out: &mut [f64]);

    /// Mehrotra corrector complementarity residual
    /// `r = s ∘ z + ds_aff ∘ dz_aff - σμ e`, where `ds_aff`/`dz_aff` are
    /// the affine-predictor steps. The `ds_aff ∘ dz_aff` second-order
    /// term is what gives Mehrotra its faster convergence; it is
    /// cone-specific (elementwise for the orthant), so it lives behind
    /// this trait rather than in the driver.
    fn comp_residual_corrector(
        &self,
        s: &[f64],
        z: &[f64],
        ds_aff: &[f64],
        dz_aff: &[f64],
        sigma_mu: f64,
        out: &mut [f64],
    );

    /// Recover the slack step `ds` from the dual step `dz` and the
    /// complementarity residual, given the current `(s, z)`:
    /// `ds = -(r_comp ⊘ z) - (s ⊘ z) ∘ dz`.
    fn recover_ds(&self, s: &[f64], z: &[f64], r_comp: &[f64], dz: &[f64], ds: &mut [f64]);

    /// The cone's `(z, z)` scaling block for the symmetric KKT system (see
    /// [`ConeBlock`]). For the orthant this is the diagonal `sᵢ/zᵢ`; richer
    /// cones return their dense Nesterov–Todd Hessian. The driver assembles
    /// `-(block) - reg·I`.
    fn kkt_block(&self, s: &[f64], z: &[f64]) -> ConeBlock;

    /// The cone's contribution to the reduced KKT right-hand side at the
    /// `(z)` rows: the term added to `-r_g`. For the orthant this is
    /// `r_comp ⊘ z`; richer cones apply their scaling. Writes `dim` values.
    fn rhs_comp_term(&self, s: &[f64], z: &[f64], r_comp: &[f64], out: &mut [f64]);

    /// Project a warm `(s, z)` into the strict interior of this cone (in
    /// place) and rebalance, lifting it off the boundary by at least
    /// `floor`. For the orthant: shift each component positive, then a
    /// Mehrotra centering step. For the second-order cone: lift the
    /// "distance to boundary" `λ_min = s₀ − ‖s₁‖` to `≥ floor`. Used by the
    /// warm-start path (see [`crate::QpWarmStart`]).
    fn recenter_warm(&self, s: &mut [f64], z: &mut [f64], floor: f64);

    /// Largest `α ∈ (0, 1]` such that `v + α dv` stays inside the cone,
    /// scaled by the fraction-to-boundary parameter `tau`. For the
    /// orthant: `min over dv_i<0 of -tau * v_i / dv_i`, capped at 1.
    fn max_step(&self, v: &[f64], dv: &[f64], tau: f64) -> f64;

    /// Membership test for the cone's **dual** cone, to absolute tolerance
    /// `tol`: `true` iff `z` lies in (or within `tol` of) the dual cone. Used
    /// to validate a Farkas/recession direction before certifying primal
    /// infeasibility — a certificate is only honest if its dual multipliers
    /// actually lie in the dual cone. The cones shipped here (nonnegative
    /// orthant, second-order, PSD) are self-dual, so this tests `z` against
    /// the cone itself: orthant `zᵢ ≥ −tol`; SOC `z₀ ≥ ‖z₁‖ − tol`; PSD
    /// `λ_min(smat z) ≥ −tol`.
    fn in_dual_cone(&self, z: &[f64], tol: f64) -> bool;
}
