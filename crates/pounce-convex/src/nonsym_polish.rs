//! Active-set **polish** of an exponential- or power-cone solution (gh#1085).
//!
//! The non-symmetric HSDE driver ([`crate::hsde_nonsym`]) cannot drive its
//! residuals much below `~1e-7` on an exp-cone model. Near the cone boundary
//! the `(z,z)` scaling block `M⁻¹` has eigenvalues `~μ`, `~1` and `~1/μ`, and
//! a dense 3×3 representation loses the `~μ` one to rounding once
//! `μ ≲ 1e-8` (absolute error `ε/μ`). The block then reads as indefinite and
//! the step collapses. Its objective is right by then, but its minimizer is
//! not: on a cond-18 Poisson regression the `Optimal` point was `1.8e-4` from
//! the minimizer, and tightening `tol` stalled at `1.5e-5`.
//!
//! The power cone has the same gap: the adversary's CES-utility model returned
//! `optimal` with `x` `6.6e-3` from its closed form, at an objective error of
//! `6e-8`.
//!
//! The polish leaves the barrier behind once the IPM has identified the
//! active set. At a strictly complementary optimum every exp or power block is
//! one of
//!
//! - **inactive** — `s` interior to the cone, `z = 0`,
//! - **active** — `s` on the smooth part of the cone's boundary, where the
//!   cone is locally one smooth inequality `ψ(s) ≥ 0`, so `ψ(s) = 0` and
//!   `z = λ·∇ψ(s)` with `λ ≥ 0` (`∇ψ` is the normal of the cone at `s`, and
//!   `⟨∇ψ(s), s⟩ = ψ(s) = 0` because `ψ` is 1-homogeneous):
//!   - exp: `ψ(s) = s₁·log(s₂/s₁) − s₀`, smooth where `s₁, s₂ > 0`;
//!   - power `K_α`: `ψ(s) = s₁^α·s₂^{1−α} − σ·s₀` with `σ = sign(s₀)`. Where
//!     `s₁, s₂ > 0` the boundary has `|s₀| = s₁^α s₂^{1−α} > 0`, so `σ` is
//!     fixed and only that one of the two inequalities `±s₀ ≤ s₁^α s₂^{1−α}`
//!     can bind. The boundary is non-smooth only where `s₁ = 0` or `s₂ = 0`,
//! - **held** — `s` on a face or at the apex, where the vanishing rows of `s`
//!   are plain equalities `sᵢ = 0` with multipliers `zᵢ`: exp `s₁ = 0` (with
//!   `s₀` or `s₂` too when they vanish), a power cone's `s₀ = s₁ = 0` or
//!   `s₀ = s₂ = 0`, or all three at the apex,
//!
//! every second-order block is inactive, active on `ψ(s) = s₀ − ‖s̄‖` (smooth
//! away from the apex, `∇ψ = (1, −s̄/‖s̄‖)`, `−∇²ψ = (I − ūūᵀ)/‖s̄‖` on `s̄`), or
//! held at its apex, every PSD block is inactive or held at the nullity of its
//! `S` ([`crate::psd_active`]), and every orthant row is active (`sᵢ = 0`) or
//! inactive (`zᵢ = 0`). On that guess the KKT conditions are a square system of
//! smooth equations,
//!
//! ```text
//!   c + Px + Aᵀy + G_oᵀz_o + Σ_k λ_k G_kᵀ∇ψ(s_k) = 0
//!                                      Ax = b
//!                                     G_o x = h_o   (active orthant and held rows)
//!                       h_k − G_k x = s_k, ψ(s_k) = 0   (each active block k)
//! ```
//!
//! and Newton's method on it converges quadratically from the IPM point.
//! The Jacobian is the symmetric KKT matrix
//! `[P + Σ λ_k G_kᵀ(−∇²ψ)G_k, Aᵀ, G_oᵀ, Jᵀ; A; G_o; J]` with
//! `J_k = −∇ψ(s_k)ᵀG_k`, in the unknowns `(x, y, z_o, −λ)`. `−∇²ψ` is PSD
//! (exp: ψ is the perspective of `log`; power: a weighted geometric mean minus
//! a linear term; both concave), which makes the `(x,x)` block PSD. Both ψ's
//! Hessians live on `(s₁, s₂)` only.
//!
//! ## Blocks on or near a face (gh#1430)
//!
//! A block on a face used to abandon the polish for the whole problem, so one
//! zero coordinate cost every other block its accuracy. Two things keep it
//! going:
//!
//! - **Held blocks.** Which blocks sit on a face is guessed from the IPM dual
//!   (`|z₀|` negligible beside the multiplier of the vanishing coordinate), and
//!   checked on the polished multipliers: on a face the dual must be completed
//!   to a point of `K*` ([`face_dual`]), which costs a coordinate of size
//!   `e^{−θ}`-ish. If that is not negligible the block is *near* the face, not
//!   on it, and is re-solved as active from the now accurate multipliers.
//! - **`s_k` is its own unknown.** With `s₁ = 1e-9` the IPM knows `s₁` to no
//!   digits at all (it may even be negative), and `log(s₂/s₁)` enters the
//!   stationarity condition. So `s_k` is not read off `x`: it is carried on
//!   the boundary, parametrized by its larger coordinate and
//!   `θ = log(s₂/s₁)`, started from the ratio of the *dual* coordinates when
//!   that is the better known side, and tied to `h_k − G_k x` by a linear
//!   residual. Eliminating it leaves the matrix above unchanged.
//!
//! ## Guessing is scale-free
//!
//! Every guess compares a primal quantity with a dual one (`sᵢ < zᵢ`, a block's
//! margin with its `‖z‖`). Scaling the cost scales `z` and not `s`, so those
//! comparisons are made against `ω·z` with `ω = ‖s‖∞/‖z‖∞` over all the
//! inequality rows: with a cost of `1e-4·t` the unscaled test read every
//! near-face p-norm block as inactive and the polish stalled. The unscaled
//! guesses are still tried after the scaled ones, so a model the scaled guess
//! misreads keeps what it had.
//!
//! The polish only proposes a point. It returns `None` whenever no guess
//! converges: the factorization fails, when Newton stalls, or when the result breaks a sign
//! condition (a negative multiplier, an inactive row or block leaving its
//! cone). The driver then compares the proposal with the IPM point on the
//! scale-relative KKT certificate it already uses to judge optimality, and
//! keeps the IPM point unless the proposal does better.

use crate::cones::{BarrierCone, PsdCone};
use crate::hsde_nonsym::{NonsymCone, NsBlock};
use crate::ipm::{dot, inf_norm};
use crate::psd_active::{PsdActive, PsdEval, guess_nullity};
use crate::qp::QpProblem;
use pounce_common::types::Index;
use pounce_linsol::{Factorization, SparseSymLinearSolverInterface};
use std::collections::BTreeMap;

/// Newton iterations the polish may take. Convergence from an IPM point is
/// quadratic, so a good guess needs 2–4; the cap only bounds a bad one.
const MAX_NEWTON: usize = 20;

/// Static regularization of the polish KKT (`+δ` on the `(x,x)` block, `−δ`
/// on the multiplier blocks), so a model whose curvature lives only in its
/// constraints (an LP part) still factors. Newton recomputes the residual
/// exactly every iteration, so δ slows convergence by a factor of `δ` relative
/// to the curvature and does not move the point it converges to.
const POLISH_REG: f64 = 1e-12;

/// Residual (relative to the magnitude of the data) at which Newton stops:
/// a few ulps. It cannot do better, since the residuals are evaluated in
/// doubles.
const NEWTON_RTOL: f64 = 1e-15;

/// Residual (relative, as [`NEWTON_RTOL`]) Newton must have reached for the
/// polish to propose anything. A correct guess lands within a few ulps; a
/// wrong one stalls orders of magnitude above this (an inconsistent system
/// has no root to converge to).
const CONVERGED_RTOL: f64 = 1e-10;

/// How far below zero (relative to the magnitude of the multipliers) a
/// polished multiplier may sit and still be read as zero. A multiplier
/// converging to `0` on a weakly active constraint lands on either side of
/// it by rounding; anything past this is a wrong active-set guess.
const SIGN_SLACK: f64 = 1e-12;

/// `|z₀|` over the vanishing coordinate's multiplier, at or below which the
/// first guess puts a block on a face. Generous, because a wrong face guess is
/// caught on the polished multipliers; the second guess (`0`) covers the
/// blocks it cannot catch.
const FACE_GUESS_RTOL: f64 = 1e-3;

/// `‖s‖∞ / ‖z‖∞` at or below which the first guess puts a block at the apex.
const APEX_GUESS_RTOL: f64 = 1e-5;

/// Relative size below which what a held face leaves out (the completed dual
/// coordinate, and the distance to the smooth boundary point with the same
/// dual) is rounding, so the block is on the face to double precision.
const FACE_NEGLIGIBLE: f64 = 1e-15;

/// The first guess holds a block on a face when the IPM dual says it leaves
/// out no more than this. Above [`FACE_NEGLIGIBLE`] because that dual is only
/// known to the IPM's accuracy, and the polished one decides.
const FACE_NEGLIGIBLE_GUESS: f64 = 1e-12;

/// `|z₀|` of a held face at or below this, relative to the largest multiplier,
/// is rounding in the stationarity row it was solved from. Kept at a few ulps:
/// `|s₀| ∝ |z₀|^{α/(1−α)}` turns a small `z₀` into a much larger `s₀`.
const Z0_ROUNDING: f64 = 8.0 * f64::EPSILON;

/// Times one starting guess may be corrected by re-solving held blocks as
/// active ones. Each correction only moves blocks off their faces.
const MAX_CORRECTIONS: usize = 4;

/// A non-orthant block of the product.
#[derive(Clone, Copy)]
enum PBlock<'a> {
    Nonsym(&'a NonsymCone),
    /// A second-order cone of the given dimension.
    Soc(usize),
    /// A PSD cone of the given matrix order.
    Psd(usize),
}

impl PBlock<'_> {
    fn dim(&self) -> usize {
        match self {
            PBlock::Nonsym(_) => 3,
            PBlock::Soc(m) => *m,
            PBlock::Psd(n) => n * (n + 1) / 2,
        }
    }
}

/// Which smooth boundary function ψ an active block is held on.
#[derive(Clone, Copy)]
enum Boundary {
    /// `ψ = s₁·log(s₂/s₁) − s₀`.
    Exp,
    /// `ψ = s₁^α s₂^{1−α} − σ·s₀`, `σ = ±1` the sign of `s₀` at the IPM point.
    Pow { alpha: f64, sigma: f64 },
}

/// The guess for one block (see the module docs).
#[derive(Clone, Copy, PartialEq)]
enum Guess {
    Inactive,
    Active,
    /// The rows of `s` held at zero (exp/power).
    Held([bool; 3]),
    /// A second-order block held at its apex, all its rows at zero.
    SocApex,
    /// A PSD block whose `S` has this nullity (`≥ 1`).
    Nullity(usize),
}

/// What an active block is held on.
#[derive(Clone, Copy)]
enum RowKind {
    /// An exp/power boundary, with `s_k` its own unknown.
    Smooth(Boundary),
    /// `s₀ − ‖s̄‖ = 0` of a second-order block, with `s_k = h_k − G_k x`.
    Soc(usize),
}

impl RowKind {
    fn dim(&self) -> usize {
        match self {
            RowKind::Smooth(_) => 3,
            RowKind::Soc(m) => *m,
        }
    }
}

/// One active exp/power block of the polish system.
struct ConeRow {
    /// Row offset of the block in `G`/`h`.
    off: usize,
    /// Its multiplier's position among the polish unknowns.
    col: usize,
    /// The boundary it is held on.
    kind: RowKind,
}

/// A point on the smooth boundary, by its larger coordinate `rho` of
/// `(s₁, s₂)` and `θ = log(s₂/s₁)`.
#[derive(Clone, Copy)]
struct BoundaryPoint {
    rho: f64,
    theta: f64,
}

impl BoundaryPoint {
    fn s(&self, kind: Boundary) -> [f64; 3] {
        let (s1, s2) = if self.theta >= 0.0 {
            (self.rho * (-self.theta).exp(), self.rho)
        } else {
            (self.rho, self.rho * self.theta.exp())
        };
        let s0 = match kind {
            Boundary::Exp => s1 * self.theta,
            // s₁^α s₂^{1−α} = s₂·e^{−αθ} = s₁·e^{(1−α)θ}.
            Boundary::Pow { alpha, sigma } => {
                let e = if self.theta >= 0.0 {
                    -alpha * self.theta
                } else {
                    (1.0 - alpha) * self.theta
                };
                sigma * self.rho * e.exp()
            }
        };
        [s0, s1, s2]
    }

    /// Move along `step·ds` (a tangent of the boundary at `s`).
    fn moved(&self, s: &[f64; 3], ds: &[f64; 3], step: f64) -> BoundaryPoint {
        let d_rho = if self.theta >= 0.0 { ds[2] } else { ds[1] };
        let rho = self.rho + step * d_rho;
        let theta = self.theta + step * (ds[2] / s[2] - ds[1] / s[1]);
        // `rho` names the larger coordinate, which changes when θ changes sign.
        let rho = match (self.theta >= 0.0, theta >= 0.0) {
            (true, false) => rho * (-theta).exp(),
            (false, true) => rho * theta.exp(),
            _ => rho,
        };
        BoundaryPoint { rho, theta }
    }
}

/// `ψ(s)`, its gradient and the `(1,2)` block of its Hessian (the only nonzero
/// one, lower triangle `[h₁₁; h₂₁, h₂₂]`), at a point with `s₁, s₂ > 0`.
fn psi(kind: Boundary, s: &[f64]) -> (f64, [f64; 3], [f64; 3]) {
    let (s0, s1, s2) = (s[0], s[1], s[2]);
    match kind {
        Boundary::Exp => {
            let l = (s2 / s1).ln();
            let g = [-1.0, l - 1.0, s1 / s2];
            // ∇²ψ on (s₁, s₂): [−1/s₁; 1/s₂, −s₁/s₂²].
            let h = [-1.0 / s1, 1.0 / s2, -s1 / (s2 * s2)];
            (s1 * l - s0, g, h)
        }
        Boundary::Pow { alpha, sigma } => {
            let om = 1.0 - alpha;
            let gm = s1.powf(alpha) * s2.powf(om);
            let g = [-sigma, alpha * gm / s1, om * gm / s2];
            // ∇²(s₁^α s₂^{1−α}) = α(1−α)·gm·[−1/s₁²; 1/(s₁s₂), −1/s₂²].
            let c = alpha * om * gm;
            let h = [-c / (s1 * s1), c / (s1 * s2), -c / (s2 * s2)];
            (gm - sigma * s0, g, h)
        }
    }
}

/// The boundary function of `cone` on the side `σ` (ignored by exp).
fn boundary(cone: &NonsymCone, sigma: f64) -> Boundary {
    match cone {
        NonsymCone::Exp(_) => Boundary::Exp,
        NonsymCone::Power(c) => Boundary::Pow {
            alpha: c.alpha,
            sigma,
        },
    }
}

/// `±1`, the side of the `s₀ = 0` plane `v` is on.
fn side(v: f64) -> f64 {
    if v < 0.0 { -1.0 } else { 1.0 }
}

/// How far `s` is inside the closed cone, in the units of `s` (negative
/// outside).
fn primal_margin(cone: &NonsymCone, s: &[f64]) -> f64 {
    if s[1] > 0.0 && s[2] > 0.0 {
        return psi(boundary(cone, side(s[0])), s).0;
    }
    let low = s[1].min(s[2]).min(0.0);
    match cone {
        NonsymCone::Exp(_) => low.min(-s[0]),
        NonsymCone::Power(_) => low.min(-s[0].abs()),
    }
}

/// `−∇²ψ` as `(row, row, value)` entries over a block's rows.
type Hessian = Vec<(usize, usize, f64)>;

/// `ψ = s₀ − ‖s̄‖` of a second-order block, its gradient, and `−∇²ψ` (PSD) as
/// `(row, row, value)` entries over the block's rows. `None` at `s̄ = 0`,
/// where ψ is not differentiable.
fn soc_psi(s: &[f64]) -> Option<(f64, Vec<f64>, Hessian)> {
    let nb = s[1..].iter().map(|v| v * v).sum::<f64>().sqrt();
    if !(nb > 0.0 && nb.is_finite()) {
        return None;
    }
    let mut g = Vec::with_capacity(s.len());
    g.push(1.0);
    g.extend(s[1..].iter().map(|v| -v / nb));
    let mut nh = Vec::with_capacity((s.len() - 1) * (s.len() - 1));
    for i in 1..s.len() {
        for j in 1..s.len() {
            let delta = if i == j { 1.0 } else { 0.0 };
            nh.push((i, j, (delta - (s[i] / nb) * (s[j] / nb)) / nb));
        }
    }
    Some((s[0] - nb, g, nh))
}

/// `s₀ − ‖s̄‖`: how far `s` is inside a second-order cone (negative outside).
fn soc_margin(s: &[f64]) -> f64 {
    s[0] - s[1..].iter().map(|v| v * v).sum::<f64>().sqrt()
}

/// Guess where a second-order block sits, as [`guess_block`] does for
/// exp/power (`z` already scaled by `ω`).
fn guess_soc(s: &[f64], z: &[f64], faces: bool) -> Guess {
    let zmag = inf_norm(z);
    if faces && zmag > 0.0 && inf_norm(s) <= APEX_GUESS_RTOL * zmag {
        return Guess::SocApex;
    }
    let margin = soc_margin(s);
    let noise = APEX_GUESS_RTOL * inf_norm(s);
    if margin < zmag && (margin > 0.0 || zmag > noise) {
        Guess::Active
    } else {
        Guess::Inactive
    }
}

/// Guess the nullity of a PSD block of order `n` (`z` already scaled by `ω`).
fn guess_psd(s: &[f64], z: &[f64], n: usize) -> Guess {
    match guess_nullity(s, z, n) {
        0 => Guess::Inactive,
        k => Guess::Nullity(k),
    }
}

/// `θ` of the boundary point whose normal is along `z`, from the well
/// determined ratio of `z`: `∇ψ = (−1, θ−1, e^{−θ})` for exp, and
/// `(−σ, α·e^{(1−α)θ}, (1−α)·e^{−αθ})` for power, where the larger of the
/// last two is used.
fn theta_of_dual(cone: &NonsymCone, z: &[f64]) -> Option<f64> {
    let u = z[0].abs();
    let theta = match cone {
        NonsymCone::Exp(_) if z[0] < 0.0 => 1.0 + z[1] / u,
        NonsymCone::Exp(_) => return None,
        NonsymCone::Power(c) => {
            let (v, w) = (z[1] / c.alpha, z[2] / (1.0 - c.alpha));
            if v >= w {
                (v / u).ln() / (1.0 - c.alpha)
            } else {
                -(w / u).ln() / c.alpha
            }
        }
    };
    theta.is_finite().then_some(theta)
}

/// `(|s₀|, dual coordinate)` a face leaves out when `z₀ ≠ 0` puts the optimum
/// at the smooth boundary point with that dual: `|s₀|` relative to the larger
/// of `(s₁, s₂)`, and the dual coordinate the face has at zero (`z₂` on the
/// face `s₁ = 0`, else `z₁`) relative to `|z₀|`. `None` without such a point.
fn left_out(cone: &NonsymCone, s1_face: bool, z: &[f64]) -> Option<(f64, f64)> {
    let theta = theta_of_dual(cone, z)?;
    let kind = boundary(cone, -side(z[0]));
    let s0 = BoundaryPoint { rho: 1.0, theta }.s(kind)[0].abs();
    let dual = match kind {
        Boundary::Exp => (-theta).exp(),
        Boundary::Pow { alpha, .. } if s1_face => (1.0 - alpha) * (-alpha * theta).exp(),
        Boundary::Pow { alpha, .. } => alpha * ((1.0 - alpha) * theta).exp(),
    };
    Some((s0, dual))
}

/// The boundary point (and side σ) an active block starts from. Its larger
/// coordinate comes from `s`; `θ` from whichever of `s` and `z` knows it
/// better: an absolute error `ε` in both puts `ε/min(s₁, s₂)` on the one and
/// `ε/|z₀|` on the other.
///
/// That comparison weighs a primal coordinate against a dual one, so it is
/// only meaningful for a `z` scaled by `ω` (see the module docs), and even
/// then it is a heuristic: either start is a valid one, Newton corrects it,
/// and the driver's certificate decides whether the result is kept.
fn start_point(cone: &NonsymCone, s: &[f64], z: &[f64]) -> Option<(Boundary, BoundaryPoint)> {
    let rho = s[1].max(s[2]);
    let small = s[1].min(s[2]);
    if rho.is_nan() || rho <= 0.0 {
        return None;
    }
    let from_dual = if small < z[0].abs() {
        theta_of_dual(cone, z).map(|th| (boundary(cone, -side(z[0])), th))
    } else {
        None
    };
    let (kind, theta) = match from_dual {
        Some(k) => k,
        None if small > 0.0 => (boundary(cone, side(s[0])), (s[2] / s[1]).ln()),
        None => return None,
    };
    Some((kind, BoundaryPoint { rho, theta }))
}

/// Guess where a block sits from the IPM's `(s, z)`: at a strictly
/// complementary optimum one of each (primal margin, dual magnitude) pair is
/// `O(μ)` and the other `O(1)`. `faces = false` guesses no held block.
fn guess_block(cone: &NonsymCone, s: &[f64], z: &[f64], faces: bool) -> Guess {
    let zmag = inf_norm(z);
    if faces && zmag > 0.0 {
        if inf_norm(s) <= APEX_GUESS_RTOL * zmag {
            return Guess::Held([true; 3]);
        }
        let on_face = |i: usize| {
            s[i] < z[i]
                && (z[0].abs() <= FACE_GUESS_RTOL * z[i]
                    || left_out(cone, i == 1, z)
                        .is_some_and(|(s0, dual)| s0.max(dual) <= FACE_NEGLIGIBLE_GUESS))
        };
        match cone {
            // s₁ = 0, s₀ ≤ 0 ≤ s₂; s₀ and s₂ may vanish as well.
            NonsymCone::Exp(_) if on_face(1) => {
                return Guess::Held([-s[0] <= z[0].abs(), true, s[2] < z[2]]);
            }
            NonsymCone::Power(_) if s[1] <= s[2] && on_face(1) => {
                return Guess::Held([true, true, false]);
            }
            NonsymCone::Power(_) if s[2] < s[1] && on_face(2) => {
                return Guess::Held([true, false, true]);
            }
            _ => {}
        }
    }
    let margin = primal_margin(cone, s);
    // Outside the cone (by the IPM's accuracy) the margin says nothing about
    // the side; a dual that is itself noise does.
    let noise = APEX_GUESS_RTOL * inf_norm(s);
    if margin < zmag && (margin > 0.0 || zmag > noise) {
        Guess::Active
    } else {
        Guess::Inactive
    }
}

/// Verdict on a held block's polished multipliers `z` (zero on the rows not
/// held).
enum HeldDual {
    /// `z ∈ K*` to rounding (possibly after completing it): the guess stands.
    Holds,
    /// The block belongs on the smooth boundary near its face; `z` was still
    /// completed to a point of `K*`.
    NearFace,
    /// `z ∉ K*`: the guess is wrong.
    Outside,
}

/// Judge the multipliers of a held block, completing them to `K*`.
///
/// On a power face `s₀ = s₁ = 0` the dual cone needs `z₀ = 0` when `z₂ = 0`,
/// and with any `z₀ ≠ 0` the exact optimum is the smooth boundary point with
/// `θ = θ(z)`: `s₀ ∝ e^{−αθ}` and `z₂ = |z₀|(1−α)e^{−αθ}`. Both can be far
/// below rounding, and then the face with that `z₂` is the optimum to double
/// precision. Likewise `z₂` on `s₀ = s₂ = 0`, and exp's `s₀ = s₁ = 0`.
fn face_dual(
    cone: &NonsymCone,
    held: [bool; 3],
    z: &mut [f64],
    floor: f64,
    z0_floor: f64,
) -> HeldDual {
    if z[1] < -floor || z[2] < -floor {
        return HeldDual::Outside;
    }
    z[1] = z[1].max(0.0);
    z[2] = z[2].max(0.0);
    if held == [true; 3] {
        // The certificate's own closure test; a dual on the wrong side of it
        // is no apex.
        let origin = inf_norm(z) <= floor;
        return if origin || cone.in_dual_cone(z, -floor) {
            HeldDual::Holds
        } else {
            HeldDual::Outside
        };
    }
    // Exp's dual has no `z₀ > 0`, and its ray `s₁ = s₂ = 0` needs `z₀ = 0`:
    // there a small `z₀` can only be error.
    let must_vanish = matches!(cone, NonsymCone::Exp(_)) && (z[0] > 0.0 || held[2]);
    if z[0].abs() <= if must_vanish { floor } else { z0_floor } {
        z[0] = 0.0;
        return HeldDual::Holds;
    }
    if must_vanish {
        return HeldDual::Outside;
    }
    let Some((s0, dual)) = left_out(cone, held[1], z) else {
        return HeldDual::Outside;
    };
    let free = if held[1] { 2 } else { 1 };
    // Never exactly zero, which would leave `K*`.
    z[free] = (z[0].abs() * dual).max(f64::MIN_POSITIVE);
    if s0.max(dual) <= FACE_NEGLIGIBLE {
        HeldDual::Holds
    } else {
        HeldDual::NearFace
    }
}

/// A primal-dual point `(x, y, z)`.
type Point = (Vec<f64>, Vec<f64>, Vec<f64>);

/// Polish the IPM solution `(x, y, z)` (un-homogenized) of
/// `min ½xᵀPx + cᵀx s.t. Ax = b, Gx + s = h, s ∈ K` on its active set, `K` a
/// product of orthant, second-order, PSD, exponential and power blocks. Returns
/// the polished `(x, y, z)`, or `None` when the polish does not apply or does
/// not converge to a sign-feasible point (see the module docs). The caller
/// decides whether the proposal is better than what it has.
pub(crate) fn polish_nonsym<F>(
    prob: &QpProblem,
    specs: &[NsBlock],
    x: &[f64],
    y: &[f64],
    z: &[f64],
    make_backend: &mut F,
) -> Option<Point>
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    // (offset, block) of every exp/power, second-order and PSD block, and the
    // orthant rows.
    let mut cones: Vec<(usize, PBlock)> = Vec::new();
    let mut orthant: Vec<usize> = Vec::new();
    let mut off = 0;
    for b in specs {
        match b {
            NsBlock::Orthant(d) => {
                orthant.extend(off..off + d);
                off += d;
            }
            NsBlock::Nonsym(nc) => {
                cones.push((off, PBlock::Nonsym(nc)));
                off += 3;
            }
            NsBlock::SecondOrder(m) => {
                cones.push((off, PBlock::Soc(*m)));
                off += m;
            }
            NsBlock::Psd(n) => {
                cones.push((off, PBlock::Psd(*n)));
                off += n * (n + 1) / 2;
            }
        }
    }
    // A product without an exp/power block is the symmetric driver's.
    if !cones.iter().any(|(_, b)| matches!(b, PBlock::Nonsym(_))) {
        return None;
    }
    debug_assert_eq!(off, prob.m_ineq());

    let s = slack(prob, x);
    // Primal-to-dual scale (module docs). `1` when either side is all zero.
    let omega = {
        let (sn, zn) = (inf_norm(&s), inf_norm(z));
        let w = sn / zn;
        if w.is_finite() && w > 0.0 { w } else { 1.0 }
    };
    let guess = |faces: bool, w: f64| -> (Vec<Guess>, Vec<bool>, f64) {
        let zw: Vec<f64> = z.iter().map(|v| w * v).collect();
        let g = cones
            .iter()
            .map(|&(o, b)| {
                let (sb, zb) = (&s[o..o + b.dim()], &zw[o..o + b.dim()]);
                match b {
                    PBlock::Nonsym(nc) => guess_block(nc, sb, zb, faces),
                    PBlock::Soc(_) => guess_soc(sb, zb, faces),
                    PBlock::Psd(n) => guess_psd(sb, zb, n),
                }
            })
            .collect();
        let orth = orthant.iter().map(|&i| s[i] < zw[i]).collect();
        (g, orth, w)
    };
    // Scaled guesses first; the unscaled ones only if they differ.
    let mut starts: Vec<(Vec<Guess>, Vec<bool>, f64)> = Vec::new();
    for (faces, w) in [(true, omega), (false, omega), (true, 1.0), (false, 1.0)] {
        let st = guess(faces, w);
        if !starts.iter().any(|(g, o, _)| *g == st.0 && *o == st.1) {
            starts.push(st);
        }
    }

    // A point on a face the true optimum is only near: better than nothing if
    // the re-solve off the face fails.
    let mut fallback: Option<Point> = None;
    for (mut guesses, orth_active, w) in starts {
        let mut from: Point = (x.to_vec(), y.to_vec(), z.to_vec());
        for _ in 0..=MAX_CORRECTIONS {
            let sys = System {
                prob,
                cones: &cones,
                orthant: &orthant,
                orth_active: &orth_active,
                guesses: &guesses,
                omega: w,
            };
            let Some((point, near_face)) = sys.solve(&from, make_backend) else {
                break;
            };
            if near_face.is_empty() {
                return Some(point);
            }
            for k in near_face {
                guesses[k] = Guess::Active;
            }
            fallback.get_or_insert_with(|| point.clone());
            from = point;
        }
    }
    fallback
}

/// `h − Gx`.
fn slack(prob: &QpProblem, x: &[f64]) -> Vec<f64> {
    let mut gx = vec![0.0; prob.m_ineq()];
    prob.g_mul(x, &mut gx);
    prob.h.iter().zip(&gx).map(|(h, g)| h - g).collect()
}

/// The unknowns of the polish system.
#[derive(Clone)]
struct Iterate {
    x: Vec<f64>,
    y: Vec<f64>,
    /// Multipliers of the active orthant rows and the held rows.
    zo: Vec<f64>,
    /// `λ` of each active block.
    lam: Vec<f64>,
    /// `s` of each active exp/power block (`None` for a second-order one,
    /// whose `s` is read off `x`).
    sb: Vec<Option<BoundaryPoint>>,
    /// `svec(Y)` of each active PSD block.
    yp: Vec<Vec<f64>>,
}

/// `ψ`'s derivatives at an active block's `s`.
struct Deriv {
    /// The exp/power block's own `s` (unused for a second-order block).
    s: [f64; 3],
    /// `∇ψ`, one entry per row of the block.
    g: Vec<f64>,
    /// `−∇²ψ` (PSD), both triangles.
    nh: Hessian,
}

/// The residuals at an [`Iterate`], and the `(s, ∇ψ, ∇²ψ)` of each active
/// block they were evaluated with (the Jacobian reuses them).
struct Residual {
    /// Stationarity, `Ax − b`, and `−s` on the active/held rows; in the
    /// active blocks' positions `ψ(h_k − G_k x)` for a second-order block,
    /// `svec(F(h_k − G_k x))` for a PSD one and
    /// zero for an exp/power one, whose `ψ(s_k) = 0` holds by construction.
    r: Vec<f64>,
    /// `s_k − (h_k − G_k x)` of each active block (zero for a second-order
    /// block).
    rs: Vec<Vec<f64>>,
    derivs: Vec<Deriv>,
    /// `F` of each active PSD block.
    psd: Vec<PsdEval>,
    norm: f64,
}

/// The polish system for one active-set guess.
struct System<'a> {
    prob: &'a QpProblem,
    /// Row offset and cone of each exp/power, second-order and PSD block.
    cones: &'a [(usize, PBlock<'a>)],
    orthant: &'a [usize],
    /// Whether each row of `orthant` is active.
    orth_active: &'a [bool],
    /// One per entry of `cones`.
    guesses: &'a [Guess],
    /// The primal-to-dual scale the guesses were made with.
    omega: f64,
}

impl System<'_> {
    /// Newton from `from`. Returns the polished point and the held blocks
    /// (indices into `cones`) that turn out to be only near their face, or
    /// `None` when Newton fails or a sign condition breaks.
    fn solve<F>(&self, from: &Point, make_backend: &mut F) -> Option<(Point, Vec<usize>)>
    where
        F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
    {
        let prob = self.prob;
        let n = prob.n;
        let m_eq = prob.m_eq();
        let m_ineq = prob.m_ineq();
        let (x, y, z) = from;
        let s = slack(prob, x);

        // Unknowns: x (n) | y (m_eq) | z_o (active orthant and held rows) |
        // ν = −λ (active exp/power and second-order blocks) | −Y (active PSD
        // blocks).
        let mut rows: Vec<(usize, usize)> = Vec::new(); // (row, col)
        let mut col = n + m_eq;
        for (&i, &active) in self.orthant.iter().zip(self.orth_active) {
            if active {
                rows.push((i, col));
                col += 1;
            }
        }
        let n_orth = rows.len();
        for (&(off, b), g) in self.cones.iter().zip(self.guesses) {
            let held = match g {
                Guess::Held(held) => held.to_vec(),
                Guess::SocApex => vec![true; b.dim()],
                _ => continue,
            };
            for q in (0..held.len()).filter(|&q| held[q]) {
                rows.push((off + q, col));
                col += 1;
            }
        }
        let mut active: Vec<ConeRow> = Vec::new();
        let mut it = Iterate {
            x: x.clone(),
            y: y.clone(),
            zo: rows.iter().map(|&(i, _)| z[i]).collect(),
            lam: Vec::new(),
            sb: Vec::new(),
            yp: Vec::new(),
        };
        for (&(off, b), g) in self.cones.iter().zip(self.guesses) {
            if *g != Guess::Active {
                continue;
            }
            let zb = &z[off..off + b.dim()];
            let (kind, pt, grad) = match b {
                PBlock::Nonsym(nc) => {
                    let zw = [zb[0], zb[1], zb[2]].map(|v| self.omega * v);
                    let (kind, pt) = start_point(nc, &s[off..off + 3], &zw)?;
                    let (_, g, _) = psi(kind, &pt.s(kind));
                    (RowKind::Smooth(kind), Some(pt), g.to_vec())
                }
                PBlock::Soc(m) => {
                    let (_, g, _) = soc_psi(&s[off..off + m])?;
                    (RowKind::Soc(m), None, g)
                }
                // Guessed by its nullity, below.
                PBlock::Psd(_) => return None,
            };
            // λ from the least-squares fit z ≈ λ∇ψ.
            let lam = dot(zb, &grad) / dot(&grad, &grad);
            // NaN-safe: `!(lam > 0.0)` also rejects a NaN λ.
            #[allow(clippy::neg_cmp_op_on_partial_ord)]
            if !(lam > 0.0) {
                return None;
            }
            active.push(ConeRow { off, col, kind });
            it.lam.push(lam);
            it.sb.push(pt);
            col += 1;
        }
        let mut row_of_g: Vec<Vec<(usize, f64)>> = vec![Vec::new(); m_ineq];
        for t in &prob.g {
            row_of_g[t.row].push((t.col, t.val));
        }
        let mut psds: Vec<PsdActive> = Vec::new();
        for (&(off, b), g) in self.cones.iter().zip(self.guesses) {
            let (PBlock::Psd(order), Guess::Nullity(k)) = (b, *g) else {
                continue;
            };
            let of = off..off + b.dim();
            let zw: Vec<f64> = z[of.clone()].iter().map(|v| self.omega * v).collect();
            let p = PsdActive::new((off, order, k, col), &s[of.clone()], &zw, &row_of_g)?;
            it.yp.push(p.multiplier(&z[of]));
            col += p.n_mult();
            psds.push(p);
        }
        let dim = col;

        // --- constant sparsity: P, A, G_o once; per-active-block entries --------
        // The (x,x) block also carries Σ λ_k G_kᵀ(−∇²ψ)G_k, whose pattern is the
        // pairs of columns appearing in rows 1.. of block k (∇²ψ has no row 0).
        let mut entries: BTreeMap<(usize, usize), f64> = BTreeMap::new();
        let mut add = |r: usize, c: usize, v: f64| {
            let (r, c) = if r >= c { (r, c) } else { (c, r) };
            *entries.entry((r, c)).or_insert(0.0) += v;
        };
        for t in &prob.p_lower {
            add(t.row, t.col, t.val);
        }
        for j in 0..n {
            add(j, j, POLISH_REG);
        }
        for t in &prob.a {
            add(n + t.row, t.col, t.val);
        }
        for i in 0..m_eq {
            add(n + i, n + i, -POLISH_REG);
        }
        for &(row, c) in &rows {
            for &(j, v) in &row_of_g[row] {
                add(c, j, v);
            }
            add(c, c, -POLISH_REG);
        }
        // Pattern-only placeholders for the iteration-dependent entries.
        for e in &active {
            let d = e.kind.dim();
            for r in 0..d {
                for &(j, _) in &row_of_g[e.off + r] {
                    add(e.col, j, 0.0);
                }
            }
            add(e.col, e.col, -POLISH_REG);
            for r1 in 1..d {
                for r2 in 1..d {
                    for &(j1, _) in &row_of_g[e.off + r1] {
                        for &(j2, _) in &row_of_g[e.off + r2] {
                            add(j1, j2, 0.0);
                        }
                    }
                }
            }
        }
        for p in &psds {
            for (c, j1) in p.columns().enumerate() {
                for a in 0..p.n_mult() {
                    add(p.col + a, j1, 0.0);
                }
                for j2 in p.columns().take(c + 1) {
                    add(j1, j2, 0.0);
                }
            }
            for a in 0..p.n_mult() {
                add(p.col + a, p.col + a, -POLISH_REG);
            }
        }
        let mut pos_of: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        let mut airn: Vec<Index> = Vec::with_capacity(entries.len());
        let mut ajcn: Vec<Index> = Vec::with_capacity(entries.len());
        let mut base: Vec<f64> = Vec::with_capacity(entries.len());
        for (k, ((r, c), v)) in entries.into_iter().enumerate() {
            pos_of.insert((r, c), k);
            airn.push((r + 1) as Index);
            ajcn.push((c + 1) as Index);
            base.push(v);
        }
        let pos = |r: usize, c: usize| {
            let key = if r >= c { (r, c) } else { (c, r) };
            pos_of[&key]
        };
        // Positions of each active PSD block's Jacobian entries (by column,
        // then multiplier) and curvature entries (packed lower triangle).
        let psd_pos: Vec<(Vec<usize>, Vec<usize>)> = psds
            .iter()
            .map(|p| {
                let (mut jac, mut curv) = (Vec::new(), Vec::new());
                for (c, j1) in p.columns().enumerate() {
                    jac.extend((0..p.n_mult()).map(|a| pos(p.col + a, j1)));
                    curv.extend(p.columns().take(c + 1).map(|j2| pos(j1, j2)));
                }
                (jac, curv)
            })
            .collect();

        // --- Newton -------------------------------------------------------------
        // Scale for the stopping rule: magnitude of the data the residuals are
        // differences of.
        let data_scale = 1.0
            + inf_norm(&prob.c)
                .max(inf_norm(&prob.b))
                .max(inf_norm(&prob.h))
                .max(inf_norm(x));

        let residual = |it: &Iterate| -> Option<Residual> {
            let sk = slack(prob, &it.x);
            let mut r = vec![0.0; dim];
            let mut rd = vec![0.0; n];
            prob.p_mul(&it.x, &mut rd);
            for (rj, cj) in rd.iter_mut().zip(&prob.c) {
                *rj += cj;
            }
            prob.at_mul(&it.y, &mut rd);
            for (&(row, c), zo) in rows.iter().zip(&it.zo) {
                for &(j, v) in &row_of_g[row] {
                    rd[j] += v * zo;
                }
                r[c] = -sk[row];
            }
            let mut derivs = Vec::with_capacity(active.len());
            let mut rs = Vec::with_capacity(active.len());
            for ((e, lam), pt) in active.iter().zip(&it.lam).zip(&it.sb) {
                let d = match (e.kind, pt) {
                    (RowKind::Smooth(kind), Some(pt)) => {
                        let sb = pt.s(kind);
                        if !(sb[1] > 0.0 && sb[2] > 0.0) {
                            return None;
                        }
                        let (_, g, h) = psi(kind, &sb);
                        rs.push((0..3).map(|q| sb[q] - sk[e.off + q]).collect());
                        let nh = vec![(1, 1, -h[0]), (1, 2, -h[1]), (2, 1, -h[1]), (2, 2, -h[2])];
                        Deriv {
                            s: sb,
                            g: g.to_vec(),
                            nh,
                        }
                    }
                    (RowKind::Soc(m), _) => {
                        let (v, g, nh) = soc_psi(&sk[e.off..e.off + m])?;
                        r[e.col] = v;
                        rs.push(vec![0.0; m]);
                        Deriv { s: [0.0; 3], g, nh }
                    }
                    (RowKind::Smooth(_), None) => return None,
                };
                for (q, gq) in d.g.iter().enumerate() {
                    for &(j, v) in &row_of_g[e.off + q] {
                        rd[j] += lam * gq * v;
                    }
                }
                derivs.push(d);
            }
            let mut psd = Vec::with_capacity(psds.len());
            for (p, y) in psds.iter().zip(&it.yp) {
                let ev = p.eval(&sk[p.off..p.off + p.dim()])?;
                for (q, zq) in p.dual(&ev, y).iter().enumerate() {
                    for &(j, v) in &row_of_g[p.off + q] {
                        rd[j] += zq * v;
                    }
                }
                r[p.col..p.col + p.n_mult()].copy_from_slice(&ev.psi);
                psd.push(ev);
            }
            r[..n].copy_from_slice(&rd);
            let mut ax = vec![0.0; m_eq];
            prob.a_mul(&it.x, &mut ax);
            for i in 0..m_eq {
                r[n + i] = ax[i] - prob.b[i];
            }
            let finite = |v: &f64| v.is_finite();
            if !(r.iter().all(finite) && rs.iter().flatten().all(finite)) {
                return None;
            }
            let norm = rs.iter().fold(inf_norm(&r), |m, v| m.max(inf_norm(v)));
            Some(Residual {
                r,
                rs,
                derivs,
                psd,
                norm,
            })
        };

        let mut res = residual(&it)?;
        let mut fact: Option<Factorization> = None;
        let mut vals = base.clone();
        for _ in 0..MAX_NEWTON {
            if res.norm <= NEWTON_RTOL * data_scale {
                break;
            }
            if crate::deadline::expired() {
                return None;
            }
            // Assemble the iteration-dependent entries: −∇ψᵀG_k in row e.col
            // and λ_k·G_kᵀ(−∇²ψ)G_k in the (x,x) block. Eliminating
            // ds = −G_k dx − rs from the linearized boundary ∇ψᵀds = 0 and from
            // dz = ∇ψ dλ + λ∇²ψ ds leaves the terms in rs on the right.
            vals.copy_from_slice(&base);
            let mut step: Vec<f64> = res.r.iter().map(|v| -v).collect();
            for (k, e) in active.iter().enumerate() {
                let d = &res.derivs[k];
                let (lam, rs) = (it.lam[k], &res.rs[k]);
                for (q, gq) in d.g.iter().enumerate() {
                    for &(j, v) in &row_of_g[e.off + q] {
                        vals[pos(e.col, j)] -= gq * v;
                    }
                }
                // `−r` already holds `−ψ(s_k)` for a second-order block (whose
                // `rs` is zero); an exp/power one adds `∇ψᵀrs`.
                step[e.col] += dot(&d.g, rs);
                // λ·G_kᵀ(−∇²ψ)G_k, and its `rs` term on the right.
                for &(r1, r2, h) in &d.nh {
                    let w = lam * h;
                    for &(j1, v1) in &row_of_g[e.off + r1] {
                        step[j1] -= w * rs[r2] * v1;
                        for &(j2, v2) in &row_of_g[e.off + r2] {
                            // Each unordered (j1, j2) pair is visited from
                            // both sides; the lower triangle takes the
                            // j1 ≥ j2 half.
                            if j1 >= j2 {
                                vals[pos(j1, j2)] += w * v1 * v2;
                            }
                        }
                    }
                }
            }
            for (((p, ev), y), (jac, curv)) in psds.iter().zip(&res.psd).zip(&it.yp).zip(&psd_pos) {
                let m = p.n_mult();
                // `vals` is already borrowed by the first closure.
                let mut h = vec![0.0; curv.len()];
                p.jacobian(
                    ev,
                    y,
                    |c, a, v| vals[jac[c * m + a]] -= v,
                    |c1, c2, v| h[c1 * (c1 + 1) / 2 + c2] = v,
                );
                for (&k, v) in curv.iter().zip(&h) {
                    vals[k] += v;
                }
            }
            if vals.iter().chain(&step).any(|v| !v.is_finite()) {
                return None;
            }
            match fact.as_mut() {
                Some(f) => f.refactor(&vals).ok()?,
                None => {
                    fact = Some(
                        Factorization::new(
                            dim as Index,
                            airn.clone(),
                            ajcn.clone(),
                            vals.clone(),
                            make_backend(),
                        )
                        .ok()?,
                    );
                }
            }
            let f = fact.as_mut()?;
            f.solve_one(&mut step).ok()?;
            if step.iter().any(|v| !v.is_finite()) {
                return None;
            }
            // `ds` of each exp/power block (unused for a second-order one).
            let ds: Vec<[f64; 3]> = active
                .iter()
                .zip(&res.rs)
                .map(|(e, rs)| {
                    let mut d = [0.0; 3];
                    if let RowKind::Smooth(_) = e.kind {
                        for (q, dq) in d.iter_mut().enumerate() {
                            *dq = -rs[q];
                            for &(j, v) in &row_of_g[e.off + q] {
                                *dq -= v * step[j];
                            }
                        }
                    }
                    d
                })
                .collect();

            // Backtrack on the residual norm: a full step from an IPM point is
            // expected, a shorter one guards an imperfect guess.
            let mut alpha = 1.0;
            let mut accepted = None;
            for _ in 0..30 {
                let mut t = it.clone();
                for (v, d) in t.x.iter_mut().zip(&step[..n]) {
                    *v += alpha * d;
                }
                for (v, d) in t.y.iter_mut().zip(&step[n..n + m_eq]) {
                    *v += alpha * d;
                }
                for (v, &(_, c)) in t.zo.iter_mut().zip(&rows) {
                    *v += alpha * step[c];
                }
                for (k, e) in active.iter().enumerate() {
                    // The unknown is ν = −λ.
                    t.lam[k] -= alpha * step[e.col];
                    t.sb[k] = it.sb[k].map(|p| p.moved(&res.derivs[k].s, &ds[k], alpha));
                }
                for (p, y) in psds.iter().zip(t.yp.iter_mut()) {
                    for (v, d) in y.iter_mut().zip(&step[p.col..]) {
                        *v -= alpha * d;
                    }
                }
                if let Some(rt) = residual(&t)
                    && rt.norm < res.norm
                {
                    accepted = Some((t, rt));
                    break;
                }
                alpha *= 0.5;
            }
            // No decrease along the Newton direction: at the rounding floor, or
            // the guess was wrong. Either way stop here; the checks below and
            // the caller's certificate decide.
            let Some((t, rt)) = accepted else { break };
            it = t;
            res = rt;
        }

        if res.norm > CONVERGED_RTOL * data_scale {
            return None;
        }

        // --- sign checks and the full dual --------------------------------------
        let zmax = it
            .yp
            .iter()
            .fold(inf_norm(&it.zo).max(inf_norm(&it.lam)).max(1.0), |m, y| {
                m.max(inf_norm(y))
            });
        let floor = SIGN_SLACK * zmax;
        if it.zo[..n_orth].iter().chain(&it.lam).any(|&v| v < -floor) {
            return None;
        }
        let sk = slack(prob, &it.x);
        let out = -SIGN_SLACK * (1.0 + inf_norm(&sk));
        if self
            .orthant
            .iter()
            .zip(self.orth_active)
            .any(|(&i, &a)| !a && sk[i] < out)
        {
            return None;
        }
        let mut zk = vec![0.0; m_ineq];
        for (&(row, _), zo) in rows[..n_orth].iter().zip(&it.zo) {
            zk[row] = zo.max(0.0);
        }
        for (&(row, _), zo) in rows[n_orth..].iter().zip(&it.zo[n_orth..]) {
            zk[row] = *zo;
        }
        for (k, e) in active.iter().enumerate() {
            let l = it.lam[k].max(0.0);
            for (q, gq) in res.derivs[k].g.iter().enumerate() {
                zk[e.off + q] = l * gq;
            }
        }
        for ((p, ev), y) in psds.iter().zip(&res.psd).zip(&it.yp) {
            let y = p.clip(y, floor)?;
            zk[p.off..p.off + p.dim()].copy_from_slice(&p.dual(ev, &y));
        }
        let mut near_face = Vec::new();
        for (k, (&(off, b), g)) in self.cones.iter().zip(self.guesses).enumerate() {
            let nc = match b {
                PBlock::Nonsym(nc) => nc,
                PBlock::Psd(order) => {
                    // Inactive or held at its nullity, `S` must be in the cone.
                    let low = PsdCone::new(order).min_eig(&sk[off..off + b.dim()]);
                    #[allow(clippy::neg_cmp_op_on_partial_ord)]
                    if !(low >= out) {
                        return None;
                    }
                    continue;
                }
                PBlock::Soc(m) => {
                    // Inactive: inside the cone. At the apex: `z ∈ K* = K`.
                    // `!(· >= ·)` also rejects a NaN margin.
                    #[allow(clippy::neg_cmp_op_on_partial_ord)]
                    let bad = match g {
                        Guess::Inactive => !(soc_margin(&sk[off..off + m]) >= out),
                        Guess::SocApex => !(soc_margin(&zk[off..off + m]) >= -floor),
                        _ => false,
                    };
                    if bad {
                        return None;
                    }
                    continue;
                }
            };
            // An inactive block must be inside its cone, a held one on the
            // face it was put on (its free rows are checked by the same test).
            // `!(· >= ·)` also rejects a NaN margin.
            #[allow(clippy::neg_cmp_op_on_partial_ord)]
            if *g == Guess::Inactive && !(primal_margin(nc, &sk[off..off + 3]) >= out) {
                return None;
            }
            if let Guess::Held(held) = g {
                let mut sb = [sk[off], sk[off + 1], sk[off + 2]];
                for q in (0..3).filter(|&q| held[q]) {
                    sb[q] = 0.0;
                }
                #[allow(clippy::neg_cmp_op_on_partial_ord)]
                if !(primal_margin(nc, &sb) >= out) {
                    return None;
                }
                match face_dual(nc, *held, &mut zk[off..off + 3], floor, Z0_ROUNDING * zmax) {
                    HeldDual::Holds => {}
                    HeldDual::NearFace => near_face.push(k),
                    HeldDual::Outside => return None,
                }
            }
        }
        Some(((it.x, it.y, zk), near_face))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qp::Triplet;
    use pounce_feral::FeralSolverInterface;

    fn backend() -> Box<dyn SparseSymLinearSolverInterface> {
        Box::new(FeralSolverInterface::new())
    }

    /// `min t s.t. t ≥ exp(x), x = 0`: one exp block `(x, 1, t)`, optimum
    /// `t = 1` with dual `z = λ∇ψ(0, 1, 1) = (−1, −1, 1)`.
    fn epigraph() -> QpProblem {
        QpProblem {
            n: 2,
            p_lower: vec![],
            c: vec![0.0, 1.0],
            a: vec![Triplet::new(0, 0, 1.0)],
            b: vec![0.0],
            g: vec![Triplet::new(0, 0, -1.0), Triplet::new(2, 1, -1.0)],
            h: vec![0.0, 1.0, 0.0],
            lb: vec![],
            ub: vec![],
        }
    }

    #[test]
    fn converges_from_a_perturbed_point() {
        let prob = epigraph();
        let x = [1e-5, 1.0 + 3e-5];
        let z = [-1.0 + 2e-5, -1.0, 1.0 - 1e-5];
        let (px, _py, pz) =
            polish_nonsym(&prob, &[NsBlock::exp()], &x, &[0.9], &z, &mut backend).expect("polish");
        assert!(px[0].abs() < 1e-15 && (px[1] - 1.0).abs() < 1e-15, "{px:?}");
        for (q, want) in [-1.0, -1.0, 1.0].iter().enumerate() {
            assert!((pz[q] - want).abs() < 1e-14, "z = {pz:?}");
        }
    }

    /// Claim the binding block is slack: Newton then drops the only
    /// constraint holding `t` up, and the result is not a KKT point, so
    /// nothing is proposed.
    #[test]
    fn a_wrong_active_set_guess_proposes_nothing() {
        let prob = epigraph();
        let x = [0.0, 2.0];
        let z = [-1e-3, -1e-3, 1e-3];
        let e = NonsymCone::Exp(crate::cones::ExponentialCone);
        let cones = [(0, PBlock::Nonsym(&e))];
        let sys = System {
            prob: &prob,
            cones: &cones,
            orthant: &[],
            orth_active: &[],
            guesses: &[Guess::Inactive],
            omega: 1.0,
        };
        let from = (x.to_vec(), vec![0.0], z.to_vec());
        assert!(sys.solve(&from, &mut backend).is_none());
    }

    /// The guess compares `s` with `ω·z`, not `z`: a dual a thousand times
    /// smaller than the slack (a cost scaled by `1e-3`) still reads as active
    /// when nothing else in the model is larger, and the polish finds the
    /// optimum `t = 1`. Unscaled, `ψ = log 2 > ‖z‖` read the block as slack.
    #[test]
    fn the_guess_is_scale_free() {
        let mut prob = epigraph();
        prob.c[1] = 1e-3;
        let (px, _, pz) = polish_nonsym(
            &prob,
            &[NsBlock::exp()],
            &[0.0, 2.0],
            &[0.0],
            &[-1e-3, -1e-3, 1e-3],
            &mut backend,
        )
        .expect("polish");
        assert!(px[0].abs() < 1e-15 && (px[1] - 1.0).abs() < 1e-15, "{px:?}");
        for (q, want) in [-1e-3, -1e-3, 1e-3].iter().enumerate() {
            assert!((pz[q] - want).abs() < 1e-17, "z = {pz:?}");
        }
    }

    /// Second-order blocks are polished beside an exp block: one active,
    /// one inactive and one at its apex, with the exp block inactive.
    ///
    /// `min t s.t. x = 0`, `(x, 1, t) ∈ K_exp` (`t ≥ 1`),
    /// `(1.5, x, t − 3) ∈ SOC₃` (`t ≥ 1.5`, binding), `(4, x, 0) ∈ SOC₃`
    /// (slack) and `(x, x, x) ∈ SOC₃` (at its apex at `x = 0`). The optimum is
    /// `t = 1.5`, the binding block's slack `(1.5, 0, −1.5)` and its dual
    /// `λ(1, 0, 1)` with `λ = 1`, the cost on `t`.
    #[test]
    fn second_order_blocks_are_polished() {
        let mut prob = epigraph();
        prob.g.extend([
            // SOC (1.5, x, t − 3): s = h − Gx with h = (1.5, 0, −3).
            Triplet::new(4, 0, -1.0),
            Triplet::new(5, 1, -1.0),
            // SOC (4, x, 0).
            Triplet::new(7, 0, -1.0),
            // SOC (x, x, x).
            Triplet::new(9, 0, -1.0),
            Triplet::new(10, 0, -1.0),
            Triplet::new(11, 0, -1.0),
        ]);
        prob.h
            .extend_from_slice(&[1.5, 0.0, -3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let specs = [
            NsBlock::exp(),
            NsBlock::SecondOrder(3),
            NsBlock::SecondOrder(3),
            NsBlock::SecondOrder(3),
        ];
        // An IPM-like point: residual error ~1e-6, the apex block's dual a
        // point of SOC₃.
        let x = [1e-9, 1.5 + 3e-6];
        let mut z = vec![1e-7, 1e-7, 1e-7, 1.0 - 1e-6, 1e-6, 1.0 + 2e-6];
        z.extend_from_slice(&[1e-7, 0.0, 0.0, 1e-3, 0.0, 0.0]);
        let (px, _py, pz) =
            polish_nonsym(&prob, &specs, &x, &[0.0], &z, &mut backend).expect("polish");
        assert!(px[0].abs() < 1e-15 && (px[1] - 1.5).abs() < 1e-15, "{px:?}");
        for (q, want) in [1.0, 0.0, 1.0].iter().enumerate() {
            assert!((pz[3 + q] - want).abs() < 1e-14, "z = {pz:?}");
        }
        // And a model with no exp/power block at all is not this polish's
        // business.
        let lp = QpProblem {
            g: vec![Triplet::new(0, 0, -1.0)],
            h: vec![0.0],
            ..prob.clone()
        };
        assert!(
            polish_nonsym(
                &lp,
                &[NsBlock::Orthant(1)],
                &x,
                &[0.0],
                &[1.0],
                &mut backend
            )
            .is_none()
        );
    }

    fn power(alpha: f64) -> NonsymCone {
        NonsymCone::Power(crate::cones::PowerCone { alpha })
    }

    /// A held face is judged on its polished multipliers: on it, near it, or
    /// not on it at all. Each verdict on each kind of face.
    #[test]
    fn face_dual_verdicts() {
        let s1_face = [true, true, false];
        let s2_face = [true, false, true];
        let judge = |cone: &NonsymCone, held, mut z: [f64; 3]| {
            let v = face_dual(cone, held, &mut z, 1e-12, 1e-15);
            (v, z)
        };
        for (held, z, free) in [
            (s1_face, [1e-3, 1.0, 0.0], 2),
            (s2_face, [-1e-3, 0.0, 1.0], 1),
        ] {
            let c = power(0.4);
            let (v, out) = judge(&c, held, z);
            assert!(matches!(v, HeldDual::NearFace));
            assert!(out[free] > 0.0, "completed dual {out:?}");
            // Completed onto the boundary of K*, so inside it up to rounding.
            assert!(c.in_dual_cone(&out, -1e-12), "{out:?}");
            let exact = z.map(|v| if v.abs() < 0.5 { 0.0 } else { v });
            assert!(matches!(judge(&c, held, exact).0, HeldDual::Holds));
            assert!(matches!(
                judge(&c, held, z.map(|v| -v)).0,
                HeldDual::Outside
            ));
        }
        let e = NonsymCone::Exp(crate::cones::ExponentialCone);
        let row1 = [false, true, false];
        assert!(matches!(
            judge(&e, row1, [0.0, 1.0, 0.0]).0,
            HeldDual::Holds
        ));
        assert!(matches!(
            judge(&e, s1_face, [-1.0, 60.0, 0.0]).0,
            HeldDual::Holds
        ));
        assert!(matches!(
            judge(&e, s1_face, [-1.0, 5.0, 0.0]).0,
            HeldDual::NearFace
        ));
        assert!(matches!(
            judge(&e, s1_face, [1.0, 5.0, 0.0]).0,
            HeldDual::Outside
        ));
        // The apex: K* holds (−1, 3, 3) and not (−1, −3, 3).
        assert!(matches!(
            judge(&e, [true; 3], [-1.0, 3.0, 3.0]).0,
            HeldDual::Holds
        ));
        assert!(matches!(
            judge(&e, [true; 3], [-1.0, -3.0, 3.0]).0,
            HeldDual::Outside
        ));
    }

    /// `(rho, θ)` names the larger coordinate; a step across `s₁ = s₂` has to
    /// swap which one that is and stay a first-order move.
    #[test]
    fn boundary_point_moves_across_the_diagonal() {
        let kind = Boundary::Pow {
            alpha: 0.4,
            sigma: 1.0,
        };
        for (theta, d) in [(1e-4, [0.0, 1e-3, 0.0]), (-1e-4, [0.0, 0.0, 1e-3])] {
            let p = BoundaryPoint { rho: 2.0, theta };
            let s = p.s(kind);
            let m = p.moved(&s, &d, 1.0);
            assert!(m.theta * theta < 0.0, "θ {theta} -> {}", m.theta);
            let t = m.s(kind);
            for q in 1..3 {
                assert!((t[q] - s[q] - d[q]).abs() < 1e-6, "{s:?} + {d:?} -> {t:?}");
            }
        }
    }
}
