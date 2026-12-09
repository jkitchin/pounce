//! Barrier-parameter update strategies — port of
//! `Algorithm/IpMuUpdate.hpp`, `IpMonotoneMuUpdate.{hpp,cpp}`,
//! `IpAdaptiveMuUpdate.{hpp,cpp}`, and the four oracle files
//! (`IpMuOracle.hpp`, `IpLoqoMuOracle.cpp`, `IpProbingMuOracle.cpp`,
//! `IpQualityFunctionMuOracle.cpp`).
//!
//! Phase 7 ships [`monotone::MonotoneMuUpdate`] (Fiacco-McCormick).
//! Phase 10 adds the adaptive path and all four oracles.

pub mod adaptive;
pub mod monotone;
pub mod oracle;
#[cfg(test)]
pub(crate) mod test_fixture;
pub mod r#trait;

pub use r#trait::MuUpdate;

use pounce_common::types::Number;

/// `compl_inf_tol` expressed in the **internally scaled** space that μ lives
/// in (pounce#257). Shared by both μ strategies; see
/// [`monotone::MonotoneMuUpdate::scaled_compl_inf_tol`] for the full story.
///
/// `compl_inf_tol` is enforced on the **unscaled** complementarity, which is
/// the scaled complementarity divided by the objective scaling factor — so in
/// scaled units the tolerance is `compl_inf_tol · |df|`. The factor is signed
/// (`obj_scaling_factor = -1` poses a maximization), so take its magnitude,
/// and fall back to the unconverted tolerance when it is absent or degenerate.
pub(crate) fn scaled_compl_inf_tol(compl_inf_tol: Number, obj_scaling_factor: Number) -> Number {
    let df = obj_scaling_factor.abs();
    if df.is_finite() && df > 0.0 {
        compl_inf_tol * df
    } else {
        compl_inf_tol
    }
}

/// `mu_min` capped so it can never block the termination certificate
/// (pounce#266). Shared by both μ strategies; see
/// [`monotone::MonotoneMuUpdate::certificate_safe_mu_min`] for the full story.
///
/// `mu_min` is an absolute constant in μ's scaled space. Left raw, once
/// `compl_inf_tol·|df|/(barrier_tol_factor+1) < mu_min` the unscaled
/// complementarity is pinned at `mu_min/|df| > compl_inf_tol` and the strict
/// certificate becomes unreachable. The cap keeps `mu_min` inert exactly when
/// it would cost the certificate, with the same headroom the monotone dynamic
/// floor reserves. A floor that is too low only costs iterations; one that is
/// too high costs the certificate.
pub(crate) fn certificate_safe_mu_min(
    mu_min: Number,
    compl_inf_tol: Number,
    barrier_tol_factor: Number,
    obj_scaling_factor: Number,
) -> Number {
    mu_min.min(scaled_compl_inf_tol(compl_inf_tol, obj_scaling_factor) / (barrier_tol_factor + 1.0))
}

/// `mu_min` capped against the convergence `tol` (gh#1336) — the `tol` half
/// of the certificate safety that [`certificate_safe_mu_min`] provides for
/// `compl_inf_tol`.
///
/// The strict termination test bounds the (scaled) complementarity by `tol`,
/// and on the central path every product sits at about μ. A floor at
/// `mu_min = 1e-11` therefore pins the overall NLP error at `≈ 1e-11`, and the
/// certificate is unreachable once `tol ≤ 1e-11`: the solve exits
/// `Search_Direction_Becomes_Too_Small` (adaptive) or
/// `Solved_To_Acceptable_Level` (monotone) on an iterate at the optimum.
/// Upstream's monotone floor has no `mu_min` term at all — it stops at
/// `min(tol, compl_inf_tol)/(barrier_tol_factor+1)` — and its option
/// documentation gives `mu_min`'s effective value as
/// `min(1e-11, min(tol, compl_inf_tol)/(barrier_tol_factor+1))`.
///
/// Applied once, by the builder (`AlgorithmBuilder::outer_mu_min`), to the
/// **outer** μ update only, and only when `mu_min` is left at its default:
/// an explicit `mu_min` is honoured, as upstream honours one. `tol` is not
/// folded into [`certificate_safe_mu_min`] because the restoration sub-IPM
/// builds its own update with `mu_min = 100 · outer_mu_min` (read raw from the
/// builder) and runs at the outer `tol`; capping there would pull that
/// safeguard from `1e-9` to `9.09e-10` at default options. Here the cap only
/// binds when `tol < mu_min·(barrier_tol_factor+1)` — `1.1e-10` at defaults —
/// so every solve at a looser `tol` is untouched.
pub(crate) fn tol_safe_mu_min(mu_min: Number, tol: Number, barrier_tol_factor: Number) -> Number {
    if tol.is_finite() && tol > 0.0 {
        mu_min.min(tol / (barrier_tol_factor + 1.0))
    } else {
        mu_min
    }
}

#[cfg(test)]
mod tests {
    use super::tol_safe_mu_min;

    /// gh#1336: inert at every `tol` above `mu_min·(barrier_tol_factor+1)`
    /// (so default-`tol` solves keep `mu_min = 1e-11` exactly), and binding
    /// below it, where it lands on upstream's `tol/(barrier_tol_factor+1)`.
    #[test]
    fn tol_safe_mu_min_binds_only_below_the_cliff() {
        for tol in [1e-4, 1e-6, 1e-8, 2e-10] {
            assert_eq!(tol_safe_mu_min(1e-11, tol, 10.0), 1e-11, "tol={tol}");
        }
        for tol in [1e-10, 1e-11, 1e-12, 1e-14] {
            let capped = tol_safe_mu_min(1e-11, tol, 10.0);
            assert_eq!(capped, tol / 11.0, "tol={tol}");
            assert!(capped < tol, "tol={tol}: floor must sit under tol");
        }
        // Degenerate `tol` leaves `mu_min` alone rather than zeroing it.
        assert_eq!(tol_safe_mu_min(1e-11, 0.0, 10.0), 1e-11);
        assert_eq!(tol_safe_mu_min(1e-11, f64::NAN, 10.0), 1e-11);
    }
}
