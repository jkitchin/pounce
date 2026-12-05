//! gh#1295: the exact-Hessian active-set SQP walked off a circle equality
//! from a feasible start when an inactive bilinear inequality was present.
//!
//! The model family is `min Σ exp(aᵢxᵢ) − bᵀx` on `‖x‖² = R²` with
//! `x₀x₁ ≥ −1`, started feasible at `xᵢ = R/√n`. The objective is convex and
//! the inequality is inactive at the optimum, so all the indefiniteness of
//! `∇²L` comes from the circle's multiplier. On 60 random instances
//! (`n = 2..4`) `main` solved 20 under the default SQP and 19 under
//! `l1-elastic`. With these fixes it solves all 60 under the default, 59 at
//! the interior point's `f*` and one at another KKT point, and 57 under
//! `l1-elastic`. The interior point solves all 60.
//!
//! Three defects, one fixture each, since each fixture reaches a different
//! branch (the CLAUDE.md branch rule):
//!
//! | fixture | branch | `main` |
//! |---|---|---|
//! | `issue1295_circle_inactive_bilinear` (the issue's model) | step QP `Optimal` with `pᵀHp < 0` → convexified step | `Search_Direction_Becomes_Too_Small`, `f = 2.7507` |
//! | `issue1295_negdef_null_space_4v` | step QP certifies `Unbounded` past the drift cap → convexified rescue | `Maximum_Iterations_Exceeded` (the QP's 200-pivot budget) |
//! | `issue1295_proximal_overflow_4v` | proximal re-solve overflows → `NumericalError`, not `Optimal` → convexified rescue | `Maximum_Iterations_Exceeded` |
//!
//! 1. **Negative curvature along the step.** At iteration 3 of the issue's
//!    model `∇²L` is indefinite on the circle's tangent. Without the
//!    inequality the step QP is unbounded and is convexified. With it, the
//!    linearized `x₀x₁ ≥ −1` stops the ray at `‖p‖ = 5.9` with `λ = 163`,
//!    and the QP reports that point `Optimal`. Its length is set by a row
//!    that is far off, not by the model. The SQP now re-solves on
//!    `H + δI` when `pᵀHp < 0` (`sqp_alg.rs`, beside gh#1173's uphill rule).
//! 2. **Drift cap hid an unbounded model** (`pounce-qp`). `drift_step_cap`
//!    turned the model's infinite step cap into `feas_tol / drift` whenever
//!    the direction had round-off residual on its active rows. The F2(b)
//!    recession-ray certificate keys on an infinite `α`, so it never fired,
//!    and the loop took steps of up to 2.7e8 to `MaxIter` at `‖x‖ ≈ 1e11`.
//! 3. **An overflowed direction read as stationary** (`pounce-qp`). With
//!    `certify_recession_ray = false`, the SQP's proximal re-solve takes
//!    δ-shifted steps. On a negative-definite null space they grow
//!    geometrically until they overflow. `fold(0.0, f64::max)` ignores `NaN`,
//!    so `‖p‖∞` read 0 and the QP returned `Optimal` at `x = ∞`. The SQP
//!    then took that step. The loops now return `NumericalError`. Either way
//!    the SQP now tries the convexified QP before the bare descent ray.

use std::path::PathBuf;
use std::process::Command;

fn solve(name: &str, opts: &[&str]) -> serde_json::Value {
    let mut fx = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    fx.push("tests");
    fx.push("fixtures");
    fx.push(format!("{name}.nl"));
    let tag = opts.join("_").replace(['=', '-'], "_");
    let json = std::env::temp_dir().join(format!("pounce_1295_{name}_{tag}.json"));
    let out = Command::new(PathBuf::from(env!("CARGO_BIN_EXE_pounce")))
        .arg(&fx)
        .arg("--no-sol")
        .args(opts)
        .args(["--no-options-file", "--json-output"])
        .arg(&json)
        .output()
        .expect("run pounce");
    let text = std::fs::read_to_string(&json).unwrap_or_else(|e| {
        panic!(
            "no JSON report ({e}); stdout:\n{}",
            String::from_utf8_lossy(&out.stdout)
        )
    });
    serde_json::from_str(&text).expect("parse JSON report")
}

/// Solve under the active-set SQP with `extra` options and require the
/// interior point's optimum `f_star`.
fn assert_sqp_solves(name: &str, extra: &[&str], f_star: f64) {
    let mut opts = vec!["algorithm=active-set-sqp"];
    opts.extend_from_slice(extra);
    let r = solve(name, &opts);
    let status = r["solution"]["status"].as_str().unwrap_or("<none>");
    let f = r["solution"]["objective"].as_f64().unwrap_or(f64::NAN);
    let iters = &r["statistics"]["iteration_count"];
    assert_eq!(
        status, "SolveSucceeded",
        "{name} {extra:?}: {status} after {iters} iterations at f = {f}"
    );
    assert_eq!(r["solution"]["engine"], "sqp-active-set", "{name}: engine");
    assert!(
        (f - f_star).abs() <= 1e-8 * f_star.abs(),
        "{name} {extra:?}: f = {f}, expected {f_star}"
    );
}

// The issue's oracles agree on f* = 1.682101: scipy SLSQP multistart on the
// circle alone (the inequality is inactive), the interior point, and the
// damped-BFGS SQP.
const CIRCLE_F_STAR: f64 = 1.682_100_733_077_687;

#[test]
fn negative_curvature_step_is_convexified_under_the_filter() {
    assert_sqp_solves("issue1295_circle_inactive_bilinear", &[], CIRCLE_F_STAR);
}

#[test]
fn negative_curvature_step_is_convexified_under_l1_elastic() {
    assert_sqp_solves(
        "issue1295_circle_inactive_bilinear",
        &["sqp_globalization=l1-elastic"],
        CIRCLE_F_STAR,
    );
}

#[test]
fn an_unbounded_step_qp_past_the_drift_cap_is_certified_and_rescued() {
    // f* from the interior point on the same file.
    assert_sqp_solves("issue1295_negdef_null_space_4v", &[], 2.537_407_735_115_19);
}

#[test]
fn an_overflowed_proximal_step_is_not_taken() {
    // f* from the interior point on the same file.
    assert_sqp_solves("issue1295_proximal_overflow_4v", &[], 2.909_030_257_160_88);
}

#[test]
fn the_interior_point_agrees_on_every_fixture() {
    for (name, f_star) in [
        ("issue1295_circle_inactive_bilinear", CIRCLE_F_STAR),
        ("issue1295_negdef_null_space_4v", 2.537_407_735_115_19),
        ("issue1295_proximal_overflow_4v", 2.909_030_257_160_88),
    ] {
        let r = solve(name, &["solver_selection=nlp"]);
        assert_eq!(r["solution"]["status"], "SolveSucceeded", "{name}");
        let f = r["solution"]["objective"].as_f64().unwrap();
        assert!((f - f_star).abs() <= 1e-8 * f_star, "{name}: f = {f}");
    }
}
