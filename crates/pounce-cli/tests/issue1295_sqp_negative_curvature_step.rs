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
//! Three defects. The CLI fixtures reach the two SQP branches; the
//! `pounce-qp` half is pinned in that crate
//! (`tests/issue1295_unbounded_past_drift_cap.rs`), with a fixture for each
//! of its branches.
//!
//! | fixture | branch | `main` |
//! |---|---|---|
//! | `issue1295_circle_inactive_bilinear` (the issue's model) | step QP `Optimal` with `pᵀHp < 0`, model refuted at `x + p` → trust-region step | `Search_Direction_Becomes_Too_Small`, `f = 2.7507` |
//! | `issue1295_trust_region_fallback_3v` | the same, and no radius the trust region tries is borne out → convexified step | `Search_Direction_Becomes_Too_Small`, `f = 4.0798` |
//! | `issue1295_negdef_null_space_4v` | step QP certifies `Unbounded` (needs the drift-cap fix) → convexified step | `Maximum_Iterations_Exceeded` (the QP's 200-pivot budget) |
//! | `issue1295_unbounded_twice_4v` | the same rescue at two iterates | `Maximum_Iterations_Exceeded` |
//! | `issue1295_spinning_step_qp_4v` | step QP spends its budget with no working-set change → convexified step | `Search_Direction_Becomes_Too_Small` |
//!
//! 1. **Negative curvature along the step.** At iteration 3 of the issue's
//!    model `∇²L` is indefinite on the circle's tangent. Without the
//!    inequality the step QP is unbounded and is convexified. With it, the
//!    linearized `x₀x₁ ≥ −1` stops the ray at `‖p‖ = 5.9` with `λ = 163`,
//!    and the QP reports that point `Optimal`. When `pᵀHp < 0` *and* the ℓ1
//!    merit at `x + p` falls short of 10% of the model's predicted decrease
//!    (it rises there: ratio −87), the SQP re-solves the same QP inside a
//!    box `‖p‖∞ ≤ Δ`, from `Δ = ‖p‖∞/2`, shrinking by 4× until the merit
//!    bears the step out (at most six QPs). The box keeps the model's
//!    direction. If no radius works, the SQP re-solves on `H + δI` instead.
//!    Convexifying alone also solved the family, but on `issue981_cstr_dup_row`
//!    it took 92 iterations to the trust region's 22 (`main`: 14), because
//!    `δ` is set by the most negative eigenvalue and shortens every step.
//!    The trust region applies only with rows: on bound-only models
//!    gh#1173's convexified step is kept. A blocked negative-curvature step
//!    the NLP bears out is kept: `manyineq_concave_qp` reaches its vertex in
//!    one iteration that way.
//! 2. **Drift cap hid an unbounded model** (`pounce-qp`). `drift_step_cap`
//!    turned the model's infinite step cap into `feas_tol / drift`, so the
//!    F2(b) recession-ray certificate never fired, and the loop took steps of
//!    up to 2.7e8 to `MaxIter` at `‖x‖ ≈ 1e11`.
//! 3. **An overflowed direction read as stationary** (`pounce-qp`). The
//!    proximal re-solve's δ-shifted steps on a negative-definite null space
//!    grow until they overflow, and `fold(0.0, f64::max)` read the `NaN`
//!    direction as `‖p‖ = 0`: `Optimal` at `x = ∞`. The loops now return
//!    `NumericalError`. With rows and an exact Hessian the SQP now goes to the
//!    convexified QP before the proximal re-solve, which has nothing to
//!    converge to there, so these fixtures no longer reach it.
//!
//! The fourth row is gh#416's spin under another shape, unchanged in
//! `pounce-qp`: on an indefinite working set, §4.5's shifted directions keep
//! positive curvature along themselves, so the model cap stays finite and the
//! loop walks geometrically toward a model that is unbounded without
//! certifying it. The SQP now takes the convexified step when an exact-Hessian
//! step QP ends `MaxIter`/`NumericalError` without a working-set change.

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

/// Solve `name` and return its JSON report. The report goes to a path unique
/// to this process and call, removed first, so a run that dies before
/// writing one cannot read an earlier run's report, and concurrent runs do
/// not share files.
fn solve(name: &str, opts: &[&str]) -> serde_json::Value {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let mut fx = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    fx.push("tests");
    fx.push("fixtures");
    fx.push(format!("{name}.nl"));
    let json = std::env::temp_dir().join(format!(
        "pounce_1295_{name}_{}_{}.json",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_file(&json);
    let out = Command::new(PathBuf::from(env!("CARGO_BIN_EXE_pounce")))
        .arg(&fx)
        .arg("--no-sol")
        .args(opts)
        .args(["--no-options-file", "--json-output"])
        .arg(&json)
        .output()
        .expect("run pounce");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.code().is_some(),
        "{name} {opts:?}: pounce was killed ({}); stdout:\n{stdout}",
        out.status
    );
    let text = std::fs::read_to_string(&json)
        .unwrap_or_else(|e| panic!("{name} {opts:?}: no JSON report ({e}); stdout:\n{stdout}"));
    let _ = std::fs::remove_file(&json);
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
fn a_refuted_negative_curvature_step_is_trust_regioned_under_the_filter() {
    assert_sqp_solves("issue1295_circle_inactive_bilinear", &[], CIRCLE_F_STAR);
}

#[test]
fn a_refuted_negative_curvature_step_is_trust_regioned_under_l1_elastic() {
    assert_sqp_solves(
        "issue1295_circle_inactive_bilinear",
        &["sqp_globalization=l1-elastic"],
        CIRCLE_F_STAR,
    );
}

#[test]
fn the_convexified_step_backs_up_a_trust_region_that_finds_no_radius() {
    // f* from the interior point on the same file.
    assert_sqp_solves(
        "issue1295_trust_region_fallback_3v",
        &[],
        2.331_957_914_374_53,
    );
}

/// The trust region's cost case. The duplicated CSTR row of gh#981 has
/// refuted negative-curvature steps at most iterates. `main` solves it in
/// 14 iterations. Convexifying every such step took 92, the trust region 22.
#[test]
fn a_duplicated_row_cstr_keeps_its_iteration_count() {
    for glob in ["filter", "l1-elastic"] {
        let g = format!("sqp_globalization={glob}");
        let r = solve("issue981_cstr_dup_row", &["algorithm=active-set-sqp", &g]);
        assert_eq!(r["solution"]["status"], "SolveSucceeded", "{glob}");
        let f = r["solution"]["objective"].as_f64().unwrap();
        assert!((f - 5.352_367_86).abs() < 1e-6, "{glob}: f = {f}");
        let iters = r["statistics"]["iteration_count"].as_u64().unwrap();
        assert!(
            iters <= 30,
            "{glob}: {iters} iterations (main 14, trust region 22, convexified 92)"
        );
    }
}

#[test]
fn an_unbounded_step_qp_past_the_drift_cap_is_certified_and_rescued() {
    // f* from the interior point on the same file.
    assert_sqp_solves("issue1295_negdef_null_space_4v", &[], 2.537_407_735_115_19);
}

#[test]
fn the_rescue_holds_at_a_second_unbounded_iterate() {
    // f* from the interior point on the same file.
    assert_sqp_solves("issue1295_unbounded_twice_4v", &[], 2.909_030_257_160_88);
}

#[test]
fn a_step_qp_that_spins_is_replaced_by_the_convexified_one() {
    // f* from the interior point on the same file.
    assert_sqp_solves("issue1295_spinning_step_qp_4v", &[], 3.442_850_493_059_42);
}

#[test]
fn the_interior_point_agrees_on_every_fixture() {
    for (name, f_star) in [
        ("issue1295_circle_inactive_bilinear", CIRCLE_F_STAR),
        ("issue1295_negdef_null_space_4v", 2.537_407_735_115_19),
        ("issue1295_unbounded_twice_4v", 2.909_030_257_160_88),
        ("issue1295_spinning_step_qp_4v", 3.442_850_493_059_42),
        ("issue1295_trust_region_fallback_3v", 2.331_957_914_374_53),
    ] {
        let r = solve(name, &["solver_selection=nlp"]);
        assert_eq!(r["solution"]["status"], "SolveSucceeded", "{name}");
        let f = r["solution"]["objective"].as_f64().unwrap();
        assert!((f - f_star).abs() <= 1e-8 * f_star, "{name}: f = {f}");
    }
}
