//! `pounce verify --require-optimal` must check that the claimed constraint
//! duals are ones the point can carry.
//!
//! It gated on stationarity alone, and a `.sol` can make any feasible point
//! stationary by choosing its duals. `λ = 1` on the inactive row of
//! `min −x, x ≤ 1` certified `x = 0.5`, and a dual of the wrong sign on an
//! active row certified a maximizer. It also turned correct answers away: when
//! the active bounds can absorb the gradient under either dual sign, it took
//! `+1`, and compared the claimed bound multipliers with the wrong gradient.
//!
//! One test per branch of `misplaced_row_multiplier` in `verify.rs`, then the
//! sign of a bound multiplier, the choice of the dual sign, and `NaN`.

use std::path::{Path, PathBuf};
use std::process::Command;

/// `min c·x` over one variable, with one row `a·x` under the `.nl` bound line
/// `row` and the variable under `bound`.
fn nl(c: f64, a: f64, row: &str, bound: &str) -> String {
    format!(
        "g3 1 1 0\n 1 1 1 0 0\n 0 0\n 0 0\n 0 0 0\n 0 0 0 1\n 0 0 0 0 0\n 1 1\n 0 0\n \
         0 0 0 0 0\nC0\nn0\nO0 0\nn0\nr\n{row}\nb\n{bound}\nk0\nJ0 1\n0 {a:e}\nG0 1\n0 {c:e}\n"
    )
}

/// A `.sol` claiming `x` and the constraint dual `lam`, with optional
/// `ipopt_zL_out` / `ipopt_zU_out` entries.
fn sol(x: f64, lam: &str, z: Option<(f64, f64)>) -> String {
    let mut s = format!("claim\n\nOptions\n3\n1\n1\n0\n1\n1\n1\n1\n{lam}\n{x:e}\nobjno 0 0\n");
    if let Some((zl, zu)) = z {
        s += &format!("suffix 4 1 13 0 0\nipopt_zL_out\n0 {zl:e}\n");
        s += &format!("suffix 4 1 13 0 0\nipopt_zU_out\n0 {zu:e}\n");
    }
    s
}

/// Runs `verify --require-optimal`; returns the verdict and the receipt's
/// `optimality` block.
fn verify_files(nl: &Path, sol: &Path, extra: &[&str]) -> (bool, serde_json::Value) {
    let json = sol.with_extension("json");
    let out = Command::new(env!("CARGO_BIN_EXE_pounce"))
        .arg("verify")
        .args([nl, sol])
        .args(["--require-optimal", "--json-output"])
        .arg(&json)
        .args(extra)
        .output()
        .expect("run pounce verify");
    let code = out.status.code();
    assert!(
        matches!(code, Some(0 | 20)),
        "verify exited {code:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let r: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&json).unwrap()).unwrap();
    (code == Some(0), r["optimality"].clone())
}

fn scratch(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("pounce_row_mult_{}_{tag}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn verify(tag: &str, nl: &str, sol: &str, extra: &[&str]) -> (bool, serde_json::Value) {
    let dir = scratch(tag);
    let (n, s) = (dir.join("m.nl"), dir.join("m.sol"));
    std::fs::write(&n, nl).unwrap();
    std::fs::write(&s, sol).unwrap();
    let r = verify_files(&n, &s, extra);
    let _ = std::fs::remove_dir_all(&dir);
    r
}

fn misplaced(r: &serde_json::Value) -> f64 {
    r["misplaced_row_multiplier"].as_f64().expect("reported")
}

const FREE: &str = "3";

/// `min −x, x ≤ 1`: at `x = 0.5` the row is inactive and carries no dual,
/// though `λ = 1` balances the gradient. The size reported is the gradient it
/// balances, whatever the row is scaled by.
#[test]
fn a_dual_on_an_inactive_row_is_rejected_at_any_row_scale() {
    for a in [1.0, 1e-4, 1e6] {
        let model = nl(-1.0, a, &format!("1 {a:e}"), FREE);
        for lam in [1.0 / a, -1.0 / a] {
            let (ok, r) = verify("inactive", &model, &sol(0.5, &lam.to_string(), None), &[]);
            assert!(!ok, "a = {a:e}, λ = {lam:e}: {r}");
            assert!((misplaced(&r) - 1.0).abs() < 1e-12, "a = {a:e}: {r}");
            assert_eq!(
                r["stationarity_residual"].as_f64().unwrap().abs(),
                0.0,
                "{r}"
            );
            assert_eq!(r["worst_misplaced_row_multiplier"]["side"], "upper", "{r}");
            assert_eq!(r["optimal"], false, "{r}");
        }
        // The optimum itself passes, under either sign convention.
        for lam in [1.0 / a, -1.0 / a] {
            let (ok, r) = verify("active", &model, &sol(1.0, &lam.to_string(), None), &[]);
            assert!(ok && misplaced(&r) == 0.0, "a = {a:e}, λ = {lam:e}: {r}");
        }
    }
}

/// `min x, 0 ≤ x ≤ 1` with the range on the row. `x = 1` is the maximizer: the
/// row is active, but its upper side cannot carry the dual that balances the
/// gradient. `x = 0` is the optimum.
#[test]
fn a_dual_of_the_wrong_sign_on_an_active_row_is_rejected() {
    let model = nl(1.0, 1.0, "0 0 1", FREE);
    for lam in ["1", "-1"] {
        let (ok, r) = verify("maximizer", &model, &sol(1.0, lam, None), &[]);
        assert!(!ok && misplaced(&r) == 1.0, "λ = {lam}: {r}");
        assert_eq!(r["worst_misplaced_row_multiplier"]["side"], "lower", "{r}");
        let (ok, r) = verify("minimizer", &model, &sol(0.0, lam, None), &[]);
        assert!(ok && misplaced(&r) == 0.0, "λ = {lam}: {r}");
    }
    // A side the model does not declare carries nothing either.
    let one_sided = nl(1.0, 1.0, "1 1", FREE);
    let (ok, r) = verify("undeclared", &one_sided, &sol(1.0, "1", None), &[]);
    assert!(!ok, "{r}");
    assert!(
        r["worst_misplaced_row_multiplier"]["bound"].is_null(),
        "{r}"
    );
}

/// An equality carries a dual of either sign.
#[test]
fn an_equality_carries_either_sign() {
    for c in [1.0, -1.0] {
        for lam in ["1", "-1"] {
            let model = nl(c, 1.0, "4 2", FREE);
            let (ok, r) = verify("equality", &model, &sol(2.0, lam, None), &[]);
            assert!(ok && misplaced(&r) == 0.0, "c = {c}, λ = {lam}: {r}");
        }
    }
}

/// An interior-point answer stands off its active row by `μ/λ`. That passes up
/// to `--compl-tol`, as it does for a bound.
#[test]
fn an_interior_point_stand_off_is_accepted_up_to_compl_tol() {
    let model = nl(-1.0, 1.0, "1 1", FREE);
    let claim = sol(1.0 - 1e-5, "-1", None);
    let (ok, r) = verify("standoff", &model, &claim, &[]);
    assert!(ok && misplaced(&r) == 0.0, "{r}");
    let (ok, r) = verify("standoff_tight", &model, &claim, &["--compl-tol", "1e-6"]);
    assert!(!ok && misplaced(&r) == 1.0, "{r}");
}

/// A row bound of `1e20` is past the "no bound" threshold, but the conic
/// engine solves `xᵀx ≤ 1e20` as written. Its answer sits on that number and
/// keeps passing.
#[test]
fn a_row_on_a_bound_past_the_threshold_keeps_its_dual() {
    let dir = scratch("1e20");
    let nl =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qcqp_ball_rhs_1e20_active.nl");
    let sol = dir.join("m.sol");
    let out = Command::new(env!("CARGO_BIN_EXE_pounce"))
        .args([&nl, &sol])
        .output()
        .unwrap();
    assert!(out.status.success());
    let (ok, r) = verify_files(&nl, &sol, &[]);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(ok, "{r}");
}

/// A bound multiplier has a sign too: `ipopt_zL_out ≥ 0 ≥ ipopt_zU_out` when
/// minimizing. `z_L = −1` at `x = 0` balances `min −x` on `[0, 1]`, whose
/// optimum is `x = 1`.
#[test]
fn a_bound_multiplier_of_the_wrong_sign_is_rejected() {
    let model = nl(-1.0, 1.0, "3", "0 0 1");
    let (ok, r) = verify("zl_sign", &model, &sol(0.0, "0", Some((-1.0, 0.0))), &[]);
    assert!(!ok, "{r}");
    assert_eq!(r["misplaced_bound_multiplier"], 1.0, "{r}");
    let (ok, r) = verify("zu_sign", &model, &sol(1.0, "0", Some((0.0, -1.0))), &[]);
    assert!(ok, "{r}");
    // On a fixed variable the two sides are one point.
    let fixed = nl(-1.0, 1.0, "3", "4 1");
    let (ok, r) = verify("fixed", &fixed, &sol(1.0, "0", Some((-1.0, 0.0))), &[]);
    assert!(ok, "{r}");
}

/// `min x + 2y, x = y, 0 ≤ x, y ≤ 5`. At the origin the lower bounds absorb
/// `∇f ± Jᵀλ` for both signs, so the projected residual does not say which
/// sign the `.sol` uses. Only the right one agrees with its `z_L`.
#[test]
fn the_dual_sign_is_chosen_with_the_bound_multipliers_in_view() {
    let dir = scratch("ambiguous");
    let (nl, sol) = (dir.join("m.nl"), dir.join("m.sol"));
    std::fs::write(
        &nl,
        "g3 1 1 0\n 2 1 1 0 1\n 0 0\n 0 0\n 0 0 0\n 0 0 0 1\n 0 0 0 0 0\n 2 2\n 0 0\n \
         0 0 0 0 0\nC0\nn0\nO0 0\nn0\nr\n4 0\nb\n0 0 5\n0 0 5\nk1\n1\nJ0 2\n0 1\n1 -1\n\
         G0 2\n0 1\n1 2\n",
    )
    .unwrap();
    for (dual, want) in [(1.0, 1), (-1.0, -1)] {
        // ∇f + λ(1, −1) with λ = 1 is (2, 1).
        std::fs::write(
            &sol,
            format!(
                "claim\n\nOptions\n3\n1\n1\n0\n1\n1\n2\n2\n{dual}\n0\n0\nobjno 0 0\n\
                 suffix 4 2 13 0 0\nipopt_zL_out\n0 2\n1 1\n"
            ),
        )
        .unwrap();
        let (ok, r) = verify_files(&nl, &sol, &[]);
        assert!(ok, "dual {dual}: {r}");
        assert_eq!(r["dual_sign"], want, "{r}");
    }
    // And pounce's own answer.
    let out = Command::new(env!("CARGO_BIN_EXE_pounce"))
        .args([&nl, &sol])
        .output()
        .unwrap();
    assert!(out.status.success());
    let (ok, r) = verify_files(&nl, &sol, &[]);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(ok, "{r}");
}

/// `f64::max` drops a `NaN`, so a `NaN` dual read as a residual of zero.
#[test]
fn a_nan_dual_is_rejected() {
    for row in ["1 1", "4 0.5"] {
        let (ok, r) = verify(
            "nan",
            &nl(-1.0, 1.0, row, FREE),
            &sol(0.5, "nan", None),
            &[],
        );
        assert!(!ok, "{row}: {r}");
        assert_eq!(r["optimal"], false, "{row}: {r}");
    }
}
