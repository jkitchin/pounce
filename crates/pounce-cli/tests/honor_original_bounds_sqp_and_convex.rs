//! `honor_original_bounds=yes` on the active-set SQP arm and the convex arms.
//!
//! These arms solve the model as declared unless `bound_relax_factor` is set
//! by name, and then they return a point outside the declared box as the
//! interior-point arm does. The option was read on the interior-point arm
//! only, so asking for both gave `x = 1.000001` for `x <= 1`.
//!
//! Four engines return the point through three code paths: the SQP driver
//! (`finalize_via_sqp`), the QP driver (`run_convex_qp`, for the
//! interior-point and the active-set engine) and the conic driver
//! (`run_convex_socp`). Every one has its own fixture, and each test asserts
//! which engine answered.

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use pounce_cli::solve_report::SolveReport;

struct Run {
    stdout: String,
    report: SolveReport,
    /// The numeric lines of the `.sol` file.
    sol: Vec<f64>,
}

impl Run {
    /// The summary's `Variable bound violation`, unscaled column.
    fn row(&self) -> f64 {
        self.stdout
            .lines()
            .find(|l| l.starts_with("Variable bound violation:"))
            .and_then(|l| l.split_whitespace().last())
            .and_then(|v| v.parse().ok())
            .expect("bound violation row")
    }

    /// Whether the summary carries the declared-model warning line.
    fn warned(&self) -> bool {
        self.stdout.contains("Violation of the model as declared")
    }
}

fn solve(fixture: &str, opts: &[&str]) -> Run {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "pounce_honor_arms_{}_{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    let (sol, json) = (dir.join("a.sol"), dir.join("a.json"));
    let out = Command::new(env!("CARGO_BIN_EXE_pounce"))
        .arg(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures")
                .join(fixture),
        )
        .arg(&sol)
        .arg("--json-output")
        .arg(&json)
        .args(opts)
        .output()
        .expect("run pounce");
    let report = serde_json::from_str(&std::fs::read_to_string(&json).expect("report"))
        .expect("deserialize SolveReport");
    let sol = std::fs::read_to_string(&sol)
        .expect("read .sol")
        .lines()
        .filter_map(|l| l.trim().parse().ok())
        .collect();
    let _ = std::fs::remove_dir_all(&dir);
    Run {
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        report,
        sol,
    }
}

const RELAX: &str = "bound_relax_factor=1e-6";
const HONOR: &str = "honor_original_bounds=yes";

/// One solve per engine, on a model whose optimum has a variable on a bound.
/// `(engine, fixture, option that selects it, optimum, variables on a bound)`
#[allow(clippy::type_complexity)]
const ACTIVE_BOUND: [(&str, &str, &str, f64, &[(usize, f64)]); 4] = [
    // min -sin(x) - x^3, exp(x) <= 3, x in [0, 1]
    (
        "sqp-active-set",
        "issue_1493_bound_pinned.nl",
        "algorithm=active-set-sqp",
        -1.841_470_984_807_896_5,
        &[(0, 1.0)],
    ),
    // min (x - 3)^2 + (y + 2)^2, x <= 1, y >= -1
    (
        "cvx-qp",
        "bound_active_qp.nl",
        "solver_selection=qp-ipm",
        5.0,
        &[(0, 1.0), (1, -1.0)],
    ),
    (
        "qp-active-set",
        "bound_active_qp.nl",
        "solver_selection=qp-active-set",
        5.0,
        &[(0, 1.0), (1, -1.0)],
    ),
    // min 3x + 4y, x^2 + y^2 <= 1e20, x and y in [-10, 10]
    (
        "cvx-qcqp",
        "qcqp_ball_rhs_1e20.nl",
        "solver_selection=socp",
        -70.0,
        &[(0, -10.0), (1, -10.0)],
    ),
];

#[test]
fn a_widened_solve_reports_the_point_on_the_declared_bounds() {
    for (engine, fixture, select, optimum, on_bound) in ACTIVE_BOUND {
        let plain = solve(fixture, &[select, RELAX]);
        assert_eq!(plain.report.solution.engine, engine);
        assert!(plain.row() > 1e-7, "{engine}: x must end past its bound");
        assert!(plain.warned(), "{engine}");

        let honored = solve(fixture, &[select, RELAX, HONOR]);
        assert_eq!(honored.report.solution.engine, engine);
        for &(j, bound) in on_bound {
            assert_ne!(plain.report.solution.x[j], bound, "{engine}: x[{j}]");
            assert_eq!(honored.report.solution.x[j], bound, "{engine}: x[{j}]");
            assert!(
                honored.sol.contains(&bound),
                "{engine}: the .sol carries the same x[{j}]"
            );
        }
        // The objective and the declared-model numbers are that point's.
        let obj = honored.report.solution.objective;
        assert!(
            (obj - optimum).abs() <= 1e-12 * optimum.abs(),
            "{engine}: objective {obj} at the projected point"
        );
        let stats = &honored.report.statistics;
        assert_eq!(honored.row(), 0.0, "{engine}");
        assert_eq!(stats.final_declared_box_viol, 0.0, "{engine}");
        assert_eq!(stats.final_declared_constr_viol, 0.0, "{engine}");
        assert!(!honored.warned(), "{engine}: nothing left to warn about");

        // It is the reported point that moves, not the solve.
        assert_eq!(
            plain.report.statistics.iteration_count, stats.iteration_count,
            "{engine}"
        );
        assert_eq!(
            plain.report.statistics.num_constr_evals, stats.num_constr_evals,
            "{engine}"
        );
        assert_eq!(
            plain.report.solution.lambda, honored.report.solution.lambda,
            "{engine}"
        );
    }
}

/// `x + y = 2` holds at the solver's point, and clamping one variable breaks
/// it by as much as the bound was missed by. A zero on the bounds must not
/// read as a zero on the model.
#[test]
fn a_row_the_projection_breaks_is_reported() {
    for (engine, select) in [
        ("sqp-active-set", "algorithm=active-set-sqp"),
        ("qp-active-set", "solver_selection=qp-active-set"),
    ] {
        let plain = solve("nonconvex_qp.nl", &[select, RELAX]);
        let honored = solve("nonconvex_qp.nl", &[select, RELAX, HONOR]);
        assert_eq!(honored.report.solution.engine, engine);
        assert_eq!(honored.row(), 0.0, "{engine}");
        let row = honored.report.statistics.final_declared_constr_viol;
        assert!(
            row > 0.5 * plain.row() && row < 2.0 * plain.row(),
            "{engine}: the equality row misses by {row:e}, the bound missed by {:e}",
            plain.row()
        );
        assert!(honored.warned(), "{engine}");
    }
}

/// With no widening there is none to warn about, and the number is there on
/// the SQP arm too, which left it out of every report.
#[test]
fn an_unwidened_solve_measures_the_model_without_the_warning() {
    for (engine, fixture, select, ..) in ACTIVE_BOUND {
        for opts in [&[select][..], &[select, HONOR][..]] {
            let r = solve(fixture, opts);
            assert_eq!(r.report.solution.engine, engine);
            let viol = r.report.statistics.final_declared_constr_viol;
            assert!((0.0..1e-7).contains(&viol), "{engine}: {viol:e}");
            assert!(!r.warned(), "{engine}: {opts:?}");
        }
    }
}

/// An empty box has no point to project onto, and the `x` of an infeasible
/// verdict is not a solution. The violation that proves it stays visible.
#[test]
fn an_infeasible_verdict_keeps_its_point() {
    for select in ["solver_selection=qp-ipm", "solver_selection=qp-active-set"] {
        let plain = solve("crossed_bound_qp.nl", &[select]);
        let honored = solve("crossed_bound_qp.nl", &[select, HONOR]);
        assert_eq!(honored.report.solution.solve_result_num, 200, "{select}");
        assert_eq!(plain.report.solution.x, honored.report.solution.x);
        assert!(honored.row() > 0.5, "{select}: {:e}", honored.row());
    }
}

/// A convex answer the LP fallback set aside and then chose over the NLP one
/// (gh #1183) is reported by a second pass through the QP driver, and is
/// compared as it would be reported.
#[test]
fn the_fallback_compares_and_reports_the_projected_point() {
    // The options `issue_1183_fallback_keeps_the_better_answer.rs` documents.
    let base = [
        "tol=5e-13",
        "relative_gap_tol=0",
        "mu_min=1e-11",
        "qp_reg=1",
    ];
    let run = |extra: &[&str]| solve("lp_etamacro.nl", &[&base[..], extra].concat());

    let honored = run(&["bound_relax_factor=1e-12", HONOR]);
    let fb = honored.report.convex_fallback.as_ref().expect("fallback");
    assert_eq!(fb.winner, "cvx-qp", "{fb:?}");
    assert_eq!(honored.report.solution.engine, "cvx-qp");
    assert_eq!(honored.row(), 0.0);
    let plain = run(&["bound_relax_factor=1e-12"]);
    assert!(plain.row() > 0.0, "precondition: x ends past a bound");

    // At a wider box the projection moves the point by more than the solve's
    // own error, so the error it is ranked by is another one.
    let error = |extra: &[&str]| {
        let r = run(extra);
        r.report
            .convex_fallback
            .as_ref()
            .expect("fallback")
            .convex_kkt_error
    };
    let plain = error(&["bound_relax_factor=1e-9"]);
    let honored = error(&["bound_relax_factor=1e-9", HONOR]);
    assert!(
        (honored - plain).abs() > 0.01 * plain,
        "ranked at the solver's point: {plain:e} and {honored:e}"
    );
}
