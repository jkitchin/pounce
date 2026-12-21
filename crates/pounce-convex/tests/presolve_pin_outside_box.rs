//! Presolve reported infeasible LPs as optimal. The equality planner accepts a
//! pinned value that misses the variable's box by rounding and moves it onto
//! the bound; it measured "by rounding" against the *other* bound as well, and
//! an absent one counted as `1e19`. A variable with a one-sided box could then
//! be moved by up to `1e11`, and the row that contradicted it was consumed.
//!
//! * [`two_rows`]: the pin comes from two aggregated rows, on the first pass.
//! * [`discarded_trigger`]: presolve's first pass found the contradiction, and
//!   the confirming pass lost it this way and overruled it.
//! * [`upper`]: [`two_rows`] mirrored, so the pin passes an upper bound.
//!
//! Each has a feasible neighbour that must still presolve and solve.
//!
//! [`a_reversed_box_is_infeasible_wherever_its_column_goes`] covers a second
//! loss: a box declared with `lb > ub`, whose column presolve removed before
//! the engine's own check could see it.

use pounce_convex::presolve::{PresolveOutcome, presolve, presolve_conic, solve_with_presolve};
use pounce_convex::{
    ActiveSetSession, ConeSpec, QpOptions, QpProblem, QpStatus, Triplet, solve_qp_ipm,
};
use pounce_feral::FeralSolverInterface;
use pounce_linsol::SparseSymLinearSolverInterface;

const INF: f64 = f64::INFINITY;

fn backend() -> Box<dyn SparseSymLinearSolverInterface> {
    Box::new(FeralSolverInterface::new())
}

fn triplets(rows: &[[f64; 3]]) -> Vec<Triplet> {
    let mut out = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        for (j, &v) in row.iter().enumerate() {
            if v != 0.0 {
                out.push(Triplet::new(i, j, v));
            }
        }
    }
    out
}

fn lp(c: f64, a: &[[f64; 3]], b: &[f64], g: &[[f64; 3]], h: &[f64], lb: [f64; 3]) -> QpProblem {
    QpProblem {
        n: 3,
        p_lower: vec![],
        c: vec![c; 3],
        a: triplets(a),
        b: b.to_vec(),
        g: triplets(g),
        h: h.to_vec(),
        lb: lb.to_vec(),
        ub: vec![INF; 3],
    }
}

/// `3x − 3z = 1`, `−x + 2z = b`, so `z = b + 1/3`, with `z ≥ 0`.
fn two_rows(b: f64) -> QpProblem {
    lp(
        1.0,
        &[[3.0, 0.0, -3.0], [-1.0, 0.0, 2.0]],
        &[1.0, b],
        &[[0.0, -3.0, 0.0], [2.0, -2.0, 1.0]],
        &[0.0, -3.0],
        [-INF, 0.0, 0.0],
    )
}

/// `3y + 3v = 4`, `3y ≤ 0`, `x + v ≤ h`, `x, y ≥ 0`: `y = 0` and `v = 4/3`.
fn discarded_trigger(h: f64) -> QpProblem {
    lp(
        1.0,
        &[[0.0, -3.0, -3.0]],
        &[-4.0],
        &[[0.0, 3.0, 0.0], [1.0, 0.0, 1.0]],
        &[0.0, h],
        [0.0, 0.0, -INF],
    )
}

/// `prob` under `x → −x`.
fn upper(prob: &QpProblem) -> QpProblem {
    let mut p = prob.clone();
    for t in p.a.iter_mut().chain(p.g.iter_mut()) {
        t.val = -t.val;
    }
    for c in &mut p.c {
        *c = -*c;
    }
    p.lb = prob.ub.iter().map(|u| -u).collect();
    p.ub = prob.lb.iter().map(|l| -l).collect();
    p
}

/// `(name, statuses)` from the bare engine and from each presolved route.
fn statuses(prob: &QpProblem) -> [(&'static str, QpSolutionView); 3] {
    let o = QpOptions::default();
    let view = |s: pounce_convex::QpSolution| QpSolutionView {
        status: s.status,
        obj: s.x.iter().zip(&prob.c).map(|(x, c)| x * c).sum(),
    };
    [
        ("bare ipm", view(solve_qp_ipm(prob, &o, backend))),
        (
            "presolved ipm",
            view(solve_with_presolve(prob, |p| solve_qp_ipm(p, &o, backend))),
        ),
        (
            "active set",
            view(ActiveSetSession::new(backend).solve(prob)),
        ),
    ]
}

struct QpSolutionView {
    status: QpStatus,
    obj: f64,
}

#[test]
fn a_pin_outside_the_box_is_infeasible_on_every_route() {
    for (name, prob) in [
        ("two_rows", two_rows(-5.0)),
        ("discarded_trigger", discarded_trigger(-2.0)),
        ("upper two_rows", upper(&two_rows(-5.0))),
        ("upper discarded_trigger", upper(&discarded_trigger(-2.0))),
    ] {
        for (route, got) in statuses(&prob) {
            assert_eq!(got.status, QpStatus::PrimalInfeasible, "{name}, {route}");
        }
    }
}

/// `x₀ ∈ [−1, −3]` as an unused column, a column of one equality row, and a
/// column of one inequality row.
#[test]
fn a_reversed_box_is_infeasible_wherever_its_column_goes() {
    let row = [1.0, 1.0, 1.0];
    let cases = [
        ("unused", vec![[0.0, 1.0, 1.0]], vec![]),
        ("equality", vec![row], vec![]),
        ("inequality", vec![], vec![row]),
    ];
    for (name, a, g) in cases {
        let mut prob = lp(
            1.0,
            &a,
            &vec![4.0; a.len()],
            &g,
            &vec![4.0; g.len()],
            [-1.0, 0.0, 0.0],
        );
        prob.ub[0] = -3.0;
        for (route, got) in statuses(&prob) {
            assert_eq!(got.status, QpStatus::PrimalInfeasible, "{name}, {route}");
        }
        let cones = [ConeSpec::Nonneg(g.len())];
        assert!(
            matches!(
                presolve_conic(&prob, &cones),
                PresolveOutcome::Infeasible(_)
            ),
            "{name}, conic"
        );
        // Crossed by less than the engines' tolerance: a fixed column.
        prob.ub[0] = -1.0 - 1e-12;
        for (route, got) in statuses(&prob) {
            assert_eq!(got.status, QpStatus::Optimal, "{name}, {route}, hairline");
        }
    }
}

/// The confirming pass now agrees with the trigger instead of overruling it.
#[test]
fn the_first_pass_verdict_is_no_longer_overruled() {
    for prob in [discarded_trigger(-2.0), upper(&discarded_trigger(-2.0))] {
        assert!(matches!(presolve(&prob), PresolveOutcome::Infeasible(_)));
    }
}

#[test]
fn feasible_neighbours_still_reduce_and_solve() {
    for (name, prob, obj) in [
        // z = 1/3, x = 2/3, y ≥ (2x + z + 3)/2 = 7/3.
        ("two_rows", two_rows(0.0), 10.0 / 3.0),
        // v = 4/3, x = y = 0.
        ("discarded_trigger", discarded_trigger(2.0), 4.0 / 3.0),
    ] {
        for (side, prob) in [("lower", prob.clone()), ("upper", upper(&prob))] {
            match presolve(&prob) {
                PresolveOutcome::Reduced(ps) => {
                    assert!(ps.reduced.n < prob.n, "{name}, {side}: must still reduce")
                }
                _ => panic!("{name}, {side}: must reduce"),
            }
            for (route, got) in statuses(&prob) {
                assert_eq!(got.status, QpStatus::Optimal, "{name}, {side}, {route}");
                assert!(
                    (got.obj - obj).abs() < 1e-6,
                    "{name}, {side}, {route}: {}",
                    got.obj
                );
            }
        }
    }
}
