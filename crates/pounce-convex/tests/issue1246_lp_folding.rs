//! LP folding in the convex presolve (gh#1246, finding 3).
//!
//! One fixture per branch the fold can take: it folds an LP and the lifted
//! point is a KKT point of the original; it lifts a Farkas ray; it leaves a
//! QP with the same symmetry alone; and it does not run on the route that
//! keeps the model as written. The debug-build check in `Track::adopt`
//! also runs on every fold here: the layer's undo record must rebuild its
//! input exactly.

use pounce_convex::pipeline::solve_presolved_with_ray;
use pounce_convex::presolve::{ImpliedBounds, PresolveOutcome, presolve, presolve_until_with};
use pounce_convex::{
    QpOptions, QpProblem, QpSolution, QpStatus, Triplet, certificate_or_resolve, solve_qp_ipm,
};
use pounce_feral::FeralSolverInterface;
use pounce_linsol::SparseSymLinearSolverInterface;

fn backend() -> Box<dyn SparseSymLinearSolverInterface> {
    Box::new(FeralSolverInterface::new())
}

/// A transportation LP with `k` identical suppliers (supply `s` each) and
/// `k` identical customers (demand `d` each). Arc `(i, j)` costs 1 when
/// `i + j` is even and 2 when it is odd, so the arcs fall into two classes
/// that every row sees in equal numbers: the model folds to two columns and
/// two rows. With `quadratic`, each arc also carries `x²/2`.
fn transport(k: usize, s: f64, d: f64, quadratic: bool) -> QpProblem {
    let n = k * k;
    let mut g = Vec::new();
    for i in 0..k {
        for j in 0..k {
            g.push(Triplet::new(i, i * k + j, 1.0)); // supply i
            g.push(Triplet::new(k + j, i * k + j, -1.0)); // demand j
        }
    }
    QpProblem {
        n,
        p_lower: if quadratic {
            (0..n).map(|j| Triplet::new(j, j, 1.0)).collect()
        } else {
            vec![]
        },
        c: (0..n)
            .map(|a| {
                if (a / k + a % k).is_multiple_of(2) {
                    1.0
                } else {
                    2.0
                }
            })
            .collect(),
        a: vec![],
        b: vec![],
        g,
        h: [vec![s; k], vec![-d; k]].concat(),
        lb: vec![0.0; n],
        ub: vec![f64::INFINITY; n],
    }
}

fn reduced(p: &QpProblem, implied: ImpliedBounds) -> pounce_convex::presolve::Presolve {
    match presolve_until_with(p, None, implied) {
        PresolveOutcome::Reduced(ps) => ps,
        _ => panic!("expected a reduction"),
    }
}

/// The lifted point of the folded LP is a KKT point of the original, at the
/// unreduced solve's objective.
#[test]
fn a_symmetric_lp_folds_and_its_lift_is_optimal() {
    let p = transport(6, 3.0, 2.0, false);
    let ps = match presolve(&p) {
        PresolveOutcome::Reduced(ps) => ps,
        _ => panic!("expected a reduction"),
    };
    let st = ps.stats();
    assert!(st.folded_cols > 0 && st.folded_rows > 0, "{st:?}");
    assert_eq!((ps.reduced.n, ps.reduced.m_ineq()), (2, 2), "{st:?}");
    let o = QpOptions::default();
    let red = solve_qp_ipm(&ps.reduced, &o, backend);
    let sol: QpSolution = ps.postsolve(&red);
    assert_eq!(sol.status, QpStatus::Optimal);
    // The lift adds no primal error of its own: each original row's
    // residual is its folded row's. The dual and complementarity measures are
    // normalized by the objective's and rows' scales, which folding changes
    // (the cost is `|P|·c`), so those are held to `tol` instead.
    let r = sol.kkt_residuals_above_floor(&p);
    let f = red.kkt_residuals_above_floor(&ps.reduced);
    assert!(
        r.primal_infeasibility <= f.primal_infeasibility * (1.0 + 1e-6) + 1e-15,
        "{r:?} vs folded {f:?}"
    );
    assert!(
        r.bound_violation <= f.bound_violation,
        "{r:?} vs folded {f:?}"
    );
    for v in [
        r.primal_infeasibility,
        r.bound_violation,
        r.dual_infeasibility,
        r.complementarity,
    ] {
        assert!(v <= o.tol, "{r:?}");
    }
    let plain = solve_qp_ipm(&p, &o, backend);
    assert!((sol.obj - plain.obj).abs() <= 1e-7 * plain.obj.abs().max(1.0));
    assert!((sol.obj - 12.0).abs() < 1e-6, "obj {}", sol.obj);
    // Every member of a class carries the class's value.
    for a in 0..p.n {
        let rep = (a / 6 + a % 6) % 2;
        assert_eq!(sol.x[a], sol.x[rep], "column {a}");
    }
}

/// An infeasible model the fold makes the solver see as two rows: the ray
/// of the folded LP lifts, by the same shares as the duals, to a Farkas
/// certificate of the original.
#[test]
fn the_folded_farkas_ray_lifts_to_a_certificate() {
    // Supply 6·1 against demand 6·2.
    let p = transport(6, 1.0, 2.0, false);
    let o = QpOptions::default();
    let (sol, report, lift) =
        solve_presolved_with_ray(&p, &o, |q, qo| solve_qp_ipm(q, qo, backend));
    let st = report.stats.expect("presolve reduced the model");
    assert!(st.folded_cols > 0, "{st:?}");
    assert_eq!(sol.status, QpStatus::PrimalInfeasible);
    let (y, z) = lift.expect("a reduced primal-infeasible solve has a lifted ray");
    let c = certificate_or_resolve(&p, &[], &sol, Some((&y, &z)), || {
        panic!("the lifted ray should have checked")
    })
    .certificate
    .expect("certificate");
    assert!(c.verified());
}

/// With `x²/2` on every arc the same symmetry is there, but the folded
/// objective would not be the original's: a QP is not folded.
#[test]
fn a_qp_is_not_folded() {
    let ps = reduced(&transport(6, 3.0, 2.0, true), ImpliedBounds::Drop);
    let st = ps.stats();
    assert_eq!((st.folded_cols, st.folded_rows), (0, 0), "{st:?}");
}

/// The route that keeps the model as written (`bound_relax_factor`, the
/// active-set engine) does not fold: a class average is not a vertex.
#[test]
fn the_keep_route_does_not_fold() {
    let ps = reduced(&transport(6, 3.0, 2.0, false), ImpliedBounds::Keep);
    let st = ps.stats();
    assert_eq!((st.folded_cols, st.folded_rows), (0, 0), "{st:?}");
}
