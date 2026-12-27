//! An objective that is tiny in the caller's units: `x` used to be wrong, by up
//! to its own size, under an `Optimal` status or at the iteration limit.
//!
//! Each model has a closed form, and is solved with `x` in units `sx` and the
//! objective in units `sf`. The rule under test branches on the size of the
//! objective, on whether `x` has a size (rows, box, curvature, nothing), and on
//! whether the answer in natural units can be taken; a test for each.

use pounce_convex::ipm::{
    QpWarmStart, solve_qp_ipm, solve_qp_ipm_warm, solve_socp_ipm, solve_socp_ipm_warm,
};
use pounce_convex::qp::{QpProblem, QpSolution, QpStatus, Triplet};
use pounce_convex::{ConeSpec, QpFactorization, QpOptions};
use pounce_feral::FeralSolverInterface;
use pounce_linsol::SparseSymLinearSolverInterface;

fn backend() -> Box<dyn SparseSymLinearSolverInterface> {
    Box::new(FeralSolverInterface::new())
}

fn tri(row: usize, col: usize, val: f64) -> Triplet {
    Triplet::new(row, col, val)
}

const X_UNITS: [f64; 5] = [1e-6, 1e-3, 1.0, 1e3, 1e6];
const OBJ_UNITS: [f64; 7] = [1e-15, 1e-12, 1e-9, 1e-6, 1e-4, 1e-3, 1e-2];

/// `prob` for `x` in units `sx` and the objective in units `sf`. Every bound of
/// these models is finite.
fn in_units(prob: &QpProblem, sx: f64, sf: f64) -> QpProblem {
    let times = |ts: &[Triplet], f: f64| ts.iter().map(|t| tri(t.row, t.col, t.val * f)).collect();
    let bounds = |v: &[f64]| v.iter().map(|b| b * sx).collect();
    QpProblem {
        n: prob.n,
        p_lower: times(&prob.p_lower, sf / sx / sx),
        c: prob.c.iter().map(|v| v * sf / sx).collect(),
        a: times(&prob.a, 1.0 / sx),
        b: prob.b.clone(),
        g: times(&prob.g, 1.0 / sx),
        h: prob.h.clone(),
        lb: bounds(&prob.lb),
        ub: bounds(&prob.ub),
    }
}

/// `min (x₀−2)² + (x₁−1)²` for `x₀ + x₁ ≤ 1`: `x = (1, 0)`, `z = 2`, `f = −3`.
fn row_qp() -> (QpProblem, [f64; 2]) {
    let prob = QpProblem {
        n: 2,
        p_lower: vec![tri(0, 0, 2.0), tri(1, 1, 2.0)],
        c: vec![-4.0, -2.0],
        a: vec![],
        b: vec![],
        g: vec![tri(0, 0, 1.0), tri(0, 1, 1.0)],
        h: vec![1.0],
        lb: vec![],
        ub: vec![],
    };
    (prob, [1.0, 0.0])
}

fn check(name: &str, sol: &QpSolution, want: &[f64], sx: f64, tol: f64) {
    assert_eq!(sol.status, QpStatus::Optimal, "{name}");
    let err = sol
        .x
        .iter()
        .zip(want)
        .map(|(a, b)| (a / sx - b).abs())
        .fold(0.0, f64::max);
    assert!(err < tol, "{name}: x is off by {err:e} of its size");
    assert!(sol.iters < 40, "{name}: {} iterations", sol.iters);
}

/// A size from the rows, with multipliers and objective in the caller's units.
#[test]
fn a_row_gives_x_its_size() {
    let (prob, want) = row_qp();
    for sx in X_UNITS {
        for sf in OBJ_UNITS {
            let sol = solve_qp_ipm(&in_units(&prob, sx, sf), &QpOptions::default(), backend);
            let name = format!("sx={sx:e} sf={sf:e}");
            check(&name, &sol, &want, sx, 1e-3);
            assert!(
                (sol.z[0] / sf - 2.0).abs() < 1e-3,
                "{name}: z = {:e}",
                sol.z[0]
            );
            assert!(
                (sol.obj / sf + 3.0).abs() < 1e-3,
                "{name}: f = {:e}",
                sol.obj
            );
        }
    }
}

/// A size from the box: `min −x₀ + x₁` on `[0, 3]²`, with bound multipliers.
#[test]
fn a_box_gives_x_its_size() {
    let prob = QpProblem {
        n: 2,
        p_lower: vec![],
        c: vec![-1.0, 1.0],
        a: vec![],
        b: vec![],
        g: vec![],
        h: vec![],
        lb: vec![0.0, 0.0],
        ub: vec![3.0, 3.0],
    };
    for sx in X_UNITS {
        for sf in OBJ_UNITS {
            // An absolute 1e-9 on the box is 1e-3 of a box of 1e-6.
            let tol = if sx < 1e-3 { 1e-2 } else { 1e-3 };
            let sol = solve_qp_ipm(&in_units(&prob, sx, sf), &QpOptions::default(), backend);
            let name = format!("sx={sx:e} sf={sf:e}");
            check(&name, &sol, &[3.0, 0.0], sx, tol);
            for z in [sol.z_ub[0], sol.z_lb[1]] {
                assert!((z / (sf / sx) - 1.0).abs() < 1e-3, "{name}: z = {z:e}");
            }
        }
    }
}

/// No row and no bound: the curvature is all there is.
#[test]
fn curvature_gives_x_its_size() {
    let prob = QpProblem {
        n: 2,
        p_lower: vec![tri(0, 0, 2.0), tri(1, 0, 1.0), tri(1, 1, 3.0)],
        c: vec![-4.0, -7.0],
        a: vec![],
        b: vec![],
        g: vec![],
        h: vec![],
        lb: vec![],
        ub: vec![],
    };
    for sx in X_UNITS {
        for sf in OBJ_UNITS {
            let sol = solve_qp_ipm(&in_units(&prob, sx, sf), &QpOptions::default(), backend);
            check(&format!("sx={sx:e} sf={sf:e}"), &sol, &[1.0, 2.0], sx, 1e-6);
        }
    }
}

/// `x` a million times larger than any coefficient says: along `(1, −1)` the
/// curvature is `1e-6` of the rest. With nothing else to go by, `x` has no size.
#[test]
fn a_flat_direction_hides_the_size_of_x() {
    let (big, small) = (1.0, 1e-6);
    let (d, o) = ((big + small) / 2.0, (big - small) / 2.0);
    // x* = 1e6·(1, −1)·k + (1, 1)
    let k = 1.0;
    let want = [1.0 + 1e6 * k, 1.0 - 1e6 * k];
    let c = vec![-(d * want[0] + o * want[1]), -(o * want[0] + d * want[1])];
    let prob = QpProblem {
        n: 2,
        p_lower: vec![tri(0, 0, d), tri(1, 0, o), tri(1, 1, d)],
        c,
        a: vec![],
        b: vec![],
        g: vec![],
        h: vec![],
        lb: vec![],
        ub: vec![],
    };
    // With a loose `tol` what it is relative to decides the first digit.
    let opts = |tol| QpOptions {
        tol,
        ..QpOptions::default()
    };
    for sf in [1e-12, 1e-9, 1e-6] {
        for (sx, tol) in [(1e-6, 1e-8), (1e-9, 1e-8), (1e-6, 1e-2), (1e-9, 1e-2)] {
            let sol = solve_qp_ipm(&in_units(&prob, sx, sf), &opts(tol), backend);
            assert_eq!(sol.status, QpStatus::Optimal, "sx={sx:e} sf={sf:e}");
            let err = (sol.x[0] / sx - want[0])
                .abs()
                .max((sol.x[1] / sx - want[1]).abs())
                / 1e6;
            assert!(
                err < 1e-3,
                "sx={sx:e} sf={sf:e} tol={tol:e}: off by {err:e}"
            );
        }
    }
}

/// A second-order cone: `min x₀` over `‖(x₁, 1, 1)‖ ≤ x₀`, `x₁ ≥ 1`.
fn cone() -> (QpProblem, Vec<ConeSpec>, [f64; 2]) {
    let prob = QpProblem {
        n: 2,
        p_lower: vec![],
        c: vec![1.0, 0.0],
        a: vec![],
        b: vec![],
        g: vec![tri(0, 1, -1.0), tri(1, 0, -1.0), tri(2, 1, -1.0)],
        h: vec![-1.0, 0.0, 0.0, 1.0, 1.0],
        lb: vec![],
        ub: vec![],
    };
    let cones = vec![ConeSpec::Nonneg(1), ConeSpec::SecondOrder(4)];
    (prob, cones, [3f64.sqrt(), 1.0])
}

#[test]
fn cones_are_not_affected_by_the_units_of_x() {
    let (prob, cones, want) = cone();
    for sx in X_UNITS {
        for sf in OBJ_UNITS {
            let p = in_units(&prob, sx, sf);
            let sol = solve_socp_ipm(&p, &cones, &QpOptions::default(), backend);
            check(&format!("sx={sx:e} sf={sf:e}"), &sol, &want, sx, 1e-3);
        }
    }
}

/// The warm entries solve in the same units, and convert the warm point.
#[test]
fn a_warm_start_is_converted_too() {
    let (prob, want) = row_qp();
    let (cprob, cones, cwant) = cone();
    let opts = QpOptions::default();
    for (sx, sf) in [(1e-6, 1e-12), (1.0, 1e-12), (1e-3, 1e-6), (1e3, 1e-9)] {
        let name = format!("sx={sx:e} sf={sf:e}");
        let p = in_units(&prob, sx, sf);
        let cold = solve_qp_ipm(&p, &opts, backend);
        let warm = solve_qp_ipm_warm(&p, &opts, &QpWarmStart::from_solution(&cold), backend);
        check(&name, &warm, &want, sx, 1e-3);
        assert!(
            warm.iters <= cold.iters,
            "{name}: {} warm, {} cold",
            warm.iters,
            cold.iters
        );
        let p = in_units(&cprob, sx, sf);
        let cold = solve_socp_ipm(&p, &cones, &opts, backend);
        let warm = QpWarmStart::from_solution(&cold);
        let warm = solve_socp_ipm_warm(&p, &cones, &warm, &opts, backend);
        check(&name, &warm, &cwant, sx, 1e-3);
    }
}

/// So does the build-once handle, whose pattern the units leave alone.
#[test]
fn the_reusable_factorization_uses_the_same_units() {
    let (row, want) = row_qp();
    let boxed = QpProblem {
        lb: vec![-3.0, -3.0],
        ub: vec![3.0, 3.0],
        ..row.clone()
    };
    let opts = QpOptions::default();
    for prob in [row, boxed] {
        for sx in X_UNITS {
            let base = in_units(&prob, sx, 1.0);
            let mut fact = QpFactorization::build(&base, &opts, backend).unwrap();
            for sf in OBJ_UNITS {
                let name = format!("sx={sx:e} sf={sf:e}");
                let p = in_units(&prob, sx, sf);
                let cold = fact.solve(&p);
                check(&name, &cold, &want, sx, 1e-3);
                let warm = fact.solve_warm(&p, &QpWarmStart::from_solution(&cold));
                check(&name, &warm, &want, sx, 1e-3);
                assert!(
                    (warm.z[0] / sf - 2.0).abs() < 1e-3,
                    "{name}: {:e}",
                    warm.z[0]
                );
            }
        }
    }
}

/// A problem of another shape is refused, as documented: fewer rows than the
/// captured one used to index past them.
#[test]
fn the_reusable_factorization_refuses_another_shape() {
    let (prob, _) = row_qp();
    let mut fact = QpFactorization::build(&prob, &QpOptions::default(), backend).unwrap();
    let no_rows = QpProblem {
        g: vec![],
        h: vec![],
        ..prob.clone()
    };
    let mut more_rows = prob.clone();
    more_rows.g.push(tri(1, 0, 1.0));
    more_rows.h.push(5.0);
    let bounds = QpProblem {
        lb: vec![0.0, 0.0],
        ..prob.clone()
    };
    for other in [no_rows, more_rows, bounds] {
        let warm =
            QpWarmStart::from_solution(&solve_qp_ipm(&other, &QpOptions::default(), backend));
        assert_eq!(fact.solve(&other).status, QpStatus::NumericalFailure);
        assert_eq!(
            fact.solve_warm(&other, &warm).status,
            QpStatus::NumericalFailure
        );
    }
    assert_eq!(fact.solve(&prob).status, QpStatus::Optimal);
}

/// Verdicts other than optimal survive, and an infeasibility ray, which does not
/// involve the objective, still proves what it claims.
#[test]
fn infeasible_and_unbounded_are_still_found() {
    let (mut infeasible, _) = row_qp();
    // x₀ + x₁ ≤ 1 and ≥ 2
    infeasible.g.extend([tri(1, 0, -1.0), tri(1, 1, -1.0)]);
    infeasible.h.push(-2.0);
    let unbounded = QpProblem {
        p_lower: vec![],
        ..row_qp().0
    };
    for sx in X_UNITS {
        for sf in OBJ_UNITS {
            let name = format!("sx={sx:e} sf={sf:e}");
            let p = in_units(&infeasible, sx, sf);
            let sol = solve_qp_ipm(&p, &QpOptions::default(), backend);
            assert_eq!(sol.status, QpStatus::PrimalInfeasible, "{name}");
            let hz: f64 = p.h.iter().zip(&sol.z).map(|(h, z)| h * z).sum();
            let mut gz = [0.0; 2];
            p.g.iter().for_each(|t| gz[t.col] += t.val * sol.z[t.row]);
            let z = sol.z.iter().fold(0.0_f64, |m, v| m.max(*v));
            assert!(
                sol.z.iter().all(|v| *v >= 0.0) && hz < 0.0,
                "{name}: {:?}",
                sol.z
            );
            assert!(
                gz.iter().all(|v| v.abs() * sx <= 1e-6 * z),
                "{name}: {gz:?}"
            );
            let p = in_units(&unbounded, sx, sf);
            let sol = solve_qp_ipm(&p, &QpOptions::default(), backend);
            assert_eq!(sol.status, QpStatus::DualInfeasible, "{name}");
        }
    }
}

/// The feasibility screen has an absolute tolerance, so it has to see the box in
/// the caller's units: crossed by `1e-14` it is a point.
#[test]
fn a_hairline_crossed_box_is_still_a_point() {
    let prob = QpProblem {
        n: 1,
        p_lower: vec![tri(0, 0, 1.0)],
        c: vec![0.0],
        a: vec![],
        b: vec![],
        g: vec![],
        h: vec![],
        lb: vec![0.0],
        ub: vec![-1e-14],
    };
    let sol = solve_qp_ipm(&prob, &QpOptions::default(), backend);
    assert_eq!(sol.status, QpStatus::Optimal);
    assert!(sol.x[0].abs() < 1e-9);
}

/// The constant is part of the objective value and has to be in its units.
#[test]
fn the_objective_constant_is_converted() {
    let (prob, _) = row_qp();
    let opts = QpOptions {
        obj_constant: 5e-9,
        ..QpOptions::default()
    };
    let sol = solve_qp_ipm(&in_units(&prob, 1.0, 1e-9), &opts, backend);
    let plain = solve_qp_ipm(&in_units(&prob, 1.0, 1e-9), &QpOptions::default(), backend);
    assert_eq!(sol.status, QpStatus::Optimal);
    assert!((sol.x[0] - plain.x[0]).abs() < 1e-3);
    assert_eq!(
        sol.obj.to_bits(),
        plain.obj.to_bits(),
        "`obj` excludes the constant"
    );
}
