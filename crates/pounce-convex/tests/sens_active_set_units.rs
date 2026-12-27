//! Which constraints `QpSensitivity` holds, against closed forms, in several
//! systems of units.
//!
//! The rule under test (`src/held.rs`) branches on three things, and each
//! branch has a fixture here:
//!
//! * a constraint that is slack, but whose multiplier `mu/slack` is well above
//!   the `1e-7` that used to decide (`a_slack_constraint_is_not_held`);
//! * a constraint at a kink (`a_kink_is_held_and_reported`), and one that only a
//!   coarse solve leaves near one (`a_share_near_the_threshold`);
//! * a constraint that binds with an ordinary multiplier but whose slack no
//!   step can move, because an equality repeats it
//!   (`a_row_an_equality_repeats_is_held`).
//!
//! Every fixture is solved once and then restated in other units, variables,
//! rows and objective separately, so the only thing that differs between the
//! arms is the units the rule reads. Before the change the slack fixture was
//! wrong in the *natural* units already.

use pounce_convex::cones::ConeSpec;
use pounce_convex::ipm::{solve_qp_ipm, solve_socp_ipm};
use pounce_convex::qp::{QpProblem, QpSolution, QpStatus, Triplet};
use pounce_convex::sensitivity::QpSensitivity;
use pounce_convex::{QpOptions, SensError};
use pounce_feral::FeralSolverInterface;
use pounce_linsol::SparseSymLinearSolverInterface;

const INF: f64 = f64::INFINITY;

fn backend() -> Box<dyn SparseSymLinearSolverInterface> {
    Box::new(FeralSolverInterface::new())
}

fn tri(row: usize, col: usize, val: f64) -> Triplet {
    Triplet { row, col, val }
}

/// Factors for `x`, for the rows of `G`, and for the objective.
struct Units {
    x: Vec<f64>,
    g: Vec<f64>,
    f: f64,
}

/// The systems of units every fixture is restated in.
fn unit_systems(n: usize, m: usize) -> Vec<Units> {
    let cycle = |vals: &[f64], len: usize| (0..len).map(|i| vals[i % vals.len()]).collect();
    vec![
        Units {
            x: vec![1.0; n],
            g: vec![1.0; m],
            f: 1.0,
        },
        Units {
            x: vec![1.0; n],
            g: vec![1.0; m],
            f: 1e3,
        },
        Units {
            x: vec![1.0; n],
            g: vec![1.0; m],
            f: 1e-9,
        },
        Units {
            x: vec![1e-6; n],
            g: vec![1.0; m],
            f: 1.0,
        },
        Units {
            x: vec![1e6; n],
            g: vec![1.0; m],
            f: 1.0,
        },
        Units {
            x: vec![1.0; n],
            g: cycle(&[1e6, 1e-6], m),
            f: 1.0,
        },
        Units {
            x: cycle(&[1e-5, 1e4, 1.0], n),
            g: cycle(&[1e-3, 1e5], m),
            f: 1e-4,
        },
    ]
}

/// The same model and the same point, with `x' = x·u.x`, row `i` of `G`
/// multiplied by `u.g[i]` and the objective by `u.f`.
fn restate(p: &QpProblem, s: &QpSolution, u: &Units) -> (QpProblem, QpSolution) {
    let mut q = p.clone();
    for t in &mut q.p_lower {
        t.val *= u.f / (u.x[t.row] * u.x[t.col]);
    }
    for (j, c) in q.c.iter_mut().enumerate() {
        *c *= u.f / u.x[j];
    }
    for t in &mut q.a {
        t.val /= u.x[t.col];
    }
    for t in &mut q.g {
        t.val *= u.g[t.row] / u.x[t.col];
    }
    for (i, h) in q.h.iter_mut().enumerate() {
        *h *= u.g[i];
    }
    for (j, (l, h)) in q.lb.iter_mut().zip(q.ub.iter_mut()).enumerate() {
        *l *= u.x[j];
        *h *= u.x[j];
    }
    let mut t = s.clone();
    for j in 0..p.n {
        t.x[j] *= u.x[j];
        t.z_lb[j] *= u.f / u.x[j];
        t.z_ub[j] *= u.f / u.x[j];
    }
    for (i, z) in t.z.iter_mut().enumerate() {
        *z *= u.f / u.g[i];
    }
    for y in &mut t.y {
        *y *= u.f;
    }
    t.obj *= u.f;
    (q, t)
}

fn solved(p: &QpProblem) -> QpSolution {
    let sol = solve_qp_ipm(p, &QpOptions::default(), backend);
    assert_eq!(sol.status, QpStatus::Optimal);
    sol
}

/// `dx/db₀` in the fixture's own units, from the model restated in `u`.
fn slope(p: &QpProblem, s: &QpSolution, u: &Units) -> (QpSensitivity, Vec<f64>) {
    let (q, t) = restate(p, s, u);
    let mut sens = QpSensitivity::build_default(&q, &t, backend).expect("sensitivity");
    let dx = sens.parametric_step(&[0], &[1.0]);
    let dx = dx.iter().zip(&u.x).map(|(d, x)| d / x).collect();
    (sens, dx)
}

/// `min ½(x₀² + 2x₁² + 4x₂²) + cᵀx  s.t.  x₀ + x₁ + x₂ = b` at `b = 3`, with
/// `c = (0, −1, −3)` so that `x = (1, 1, 1)`, a bound on `x₀` and a row on each
/// of `x₁`, `x₂` that miss it by `gap`. Nothing binds, so `dx/db` splits by
/// inverse curvature, `(4, 2, 1)/7`; holding any of them gives something else.
///
/// The curvatures differ on purpose. With `P = I` a regularization that swamps
/// `P` leaves the answer unchanged, and the fixture cannot see it.
fn slack_fixture(gap: f64) -> QpProblem {
    QpProblem {
        n: 3,
        p_lower: vec![tri(0, 0, 1.0), tri(1, 1, 2.0), tri(2, 2, 4.0)],
        c: vec![0.0, -1.0, -3.0],
        a: vec![tri(0, 0, 1.0), tri(0, 1, 1.0), tri(0, 2, 1.0)],
        b: vec![3.0],
        g: vec![tri(0, 1, 1.0), tri(1, 2, 1.0)],
        h: vec![1.0 + gap, 1.0 + gap],
        lb: vec![1.0 - gap, -INF, -INF],
        ub: vec![INF; 3],
    }
}

#[test]
fn a_slack_constraint_is_not_held() {
    for gap in [0.5, 0.05, 0.005] {
        let p = slack_fixture(gap);
        let s = solved(&p);
        if gap < 0.01 {
            assert!(
                s.z_lb[0].max(s.z[0]).max(s.z[1]) > 1e-7,
                "the fixture must carry a multiplier the old rule called active: \
                 z_lb {:e}, z {:?}",
                s.z_lb[0],
                s.z
            );
        }
        for (k, u) in unit_systems(3, 2).iter().enumerate() {
            let (sens, dx) = slope(&p, &s, u);
            assert!(sens.active_ineq().is_empty(), "gap {gap}, units {k}");
            assert!(sens.active_bound_vars().is_empty(), "gap {gap}, units {k}");
            assert!(
                sens.weakly_active_ineq().is_empty() && sens.weakly_active_bound_vars().is_empty(),
                "gap {gap}, units {k}: a slack constraint is not weakly active either"
            );
            for (d, want) in dx.iter().zip([4.0 / 7.0, 2.0 / 7.0, 1.0 / 7.0]) {
                assert!((d - want).abs() < 1e-7, "gap {gap}, units {k}: {dx:?}");
            }
            assert!(!sens.ill_conditioned(), "gap {gap}, units {k}");
        }
    }
}

/// The same model with both constraints pushed past `x = 1`, so both bind:
/// `x₀ ≥ 1.2` and `x₁ ≤ 0.8` leave `x₂` to take all of `db`.
#[test]
fn a_binding_constraint_is_held() {
    let mut p = slack_fixture(0.5);
    p.lb[0] = 1.2;
    p.h[0] = 0.8;
    let s = solved(&p);
    for (k, u) in unit_systems(3, 2).iter().enumerate() {
        let (sens, dx) = slope(&p, &s, u);
        assert_eq!(sens.active_ineq(), [0], "units {k}");
        assert_eq!(sens.active_bound_vars(), [0], "units {k}");
        assert!(
            sens.weakly_active_ineq().is_empty() && sens.weakly_active_bound_vars().is_empty(),
            "units {k}: both carry an ordinary multiplier"
        );
        for (d, want) in dx.iter().zip([0.0, 0.0, 1.0]) {
            assert!((d - want).abs() < 1e-7, "units {k}: {dx:?}");
        }
    }
}

/// `x₀ ≥ 1` meets the equality-only optimum exactly: the derivative is
/// two-valued, `0` going down and `4/7` going up.
#[test]
fn a_kink_is_held_and_reported() {
    let mut p = slack_fixture(0.5);
    p.lb[0] = 1.0;
    for tol in [1e-8, 1e-12] {
        let opts = QpOptions {
            tol,
            ..QpOptions::default()
        };
        let s = solve_qp_ipm(&p, &opts, backend);
        assert_eq!(s.status, QpStatus::Optimal);
        for (k, u) in unit_systems(3, 2).iter().enumerate() {
            let (sens, dx) = slope(&p, &s, u);
            assert_eq!(sens.active_bound_vars(), [0], "tol {tol:e}, units {k}");
            assert_eq!(
                sens.weakly_active_bound_vars(),
                [0],
                "tol {tol:e}, units {k}"
            );
            assert!(
                sens.weakly_active_ineq().is_empty(),
                "tol {tol:e}, units {k}"
            );
            assert!(dx[0].abs() < 1e-7, "tol {tol:e}, units {k}: {dx:?}");
        }
    }
}

/// `½(x − c)²` under `x ≤ 1`, at a point a coarse solve would leave: slack `0.1`
/// and the multiplier `z = 0.1·t/(1 − t)`, which is a share of exactly `t`. The
/// optimum of that model is inside the bound for `t < ½`, so such a point is
/// slack, and only shares close to `½` are given the benefit of the doubt. The
/// threshold was `0.1`, inside the population of slack constraints.
#[test]
fn a_share_near_the_threshold() {
    for (t, held) in [(0.05, false), (0.2, false), (0.3, true), (0.5, true)] {
        let (x, z) = (0.9, 0.1 * t / (1.0 - t));
        let p = QpProblem {
            n: 1,
            p_lower: vec![tri(0, 0, 1.0)],
            c: vec![-x - z],
            a: vec![],
            b: vec![],
            g: vec![tri(0, 0, 1.0)],
            h: vec![1.0],
            lb: vec![],
            ub: vec![],
        };
        let mut s = solved(&p);
        (s.x[0], s.z[0]) = (x, z);
        for (k, u) in unit_systems(1, 1).iter().enumerate() {
            let (q, r) = restate(&p, &s, u);
            let sens = QpSensitivity::build_default(&q, &r, backend).expect("sensitivity");
            assert_eq!(!sens.active_ineq().is_empty(), held, "share {t}, units {k}");
            // Held or not, none of these is clear, and the caller is told.
            assert_eq!(sens.weakly_active_ineq(), [0], "share {t}, units {k}");
        }
    }
}

/// The same two situations at a point whose multipliers are exactly zero, as an
/// active-set solve returns them. There is no pair to step on, so the slack
/// decides, against the lengths of its own columns and not against one.
#[test]
fn an_exact_zero_multiplier_is_read_from_the_slack() {
    for (gap, weak) in [(0.0, true), (0.5, false)] {
        for at_zero in [false, true] {
            let mut p = slack_fixture(gap);
            let mut s = solved(&slack_fixture(0.5));
            s.x = vec![1.0; 3];
            s.z = vec![0.0; 2];
            s.z_lb = vec![0.0; 3];
            if at_zero {
                // Shift `x₀` so that its bound, and with `gap = 0` its value, is
                // zero: it has no size of its own to measure a slack with.
                p.lb[0] -= 1.0;
                p.c[0] = 1.0;
                p.b[0] = 2.0;
                s.x[0] = 0.0;
            }
            for (k, u) in unit_systems(3, 2).iter().enumerate() {
                let (sens, dx) = slope(&p, &s, u);
                let case = format!("gap {gap}, at zero {at_zero}, units {k}");
                assert!(sens.active_ineq().is_empty(), "{case}");
                assert!(sens.active_bound_vars().is_empty(), "{case}");
                let (rows, bounds): (&[usize], &[usize]) =
                    if weak { (&[0, 1], &[0]) } else { (&[], &[]) };
                assert_eq!(sens.weakly_active_ineq(), rows, "{case}");
                assert_eq!(sens.weakly_active_bound_vars(), bounds, "{case}");
                for (d, e) in dx.iter().zip([4.0, 2.0, 1.0]) {
                    assert!((d - e / 7.0).abs() < 1e-7, "{case}: {dx:?}");
                }
            }
        }
    }
}

/// `x₀ + x₁ = 1` written again as `x₀ + x₁ ≤ 1`, with an objective that pushes
/// into it. No step moves that slack, so a step alone would call the row slack.
#[test]
fn a_row_an_equality_repeats_is_held() {
    let p = QpProblem {
        n: 2,
        p_lower: vec![],
        c: vec![-1.0, -1.0],
        a: vec![tri(0, 0, 1.0), tri(0, 1, 1.0)],
        b: vec![1.0],
        g: vec![tri(0, 0, 1.0), tri(0, 1, 1.0)],
        h: vec![1.0],
        lb: vec![0.0, 0.0],
        ub: vec![INF, INF],
    };
    let s = solved(&p);
    assert!(
        s.z[0] > 1e-3,
        "the row must carry a multiplier: {:e}",
        s.z[0]
    );
    for (k, u) in unit_systems(2, 1).iter().enumerate() {
        let (q, t) = restate(&p, &s, u);
        let sens = QpSensitivity::build_default(&q, &t, backend).expect("sensitivity");
        assert_eq!(sens.active_ineq(), [0], "units {k}");
    }
}

/// A fixed variable stays put whatever its multiplier, including none: here it
/// is fixed at the value it would take anyway.
#[test]
fn a_fixed_variable_is_held_without_a_multiplier() {
    let mut p = slack_fixture(0.5);
    p.lb[0] = 1.0;
    p.ub[0] = 1.0;
    let s = solved(&p);
    for (k, u) in unit_systems(3, 2).iter().enumerate() {
        let (sens, dx) = slope(&p, &s, u);
        assert_eq!(sens.active_bound_vars(), [0], "units {k}");
        for (d, want) in dx.iter().zip([0.0, 2.0 / 3.0, 1.0 / 3.0]) {
            assert!((d - want).abs() < 1e-7, "units {k}: {dx:?}");
        }
    }
}

/// An orthant row and a bound beside a cone block are read by the same rule.
/// `min ½‖x‖² + t` with `(t, x₀, x₁) ∈ Q₃` sitting on its boundary, plus the
/// slack row and bound of `slack_fixture` on the remaining two variables.
#[test]
fn the_conic_entry_reads_orthant_rows_and_bounds_the_same_way() -> Result<(), SensError> {
    let gap = 0.01;
    let p = QpProblem {
        n: 5,
        p_lower: (0..5).map(|j| tri(j, j, 1.0)).collect(),
        c: vec![0.0, 0.0, 0.0, 0.0, 1.0],
        a: vec![
            tri(0, 2, 1.0),
            tri(0, 3, 1.0),
            tri(1, 0, 1.0),
            tri(1, 1, 1.0),
        ],
        b: vec![2.0, 2.0],
        g: vec![
            tri(0, 2, 1.0),
            tri(1, 4, -1.0),
            tri(2, 0, -1.0),
            tri(3, 1, -1.0),
        ],
        h: vec![1.0 + gap, 0.0, 0.0, 0.0],
        lb: vec![-INF, -INF, -INF, 1.0 - gap, -INF],
        ub: vec![INF; 5],
    };
    let cones = [ConeSpec::Nonneg(1), ConeSpec::SecondOrder(3)];
    let opts = QpOptions::default();
    let s = solve_socp_ipm(&p, &cones, &opts, backend);
    assert_eq!(s.status, QpStatus::Optimal);
    assert!(
        s.z[0] > 1e-7 && s.z_lb[3] > 1e-7,
        "the slack pair must carry multipliers the old rule called active: {:e}, {:e}",
        s.z[0],
        s.z_lb[3]
    );
    let mut sens = QpSensitivity::build_conic(&p, &cones, &s, &opts, 1e-7, backend)?;
    assert!(!sens.active_ineq().contains(&0), "{:?}", sens.active_ineq());
    assert!(sens.active_bound_vars().is_empty());
    let dx = sens.parametric_step(&[0], &[1.0]);
    assert!(
        (dx[2] - 0.5).abs() < 1e-6 && (dx[3] - 0.5).abs() < 1e-6,
        "{dx:?}"
    );
    Ok(())
}
