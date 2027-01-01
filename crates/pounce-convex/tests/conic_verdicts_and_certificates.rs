//! Conic verdicts on small random models whose answer is known, and the
//! certificates that come with them. Each model failed before the rule it is
//! here for. Clarabel gives the same answer on every one.
//!
//! * A bounded model whose rows differ in size by `1e4` and more was called
//!   unbounded: what a ray does to a block was measured against the largest row
//!   of all, and not against the block's own.
//! * An unbounded quadratic model whose `P` is singular only up to rounding ran
//!   to its iteration limit.
//! * A model with slacks that the domain of an exponential or power cone rules
//!   out was called infeasible with nothing to show for it.
//! * A solve that had stopped gaining ran on to its iteration limit, at a point
//!   that it had already had.

use pounce_convex::{
    ActiveSetOverrides, Certificate, ConeSpec, QpOptions, QpProblem, QpSolution, QpStatus, Triplet,
    certificate, solve_qp_active_set, solve_qp_ipm, solve_socp_ipm,
};
use pounce_feral::FeralSolverInterface;
use pounce_linsol::SparseSymLinearSolverInterface;

fn backend() -> Box<dyn SparseSymLinearSolverInterface> {
    Box::new(FeralSolverInterface::new())
}

/// `min ½xᵀPx + cᵀx` s.t. `h − Gx ∈ K`, all dense, without bounds.
fn model(p: &[&[f64]], c: &[f64], g: &[&[f64]], h: &[f64]) -> QpProblem {
    let n = c.len();
    let entries = |m: &[&[f64]], keep: fn(usize, usize) -> bool| -> Vec<Triplet> {
        (m.iter().enumerate())
            .flat_map(|(i, row)| row.iter().enumerate().map(move |(j, v)| (i, j, *v)))
            .filter(|&(i, j, v)| v != 0.0 && keep(i, j))
            .map(|(i, j, v)| Triplet::new(i, j, v))
            .collect()
    };
    QpProblem {
        n,
        p_lower: entries(p, |i, j| i >= j),
        c: c.to_vec(),
        a: vec![],
        b: vec![],
        g: entries(g, |_, _| true),
        h: h.to_vec(),
        lb: vec![],
        ub: vec![],
    }
}

fn solve(prob: &QpProblem, cones: &[ConeSpec]) -> QpSolution {
    solve_socp_ipm(prob, cones, &QpOptions::default(), backend)
}

fn assert_optimal(what: &str, sol: &QpSolution, obj: f64) {
    assert_eq!(sol.status, QpStatus::Optimal, "{what}");
    assert!(
        (sol.obj - obj).abs() <= 1e-6 * obj.abs(),
        "{what}: {} against {obj}",
        sol.obj
    );
}

fn assert_proved(what: &str, prob: &QpProblem, cones: &[ConeSpec], sol: &QpSolution) {
    let proof = certificate(prob, cones, sol);
    assert!(
        proof.as_ref().is_some_and(Certificate::verified),
        "{what}: {:?} on {proof:?}",
        sol.status
    );
}

#[test]
fn a_bounded_model_with_rows_of_very_different_size_is_not_unbounded() {
    let power = model(
        &[],
        &[-100.0, 0.0051, 2.1],
        &[
            &[-0.0002, 5.4e-08, 3.8e-06],
            &[-0.00015, -3.3e-08, -6.6e-06],
            &[0.00036, 4.3e-08, -3e-06],
        ],
        &[0.0093, 0.013, 0.015],
    );
    let cones = [ConeSpec::Power(0.45774153973159826)];
    assert_optimal("power", &solve(&power, &cones), -2745.529756);

    let psd = model(
        &[],
        &[8.8, -0.97, 410.0, 14.0, 0.0083],
        &[
            &[-0.00014, 7.7e-05, 0.087, -0.00059, -1.2e-07],
            &[-3e-05, -8.2e-06, -0.042, -0.0011, 2.1e-07],
            &[-8.9e-05, 0.00023, 0.067, -0.0013, 2.3e-07],
            &[-0.00055, 0.00011, -0.11, -0.0011, -2.7e-09],
            &[-6.4e-05, 3.7e-05, -0.069, 0.0013, 5.6e-07],
            &[-0.00011, -9.8e-06, -0.15, 0.002, 1.4e-07],
        ],
        &[0.0044, -0.00051, 0.0085, 0.0077, 0.0037, 0.017],
    );
    assert_optimal("psd", &solve(&psd, &[ConeSpec::Psd(3)]), -171.762127);

    // Nothing but an LP, through the conic entry point.
    let orthant = model(
        &[],
        &[790.9, -261300.0, 5.296, -27660.0, 15.38],
        &[
            &[-3.763e-06, -0.294, 8.061e-07, 0.03377, -1.477e-05],
            &[0.0002035, -0.5151, -7.893e-06, -0.003076, -8.583e-06],
            &[-0.0004163, 0.2379, -1.619e-06, 0.009606, -4.453e-06],
            &[0.003187, 31.17, 0.005298, 20.31, -0.0001979],
            &[-0.0815, -64.2, 0.00053, 35.67, -0.001668],
            &[0.0471, 123.3, -0.001268, 24.65, -0.0008187],
        ],
        &[0.03372, 0.07473, 0.07667, -0.4513, 0.293, -0.1437],
    );
    let cones = [ConeSpec::Nonneg(3), ConeSpec::Nonneg(3)];
    assert_optimal("orthant", &solve(&orthant, &cones), -186121.69485);
}

/// `min −0.92x` s.t. `2.7·10⁻¹⁷·x ≤ −0.31`: a small coefficient, and a row all the
/// same. The cone it is in is the half line, by whatever name.
#[test]
fn a_block_with_one_small_coefficient_bounds_the_model() {
    let prob = model(&[], &[-0.92], &[&[2.7e-17]], &[-0.31]);
    for cone in [
        ConeSpec::Nonneg(1),
        ConeSpec::Psd(1),
        ConeSpec::SecondOrder(1),
    ] {
        let sol = solve(&prob, std::slice::from_ref(&cone));
        assert_optimal(&format!("{cone:?}"), &sol, 0.92 * 0.31 / 2.7e-17);
    }
}

/// `P = uuᵀ` as it comes out in floating point, and a direction with `uᵀd = 0`
/// that no cone is in the way of.
#[test]
fn a_quadratic_singular_up_to_rounding_is_unbounded() {
    type Case<'a> = (ConeSpec, &'a [f64], &'a [f64], &'a [&'a [f64]], &'a [f64]);
    let cases: [Case; 4] = [
        (
            ConeSpec::Nonneg(2),
            &[-0.4, -0.7],
            &[-1.2, -1.1],
            &[&[0.0, 0.6], &[0.5, 1.7]],
            &[2.1, 2.2],
        ),
        (
            ConeSpec::SecondOrder(3),
            &[-0.8, 0.3, 0.1],
            &[0.1, -0.2, 0.2],
            &[&[0.5, -1.1, -0.7], &[0.4, 0.4, -0.4], &[-2.0, 0.4, 0.3]],
            &[2.7, 0.8, -0.7],
        ),
        (
            ConeSpec::Exponential,
            &[1.4, -0.4, 0.5],
            &[0.9, 0.1, 2.1],
            &[&[-1.8, 0.8, -0.5], &[0.3, 0.1, -0.6], &[1.3, 2.3, 0.6]],
            &[0.1, 2.3, 3.3],
        ),
        (
            ConeSpec::Power(0.5),
            &[0.2, -1.2, 0.4],
            &[-1.7, -0.2, 1.1],
            &[&[0.1, 0.4, -0.2], &[0.1, -1.6, -0.4], &[-0.8, -0.4, 0.8]],
            &[0.1, 1.6, 2.7],
        ),
    ];
    for (cone, u, c, g, h) in cases {
        let outer = |curved: f64| -> Vec<Vec<f64>> {
            (0..u.len())
                .map(|i| {
                    let own = |j| if i == j { curved } else { 0.0 };
                    (0..u.len()).map(|j| u[i] * u[j] + own(j)).collect()
                })
                .collect()
        };
        let rows = |p: &'_ [Vec<f64>]| -> QpProblem {
            let p: Vec<&[f64]> = p.iter().map(Vec::as_slice).collect();
            model(&p, c, g, h)
        };
        let cones = [cone];
        let what = format!("{:?}", cones[0]);
        let flat = rows(&outer(0.0));
        let sol = solve(&flat, &cones);
        assert_eq!(sol.status, QpStatus::DualInfeasible, "{what}");
        assert_proved(&what, &flat, &cones, &sol);
        if matches!(cones[0], ConeSpec::Nonneg(_)) {
            for sol in [
                solve_qp_ipm(&flat, &QpOptions::default(), backend),
                solve_qp_active_set(
                    &flat,
                    &QpOptions::default(),
                    &ActiveSetOverrides::default(),
                    &mut backend,
                ),
            ] {
                assert_eq!(sol.status, QpStatus::DualInfeasible, "{what}, as a QP");
            }
        }
        // The other branch: a little curvature that is no rounding bounds it.
        let sol = solve(&rows(&outer(1e-4)), &cones);
        assert_eq!(sol.status, QpStatus::Optimal, "{what}, curved");
    }
}

/// `s = x ∈ K` with one of the last two entries at most, or equal to, `−1`.
#[test]
fn slacks_outside_the_domain_of_a_cone_come_with_a_proof() {
    for cone in [ConeSpec::Exponential, ConeSpec::Power(0.3)] {
        for entry in [1, 2] {
            let identity: [[f64; 3]; 3] = [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]];
            let mut rows: Vec<&[f64]> = identity.iter().map(|r| &r[..]).collect();
            let free = model(&[], &[1.0; 3], &rows, &[0.0; 3]);

            let mut bounded = free.clone();
            bounded.lb = vec![f64::NEG_INFINITY; 3];
            bounded.ub = vec![f64::INFINITY; 3];
            bounded.ub[entry] = -1.0;

            let mut equal = free.clone();
            equal.a = vec![Triplet::new(0, 0, 0.5), Triplet::new(0, entry, 1.0)];
            equal.a.push(Triplet::new(1, 0, 1.0));
            equal.b = vec![-1.0, 0.0];

            let mut at_most = [0.0; 3];
            at_most[entry] = 1.0;
            rows.push(&at_most);
            let with_row = model(&[], &[1.0; 3], &rows, &[0.0, 0.0, 0.0, -1.0]);

            for (how, prob, cones) in [
                ("bound", bounded, vec![cone.clone()]),
                ("equality", equal, vec![cone.clone()]),
                ("row", with_row, vec![cone.clone(), ConeSpec::Nonneg(1)]),
            ] {
                let what = format!("{cone:?}, entry {entry} by a {how}");
                let sol = solve(&prob, &cones);
                assert_eq!(sol.status, QpStatus::PrimalInfeasible, "{what}");
                assert_proved(&what, &prob, &cones, &sol);
            }
        }
    }
}

/// These took 200 to 209 iterations. The bar is well above the 32 to 55 they take
/// and well below an iteration limit.
#[test]
fn a_solve_that_stopped_gaining_ends() {
    let one = |p: f64, c: f64, g: [f64; 6], h: [f64; 6]| {
        let g: Vec<&[f64]> = g.chunks(1).collect();
        let p = [p];
        let prob = model(&[&p], &[c], &g, &h);
        solve(&prob, &[ConeSpec::Psd(3)])
    };
    for (what, sol, obj) in [
        (
            "a",
            one(
                0.0,
                0.59,
                [-53.0, -140.0, 1.0, -4.4, -9.0, -14.0],
                [270000.0, -240000.0, -9900.0, 600000.0, 360000.0, 300000.0],
            ),
            -693.425213,
        ),
        (
            "b",
            one(
                0.0,
                44.0,
                [-0.19, 0.0081, 0.037, 0.066, 0.024, -0.04],
                [1900.0, 1300.0, 60.0, 1700.0, 690.0, 310.0],
            ),
            -145830.947,
        ),
        (
            "c",
            one(
                0.00073,
                23.0,
                [44000.0, 2300.0, -42000.0, -4900.0, -37000.0, -27000.0],
                [14000.0, -39000.0, -23000.0, 88000.0, 82000.0, 55000.0],
            ),
            -16.670933,
        ),
    ] {
        assert_optimal(what, &sol, obj);
        assert!(sol.iters < 100, "{what}: {} iterations", sol.iters);
    }
}
