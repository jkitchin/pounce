//! gh#1034, reopened: `qp-active-set` ended `NumericalFailure` (CLI
//! `Error_In_Step_Computation`) on unbounded convex QPs with an exactly
//! singular `P`, where `qp-ipm` certifies `DualInfeasible`. The original
//! instance (no bounds, no rows) was fixed by #1036; these are the nightly
//! adversary's later instances from the same family, each with a bound or a
//! row, and each with an exact ray checked here against the data.

use pounce_convex::{
    ActiveSetOverrides, QpOptions, QpProblem, QpSolution, QpStatus, Triplet, solve_qp_active_set,
    solve_qp_ipm,
};
use pounce_feral::FeralSolverInterface;
use pounce_linsol::SparseSymLinearSolverInterface;

const INF: f64 = f64::INFINITY;

fn backend() -> Box<dyn SparseSymLinearSolverInterface> {
    Box::new(FeralSolverInterface::new())
}

fn active_set(prob: &QpProblem) -> QpSolution {
    let mut mk = backend;
    solve_qp_active_set(
        prob,
        &QpOptions::default(),
        &ActiveSetOverrides::default(),
        &mut mk,
    )
}

fn ipm(prob: &QpProblem) -> QpSolution {
    solve_qp_ipm(prob, &QpOptions::default(), backend)
}

fn lower(p: &[&[f64]]) -> Vec<Triplet> {
    let mut t = Vec::new();
    for (i, row) in p.iter().enumerate() {
        for (j, &v) in row.iter().enumerate().take(i + 1) {
            if v != 0.0 {
                t.push(Triplet::new(i, j, v));
            }
        }
    }
    t
}

fn rows(m: &[&[f64]]) -> Vec<Triplet> {
    let mut t = Vec::new();
    for (i, row) in m.iter().enumerate() {
        for (j, &v) in row.iter().enumerate() {
            if v != 0.0 {
                t.push(Triplet::new(i, j, v));
            }
        }
    }
    t
}

/// 2026-12-12, first instance: one bound, `x₂ ≤ 0`. Ray `(2, −2, −1, −1)`,
/// `Pd = 0`, `c·d = −3`.
fn instance_a() -> (QpProblem, Vec<f64>) {
    let p = QpProblem {
        n: 4,
        p_lower: lower(&[
            &[13., 9., 10., -2.],
            &[9., 9., 6., -6.],
            &[10., 6., 8., 0.],
            &[-2., -6., 0., 8.],
        ]),
        c: vec![1., 1., 0., 3.],
        a: vec![],
        b: vec![],
        g: vec![],
        h: vec![],
        lb: vec![-INF; 4],
        ub: vec![INF, INF, 0., INF],
    };
    (p, vec![2., -2., -1., -1.])
}

/// 2026-12-12, second instance: `2x₁ − 3x₂ + 3x₃ = −14`,
/// `−x₁ + 2x₂ + 2x₃ ≤ 1`, `x₂ ≤ 4`. Ray `(0, −1, −1)`, `c·d = −2`.
fn instance_b() -> (QpProblem, Vec<f64>) {
    let p = QpProblem {
        n: 3,
        p_lower: lower(&[&[4., 6., -6.], &[6., 9., -9.], &[-6., -9., 9.]]),
        c: vec![4., 2., 0.],
        a: rows(&[&[2., -3., 3.]]),
        b: vec![-14.],
        g: rows(&[&[-1., 2., 2.]]),
        h: vec![1.],
        lb: vec![-INF; 3],
        ub: vec![INF, 4., INF],
    };
    (p, vec![0., -1., -1.])
}

/// 2026-12-13: `P = 0.01·vvᵀ`, three equality rows, two inequality rows and
/// bounds. Ray `(0, 2, −1, 0, 0, 0, 0)`, `c·d = −5`.
fn instance_c() -> (QpProblem, Vec<f64>) {
    let v = [1., -1., -2., -2., 0., -1., -2.];
    let pm: Vec<Vec<f64>> = (0..7)
        .map(|i| (0..7).map(|j| 0.01 * v[i] * v[j]).collect())
        .collect();
    let pr: Vec<&[f64]> = pm.iter().map(|r| r.as_slice()).collect();
    let p = QpProblem {
        n: 7,
        p_lower: lower(&pr),
        c: vec![4., -2., 1., 1., -2., -3., -2.],
        a: rows(&[
            &[0., 0., 0., 0., 0., 1., 0.],
            &[3., 0., 0., 0., 0., 0., 0.],
            &[0., 0., 0., 0., -1., 0., 0.],
        ]),
        b: vec![-1., 6., -3.],
        g: rows(&[
            &[0., 0., 0., -3., 3., 2., 0.],
            &[0., 0., 0., 0., 0., 2., 3.],
        ]),
        h: vec![-2., -5.],
        lb: vec![-INF, 0., -INF, -INF, 3., -1., -1.],
        ub: vec![4., INF, 0., 4., INF, 0., 2.],
    };
    (p, vec![0., 2., -1., 0., 0., 0., 0.])
}

/// The ray the issue states is one of the model: `Pd = 0`, `Ad = 0`,
/// `Gd ≤ 0`, the box respected, `c·d < 0`.
fn assert_ray(p: &QpProblem, d: &[f64]) {
    let mut pd = vec![0.0; p.n];
    for t in &p.p_lower {
        pd[t.row] += t.val * d[t.col];
        if t.row != t.col {
            pd[t.col] += t.val * d[t.row];
        }
    }
    assert!(pd.iter().all(|v| v.abs() < 1e-12), "Pd = {pd:?}");
    let mut ad = vec![0.0; p.b.len()];
    for t in &p.a {
        ad[t.row] += t.val * d[t.col];
    }
    assert!(ad.iter().all(|v| v.abs() < 1e-12), "Ad = {ad:?}");
    let mut gd = vec![0.0; p.h.len()];
    for t in &p.g {
        gd[t.row] += t.val * d[t.col];
    }
    assert!(gd.iter().all(|&v| v <= 1e-12), "Gd = {gd:?}");
    for (j, &dj) in d.iter().enumerate() {
        assert!(!(dj < 0.0 && p.lb[j] > -INF), "d[{j}] leaves lb");
        assert!(!(dj > 0.0 && p.ub[j] < INF), "d[{j}] leaves ub");
    }
    let cd: f64 = p.c.iter().zip(d).map(|(c, d)| c * d).sum();
    assert!(cd < 0.0, "c·d = {cd}");
}

/// The returned `x` of a `DualInfeasible` is its ray (gh#1318): checked
/// against the data, normalized, to the certificate's own slacks.
fn assert_returned_ray(name: &str, p: &QpProblem, x: &[f64]) {
    let xn = x.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
    assert!(xn > 0.0 && xn.is_finite(), "{name}: x = {x:?}");
    let u: Vec<f64> = x.iter().map(|v| v / xn).collect();
    let mut pu = vec![0.0; p.n];
    for t in &p.p_lower {
        pu[t.row] += t.val * u[t.col];
        if t.row != t.col {
            pu[t.col] += t.val * u[t.row];
        }
    }
    let curv: f64 = u.iter().zip(&pu).map(|(a, b)| a * b).sum();
    assert!(curv.abs() < 1e-12, "{name}: uᵀPu = {curv:e}, u = {u:?}");
    let mut au = vec![0.0; p.b.len()];
    for t in &p.a {
        au[t.row] += t.val * u[t.col];
    }
    assert!(au.iter().all(|v| v.abs() <= 1e-7), "{name}: Au = {au:?}");
    let mut gu = vec![0.0; p.h.len()];
    for t in &p.g {
        gu[t.row] += t.val * u[t.col];
    }
    assert!(gu.iter().all(|&v| v <= 1e-7), "{name}: Gu = {gu:?}");
    for (j, &uj) in u.iter().enumerate() {
        assert!(!(uj < -1e-7 && p.lb[j] > -INF), "{name}: u[{j}] leaves lb");
        assert!(!(uj > 1e-7 && p.ub[j] < INF), "{name}: u[{j}] leaves ub");
    }
    let cu: f64 = p.c.iter().zip(&u).map(|(c, u)| c * u).sum();
    assert!(cu < 0.0, "{name}: c·u = {cu}");
}

fn check(name: &str, (p, d): (QpProblem, Vec<f64>)) {
    assert_ray(&p, &d);
    assert_eq!(ipm(&p).status, QpStatus::DualInfeasible, "{name}: oracle");
    let s = active_set(&p);
    assert_eq!(s.status, QpStatus::DualInfeasible, "{name}: x = {:?}", s.x);
    assert_returned_ray(name, &p, &s.x);
}

/// The other branch: the same models with every variable boxed are bounded,
/// and the rescue must not invent a ray there. Each must solve, at the IPM's
/// objective.
fn check_bounded_twin(name: &str, (mut p, _): (QpProblem, Vec<f64>), r: f64) {
    for j in 0..p.n {
        p.lb[j] = p.lb[j].max(-r);
        p.ub[j] = p.ub[j].min(r);
    }
    let reference = ipm(&p);
    assert_eq!(reference.status, QpStatus::Optimal, "{name}: oracle");
    let s = active_set(&p);
    assert_eq!(s.status, QpStatus::Optimal, "{name}: x = {:?}", s.x);
    let scale = 1.0 + reference.obj.abs();
    assert!(
        (s.obj - reference.obj).abs() <= 1e-6 * scale,
        "{name}: active set {} vs IPM {}",
        s.obj,
        reference.obj
    );
}

#[test]
fn bounded_column_instance_is_unbounded() {
    check("A", instance_a());
}

#[test]
fn rows_instance_is_unbounded() {
    check("B", instance_b());
}

#[test]
fn rows_and_bounds_instance_is_unbounded() {
    check("C", instance_c());
}

#[test]
fn boxed_twins_still_solve() {
    for r in [10.0, 1e3, 1e6] {
        check_bounded_twin(&format!("A r={r}"), instance_a(), r);
        check_bounded_twin(&format!("B r={r}"), instance_b(), r);
        check_bounded_twin(&format!("C r={r}"), instance_c(), r);
    }
}
