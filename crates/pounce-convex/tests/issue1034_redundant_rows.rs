//! gh#1034, reopened 2026-12-18: three more ways `qp-active-set` ended
//! `NumericalFailure` (CLI `Error_In_Step_Computation`) on an unbounded
//! problem, and one where a true ray lost to an inaccurate "optimum". Every
//! ray is exact and is checked here against the data.
//!
//! * A redundant equality row (a multiple of another) made the projection that
//!   cleans a ray singular. It "factored" on a round-off pivot and its garbage
//!   answer withdrew a true ray. The same garbage let a *bounded* wedge's false
//!   ray through, so the wedge models below are the other branch.
//! * Presolve's substitution rounded an exactly singular `P`, and no ray of the
//!   reduced problem is flat to the certificate's `1e-20`.
//! * A rung that stopped early at `‖x‖ ~ 4e8` reported `OptimalInaccurate`, and
//!   a later rung's certified ray could not displace it.

use pounce_convex::pipeline::solve_presolved_with_ray;
use pounce_convex::{
    ActiveSetOverrides, ActiveSetSession, HessianInertia, QpOptions, QpProblem, QpSolution,
    QpStatus, Triplet, resolve_presolved_failure, solve_qp_active_set, solve_qp_ipm,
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

/// QP whose second equality row is twice the first. Ray `(2, −9, −6, −4)`.
fn redundant_row_qp() -> (QpProblem, Vec<f64>) {
    let p = QpProblem {
        n: 4,
        p_lower: lower(&[
            &[2., -2., 3., 1.],
            &[-2., 4., -4., -4.],
            &[3., -4., 5., 3.],
            &[1., -4., 3., 5.],
        ]),
        c: vec![2., 0., 3., -3.],
        a: rows(&[&[-3., -2., 0., 3.], &[-6., -4., 0., 6.]]),
        b: vec![9., 18.],
        g: vec![],
        h: vec![],
        lb: vec![1., -INF, -INF, -INF],
        ub: vec![INF, INF, INF, 0.],
    };
    (p, vec![2., -9., -6., -4.])
}

/// LP whose fourth equality row is twice the first. Ray `(0, 1, 0, 0, 1)`.
fn redundant_row_lp() -> (QpProblem, Vec<f64>) {
    let p = QpProblem {
        n: 5,
        p_lower: vec![],
        c: vec![2., 0., -1., 0., -1.],
        a: rows(&[
            &[1., 2., 2., -1., -2.],
            &[-1., -1., 2., 0., 1.],
            &[0., 2., 0., 2., -2.],
            &[2., 4., 4., -2., -4.],
        ]),
        b: vec![4., -3., 6., 8.],
        g: vec![],
        h: vec![],
        lb: vec![-INF, 0., -INF, 1., -4.],
        ub: vec![1., INF, INF, 3., INF],
    };
    (p, vec![0., 1., 0., 0., 1.])
}

/// `min ½(5x₀ − 6x₁ + 9x₂)² + 5x₀ − 4x₁ − 5x₂`, `−9x₀ − 7x₁ = 26`, `x₀ ≤ 3`,
/// `x₂ ≥ 5`. Ray `(−63, 81, 89)`. Solved only when presolve is on.
fn presolve_rounds_p() -> (QpProblem, Vec<f64>) {
    let p = QpProblem {
        n: 3,
        p_lower: lower(&[&[25., -30., 45.], &[-30., 36., -54.], &[45., -54., 81.]]),
        c: vec![5., -4., -5.],
        a: rows(&[&[-9., -7., 0.]]),
        b: vec![26.],
        g: vec![],
        h: vec![],
        lb: vec![-INF, -INF, 5.],
        ub: vec![3., INF, INF],
    };
    (p, vec![-63., 81., 89.])
}

/// No redundant row: the first two rungs stop at `‖x‖ ~ 4e8` as
/// `OptimalInaccurate`, the seeded one certifies the ray `(3, 1, 0, 0, 0, 0, −2)`.
fn inaccurate_runaway() -> (QpProblem, Vec<f64>) {
    let p = QpProblem {
        n: 7,
        p_lower: lower(&[
            &[34.],
            &[-104., 406.],
            &[7., -57., 27.],
            &[-14., 22., 0., 53.],
            &[-10., 54., -1., 16., 33.],
            &[-3., 15., -16., -10., -18., 25.],
            &[-1., 47., -18., -10., 12., 3., 22.],
        ]),
        c: vec![2., -5., 3., -3., 5., 2., 5.],
        a: rows(&[
            &[0., 2., 0., 0., 2., 2., 1.],
            &[3., -3., 3., -2., 0., 0., 3.],
        ]),
        b: vec![1., -10.],
        g: rows(&[&[0., 0., 1., 0., 0., 0., 0.]]),
        h: vec![-1.],
        lb: vec![-INF, -INF, -1., -1., -1., -INF, -INF],
        ub: vec![INF, INF, INF, 5., 3., INF, INF],
    };
    (p, vec![3., 1., 0., 0., 0., 0., -2.])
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

/// The path every frontend with `qp_presolve` on takes.
fn presolved(p: &QpProblem) -> QpSolution {
    let o = QpOptions::default();
    let run = |p: &QpProblem, o: &QpOptions| {
        let mut mk = backend;
        solve_qp_active_set(p, o, &ActiveSetOverrides::default(), &mut mk)
    };
    let (sol, _, _) = solve_presolved_with_ray(p, &o, run);
    resolve_presolved_failure(
        p,
        &o,
        HessianInertia::Psd,
        sol,
        std::time::Duration::ZERO,
        run,
    )
}

#[test]
fn redundant_equality_row_does_not_hide_the_ray() {
    check("QP", redundant_row_qp());
    check("LP", redundant_row_lp());
}

#[test]
fn certified_ray_displaces_an_inaccurate_optimum() {
    check("runaway", inaccurate_runaway());
}

#[test]
fn boxed_twins_still_solve() {
    for r in [10.0, 1e3, 1e6] {
        check_bounded_twin(&format!("QP r={r}"), redundant_row_qp(), r);
        check_bounded_twin(&format!("LP r={r}"), redundant_row_lp(), r);
        check_bounded_twin(&format!("C79 r={r}"), presolve_rounds_p(), r);
        check_bounded_twin(&format!("runaway r={r}"), inaccurate_runaway(), r);
    }
}

#[test]
fn presolved_breakdown_is_settled_on_the_original_problem() {
    let (p, d) = presolve_rounds_p();
    assert_ray(&p, &d);
    let s = presolved(&p);
    assert_eq!(s.status, QpStatus::DualInfeasible, "x = {:?}", s.x);
    assert_returned_ray("presolved", &p, &s.x);

    let mut session = ActiveSetSession::new(backend).with_presolve(true);
    // Twice: the second solve may reuse what the first left behind.
    for k in 0..2 {
        let s = session.solve(&p);
        assert_eq!(s.status, QpStatus::DualInfeasible, "session solve {k}");
        assert_returned_ray("session", &p, &s.x);
    }
}

/// `sol` as a failed solve that spent `iters`.
fn failed(p: &QpProblem, status: QpStatus, iters: usize) -> QpSolution {
    QpSolution {
        status,
        iters,
        ..active_set(p)
    }
}

/// When the re-solve must not run, and what it may spend when it does.
#[test]
fn resolve_is_limited_to_convex_breakdowns_and_the_remaining_budget() {
    use std::time::Duration;
    let (p, _) = presolve_rounds_p();
    let o = QpOptions {
        max_iter: 50,
        time_limit: Some(Duration::from_secs(10)),
        ..QpOptions::default()
    };
    let never = |_: &QpProblem, _: &QpOptions| -> QpSolution { panic!("must not re-solve") };
    let nf = QpStatus::NumericalFailure;
    let (psd, zero) = (HessianInertia::Psd, Duration::ZERO);
    for st in [
        QpStatus::Optimal,
        QpStatus::IterationLimit,
        QpStatus::TimeLimit,
    ] {
        let s = resolve_presolved_failure(&p, &o, psd, failed(&p, st, 1), zero, never);
        assert_eq!(s.status, st);
    }
    let ind = HessianInertia::Indefinite;
    resolve_presolved_failure(&p, &o, ind, failed(&p, nf, 1), zero, never);
    resolve_presolved_failure(&p, &o, psd, failed(&p, nf, 50), zero, never);
    let late = Duration::from_secs(11);
    resolve_presolved_failure(&p, &o, psd, failed(&p, nf, 1), late, never);

    // It gets the remainder, and both solves' iterations are reported. A
    // re-solve with no verdict leaves the original answer.
    for (status, want) in [
        (QpStatus::DualInfeasible, QpStatus::DualInfeasible),
        (QpStatus::IterationLimit, nf),
    ] {
        let spent = Duration::from_secs(4);
        let s = resolve_presolved_failure(&p, &o, psd, failed(&p, nf, 20), spent, |q, qo| {
            assert_eq!(qo.max_iter, 30);
            assert_eq!(qo.time_limit, Some(Duration::from_secs(6)));
            failed(q, status, 7)
        });
        assert_eq!((s.status, s.iters), (want, 27));
    }
}

/// The other branch of the cleaning projection: `min −x₀` over the wedge
/// `εx₀ ± x₁ ≤ 1`, which is bounded at `x₀ = 1/ε`. Its near-ray `(1, 0)` fits
/// inside the certificate's slack, and a duplicated equality row on two other
/// variables must not stop the cleaning from withdrawing it. The active set
/// called several of these unbounded.
#[test]
fn bounded_wedge_beside_a_redundant_row_is_not_unbounded() {
    for eps in [1e-7, 1e-8, 1e-9, 1e-10, 1e-12] {
        for dup in [false, true] {
            for two_sided in [false, true] {
                let a: &[&[f64]] = &[&[0., 0., 1., 1.], &[0., 0., 2., 2.]];
                let g: &[&[f64]] = &[&[eps, 1., 0., 0.], &[eps, -1., 0., 0.]];
                let (ma, mg) = (1 + dup as usize, 1 + two_sided as usize);
                let free = if two_sided { -INF } else { 0.0 };
                let p = QpProblem {
                    n: 4,
                    p_lower: vec![],
                    c: vec![-1., 0., 0., 0.],
                    a: rows(&a[..ma]),
                    b: vec![1., 2.][..ma].to_vec(),
                    g: rows(&g[..mg]),
                    h: vec![1.; mg],
                    lb: vec![free, free, 0., 0.],
                    ub: vec![INF; 4],
                };
                let name = format!("eps={eps:e} dup={dup} two_sided={two_sided}");
                let s = active_set(&p);
                assert_eq!(s.status, QpStatus::Optimal, "{name}: x = {:?}", s.x);
                assert!((s.x[0] * eps - 1.0).abs() < 1e-6, "{name}: x = {:?}", s.x);
                let i = ipm(&p);
                assert_ne!(i.status, QpStatus::DualInfeasible, "{name}: ipm");
            }
        }
    }
}
