//! Adversary cross-check: `solve_with_presolve` no longer folds LPs (PR #1415, gh#1395).
//! Family: lp   Class: degenerate LP (identical / scaled-duplicate columns,
//! fixed variable, singleton equality row) through the Rust-only
//! `pounce_convex::presolve::solve_with_presolve`.
//!
//! Known answers (derived by hand; linprog cross-check in the .org report):
//!   P1: min sum x_j, sum x_j >= 1, x >= 0, ten identical columns -> obj 1,
//!       every vertex has exactly one x_j = 1.
//!   P2: see the report; obj 4.5, the tie among x0, x1, x2 (cost 2 per unit
//!       of row-0 coverage) means a vertex has exactly one of them nonzero.
//!
//! Checks per engine (IPM, IPM + crossover, active set):
//!   * status Optimal and objective vs the known value;
//!   * KKT of the returned (x, y, z, z_lb, z_ub) against the ORIGINAL data:
//!     c + A^T y + G^T z - z_lb + z_ub = 0, z >= 0, primal feasibility,
//!     complementarity;
//!   * vertex structure where a vertex is promised (crossover, active set).
//!
//! Run: cargo run --release --manifest-path adversary/runs/2026-12-22_rust_harness/Cargo.toml

use pounce_convex::presolve::solve_with_presolve;
use pounce_convex::{solve_qp_active_set, solve_qp_ipm, QpOptions, QpProblem, QpSolution, QpStatus, Triplet};
use pounce_feral::FeralSolverInterface;
use pounce_linsol::SparseSymLinearSolverInterface;
use pounce_qp::ActiveSetOverrides;

fn backend() -> Box<dyn SparseSymLinearSolverInterface> {
    Box::new(FeralSolverInterface::new())
}

fn matvec_t(t: &[Triplet], v: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n];
    for e in t {
        out[e.col] += e.val * v[e.row];
    }
    out
}

fn matvec(t: &[Triplet], x: &[f64], m: usize) -> Vec<f64> {
    let mut out = vec![0.0; m];
    for e in t {
        out[e.row] += e.val * x[e.col];
    }
    out
}

struct Check {
    stat: f64,
    feas: f64,
    comp: f64,
    dual_sign: f64,
}

fn kkt(p: &QpProblem, s: &QpSolution) -> Check {
    let n = p.n;
    let aty = matvec_t(&p.a, &s.y, n);
    let gtz = matvec_t(&p.g, &s.z, n);
    let mut stat: f64 = 0.0;
    for j in 0..n {
        let r = p.c[j] + aty[j] + gtz[j] - s.z_lb[j] + s.z_ub[j];
        stat = stat.max(r.abs());
    }
    let ax = matvec(&p.a, &s.x, p.b.len());
    let gx = matvec(&p.g, &s.x, p.h.len());
    let mut feas: f64 = 0.0;
    for i in 0..p.b.len() {
        feas = feas.max((ax[i] - p.b[i]).abs());
    }
    let mut comp: f64 = 0.0;
    for i in 0..p.h.len() {
        feas = feas.max(gx[i] - p.h[i]);
        comp = comp.max((s.z[i] * (p.h[i] - gx[i])).abs());
    }
    for j in 0..n {
        let lb = if p.lb.is_empty() { f64::NEG_INFINITY } else { p.lb[j] };
        let ub = if p.ub.is_empty() { f64::INFINITY } else { p.ub[j] };
        feas = feas.max(lb - s.x[j]).max(s.x[j] - ub);
        if lb.is_finite() && lb < ub {
            comp = comp.max((s.z_lb[j] * (s.x[j] - lb)).abs());
        }
        if ub.is_finite() && lb < ub {
            comp = comp.max((s.z_ub[j] * (ub - s.x[j])).abs());
        }
    }
    let mut dual_sign: f64 = 0.0;
    for v in s.z.iter().chain(&s.z_lb).chain(&s.z_ub) {
        dual_sign = dual_sign.max(-v);
    }
    Check { stat, feas, comp, dual_sign }
}

fn p1() -> QpProblem {
    let n = 10;
    QpProblem {
        n,
        p_lower: vec![],
        c: vec![1.0; n],
        a: vec![],
        b: vec![],
        g: (0..n).map(|j| Triplet::new(0, j, -1.0)).collect(),
        h: vec![-1.0],
        lb: vec![0.0; n],
        ub: vec![],
    }
}

fn p2() -> QpProblem {
    // x0, x1 identical (c=2); x2 = 2x the x0 column (c=4); x3 (c=1);
    // x4 fixed by lb=ub=1.5 (c=1); x5 fixed by a singleton equality x5=2
    // (c=-1); x6 (c=3).
    // r0: -(x0 + x1 + 2 x2 + x3 + x4 + x6) <= -5
    // r1:  x3 + x5 <= 4
    let inf = f64::INFINITY;
    QpProblem {
        n: 7,
        p_lower: vec![],
        c: vec![2.0, 2.0, 4.0, 1.0, 1.0, -1.0, 3.0],
        a: vec![Triplet::new(0, 5, 1.0)],
        b: vec![2.0],
        g: vec![
            Triplet::new(0, 0, -1.0),
            Triplet::new(0, 1, -1.0),
            Triplet::new(0, 2, -2.0),
            Triplet::new(0, 3, -1.0),
            Triplet::new(0, 4, -1.0),
            Triplet::new(0, 6, -1.0),
            Triplet::new(1, 3, 1.0),
            Triplet::new(1, 5, 1.0),
        ],
        h: vec![-5.0, 4.0],
        lb: vec![0.0, 0.0, 0.0, 0.0, 1.5, 0.0, 0.0],
        ub: vec![10.0, 10.0, 10.0, 10.0, 1.5, 5.0, inf],
    }
}

fn main() {
    let cases: Vec<(&str, QpProblem, f64, Vec<usize>)> = vec![
        ("P1 ten identical columns", p1(), 1.0, (0..10).collect()),
        ("P2 dup/scaled-dup + fixed + singleton eq", p2(), 4.5, vec![0, 1, 2]),
    ];
    let mut all_ok = true;
    for (name, prob, known, tie) in &cases {
        println!("=== {name} (known obj {known}) ===");
        let engines: Vec<(&str, bool)> = vec![("ipm", false), ("ipm+crossover", true), ("active-set", true)];
        for (eng, vertex_promised) in engines {
            let sol = match eng {
                "ipm" => solve_with_presolve(prob, |p| solve_qp_ipm(p, &QpOptions::default(), backend)),
                "ipm+crossover" => solve_with_presolve(prob, |p| {
                    let o = QpOptions { crossover: true, ..QpOptions::default() };
                    solve_qp_ipm(p, &o, backend)
                }),
                _ => solve_with_presolve(prob, |p| {
                    let mut mk = backend;
                    solve_qp_active_set(p, &QpOptions::default(), &ActiveSetOverrides::default(), &mut mk)
                }),
            };
            let k = kkt(prob, &sol);
            let obj_err = (sol.obj - known).abs() / known.abs().max(1.0);
            let nz = tie.iter().filter(|&&j| sol.x[j].abs() > 1e-7).count();
            let ok_status = sol.status == QpStatus::Optimal;
            let ok_kkt = k.stat < 1e-6 && k.feas < 1e-6 && k.comp < 1e-6 && k.dual_sign < 1e-8;
            let ok_vertex = !vertex_promised || nz == 1;
            let ok = ok_status && obj_err < 1e-6 && ok_kkt && ok_vertex;
            all_ok &= ok;
            println!(
                "{eng:<14} status={:?} obj={:.10} obj_err={obj_err:.1e} stat={:.1e} feas={:.1e} comp={:.1e} negdual={:.1e} tie_nonzeros={nz} x={:?} y={:?} z={:?} -> {}",
                sol.status, sol.obj, k.stat, k.feas, k.comp, k.dual_sign,
                sol.x.iter().map(|v| (v * 1e6).round() / 1e6).collect::<Vec<_>>(),
                sol.y, sol.z,
                if ok { "ok" } else { "FAIL" }
            );
        }
    }
    println!("{}", if all_ok { "VERDICT: PASS" } else { "VERDICT: FAIL" });
}
