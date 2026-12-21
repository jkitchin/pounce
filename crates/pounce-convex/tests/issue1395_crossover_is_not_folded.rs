//! gh#1395: with `QpOptions::crossover` the returned point is a vertex of the
//! problem the caller posed, presolved or not.
//!
//! The LP fold (gh#1246) lifts a class value to every member, so crossover on
//! the folded problem came back as a class average. Presolve now folds only
//! when no crossover follows, so both sides of that branch are tested here,
//! through each library route that presolves: `solve_presolved`,
//! `ConvexPresolveSession` and `solve_with_presolve`.
//! `a_vertex_survives_the_other_reductions` holds the other reductions to the
//! claim `presolve_for` makes for them.

use pounce_convex::presolve::{
    ImpliedBounds, PresolveOutcome, PresolveStats, presolve_for, solve_with_presolve,
};
use pounce_convex::{
    ActiveSetOverrides, ConvexPresolveSession, QpOptions, QpProblem, QpStatus, Triplet,
    solve_presolved, solve_qp_active_set, solve_qp_ipm,
};
use pounce_feral::FeralSolverInterface;
use pounce_linsol::SparseSymLinearSolverInterface;

fn backend() -> Box<dyn SparseSymLinearSolverInterface> {
    Box::new(FeralSolverInterface::new())
}

fn opts(crossover: bool) -> QpOptions {
    QpOptions {
        crossover,
        ..QpOptions::default()
    }
}

/// The issue's model: min Σx over `n` identical columns in `[0, 1]`, Σx ≥ 1.
fn identical_columns(n: usize) -> QpProblem {
    QpProblem {
        n,
        p_lower: vec![],
        c: vec![1.0; n],
        a: vec![],
        b: vec![],
        g: (0..n).map(|j| Triplet::new(0, j, -1.0)).collect(),
        h: vec![-1.0],
        lb: vec![0.0; n],
        ub: vec![1.0; n],
    }
}

/// Rank of the constraints active at `x`; `x` is a vertex iff it is `n`.
fn active_rank(p: &QpProblem, x: &[f64]) -> usize {
    const TOL: f64 = 1e-7;
    let dense = |t: &[Triplet], m: usize| {
        let mut rows = vec![vec![0.0; p.n]; m];
        for e in t {
            rows[e.row][e.col] += e.val;
        }
        rows
    };
    let mut active = dense(&p.a, p.b.len());
    for (row, h) in dense(&p.g, p.h.len()).into_iter().zip(&p.h) {
        let lhs: f64 = row.iter().zip(x).map(|(a, x)| a * x).sum();
        if (lhs - h).abs() <= TOL {
            active.push(row);
        }
    }
    for j in 0..p.n {
        if (x[j] - p.lb[j]).abs() <= TOL || (x[j] - p.ub[j]).abs() <= TOL {
            let mut e = vec![0.0; p.n];
            e[j] = 1.0;
            active.push(e);
        }
    }
    let mut rank = 0;
    for col in 0..p.n {
        let Some(piv) = (rank..active.len())
            .max_by(|&a, &b| active[a][col].abs().total_cmp(&active[b][col].abs()))
            .filter(|&r| active[r][col].abs() > 1e-9)
        else {
            continue;
        };
        active.swap(rank, piv);
        let pivot = active[rank].clone();
        for row in &mut active[rank + 1..] {
            let f = row[col] / pivot[col];
            for (a, b) in row.iter_mut().zip(&pivot) {
                *a -= f * b;
            }
        }
        rank += 1;
    }
    rank
}

fn stats(p: &QpProblem, o: &QpOptions) -> PresolveStats {
    match presolve_for(p, None, ImpliedBounds::Drop, o) {
        PresolveOutcome::Reduced(ps) => ps.stats(),
        _ => panic!("expected a reduction"),
    }
}

#[test]
fn presolve_folds_only_without_crossover() {
    let p = identical_columns(10);
    assert_eq!(stats(&p, &opts(false)).folded_cols, 9);
    assert_eq!(stats(&p, &opts(true)).folded_cols, 0);
}

#[test]
fn presolved_crossover_returns_a_vertex() {
    let p = identical_columns(10);
    let (sol, report) = solve_presolved(&p, &opts(true), |q, o| solve_qp_ipm(q, o, backend));
    assert_eq!(sol.status, QpStatus::Optimal);
    assert_eq!(report.stats.expect("presolve ran").folded_cols, 0);
    assert!((sol.obj - 1.0).abs() < 1e-9, "obj {}", sol.obj);
    assert_eq!(active_rank(&p, &sol.x), p.n, "not a vertex: {:?}", sol.x);

    // Without crossover the fold still runs, and averages.
    let (sol, report) = solve_presolved(&p, &opts(false), |q, o| solve_qp_ipm(q, o, backend));
    assert_eq!(report.stats.expect("presolve ran").folded_cols, 9);
    assert!(sol.x.iter().all(|x| (x - 0.1).abs() < 1e-6), "{:?}", sol.x);
}

/// The session keeps its transform between solves of the same data, so a
/// folded one must not serve a crossover solve, in either order.
#[test]
fn a_session_rebuilds_when_crossover_changes() {
    let p = identical_columns(10);
    let mut session = ConvexPresolveSession::new();
    let mut solve = |crossover, reused| {
        let sol = session.solve(&p, None, &opts(crossover), backend);
        assert_eq!(sol.status, QpStatus::Optimal);
        assert_eq!(session.last_reused_transform(), reused);
        active_rank(&p, &sol.x) == p.n
    };
    assert!(!solve(false, false));
    assert!(solve(true, false), "a folded transform served crossover");
    assert!(solve(true, true));
    assert!(!solve(false, false));
}

/// Small integer LPs with repeated columns and rows, an equality, and mixed
/// boxes, so that the remaining reductions fire. Each is feasible by
/// construction and bounded by its box.
#[test]
fn a_vertex_survives_the_other_reductions() {
    let mut seed = 0x1395_u64;
    let mut draw = move |k: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) % k
    };
    let mut reduced = 0;
    let mut would_fold = 0;
    for case in 0..300 {
        let n = 4 + draw(6) as usize;
        let m = 2 + draw(4) as usize;
        let ub: Vec<f64> = (0..n).map(|_| 1.0 + draw(4) as f64).collect();
        let x0: Vec<f64> = ub.iter().map(|u| draw(*u as u64 + 1) as f64).collect();
        let mut p = QpProblem {
            n,
            p_lower: vec![],
            c: (0..n).map(|_| draw(5) as f64 - 2.0).collect(),
            a: vec![],
            b: vec![],
            g: vec![],
            h: vec![],
            lb: vec![0.0; n],
            ub,
        };
        let row = |draw: &mut dyn FnMut(u64) -> u64| -> Vec<f64> {
            (0..n)
                .map(|_| [0.0, 0.0, 1.0, -1.0, 2.0][draw(5) as usize])
                .collect()
        };
        let at = |r: &[f64]| r.iter().zip(&x0).map(|(a, x)| a * x).sum::<f64>();
        for i in 0..m {
            let r = row(&mut draw);
            p.h.push(at(&r) + draw(3) as f64);
            p.g.extend(
                (0..n)
                    .filter(|&j| r[j] != 0.0)
                    .map(|j| Triplet::new(i, j, r[j])),
            );
        }
        let r = row(&mut draw);
        if r.iter().any(|v| *v != 0.0) {
            p.b.push(at(&r));
            p.a.extend(
                (0..n)
                    .filter(|&j| r[j] != 0.0)
                    .map(|j| Triplet::new(0, j, r[j])),
            );
        }

        let plain = solve_qp_ipm(&p, &opts(true), backend);
        let (sol, _) = solve_presolved(&p, &opts(true), |q, o| {
            reduced += usize::from(q.n < p.n);
            solve_qp_ipm(q, o, backend)
        });
        would_fold += usize::from(stats(&p, &opts(false)).folded_cols > 0);
        assert_eq!(sol.status, QpStatus::Optimal, "case {case}");
        assert!((sol.obj - plain.obj).abs() < 1e-6, "case {case}");
        assert_eq!(
            active_rank(&p, &sol.x),
            n,
            "case {case}: not a vertex: {:?} of {p:?}",
            sol.x
        );
    }
    // The sample must reach both what is claimed and what was broken.
    assert!(reduced >= 100, "only {reduced} cases lost a column");
    assert!(would_fold >= 5, "only {would_fold} cases would fold");
}

/// `solve_with_presolve` cannot see the closure's options, so it must not
/// fold for any of them.
#[test]
fn the_closure_wrapper_returns_a_vertex_under_crossover() {
    let p = identical_columns(10);
    let mut reduced_n = 0;
    let sol = solve_with_presolve(&p, |q| {
        reduced_n = q.n;
        solve_qp_ipm(q, &opts(true), backend)
    });
    assert_eq!(sol.status, QpStatus::Optimal);
    assert_eq!(reduced_n, p.n, "the LP was folded");
    assert!((sol.obj - 1.0).abs() < 1e-9, "obj {}", sol.obj);
    assert_eq!(active_rank(&p, &sol.x), p.n, "not a vertex: {:?}", sol.x);
}

/// The same wrapper around the active-set engine, whose answer is also a
/// vertex that a fold would average.
#[test]
fn the_closure_wrapper_returns_a_vertex_from_the_active_set_engine() {
    let p = identical_columns(10);
    let mut factory = backend;
    let sol = solve_with_presolve(&p, |q| {
        solve_qp_active_set(
            q,
            &opts(false),
            &ActiveSetOverrides::default(),
            &mut factory,
        )
    });
    assert_eq!(sol.status, QpStatus::Optimal);
    assert_eq!(active_rank(&p, &sol.x), p.n, "not a vertex: {:?}", sol.x);
}
