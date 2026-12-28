//! `with_stop_check` ends every kind of convex solve from outside, on the thread
//! of the caller and on those of a parallel batch, and nothing beyond its scope.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use pounce_convex::{
    ActiveSetOverrides, ConeSpec, QpFactorization, QpOptions, QpProblem, QpSolution, QpStatus,
    QpWarmStart, StopCheck, Triplet, solve_qp_active_set, solve_qp_batch, solve_qp_batch_parallel,
    solve_qp_batch_parallel_warm, solve_qp_ipm, solve_qp_multi_rhs_parallel, solve_socp_ipm,
    with_stop_check,
};
use pounce_feral::FeralSolverInterface;
use pounce_linsol::SparseSymLinearSolverInterface;

fn backend() -> Box<dyn SparseSymLinearSolverInterface> {
    Box::new(FeralSolverInterface::serial())
}

/// `min ‖x‖² + c'x  s.t.  Σx >= 1, 0 <= x <= 1`; `scale` varies `c`.
fn qp(scale: f64) -> QpProblem {
    let n = 12;
    QpProblem {
        n,
        p_lower: (0..n).map(|i| Triplet::new(i, i, 2.0)).collect(),
        c: (0..n).map(|i| scale * (i as f64 - 5.0) / 7.0).collect(),
        a: vec![],
        b: vec![],
        g: (0..n).map(|j| Triplet::new(0, j, -1.0)).collect(),
        h: vec![-1.0],
        lb: vec![0.0; n],
        ub: vec![1.0; n],
    }
}

/// `min x0 + x1  s.t.  ‖(x0, x1)‖ <= 1`.
fn socp() -> (QpProblem, Vec<ConeSpec>) {
    let prob = QpProblem {
        n: 2,
        p_lower: vec![],
        c: vec![1.0, 1.0],
        a: vec![],
        b: vec![],
        g: vec![Triplet::new(1, 0, -1.0), Triplet::new(2, 1, -1.0)],
        h: vec![1.0, 0.0, 0.0],
        lb: vec![f64::NEG_INFINITY; 2],
        ub: vec![f64::INFINITY; 2],
    };
    (prob, vec![ConeSpec::SecondOrder(3)])
}

/// Every entry point on small models, by name.
fn every_solve() -> Vec<(&'static str, Vec<QpSolution>)> {
    let o = QpOptions::default();
    let probs: Vec<QpProblem> = (1..=8).map(|k| qp(k as f64)).collect();
    let warms: Vec<QpWarmStart> = probs
        .iter()
        .map(|p| {
            let m = p.h.len();
            QpWarmStart {
                x: vec![0.5; p.n],
                y: vec![],
                z: vec![0.1; m],
                z_lb: vec![0.1; p.n],
                z_ub: vec![0.1; p.n],
            }
        })
        .collect();
    let cs: Vec<Vec<f64>> = probs.iter().map(|p| p.c.clone()).collect();
    let (conic, cones) = socp();
    let mut factored = QpFactorization::build(&probs[0], &o, backend).expect("factors");
    vec![
        ("ipm", vec![solve_qp_ipm(&probs[0], &o, backend)]),
        (
            "active set",
            vec![solve_qp_active_set(
                &probs[0],
                &o,
                &ActiveSetOverrides::default(),
                &mut backend,
            )],
        ),
        ("conic", vec![solve_socp_ipm(&conic, &cones, &o, backend)]),
        ("factorization", vec![factored.solve(&probs[0])]),
        ("batch", solve_qp_batch(&probs, &o, backend)),
        (
            "parallel batch",
            solve_qp_batch_parallel(&probs, &o, backend),
        ),
        (
            "warm parallel batch",
            solve_qp_batch_parallel_warm(&probs, &warms, &o, backend),
        ),
        (
            "parallel right-hand sides",
            solve_qp_multi_rhs_parallel(&probs[0], &cs, &o, backend),
        ),
    ]
}

#[test]
fn a_check_that_never_stops_changes_nothing() {
    let asked = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&asked);
    let check: StopCheck = Arc::new(move || {
        count.fetch_add(1, Ordering::Relaxed);
        false
    });
    let plain = every_solve();
    let checked = with_stop_check(Some(check), every_solve);
    assert!(asked.load(Ordering::Relaxed) > plain.len());
    for ((name, a), (_, b)) in plain.iter().zip(&checked) {
        for (a, b) in a.iter().zip(b) {
            assert_eq!(a.status, QpStatus::Optimal, "{name}");
            assert_eq!((b.status, b.iters), (a.status, a.iters), "{name}");
            assert_eq!(b.x, a.x, "{name}");
        }
    }
}

#[test]
fn a_check_ends_every_solve_in_its_scope_only() {
    let stopped = with_stop_check(Some(Arc::new(|| true)), || {
        let stopped = every_solve();
        // An inner scope is its own.
        let inner = with_stop_check(None, || {
            solve_qp_ipm(&qp(1.0), &QpOptions::default(), backend)
        });
        assert_eq!(inner.status, QpStatus::Optimal);
        stopped
    });
    for (name, sols) in stopped {
        for sol in sols {
            assert_eq!(sol.status, QpStatus::TimeLimit, "{name}");
        }
    }
    for (name, sols) in every_solve() {
        for sol in sols {
            assert_eq!(sol.status, QpStatus::Optimal, "{name} after the scope");
        }
    }
}

/// The check can turn at any time; the solve must then stop, not go on to a
/// fallback, and never panic. Runs the engines with a check that turns after the
/// `k`-th time it is asked.
#[test]
fn a_check_that_turns_during_a_solve_ends_it() {
    let o = QpOptions::default();
    let prob = qp(3.0);
    type Solve<'a> = Box<dyn Fn() -> QpSolution + 'a>;
    let (conic, cones) = socp();
    let solves: [(&str, Solve); 3] = [
        ("ipm", Box::new(|| solve_qp_ipm(&prob, &o, backend))),
        (
            "active set",
            Box::new(|| {
                solve_qp_active_set(&prob, &o, &ActiveSetOverrides::default(), &mut backend)
            }),
        ),
        (
            "conic",
            Box::new(|| solve_socp_ipm(&conic, &cones, &o, backend)),
        ),
    ];
    for (name, solve) in &solves {
        let mut cut = 0;
        for k in 0..400 {
            let asked = Arc::new(AtomicUsize::new(0));
            let count = Arc::clone(&asked);
            let check: StopCheck = Arc::new(move || count.fetch_add(1, Ordering::Relaxed) >= k);
            let sol = with_stop_check(Some(check), solve);
            if asked.load(Ordering::Relaxed) <= k {
                assert_eq!(sol.status, QpStatus::Optimal, "{name}: not stopped");
                break;
            }
            // Asked again after it turned only a bounded number of times.
            let after = asked.load(Ordering::Relaxed) - k;
            assert!(after < 60, "{name}: asked {after} times after stop {k}");
            cut += 1;
        }
        assert!(cut > 3, "{name}: the check turned during {cut} solves only");
    }
}
