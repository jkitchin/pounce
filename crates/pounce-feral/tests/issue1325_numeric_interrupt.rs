//! gh#1325: the wall-clock deadline stops a numeric factorization that is
//! already running (feral >= 0.26, feral#257).
//!
//! Before feral 0.26 the deadline reached only the symbolic analysis. Once
//! the numeric factorization started it ran to completion, so a solve whose
//! budget was shorter than one factorization overran by the whole
//! factorization: `telecomsp_metro`'s polish NLP returned after 9.9 s
//! against `max_wall_time=1`, all of it one 9.35 s factor.
//!
//! The matrix here is a 3-D 7-point Laplacian. Its pattern is sparse and
//! cheap to build, and nested dissection leaves dense separator fronts, so
//! the numeric phase is long and spent inside large fronts, which is the
//! case FERAL's panel-boundary polls exist for. The pattern is factored once
//! unarmed, so the analysis is cached and the armed call is all numeric
//! phase. The deadline is set to a tenth of a measured refactorization,
//! which keeps the test independent of the machine's speed.

use std::time::{Duration, Instant};

use pounce_common::types::Index;
use pounce_feral::{FeralConfig, FeralSolverInterface, factor_deadline};
use pounce_linsol::{ESymSolverStatus, SparseSymLinearSolverInterface};

/// 1-based lower-triangle triplets of the 7-point Laplacian on a `k^3` grid,
/// shifted to be positive definite.
fn laplacian_3d(k: usize) -> (usize, Vec<Index>, Vec<Index>, Vec<f64>) {
    let n = k * k * k;
    let id = |i: usize, j: usize, l: usize| (i * k + j) * k + l;
    let (mut irn, mut jcn, mut val) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..k {
        for j in 0..k {
            for l in 0..k {
                let c = id(i, j, l);
                irn.push(c as Index + 1);
                jcn.push(c as Index + 1);
                val.push(6.5);
                for nb in [
                    (i + 1 < k).then(|| id(i + 1, j, l)),
                    (j + 1 < k).then(|| id(i, j + 1, l)),
                    (l + 1 < k).then(|| id(i, j, l + 1)),
                ]
                .into_iter()
                .flatten()
                {
                    irn.push(nb as Index + 1);
                    jcn.push(c as Index + 1);
                    val.push(-1.0);
                }
            }
        }
    }
    (n, irn, jcn, val)
}

/// One factor-and-solve of the stored pattern; the status, the time it took
/// and the solution.
fn factor_and_solve(
    s: &mut FeralSolverInterface,
    n: usize,
    irn: &[Index],
    jcn: &[Index],
    val: &[f64],
) -> (ESymSolverStatus, Duration, Vec<f64>) {
    s.values_array_mut().copy_from_slice(val);
    let mut rhs: Vec<f64> = (0..n).map(|i| 1.0 + (i % 7) as f64).collect();
    let t0 = Instant::now();
    let status = s.multi_solve(true, irn, jcn, 1, &mut rhs, false, 0);
    (status, t0.elapsed(), rhs)
}

#[test]
fn a_running_numeric_factorization_stops_at_the_deadline() {
    let (n, irn, jcn, val) = laplacian_3d(36);
    let mut s = FeralSolverInterface::with_config(FeralConfig::default());
    assert_eq!(
        s.initialize_structure(n as Index, irn.len() as Index, &irn, &jcn),
        ESymSolverStatus::Success
    );
    // Cold: analysis plus numeric. Then warm, which is the numeric phase
    // alone on the cached analysis: the time the deadline is measured by.
    let (status, _, _) = factor_and_solve(&mut s, n, &irn, &jcn, &val);
    assert_eq!(status, ESymSolverStatus::Success);
    let (status, numeric, x_ref) = factor_and_solve(&mut s, n, &irn, &jcn, &val);
    assert_eq!(status, ESymSolverStatus::Success);
    let negevals = s.number_of_neg_evals();
    eprintln!("n = {n}: warm refactorization {numeric:?}");
    assert!(
        numeric >= Duration::from_millis(50),
        "the factorization ({numeric:?}) is too short to tell a stop from a finish"
    );

    // Armed with a tenth of that: the factorization is stopped, well before
    // it would have finished.
    let budget = numeric / 10;
    let (status, interrupted, _) = {
        let _g = factor_deadline(Some(Instant::now() + budget));
        factor_and_solve(&mut s, n, &irn, &jcn, &val)
    };
    eprintln!("deadline {budget:?}: returned after {interrupted:?}");
    assert_eq!(status, ESymSolverStatus::FatalError, "interrupted");
    assert!(
        interrupted < numeric / 2,
        "stopped after {interrupted:?}, against {numeric:?} for the whole factorization"
    );

    // The interrupt stored no factor and left the analysis cached: the next
    // unarmed call factors cleanly and gives the same answer, to the bit.
    let (status, _, x) = factor_and_solve(&mut s, n, &irn, &jcn, &val);
    assert_eq!(status, ESymSolverStatus::Success);
    assert_eq!(s.number_of_neg_evals(), negevals);
    assert!(
        x.iter()
            .zip(&x_ref)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "the factor after an interrupt differs from the one before"
    );
}
