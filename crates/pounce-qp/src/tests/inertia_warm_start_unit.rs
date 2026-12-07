//! The inertia-shift warm start (`deadline::last_inertia_rung`) on the paths
//! the 2×2 cases in `solver.rs` cannot reach: `SchurState::reset`'s copy of
//! the ladder, and the singular-unshifted guard that keeps the gh#1206 B6
//! rank probe at rung 1 on both ladders. Each case first leaves a rung in the
//! memory, then checks what the next ladder does with it; the memory is per
//! top-level scope, not per solver, so the priming solver is a separate one.

use crate::kkt::{KktTriplet, assemble_active_set_kkt};
use crate::options::QpOptions;
use crate::problem::{HessianInertia, QpProblem};
use crate::schur::SchurState;
use crate::solver::ParametricActiveSetSolver;
use crate::working_set::{ConsStatus, WorkingSet};
use pounce_common::types::{NLP_LOWER_BOUND_INF, NLP_UPPER_BOUND_INF};
use pounce_linalg::triplet::{GenTMatrix, GenTMatrixSpace, SymTMatrix, SymTMatrixSpace};

fn solver() -> ParametricActiveSetSolver {
    ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()))
}

fn n_factor(s: &ParametricActiveSetSolver) -> u64 {
    s.linsol_time_split().n_factor
}

/// The SQP step QPs' setting, with the rank probe on at every size (the
/// fixtures are far below `dual_shift_probe_min_dim`).
fn warm() -> QpOptions {
    QpOptions {
        inertia_warm_start: true,
        dual_shift_probe_min_dim: 0,
        ..QpOptions::default()
    }
}

/// `δ` is `1e-8 · factor^k` by repeated multiplication, not exactly a power.
fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12 * b.abs().max(1.0)
}

/// Leave a rung in the current scope's memory: factor `diag(1, −λ)` under
/// `opts`, which needs the first rung with `δ > λ`. Returns its cost.
fn prime(lambda: f64, opts: &QpOptions) -> u64 {
    let mut s = solver();
    let kkt = KktTriplet {
        dim: 2,
        irn: vec![1, 2],
        jcn: vec![1, 2],
        vals: vec![1.0, -lambda],
    };
    let mut rhs = vec![1.0, 1.0];
    s.factorize_with_inertia_control(kkt, &mut rhs, 0, 2, opts)
        .expect("a PD shift exists");
    n_factor(&s)
}

/// `min ½(x₁² − λx₂²)` over `x₁ = 0`, free variables: with the row active,
/// the reduced Hessian on `null(A) = span(e₂)` is `−λ`, so the Schur
/// reset's K_max needs the first rung with `δ > λ` (`λ < 0`: none).
fn indefinite_qp<R>(lambda: f64, f: impl FnOnce(&QpProblem) -> R) -> R {
    let mut h = SymTMatrix::new(SymTMatrixSpace::new(2, vec![1, 2], vec![1, 2]));
    h.set_values(&[1.0, -lambda]);
    let mut a = GenTMatrix::new(GenTMatrixSpace::new(1, 2, vec![1], vec![1]));
    a.set_values(&[1.0]);
    let (g, bl, bu) = ([0.0; 2], [0.0], [0.0]);
    let (xl, xu) = ([NLP_LOWER_BOUND_INF; 2], [NLP_UPPER_BOUND_INF; 2]);
    f(&QpProblem {
        n: 2,
        m: 1,
        h: &h,
        g: &g,
        a: &a,
        bl: &bl,
        bu: &bu,
        xl: &xl,
        xu: &xu,
        hessian_inertia: HessianInertia::Indefinite,
    })
}

/// One `SchurState::reset` of `indefinite_qp(λ)` with the row active: the
/// shift it settled on and the factorizations it spent.
fn schur_reset(lambda: f64, opts: &QpOptions) -> (f64, u64) {
    indefinite_qp(lambda, |qp| {
        let mut w = WorkingSet::cold(2, 1);
        w.constraints[0] = ConsStatus::Equality;
        let mut s = solver();
        let mut state = SchurState::new(2, 1);
        state
            .reset(&mut s.linsol, qp, &w, 1, opts)
            .expect("a PD shift exists");
        (state.shift(), n_factor(&s))
    })
}

/// `min ½‖x‖² − x₃` over `x₁ + x₂ + x₃ = 3` and `2x₁ + 2x₂ + 2x₃ = 6`
/// (dependent rows), as in `rank_probe_unit`; `h_diag` sets `H`'s diagonal.
fn dependent_rows_qp<R>(h_diag: [f64; 3], f: impl FnOnce(&QpProblem) -> R) -> R {
    let mut h = SymTMatrix::new(SymTMatrixSpace::new(3, vec![1, 2, 3], vec![1, 2, 3]));
    h.set_values(&h_diag);
    let mut a = GenTMatrix::new(GenTMatrixSpace::new(
        2,
        3,
        vec![1, 1, 1, 2, 2, 2],
        vec![1, 2, 3, 1, 2, 3],
    ));
    a.set_values(&[1.0, 1.0, 1.0, 2.0, 2.0, 2.0]);
    let g = [0.0, 0.0, -1.0];
    let (bl, bu) = ([3.0, 6.0], [3.0, 6.0]);
    let (xl, xu) = ([0.0; 3], [10.0; 3]);
    f(&QpProblem {
        n: 3,
        m: 2,
        h: &h,
        g: &g,
        a: &a,
        bl: &bl,
        bu: &bu,
        xl: &xl,
        xu: &xu,
        hessian_inertia: HessianInertia::Psd,
    })
}

/// The Schur reset warm-starts as the refactor ladder does: a repeat costs
/// the unshifted attempt and rungs 4 and 5 (3) instead of the climb (7), at
/// the bit-identical shift.
#[test]
fn a_repeated_schur_reset_starts_one_rung_below() {
    let opts = warm();
    let _scope = crate::deadline::enter(&opts);
    let (d1, n1) = schur_reset(1.0, &opts);
    assert!(close(d1, 100.0) && n1 == 7, "cold: {d1} {n1}");
    let (d2, n2) = schur_reset(1.0, &opts);
    assert!(d2.to_bits() == d1.to_bits() && n2 == 3, "warm: {d2} {n2}");
}

/// An unshifted success forgets the rung, on both ladders: the next
/// indefinite factor climbs from the bottom instead of starting next to a
/// shift a positive-definite stretch of the solve no longer needs.
#[test]
fn an_unshifted_success_clears_the_memory() {
    let opts = warm();
    let _scope = crate::deadline::enter(&opts);
    assert_eq!(schur_reset(1.0, &opts).1, 7);
    assert_eq!(schur_reset(-1.0, &opts), (0.0, 1), "PD: unshifted");
    let (d, n) = schur_reset(1e-5, &opts);
    assert!(close(d, 1e-4) && n == 4, "cold again: {d} {n}");

    // The refactor ladder, crossed with the Schur one in the same scope
    // (rung 2 is remembered from the line above, so this starts at rung 1).
    assert_eq!(schur_reset(1.0, &opts).1, 6);
    assert_eq!(prime(-1.0, &opts), 1, "PD: unshifted");
    assert_eq!(schur_reset(1.0, &opts).1, 7, "cold again");
}

/// A rung is a shift only together with its ladder. A ladder whose
/// `inertia_shift_factor` differs from the one that recorded the rung starts
/// cold rather than at the same index (which would be `δ = 1e-5` under factor
/// 10 for a rung found under factor 100: a matrix nobody needed).
#[test]
fn a_rung_is_reused_only_by_the_same_ladder() {
    let opts = warm();
    let tens = QpOptions {
        inertia_shift_factor: 10.0,
        ..warm()
    };
    let _scope = crate::deadline::enter(&opts);
    // λ = 0.5: rung 4 (δ = 1) under factor 100, rung 8 (δ ≈ 1) under 10.
    assert_eq!(prime(0.5, &opts), 6);
    assert_eq!(prime(0.5, &tens), 10, "other ladder: cold");
    assert_eq!(prime(0.5, &tens), 3, "its own rung: warm");
    assert_eq!(prime(0.5, &opts), 6, "and back: cold");
}

/// The singular-unshifted guard, on the branch where it changes the answer:
/// a structurally zero `H` column (one row pinned) is removed by the first
/// rung. With the guard the ladder starts there, at `δ = 1e-8`, whatever the
/// memory holds; without it, it would start at rung 4 and return `δ = 1`.
#[test]
fn a_singular_unshifted_factor_ignores_the_memory() {
    let opts = warm();
    let _scope = crate::deadline::enter(&opts);
    assert_eq!(prime(1.0, &opts), 7, "rung 5 remembered");
    dependent_rows_qp([1.0, 0.0, 0.0], |qp| {
        let kkt = assemble_active_set_kkt(qp, &[0], &[]);
        let mut s = solver();
        let mut rhs = vec![1.0; kkt.dim];
        let delta = s
            .factorize_with_inertia_control(kkt, &mut rhs, 1, 3, &opts)
            .unwrap();
        assert!(close(delta, 1e-8), "δ = {delta}");
        assert_eq!(n_factor(&s), 2, "unshifted, then the first rung");
    });
}

/// And the branch it exists for: dependent rows after a remembered rung
/// still reach the B6 probe at rung 1, on both ladders, for exactly the
/// three factorizations (unshifted, rung 0, the probe) of a cold scope.
#[test]
fn the_rank_probe_still_fires_after_a_remembered_rung() {
    let opts = warm();
    let _scope = crate::deadline::enter(&opts);
    assert_eq!(prime(1.0, &opts), 7, "rung 5 remembered");
    dependent_rows_qp([1.0; 3], |qp| {
        let kkt = assemble_active_set_kkt(qp, &[0, 1], &[]);
        let mut s = solver();
        let mut rhs = vec![1.0; kkt.dim];
        let err = s
            .factorize_with_inertia_control(kkt, &mut rhs, 2, 3, &opts)
            .unwrap_err();
        assert!(err.is_rank_deficient_working_set(), "{err}");
        assert_eq!(n_factor(&s), 3);

        let mut w = WorkingSet::cold(3, 2);
        w.constraints[0] = ConsStatus::Equality;
        w.constraints[1] = ConsStatus::Equality;
        let mut s = solver();
        let mut state = SchurState::new(3, 2);
        let err = state.reset(&mut s.linsol, qp, &w, 2, &opts).unwrap_err();
        assert!(err.is_rank_deficient_working_set(), "{err}");
        assert_eq!(n_factor(&s), 3);
    });
}
