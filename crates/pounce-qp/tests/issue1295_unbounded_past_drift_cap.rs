//! gh#1295: two ways the active-set loop mishandled a QP whose Hessian is
//! negative definite on the working set's null space. Both QPs are step QPs
//! the active-set SQP posed on the issue's model family (`Σ exp(aᵢxᵢ) − bᵀx`
//! on `‖x‖² = R²` with `x₀x₁ ≥ −1`), dumped from the solve that failed.
//!
//! * **The drift cap hid the certificate.** `drift_step_cap` (gh#974) shortens
//!   a long step so the active rows do not drift along it. It shortened the
//!   model's *infinite* cap too, to `feas_tol / ‖A_W p‖`, whenever the
//!   direction carried round-off residual on its active rows. The F2(b)
//!   recession-ray certificate needs `α = ∞`, so it never fired. The loop
//!   took steps of up to 2.7e8 along a direction the model falls along
//!   forever, ending `MaxIter` after 201 refactors at `‖x‖ ≈ 1e11`.
//! * **An overflowed direction read as stationary.** With
//!   `certify_recession_ray = false` the loop takes δ-shifted proximal steps
//!   instead. Where δ is below `|λ_min|`, they grow geometrically until they
//!   overflow, and `‖p‖∞ = fold(0.0, f64::max)` reads a `NaN` direction as
//!   0, i.e. KKT-stationary. The QP returned `Optimal` at a non-finite `x`,
//!   and the SQP took it.

use pounce_linalg::triplet::{GenTMatrix, GenTMatrixSpace, SymTMatrix, SymTMatrixSpace};
use pounce_qp::{
    HessianInertia, ParametricActiveSetSolver, QpOptions, QpProblem, QpSolution, QpSolver, QpStatus,
};
use std::rc::Rc;

const INF: f64 = 1e19;

fn new_solver() -> ParametricActiveSetSolver {
    ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new()))
}

/// A 4-variable step QP: `H` diagonal plus a `(2,1)` entry, and two rows,
/// an equality (the circle) and a lower-bounded inequality (`x₀x₁ ≥ −1`),
/// each linearized at the SQP iterate.
struct StepQp {
    h: SymTMatrix,
    a: GenTMatrix,
    g: [f64; 4],
    bl: [f64; 2],
    bu: [f64; 2],
}

impl StepQp {
    fn new(h: [f64; 5], a: [f64; 6], g: [f64; 4], eq: f64, ineq_lo: f64) -> Self {
        let hs = SymTMatrixSpace::new(4, vec![1, 2, 2, 3, 4], vec![1, 1, 2, 3, 4]);
        let mut hm = SymTMatrix::new(Rc::clone(&hs));
        hm.set_values(&h);
        let a_s = GenTMatrixSpace::new(2, 4, vec![1, 1, 1, 1, 2, 2], vec![1, 2, 3, 4, 1, 2]);
        let mut am = GenTMatrix::new(a_s);
        am.set_values(&a);
        Self {
            h: hm,
            a: am,
            g,
            bl: [eq, ineq_lo],
            bu: [eq, INF],
        }
    }

    fn solve(&self, certify: bool, tol: f64) -> QpSolution {
        let xl = [-INF; 4];
        let xu = [INF; 4];
        let qp = QpProblem {
            n: 4,
            m: 2,
            h: &self.h,
            g: &self.g,
            a: &self.a,
            bl: &self.bl,
            bu: &self.bu,
            xl: &xl,
            xu: &xu,
            hessian_inertia: HessianInertia::Indefinite,
        };
        let opts = QpOptions {
            feas_tol: tol,
            opt_tol: tol,
            certify_recession_ray: certify,
            ..QpOptions::default()
        };
        new_solver().solve(&qp, None, &opts).expect("solve")
    }
}

/// `∇²L` negative definite (eigenvalues all below zero): once both rows are
/// active the null space is two-dimensional and the model falls along it
/// without bound.
fn negdef_qp() -> StepQp {
    StepQp::new(
        [
            -1.245_144_191_567_421_7,
            -0.148_129_072_024_127_87,
            -0.714_474_605_745_759_4,
            -3.292_099_073_957_821_5,
            -1.783_547_246_897_817_3,
        ],
        [
            0.884_896_776_781_642_2,
            0.003_574_839_241_100_802_3,
            -1.691_704_288_817_295,
            -0.396_981_895_303_732_73,
            0.001_787_419_620_550_401_2,
            0.442_448_388_390_821_1,
        ],
        [
            1.781_725_207_249_408_5,
            0.907_723_888_735_300_5,
            0.338_165_450_410_724_5,
            0.556_786_154_530_762_4,
        ],
        0.794_681_536_305_755_3,
        -1.000_790_840_930_490_6,
    )
}

/// Negative semi-definite apart from a near-zero `H₄₄`; the equality row
/// alone leaves a three-dimensional null space with negative curvature.
fn overflow_qp() -> StepQp {
    StepQp::new(
        [
            -0.931_916_137_584_977_2,
            0.0,
            -1.515_383_031_645_644_5,
            -0.731_893_930_199_490_7,
            -0.009_500_141_730_716_56,
        ],
        [
            -1.777_306_991_096_580_2,
            -5.536_756_798_790_122,
            0.818_262_868_011_811_8,
            1.739_022_990_367_435_2,
            -2.768_378_399_395_061,
            -0.888_653_495_548_290_1,
        ],
        [
            0.287_208_078_718_623_14,
            -0.008_237_520_164_158_435,
            0.826_475_512_647_724_1,
            1.311_556_315_257_323_7,
        ],
        -8.816_090_457_541_632,
        -3.460_129_141_622_801_3,
    )
}

fn x_finite(sol: &QpSolution) -> bool {
    sol.x.iter().all(|v| v.is_finite())
}

#[test]
fn a_negative_definite_null_space_is_certified_unbounded() {
    // `main`: `MaxIter`, 201 refactors, `x ≈ (−1.1e11, 4.3e8, −7.2e10, 7.1e10)`.
    let sol = negdef_qp().solve(true, 3.292_099_073_957_822e-9);
    assert_eq!(sol.status, QpStatus::Unbounded, "x = {:?}", sol.x);
    assert!(
        sol.stats.n_refactor <= 10,
        "{} refactors: the certificate should fire on the first unblocked step",
        sol.stats.n_refactor
    );
    let ray = sol
        .unbounded_ray
        .as_ref()
        .expect("an Unbounded verdict carries its ray");
    assert!(ray.iter().all(|v| v.is_finite()) && ray.iter().any(|&v| v != 0.0));
    assert!(x_finite(&sol));
}

#[test]
fn the_same_model_is_certified_from_the_other_fixture() {
    // A second QP of the same shape, which `main` certified correctly: the
    // fix must not cost the certificate where it already fired.
    let sol = overflow_qp().solve(true, 1.515_383_031_645_644_7e-9);
    assert_eq!(sol.status, QpStatus::Unbounded, "x = {:?}", sol.x);
}

#[test]
fn an_overflowed_proximal_iteration_is_not_reported_optimal() {
    // `main`: `Optimal` at `x = [inf, …]`. The proximal steps on this QP
    // grow by ~100× per iteration, so there is no finite point to return;
    // the honest answer is a breakdown status, and it must not claim
    // optimality.
    let sol = overflow_qp().solve(false, 1.515_383_031_645_644_7e-9);
    assert_ne!(sol.status, QpStatus::Optimal, "x = {:?}", sol.x);
    assert!(
        matches!(sol.status, QpStatus::NumericalError | QpStatus::MaxIter),
        "status {:?}",
        sol.status
    );
}

#[test]
fn every_optimal_answer_from_the_proximal_path_is_finite() {
    // The negative-definite QP under `certify_recession_ray = false`: the
    // α = ∞ that the fix restores is clamped to the unit proximal step, so
    // whatever this ends with, an `Optimal` verdict must sit at a finite x.
    let sol = negdef_qp().solve(false, 3.292_099_073_957_822e-9);
    if sol.status == QpStatus::Optimal {
        assert!(x_finite(&sol), "Optimal at x = {:?}", sol.x);
    }
}
