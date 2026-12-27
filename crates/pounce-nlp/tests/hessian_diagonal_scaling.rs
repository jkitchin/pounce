//! The automatic Hessian-diagonal scaling decision (gh#1405).
//!
//! `hessian_diagonal_scaling` branches on the span of the objective Hessian
//! diagonal over the free variables, on whether a small reading survives a
//! second point, on whether the smallest curvature is below `tol`, on
//! fixed variables, on a declared-constant Hessian, and on whether a Hessian
//! exists at all. Each branch has its own model here: a fixture that always fires says
//! nothing about the ones that must not.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use pounce_common::types::Number;
use pounce_nlp::scaling_tnlp::{
    HESSIAN_DIAG_OBJ_TARGET, curvature_units, hessian_diagonal_scaling, wrap_with_factors,
};
use pounce_nlp::seeded_tnlp::SeededTnlp;
use pounce_nlp::tnlp::{
    BoundsInfo, IndexStyle, IpoptCq, IpoptData, NlpInfo, Solution, SparsityRequest, StartingPoint,
    TNLP,
};
use pounce_nlp::tnlp_adapter::{DEFAULT_NLP_LOWER_BOUND_INF, DEFAULT_NLP_UPPER_BOUND_INF};

/// `min 1e3·(x₀−1)² + ½·s·(x₁² − 1.05·x₂²) + q·x₁⁴` over `[−2, 2]³`,
/// from `(0, x1_start, 0)`: the gh#1405 model, with an optional quartic
/// whose curvature `12·q·x₁²` vanishes at `x₁ = 0`.
struct Mix {
    s: Number,
    q: Number,
    x1_start: Number,
    fix_small: bool,
    has_hessian: bool,
    /// Hessian value evaluations made, shared so a test can read it after
    /// the TNLP has moved into an `Rc`.
    h_values: Rc<Cell<usize>>,
}

impl Mix {
    fn issue(s: Number) -> Self {
        Mix {
            s,
            q: 0.0,
            x1_start: 0.5,
            fix_small: false,
            has_hessian: true,
            h_values: Rc::new(Cell::new(0)),
        }
    }
}

impl TNLP for Mix {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        Some(NlpInfo {
            n: 3,
            m: 0,
            nnz_jac_g: 0,
            nnz_h_lag: if self.has_hessian { 3 } else { 0 },
            index_style: IndexStyle::C,
        })
    }
    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        b.x_l.fill(-2.0);
        b.x_u.fill(2.0);
        if self.fix_small {
            b.x_l[1] = self.x1_start;
            b.x_u[1] = self.x1_start;
            b.x_l[2] = 0.0;
            b.x_u[2] = 0.0;
        }
        true
    }
    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        sp.x.copy_from_slice(&[0.0, self.x1_start, 0.0]);
        true
    }
    fn eval_f(&mut self, x: &[Number], _: bool) -> Option<Number> {
        Some(
            1e3 * (x[0] - 1.0).powi(2)
                + 0.5 * self.s * (x[1] * x[1] - 1.05 * x[2] * x[2])
                + self.q * x[1].powi(4),
        )
    }
    fn eval_grad_f(&mut self, x: &[Number], _: bool, g: &mut [Number]) -> bool {
        g[0] = 2e3 * (x[0] - 1.0);
        g[1] = self.s * x[1] + 4.0 * self.q * x[1].powi(3);
        g[2] = -1.05 * self.s * x[2];
        true
    }
    fn eval_g(&mut self, _: &[Number], _: bool, _: &mut [Number]) -> bool {
        true
    }
    fn eval_jac_g(&mut self, _: Option<&[Number]>, _: bool, _: SparsityRequest<'_>) -> bool {
        true
    }
    fn eval_h(
        &mut self,
        x: Option<&[Number]>,
        _: bool,
        obj_factor: Number,
        _: Option<&[Number]>,
        _: bool,
        mode: SparsityRequest<'_>,
    ) -> bool {
        if !self.has_hessian {
            return false;
        }
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                irow.copy_from_slice(&[0, 1, 2]);
                jcol.copy_from_slice(&[0, 1, 2]);
                true
            }
            SparsityRequest::Values { values } => {
                self.h_values.set(self.h_values.get() + 1);
                let x = x.expect("values carry x");
                values[0] = obj_factor * 2e3;
                values[1] = obj_factor * (self.s + 12.0 * self.q * x[1] * x[1]);
                values[2] = obj_factor * (-1.05 * self.s);
                true
            }
        }
    }
    fn finalize_solution(&mut self, _: Solution<'_>, _: &IpoptData, _: &IpoptCq) {}
}

/// `10·tol` at the default `tol = 1e-8`, as the solver passes it.
const SMALL: Number = 1e-7;

fn decide(m: Mix, threshold: Number) -> Option<pounce_nlp::scaling_tnlp::HessianDiagScaling> {
    decide_with(m, threshold, SMALL, false)
}

fn decide_with(
    m: Mix,
    threshold: Number,
    small: Number,
    constant: bool,
) -> Option<pounce_nlp::scaling_tnlp::HessianDiagScaling> {
    let t: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(m));
    hessian_diagonal_scaling(&t, threshold, small, 1.0, constant)
}

fn close(a: Number, b: Number) -> bool {
    (a - b).abs() <= 1e-12 * b.abs()
}

/// Fires on the issue's model: the span is `2e3/s`, the objective factor
/// puts the smallest curvature at `HESSIAN_DIAG_OBJ_TARGET`, and the
/// substitution then brings every diagonal to one.
#[test]
fn fires_on_a_block_below_tol() {
    let s = 1e-8;
    let plan = decide(Mix::issue(s), 1e8).expect("span 2e11 > 1e8");
    assert!(close(plan.span, 2e3 / s), "span {:e}", plan.span);
    assert!(close(plan.obj_factor * s, HESSIAN_DIAG_OBJ_TARGET));
    let h = [2e3, s, 1.05 * s];
    for (i, (&d, &hi)) in plan.d.iter().zip(&h).enumerate() {
        // The Hessian transforms as σ·H_ii / d_i², which is one for every
        // variable: the span is gone, not merely reduced.
        let scaled = plan.obj_factor * hi / (d * d);
        assert!(
            close(scaled, 1.0),
            "variable {i}: scaled curvature {scaled:e}"
        );
    }
}

/// A curvature lost to rounding beside the largest one counts as zero. The
/// model's ratio `s / 2e3` is `5e-16` at `s = 1e-12`, above `EPSILON`, so that
/// one still fires; at `s = 1e-13` both small curvatures are below it, one
/// curvature is left, and there is no span to act on.
#[test]
fn a_curvature_below_rounding_counts_as_zero() {
    assert!(decide(Mix::issue(1e-12), 1e8).is_some());
    assert_eq!(decide(Mix::issue(1e-13), 1e8), None);
    assert_eq!(decide(Mix::issue(1e-30), 1e8), None);
}

/// Does not fire on an ordinary model: at `s = 1` the span is `2e3`.
#[test]
fn an_ordinary_model_stays_on_todays_path() {
    assert_eq!(decide(Mix::issue(1.0), 1e8), None);
}

/// The threshold is the branch point, from both sides, on one model
/// whose span is `2e11`.
#[test]
fn the_span_threshold_decides() {
    assert!(decide(Mix::issue(1e-8), 1e11).is_some());
    assert_eq!(decide(Mix::issue(1e-8), 1e12), None);
}

/// A curvature that vanishes only *at the start* is not a block below
/// `tol`. `x₁⁴` from `x₁ = 1e-7` reads `1.2e-13` there — a span of
/// `1.7e16` — but `0.12` one probe step away, so the model is ordinary.
/// This is the `dallass` shape (a flow started at `1.4e-14`), which read
/// as mixed-scale on the starting point alone and lost 27 -> 132
/// iterations to an objective factor of `2.9e12`.
#[test]
fn a_curvature_that_vanishes_only_at_the_start_does_not_fire() {
    // s = 0 leaves two curved variables, x₀ (2e3) and x₁ (12·q·x₁²).
    let quartic = |q: Number| Mix {
        q,
        x1_start: 1e-7,
        ..Mix::issue(0.0)
    };
    assert_eq!(decide(quartic(1.0), 1e8), None);
    // The other branch on the same shape: a quartic small at the probe
    // too (`12e-10·0.1² ≈ 1.2e-11`) is a block below `tol`, and fires.
    assert!(decide(quartic(1e-10), 1e8).is_some());
}

/// A span alone is not a block below `tol`. At `s = 1e-6` the span is
/// `2e9`, past the threshold, but the smallest curvature is `1e-6`, which
/// today's path resolves. On the corpora a span-only trigger fired on
/// models of this kind and lost accuracy (`steenbre` 28515 -> 29114). The
/// other side of the same branch: a looser `small` lets it fire.
#[test]
fn a_span_without_a_curvature_below_tol_does_not_fire() {
    assert_eq!(decide(Mix::issue(1e-6), 1e8), None);
    assert!(decide_with(Mix::issue(1e-6), 1e8, 1e-5, false).is_some());
}

/// The objective is never scaled down: a factor below one loosens the
/// stopping test by the same factor (`dqrtic`, at `σ = 2e-2`, stopped at
/// `2.5e-2` instead of `7e-7`). With a `small` loose enough to admit
/// `s = 1` (`σ` would be `1e-2`), the factor is one and the variable
/// factors alone bring each diagonal to one.
#[test]
fn the_objective_factor_is_never_below_one() {
    let plan = decide_with(Mix::issue(1.0), 1e3, 10.0, false).expect("span 2e3 > 1e3");
    assert_eq!(plan.obj_factor, 1.0);
    for (i, (&d, &hi)) in plan.d.iter().zip(&[2e3, 1.0, 1.05]).enumerate() {
        assert!(close(hi / (d * d), 1.0), "variable {i}");
    }
    // The other branch: a small curvature keeps the full factor.
    let plan = decide(Mix::issue(1e-8), 1e8).unwrap();
    assert!(plan.obj_factor > 1.0);
}

/// A declared-constant Hessian is read once (`hessian_constant=yes` asks
/// for one evaluation, and a second point could not differ); otherwise
/// twice, at the start and at the probe point.
#[test]
fn a_constant_hessian_is_read_once() {
    for (constant, reads) in [(true, 1), (false, 2)] {
        let m = Mix::issue(1e-8);
        let count = Rc::clone(&m.h_values);
        assert!(decide_with(m, 1e8, SMALL, constant).is_some());
        assert_eq!(count.get(), reads, "constant = {constant}");
    }
}

/// Fixed variables are not counted: with the small block fixed, one free
/// variable has curvature and there is no span to measure.
#[test]
fn fixed_variables_do_not_count() {
    let m = Mix {
        fix_small: true,
        ..Mix::issue(1e-8)
    };
    assert_eq!(decide(m, 1e8), None);
}

/// No Hessian (an L-BFGS-only model): no decision.
#[test]
fn no_hessian_no_decision() {
    let m = Mix {
        has_hessian: false,
        ..Mix::issue(1e-8)
    };
    assert_eq!(decide(m, 1e8), None);
}

/// `wrap_with_factors` refuses a factor vector of the wrong length, does
/// not wrap on all-ones factors, and moves the box into scaled units.
#[test]
fn wrap_with_factors_validates_and_scales_the_box() {
    let inner = || -> Rc<RefCell<dyn TNLP>> { Rc::new(RefCell::new(Mix::issue(1e-8))) };
    let (lo, up) = (DEFAULT_NLP_LOWER_BOUND_INF, DEFAULT_NLP_UPPER_BOUND_INF);
    assert!(wrap_with_factors(inner(), vec![1.0; 2], lo, up).is_err());
    assert!(
        wrap_with_factors(inner(), vec![1.0; 3], lo, up)
            .unwrap()
            .is_none()
    );
    let w = wrap_with_factors(inner(), vec![10.0, 0.1, 1.0], lo, up)
        .unwrap()
        .expect("non-unit factors wrap");
    let (mut xl, mut xu) = (vec![0.0; 3], vec![0.0; 3]);
    assert!(w.borrow_mut().get_bounds_info(BoundsInfo {
        x_l: &mut xl,
        x_u: &mut xu,
        g_l: &mut [],
        g_u: &mut [],
    }));
    assert_eq!(xl, vec![-20.0, -0.2, -2.0]);
    assert_eq!(xu, vec![20.0, 0.2, 2.0]);
}

/// Who reads the algorithm's iterate asks the model for the factors, and has to
/// get them through the wrapper that seeds a re-solve.
#[test]
fn the_factors_are_seen_through_a_seed() {
    let (lo, up) = (DEFAULT_NLP_LOWER_BOUND_INF, DEFAULT_NLP_UPPER_BOUND_INF);
    let factors = vec![10.0, 0.1, 1.0];
    let inner: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(Mix::issue(1e-8)));
    let scaled = wrap_with_factors(inner, factors.clone(), lo, up)
        .unwrap()
        .expect("non-unit factors wrap");
    let seeded = SeededTnlp::new(scaled, vec![0.0; 3]);
    assert_eq!(seeded.scaling_factors(), Some(factors));
}

fn decide_under(
    m: Mix,
    user_obj_factor: Number,
) -> Option<pounce_nlp::scaling_tnlp::HessianDiagScaling> {
    let t: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(m));
    hessian_diagonal_scaling(&t, 1e8, SMALL, user_obj_factor, false)
}

/// A user `obj_scaling_factor` that already lifts the small block over the
/// gate leaves the solve alone. Stacking the automatic factor on top of it
/// put `obj_scaling_factor=1e8` at the saddle (gh#1405).
#[test]
fn a_user_factor_that_lifts_the_block_does_not_fire() {
    assert!(decide_under(Mix::issue(1e-8), 1.0).is_some(), "fires alone");
    for u in [1e8, -1e8] {
        assert!(decide_under(Mix::issue(1e-8), u).is_none(), "u={u:e}");
    }
}

/// One that lifts it only part of the way is topped up: the small block ends
/// at the same scaled curvature as with no user factor.
#[test]
fn a_user_factor_that_falls_short_is_topped_up() {
    let alone = decide_under(Mix::issue(1e-12), 1.0).expect("fires");
    for u in [1e3, -1e3] {
        let p = decide_under(Mix::issue(1e-12), u).expect("fires");
        let total = u.abs() * p.obj_factor;
        assert!(
            (total / alone.obj_factor - 1.0).abs() < 1e-12,
            "u={u:e}: {total:e} vs {:e}",
            alone.obj_factor
        );
        for (a, b) in p.d.iter().zip(&alone.d) {
            assert!((a / b - 1.0).abs() < 1e-12, "{:?} vs {:?}", p.d, alone.d);
        }
    }
}

/// A factor below one, zero or NaN is not undone: the decision is the one
/// made without it.
#[test]
fn a_user_factor_below_one_changes_nothing() {
    let alone = decide_under(Mix::issue(1e-8), 1.0);
    assert!(alone.is_some());
    for u in [1e-3, -1e-3, 0.0, Number::NAN] {
        assert_eq!(decide_under(Mix::issue(1e-8), u), alone, "u={u:e}");
    }
}

/// `yes` acts below both of `auto`'s thresholds, and lifts the objective until
/// the start is of size one: no further, though the smallest curvature is then
/// still below the target `auto` lifts it to.
#[test]
fn always_scaling_is_capped_by_the_size_of_the_start() {
    let always = |s: Number, x1_start: Number| {
        let m = Mix {
            x1_start,
            ..Mix::issue(s)
        };
        let t: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(m));
        let plan = curvature_units(&t, 1.0, false).expect("not uniform");
        for (&d, h) in plan.d.iter().zip([2e3, s, 1.05 * s]) {
            assert!(close(plan.obj_factor * h / (d * d), 1.0), "{plan:?}");
        }
        (plan.obj_factor, plan.d[1] * x1_start)
    };
    assert_eq!(decide(Mix::issue(1e-2), 1e8), None);
    let (factor, _) = always(1e-2, 0.5);
    assert_eq!(factor, 1.0);

    // Uncapped: `auto`'s factor, and a start of 0.05.
    let (factor, start) = always(1e-8, 0.5);
    assert!(close(factor, 1e6) && close(start, 0.05), "{factor} {start}");
    // Capped.
    let (factor, start) = always(1e-8, 1e3);
    assert!(close(factor, 1e2) && close(start, 1.0), "{factor} {start}");
    // The factor is never below one, whatever the start.
    let (factor, start) = always(1e-8, 1e5);
    assert!(close(factor, 1.0) && close(start, 10.0), "{factor} {start}");
}
