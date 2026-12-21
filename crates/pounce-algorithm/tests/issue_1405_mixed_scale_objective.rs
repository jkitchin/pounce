//! gh#1405 — a block of the objective whose curvature sits below `tol`
//! from the first iterate.
//!
//! `min 1e3·(x₀−1)² + ½·s·(x₁² − 1.05·x₂²) + q·x₁⁴` over `[−2, 2]³` from
//! `(0, 0.5, 0)`. The optimum is `−2.1·s` at `(1, 0, ±2)`. At `s = 1e-8`
//! the whole decrease the small block can offer is below the barrier's
//! resolution, so the default path stops at the saddle `x₂ = 0` (and, before
//! the bound fix, could return `x₂` past its bound).
//!
//! `hessian_diagonal_scaling=auto` (the default) detects the span of the
//! Hessian diagonal at the start (`2e3/s`) and solves the model in
//! substituted variables with the objective scaled up. Each branch of that
//! decision has a test: it fires, it does not fire on an ordinary model,
//! it reaches a non-quadratic model, and the point it returns honours the
//! box.
use pounce_algorithm::application::IpoptApplication;
use pounce_common::types::Number;
use pounce_nlp::return_codes::ApplicationReturnStatus;
use pounce_nlp::tnlp::{
    BoundsInfo, IndexStyle, IpoptCq, IpoptData, IterStats, NlpInfo, Solution, SparsityRequest,
    StartingPoint, TNLP,
};
use std::cell::RefCell;
use std::rc::Rc;

/// What the model does when asked for its Hessian.
#[derive(Clone, Copy, Default, PartialEq)]
enum Hess {
    #[default]
    Exact,
    /// Declares no entries and has no `eval_h`.
    Undeclared,
    /// Declares entries and answers zero, as Python does with no Hessian.
    ZeroFiller,
    /// Declares entries and refuses to evaluate them.
    Refuses,
    /// Answers `12·H`, so every Newton step covers a twelfth of the distance.
    Overstated,
}

#[derive(Default)]
struct Mix {
    s: Number,
    q: Number,
    e: Number,
    x2_start: Number,
    /// Replaces the `-1.05` on `x₂²` when set.
    c2: Option<Number>,
    hess: Hess,
    /// `eval_h` stands for the user's own code, not for POUNCE's algebra.
    callback: bool,
    /// Times `eval_h` was asked for values.
    h_calls: usize,
    /// Iteration numbers as the callback saw them.
    seen: Vec<i32>,
    iters: usize,
    x: Vec<Number>,
    f: Number,
}

impl Mix {
    fn c2(&self) -> Number {
        self.c2.unwrap_or(-1.05)
    }
}

impl TNLP for Mix {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        Some(NlpInfo {
            n: 3,
            m: 0,
            nnz_jac_g: 0,
            nnz_h_lag: if self.hess == Hess::Undeclared { 0 } else { 3 },
            index_style: IndexStyle::C,
        })
    }
    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        b.x_l.fill(-2.0);
        b.x_u.fill(2.0);
        true
    }
    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        sp.x.copy_from_slice(&[0.0, 0.5, self.x2_start]);
        true
    }
    fn eval_f(&mut self, x: &[Number], _: bool) -> Option<Number> {
        Some(
            1e3 * (x[0] - 1.0).powi(2)
                + 0.5 * self.s * (x[1] * x[1] + self.c2() * x[2] * x[2])
                + self.q * x[1].powi(4)
                + self.e * (1e-3 * x[0]).exp(),
        )
    }
    fn eval_grad_f(&mut self, x: &[Number], _: bool, g: &mut [Number]) -> bool {
        g[0] = 2e3 * (x[0] - 1.0) + 1e-3 * self.e * (1e-3 * x[0]).exp();
        g[1] = self.s * x[1] + 4.0 * self.q * x[1].powi(3);
        g[2] = self.c2() * self.s * x[2];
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
        if matches!(mode, SparsityRequest::Values { .. }) {
            self.h_calls += 1;
        }
        match mode {
            _ if self.hess == Hess::Undeclared => false,
            SparsityRequest::Values { .. } if self.hess == Hess::Refuses => false,
            SparsityRequest::Values { values } if self.hess == Hess::ZeroFiller => {
                values.fill(0.0);
                true
            }
            SparsityRequest::Structure { irow, jcol } => {
                irow.copy_from_slice(&[0, 1, 2]);
                jcol.copy_from_slice(&[0, 1, 2]);
                true
            }
            SparsityRequest::Values { values } => {
                let x = x.expect("values carry x");
                values[0] = obj_factor * (2e3 + 1e-6 * self.e * (1e-3 * x[0]).exp());
                values[1] = obj_factor * (self.s + 12.0 * self.q * x[1] * x[1]);
                values[2] = obj_factor * self.c2() * self.s;
                if self.hess == Hess::Overstated {
                    values.iter_mut().for_each(|v| *v *= 12.0);
                }
                true
            }
        }
    }
    fn hessian_from_algebra(&self) -> bool {
        !self.callback
    }
    fn intermediate_callback(&mut self, st: IterStats, _: &IpoptData, _: &IpoptCq) -> bool {
        self.iters = st.iter as usize;
        self.seen.push(st.iter as i32);
        true
    }
    fn finalize_solution(&mut self, s: Solution<'_>, _: &IpoptData, _: &IpoptCq) {
        self.x = s.x.to_vec();
        self.f = s.obj_value;
    }
}

struct Outcome {
    status: ApplicationReturnStatus,
    h_calls: usize,
    iters: usize,
    x: Vec<Number>,
    f: Number,
}

fn solve(s: Number, q: Number, e: Number, x2_start: Number, mode: &str) -> Outcome {
    let mut app = IpoptApplication::new();
    app.initialize().unwrap();
    app.options_mut()
        .set_string_value("hessian_diagonal_scaling", mode, true, true)
        .unwrap();
    app.options_mut()
        .set_integer_value("print_level", 0, true, true)
        .unwrap();
    let t = Rc::new(RefCell::new(Mix {
        s,
        q,
        e,
        x2_start,
        f: Number::NAN,
        ..Default::default()
    }));
    let tnlp: Rc<RefCell<dyn TNLP>> = Rc::clone(&t) as _;
    let status = app.optimize_tnlp(tnlp);
    let m = t.borrow();
    Outcome {
        status,
        h_calls: m.h_calls,
        iters: m.iters,
        x: m.x.clone(),
        f: m.f,
    }
}

/// The box `[−2, 2]` as the solver may return it: relaxed by
/// `bound_relax_factor = 1e-8` times `max(1, |b|)`, in *original* units.
/// The unscaled path returns `x₂ = 2.0000000109` at `s = 1`; the scaled
/// path must stay within the same allowance, not one stretched by `1/d`.
fn assert_in_box(o: &Outcome, what: &str) {
    let allowance = 1e-8 * 2.0 * (1.0 + 1e-6);
    for (i, &xi) in o.x.iter().enumerate() {
        assert!(
            xi.abs() <= 2.0 + allowance,
            "{what}: x[{i}] = {xi} is past its bound by {:e}",
            xi.abs() - 2.0
        );
    }
}

fn assert_reaches_the_optimum(o: &Outcome, what: &str) {
    assert!(
        matches!(o.status, ApplicationReturnStatus::SolveSucceeded),
        "{what}: {:?}",
        o.status
    );
    assert!(o.x[2].abs() > 1.999, "{what}: x = {:?}", o.x);
    assert_in_box(o, what);
}

/// Fires: the small block is solved, across six orders of `s`, where
/// today's path returns the saddle.
#[test]
fn a_block_below_tol_is_solved() {
    for s in [1e-8, 1e-10, 1e-12] {
        let o = solve(s, 0.0, 0.0, 0.0, "auto");
        assert_reaches_the_optimum(&o, &format!("s={s:e} auto"));
        let rel = (o.f - (-2.1 * s)).abs() / (2.1 * s);
        assert!(rel < 1e-6, "s={s:e}: f = {:e}, relative error {rel:e}", o.f);

        // The other side of the option: today's path, which the option
        // keeps reachable. Measured: it stops at x₂ = 0 with f ≈ +0.10·s.
        let old = solve(s, 0.0, 0.0, 0.0, "no");
        assert!(old.x[2].abs() < 1e-3, "s={s:e} no: x = {:?}", old.x);
        assert!(old.f > 0.0, "s={s:e} no: f = {:e}", old.f);
    }
}

/// Does not fire: at `s = 1` the span is `2e3`, so `auto` must be today's
/// path to the iteration and to the bit.
#[test]
fn an_ordinary_model_is_untouched() {
    for e in [0.0, 1e3] {
        let auto = solve(1.0, 0.0, e, 0.0, "auto");
        let no = solve(1.0, 0.0, e, 0.0, "no");
        assert_eq!(auto.iters, no.iters, "e={e}");
        assert_eq!(auto.x, no.x, "e={e}");
        assert_reaches_the_optimum(&auto, &format!("s=1 e={e}"));
    }
}

/// Not only quadratics: the decision reads the Hessian of whatever the
/// model is (`curvature-based` refuses degree > 2). Non-quadratic in the
/// large block (`1e3·exp(1e-3·x₀)`), and in the small one (`q·x₁⁴`, from
/// `x₂ = 0.1`: from `x₂ = 0` exactly that model starts on a stationary
/// point of `x₂` that an interior-point method may return, which is the
/// saddle question gh#1405 leaves out of scope).
#[test]
fn a_non_quadratic_model_is_solved() {
    for (s, q, e, x2) in [
        (1e-8, 0.0, 1e3, 0.0),
        (1e-10, 0.0, 1e3, 0.0),
        (1e-8, 1e-8, 0.0, 0.1),
    ] {
        let what = format!("s={s:e} q={q:e} e={e} x2={x2}");
        assert_reaches_the_optimum(&solve(s, q, e, x2, "auto"), &what);
        let old = solve(s, q, e, x2, "no");
        assert!(old.x[2].abs() < 0.5, "{what} no: x = {:?}", old.x);
    }
}

/// Solve the `s` model with `opts` applied on top of the defaults.
fn solve_with(s: Number, opts: impl Fn(&mut IpoptApplication)) -> Outcome {
    solve_model(
        Mix {
            s,
            ..Default::default()
        },
        opts,
    )
    .0
}

/// Solve `model`, returning also the iteration numbers its callback saw.
fn solve_model(model: Mix, opts: impl Fn(&mut IpoptApplication)) -> (Outcome, Vec<i32>) {
    let mut app = IpoptApplication::new();
    app.initialize().unwrap();
    app.options_mut()
        .set_integer_value("print_level", 0, true, true)
        .unwrap();
    opts(&mut app);
    let t = Rc::new(RefCell::new(model));
    let tnlp: Rc<RefCell<dyn TNLP>> = Rc::clone(&t) as _;
    let status = app.optimize_tnlp(tnlp);
    let m = t.borrow();
    (
        Outcome {
            status,
            h_calls: m.h_calls,
            iters: m.iters,
            x: m.x.clone(),
            f: m.f,
        },
        m.seen.clone(),
    )
}

/// A user `obj_scaling_factor` is part of the scaling the trigger measures.
/// Stacked on it instead, `1e8` stopped at the saddle at `s ≤ 1e-8`, where
/// the factor alone solves the model.
#[test]
fn a_user_objective_factor_is_not_stacked() {
    for s in [1e-8, 1e-10, 1e-12] {
        let o = solve_with(s, |app| {
            app.options_mut()
                .set_numeric_value("obj_scaling_factor", 1e8, true, true)
                .unwrap();
        });
        assert_reaches_the_optimum(&o, &format!("s={s:e} obj_scaling_factor=1e8"));
        let rel = (o.f + 2.1 * s).abs() / (2.1 * s);
        assert!(rel < 1e-3, "s={s:e}: f = {:e}", o.f);
    }
}

fn set(app: &mut IpoptApplication, name: &str, value: &str) {
    app.options_mut()
        .set_string_value(name, value, true, true)
        .unwrap();
}

fn set_num(app: &mut IpoptApplication, name: &str, value: Number) {
    app.options_mut()
        .set_numeric_value(name, value, true, true)
        .unwrap();
}

fn assert_optimal_value(o: &Outcome, s: Number, what: &str) {
    assert_reaches_the_optimum(o, what);
    let rel = (o.f + 2.1 * s).abs() / (2.1 * s);
    assert!(rel < 5e-3, "{what}: f = {:e}, not {:e}", o.f, -2.1 * s);
}

/// Under `hessian_approximation=limited-memory` the quasi-Newton matrix is
/// positive definite and cannot see that a certified point is a saddle. The
/// model's own Hessian, evaluated once there, can. This is so at `s = 1`,
/// with no mixed scales, as much as at `s = 1e-10`.
#[test]
fn limited_memory_leaves_the_saddle() {
    for s in [1.0, 1e-2, 1e-6, 1e-8, 1e-10] {
        let o = solve_with(s, |app| set(app, "hessian_approximation", "limited-memory"));
        assert_optimal_value(&o, s, &format!("limited-memory s={s:e}"));
    }
    // The escape is what does it, and its option still turns it off.
    let o = solve_with(1.0, |app| {
        set(app, "hessian_approximation", "limited-memory");
        app.options_mut()
            .set_integer_value("neg_curv_escapes", 0, true, true)
            .unwrap();
    });
    assert_eq!(o.status, ApplicationReturnStatus::SolveSucceeded);
    assert!(o.x[2].abs() < 1e-3, "no escape: x = {:?}", o.x);
}

/// A Hessian the user wrote is never called under `limited-memory` (gh#698),
/// neither before the solve nor at the converged point. The price is that the
/// saddle stays: at `s = 1` the escape cannot see it, and at `s = 1e-8` the
/// trigger cannot see the small block.
#[test]
fn limited_memory_never_calls_a_callback_hessian() {
    for s in [1.0, 1e-8] {
        let run = |callback: bool| {
            let m = Mix {
                s,
                callback,
                ..Default::default()
            };
            solve_model(m, |app| set(app, "hessian_approximation", "limited-memory")).0
        };
        let o = run(true);
        assert_eq!(o.h_calls, 0, "s={s:e}");
        assert_eq!(o.status, ApplicationReturnStatus::SolveSucceeded);
        assert!(o.x[2].abs() < 1e-3, "s={s:e}: x = {:?}", o.x);
        // The same model through POUNCE's algebra is read, a bounded number
        // of times.
        let o = run(false);
        assert!((1..=4).contains(&o.h_calls), "s={s:e}: {}", o.h_calls);
    }
}

/// A limited-memory solve is what a caller with no Hessian runs, so asking
/// for one must cost such a caller nothing: whichever way the model says it
/// has none, the solve ends where it did, without a failure.
#[test]
fn limited_memory_without_a_hessian_is_unchanged() {
    for s in [1.0, 1e-8] {
        for hess in [Hess::Undeclared, Hess::ZeroFiller, Hess::Refuses] {
            let run = |escapes: i32| {
                let m = Mix {
                    s,
                    hess,
                    ..Default::default()
                };
                let (o, _) = solve_model(m, |app| {
                    set(app, "hessian_approximation", "limited-memory");
                    app.options_mut()
                        .set_integer_value("neg_curv_escapes", escapes, true, true)
                        .unwrap();
                });
                assert_eq!(o.status, ApplicationReturnStatus::SolveSucceeded);
                (o.iters, o.x, o.f.to_bits())
            };
            assert_eq!(run(1), run(0), "s={s:e}");
        }
    }
}

/// A true minimum with a small block is not mistaken for a saddle, by any of
/// the three methods.
#[test]
fn a_small_convex_block_is_left_alone() {
    for (opt, val) in [
        ("hessian_approximation", "exact"),
        ("hessian_approximation", "limited-memory"),
        ("algorithm", "active-set-sqp"),
    ] {
        for s in [1.0, 1e-6, 1e-8, 1e-10] {
            let m = Mix {
                s,
                c2: Some(1.05),
                ..Default::default()
            };
            let (o, _) = solve_model(m, |app| set(app, opt, val));
            let what = format!("{val} s={s:e}");
            assert_eq!(o.status, ApplicationReturnStatus::SolveSucceeded, "{what}");
            assert!(o.x[2].abs() < 1e-6, "{what}: x = {:?}", o.x);
            assert!((o.x[0] - 1.0).abs() < 1e-6, "{what}: x = {:?}", o.x);
        }
    }
}

fn sqp(app: &mut IpoptApplication) {
    set(app, "algorithm", "active-set-sqp");
}

/// The active-set SQP reads each variable's curvature in that variable's own
/// units and restarts in scaled variables when the diagonal spans too much.
/// `hessian_constant` decides whether one reading is enough, so both ways are
/// run; the callback must still see increasing iteration numbers across the
/// restart (gh#1015).
#[test]
fn active_set_sqp_reaches_the_optimum_at_every_scale() {
    for s in [1.0, 1e-2, 1e-6, 1e-8, 1e-10] {
        for constant in ["no", "yes"] {
            for factor in [1.0, 1e4, 1e8] {
                let m = Mix {
                    s,
                    ..Default::default()
                };
                let (o, seen) = solve_model(m, |app| {
                    sqp(app);
                    set(app, "hessian_constant", constant);
                    set_num(app, "obj_scaling_factor", factor);
                });
                let what = format!("sqp s={s:e} constant={constant} factor={factor:e}");
                assert_optimal_value(&o, s, &what);
                assert_eq!(seen.first(), Some(&0), "{what}: {seen:?}");
                assert!(seen.windows(2).all(|w| w[0] < w[1]), "{what}: {seen:?}");
            }
        }
    }
}

/// Where the span is ordinary the SQP does not restart: `no` and `auto` are
/// the same solve.
#[test]
fn active_set_sqp_does_not_restart_on_an_ordinary_model() {
    let run = |mode: &str| {
        let o = solve_with(1e-2, |app| {
            sqp(app);
            set(app, "hessian_diagonal_scaling", mode);
        });
        (format!("{:?}", o.status), o.iters, o.x, o.f.to_bits())
    };
    assert_eq!(run("auto"), run("no"));
}

/// The SQP reports the objective the model evaluates, whatever the user's
/// `obj_scaling_factor`. It used to report the scaled one. A negative factor
/// maximizes, and the sign must come back too.
#[test]
fn active_set_sqp_reports_the_unscaled_objective() {
    for factor in [1.0, 100.0, 1e-3, -1.0, -2.5] {
        let s = 1.0;
        let m = Mix {
            s,
            x2_start: 0.1,
            ..Default::default()
        };
        let (o, _) = solve_model(m, |app| {
            sqp(app);
            set_num(app, "obj_scaling_factor", factor);
        });
        let x = &o.x;
        let f = 1e3 * (x[0] - 1.0).powi(2) + 0.5 * s * (x[1] * x[1] - 1.05 * x[2] * x[2]);
        assert_eq!(
            o.status,
            ApplicationReturnStatus::SolveSucceeded,
            "{factor}"
        );
        assert!(
            (o.f - f).abs() <= 1e-9 * f.abs().max(1.0),
            "factor {factor}: reported {:e}, model gives {f:e}",
            o.f
        );
        if factor < 0.0 {
            assert!(f > 8e3, "factor {factor} maximizes: f = {f:e}");
        }
    }
}

/// The other side of `active_set_sqp_reaches_the_optimum_at_every_scale`: with
/// `no` the small block is left unsolved. Measured: it leaves the saddle but
/// stops at `x₁ = −2`, not `0`.
#[test]
fn active_set_sqp_restart_is_turned_off_by_the_option() {
    let s = 1e-10;
    let o = solve_with(s, |app| {
        sqp(app);
        set(app, "hessian_diagonal_scaling", "no");
    });
    assert_eq!(o.status, ApplicationReturnStatus::SolveSucceeded);
    assert!(o.f > -s, "f = {:e} at x = {:?}", o.f, o.x);
}

/// Ten full steps that barely move the residual make the SQP ask for negative
/// curvature. Where there is none (a convex model whose Hessian is answered
/// twelve times too large) it goes on to the minimum.
#[test]
fn active_set_sqp_crawling_on_a_convex_model_is_not_diverted() {
    let m = Mix {
        s: 1.0,
        c2: Some(1.05),
        x2_start: 1.0,
        hess: Hess::Overstated,
        ..Default::default()
    };
    let (o, _) = solve_model(m, |app| {
        sqp(app);
        app.options_mut()
            .set_integer_value("sqp_max_iter", 2000, true, true)
            .unwrap();
    });
    assert_eq!(o.status, ApplicationReturnStatus::SolveSucceeded);
    assert!(o.iters > 50, "the fixture no longer crawls: {}", o.iters);
    assert!((o.x[0] - 1.0).abs() < 1e-6, "x = {:?}", o.x);
    assert!(o.x[1].abs() < 1e-5 && o.x[2].abs() < 1e-5, "x = {:?}", o.x);
}
