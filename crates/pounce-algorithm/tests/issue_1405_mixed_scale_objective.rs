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

struct Mix {
    s: Number,
    q: Number,
    e: Number,
    x2_start: Number,
    iters: usize,
    x: Vec<Number>,
    f: Number,
}

impl TNLP for Mix {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        Some(NlpInfo {
            n: 3,
            m: 0,
            nnz_jac_g: 0,
            nnz_h_lag: 3,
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
                + 0.5 * self.s * (x[1] * x[1] - 1.05 * x[2] * x[2])
                + self.q * x[1].powi(4)
                + self.e * (1e-3 * x[0]).exp(),
        )
    }
    fn eval_grad_f(&mut self, x: &[Number], _: bool, g: &mut [Number]) -> bool {
        g[0] = 2e3 * (x[0] - 1.0) + 1e-3 * self.e * (1e-3 * x[0]).exp();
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
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                irow.copy_from_slice(&[0, 1, 2]);
                jcol.copy_from_slice(&[0, 1, 2]);
                true
            }
            SparsityRequest::Values { values } => {
                let x = x.expect("values carry x");
                values[0] = obj_factor * (2e3 + 1e-6 * self.e * (1e-3 * x[0]).exp());
                values[1] = obj_factor * (self.s + 12.0 * self.q * x[1] * x[1]);
                values[2] = obj_factor * (-1.05 * self.s);
                true
            }
        }
    }
    fn intermediate_callback(&mut self, st: IterStats, _: &IpoptData, _: &IpoptCq) -> bool {
        self.iters = st.iter as usize;
        true
    }
    fn finalize_solution(&mut self, s: Solution<'_>, _: &IpoptData, _: &IpoptCq) {
        self.x = s.x.to_vec();
        self.f = s.obj_value;
    }
}

struct Outcome {
    status: ApplicationReturnStatus,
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
        iters: 0,
        x: vec![],
        f: Number::NAN,
    }));
    let tnlp: Rc<RefCell<dyn TNLP>> = Rc::clone(&t) as _;
    let status = app.optimize_tnlp(tnlp);
    let m = t.borrow();
    Outcome {
        status,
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

/// Does not fire under `hessian_approximation=limited-memory`: the decision
/// needs the exact Hessian such a solve has declined. Measured on the
/// fixture sweep, applying it there broke `dallass` and
/// `scale_audit_retry_meyer3` on the L-BFGS leg.
#[test]
fn limited_memory_stays_on_todays_path() {
    let run = |mode: &str| {
        let mut app = IpoptApplication::new();
        app.initialize().unwrap();
        let o = app.options_mut();
        o.set_string_value("hessian_diagonal_scaling", mode, true, true)
            .unwrap();
        o.set_string_value("hessian_approximation", "limited-memory", true, true)
            .unwrap();
        o.set_integer_value("print_level", 0, true, true).unwrap();
        let t = Rc::new(RefCell::new(Mix {
            s: 1e-8,
            q: 0.0,
            e: 0.0,
            x2_start: 0.0,
            iters: 0,
            x: vec![],
            f: Number::NAN,
        }));
        let tnlp: Rc<RefCell<dyn TNLP>> = Rc::clone(&t) as _;
        let st = app.optimize_tnlp(tnlp);
        let m = t.borrow();
        (format!("{st:?}"), m.iters, m.x.clone())
    };
    assert_eq!(run("auto"), run("no"));
}

/// Solve the `s` model with `opts` applied on top of the defaults.
fn solve_with(s: Number, opts: impl Fn(&mut IpoptApplication)) -> Outcome {
    let mut app = IpoptApplication::new();
    app.initialize().unwrap();
    app.options_mut()
        .set_integer_value("print_level", 0, true, true)
        .unwrap();
    opts(&mut app);
    let t = Rc::new(RefCell::new(Mix {
        s,
        q: 0.0,
        e: 0.0,
        x2_start: 0.0,
        iters: 0,
        x: vec![],
        f: Number::NAN,
    }));
    let tnlp: Rc<RefCell<dyn TNLP>> = Rc::clone(&t) as _;
    let status = app.optimize_tnlp(tnlp);
    let m = t.borrow();
    Outcome {
        status,
        iters: m.iters,
        x: m.x.clone(),
        f: m.f,
    }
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

/// Does not fire under the active-set SQP, which does no gradient-based
/// scaling and promises no Hessian evaluation before the first callback
/// (gh#1015). Firing there also returned the *scaled* objective, `-0.021`
/// for `-2.1e-8`.
#[test]
fn active_set_sqp_stays_on_todays_path() {
    let run = |mode: &str| {
        let o = solve_with(1e-8, |app| {
            let opt = app.options_mut();
            opt.set_string_value("algorithm", "active-set-sqp", true, true)
                .unwrap();
            opt.set_string_value("hessian_diagonal_scaling", mode, true, true)
                .unwrap();
        });
        (format!("{:?}", o.status), o.iters, o.x, o.f.to_bits())
    };
    assert_eq!(run("auto"), run("no"));
}
