//! gh #1373 — once gh#1016's noise-limited line search is on, a sweep whose
//! starting slope `phi'(0)` sits at the gradient's own noise level spent one
//! objective gradient per rejected trial on a slope test it could not pass.
//!
//! The model is a 2-parameter, 30-residual exponential fit (two Arrhenius-like
//! rates), exact Hessian, with deterministic evaluation noise injected into
//! `f` and `grad f` as a hash of the bits of `x` — the shape of an objective
//! computed through an adaptive ODE solve, which is where the report came
//! from. Measured before the fix (`f` noise, `grad` noise relative):
//!
//! | noise f / g   | gradients | Hessians | grad / Hess |
//! |---------------|-----------|----------|-------------|
//! | 1e-8 / 1e-8   | 11539     | 813      | 14.2        |
//! | 1e-10 / 1e-8  | 11764     | 1000     | 11.8        |
//!
//! Almost every slope check failed on the "still too steep" side
//! (`phi'(alpha) / phi'(0)` of 1.1–2.7). After the fix a sweep stops asking
//! once a trial is too steep, since shorter steps along a convex ray are only
//! steeper: 1711 / 1000 and 1122 / 650 respectively.
//!
//! Those runs set `acceptable_iter = 0`, which keeps the solve in the
//! noise-limited regime for all 500 iterations: that is where the line-search
//! fix acts, so it is where its test has to look.
//!
//! `reported_counts_are_the_model_s` pins the reporting fix found while
//! measuring this: the evaluation counts are the run's, not one attempt's.
//!
//! `a_noise_limited_solve_stops_at_the_minimum` pins the stopping fix. At
//! default options both noisy runs sat at the minimum from about iteration 6,
//! with `inf_du` cycling between 1.2e-7 and 5.3e-7: under `acceptable_tol`,
//! over `tol`. The gh #533 progress test read that cycle as a streak still
//! moving across the acceptable band and refused every termination, so the
//! 1e-8 / 1e-8 run went to `max_iter` (500 iterations, 1711 gradients) and the
//! 1e-10 / 1e-8 run to 149 via the mu-strategy fallback (1122 gradients). With
//! the test standing aside once the objective is noise-limited and the error
//! has set no new low for a whole window, both stop at iteration 32 with about
//! 97 gradients for 61 Hessians (both attempts), at the same point.
//!
//! The second test is the other branch: with an exact gradient the slope test
//! must still do gh#1016's job and accept, cutting the iteration count against
//! `objective_noise_wolfe=no`.
use pounce_algorithm::application::IpoptApplication;
use pounce_common::types::Number;
use pounce_nlp::return_codes::ApplicationReturnStatus;
use pounce_nlp::tnlp::{
    BoundsInfo, IndexStyle, IpoptCq, IpoptData, IterStats, NlpInfo, Solution, SparsityRequest,
    StartingPoint, TNLP,
};
use std::cell::RefCell;
use std::rc::Rc;

fn hash_noise(x: &[f64], salt: u64) -> f64 {
    let mut h: u64 = 0xcbf29ce484222325 ^ salt;
    for v in x {
        h ^= v.to_bits();
        h = h.wrapping_mul(0x100000001b3);
        h ^= h >> 29;
        h = h.wrapping_mul(0xbf58476d1ce4e5b9);
        h ^= h >> 32;
    }
    ((h >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
}

struct Fit {
    t: Vec<f64>,
    y: Vec<f64>,
    f_noise: f64,
    g_noise: f64,
    n_f: usize,
    n_g: usize,
    n_h: usize,
    iters: usize,
    x: Vec<f64>,
}

impl Fit {
    fn new(f_noise: f64, g_noise: f64) -> Self {
        let t: Vec<f64> = (0..30).map(|i| 0.1 + 0.1 * i as f64).collect();
        let mut s = 7u64;
        let y = t
            .iter()
            .map(|&ti| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((s >> 11) as f64) / ((1u64 << 53) as f64) - 0.5;
                Self::model(&[0.98, 1.05], ti) + 0.02 * u
            })
            .collect();
        Fit {
            t,
            y,
            f_noise,
            g_noise,
            n_f: 0,
            n_g: 0,
            n_h: 0,
            iters: 0,
            x: vec![],
        }
    }
    // two Arrhenius-like rates
    fn rates(p: &[f64]) -> (f64, f64) {
        ((4.0 * (1.0 - p[0])).exp() * 3.0, (4.0 * (1.0 - p[1])).exp())
    }
    fn model(p: &[f64], t: f64) -> f64 {
        let (k1, k2) = Self::rates(p);
        (-k1 * t).exp() + 0.5 * (-k2 * t).exp()
    }
    fn resid_jac(&self, p: &[f64]) -> (Vec<f64>, Vec<[f64; 2]>, Vec<[f64; 3]>) {
        let (k1, k2) = Self::rates(p);
        let (dk1, dk2) = (-4.0 * k1, -4.0 * k2);
        let mut r = vec![];
        let mut j = vec![];
        let mut h = vec![];
        for (&t, &y) in self.t.iter().zip(&self.y) {
            let e1 = (-k1 * t).exp();
            let e2 = 0.5 * (-k2 * t).exp();
            r.push(e1 + e2 - y);
            // d e1/dp0 = e1 * (-t) * dk1
            let j0 = e1 * (-t) * dk1;
            let j1 = e2 * (-t) * dk2;
            j.push([j0, j1]);
            // second derivs: d/dp0 (e1*(-t)*dk1) = e1*t^2*dk1^2 + e1*(-t)*(-4 dk1)
            let h00 = e1 * t * t * dk1 * dk1 + e1 * (-t) * (-4.0 * dk1);
            let h11 = e2 * t * t * dk2 * dk2 + e2 * (-t) * (-4.0 * dk2);
            h.push([h00, 0.0, h11]);
        }
        (r, j, h)
    }
}

impl TNLP for Fit {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        Some(NlpInfo {
            n: 2,
            m: 0,
            nnz_jac_g: 0,
            nnz_h_lag: 3,
            index_style: IndexStyle::C,
        })
    }
    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        b.x_l.fill(0.5);
        b.x_u.fill(1.5);
        true
    }
    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        sp.x[0] = 0.8;
        sp.x[1] = 1.3;
        true
    }
    fn eval_f(&mut self, x: &[Number], _n: bool) -> Option<Number> {
        self.n_f += 1;
        let (r, _, _) = self.resid_jac(x);
        let f: f64 = r.iter().map(|v| v * v).sum();
        Some(f * (1.0 + self.f_noise * hash_noise(x, 1)))
    }
    fn eval_grad_f(&mut self, x: &[Number], _n: bool, g: &mut [Number]) -> bool {
        self.n_g += 1;
        let (r, j, _) = self.resid_jac(x);
        g.fill(0.0);
        for (ri, ji) in r.iter().zip(&j) {
            g[0] += 2.0 * ri * ji[0];
            g[1] += 2.0 * ri * ji[1];
        }
        let scale: f64 = j.iter().map(|v| v[0].abs() + v[1].abs()).sum::<f64>();
        g[0] += self.g_noise * scale * hash_noise(x, 2);
        g[1] += self.g_noise * scale * hash_noise(x, 3);
        true
    }
    fn eval_g(&mut self, _x: &[Number], _n: bool, _g: &mut [Number]) -> bool {
        true
    }
    fn eval_jac_g(&mut self, _x: Option<&[Number]>, _n: bool, _m: SparsityRequest<'_>) -> bool {
        true
    }
    fn eval_h(
        &mut self,
        x: Option<&[Number]>,
        _n: bool,
        o: Number,
        _l: Option<&[Number]>,
        _nl: bool,
        m: SparsityRequest<'_>,
    ) -> bool {
        match m {
            SparsityRequest::Structure { irow, jcol } => {
                irow.copy_from_slice(&[0, 1, 1]);
                jcol.copy_from_slice(&[0, 0, 1]);
            }
            SparsityRequest::Values { values } => {
                self.n_h += 1;
                let x = x.unwrap();
                let (r, j, h) = self.resid_jac(x);
                let mut v = [0.0; 3];
                for ((ri, ji), hi) in r.iter().zip(&j).zip(&h) {
                    v[0] += 2.0 * (ji[0] * ji[0] + ri * hi[0]);
                    v[1] += 2.0 * (ji[1] * ji[0]);
                    v[2] += 2.0 * (ji[1] * ji[1] + ri * hi[2]);
                }
                for k in 0..3 {
                    values[k] = o * v[k];
                }
            }
        }
        true
    }
    fn intermediate_callback(&mut self, st: IterStats, _d: &IpoptData, _q: &IpoptCq) -> bool {
        self.iters = st.iter as usize;
        true
    }
    fn finalize_solution(&mut self, s: Solution<'_>, _d: &IpoptData, _q: &IpoptCq) {
        self.x = s.x.to_vec();
    }
}

fn run(
    f_noise: f64,
    g_noise: f64,
    wolfe: bool,
    acceptable_iter: Option<i32>,
) -> (
    ApplicationReturnStatus,
    usize,
    usize,
    usize,
    usize,
    Vec<f64>,
) {
    let mut app = IpoptApplication::new();
    app.initialize().unwrap();
    app.options_mut()
        .set_integer_value("print_level", 0, true, true)
        .unwrap();
    app.options_mut()
        .set_integer_value("max_iter", 500, true, true)
        .unwrap();
    app.options_mut()
        .set_string_value(
            "objective_noise_wolfe",
            if wolfe { "yes" } else { "no" },
            true,
            true,
        )
        .unwrap();
    if let Some(n) = acceptable_iter {
        app.options_mut()
            .set_integer_value("acceptable_iter", n, true, true)
            .unwrap();
    }
    let t = Rc::new(RefCell::new(Fit::new(f_noise, g_noise)));
    let tnlp: Rc<RefCell<dyn TNLP>> = Rc::clone(&t) as _;
    let st = app.optimize_tnlp(tnlp);
    // The model's own counts are the run's evaluation counts (the reported
    // ones are checked against them in `reported_counts_are_the_model_s`).
    let ss = app.statistics();
    let b = t.borrow();
    // `eval_g` / `eval_jac_g` are not counted by `Fit`: with `m = 0` the
    // solver still makes one empty call of each per attempt, and the report
    // counts those as the calls they are.
    assert_eq!(
        (
            ss.num_obj_evals as usize,
            ss.num_obj_grad_evals as usize,
            ss.num_hess_evals as usize,
        ),
        (b.n_f, b.n_g, b.n_h),
        "f noise {f_noise:e}, g noise {g_noise:e}, wolfe {wolfe}: reported \
         (obj, grad, hess) vs the model's own count; mu fallback {:?}",
        ss.mu_strategy_fallback
    );
    (st, b.iters, b.n_f, b.n_g, b.n_h, b.x.clone())
}

/// gh#1373, the reporting half: `num_*_evals` are every call the model
/// received over the run. Before, they were one attempt's: with the
/// μ-strategy fallback promoted, 201 gradients were reported for 1122
/// received; with it declined, 918 for 1711. One case per branch: no retry,
/// fallback declined, fallback promoted. The equality itself is asserted
/// inside `run`, on every solve this file makes. The promoted case sets
/// `acceptable_iter = 0`: since the stopping fix, no noise level at default
/// options leaves the first attempt bad enough for the fallback to win, and
/// `stall_stop_iters = 0`, since the stall stop's status is not retried.
#[test]
fn reported_counts_are_the_model_s() {
    for (fnz, gnz, acceptable_iter, promoted) in [
        (1e-8, 0.0, None, None),
        (1e-8, 1e-8, None, Some(false)),
        (1e-10, 1e-8, Some(0), Some(true)),
    ] {
        let mut app = IpoptApplication::new();
        app.initialize().unwrap();
        app.options_mut()
            .set_integer_value("print_level", 0, true, true)
            .unwrap();
        app.options_mut()
            .set_integer_value("max_iter", 500, true, true)
            .unwrap();
        if let Some(n) = acceptable_iter {
            app.options_mut()
                .set_integer_value("acceptable_iter", n, true, true)
                .unwrap();
            // The stall stop would end the first attempt with a status the
            // fallback does not retry; the branch under test is the retry.
            app.options_mut()
                .set_integer_value("stall_stop_iters", 0, true, true)
                .unwrap();
        }
        let t = Rc::new(RefCell::new(Fit::new(fnz, gnz)));
        let _ = app.optimize_tnlp(Rc::clone(&t) as Rc<RefCell<dyn TNLP>>);
        let ss = app.statistics();
        assert_eq!(
            ss.mu_strategy_fallback.as_ref().map(|r| r.promoted),
            promoted,
            "the premise: f noise {fnz:e}, g noise {gnz:e} takes this branch"
        );
        let b = t.borrow();
        assert_eq!(ss.num_obj_grad_evals as usize, b.n_g);
        assert_eq!(ss.num_obj_evals as usize, b.n_f);
        assert_eq!(ss.num_hess_evals as usize, b.n_h);
    }
}

const X_REF: [f64; 2] = [0.980_747_771_572_5, 1.049_278_138_201_4];

#[test]
fn noisy_gradient_does_not_cost_a_gradient_per_trial() {
    // `acceptable_iter = 0`: no acceptable-level stop, so the solve stays in
    // the noise-limited regime, where the guard acts, for hundreds of
    // iterations (see the module comment).
    for (fnz, gnz) in [(1e-8, 1e-8), (1e-10, 1e-8)] {
        let (st, it, _nf, ng, nh, x) = run(fnz, gnz, true, Some(0));
        assert!(
            it >= 100,
            "the premise: f noise {fnz:e}, g noise {gnz:e} stays in the regime \
             ({st:?} after {it} iterations)"
        );
        assert!(
            ng <= 3 * nh,
            "f noise {fnz:e}, g noise {gnz:e}: {ng} gradients for {nh} Hessians ({st:?}, {it} iterations)"
        );
        for k in 0..2 {
            assert!((x[k] - X_REF[k]).abs() < 1e-6, "x = {x:?}");
        }
    }
}

#[test]
fn exact_gradient_slope_test_still_accepts() {
    // f noisy, gradient exact: the noise-limited mode turns on and its slope
    // test passes, which is gh#1016's benefit (9 iterations against 16).
    let (st_on, it_on, ..) = run(1e-8, 0.0, true, None);
    let (st_off, it_off, ..) = run(1e-8, 0.0, false, None);
    assert!(
        matches!(st_on, ApplicationReturnStatus::SolveSucceeded),
        "{st_on:?}"
    );
    assert!(
        matches!(st_off, ApplicationReturnStatus::SolveSucceeded),
        "{st_off:?}"
    );
    assert!(it_on < it_off, "wolfe on {it_on}, off {it_off}");
}

/// gh#1373, the stopping half (see the module comment). The reporter's
/// criterion, on this model: stop, at the minimum, with at most two gradients
/// per Hessian over the whole run. The other branch, a solve whose objective
/// is not noise-limited still having its wandering streak refused, is
/// `a_wandering_streak_refuses_acceptable_termination` in
/// `conv_check/opt_error.rs` and the gh #533 tests.
#[test]
fn a_noise_limited_solve_stops_at_the_minimum() {
    for (fnz, gnz) in [(1e-8, 1e-8), (1e-10, 1e-8), (1e-9, 3e-9)] {
        let (st, it, _nf, ng, nh, x) = run(fnz, gnz, true, None);
        assert!(
            matches!(
                st,
                ApplicationReturnStatus::SolvedToAcceptableLevel
                    | ApplicationReturnStatus::SolveSucceeded
            ),
            "f noise {fnz:e}, g noise {gnz:e}: {st:?} after {it} iterations"
        );
        assert!(
            it <= 60,
            "f noise {fnz:e}, g noise {gnz:e}: {it} iterations; the minimum is reached by \
             about iteration 6"
        );
        assert!(
            ng <= 2 * nh,
            "f noise {fnz:e}, g noise {gnz:e}: {ng} gradients for {nh} Hessians"
        );
        for k in 0..2 {
            assert!((x[k] - X_REF[k]).abs() < 1e-6, "x = {x:?}");
        }
    }
}

/// gh#1373, the case the acceptable-level stop cannot reach: gradient noise
/// above `acceptable_tol`, so no iterate is ever acceptable (the reporter's
/// real model scatters `|g|_inf` by 0.14 at its minimum). Before the stall
/// stop each of these ran to `max_iter` at the minimum. Now the solve ends
/// with `Search_Direction_Becomes_Too_Small` and the `stall_stop` warning
/// once neither the error nor the objective has set a new low for
/// `stall_stop_iters` iterations, at a point within the gradient's noise of
/// the minimum. The clean-`f` cases are the ones gh#1016's noise mode never
/// recognises (the objective is exact), which is why the stop does not wait
/// for that mode.
///
/// The objective-call bounds pin the line search's two gh#1373 savings. The
/// uphill skip (`uphill_skip_alpha`) took the 1e-3 cases from 14.5 and 14.4
/// objective calls per iteration to 10.9 and 10.8. The warm start inside a
/// stall (`warm_start_alpha`) then took the three runs together from 1349
/// calls to 1028. The null-step rule (`crate::stall_stop`, scipy's `xtol`)
/// then ended them in 22, 11 and 9 iterations instead of 48, 38 and 37: 429
/// calls in all, against 13, 14 and 14 residual evaluations for scipy's TRF
/// on the same model, which stops at 9.2e-5, 1.9e-4 and 3.3e-4 from the
/// minimum where these stop at 5.7e-5, 4.6e-5 and 2.9e-4.
#[test]
fn a_gradient_noisy_past_acceptable_tol_solve_stops_at_the_floor() {
    let mut total_f = 0;
    for (fnz, gnz) in [(4e-9, 1e-4), (0.0, 1e-3), (4e-9, 1e-3)] {
        let mut app = IpoptApplication::new();
        app.initialize().unwrap();
        app.options_mut()
            .set_integer_value("print_level", 0, true, true)
            .unwrap();
        // Opt-in since review of #1374 (default 0).
        app.options_mut()
            .set_integer_value("stall_stop_iters", 15, true, true)
            .unwrap();
        app.options_mut()
            .set_integer_value("max_iter", 500, true, true)
            .unwrap();
        let t = Rc::new(RefCell::new(Fit::new(fnz, gnz)));
        let st = app.optimize_tnlp(Rc::clone(&t) as Rc<RefCell<dyn TNLP>>);
        let warned = app
            .statistics()
            .warnings
            .iter()
            .any(|w| w.starts_with("stall_stop:"));
        let reason = app.statistics().stall_stop.clone();
        let b = t.borrow();
        let (it, nf, ng, nh, x) = (b.iters, b.n_f, b.n_g, b.n_h, b.x.clone());
        let case =
            format!("f noise {fnz:e}, g noise {gnz:e}: {st:?}, it {it}, f {nf}, g {ng}, h {nh}");
        assert!(
            matches!(st, ApplicationReturnStatus::SearchDirectionBecomesTooSmall),
            "{case}"
        );
        assert!(warned, "{case}: no stall_stop warning");
        // The machine-readable flag a caller branches on (discopt maps the
        // shared status to an iteration limit otherwise).
        eprintln!("{case}: stall_stop = {reason:?}");
        assert!(
            matches!(reason.as_deref(), Some("null_steps" | "window")),
            "{case}: stall_stop flag {reason:?}"
        );
        assert!(it <= 30, "{case}");
        assert!(ng <= 2 * nh, "{case}");
        assert!(nf <= 12 * it, "{case}: objective calls per iteration");
        total_f += nf;
        // The gradient's own scatter here is ~1e-2 against a curvature of
        // order 10, so 2e-3 is the noise floor's radius, not a tolerance
        // picked to pass.
        let d = ((x[0] - X_REF[0]).powi(2) + (x[1] - X_REF[1]).powi(2)).sqrt();
        assert!(d < 2e-3, "{case}: distance {d:e} from the minimum");
    }
    assert!(
        total_f <= 500,
        "{total_f} objective calls over the three runs"
    );
}

/// The other branch: an exact gradient converges and the stall stop never
/// speaks, whether the objective is exact or noise-limited.
#[test]
fn a_converging_solve_is_not_stalled() {
    for fnz in [0.0, 1e-8] {
        let mut app = IpoptApplication::new();
        app.initialize().unwrap();
        app.options_mut()
            .set_integer_value("print_level", 0, true, true)
            .unwrap();
        // Opt-in since review of #1374 (default 0).
        app.options_mut()
            .set_integer_value("stall_stop_iters", 15, true, true)
            .unwrap();
        let t = Rc::new(RefCell::new(Fit::new(fnz, 0.0)));
        let st = app.optimize_tnlp(Rc::clone(&t) as Rc<RefCell<dyn TNLP>>);
        assert!(
            matches!(st, ApplicationReturnStatus::SolveSucceeded),
            "f noise {fnz:e}: {st:?}"
        );
        assert!(
            !app.statistics()
                .warnings
                .iter()
                .any(|w| w.starts_with("stall_stop:")),
            "f noise {fnz:e}: stall_stop warned on a converging solve"
        );
        assert_eq!(
            app.statistics().stall_stop,
            None,
            "f noise {fnz:e}: stall_stop flag set on a converging solve"
        );
    }
}

/// The flag's other branch. Every case above stops on the null-step rule;
/// these two (found by scanning f noise 0..1e-6 against g noise 3e-5..3e-2,
/// where 33 of 35 cells read `null_steps`) never have two backtracked null
/// steps between error lows and stop on the window instead. A caller reads
/// the same status either way, so both values must reach the report.
#[test]
fn a_stall_without_null_steps_stops_on_the_window() {
    for (fnz, gnz) in [(1e-7, 3e-5), (1e-9, 1e-4)] {
        let mut app = IpoptApplication::new();
        app.initialize().unwrap();
        app.options_mut()
            .set_integer_value("print_level", 0, true, true)
            .unwrap();
        // Opt-in since review of #1374 (default 0).
        app.options_mut()
            .set_integer_value("stall_stop_iters", 15, true, true)
            .unwrap();
        app.options_mut()
            .set_integer_value("max_iter", 500, true, true)
            .unwrap();
        let t = Rc::new(RefCell::new(Fit::new(fnz, gnz)));
        let st = app.optimize_tnlp(Rc::clone(&t) as Rc<RefCell<dyn TNLP>>);
        let stats = app.statistics();
        let b = t.borrow();
        let case = format!("f noise {fnz:e}, g noise {gnz:e}: {st:?}, it {}", b.iters);
        assert!(
            matches!(st, ApplicationReturnStatus::SearchDirectionBecomesTooSmall),
            "{case}"
        );
        assert_eq!(stats.stall_stop.as_deref(), Some("window"), "{case}");
        assert!(
            stats
                .warnings
                .iter()
                .any(|w| w.starts_with("stall_stop:") && w.contains("stall_stop_iters")),
            "{case}: {:?}",
            stats.warnings
        );
        let d = ((b.x[0] - X_REF[0]).powi(2) + (b.x[1] - X_REF[1]).powi(2)).sqrt();
        assert!(d < 2e-3, "{case}: distance {d:e} from the minimum");
    }
}
