//! gh#1324 — the targeted Gondzio multiple-centrality corrector
//! (`gondzio_mcc`).
//!
//! The model is the issue's: a 200-interval explicit-Euler collocation of
//! the Van der Pol optimal-control problem (n = 602, m = 400) with boxes on
//! every state and control, solved under `mu_strategy = monotone`. Its
//! early iterations are cut short by the fraction-to-the-boundary rule,
//! which is the step the corrector acts on.
//!
//! The corrector branches on whether the primal step is truncated below
//! 0.75; the VdP run takes both branches (truncated core iterations, full
//! steps near the end). A bound-free model never reaches it at all and must
//! be unchanged — `unconstrained_problem_is_untouched`.

use pounce_algorithm::application::IpoptApplication;
use pounce_common::types::{Index, Number};
use pounce_nlp::return_codes::ApplicationReturnStatus;
use pounce_nlp::tnlp::{
    BoundsInfo, IndexStyle, IpoptCq, IpoptData, NlpInfo, Solution, SparsityRequest, StartingPoint,
    TNLP,
};
use std::cell::RefCell;
use std::rc::Rc;

struct VdpOcp {
    n_int: usize,
    dt: Number,
    bounded: bool,
    final_obj: Number,
}

impl VdpOcp {
    fn new(n_int: usize, t_end: Number, bounded: bool) -> Self {
        Self {
            n_int,
            dt: t_end / (n_int as Number),
            bounded,
            final_obj: Number::NAN,
        }
    }
    fn ix1(&self, k: usize) -> usize {
        k
    }
    fn ix2(&self, k: usize) -> usize {
        self.n_int + 1 + k
    }
    fn iu(&self, k: usize) -> usize {
        2 * (self.n_int + 1) + k
    }
}

impl TNLP for VdpOcp {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        Some(NlpInfo {
            n: (3 * self.n_int + 2) as Index,
            m: (2 * self.n_int) as Index,
            nnz_jac_g: (7 * self.n_int) as Index,
            nnz_h_lag: (4 * self.n_int + 2) as Index,
            index_style: IndexStyle::C,
        })
    }
    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        b.x_l.fill(-1e20);
        b.x_u.fill(1e20);
        if self.bounded {
            for k in 0..=self.n_int {
                b.x_l[self.ix1(k)] = -0.25;
                b.x_u[self.ix1(k)] = 1.5;
                b.x_l[self.ix2(k)] = -1.5;
                b.x_u[self.ix2(k)] = 1.5;
            }
            for k in 0..self.n_int {
                b.x_l[self.iu(k)] = -1.0;
                b.x_u[self.iu(k)] = 1.0;
            }
        }
        b.x_l[self.ix1(0)] = 0.0;
        b.x_u[self.ix1(0)] = 0.0;
        b.x_l[self.ix2(0)] = 1.0;
        b.x_u[self.ix2(0)] = 1.0;
        b.g_l.fill(0.0);
        b.g_u.fill(0.0);
        true
    }
    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        for k in 0..=self.n_int {
            sp.x[self.ix1(k)] = 0.5;
            sp.x[self.ix2(k)] = 1.0;
        }
        for k in 0..self.n_int {
            sp.x[self.iu(k)] = 0.0;
        }
        sp.x[self.ix1(0)] = 0.0;
        sp.x[self.ix2(0)] = 1.0;
        true
    }
    fn eval_f(&mut self, x: &[Number], _new_x: bool) -> Option<Number> {
        let f = (0..self.n_int)
            .map(|k| {
                let (x1, x2, u) = (x[self.ix1(k)], x[self.ix2(k)], x[self.iu(k)]);
                self.dt * (x1 * x1 + x2 * x2 + 0.05 * u * u)
            })
            .sum();
        Some(f)
    }
    fn eval_grad_f(&mut self, x: &[Number], _new_x: bool, grad_f: &mut [Number]) -> bool {
        grad_f.fill(0.0);
        for k in 0..self.n_int {
            grad_f[self.ix1(k)] = 2.0 * self.dt * x[self.ix1(k)];
            grad_f[self.ix2(k)] = 2.0 * self.dt * x[self.ix2(k)];
            grad_f[self.iu(k)] = 0.1 * self.dt * x[self.iu(k)];
        }
        true
    }
    fn eval_g(&mut self, x: &[Number], _new_x: bool, g: &mut [Number]) -> bool {
        let dt = self.dt;
        for k in 0..self.n_int {
            let (x1, x2, u) = (x[self.ix1(k)], x[self.ix2(k)], x[self.iu(k)]);
            g[2 * k] = x[self.ix1(k + 1)] - x1 - dt * ((1.0 - x2 * x2) * x1 - x2 + u);
            g[2 * k + 1] = x[self.ix2(k + 1)] - x2 - dt * x1;
        }
        true
    }
    fn eval_jac_g(&mut self, x: Option<&[Number]>, _new_x: bool, req: SparsityRequest<'_>) -> bool {
        let dt = self.dt;
        match req {
            SparsityRequest::Structure { irow, jcol } => {
                let mut p = 0;
                for k in 0..self.n_int {
                    let (r1, r2) = ((2 * k) as Index, (2 * k + 1) as Index);
                    for (r, c) in [
                        (r1, self.ix1(k + 1)),
                        (r1, self.ix1(k)),
                        (r1, self.ix2(k)),
                        (r1, self.iu(k)),
                        (r2, self.ix2(k + 1)),
                        (r2, self.ix2(k)),
                        (r2, self.ix1(k)),
                    ] {
                        irow[p] = r;
                        jcol[p] = c as Index;
                        p += 1;
                    }
                }
            }
            SparsityRequest::Values { values } => {
                let x = x.unwrap();
                let mut p = 0;
                for k in 0..self.n_int {
                    let (x1, x2) = (x[self.ix1(k)], x[self.ix2(k)]);
                    for v in [
                        1.0,
                        -1.0 - dt * (1.0 - x2 * x2),
                        dt * (2.0 * x1 * x2 + 1.0),
                        -dt,
                        1.0,
                        -1.0,
                        -dt,
                    ] {
                        values[p] = v;
                        p += 1;
                    }
                }
            }
        }
        true
    }
    fn eval_h(
        &mut self,
        x: Option<&[Number]>,
        _new_x: bool,
        obj_factor: Number,
        lambda: Option<&[Number]>,
        _new_lambda: bool,
        req: SparsityRequest<'_>,
    ) -> bool {
        let dt = self.dt;
        match req {
            SparsityRequest::Structure { irow, jcol } => {
                let mut p = 0;
                for k in 0..self.n_int {
                    let (i1, i2, iu) = (
                        self.ix1(k) as Index,
                        self.ix2(k) as Index,
                        self.iu(k) as Index,
                    );
                    for (r, c) in [(i1, i1), (i2, i2), (i2, i1), (iu, iu)] {
                        irow[p] = r;
                        jcol[p] = c;
                        p += 1;
                    }
                }
                irow[p] = self.ix1(self.n_int) as Index;
                jcol[p] = irow[p];
                p += 1;
                irow[p] = self.ix2(self.n_int) as Index;
                jcol[p] = irow[p];
            }
            SparsityRequest::Values { values } => {
                let (x, lambda) = (x.unwrap(), lambda.unwrap());
                let mut p = 0;
                for k in 0..self.n_int {
                    let (x1, x2, l1) = (x[self.ix1(k)], x[self.ix2(k)], lambda[2 * k]);
                    for v in [
                        2.0 * dt * obj_factor,
                        2.0 * dt * obj_factor + l1 * (2.0 * dt * x1),
                        l1 * (2.0 * dt * x2),
                        0.1 * dt * obj_factor,
                    ] {
                        values[p] = v;
                        p += 1;
                    }
                }
                values[p] = 0.0;
                values[p + 1] = 0.0;
            }
        }
        true
    }
    fn finalize_solution(&mut self, sol: Solution<'_>, _data: &IpoptData, _cq: &IpoptCq) {
        self.final_obj = sol.obj_value;
    }
}

fn solve(bounded: bool, btf: Number, mcc: Option<&str>) -> (ApplicationReturnStatus, i32, Number) {
    let (s, it, f, _) = solve_with(bounded, btf, mcc, "monotone");
    (s, it, f)
}

fn solve_with(
    bounded: bool,
    btf: Number,
    mcc: Option<&str>,
    mu_strategy: &str,
) -> (ApplicationReturnStatus, i32, Number, Vec<String>) {
    let mut app = IpoptApplication::new();
    let o = app.options_mut();
    o.set_integer_value("print_level", 0, true, true).unwrap();
    o.set_string_value("linear_solver", "feral", true, true)
        .unwrap();
    o.set_string_value("mu_strategy", mu_strategy, true, true)
        .unwrap();
    o.set_numeric_value("barrier_tol_factor", btf, true, true)
        .unwrap();
    o.set_numeric_value("tol", 1e-6, true, true).unwrap();
    if let Some(v) = mcc {
        o.set_string_value("gondzio_mcc", v, true, true).unwrap();
    }
    let _ = app.initialize();
    let prob = Rc::new(RefCell::new(VdpOcp::new(200, 10.0, bounded)));
    let status = app.optimize_tnlp(Rc::clone(&prob) as Rc<RefCell<dyn TNLP>>);
    let iters = app.statistics().iteration_count;
    let obj = prob.borrow().final_obj;
    let warnings = app.statistics().warnings.clone();
    eprintln!(
        "bounded={bounded} btf={btf} mcc={mcc:?} mu={mu_strategy}: {status:?} iters={iters} obj={obj:.7}"
    );
    (status, iters, obj, warnings)
}

fn succeeded(s: ApplicationReturnStatus) -> bool {
    matches!(s, ApplicationReturnStatus::SolveSucceeded)
}

/// The issue's A/B. Both arms must solve to the same objective, and with
/// `barrier_tol_factor = 1000` (where the issue measured 16 → 8) the
/// corrector must save iterations.
#[test]
fn vdp_gondzio_mcc_ab() {
    for &btf in &[10.0, 1000.0] {
        let (s0, it0, f0) = solve(true, btf, Some("no"));
        let (s1, it1, f1) = solve(true, btf, Some("yes"));
        assert!(succeeded(s0) && succeeded(s1), "{s0:?} / {s1:?}");
        assert!((f0 - f1).abs() <= 1e-4 * f0.abs().max(1.0), "{f0} vs {f1}");
        if btf == 1000.0 {
            assert!(
                it1 < it0,
                "btf=1000: gondzio_mcc took {it1} iterations vs {it0}"
            );
        }
    }
}

/// Off by default: not setting the option is bit-for-bit `gondzio_mcc=no`.
#[test]
fn default_is_off() {
    let (s0, it0, f0) = solve(true, 1000.0, None);
    let (s1, it1, f1) = solve(true, 1000.0, Some("no"));
    assert_eq!(s0, s1);
    assert_eq!(it0, it1);
    assert_eq!(f0.to_bits(), f1.to_bits());
}

/// No bound pairs → the corrector never runs, so the option is a no-op.
#[test]
fn unconstrained_problem_is_untouched() {
    let (s0, it0, f0) = solve(false, 10.0, Some("no"));
    let (s1, it1, f1) = solve(false, 10.0, Some("yes"));
    assert_eq!(s0, s1);
    assert_eq!(it0, it1);
    assert_eq!(f0.to_bits(), f1.to_bits());
}

/// gh#1324 review item 2: under adaptive μ the option is dropped, and the
/// solve says so with a `gondzio_mcc_ignored` warning instead of doing
/// nothing silently. Under monotone μ, and when the option is off, there is
/// no such warning.
#[test]
fn dropped_option_is_reported() {
    let has = |w: &[String]| w.iter().any(|x| x.starts_with("gondzio_mcc_ignored:"));
    let (_, _, _, w) = solve_with(true, 10.0, Some("yes"), "adaptive");
    assert!(
        has(&w),
        "no gondzio_mcc_ignored warning under adaptive: {w:?}"
    );
    let (_, _, _, w) = solve_with(true, 10.0, Some("no"), "adaptive");
    assert!(!has(&w), "{w:?}");
    let (_, _, _, w) = solve_with(true, 10.0, Some("yes"), "monotone");
    assert!(!has(&w), "{w:?}");
}
