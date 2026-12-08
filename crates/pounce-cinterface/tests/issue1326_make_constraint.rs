//! gh#1326: `fixed_variable_treatment=make_constraint` is implemented as
//! Ipopt 3.14 does it, instead of silently running as `make_parameter`.
//!
//! The reference is Ipopt 3.14.20 itself (Ipopt_jll, MUMPS 5.9.1), run on
//! the two models below. `min (x1-1)² + (x2-2)² + s·x1·x3²` subject to
//! `x1 + x2 + x3 = 4` and `x1·x2 ≥ 1`, with `x1 ∈ [-10, 10]`, `x2 ∈ [0, 3]`,
//! and `x3` fixed at 0.5 (`x_L = x_U = 0.5`) but started at 2.0. With
//! `s = +1` the fixed variable's multiplier is on its lower bound, and with
//! `s = −1` on its upper. Under `make_constraint`, Ipopt:
//!
//! | | s = +1 | s = −1 |
//! |---|---|---|
//! | `x` | (1.1875, 2.3125, 0.5) | (1.3125, 2.1875, 0.5) |
//! | objective | 0.4296875 | −0.1953125 |
//! | `λ` (user rows only) | (−0.625, 0) | (−0.375, 0) |
//! | `z_L[x3]`, `z_U[x3]` | 0.5625, 0 | 0, 1.6875 |
//! | iterations | 18 (17 under make_parameter) | 19 (20) |
//!
//! Its banner counts 3 variables, 2 of them bounded (the fixed variable has
//! no bounds), 2 equality rows and 4 equality-Jacobian nonzeros. Its
//! iteration-0 primal infeasibility is 1.99 (the fixed variable starts at
//! the user's 2.0, not at 0.5) against 3.49 under `make_parameter`.
//!
//! Branches: the interior-point arm in both multiplier signs, with and
//! without user row scaling (whose factor vector must cover the extra row);
//! the active-set SQP arm, its working-set getter and a warm start with
//! multipliers (which indexed past its multiplier vector before this fix);
//! and sensitivity, which refuses the treatment until its follow-up.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use pounce_cinterface::solver::{
    IpoptCreateSolver, IpoptFreeSolver, IpoptSolverParametricStep, IpoptSolverSolve,
};
use pounce_cinterface::*;
use std::ffi::{CString, c_void};

const TRUE: Bool = 1;

/// The sign `s` of the `x1·x3²` term.
struct Model {
    s: Number,
}

unsafe fn model<'a>(u: *mut c_void) -> &'a Model {
    unsafe { &*(u as *const Model) }
}

unsafe extern "C" fn eval_f(
    _n: Index,
    x: *const Number,
    _new_x: Bool,
    obj: *mut Number,
    u: *mut c_void,
) -> Bool {
    unsafe {
        let s = model(u).s;
        let x = std::slice::from_raw_parts(x, 3);
        *obj = (x[0] - 1.0).powi(2) + (x[1] - 2.0).powi(2) + s * x[0] * x[2] * x[2];
    }
    TRUE
}

unsafe extern "C" fn eval_grad_f(
    _n: Index,
    x: *const Number,
    _new_x: Bool,
    grad: *mut Number,
    u: *mut c_void,
) -> Bool {
    unsafe {
        let s = model(u).s;
        let x = std::slice::from_raw_parts(x, 3);
        let g = std::slice::from_raw_parts_mut(grad, 3);
        g[0] = 2.0 * (x[0] - 1.0) + s * x[2] * x[2];
        g[1] = 2.0 * (x[1] - 2.0);
        g[2] = 2.0 * s * x[0] * x[2];
    }
    TRUE
}

unsafe extern "C" fn eval_g(
    _n: Index,
    x: *const Number,
    _new_x: Bool,
    _m: Index,
    g: *mut Number,
    _u: *mut c_void,
) -> Bool {
    unsafe {
        let x = std::slice::from_raw_parts(x, 3);
        let g = std::slice::from_raw_parts_mut(g, 2);
        g[0] = x[0] + x[1] + x[2];
        g[1] = x[0] * x[1];
    }
    TRUE
}

unsafe extern "C" fn eval_jac_g(
    _n: Index,
    x: *const Number,
    _new_x: Bool,
    _m: Index,
    _nele: Index,
    irow: *mut Index,
    jcol: *mut Index,
    values: *mut Number,
    _u: *mut c_void,
) -> Bool {
    unsafe {
        if values.is_null() {
            let (r, c) = ([0, 0, 0, 1, 1], [0, 1, 2, 0, 1]);
            for k in 0..5 {
                *irow.add(k) = r[k];
                *jcol.add(k) = c[k];
            }
        } else {
            let x = std::slice::from_raw_parts(x, 3);
            let v = std::slice::from_raw_parts_mut(values, 5);
            v.copy_from_slice(&[1.0, 1.0, 1.0, x[1], x[0]]);
        }
    }
    TRUE
}

unsafe extern "C" fn eval_h(
    _n: Index,
    x: *const Number,
    _new_x: Bool,
    obj_factor: Number,
    _m: Index,
    lambda: *const Number,
    _new_lambda: Bool,
    _nele: Index,
    irow: *mut Index,
    jcol: *mut Index,
    values: *mut Number,
    u: *mut c_void,
) -> Bool {
    unsafe {
        if values.is_null() {
            let (r, c) = ([0, 1, 1, 2, 2], [0, 0, 1, 0, 2]);
            for k in 0..5 {
                *irow.add(k) = r[k];
                *jcol.add(k) = c[k];
            }
        } else {
            let s = model(u).s;
            let x = std::slice::from_raw_parts(x, 3);
            let l = std::slice::from_raw_parts(lambda, 2);
            let v = std::slice::from_raw_parts_mut(values, 5);
            v.copy_from_slice(&[
                2.0 * obj_factor,
                l[1],
                2.0 * obj_factor,
                2.0 * obj_factor * s * x[2],
                2.0 * obj_factor * s * x[0],
            ]);
        }
    }
    TRUE
}

fn problem(options: &[(&str, &str)]) -> IpoptProblem {
    let (xl, xu) = ([-10.0, 0.0, 0.5], [10.0, 3.0, 0.5]);
    let (gl, gu) = ([4.0, 1.0], [4.0, 2e19]);
    let prob = unsafe {
        CreateIpoptProblem(
            3,
            xl.as_ptr(),
            xu.as_ptr(),
            2,
            gl.as_ptr(),
            gu.as_ptr(),
            5,
            5,
            0,
            Some(eval_f),
            Some(eval_g),
            Some(eval_grad_f),
            Some(eval_jac_g),
            Some(eval_h),
        )
    };
    assert!(!prob.is_null());
    let level = CString::new("print_level").unwrap();
    assert_eq!(unsafe { AddIpoptIntOption(prob, level.as_ptr(), 0) }, TRUE);
    for (k, v) in options {
        let (k, v) = (CString::new(*k).unwrap(), CString::new(*v).unwrap());
        assert_eq!(
            unsafe { AddIpoptStrOption(prob, k.as_ptr(), v.as_ptr()) },
            TRUE,
            "{k:?}={v:?}"
        );
    }
    prob
}

struct Solved {
    status: i32,
    x: [Number; 3],
    obj: Number,
    lambda: [Number; 2],
    z_l: [Number; 3],
    z_u: [Number; 3],
    iters: Index,
}

fn solve(prob: IpoptProblem, m: &Model) -> Solved {
    let mut x = [0.0, 0.0, 2.0];
    let (mut obj, mut g, mut lambda) = (0.0, [0.0; 2], [0.0; 2]);
    let (mut z_l, mut z_u) = ([0.0; 3], [0.0; 3]);
    let status = unsafe {
        IpoptSolve(
            prob,
            x.as_mut_ptr(),
            g.as_mut_ptr(),
            &mut obj,
            lambda.as_mut_ptr(),
            z_l.as_mut_ptr(),
            z_u.as_mut_ptr(),
            m as *const Model as *mut c_void,
        )
    };
    let iters = unsafe { GetIpoptIterCount(prob) };
    Solved {
        status: status as i32,
        x,
        obj,
        lambda,
        z_l,
        z_u,
        iters,
    }
}

fn close(a: &[Number], b: &[Number], tol: Number) -> bool {
    a.iter().zip(b).all(|(p, q)| (p - q).abs() <= tol)
}

/// Ipopt's answers for one sign `s`: `(x, obj, λ, z_L[x3], z_U[x3])`.
fn ipopt_answer(s: Number) -> ([Number; 3], Number, [Number; 2], Number, Number) {
    if s > 0.0 {
        ([1.1875, 2.3125, 0.5], 0.4296875, [-0.625, 0.0], 0.5625, 0.0)
    } else {
        (
            [1.3125, 2.1875, 0.5],
            -0.1953125,
            [-0.375, 0.0],
            0.0,
            1.6875,
        )
    }
}

#[test]
fn interior_point_matches_ipopt_in_both_multiplier_signs() {
    for s in [1.0, -1.0] {
        let m = Model { s };
        let (x, obj, lambda, zl3, zu3) = ipopt_answer(s);
        for opts in [
            &[("fixed_variable_treatment", "make_constraint")][..],
            &[("fixed_variable_treatment", "make_parameter")][..],
        ] {
            let prob = problem(opts);
            let r = solve(prob, &m);
            unsafe { FreeIpoptProblem(prob) };
            assert_eq!(r.status, 0, "s={s} {opts:?}");
            assert!(close(&r.x, &x, 1e-7), "s={s} {opts:?}: x = {:?}", r.x);
            assert!(
                (r.obj - obj).abs() <= 1e-8,
                "s={s} {opts:?}: obj = {}",
                r.obj
            );
            assert!(
                close(&r.lambda, &lambda, 1e-7),
                "s={s} {opts:?}: λ = {:?}",
                r.lambda
            );
            assert!(
                (r.z_l[2] - zl3).abs() <= 1e-7 && (r.z_u[2] - zu3).abs() <= 1e-7,
                "s={s} {opts:?}: z_L = {:?}, z_U = {:?}",
                r.z_l,
                r.z_u
            );
        }
    }
}

/// The path differs from make_parameter's, and is Ipopt 3.14.20's to the
/// iteration: 18 against 17 for `s = +1`, 19 against 20 for `s = −1`.
#[test]
fn make_constraint_takes_ipopt_s_path() {
    for (s, want_mc, want_mp) in [(1.0, 18, 17), (-1.0, 19, 20)] {
        let m = Model { s };
        let iters = |t: &str| {
            let prob = problem(&[("fixed_variable_treatment", t)]);
            let r = solve(prob, &m);
            unsafe { FreeIpoptProblem(prob) };
            assert_eq!(r.status, 0);
            r.iters
        };
        let (mc, mp) = (iters("make_constraint"), iters("make_parameter"));
        assert_eq!(
            (mc, mp),
            (want_mc, want_mp),
            "s={s}: (make_constraint, make_parameter)"
        );
    }
}

/// The starting point: under make_constraint the fixed variable starts at
/// the user's value (2.0), not at its fixed value, so the iteration-0 primal
/// infeasibility is `x1 + x2 + 2.0 − 4` at the pushed start: Ipopt 3.14.20
/// reports 1.99, and 3.49 under make_parameter. The banner's counts are
/// pinned in `pounce-solve-report` (`collect_stats`), which this C test
/// cannot read: the banner goes to stdout, not to the output file.
static INF_PR0: std::sync::Mutex<Option<Number>> = std::sync::Mutex::new(None);

unsafe extern "C" fn record_inf_pr0(
    _alg_mod: Index,
    iter_count: Index,
    _obj_value: Number,
    inf_pr: Number,
    _inf_du: Number,
    _mu: Number,
    _d_norm: Number,
    _regularization_size: Number,
    _alpha_du: Number,
    _alpha_pr: Number,
    _ls_trials: Index,
    _user_data: *mut c_void,
) -> Bool {
    if iter_count == 0 {
        *INF_PR0.lock().unwrap() = Some(inf_pr);
    }
    TRUE
}

#[test]
fn the_fixed_variable_starts_at_the_user_s_value() {
    let inf_pr0 = |t: &str| {
        let prob = problem(&[("fixed_variable_treatment", t)]);
        assert_eq!(
            unsafe { SetIntermediateCallback(prob, Some(record_inf_pr0)) },
            TRUE
        );
        *INF_PR0.lock().unwrap() = None;
        let r = solve(prob, &Model { s: 1.0 });
        unsafe { FreeIpoptProblem(prob) };
        assert_eq!(r.status, 0);
        INF_PR0.lock().unwrap().expect("no iteration-0 callback")
    };
    let (mc, mp) = (inf_pr0("make_constraint"), inf_pr0("make_parameter"));
    assert!((mc - 1.99).abs() < 0.01, "make_constraint inf_pr[0] = {mc}");
    assert!((mp - 3.49).abs() < 0.01, "make_parameter inf_pr[0] = {mp}");
}

/// User row scaling: the c-scale vector must cover the appended row (it was
/// built from the user's rows only).
#[test]
fn user_row_scaling_covers_the_appended_row() {
    let m = Model { s: 1.0 };
    let prob = problem(&[
        ("fixed_variable_treatment", "make_constraint"),
        ("nlp_scaling_method", "user-scaling"),
    ]);
    let g_scaling = [2.0, 3.0];
    assert_eq!(
        unsafe { SetIpoptProblemScaling(prob, 1.0, std::ptr::null(), g_scaling.as_ptr()) },
        TRUE
    );
    let r = solve(prob, &m);
    unsafe { FreeIpoptProblem(prob) };
    let (x, _, lambda, zl3, _) = ipopt_answer(1.0);
    assert_eq!(r.status, 0);
    assert!(close(&r.x, &x, 1e-7), "x = {:?}", r.x);
    assert!(close(&r.lambda, &lambda, 1e-7), "λ = {:?}", r.lambda);
    assert!((r.z_l[2] - zl3).abs() <= 1e-7, "z_L = {:?}", r.z_l);
}

/// The active-set SQP arm: same answer, a working set in user order with
/// the fixed variable `Fixed`, and a warm start with multipliers.
#[test]
fn active_set_sqp_working_set_and_warm_start() {
    let m = Model { s: 1.0 };
    let opts = [
        ("fixed_variable_treatment", "make_constraint"),
        ("algorithm", "active-set-sqp"),
    ];
    let prob = problem(&opts);
    let r = solve(prob, &m);
    let (x, _, lambda, zl3, _) = ipopt_answer(1.0);
    assert_eq!(r.status, 0);
    assert!(close(&r.x, &x, 1e-6), "x = {:?}", r.x);
    assert!(close(&r.lambda, &lambda, 1e-6), "λ = {:?}", r.lambda);
    assert!((r.z_l[2] - zl3).abs() <= 1e-6, "z_L = {:?}", r.z_l);
    let (mut bounds, mut cons) = ([-1 as IpoptBoundStatus; 3], [-1 as IpoptConsStatus; 2]);
    let ok = unsafe { IpoptGetWorkingSet(prob, bounds.as_mut_ptr(), cons.as_mut_ptr()) };
    assert_eq!(ok, TRUE, "the working set was not published in user order");
    assert_eq!(bounds[2], 3, "x3 should read Fixed: {bounds:?}");
    assert_eq!(
        cons[0], 3,
        "the equality row should read Equality: {cons:?}"
    );

    // Warm start from the solution, multipliers included: the staged
    // multiplier vector is now sized to the algorithm's rows.
    assert_eq!(
        unsafe { IpoptSetWarmStartWorkingSet(prob, bounds.as_ptr(), cons.as_ptr()) },
        TRUE
    );
    let wsip = CString::new("warm_start_init_point").unwrap();
    let yes = CString::new("yes").unwrap();
    assert_eq!(
        unsafe { AddIpoptStrOption(prob, wsip.as_ptr(), yes.as_ptr()) },
        TRUE
    );
    let mut x0 = r.x;
    let (mut obj, mut g) = (0.0, [0.0; 2]);
    let (mut lam, mut zl, mut zu) = (r.lambda, r.z_l, r.z_u);
    let status = unsafe {
        IpoptSolve(
            prob,
            x0.as_mut_ptr(),
            g.as_mut_ptr(),
            &mut obj,
            lam.as_mut_ptr(),
            zl.as_mut_ptr(),
            zu.as_mut_ptr(),
            &m as *const Model as *mut c_void,
        )
    };
    let warm_iters = unsafe { GetIpoptIterCount(prob) };
    unsafe { FreeIpoptProblem(prob) };
    assert_eq!(status as i32, 0);
    assert!(close(&x0, &x, 1e-6), "warm x = {x0:?}");
    assert!(
        warm_iters <= 1,
        "a warm start at the solution took {warm_iters} iterations"
    );
}

/// Sensitivity refuses the treatment, in words, until its follow-up.
#[test]
fn sensitivity_refuses_make_constraint() {
    let m = Model { s: 1.0 };
    let mut prob = problem(&[("fixed_variable_treatment", "make_constraint")]);
    let solver = unsafe { IpoptCreateSolver(&mut prob) };
    assert!(!solver.is_null());
    let mut x = [0.0, 0.0, 2.0];
    let n = std::ptr::null_mut();
    let status = unsafe {
        IpoptSolverSolve(
            solver,
            x.as_mut_ptr(),
            n,
            n,
            n,
            n,
            n,
            &m as *const Model as *mut c_void,
        )
    };
    assert_eq!(status, 0);
    let mut dx = [f64::NAN; 3];
    let (pins, deltas) = ([0 as Index], [1e-2]);
    let ok = unsafe {
        IpoptSolverParametricStep(solver, 1, pins.as_ptr(), deltas.as_ptr(), dx.as_mut_ptr())
    };
    unsafe { IpoptFreeSolver(solver) };
    assert_ne!(
        ok, TRUE,
        "a parametric step was reported under make_constraint: {dx:?}"
    );
}
