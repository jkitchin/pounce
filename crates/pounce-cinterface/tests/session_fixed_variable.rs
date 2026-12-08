//! `IpoptSolverParametricStep` reports the step in the problem's variable
//! order, whatever is fixed.
//!
//! Under the default `fixed_variable_treatment=make_parameter` a variable
//! with `x_L == x_U` is removed from the KKT system, so the session's step
//! is computed over the kept variables (var-x). The C call used to copy
//! that shorter vector into the documented n-long buffer unchanged: every
//! entry after a fixed variable landed one slot early, the last read
//! whatever the caller had there, and nothing reported an error. Found
//! through Pounce.jl (jkitchin/pounce#1298): with `x1` fixed the step read
//! `[0.5, 1.0, 0.0]` where the answer is `[0, 0.5, 1]`.
//!
//! The model, for each placement of the fixed variable `f` among the three
//! columns and the free pair `a`, `b`:
//!
//! ```text
//! min (x_f - 1)^2 + x_a^2 + (x_a - x_b)^2   s.t.  x_b = p
//! ```
//!
//! so `x_a* = p/2` and the exact step for `Δp` is `dx_a = Δp/2`,
//! `dx_b = Δp`, `dx_f = 0`. The answer is the same whether `x_f` is fixed
//! by bounds (removed by `make_parameter`, or kept by `relax_bounds`) or
//! free (its optimum `x_f = 1` does not depend on `p`), which is what makes
//! every case below comparable to one closed form.
//!
//! `make_constraint` (gh#1326) keeps the fixed column as a variable pinned
//! by an appended equality row the session has no user name for; its step
//! is checked below like the other two.

// Test code: a panicking unwrap/expect is the test failing, as intended.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use pounce_cinterface::solver::{
    IpoptCreateSolver, IpoptFreeSolver, IpoptSolverParametricStep, IpoptSolverSolve,
};
use pounce_cinterface::*;
use std::ffi::{CString, c_void};

const TRUE: Bool = 1;

/// Which column plays which role.
struct Layout {
    f: usize,
    a: usize,
    b: usize,
}

unsafe fn layout<'a>(u: *mut c_void) -> &'a Layout {
    unsafe { &*(u as *const Layout) }
}

unsafe extern "C" fn eval_f(
    _n: Index,
    x: *const Number,
    _new_x: Bool,
    obj: *mut Number,
    u: *mut c_void,
) -> Bool {
    unsafe {
        let l = layout(u);
        let x = std::slice::from_raw_parts(x, 3);
        *obj = (x[l.f] - 1.0).powi(2) + x[l.a].powi(2) + (x[l.a] - x[l.b]).powi(2);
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
        let l = layout(u);
        let x = std::slice::from_raw_parts(x, 3);
        let g = std::slice::from_raw_parts_mut(grad, 3);
        g[l.f] = 2.0 * (x[l.f] - 1.0);
        g[l.a] = 2.0 * x[l.a] + 2.0 * (x[l.a] - x[l.b]);
        g[l.b] = -2.0 * (x[l.a] - x[l.b]);
    }
    TRUE
}

unsafe extern "C" fn eval_g(
    _n: Index,
    x: *const Number,
    _new_x: Bool,
    _m: Index,
    g: *mut Number,
    u: *mut c_void,
) -> Bool {
    unsafe {
        *g = *x.add(layout(u).b);
    }
    TRUE
}

unsafe extern "C" fn eval_jac_g(
    _n: Index,
    _x: *const Number,
    _new_x: Bool,
    _m: Index,
    _nele: Index,
    irow: *mut Index,
    jcol: *mut Index,
    values: *mut Number,
    u: *mut c_void,
) -> Bool {
    unsafe {
        if values.is_null() {
            *irow = 0;
            *jcol = layout(u).b as Index;
        } else {
            *values = 1.0;
        }
    }
    TRUE
}

unsafe extern "C" fn eval_h(
    _n: Index,
    _x: *const Number,
    _new_x: Bool,
    obj_factor: Number,
    _m: Index,
    _lambda: *const Number,
    _new_lambda: Bool,
    _nele: Index,
    irow: *mut Index,
    jcol: *mut Index,
    values: *mut Number,
    u: *mut c_void,
) -> Bool {
    unsafe {
        let l = layout(u);
        if values.is_null() {
            let (hi, lo) = (l.a.max(l.b), l.a.min(l.b));
            let entries = [(l.f, l.f), (l.a, l.a), (l.b, l.b), (hi, lo)];
            for (k, (r, c)) in entries.iter().enumerate() {
                *irow.add(k) = *r as Index;
                *jcol.add(k) = *c as Index;
            }
        } else {
            let v = std::slice::from_raw_parts_mut(values, 4);
            v.copy_from_slice(&[2.0, 4.0, 2.0, -2.0]);
            v.iter_mut().for_each(|e| *e *= obj_factor);
        }
    }
    TRUE
}

const P: Number = 0.5;
const DELTA: Number = 1e-2;

/// Solve with the session and return the step for `Δp = DELTA`, in column
/// order. `fixed` puts equal bounds on column `l.f`; `treatment` is the
/// `fixed_variable_treatment` value, `None` for the default.
fn step(l: &Layout, fixed: bool, treatment: Option<&str>) -> [Number; 3] {
    let (lo, hi) = if fixed { (1.0, 1.0) } else { (-1e20, 1e20) };
    let mut xl = [-1e20; 3];
    let mut xu = [1e20; 3];
    xl[l.f] = lo;
    xu[l.f] = hi;
    let (gl, gu) = ([P], [P]);
    let mut prob = unsafe {
        CreateIpoptProblem(
            3,
            xl.as_ptr(),
            xu.as_ptr(),
            1,
            gl.as_ptr(),
            gu.as_ptr(),
            1,
            4,
            0,
            Some(eval_f),
            Some(eval_g),
            Some(eval_grad_f),
            Some(eval_jac_g),
            Some(eval_h),
        )
    };
    assert!(!prob.is_null());
    let set_str = |prob, k: &str, v: &str| {
        let (k, v) = (CString::new(k).unwrap(), CString::new(v).unwrap());
        assert_eq!(
            unsafe { AddIpoptStrOption(prob, k.as_ptr(), v.as_ptr()) },
            TRUE
        );
    };
    let level = CString::new("print_level").unwrap();
    assert_eq!(unsafe { AddIpoptIntOption(prob, level.as_ptr(), 0) }, TRUE);
    // relax_bounds leaves the fixed variable a band of order
    // bound_relax_factor to move in, too narrow for 1e-12.
    let tol_value = if treatment == Some("relax_bounds") {
        1e-8
    } else {
        1e-12
    };
    let tol = CString::new("tol").unwrap();
    assert_eq!(
        unsafe { AddIpoptNumOption(prob, tol.as_ptr(), tol_value) },
        TRUE
    );
    if let Some(t) = treatment {
        set_str(prob, "fixed_variable_treatment", t);
    }
    let solver = unsafe { IpoptCreateSolver(&mut prob) };
    assert!(!solver.is_null());

    let mut x = [1.0, 0.0, 0.0];
    x[l.b] = P;
    let status = unsafe {
        IpoptSolverSolve(
            solver,
            x.as_mut_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            l as *const Layout as *mut c_void,
        )
    };
    assert_eq!(
        status, 0,
        "solve failed for f={} fixed={fixed} {treatment:?}",
        l.f
    );
    assert!((x[l.a] - P / 2.0).abs() < 1e-6, "x = {x:?}");

    // A sentinel the old short write left in the last slot.
    let mut dx = [f64::NAN; 3];
    let pins = [0 as Index];
    let deltas = [DELTA];
    let ok = unsafe {
        IpoptSolverParametricStep(solver, 1, pins.as_ptr(), deltas.as_ptr(), dx.as_mut_ptr())
    };
    unsafe { IpoptFreeSolver(solver) };
    assert_eq!(ok, TRUE);
    dx
}

fn assert_step(l: &Layout, dx: [Number; 3], what: &str) {
    let mut want = [0.0; 3];
    want[l.a] = DELTA / 2.0;
    want[l.b] = DELTA;
    for (k, (got, want)) in dx.iter().zip(want).enumerate() {
        assert!(
            (got - want).abs() < 1e-9,
            "{what}: dx[{k}] = {got}, want {want} (dx = {dx:?}, f={} a={} b={})",
            l.f,
            l.a,
            l.b
        );
    }
}

/// Every placement of the fixed column: leading (shifts both free entries),
/// middle (shifts one), trailing (shifts none, but the old write left the
/// last slot untouched).
const LAYOUTS: [Layout; 3] = [
    Layout { f: 0, a: 1, b: 2 },
    Layout { f: 1, a: 0, b: 2 },
    Layout { f: 2, a: 0, b: 1 },
];

#[test]
fn step_is_in_model_order_with_a_removed_fixed_variable() {
    for l in &LAYOUTS {
        assert_step(l, step(l, true, None), "make_parameter (default)");
        assert_step(l, step(l, true, Some("make_parameter")), "make_parameter");
    }
}

/// `relax_bounds` keeps the fixed column in the solve, so var-x and the
/// model's order coincide and nothing is shifted; but the column's slot is
/// the linear solve's value, not 0. The C call zeroes every `x_L == x_U`
/// slot, so the fixed variable reads exactly 0 here too. The same branch
/// is reached by the adapter's automatic fallback from `make_parameter`
/// when removal would leave fewer variables than equality rows.
#[test]
fn step_reads_exactly_zero_for_a_fixed_variable_kept_by_relax_bounds() {
    for l in &LAYOUTS {
        let dx = step(l, true, Some("relax_bounds"));
        assert_eq!(dx[l.f], 0.0, "the fixed slot under relax_bounds: {dx:?}");
        assert_step(l, dx, "relax_bounds");
    }
}

/// `make_constraint` (gh#1326) keeps the fixed column, unbounded, and pins it
/// with an equality row appended after the user's pin row. The session must
/// accept that row (it has no user row, and the model maps used to refuse
/// it as unnamed), leave the user's pin at its own c-block position, and
/// read 0 for the fixed slot.
#[test]
fn step_with_a_fixed_variable_pinned_by_make_constraint() {
    for l in &LAYOUTS {
        let dx = step(l, true, Some("make_constraint"));
        assert_eq!(dx[l.f], 0.0, "the fixed slot under make_constraint: {dx:?}");
        assert_step(l, dx, "make_constraint");
    }
}

/// No fixed column: var-x and full-x coincide, so this is the branch that
/// was always right, kept so a fix to the other cannot break it.
#[test]
fn step_is_unchanged_with_nothing_fixed() {
    for l in &LAYOUTS {
        assert_step(l, step(l, false, None), "free");
    }
}

/// gh#1326: `make_constraint` solves through `IpoptSolve` (it was briefly
/// refused with `Invalid_Option`, -12, by gh#1329). Its parity with Ipopt
/// is in `issue1326_make_constraint.rs`.
#[test]
fn make_constraint_solves_through_the_c_api() {
    let l = &LAYOUTS[0];
    let mut xl = [-1e20; 3];
    let mut xu = [1e20; 3];
    xl[l.f] = 1.0;
    xu[l.f] = 1.0;
    let (gl, gu) = ([P], [P]);
    let prob = unsafe {
        CreateIpoptProblem(
            3,
            xl.as_ptr(),
            xu.as_ptr(),
            1,
            gl.as_ptr(),
            gu.as_ptr(),
            1,
            4,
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
    let (k, v) = (
        CString::new("fixed_variable_treatment").unwrap(),
        CString::new("make_constraint").unwrap(),
    );
    assert_eq!(
        unsafe { AddIpoptStrOption(prob, k.as_ptr(), v.as_ptr()) },
        TRUE,
        "upstream's value must still parse"
    );
    let mut x = [1.0, 0.0, P];
    let status = unsafe {
        IpoptSolve(
            prob,
            x.as_mut_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            l as *const Layout as *mut c_void,
        )
    };
    unsafe { FreeIpoptProblem(prob) };
    assert_eq!(status, 0, "make_constraint must solve");
    assert!((x[l.a] - P / 2.0).abs() < 1e-6, "x = {x:?}");
    assert!((x[l.b] - P).abs() < 1e-6 && x[l.f] == 1.0, "x = {x:?}");
}
