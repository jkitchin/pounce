//! gh#1291 - `GetPounceTrajectory` tells a callback which trajectory of the
//! running `IpoptSolve` it is called from.
//!
//! One test per branch:
//!
//! 1. **Re-solves run** - HS008 from the origin under the default
//!    `second_opinion=auto`: the base solve fails and the second-opinion
//!    ladder re-solves it (the model `second_opinion_report.rs` uses). The
//!    objective callback sees trajectory `0` first and a later one after it.
//! 2. **`single-trajectory`** - the same solve sees trajectory `0` only.
//! 3. **After a solve** - its last trajectory's index, until the next solve
//!    starts again from `0`.

// Test code: a panicking unwrap/expect is the test failing, as intended.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use pounce_cinterface::*;
use std::cell::RefCell;
use std::ffi::{CString, c_void};
use std::ptr;

const INF: Number = 2e19;

thread_local! {
    /// Every trajectory index the objective callback saw, in call order.
    static SEEN: RefCell<Vec<Index>> = const { RefCell::new(Vec::new()) };
}

unsafe extern "C" fn zero_f(
    _n: Index,
    _x: *const Number,
    _new_x: Bool,
    obj: *mut Number,
    _u: *mut c_void,
) -> Bool {
    let t = unsafe { GetPounceTrajectory() };
    SEEN.with(|s| s.borrow_mut().push(t));
    unsafe { *obj = 0.0 };
    1
}

unsafe extern "C" fn zero_grad(
    n: Index,
    _x: *const Number,
    _new_x: Bool,
    grad: *mut Number,
    _u: *mut c_void,
) -> Bool {
    unsafe { std::slice::from_raw_parts_mut(grad, n as usize).fill(0.0) };
    1
}

unsafe extern "C" fn hs008_g(
    _n: Index,
    x: *const Number,
    _new_x: Bool,
    _m: Index,
    g: *mut Number,
    _u: *mut c_void,
) -> Bool {
    unsafe {
        let x = std::slice::from_raw_parts(x, 2);
        let g = std::slice::from_raw_parts_mut(g, 2);
        g[0] = x[0] * x[0] + x[1] * x[1];
        g[1] = x[0] * x[1];
    }
    1
}

#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn hs008_jac(
    _n: Index,
    x: *const Number,
    _new_x: Bool,
    _m: Index,
    _nele: Index,
    i_row: *mut Index,
    j_col: *mut Index,
    values: *mut Number,
    _u: *mut c_void,
) -> Bool {
    unsafe {
        if values.is_null() {
            std::slice::from_raw_parts_mut(i_row, 4).copy_from_slice(&[0, 0, 1, 1]);
            std::slice::from_raw_parts_mut(j_col, 4).copy_from_slice(&[0, 1, 0, 1]);
        } else {
            let x = std::slice::from_raw_parts(x, 2);
            std::slice::from_raw_parts_mut(values, 4).copy_from_slice(&[
                2.0 * x[0],
                2.0 * x[1],
                x[1],
                x[0],
            ]);
        }
    }
    1
}

#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn hs008_h(
    _n: Index,
    _x: *const Number,
    _new_x: Bool,
    _obj_factor: Number,
    _m: Index,
    lambda: *const Number,
    _new_lambda: Bool,
    _nele: Index,
    i_row: *mut Index,
    j_col: *mut Index,
    values: *mut Number,
    _u: *mut c_void,
) -> Bool {
    unsafe {
        if values.is_null() {
            std::slice::from_raw_parts_mut(i_row, 3).copy_from_slice(&[0, 1, 1]);
            std::slice::from_raw_parts_mut(j_col, 3).copy_from_slice(&[0, 0, 1]);
        } else {
            let l = std::slice::from_raw_parts(lambda, 2);
            std::slice::from_raw_parts_mut(values, 3).copy_from_slice(&[
                2.0 * l[0],
                l[1],
                2.0 * l[0],
            ]);
        }
    }
    1
}

/// Solve HS008 from the origin with `second_opinion=<mode>` and return the
/// trajectory indices the objective callback saw.
fn trajectories(mode: &str) -> Vec<Index> {
    let x_l = [-INF; 2];
    let x_u = [INF; 2];
    let g = [25.0, 9.0];
    let p = unsafe {
        CreateIpoptProblem(
            2,
            x_l.as_ptr(),
            x_u.as_ptr(),
            2,
            g.as_ptr(),
            g.as_ptr(),
            4,
            3,
            0,
            Some(zero_f),
            Some(hs008_g),
            Some(zero_grad),
            Some(hs008_jac),
            Some(hs008_h),
        )
    };
    assert!(!p.is_null());
    let opt = |k: &str, v: &str| {
        let (k, v) = (CString::new(k).unwrap(), CString::new(v).unwrap());
        unsafe { AddIpoptStrOption(p, k.as_ptr(), v.as_ptr()) };
    };
    opt("sb", "yes");
    opt("second_opinion", mode);
    let pl = CString::new("print_level").unwrap();
    unsafe { AddIpoptIntOption(p, pl.as_ptr(), 0) };

    SEEN.with(|s| s.borrow_mut().clear());
    let mut x = [0.0, 0.0];
    unsafe {
        IpoptSolve(
            p,
            x.as_mut_ptr(),
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
        );
        FreeIpoptProblem(p);
    }
    SEEN.with(|s| s.borrow().clone())
}

#[test]
fn a_re_solve_reads_a_later_trajectory() {
    let seen = trajectories("auto");
    assert_eq!(seen.first(), Some(&0), "the base solve is trajectory 0");
    assert!(
        seen.windows(2).all(|w| w[0] <= w[1]),
        "the index never goes back within a solve: {seen:?}"
    );
    assert!(
        seen.iter().any(|&t| t > 0),
        "the ladder re-solved HS008, so a callback must have seen a later trajectory: {seen:?}"
    );
}

#[test]
fn single_trajectory_stays_at_zero() {
    let seen = trajectories("single-trajectory");
    assert!(!seen.is_empty());
    assert!(seen.iter().all(|&t| t == 0), "{seen:?}");
}

#[test]
fn after_a_solve_it_reads_the_last_trajectory() {
    // error-path: GetPounceTrajectory
    let seen = trajectories("auto");
    assert_eq!(
        unsafe { GetPounceTrajectory() },
        *seen.last().unwrap(),
        "after a solve it reads that solve's last trajectory"
    );
    // A new solve starts again from 0, and without re-solves stays there.
    let _ = trajectories("single-trajectory");
    assert_eq!(unsafe { GetPounceTrajectory() }, 0);
}
