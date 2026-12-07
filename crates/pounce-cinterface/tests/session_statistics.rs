//! The session's post-solve statistics (`IpoptSolverGetIterCount` and
//! friends) report what the plain accessors report for the same solve.
//!
//! `IpoptCreateSolver` consumes the `IpoptProblem`, so before these a
//! session had no way to ask how many iterations its solve took, how long
//! it ran, or what residuals it ended at: `GetIpoptIterCount` needs the
//! handle the session swallowed. Pounce.jl's MOI sensitivity mode needs
//! them for `MOI.BarrierIterations` and the solve-time attribute; counting
//! iterations in an intermediate callback instead is wrong for a solve that
//! makes more than one attempt.
//!
//! Each test solves the same model twice, once with `IpoptSolve` and once
//! with the session, and compares every deterministic field. The branches
//! covered: never solved; converged; stopped at `max_iter` (statistics but
//! no converged factor); restoration entered (the restoration counters
//! nonzero, which a clean solve never reaches); a second solve on the
//! same session replacing the first's numbers; and a refused solve clearing
//! them rather than leaving them to be read as its own.

// Test code: a panicking unwrap/expect is the test failing, as intended.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use pounce_cinterface::solver::{
    IpoptCreateSolver, IpoptFreeSolver, IpoptSolver, IpoptSolverGetComplInf, IpoptSolverGetDualInf,
    IpoptSolverGetIterCount, IpoptSolverGetKktDim, IpoptSolverGetLinearSolverStats,
    IpoptSolverGetPrimalInf, IpoptSolverGetRestorationStats, IpoptSolverGetSolveTime,
    IpoptSolverSolve,
};
use pounce_cinterface::*;
use std::ffi::{CString, c_void};

const TRUE: Bool = 1;
const FALSE: Bool = 0;

// min (x0 - 1)^2 + (x1 - 2)^2   s.t.  x0^2 + x1^2 <= 1
//
// The unconstrained minimizer is outside the disc, so the constraint is
// active at the answer and the solve takes a handful of iterations.

unsafe extern "C" fn eval_f(
    _n: Index,
    x: *const Number,
    _new_x: Bool,
    obj: *mut Number,
    _u: *mut c_void,
) -> Bool {
    unsafe {
        let x = std::slice::from_raw_parts(x, 2);
        *obj = (x[0] - 1.0).powi(2) + (x[1] - 2.0).powi(2);
    }
    TRUE
}

unsafe extern "C" fn eval_grad_f(
    _n: Index,
    x: *const Number,
    _new_x: Bool,
    grad: *mut Number,
    _u: *mut c_void,
) -> Bool {
    unsafe {
        let x = std::slice::from_raw_parts(x, 2);
        *grad = 2.0 * (x[0] - 1.0);
        *grad.add(1) = 2.0 * (x[1] - 2.0);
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
        let x = std::slice::from_raw_parts(x, 2);
        *g = x[0] * x[0] + x[1] * x[1];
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
            *irow = 0;
            *jcol = 0;
            *irow.add(1) = 0;
            *jcol.add(1) = 1;
        } else {
            let x = std::slice::from_raw_parts(x, 2);
            *values = 2.0 * x[0];
            *values.add(1) = 2.0 * x[1];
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
    lambda: *const Number,
    _new_lambda: Bool,
    _nele: Index,
    irow: *mut Index,
    jcol: *mut Index,
    values: *mut Number,
    _u: *mut c_void,
) -> Bool {
    unsafe {
        if values.is_null() {
            *irow = 0;
            *jcol = 0;
            *irow.add(1) = 1;
            *jcol.add(1) = 1;
        } else {
            let d = 2.0 * obj_factor + 2.0 * *lambda;
            *values = d;
            *values.add(1) = d;
        }
    }
    TRUE
}

/// A fresh problem with `opts` (string options) applied on top of
/// `print_level=0` and `second_opinion=single-trajectory`. The latter keeps
/// a failed plain `IpoptSolve` from re-solving behind our back, which the
/// session never does, so the two report one trajectory each.
fn problem(opts: &[(&str, &str)], max_iter: Option<Index>) -> IpoptProblem {
    let (xl, xu) = ([-1e20; 2], [1e20; 2]);
    let (gl, gu) = ([-1e20], [1.0]);
    let prob = unsafe {
        CreateIpoptProblem(
            2,
            xl.as_ptr(),
            xu.as_ptr(),
            1,
            gl.as_ptr(),
            gu.as_ptr(),
            2,
            2,
            0,
            Some(eval_f),
            Some(eval_g),
            Some(eval_grad_f),
            Some(eval_jac_g),
            Some(eval_h),
        )
    };
    assert!(!prob.is_null());
    let int_opt = |k: &str, v: Index| {
        let k = CString::new(k).unwrap();
        assert_eq!(unsafe { AddIpoptIntOption(prob, k.as_ptr(), v) }, TRUE);
    };
    int_opt("print_level", 0);
    if let Some(m) = max_iter {
        int_opt("max_iter", m);
    }
    let all = [("second_opinion", "single-trajectory")];
    for (k, v) in all.iter().chain(opts) {
        let (k, v) = (CString::new(*k).unwrap(), CString::new(*v).unwrap());
        assert_eq!(
            unsafe { AddIpoptStrOption(prob, k.as_ptr(), v.as_ptr()) },
            TRUE,
            "option {k:?}={v:?}"
        );
    }
    prob
}

/// Every deterministic statistic of one solve (wall time left out).
#[derive(Debug, PartialEq)]
struct Stats {
    status: Index,
    iters: Index,
    primal_inf: Number,
    dual_inf: Number,
    compl_inf: Number,
    /// calls, inner iterations, outer iterations.
    resto: (Index, Index, Index),
    /// `None` when the getter returned FALSE.
    linsol: Option<(String, Index, Index, Index, Index, Index)>,
}

fn linsol(s: &PounceLinearSolverStats) -> (String, Index, Index, Index, Index, Index) {
    let name: Vec<u8> = s
        .solver_name
        .iter()
        .take_while(|c| **c != 0)
        .map(|c| *c as u8)
        .collect();
    (
        String::from_utf8(name).unwrap(),
        s.n_factors,
        s.n_pattern_reuse,
        s.last_inertia_positive,
        s.last_inertia_negative,
        s.last_inertia_zero,
    )
}

fn zeroed_linsol() -> PounceLinearSolverStats {
    // SAFETY: a plain C struct of integers, reals and a char array.
    unsafe { std::mem::zeroed() }
}

/// Statistics through the plain accessors, after `IpoptSolve` from `x0`.
fn plain(opts: &[(&str, &str)], max_iter: Option<Index>, x0: [Number; 2]) -> Stats {
    let prob = problem(opts, max_iter);
    let mut x = x0;
    let status = unsafe {
        IpoptSolve(
            prob,
            x.as_mut_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    let mut r = (-7, -7, -7, -7.0);
    let mut ls = zeroed_linsol();
    let stats = unsafe {
        GetPounceRestorationStats(prob, &mut r.0, &mut r.1, &mut r.2, &mut r.3);
        Stats {
            status: status as Index,
            iters: GetIpoptIterCount(prob),
            primal_inf: GetIpoptPrimalInf(prob),
            dual_inf: GetIpoptDualInf(prob),
            compl_inf: GetIpoptComplInf(prob),
            resto: (r.0, r.1, r.2),
            linsol: (GetPounceLinearSolverStats(prob, &mut ls) == TRUE).then(|| linsol(&ls)),
        }
    };
    unsafe { FreeIpoptProblem(prob) };
    stats
}

/// Statistics through the session accessors, read now.
fn read(s: IpoptSolver, status: Index) -> Stats {
    let mut r = (-7, -7, -7, -7.0);
    let mut ls = zeroed_linsol();
    unsafe {
        IpoptSolverGetRestorationStats(s, &mut r.0, &mut r.1, &mut r.2, &mut r.3);
        Stats {
            status,
            iters: IpoptSolverGetIterCount(s),
            primal_inf: IpoptSolverGetPrimalInf(s),
            dual_inf: IpoptSolverGetDualInf(s),
            compl_inf: IpoptSolverGetComplInf(s),
            resto: (r.0, r.1, r.2),
            linsol: (IpoptSolverGetLinearSolverStats(s, &mut ls) == TRUE).then(|| linsol(&ls)),
        }
    }
}

fn session_solve(s: IpoptSolver, x: &mut [Number; 2]) -> Index {
    unsafe {
        IpoptSolverSolve(
            s,
            x.as_mut_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        ) as Index
    }
}

fn new_session(opts: &[(&str, &str)], max_iter: Option<Index>) -> IpoptSolver {
    let mut prob = problem(opts, max_iter);
    let s = unsafe { IpoptCreateSolver(&mut prob) };
    assert!(!s.is_null());
    s
}

const X0: [Number; 2] = [0.1, 0.1];

/// No solve yet, and a NULL handle: every getter reads "never solved", and
/// no output the getter is allowed to skip is left half-written.
#[test]
fn before_any_solve_the_getters_read_never_solved() {
    let never = Stats {
        status: 0,
        iters: 0,
        primal_inf: 0.0,
        dual_inf: 0.0,
        compl_inf: 0.0,
        resto: (0, 0, 0),
        linsol: None,
    };
    // error-path: IpoptSolverGetIterCount
    // error-path: IpoptSolverGetSolveTime
    // error-path: IpoptSolverGetPrimalInf
    // error-path: IpoptSolverGetDualInf
    // error-path: IpoptSolverGetComplInf
    // error-path: IpoptSolverGetRestorationStats
    // error-path: IpoptSolverGetLinearSolverStats
    let s = new_session(&[], None);
    assert_eq!(read(s, 0), never, "fresh session");
    assert_eq!(unsafe { IpoptSolverGetSolveTime(s) }, 0.0);
    unsafe { IpoptFreeSolver(s) };

    let null: IpoptSolver = std::ptr::null_mut();
    assert_eq!(read(null, 0), never, "NULL session");
    assert_eq!(unsafe { IpoptSolverGetSolveTime(null) }, 0.0);
    // NULL outputs are skipped, not written through.
    unsafe {
        IpoptSolverGetRestorationStats(
            null,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );
        assert_eq!(
            IpoptSolverGetLinearSolverStats(null, std::ptr::null_mut()),
            FALSE
        );
    }
}

#[test]
fn a_converged_solve_reports_what_ipopt_solve_reports() {
    let want = plain(&[], None, X0);
    assert_eq!(want.status, 0);
    assert!(want.iters > 0);
    assert!(want.linsol.is_some());

    let s = new_session(&[], None);
    let mut x = X0;
    let status = session_solve(s, &mut x);
    assert_eq!(read(s, status), want);
    assert!(unsafe { IpoptSolverGetSolveTime(s) } > 0.0);
    unsafe { IpoptFreeSolver(s) };
}

/// The branch the sensitivity calls refuse: no converged factor. The
/// statistics are still the solve's, which is what lets a caller say how
/// far it got.
#[test]
fn a_solve_stopped_at_max_iter_still_has_statistics() {
    let want = plain(&[], Some(2), X0);
    assert_eq!(want.status, -1, "Maximum_Iterations_Exceeded");
    assert_eq!(want.iters, 2);

    let s = new_session(&[], Some(2));
    let mut x = X0;
    let status = session_solve(s, &mut x);
    assert_eq!(read(s, status), want);
    assert!(unsafe { IpoptSolverGetSolveTime(s) } > 0.0);
    // This is the no-factor branch: the sensitivity calls would refuse.
    assert_eq!(unsafe { IpoptSolverGetKktDim(s) }, -1);
    unsafe { IpoptFreeSolver(s) };
}

/// A clean solve leaves the restoration counters at zero, so only a solve
/// that enters restoration shows the session reading them, not defaults.
#[test]
fn restoration_counters_match_when_restoration_runs() {
    let opts = [("start_with_resto", "yes")];
    let want = plain(&opts, None, X0);
    assert!(want.resto.0 >= 1, "restoration was not entered: {want:?}");
    assert!(want.resto.1 >= 1, "{want:?}");

    let s = new_session(&opts, None);
    let mut x = X0;
    let status = session_solve(s, &mut x);
    assert_eq!(read(s, status), want);
    unsafe { IpoptFreeSolver(s) };
}

/// A second solve on the same session replaces the first's numbers rather
/// than adding to them or keeping them.
#[test]
fn a_second_solve_replaces_the_first_solves_statistics() {
    let s = new_session(&[], None);
    let mut x = X0;
    let first_status = session_solve(s, &mut x);
    let first = read(s, first_status);
    assert_eq!(first, plain(&[], None, X0));

    // Restart from a different point: a different trajectory, so a
    // different iteration count, which is what makes "replaced" visible.
    let x1 = [-3.0, 4.0];
    let want = plain(&[], None, x1);
    assert_ne!(want.iters, first.iters, "pick a start that moves the count");
    let mut x = x1;
    let status = session_solve(s, &mut x);
    assert_eq!(read(s, status), want);
    unsafe { IpoptFreeSolver(s) };
}

/// A solve the session refuses up front (here a NULL `x`) never ran, so it
/// has no statistics; it must not leave the previous solve's behind, which
/// would read as this solve's.
#[test]
fn a_refused_solve_leaves_no_stale_statistics() {
    let s = new_session(&[], None);
    let mut x = X0;
    let status = session_solve(s, &mut x);
    assert_eq!(read(s, status), plain(&[], None, X0));

    let refused = unsafe {
        IpoptSolverSolve(
            s,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        ) as Index
    };
    assert_eq!(refused, -11, "Invalid_Problem_Definition");
    let after = read(s, refused);
    assert_eq!(
        (
            after.iters,
            after.primal_inf,
            after.dual_inf,
            after.compl_inf
        ),
        (0, 0.0, 0.0, 0.0),
        "{after:?}"
    );
    assert_eq!(after.resto, (0, 0, 0));
    assert_eq!(after.linsol, None);
    assert_eq!(unsafe { IpoptSolverGetSolveTime(s) }, 0.0);
    unsafe { IpoptFreeSolver(s) };
}
