//! `linear_solver=custom` on the active-set SQP's QPs.
//!
//! The application documented that a custom solver serves them and never
//! handed it to the SQP's builder, so they ran on FERAL. These tests drive
//! the builder with a library that wraps FERAL and holds POUNCE to the
//! contract in `pounce.h`: an instance is given one matrix pattern, and is
//! destroyed before another replaces it. The C API test of the same thing is
//! `pounce-cinterface/tests/custom_linear_solver.rs`.

#![allow(clippy::unwrap_used)]

use pounce_algorithm::alg_builder::{AlgorithmBuilder, AlgorithmChoice};
use pounce_algorithm::custom_linsol::{
    CustomLinearSolver, POUNCE_LINEAR_SOLVER_ABI_VERSION, POUNCE_LINSOL_SINGULAR,
    POUNCE_LINSOL_SUCCESS, POUNCE_LINSOL_WRONG_INERTIA, PounceLinearSolverVTable,
};
use pounce_algorithm::sqp::{SqpProblemSpec, SqpResult, SqpStatus, Triplet};
use pounce_common::types::{Index, NLP_UPPER_BOUND_INF, Number};
use pounce_feral::FeralSolverInterface;
use pounce_linsol::{ESymSolverStatus, SparseSymLinearSolverInterface};
use std::cell::Cell;
use std::ffi::{c_char, c_int, c_void};
use std::rc::Rc;

thread_local! {
    static CREATED: Cell<usize> = const { Cell::new(0) };
    static LIVE: Cell<usize> = const { Cell::new(0) };
    static FACTORS: Cell<usize> = const { Cell::new(0) };
    static SECOND_PATTERNS: Cell<usize> = const { Cell::new(0) };
    static LAYOUTS: Cell<usize> = const { Cell::new(0) };
}

/// One instance of the library.
struct Instance {
    feral: FeralSolverInterface,
    irow: Vec<Index>,
    jcol: Vec<Index>,
    dim: usize,
    has_pattern: bool,
}

fn code(s: ESymSolverStatus) -> c_int {
    match s {
        ESymSolverStatus::Success => POUNCE_LINSOL_SUCCESS,
        ESymSolverStatus::Singular => POUNCE_LINSOL_SINGULAR,
        ESymSolverStatus::WrongInertia => POUNCE_LINSOL_WRONG_INERTIA,
        _ => -1,
    }
}

unsafe extern "C" fn create(_options: *const c_char) -> *mut c_void {
    CREATED.set(CREATED.get() + 1);
    LIVE.set(LIVE.get() + 1);
    Box::into_raw(Box::new(Instance {
        feral: FeralSolverInterface::new(),
        irow: Vec::new(),
        jcol: Vec::new(),
        dim: 0,
        has_pattern: false,
    }))
    .cast()
}

unsafe extern "C" fn destroy(state: *mut c_void) {
    LIVE.set(LIVE.get() - 1);
    drop(unsafe { Box::from_raw(state.cast::<Instance>()) });
}

unsafe extern "C" fn set_layout(
    _state: *mut c_void,
    _n_x: Index,
    _n_s: Index,
    _n_c: Index,
    _n_d: Index,
) -> c_int {
    LAYOUTS.set(LAYOUTS.get() + 1);
    0
}

unsafe extern "C" fn initialize_structure(
    state: *mut c_void,
    dim: Index,
    nnz: Index,
    irow: *const Index,
    jcol: *const Index,
) -> c_int {
    let s = unsafe { &mut *state.cast::<Instance>() };
    if s.has_pattern {
        SECOND_PATTERNS.set(SECOND_PATTERNS.get() + 1);
    }
    s.has_pattern = true;
    s.dim = dim as usize;
    s.irow = unsafe { std::slice::from_raw_parts(irow, nnz as usize) }.to_vec();
    s.jcol = unsafe { std::slice::from_raw_parts(jcol, nnz as usize) }.to_vec();
    code(s.feral.initialize_structure(dim, nnz, &s.irow, &s.jcol))
}

unsafe extern "C" fn factor(
    state: *mut c_void,
    values: *const Number,
    nnz: Index,
    check_inertia: c_int,
    expected_neg: Index,
    n_neg: *mut Index,
) -> c_int {
    FACTORS.set(FACTORS.get() + 1);
    let s = unsafe { &mut *state.cast::<Instance>() };
    s.feral
        .values_array_mut()
        .copy_from_slice(unsafe { std::slice::from_raw_parts(values, nnz as usize) });
    let mut rhs = vec![0.0; s.dim];
    let check = check_inertia != 0;
    let st = s
        .feral
        .multi_solve(true, &s.irow, &s.jcol, 1, &mut rhs, check, expected_neg);
    unsafe { *n_neg = s.feral.number_of_neg_evals() };
    code(st)
}

unsafe extern "C" fn solve(state: *mut c_void, dim: Index, nrhs: Index, rhs: *mut Number) -> c_int {
    let s = unsafe { &mut *state.cast::<Instance>() };
    let rhs = unsafe { std::slice::from_raw_parts_mut(rhs, (dim * nrhs) as usize) };
    code(
        s.feral
            .multi_solve(false, &s.irow, &s.jcol, nrhs, rhs, false, 0),
    )
}

/// The library, reporting inertia or saying it cannot.
fn library(provides_inertia: bool) -> CustomLinearSolver {
    let vt: &'static PounceLinearSolverVTable = Box::leak(Box::new(PounceLinearSolverVTable {
        struct_size: std::mem::size_of::<PounceLinearSolverVTable>() as u32,
        abi_version: POUNCE_LINEAR_SOLVER_ABI_VERSION,
        name: c"feral-through-c".as_ptr(),
        provides_inertia: c_int::from(provides_inertia),
        create: Some(create),
        destroy: Some(destroy),
        set_layout: Some(set_layout),
        set_metadata: None,
        initialize_structure: Some(initialize_structure),
        factor: Some(factor),
        solve: Some(solve),
        increase_quality: None,
    }));
    unsafe { CustomLinearSolver::from_vtable(vt, "") }.unwrap()
}

/// `min ½‖x − p‖²` with `Σx = 1` and `x ≥ 0`. Two components end at zero, so
/// the QP has to find its active set, and its KKT pattern changes on the way.
struct SimplexProjection;

const P: [Number; 4] = [0.9, 0.4, -0.2, 0.1];

impl SqpProblemSpec for SimplexProjection {
    fn n(&self) -> usize {
        4
    }
    fn m(&self) -> usize {
        1
    }
    fn x_init(&self) -> Vec<Number> {
        vec![0.25; 4]
    }
    fn variable_bounds(&self) -> (Vec<Number>, Vec<Number>) {
        (vec![0.0; 4], vec![NLP_UPPER_BOUND_INF; 4])
    }
    fn constraint_bounds(&self) -> (Vec<Number>, Vec<Number>) {
        (vec![1.0], vec![1.0])
    }
    fn eval_f(&mut self, x: &[Number]) -> Number {
        x.iter().zip(P).map(|(x, p)| 0.5 * (x - p).powi(2)).sum()
    }
    fn eval_grad_f(&mut self, x: &[Number]) -> Vec<Number> {
        x.iter().zip(P).map(|(x, p)| x - p).collect()
    }
    fn eval_c(&mut self, x: &[Number]) -> Vec<Number> {
        vec![x.iter().sum()]
    }
    fn eval_jac_c(&mut self, _x: &[Number]) -> Triplet {
        Triplet {
            n_rows: 1,
            n_cols: 4,
            irow: vec![1; 4],
            jcol: vec![1, 2, 3, 4],
            vals: vec![1.0; 4],
        }
    }
    fn eval_hess_lag(&mut self, _x: &[Number], _lambda_g: &[Number]) -> Triplet {
        Triplet {
            n_rows: 4,
            n_cols: 4,
            irow: vec![1, 2, 3, 4],
            jcol: vec![1, 2, 3, 4],
            vals: vec![1.0; 4],
        }
    }
}

/// Solve on `custom`, or on the builder's own factory without one. Returns
/// the result and how many backends that factory was asked for.
fn run(custom: Option<CustomLinearSolver>, seeded: bool) -> (SqpResult, usize) {
    for c in [&CREATED, &LIVE, &FACTORS, &SECOND_PATTERNS, &LAYOUTS] {
        c.set(0);
    }
    let feral = Rc::new(Cell::new(0));
    let asked = Rc::clone(&feral);
    let mut builder = AlgorithmBuilder {
        algorithm: AlgorithmChoice::ActiveSetSqp,
        custom_linear_solver: custom,
        ..AlgorithmBuilder::default()
    };
    // `Some(0)`: the interior-point seed runs whatever the size of the QP.
    builder.sqp.qp_ipm_cold_start_min_dim = seeded.then_some(0);
    let mut alg = builder
        .build_sqp_with_backend(Box::new(move |_| {
            asked.set(asked.get() + 1);
            Box::new(FeralSolverInterface::new())
        }))
        .unwrap();
    let res = alg.optimize(&mut SimplexProjection).unwrap();
    (res, feral.get())
}

#[test]
fn a_custom_solver_factors_the_sqps_qps_one_pattern_per_instance() {
    for seeded in [false, true] {
        let (own, _) = run(None, seeded);
        assert_eq!(own.status, SqpStatus::Optimal);
        assert_eq!(CREATED.get(), 0);

        let (res, feral) = run(Some(library(true)), seeded);
        assert_eq!(res.status, SqpStatus::Optimal);
        assert_eq!(res.x, own.x, "the same factorizations, through the C table");
        assert!(FACTORS.get() > 0);
        assert_eq!(feral, 0, "seeded={seeded}: a FERAL backend was built");
        // More than one pattern came up, each on an instance of its own.
        assert!(CREATED.get() > 1, "created {}", CREATED.get());
        assert_eq!(SECOND_PATTERNS.get(), 0, "seeded={seeded}");
        assert_eq!(LIVE.get(), 0, "every instance is destroyed");
        assert_eq!(LAYOUTS.get(), 0, "a QP is not the interior point's system");
    }
}

/// Without inertia an active-set QP cannot tell a minimum from a saddle, so
/// it and its seed stay on FERAL.
#[test]
fn a_custom_solver_without_inertia_leaves_the_sqps_qps_to_feral() {
    for seeded in [false, true] {
        let (own, asked) = run(None, seeded);
        let (res, feral) = run(Some(library(false)), seeded);
        assert_eq!(CREATED.get(), 0, "seeded={seeded}");
        assert_eq!(feral, asked, "seeded={seeded}");
        assert_eq!((res.status, res.x), (own.status, own.x));
    }
}
