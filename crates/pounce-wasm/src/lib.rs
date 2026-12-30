//! WebAssembly entry points for POUNCE.
//!
//! POUNCE's solver core is pure Rust with no C/Fortran dependency on the
//! default build, so the whole `.nl` → AD tape → interior-point pipeline
//! compiles to `wasm32-wasip1` unchanged. This crate is the thin C-ABI
//! shim a browser page talks to: hand it the bytes of an AMPL `.nl` file,
//! get back a JSON problem summary, then ask it to solve.
//!
//! # ABI
//!
//! Everything crosses the boundary as UTF-8 in linear memory, because that
//! is all the raw `WebAssembly` API can express without a bindings
//! generator (no `wasm-bindgen` dependency — see `web/README.md`):
//!
//! * [`pounce_alloc`] / [`pounce_dealloc`] — let JS place input bytes in
//!   wasm memory.
//! * [`pounce_load`] — parse a `.nl` (plus optional `.col` / `.row` name
//!   files), keep the built [`NlTnlp`] in a per-instance slot, and return
//!   a JSON summary. Returns `{"error": …}` on a bad file.
//! * [`pounce_solve`] — solve the loaded problem with an `ipopt.opt`-style
//!   options string, returning a JSON result.
//! * [`pounce_solution_sol`] — format the last solve as an AMPL `.sol` file,
//!   the same bytes `pounce model.nl` writes, so a browser result can be read
//!   back by AMPL or Pyomo.
//! * [`pounce_solve_report`] — the last solve's `pounce.solve-report/v1`
//!   JSON (the CLI's `--json` document, per-iteration rows included).
//! * [`pounce_options_catalog`] — every registered option with its type,
//!   default, bounds, valid values and descriptions.
//! * [`pounce_eval`] / [`pounce_eval_slice`] — the model's functions at a
//!   point, and on a 2-D grid through one.
//! * [`pounce_free_payload`] — release a returned payload.
//!
//! The `studio` feature adds the debugger (`pounce_debug_solve`) and the
//! `pounce-studio-core` analysis (`pounce_analyze`, `pounce_glossary`); see
//! the `studio` module.
//!
//! Every returned payload is a little-endian `u32` byte count followed by
//! that many UTF-8 bytes, so the caller never has to scan for a terminator.
//! Every entry point catches panics, so a malformed model surfaces as a JSON
//! error rather than a trapped instance the page would have to rebuild.
//!
//! The solver's own console output (banner, iteration table, exit line) is
//! written to stdout as usual; under WASI the host shim receives it through
//! `fd_write`, which is how the demo page streams the live iteration log.
//!
//! # Per-iteration host call
//!
//! The module imports one function besides WASI's, from module `pounce`:
//!
//! ```text
//! (import "pounce" "iterate"
//!   (func (param $iter i32) (param $restoration i32)
//!         (param $objective f64) (param $inf_pr f64) (param $inf_du f64)
//!         (param $mu f64) (param $alpha_pr f64) (param $alpha_du f64)
//!         (param $x_ptr i32) (param $x_len i32)
//!         (result i32)))
//! ```
//!
//! With the option `wasm_iterate_callback yes`, [`pounce_solve`] calls it
//! from inside the solve once per iteration, iteration 0 included, or at
//! every iteration that is a multiple of `wasm_iterate_callback_every`. With
//! the option off, the default, it is never called and the solve is the one
//! the module ran before the import existed. Every host has to provide the
//! import for the module to instantiate, so a host that does not use it
//! passes a function that returns 0.
//!
//! * `iter` is the iteration number, and `restoration` is 1 for an
//!   iteration of the restoration phase and 0 otherwise.
//! * `objective` is the model's objective in its own units and sense, as
//!   the solve result and the `.sol` file report it. `inf_pr`, `inf_du`,
//!   `mu`, `alpha_pr` and `alpha_du` are the columns of the iteration log.
//! * `x_ptr` and `x_len` describe `x_len` `f64` values in the module's
//!   memory: the current x, in the `.nl` file's variable order and units,
//!   the coordinates of the primal block [`pounce_solution_sol`] writes.
//!   Variables presolve removed or scaling transformed are mapped back as
//!   the `.sol` writer maps them. The values are valid only until the call
//!   returns, so a host that keeps them copies them.
//! * During restoration the iterate belongs to the feasibility problem, not
//!   the model, so those calls pass `x_ptr = 0`, `x_len = 0` and a NaN
//!   `objective`.
//! * A nonzero return stops the solve, which ends with the status a
//!   user-requested stop gets (`UserRequestedStop`), as Ipopt's
//!   `intermediate_callback` returning `false` does.
//!
//! A solve that fails and is re-solved by the second-opinion ladder calls
//! it again for each re-solve, with the iteration numbers starting over.

use std::cell::RefCell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::rc::Rc;

use pounce_algorithm::application::{
    IpoptApplication, default_backend_factory, feral_config_from_options, ma57_config_from_options,
};
use pounce_common::types::{Index, Number};
use pounce_nl::nl_reader::{NlProblem, NlTnlp, parse_nl_text};
use pounce_nl::sol_writer::{
    SolSuffix, SolSuffixTarget, SolSuffixValues, SolutionFile, format_sol,
};
use pounce_nlp::constant_derivatives::DerivativeProofs;
use pounce_nlp::expression_provider::ExpressionProvider;
use pounce_nlp::live_iterate::with_current_user_iterate;
use pounce_nlp::return_codes::AlgorithmMode;
use pounce_nlp::tnlp::{
    BoundsInfo, InfeasibilityProof, IpoptCq, IpoptData, IterStats, Linearity, MetaData, NlpInfo,
    ScalingRequest, Solution, SparsityRequest, StartingPoint, TNLP,
};
use pounce_restoration::resto_alg_builder::RestoAlgorithmBuilder;
use pounce_restoration::resto_inner_solver::{
    InnerBackendFactoryFactory, make_default_restoration_factory_provider,
};
use pounce_restoration::second_opinion_driver::run_second_opinion_ladder;
use pounce_solve_report::{
    InputDescriptor, ReportBuilder, ReportDetail, status_to_solve_result_num,
};

/// Bound on how many per-variable / per-constraint entries a JSON payload
/// carries. A million-variable model would otherwise serialize a JSON array
/// the page can neither render nor afford to parse; the arrays are for
/// display, and the summary reports the true counts separately.
const PREVIEW_LIMIT: usize = 2000;

/// What a `.sol` download needs from the last solve: the primal and dual
/// blocks in original `.nl` order, and the status the file reports.
struct SolveOutcome {
    x: Vec<f64>,
    g: Vec<f64>,
    lambda: Vec<f64>,
    /// Bound multipliers in Ipopt's internal convention (both `>= 0`); the
    /// `.sol` writer applies the sign flip AMPL expects on the upper block.
    z_l: Vec<f64>,
    z_u: Vec<f64>,
    status: pounce_nlp::return_codes::ApplicationReturnStatus,
    /// The solve report (`pounce.solve-report/v1`), for
    /// [`pounce_solve_report`].
    report: serde_json::Value,
}

thread_local! {
    /// The last completed solve, kept for [`pounce_solution_sol`]. Cleared
    /// whenever a new model is loaded, so a `.sol` can never describe a
    /// different model than the one on screen.
    static LAST_SOLVE: RefCell<Option<SolveOutcome>> = const { RefCell::new(None) };

    /// The currently loaded model. A wasm instance drives one model at a
    /// time (the demo runs one instance per worker), so a single slot is
    /// enough and keeps the ABI handle-free.
    static LOADED: RefCell<Option<Rc<RefCell<NlTnlp>>>> = const { RefCell::new(None) };
}

// ---------------------------------------------------------------------------
// Memory
// ---------------------------------------------------------------------------
//
// Two allocation shapes cross the boundary, and both carry their length
// explicitly rather than relying on a sentinel:
//
// * caller-owned input buffers — `pounce_alloc(len)` / `pounce_dealloc(ptr,
//   len)`, allocated and freed with the same `Layout`;
// * module-owned return payloads — a `u32` little-endian length followed by
//   that many UTF-8 bytes, released with `pounce_free_payload`.
//
// The length prefix exists because scanning for a NUL terminator makes the
// reader's correctness depend on the payload never containing a zero byte
// and on the scan staying inside the buffer; a truncated read then surfaces
// as an unrelated JSON parse error rather than as the memory bug it is.
// Reading a length can't drift like that.

/// Bytes of the little-endian `u32` length prefix on every returned payload.
const PREFIX: usize = 4;

fn layout_for(len: usize) -> Option<std::alloc::Layout> {
    std::alloc::Layout::from_size_align(len, 1).ok()
}

/// Allocate `len` bytes in wasm linear memory for the caller to write into.
/// Returns null when `len` is 0 or the allocation fails.
///
/// # Safety
/// The returned pointer must be released with [`pounce_dealloc`] using the
/// same `len`, or handed to [`pounce_load`], which takes no ownership.
#[unsafe(no_mangle)]
pub extern "C" fn pounce_alloc(len: usize) -> *mut u8 {
    match layout_for(len) {
        // SAFETY: `layout_for` rejects a zero size, so the layout is valid
        // for `alloc`. A null return is propagated to the caller as-is.
        Some(layout) if len > 0 => unsafe { std::alloc::alloc(layout) },
        _ => std::ptr::null_mut(),
    }
}

/// Release a buffer obtained from [`pounce_alloc`].
///
/// # Safety
/// `ptr`/`len` must come from a single [`pounce_alloc`] call and must not
/// have been freed already.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pounce_dealloc(ptr: *mut u8, len: usize) {
    if ptr.is_null() {
        return;
    }
    if let Some(layout) = layout_for(len) {
        // SAFETY: the caller guarantees ptr came from `pounce_alloc` with
        // this same `len`, hence this same layout.
        unsafe { std::alloc::dealloc(ptr, layout) }
    }
}

/// Release a payload returned by [`pounce_load`], [`pounce_solve`], or
/// [`pounce_solution_sol`].
///
/// # Safety
/// `ptr` must be a payload pointer this module returned and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pounce_free_payload(ptr: *mut u8) {
    if ptr.is_null() {
        return;
    }
    // SAFETY: every payload starts with its own length prefix, written by
    // `to_payload`, so the original allocation size is recoverable here.
    let len = unsafe { std::ptr::read_unaligned(ptr.cast::<u32>()) } as usize;
    if let Some(layout) = layout_for(PREFIX + len) {
        // SAFETY: same allocation, same layout as `to_payload` used.
        unsafe { std::alloc::dealloc(ptr, layout) }
    }
}

/// Move `s` into a caller-owned `[u32 length][UTF-8 bytes]` allocation.
/// Returns null only if the allocation fails.
fn to_payload(s: &str) -> *mut u8 {
    let bytes = s.as_bytes();
    let Ok(len) = u32::try_from(bytes.len()) else {
        // A payload larger than 4 GiB cannot be described by the prefix —
        // and cannot exist in a 32-bit address space either.
        return std::ptr::null_mut();
    };
    let Some(layout) = layout_for(PREFIX + bytes.len()) else {
        return std::ptr::null_mut();
    };
    // SAFETY: `layout` has a non-zero size (PREFIX > 0).
    let ptr = unsafe { std::alloc::alloc(layout) };
    if ptr.is_null() {
        return ptr;
    }
    // SAFETY: `ptr` owns `PREFIX + bytes.len()` bytes; the prefix is written
    // unaligned because the allocation has align 1, and the payload follows.
    unsafe {
        std::ptr::write_unaligned(ptr.cast::<u32>(), len);
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.add(PREFIX), bytes.len());
    }
    ptr
}

fn error_json(msg: impl std::fmt::Display) -> *mut u8 {
    to_payload(&serde_json::json!({ "error": msg.to_string() }).to_string())
}

/// Borrow `len` bytes at `ptr` as `&str`. Empty when `ptr` is null or `len`
/// is 0, so optional inputs can be passed as `(0, 0)`.
///
/// # Safety
/// `ptr`/`len` must describe an initialized, readable region that stays
/// valid for the call.
unsafe fn str_from_parts<'a>(ptr: *const u8, len: usize) -> Result<&'a str, String> {
    if ptr.is_null() || len == 0 {
        return Ok("");
    }
    // SAFETY: the caller guarantees the region is valid and initialized.
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
    std::str::from_utf8(bytes).map_err(|e| format!("input is not valid UTF-8: {e}"))
}

/// Run `f`, converting a panic into a JSON error string. `.nl` input is
/// arbitrary user data; a panic inside the parser or the solver must not
/// poison the wasm instance for the rest of the page's lifetime.
fn guarded(what: &str, f: impl FnOnce() -> *mut u8) -> *mut u8 {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(p) => p,
        Err(_) => error_json(format!("{what} panicked (see the console log for details)")),
    }
}

// ---------------------------------------------------------------------------
// Load + summarize
// ---------------------------------------------------------------------------

/// Parse a `.nl` file and report what is in it.
///
/// `col_*` / `row_*` are the optional sibling `.col` / `.row` name files
/// AMPL writes under `option auxfiles rc;`; pass `(null, 0)` when absent.
/// The parsed model is retained for a following [`pounce_solve`].
///
/// # Safety
/// Each pointer/length pair must describe a readable region valid for the
/// call, or be `(null, 0)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pounce_load(
    nl_ptr: *const u8,
    nl_len: usize,
    col_ptr: *const u8,
    col_len: usize,
    row_ptr: *const u8,
    row_len: usize,
) -> *mut u8 {
    guarded("load", || {
        // SAFETY: forwarded from this function's own safety contract.
        let (nl, col, row) = unsafe {
            (
                str_from_parts(nl_ptr, nl_len),
                str_from_parts(col_ptr, col_len),
                str_from_parts(row_ptr, row_len),
            )
        };
        let (nl, col, row) = match (nl, col, row) {
            (Ok(a), Ok(b), Ok(c)) => (a, b, c),
            (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => return error_json(e),
        };
        if nl.trim().is_empty() {
            return error_json("empty .nl input");
        }

        let mut prob = match parse_nl_text(nl) {
            Ok(p) => p,
            Err(e) => return error_json(format!("could not parse .nl file: {e}")),
        };
        if !prob.complementarity.is_empty() {
            // This entry point solves the model as a plain NLP, which would
            // drop the pairing: refuse rather than solve the relaxation.
            return error_json(format!(
                "this model declares {} complementarity pair(s), which the WebAssembly build \
                 does not support; solve it with the pounce CLI or pounce.Problem",
                prob.complementarity.len()
            ));
        }
        attach_names(&mut prob, col, row);
        #[cfg(feature = "studio")]
        studio::remember_model(&prob);

        let tnlp = match NlTnlp::try_new(prob) {
            Ok(t) => t,
            Err(e) => return error_json(e),
        };
        let tnlp = Rc::new(RefCell::new(tnlp));
        let summary = summarize(&mut tnlp.borrow_mut());
        LAST_SOLVE.with(|slot| *slot.borrow_mut() = None);
        LOADED.with(|slot| *slot.borrow_mut() = Some(Rc::clone(&tnlp)));
        to_payload(&summary.to_string())
    })
}

/// Scatter `.col` / `.row` line-per-name text onto the parsed problem, the
/// same way [`pounce_nl::nl_reader::read_nl_file`] does for files on disk.
/// A name file of the wrong length is ignored rather than mislabeling rows.
fn attach_names(prob: &mut NlProblem, col: &str, row: &str) {
    let lines = |txt: &str| -> Vec<String> {
        txt.lines()
            .map(str::trim_end)
            .filter(|l| !l.is_empty())
            .map(str::to_string)
            .collect()
    };
    let var_names = lines(col);
    if var_names.len() == prob.n {
        prob.var_names = var_names;
    }
    let con_names = lines(row);
    if con_names.len() == prob.m {
        prob.con_names = con_names;
    }
}

/// Classification of a `[lo, hi]` pair, shared by the variable and
/// constraint tallies. `INF` here is AMPL's 1e19 sentinel convention.
const INF: f64 = 1.0e19;

#[derive(Default)]
struct BoundTally {
    free: usize,
    lower_only: usize,
    upper_only: usize,
    boxed: usize,
    fixed: usize,
}

impl BoundTally {
    fn count(lo: &[f64], hi: &[f64]) -> Self {
        let mut t = Self::default();
        for (l, u) in lo.iter().zip(hi.iter()) {
            let has_l = *l > -INF;
            let has_u = *u < INF;
            match (has_l, has_u) {
                (false, false) => t.free += 1,
                (true, false) => t.lower_only += 1,
                (false, true) => t.upper_only += 1,
                (true, true) if l == u => t.fixed += 1,
                (true, true) => t.boxed += 1,
            }
        }
        t
    }

    fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "free": self.free,
            "lower_only": self.lower_only,
            "upper_only": self.upper_only,
            "boxed": self.boxed,
            "fixed": self.fixed,
        })
    }
}

fn preview<T: Clone>(v: &[T]) -> (&[T], bool) {
    if v.len() > PREVIEW_LIMIT {
        (&v[..PREVIEW_LIMIT], true)
    } else {
        (v, false)
    }
}

/// Build the JSON problem summary shown before a solve: sizes, sparsity,
/// how the bounds break down, and how much of the model is nonlinear.
fn summarize(tnlp: &mut NlTnlp) -> serde_json::Value {
    let info = tnlp.get_nlp_info();
    let (n, m, nnz_jac, nnz_hess) = match info {
        Some(i) => (
            i.n as usize,
            i.m as usize,
            i.nnz_jac_g as usize,
            i.nnz_h_lag as usize,
        ),
        None => (0, 0, 0, 0),
    };

    let mut var_lin = vec![Linearity::Linear; n];
    let n_nonlinear_vars = if tnlp.get_variables_linearity(&mut var_lin) {
        var_lin
            .iter()
            .filter(|l| **l == Linearity::NonLinear)
            .count()
    } else {
        0
    };
    let mut con_lin = vec![Linearity::Linear; m];
    let n_nonlinear_cons = if tnlp.get_constraints_linearity(&mut con_lin) {
        con_lin
            .iter()
            .filter(|l| **l == Linearity::NonLinear)
            .count()
    } else {
        0
    };

    let prob = tnlp.problem();
    let var_bounds = BoundTally::count(&prob.x_l, &prob.x_u);
    let con_bounds = BoundTally::count(&prob.g_l, &prob.g_u);
    // A constraint whose bounds coincide is an equality; the rest of the
    // tally reads as inequalities (one-sided or ranged).
    let n_equality = con_bounds.fixed;

    let (var_names, var_names_truncated) = preview(&prob.var_names);
    let (con_names, con_names_truncated) = preview(&prob.con_names);
    let (x0, x0_truncated) = preview(&prob.x0);
    // Bounds for display, with an infinite bound as AMPL's ±1e19 sentinel: JSON has no
    // infinity, and serde_json would write it as `null`.
    let sentinel =
        |v: &[f64]| -> Vec<f64> { preview(v).0.iter().map(|b| b.clamp(-INF, INF)).collect() };
    let (x_l, x_u) = (sentinel(&prob.x_l), sentinel(&prob.x_u));
    let (g_l, g_u) = (sentinel(&prob.g_l), sentinel(&prob.g_u));

    serde_json::json!({
        "n_vars": n,
        "n_cons": m,
        "n_objs": prob.num_obj,
        "sense": if prob.minimize { "minimize" } else { "maximize" },
        "nnz_jac": nnz_jac,
        "nnz_hess": nnz_hess,
        "jac_density": if n * m > 0 { nnz_jac as f64 / (n as f64 * m as f64) } else { 0.0 },
        "n_nonlinear_vars": n_nonlinear_vars,
        "n_nonlinear_cons": n_nonlinear_cons,
        "n_equality_cons": n_equality,
        "n_inequality_cons": m - n_equality,
        "degrees_of_freedom": n as i64 - n_equality as i64,
        "var_bounds": var_bounds.to_json(),
        "con_bounds": con_bounds.to_json(),
        "external_funcs": prob.imported_funcs.iter().map(|f| f.name.clone()).collect::<Vec<_>>(),
        "var_names": var_names,
        "con_names": con_names,
        "x0": x0,
        "x_l": x_l,
        "x_u": x_u,
        "g_l": g_l,
        "g_u": g_u,
        "truncated": var_names_truncated || con_names_truncated || x0_truncated,
        "preview_limit": PREVIEW_LIMIT,
    })
}

// ---------------------------------------------------------------------------
// Per-iteration host call
// ---------------------------------------------------------------------------

/// What one per-iteration call passes the host besides x. See the crate
/// docs, "Per-iteration host call".
#[derive(Clone, Copy, Debug, PartialEq)]
struct IterateCall {
    iter: Index,
    restoration: bool,
    objective: Number,
    inf_pr: Number,
    inf_du: Number,
    mu: Number,
    alpha_pr: Number,
    alpha_du: Number,
}

/// The call into the host's `pounce.iterate` import. Returns `true` when
/// the host asks the solve to stop.
#[cfg(target_family = "wasm")]
mod host {
    #[link(wasm_import_module = "pounce")]
    unsafe extern "C" {
        #[link_name = "iterate"]
        fn pounce_iterate(
            iter: i32,
            restoration: i32,
            objective: f64,
            inf_pr: f64,
            inf_du: f64,
            mu: f64,
            alpha_pr: f64,
            alpha_du: f64,
            x_ptr: *const f64,
            x_len: usize,
        ) -> i32;
    }

    pub(super) fn call(c: &super::IterateCall, x: &[f64]) -> bool {
        let x_ptr = if x.is_empty() {
            std::ptr::null()
        } else {
            x.as_ptr()
        };
        // SAFETY: `x_ptr` and `x.len()` describe a live slice for the whole
        // call, and the import's contract is to read it before returning.
        let stop = unsafe {
            pounce_iterate(
                c.iter,
                i32::from(c.restoration),
                c.objective,
                c.inf_pr,
                c.inf_du,
                c.mu,
                c.alpha_pr,
                c.alpha_du,
                x_ptr,
                x.len(),
            )
        };
        stop != 0
    }
}

/// Off wasm there is no host to import from. The host-side unit tests
/// install a closure here in its place, and without one every call returns
/// "continue".
#[cfg(not(target_family = "wasm"))]
mod host {
    use std::cell::RefCell;

    type Host = Box<dyn FnMut(&super::IterateCall, &[f64]) -> bool>;

    thread_local! {
        pub(super) static HOST: RefCell<Option<Host>> = const { RefCell::new(None) };
    }

    pub(super) fn call(c: &super::IterateCall, x: &[f64]) -> bool {
        HOST.with(|h| h.borrow_mut().as_mut().is_some_and(|f| f(c, x)))
    }
}

/// `wasm_iterate_callback_every` when `wasm_iterate_callback` is on, else
/// `None`.
fn iterate_callback_every(app: &IpoptApplication) -> Option<Index> {
    let on = app
        .options()
        .get_bool_value("wasm_iterate_callback", "")
        .is_ok_and(|(v, _)| v);
    let every = app
        .options()
        .get_integer_value("wasm_iterate_callback_every", "")
        .map_or(1, |(v, _)| v)
        .max(1);
    on.then_some(every)
}

/// The loaded model with a per-iteration callback that calls the host.
/// Installed only with `wasm_iterate_callback yes`; every other method is
/// the model's own.
///
/// It sits at the bottom of the TNLP stack, under presolve, so the iterate
/// it reads ([`with_current_user_iterate`]) has been lifted by every layer
/// above it into the model's own variables and units, by the rules each
/// layer's `finalize_solution` applies to the point the `.sol` reports.
struct IterateCallbackTnlp {
    inner: Rc<RefCell<NlTnlp>>,
    every: Index,
    /// `1` for a minimize model and `-1` for a maximize one: `NlTnlp`
    /// negates a maximize objective, and the host gets the model's own.
    sense: Number,
    /// x for the host, reused across calls.
    x: Vec<f64>,
}

impl IterateCallbackTnlp {
    fn new(inner: Rc<RefCell<NlTnlp>>, every: Index) -> Self {
        let sense = if inner.borrow().problem().minimize {
            1.0
        } else {
            -1.0
        };
        Self {
            inner,
            every,
            sense,
            x: Vec::new(),
        }
    }
}

impl TNLP for IterateCallbackTnlp {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        self.inner.borrow_mut().get_nlp_info()
    }
    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        self.inner.borrow_mut().get_bounds_info(b)
    }
    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        self.inner.borrow_mut().get_starting_point(sp)
    }
    fn eval_f(&mut self, x: &[Number], new_x: bool) -> Option<Number> {
        self.inner.borrow_mut().eval_f(x, new_x)
    }
    fn eval_grad_f(&mut self, x: &[Number], new_x: bool, grad_f: &mut [Number]) -> bool {
        self.inner.borrow_mut().eval_grad_f(x, new_x, grad_f)
    }
    fn eval_g(&mut self, x: &[Number], new_x: bool, g: &mut [Number]) -> bool {
        self.inner.borrow_mut().eval_g(x, new_x, g)
    }
    fn eval_jac_g(&mut self, x: Option<&[Number]>, new_x: bool, mode: SparsityRequest<'_>) -> bool {
        self.inner.borrow_mut().eval_jac_g(x, new_x, mode)
    }
    fn eval_h(
        &mut self,
        x: Option<&[Number]>,
        new_x: bool,
        obj_factor: Number,
        lambda: Option<&[Number]>,
        new_lambda: bool,
        mode: SparsityRequest<'_>,
    ) -> bool {
        self.inner
            .borrow_mut()
            .eval_h(x, new_x, obj_factor, lambda, new_lambda, mode)
    }
    fn finalize_solution(&mut self, sol: Solution<'_>, ip_data: &IpoptData, ip_cq: &IpoptCq) {
        self.inner
            .borrow_mut()
            .finalize_solution(sol, ip_data, ip_cq);
    }
    fn get_var_con_metadata(&mut self, var: &mut MetaData, con: &mut MetaData) -> bool {
        self.inner.borrow_mut().get_var_con_metadata(var, con)
    }
    fn get_scaling_parameters(&mut self, req: ScalingRequest<'_>) -> bool {
        self.inner.borrow_mut().get_scaling_parameters(req)
    }
    fn get_variables_linearity(&mut self, types: &mut [Linearity]) -> bool {
        self.inner.borrow_mut().get_variables_linearity(types)
    }
    fn get_objective_variables_linearity(&mut self, types: &mut [Linearity]) -> bool {
        self.inner
            .borrow_mut()
            .get_objective_variables_linearity(types)
    }
    fn get_constraints_linearity(&mut self, types: &mut [Linearity]) -> bool {
        self.inner.borrow_mut().get_constraints_linearity(types)
    }
    fn get_number_of_nonlinear_variables(&mut self) -> Index {
        self.inner.borrow_mut().get_number_of_nonlinear_variables()
    }
    fn get_list_of_nonlinear_variables(&mut self, pos_nonlin_vars: &mut [Index]) -> bool {
        self.inner
            .borrow_mut()
            .get_list_of_nonlinear_variables(pos_nonlin_vars)
    }
    fn derivative_proofs(&mut self) -> DerivativeProofs {
        self.inner.borrow_mut().derivative_proofs()
    }
    fn update_with_barrier(&mut self, mu: Number) -> bool {
        self.inner.borrow_mut().update_with_barrier(mu)
    }
    fn finalize_metadata(&mut self, var: &MetaData, con: &MetaData) {
        self.inner.borrow_mut().finalize_metadata(var, con);
    }
    fn is_presolve_wrapper(&self) -> bool {
        self.inner.borrow().is_presolve_wrapper()
    }
    fn scaling_factors(&self) -> Option<Vec<Number>> {
        self.inner.borrow().scaling_factors()
    }
    fn presolve_infeasibility_proof(&self) -> Option<InfeasibilityProof> {
        self.inner.borrow().presolve_infeasibility_proof()
    }

    fn presolve_requests_l1_penalty(&self) -> bool {
        self.inner.borrow().presolve_requests_l1_penalty()
    }

    fn hessian_from_algebra(&self) -> bool {
        self.inner.borrow().hessian_from_algebra()
    }

    fn wants_intermediate_callback(&self) -> bool {
        true
    }

    fn wants_current_iterate(&self) -> bool {
        true
    }

    fn intermediate_callback(
        &mut self,
        stats: IterStats,
        ip_data: &IpoptData,
        ip_cq: &IpoptCq,
    ) -> bool {
        let model_continues = self
            .inner
            .borrow_mut()
            .intermediate_callback(stats, ip_data, ip_cq);
        if stats.iter % self.every != 0 {
            return model_continues;
        }
        let restoration = matches!(stats.mode, AlgorithmMode::RestorationPhaseMode);
        // `stats.obj_value` is the objective the algorithm minimizes:
        // scaled, and negated for a maximize model. The iterate carries the
        // scale, so the host gets the model's own objective at no extra
        // evaluation. No iterate is installed during restoration, where the
        // iterate is the feasibility problem's, and then x and the
        // objective are unavailable.
        self.x.clear();
        let mut objective = Number::NAN;
        if !restoration {
            let sense = self.sense;
            let x = &mut self.x;
            with_current_user_iterate(|it| {
                x.extend_from_slice(&it.x);
                let scale = it.scaling.as_ref().map_or(1.0, |s| s.obj);
                if scale != 0.0 {
                    objective = sense * stats.obj_value / scale;
                }
            });
        }
        let call = IterateCall {
            iter: stats.iter,
            restoration,
            objective,
            inf_pr: stats.inf_pr,
            inf_du: stats.inf_du,
            mu: stats.mu,
            alpha_pr: stats.alpha_pr,
            alpha_du: stats.alpha_du,
        };
        let stop = host::call(&call, &self.x);
        model_continues && !stop
    }
}

// ---------------------------------------------------------------------------
// Solve
// ---------------------------------------------------------------------------

/// Solve the model most recently loaded by [`pounce_load`].
///
/// `opts_*` is `ipopt.opt`-style text (`name value` per line, `#` comments)
/// — the same option names the CLI and the Python API take. Pass
/// `(null, 0)` for defaults.
///
/// # Safety
/// `opts_ptr`/`opts_len` must describe a readable region valid for the
/// call, or be `(null, 0)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pounce_solve(opts_ptr: *const u8, opts_len: usize) -> *mut u8 {
    guarded("solve", || {
        // SAFETY: forwarded from this function's own safety contract.
        let opts = match unsafe { str_from_parts(opts_ptr, opts_len) } {
            Ok(s) => s,
            Err(e) => return error_json(e),
        };
        let Some(tnlp) = LOADED.with(|slot| slot.borrow().clone()) else {
            return error_json("no model loaded — call pounce_load first");
        };
        to_payload(&solve_loaded(tnlp, opts).to_string())
    })
}

fn solve_loaded(tnlp: Rc<RefCell<NlTnlp>>, opts: &str) -> serde_json::Value {
    solve_loaded_with(tnlp, opts, |_| {})
}

/// [`solve_loaded`] with a hook to adjust the application once its options
/// are read and before anything is built from them: the studio build uses
/// it to install the JSON debugger.
fn solve_loaded_with(
    tnlp: Rc<RefCell<NlTnlp>>,
    opts: &str,
    configure: impl FnOnce(&mut IpoptApplication),
) -> serde_json::Value {
    let mut app = IpoptApplication::new();
    if let Err(e) = app.initialize_with_options_str(opts) {
        return serde_json::json!({ "error": format!("bad options: {}", e.message) });
    }
    configure(&mut app);
    // This module makes the per-iteration host call, so the options that
    // configure it are honoured here and refused everywhere else.
    app.set_wasm_iterate_callback_available(true);
    let model: Rc<RefCell<dyn TNLP>> = match iterate_callback_every(&app) {
        Some(every) => Rc::new(RefCell::new(IterateCallbackTnlp::new(
            Rc::clone(&tnlp),
            every,
        ))),
        None => Rc::clone(&tnlp) as Rc<RefCell<dyn TNLP>>,
    };
    // Per-iteration rows for the solve report (the CLI does the same for
    // `--json` at full detail): the studio's convergence plots and
    // diagnostics read them. The rows come from the solver's tracing events,
    // so a collector has to be installed for the solve (and the ladder's
    // re-solves): collector only, with no log output to interleave with the
    // console stream or the debugger protocol.
    app.enable_iter_history();
    let _collector = pounce_observability::collector_scope();

    // Wrap in the auxiliary presolve exactly as the CLI does, so a model
    // solved in the browser takes the same path — and reaches the same
    // answer — as `pounce model.nl` on the command line. `NlTnlp` doubles as
    // the `ExpressionProvider` presolve needs for FBBT.
    let presolve_opts = match pounce_presolve::PresolveOptions::from_options_list(app.options()) {
        Ok(o) => o,
        Err(e) => return serde_json::json!({ "error": format!("presolve setup failed: {e}") }),
    };
    // gh#1440: only FBBT reads the model's expression trees once it is
    // loaded, and they are a large part of the 4 GB a wasm instance has. The
    // options first arrive here, so the first solve that does not run FBBT
    // frees them, before it allocates anything of its own. They cannot be
    // rebuilt, so a later solve that wants FBBT has to reload the model.
    if !presolve_opts.reads_expression_trees() {
        drop(tnlp.borrow_mut().drop_expression_trees());
    } else if tnlp.borrow().expression_trees_dropped() {
        return serde_json::json!({ "error":
            "presolve_fbbt=yes needs the model's expression trees, which an earlier solve \
             without it freed to save memory; load the model again and solve with \
             presolve_fbbt=yes first" });
    }
    let presolve = presolve_opts.enabled.then(|| {
        app.set_presolve_already_applied(true);
        Rc::new(RefCell::new(
            pounce_presolve::PresolveTnlp::with_expression_provider(
                Rc::clone(&model),
                Rc::clone(&tnlp) as Rc<RefCell<dyn ExpressionProvider>>,
                presolve_opts,
            ),
        ))
    });
    // Phase 6 (#487) stacks on top of the rest of presolve: it is the one
    // pass that removes columns, so it has to be the outermost layer. The
    // browser reads its results off `NlTnlp` below, which receives the
    // full-space solution from `finalize_solution`, so nothing else here
    // needs to know the reduced problem existed.
    let elim = match (&presolve, presolve_opts.linear_eq_reduction) {
        (Some(p), true) => Some(Rc::new(RefCell::new(
            pounce_presolve::LinearEqElimTnlp::new(
                Rc::clone(p) as Rc<RefCell<dyn TNLP>>,
                presolve_opts,
            ),
        ))),
        _ => None,
    };
    let target: Rc<RefCell<dyn TNLP>> = match (&elim, &presolve) {
        (Some(e), _) => Rc::clone(e) as Rc<RefCell<dyn TNLP>>,
        (None, Some(p)) => Rc::clone(p) as Rc<RefCell<dyn TNLP>>,
        (None, None) => Rc::clone(&model),
    };

    // Wire the restoration phase exactly as the CLI and the C interface do.
    // Without a factory the outer algorithm has no fallback, and the first
    // line-search failure that would enter the ℓ1 feasibility sub-IPM ends
    // the solve as `RestorationFailed` with zero restoration calls — gh#960,
    // where PGLib case6468_rte failed at iteration 54, the exact iteration
    // at which the CLI enters restoration and goes on to solve. The
    // multi-pass provider mints a fresh factory per inner solve, which the
    // second-opinion ladder below needs. `feral_*` / `resto.ma57_*` options
    // are snapshot from the populated option list so they reach the sub-IPM.
    let feral_cfg = feral_config_from_options(app.options());
    let ma57_cfg = ma57_config_from_options(app.options(), "resto.");
    let bff_mint = move || -> InnerBackendFactoryFactory {
        let feral_cfg = feral_cfg.clone();
        let ma57_cfg = ma57_cfg.clone();
        Box::new(move || default_backend_factory(feral_cfg.clone(), ma57_cfg.clone()))
    };
    let resto_provider = make_default_restoration_factory_provider(
        RestoAlgorithmBuilder::new(),
        app.algorithm_builder_from_options(),
        bff_mint,
    );
    app.set_restoration_factory_provider(resto_provider);

    // The run-ending verdict belongs to the whole run, so it is deferred
    // through the second-opinion ladder, which prints it once with the
    // status that actually ships (the browser streams stdout as its log).
    app.defer_end_verdict();
    let status = app.optimize_tnlp(Rc::clone(&target));
    let stats = app.statistics();
    // Second-opinion ladder, on by default in every other single-solve
    // entry point: a failing verdict is re-solved along deliberately
    // different trajectories and a re-solve is promoted only if it
    // converges. A converged solve pays nothing. Narration joins the
    // solver's own log, gated as the C interface gates it.
    let narrate = pounce_algorithm::second_opinion::narration_is_wanted(app.options());
    let ladder = run_second_opinion_ladder(&mut app, target, status, stats, &mut |line| {
        if narrate {
            println!("{line}");
        }
    });
    // gh #850: what the ladder did, for the solve report — the same block
    // the CLI writes, taken before `statistics` moves out of the outcome.
    let second_opinion = ladder.reportable().then(|| ladder.report_info());
    let status = ladder.status;
    let stats = ladder.statistics;
    let presolve_report = presolve.as_ref().map(|p| {
        let h = p.borrow();
        let tr = h.tighten_report();
        serde_json::json!({
            "tightened_bounds": tr.n_tightened,
            "newly_finite_bounds": tr.n_new_finite,
            "dropped_rows": h.n_dropped_rows(),
            "eliminated_columns": elim
                .as_ref()
                .map(|e| e.borrow().n_eliminated_vars())
                .unwrap_or(0),
            "eliminated_rows": elim
                .as_ref()
                .map(|e| e.borrow().n_eliminated_rows())
                .unwrap_or(0),
        })
    });

    let mut t = tnlp.borrow_mut();
    // Carry the duals and the objective back into the user's sense (gh#959). A
    // `maximize` model is solved as `min -f` — `NlTnlp::eval_f` negates it —
    // so every multiplier the engine produced belongs to that Lagrangian, and
    // reporting it unchanged puts the browser's marginals and reduced costs
    // opposite in sign to the ones the CLI writes for the same file. Upstream
    // does this in `AmplTNLP::finalize_solution`; the CLI does it where it
    // assembles the `.sol` blocks. `+1` for a minimize model, so nothing moves
    // on the path everything else takes.
    let dual_sign: f64 = if t.problem().minimize { 1.0 } else { -1.0 };
    let x: Vec<f64> = t.final_x().map(<[f64]>::to_vec).unwrap_or_default();
    let lambda: Vec<f64> = t
        .final_lambda()
        .map(|l| l.iter().map(|&v| dual_sign * v).collect())
        .unwrap_or_default();
    let (z_l, z_u) = t
        .final_bound_multipliers()
        .map(|(l, u)| {
            (
                l.iter().map(|&v| dual_sign * v).collect::<Vec<f64>>(),
                u.iter().map(|&v| dual_sign * v).collect::<Vec<f64>>(),
            )
        })
        .unwrap_or_default();
    // Same conversion, one field over: a `maximize` model's `final_obj` is the
    // internal `min -f` value, and reporting it unchanged puts the browser's
    // objective opposite in sign to the one the CLI's JSON report carries for
    // the same file (gh#959 follow-up).
    let objective = dual_sign * t.final_obj();
    // Constraint values at the returned point, so the page can show which
    // rows are tight or violated without re-evaluating the model in JS.
    let m = t.problem().m;
    let mut g = vec![0.0; m];
    if x.is_empty() || !t.eval_g(&x, true, &mut g) {
        g.clear();
    }
    let (g_l, g_u) = (t.problem().g_l.clone(), t.problem().g_u.clone());

    // Remember what a `.sol` download would need: AMPL's file carries the
    // primal and dual blocks plus the solver's own status line, and the
    // multipliers are not reconstructible from the JSON payload (which
    // truncates long vectors for display).
    // The `pounce.solve-report/v1` document the CLI writes with `--json`, at
    // full detail (per-iteration rows included): what the studio's report
    // and diagnostics read.
    let mut builder = ReportBuilder::new(ReportDetail::Full, InputDescriptor::TnlpDirect);
    builder.problem.n_variables = t.problem().n as _;
    builder.problem.n_constraints = m as _;
    builder.problem.n_objectives = 1;
    builder.problem.minimize = t.problem().minimize;
    builder.solution.engine = if app.answer_from_active_set_sqp() {
        "sqp-active-set"
    } else {
        "nlp"
    }
    .to_string();
    builder.solution.status = status;
    builder.solution.solve_result_num = status_to_solve_result_num(status);
    builder.solution.objective = objective;
    builder.solution.x = x.clone();
    builder.solution.lambda = lambda.clone();
    builder.ingest_stats(&stats);
    builder.stats.final_objective = objective;
    if let Some(linsol) = app.linear_solver_summary() {
        builder.set_linear_solver_summary(linsol);
    }
    if let Some(info) = second_opinion {
        builder.set_second_opinion(info);
    }
    let report = serde_json::to_value(builder.finish()).unwrap_or(serde_json::Value::Null);

    LAST_SOLVE.with(|slot| {
        *slot.borrow_mut() = Some(SolveOutcome {
            x: x.clone(),
            g: g.clone(),
            lambda: lambda.clone(),
            z_l,
            z_u,
            status,
            report,
        })
    });

    let (x_prev, x_truncated) = preview(&x);
    let (g_prev, g_truncated) = preview(&g);
    let (g_l_prev, _) = preview(&g_l);
    let (g_u_prev, _) = preview(&g_u);
    let (lambda_prev, _) = preview(&lambda);

    serde_json::json!({
        "status": format!("{status:?}"),
        "status_code": status.as_int(),
        "success": status.as_int() >= 0,
        "objective": objective,
        "iterations": stats.iteration_count,
        "wall_time_secs": stats.total_wallclock_time_secs,
        "dual_infeasibility": stats.final_unscaled_dual_inf,
        "constraint_violation": stats.final_unscaled_constr_viol,
        "complementarity": stats.final_unscaled_compl,
        "kkt_error": stats.final_unscaled_kkt_error,
        "restoration_calls": stats.restoration_calls,
        // On a promotion the reported status and counts are the rescuing
        // re-solve's; these two keep the base solve's failure visible
        // (gh#850).
        "base_status": format!("{:?}", ladder.base_status),
        "second_opinion": ladder.promoted_by,
        "presolve": presolve_report,
        "evals": {
            "objective": stats.num_obj_evals,
            "objective_grad": stats.num_obj_grad_evals,
            "constraints": stats.num_constr_evals,
            "constraint_jac": stats.num_constr_jac_evals,
            "hessian": stats.num_hess_evals,
        },
        "x": x_prev,
        // POUNCE's Lagrange multipliers (L = f + λ'g). AMPL's `.sol` dual
        // block is the marginal value dobj/db = -λ, and `pounce_solution_sol`
        // applies that negation; this field is the raw multiplier.
        "lambda": lambda_prev,
        "g": g_prev,
        "g_l": g_l_prev,
        "g_u": g_u_prev,
        "truncated": x_truncated || g_truncated,
    })
}

// ---------------------------------------------------------------------------
// Solve report
// ---------------------------------------------------------------------------

/// The last solve's `pounce.solve-report/v1` document — the JSON `pounce
/// model.nl --json` writes, at full detail (per-iteration rows included) —
/// or `null` when no solve has completed since the model was loaded.
#[unsafe(no_mangle)]
pub extern "C" fn pounce_solve_report() -> *mut u8 {
    guarded("solve_report", || {
        let report = LAST_SOLVE.with(|slot| {
            slot.borrow()
                .as_ref()
                .map(|o| o.report.clone())
                .unwrap_or(serde_json::Value::Null)
        });
        to_payload(&report.to_string())
    })
}

// ---------------------------------------------------------------------------
// Options catalog
// ---------------------------------------------------------------------------

/// Every registered solver option as a JSON array, in registration order:
/// `name`, `type` (`number` / `integer` / `string`), `default`, `category`,
/// `short` and `long` descriptions, `advanced`, the registered bounds
/// (`lower` / `upper`, `null` when unbounded, with `lower_strict` /
/// `upper_strict`), and `valid` (`{value, description}` for string options
/// with an enumerated set). The same registry the solver validates an
/// options string against, so a front end built from it cannot offer an
/// option the solver would reject.
#[unsafe(no_mangle)]
pub extern "C" fn pounce_options_catalog() -> *mut u8 {
    guarded("options_catalog", || {
        to_payload(&options_catalog(&IpoptApplication::new()).to_string())
    })
}

fn options_catalog(app: &IpoptApplication) -> serde_json::Value {
    use pounce_common::reg_options::{DefaultValue, OptionType};
    let finite = |has: bool, v: f64| has.then_some(v).filter(|v| v.is_finite());
    let options: Vec<serde_json::Value> = app
        .registered_options()
        .registered_options_in_order()
        .iter()
        .map(|o| {
            let ty = match o.option_type {
                OptionType::OT_Number => "number",
                OptionType::OT_Integer => "integer",
                OptionType::OT_String => "string",
                OptionType::OT_Unknown => "unknown",
            };
            let default = match &o.default {
                DefaultValue::None => serde_json::Value::Null,
                DefaultValue::Number(v) => serde_json::json!(v),
                DefaultValue::Integer(v) => serde_json::json!(v),
                DefaultValue::String(v) => serde_json::json!(v),
            };
            serde_json::json!({
                "name": o.name,
                "type": ty,
                "default": default,
                "category": o.category,
                "short": o.short_description,
                "long": o.long_description,
                "advanced": o.advanced,
                "lower": finite(o.has_lower, o.lower),
                "lower_strict": o.lower_strict,
                "upper": finite(o.has_upper, o.upper),
                "upper_strict": o.upper_strict,
                "valid": o.valid_strings.iter().map(|e| serde_json::json!({
                    "value": e.value,
                    "description": e.description,
                })).collect::<Vec<_>>(),
            })
        })
        .collect();
    serde_json::Value::Array(options)
}

// ---------------------------------------------------------------------------
// Point evaluation (the studio's constraint views)
// ---------------------------------------------------------------------------

/// Cap on the points one [`pounce_eval_slice`] call evaluates, and on the
/// point × row values it returns: a 500 × 500 grid, and enough rows of it to
/// draw every constraint of the book-sized models the slice view is for.
const SLICE_MAX_POINTS: usize = 250_000;
const SLICE_MAX_VALUES: usize = 5_000_000;

/// Evaluate the loaded model at a point. Input JSON: `{"x": [...]}` (the
/// model's own variable order; omitted → the `.nl` starting point). Returns
/// `f` (in the model's sense: a `maximize` objective is reported as written,
/// not negated), `grad_f`, `g`, and the constraint Jacobian as 0-based
/// `{irow, jcol, vals}` triplets. A failed evaluation (a domain error such as
/// `log` of a negative) reports `null` for that quantity.
///
/// # Safety
/// `ptr`/`len` must describe a readable region valid for the call, or be
/// `(null, 0)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pounce_eval(ptr: *const u8, len: usize) -> *mut u8 {
    guarded("eval", || {
        // SAFETY: forwarded from this function's own safety contract.
        let req = match unsafe { json_arg(ptr, len) } {
            Ok(v) => v,
            Err(e) => return error_json(e),
        };
        let Some(tnlp) = LOADED.with(|slot| slot.borrow().clone()) else {
            return error_json("no model loaded — call pounce_load first");
        };
        let mut t = tnlp.borrow_mut();
        let x = match point_arg(&req, "x", &t) {
            Ok(x) => x,
            Err(e) => return error_json(e),
        };
        to_payload(&eval_at(&mut t, &x).to_string())
    })
}

fn eval_at(t: &mut NlTnlp, x: &[f64]) -> serde_json::Value {
    use pounce_nlp::tnlp::SparsityRequest;
    let (n, m) = (t.problem().n, t.problem().m);
    let sense = if t.problem().minimize { 1.0 } else { -1.0 };
    let f = t.eval_f(x, true).map(|v| sense * v);
    let mut grad = vec![0.0; n];
    let grad = t
        .eval_grad_f(x, false, &mut grad)
        .then(|| grad.iter().map(|v| sense * v).collect::<Vec<_>>());
    let mut g = vec![0.0; m];
    let g = t.eval_g(x, false, &mut g).then_some(g);
    let nnz = t.get_nlp_info().map(|i| i.nnz_jac_g as usize).unwrap_or(0);
    let (mut irow, mut jcol, mut vals) = (vec![0; nnz], vec![0; nnz], vec![0.0; nnz]);
    let structure = t.eval_jac_g(
        None,
        false,
        SparsityRequest::Structure {
            irow: &mut irow,
            jcol: &mut jcol,
        },
    );
    let values = structure
        && t.eval_jac_g(
            Some(x),
            false,
            SparsityRequest::Values { values: &mut vals },
        );
    let jac = structure.then(|| {
        serde_json::json!({
            "irow": irow,
            "jcol": jcol,
            "vals": values.then_some(vals),
        })
    });
    serde_json::json!({ "f": f, "grad_f": grad, "g": g, "jac": jac })
}

/// Evaluate the objective and constraints on a grid through a point, for
/// the studio's 2-D slice view. Input JSON:
///
/// ```json
/// {"x": [...], "i": 0, "j": 1, "range_i": [lo, hi], "range_j": [lo, hi],
///  "nx": 101, "ny": 101, "rows": [0, 3]}
/// ```
///
/// Variables `i` and `j` sweep their ranges on an `nx` × `ny` grid while every
/// other variable stays at `x` (omitted → the starting point). `rows` limits
/// the constraints returned (omitted → all). Returns `xi` / `xj` (the grid
/// coordinates), `f` (row-major, `xj` outer, `xi` inner; model sense), and
/// `g` keyed by row index; a point where an evaluation fails is `null`.
///
/// # Safety
/// `ptr`/`len` must describe a readable region valid for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pounce_eval_slice(ptr: *const u8, len: usize) -> *mut u8 {
    guarded("eval_slice", || {
        // SAFETY: forwarded from this function's own safety contract.
        let req = match unsafe { json_arg(ptr, len) } {
            Ok(v) => v,
            Err(e) => return error_json(e),
        };
        let Some(tnlp) = LOADED.with(|slot| slot.borrow().clone()) else {
            return error_json("no model loaded — call pounce_load first");
        };
        let mut t = tnlp.borrow_mut();
        match eval_slice(&mut t, &req) {
            Ok(v) => to_payload(&v.to_string()),
            Err(e) => error_json(e),
        }
    })
}

fn eval_slice(t: &mut NlTnlp, req: &serde_json::Value) -> Result<serde_json::Value, String> {
    let (n, m) = (t.problem().n, t.problem().m);
    let mut x = point_arg(req, "x", t)?;
    let index = |key: &str| -> Result<usize, String> {
        let i = req[key]
            .as_u64()
            .ok_or_else(|| format!("`{key}` must be a variable index"))? as usize;
        if i >= n {
            return Err(format!("`{key}` = {i} is out of range for {n} variables"));
        }
        Ok(i)
    };
    let range = |key: &str| -> Result<(f64, f64), String> {
        match req[key].as_array().map(|a| a.as_slice()) {
            Some([lo, hi]) => match (lo.as_f64(), hi.as_f64()) {
                (Some(lo), Some(hi)) if lo.is_finite() && hi.is_finite() && lo < hi => Ok((lo, hi)),
                _ => Err(format!("`{key}` must be [lo, hi] with finite lo < hi")),
            },
            _ => Err(format!("`{key}` must be [lo, hi]")),
        }
    };
    let count = |key: &str| -> Result<usize, String> {
        match req[key].as_u64() {
            Some(k) if k >= 2 => Ok(k as usize),
            _ => Err(format!("`{key}` must be an integer >= 2")),
        }
    };
    let (i, j) = (index("i")?, index("j")?);
    if i == j {
        return Err("`i` and `j` must be different variables".into());
    }
    let ((ilo, ihi), (jlo, jhi)) = (range("range_i")?, range("range_j")?);
    let (nx, ny) = (count("nx")?, count("ny")?);
    let rows: Vec<usize> = match req.get("rows") {
        None | Some(serde_json::Value::Null) => (0..m).collect(),
        Some(v) => v
            .as_array()
            .ok_or("`rows` must be an array of row indices")?
            .iter()
            .map(|r| match r.as_u64() {
                Some(r) if (r as usize) < m => Ok(r as usize),
                _ => Err(format!("row {r} is out of range for {m} constraints")),
            })
            .collect::<Result<_, _>>()?,
    };
    let points = nx * ny;
    if points > SLICE_MAX_POINTS {
        return Err(format!(
            "{nx} x {ny} grid exceeds {SLICE_MAX_POINTS} points"
        ));
    }
    if points * rows.len() > SLICE_MAX_VALUES {
        return Err(format!(
            "{points} points x {} rows exceeds {SLICE_MAX_VALUES} values; pass `rows`",
            rows.len()
        ));
    }
    let lin =
        |lo: f64, hi: f64, k: usize, count: usize| lo + (hi - lo) * k as f64 / (count - 1) as f64;
    let xi: Vec<f64> = (0..nx).map(|k| lin(ilo, ihi, k, nx)).collect();
    let xj: Vec<f64> = (0..ny).map(|k| lin(jlo, jhi, k, ny)).collect();
    let sense = if t.problem().minimize { 1.0 } else { -1.0 };
    let mut f = Vec::with_capacity(points);
    let mut gs: Vec<Vec<Option<f64>>> = vec![Vec::with_capacity(points); rows.len()];
    let mut g = vec![0.0; m];
    for &vj in &xj {
        for &vi in &xi {
            x[i] = vi;
            x[j] = vj;
            f.push(t.eval_f(&x, true).map(|v| sense * v));
            let ok = m > 0 && t.eval_g(&x, false, &mut g);
            for (col, &r) in gs.iter_mut().zip(&rows) {
                col.push(ok.then_some(g[r]));
            }
        }
    }
    let g: serde_json::Map<String, serde_json::Value> = rows
        .iter()
        .zip(gs)
        .map(|(r, v)| (r.to_string(), serde_json::json!(v)))
        .collect();
    Ok(serde_json::json!({ "xi": xi, "xj": xj, "f": f, "g": g }))
}

/// Parse a JSON request argument; `(null, 0)` is an empty object.
///
/// # Safety
/// As [`str_from_parts`].
unsafe fn json_arg(ptr: *const u8, len: usize) -> Result<serde_json::Value, String> {
    // SAFETY: forwarded from this function's own safety contract.
    let text = unsafe { str_from_parts(ptr, len) }?;
    if text.trim().is_empty() {
        return Ok(serde_json::json!({}));
    }
    serde_json::from_str(text).map_err(|e| format!("bad request JSON: {e}"))
}

/// The point named `key` in a request, checked against the model's size;
/// absent → the `.nl` starting point.
fn point_arg(req: &serde_json::Value, key: &str, t: &NlTnlp) -> Result<Vec<f64>, String> {
    let n = t.problem().n;
    match req.get(key) {
        None | Some(serde_json::Value::Null) => Ok(t.problem().x0.clone()),
        Some(v) => {
            let x: Vec<f64> = v
                .as_array()
                .ok_or(format!("`{key}` must be an array of numbers"))?
                .iter()
                .map(|e| {
                    e.as_f64()
                        .ok_or(format!("`{key}` must be an array of numbers"))
                })
                .collect::<Result<_, _>>()?;
            if x.len() != n {
                return Err(format!(
                    "`{key}` has {} entries; the model has {n} variables",
                    x.len()
                ));
            }
            Ok(x)
        }
    }
}

#[cfg(feature = "studio")]
mod studio;

// ---------------------------------------------------------------------------
// AMPL .sol export
// ---------------------------------------------------------------------------

/// Format the last solve as an AMPL `.sol` file — the same writer, and so
/// the same bytes, as `pounce model.nl` produces on disk. Lets a browser
/// result be read back by AMPL (`solve_result_num`, `_var.X`, `_con.dual`)
/// or by Pyomo's `.sol` reader.
///
/// Returns null when no solve has completed since the model was loaded.
#[unsafe(no_mangle)]
pub extern "C" fn pounce_solution_sol() -> *mut u8 {
    guarded("sol export", || {
        LAST_SOLVE.with(|slot| match &*slot.borrow() {
            None => std::ptr::null_mut(),
            Some(outcome) => {
                let message = format!("POUNCE {}: {:?}", env!("CARGO_PKG_VERSION"), outcome.status);
                // Reduced costs, exactly as the CLI writes them (gh #296):
                // `ipopt_zL_out = +z_l`, `ipopt_zU_out = -z_u`, so Pyomo's
                // `model.ipopt_zL_out` / AMPL's `.rc` read the same numbers
                // from a browser solve as from a command-line one.
                let suffixes = [
                    SolSuffix {
                        name: "ipopt_zL_out".to_string(),
                        target: SolSuffixTarget::Var,
                        values: SolSuffixValues::Real(outcome.z_l.clone()),
                    },
                    SolSuffix {
                        name: "ipopt_zU_out".to_string(),
                        target: SolSuffixTarget::Var,
                        values: SolSuffixValues::Real(outcome.z_u.iter().map(|&z| -z).collect()),
                    },
                ];
                to_payload(&format_sol(&SolutionFile {
                    message: &message,
                    x: &outcome.x,
                    mult_g: &outcome.lambda,
                    solve_result_num: pounce_solve_report::status_to_solve_result_num(
                        outcome.status,
                    ),
                    suffixes: &suffixes,
                }))
            }
        })
    })
}

/// Format the last solve as CSV: one row per variable and per constraint,
/// with the model's own names when a `.col` / `.row` file was supplied.
///
/// Unlike the JSON the page renders from — which truncates long vectors so a
/// large model stays displayable — this carries every row.
///
/// Returns null when no solve has completed since the model was loaded.
#[unsafe(no_mangle)]
pub extern "C" fn pounce_solution_csv() -> *mut u8 {
    guarded("csv export", || {
        let Some(tnlp) = LOADED.with(|slot| slot.borrow().clone()) else {
            return std::ptr::null_mut();
        };
        LAST_SOLVE.with(|slot| match &*slot.borrow() {
            None => std::ptr::null_mut(),
            Some(outcome) => {
                let t = tnlp.borrow();
                let prob = t.problem();
                let mut out = String::from("kind,index,name,value,lower,upper,multiplier\n");
                for (i, v) in outcome.x.iter().enumerate() {
                    let name = prob.var_names.get(i).cloned().unwrap_or_default();
                    let (lo, hi) = (prob.x_l[i], prob.x_u[i]);
                    out.push_str(&format!(
                        "variable,{i},{},{v:.17e},{lo:.17e},{hi:.17e},\n",
                        csv_field(&name, i, "x")
                    ));
                }
                for (i, v) in outcome.g.iter().enumerate() {
                    let name = prob.con_names.get(i).cloned().unwrap_or_default();
                    let (lo, hi) = (prob.g_l[i], prob.g_u[i]);
                    let mult = outcome.lambda.get(i).copied().unwrap_or(0.0);
                    out.push_str(&format!(
                        "constraint,{i},{},{v:.17e},{lo:.17e},{hi:.17e},{mult:.17e}\n",
                        csv_field(&name, i, "c")
                    ));
                }
                to_payload(&out)
            }
        })
    })
}

/// A quoted CSV name field, falling back to `x[i]` / `c[i]` when the model
/// shipped no name files. Embedded quotes are doubled, per RFC 4180.
fn csv_field(name: &str, index: usize, fallback: &str) -> String {
    let text = if name.is_empty() {
        format!("{fallback}[{index}]")
    } else {
        name.to_string()
    };
    format!("\"{}\"", text.replace('"', "\"\""))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two variables, one nonlinear equality, one linear inequality —
    /// small enough to keep inline, big enough that every field of the
    /// summary has something to say.
    const SIMPLE_NL: &str = include_str!("../tests/simple.nl");

    /// Read a returned payload the way the JS side does — length prefix
    /// first, then that many bytes — and release it.
    fn take_payload(ptr: *mut u8) -> Option<String> {
        if ptr.is_null() {
            return None;
        }
        // SAFETY: `ptr` is a payload this module just returned, so the
        // prefix and the bytes behind it are initialized and owned.
        let text = unsafe {
            let len = std::ptr::read_unaligned(ptr.cast::<u32>()) as usize;
            let bytes = std::slice::from_raw_parts(ptr.add(PREFIX), len);
            String::from_utf8_lossy(bytes).into_owned()
        };
        unsafe { pounce_free_payload(ptr) };
        Some(text)
    }

    /// Call the C ABI the way JS does — bytes in, JSON out — and hand back
    /// the parsed payload.
    fn call_load(nl: &str, col: &str, row: &str) -> serde_json::Value {
        let ptr = unsafe {
            pounce_load(
                nl.as_ptr(),
                nl.len(),
                col.as_ptr(),
                col.len(),
                row.as_ptr(),
                row.len(),
            )
        };
        let s = take_payload(ptr).expect("load must return a payload");
        serde_json::from_str(&s).expect("entry points must return JSON")
    }

    fn call_solve(opts: &str) -> serde_json::Value {
        let ptr = unsafe { pounce_solve(opts.as_ptr(), opts.len()) };
        let s = take_payload(ptr).expect("solve must return a payload");
        serde_json::from_str(&s).expect("entry points must return JSON")
    }

    /// gh#1440: a solve without FBBT frees the expression trees, FBBT before
    /// that works, and FBBT after it is refused rather than a panic.
    #[test]
    fn expression_trees_are_freed_by_the_first_solve_without_fbbt() {
        let dropped = || {
            LOADED.with(|slot| {
                let slot = slot.borrow();
                slot.as_ref().unwrap().borrow().expression_trees_dropped()
            })
        };
        let fbbt = "presolve yes\npresolve_fbbt yes\n";
        // A `sin` in row 1: a body the parser keeps as a tree.
        let nl = SIMPLE_NL.replace("C1\nn0\n", "C1\no41\nv0\n");
        assert_ne!(nl, SIMPLE_NL);

        call_load(&nl, "", "");
        assert!(!dropped(), "loading keeps them");
        let first = call_solve(fbbt);
        assert!(first["error"].is_null(), "{first}");
        assert!(!dropped(), "an FBBT solve keeps them");
        let second = call_solve("");
        assert!(second["error"].is_null(), "{second}");
        assert!(dropped(), "a solve without FBBT frees them");
        let again = call_solve("presolve yes\n");
        assert_eq!(again["x"], call_solve("presolve yes\n")["x"]);

        let refused = call_solve(fbbt);
        assert!(
            refused["error"]
                .as_str()
                .unwrap()
                .contains("load the model again"),
            "{refused}"
        );
        call_load(&nl, "", "");
        let reloaded = call_solve(fbbt);
        assert_eq!(reloaded["x"], first["x"], "{reloaded}");
    }

    #[test]
    fn load_reports_problem_shape() {
        let s = call_load(SIMPLE_NL, "alpha\nbeta\n", "ring\nline\n");
        assert_eq!(s["n_vars"], 2);
        assert_eq!(s["n_cons"], 2);
        assert_eq!(s["sense"], "minimize");
        assert_eq!(s["var_names"][0], "alpha");
        assert_eq!(s["con_names"][1], "line");
        // One nonlinear row (the circle), one linear row.
        assert_eq!(s["n_nonlinear_cons"], 1);
        assert!(s["nnz_jac"].as_u64().unwrap_or(0) > 0);
        // Bounds: x in [-10, 10]; the circle is an equality (= 1), the line a lower bound (>= 0)
        // whose missing upper bound is the 1e19 sentinel, not `null`.
        assert_eq!(s["x_l"], serde_json::json!([-10.0, -10.0]));
        assert_eq!(s["x_u"], serde_json::json!([10.0, 10.0]));
        assert_eq!(s["g_l"], serde_json::json!([1.0, 0.0]));
        assert_eq!(s["g_u"][0], 1.0);
        assert!(
            s["g_u"][1].as_f64().is_some_and(|u| u >= INF),
            "{}",
            s["g_u"]
        );
    }

    #[test]
    fn name_files_of_the_wrong_length_are_ignored() {
        let s = call_load(SIMPLE_NL, "only_one\n", "");
        assert!(
            s["var_names"]
                .as_array()
                .map(Vec::is_empty)
                .unwrap_or(false),
            "a .col file that does not match n must not be applied"
        );
    }

    #[test]
    fn bad_input_is_an_error_not_a_panic() {
        assert!(call_load("not an nl file at all", "", "")["error"].is_string());
        assert!(call_load("", "", "")["error"].is_string());
    }

    #[test]
    fn solve_runs_the_loaded_model() {
        call_load(SIMPLE_NL, "", "");
        let r = call_solve("print_level 0\n");
        assert_eq!(r["success"], true, "solve payload: {r}");
        assert!(r["iterations"].as_i64().unwrap_or(0) > 0);
        // min x0 s.t. x0^2 + x1^2 == 1, x0 + x1 >= 0  ⇒  x0 = -1/√2.
        let obj = r["objective"].as_f64().unwrap_or(f64::NAN);
        assert!(
            (obj + 0.5f64.sqrt()).abs() < 1e-6,
            "unexpected objective {obj}"
        );
        assert_eq!(r["x"].as_array().map(Vec::len), Some(2));
        assert_eq!(r["g"].as_array().map(Vec::len), Some(2));
    }

    #[test]
    fn solving_with_no_model_loaded_is_an_error() {
        LOADED.with(|slot| *slot.borrow_mut() = None);
        assert!(call_solve("")["error"].is_string());
    }

    #[test]
    fn round_trips_a_payload_of_every_size_near_the_prefix() {
        // The length prefix is the whole reason a payload is readable; an
        // off-by-one there would corrupt short payloads first.
        for len in [0usize, 1, 3, 4, 5, 4096] {
            let text = "x".repeat(len);
            let ptr = to_payload(&text);
            assert!(!ptr.is_null(), "allocation failed at len {len}");
            assert_eq!(take_payload(ptr).as_deref(), Some(text.as_str()));
        }
    }

    #[test]
    fn sol_export_matches_the_solve() {
        call_load(SIMPLE_NL, "", "");
        assert!(
            pounce_solution_sol().is_null(),
            "a .sol before any solve would describe nothing"
        );
        let r = call_solve("print_level 0\n");
        let sol = take_payload(pounce_solution_sol()).expect("sol after a solve");

        assert!(sol.starts_with("POUNCE "), "missing status line:\n{sol}");
        assert!(sol.contains("SolveSucceeded"), "unexpected status:\n{sol}");
        // Four-integer count block for m = 2, n = 2, then `objno 0 0`
        // (SolveSucceeded). The dual block is written before the primal.
        assert!(sol.contains("\n2\n2\n2\n2\n"), "count block wrong:\n{sol}");
        assert!(sol.contains("\nobjno 0 0\n"), "objno wrong:\n{sol}");
        // Reduced costs ride along in the same suffix blocks the CLI writes,
        // so Pyomo's `ipopt_zL_out` / `ipopt_zU_out` are populated.
        assert!(
            sol.contains("\nipopt_zL_out\n"),
            "missing zL suffix:\n{sol}"
        );
        assert!(
            sol.contains("\nipopt_zU_out\n"),
            "missing zU suffix:\n{sol}"
        );
        // The primal block must be the x the JSON reported.
        let x0 = r["x"][0].as_f64().unwrap_or(f64::NAN);
        assert!(
            sol.contains(&format!("{x0:.17e}")),
            "x[0] = {x0} missing from the primal block:\n{sol}"
        );
    }

    #[test]
    fn csv_export_covers_every_row() {
        call_load(SIMPLE_NL, "alpha\nbeta\n", "ring\nline\n");
        assert!(pounce_solution_csv().is_null(), "csv before a solve");
        call_solve("print_level 0\n");
        let csv = take_payload(pounce_solution_csv()).expect("csv after a solve");

        let lines: Vec<&str> = csv.trim_end().split('\n').collect();
        // Header + 2 variables + 2 constraints, with the model's own names.
        assert_eq!(lines.len(), 5, "unexpected csv:\n{csv}");
        assert!(lines[0].starts_with("kind,index,name,value"));
        assert!(
            lines[1].starts_with("variable,0,\"alpha\","),
            "{}",
            lines[1]
        );
        assert!(
            lines[3].starts_with("constraint,0,\"ring\","),
            "{}",
            lines[3]
        );
        // Bounds ride along so a reader can see which rows are tight.
        assert_eq!(lines[4].split(',').count(), 7);
    }

    #[test]
    fn csv_falls_back_to_index_labels_without_name_files() {
        call_load(SIMPLE_NL, "", "");
        call_solve("print_level 0\n");
        let csv = take_payload(pounce_solution_csv()).expect("csv");
        assert!(csv.contains("variable,0,\"x[0]\","), "{csv}");
        assert!(csv.contains("constraint,1,\"c[1]\","), "{csv}");
    }

    #[test]
    fn loading_a_new_model_invalidates_the_previous_sol() {
        call_load(SIMPLE_NL, "", "");
        call_solve("print_level 0\n");
        assert!(take_payload(pounce_solution_sol()).is_some());
        // A fresh load must not leave the old solve downloadable — that .sol
        // would carry the previous model's x against the new model's name
        // files.
        call_load(SIMPLE_NL, "", "");
        assert!(
            pounce_solution_sol().is_null(),
            "stale .sol survived a reload"
        );
    }

    /// gh#960: the browser shim built a bare `IpoptApplication` and never
    /// installed a restoration phase, so the first time the filter line
    /// search asked for restoration the solve ended `RestorationFailed`
    /// with `restoration_calls == 0` — on PGLib case6468_rte, at exactly
    /// the iteration where the native CLI enters restoration and goes on to
    /// solve. This model needs restoration five times on the CLI path and
    /// still solves, so it fails the same way without the wiring.
    #[test]
    fn a_solve_that_needs_restoration_reaches_it() {
        const POOLING_NL: &str = include_str!("../../pounce-cli/tests/fixtures/pooling_rt2stp.nl");
        call_load(POOLING_NL, "", "");
        let r = call_solve("print_level 0\n");
        assert_eq!(r["status"], "SolveSucceeded", "solve payload: {r}");
        assert!(
            r["restoration_calls"].as_i64().unwrap_or(0) > 0,
            "the fixture no longer exercises restoration: {r}"
        );
        // One of the fixture's two certified optima: Ipopt's local -3273.955
        // or the global -4391.826 (MINLPLib -4391.825893). Which one a run
        // reaches is a rounding fact on this nonconvex model -- it differs
        // between FERAL's NEON and AVX2 kernels on feral 0.21 -- so pinning
        // one would pin the platform, not the restoration wiring.
        let obj = r["objective"].as_f64().unwrap_or(f64::NAN);
        assert!(
            (obj + 3273.954993).abs() < 1e-4 || (obj + 4391.826007).abs() < 1e-4,
            "unexpected objective {obj}"
        );
    }

    #[test]
    fn bad_options_are_reported() {
        call_load(SIMPLE_NL, "", "");
        assert!(call_solve("max_iter not_an_integer\n")["error"].is_string());
    }

    fn call_json(
        f: unsafe extern "C" fn(*const u8, usize) -> *mut u8,
        req: &serde_json::Value,
    ) -> serde_json::Value {
        let req = req.to_string();
        let ptr = unsafe { f(req.as_ptr(), req.len()) };
        let s = take_payload(ptr).expect("entry points return a payload");
        serde_json::from_str(&s).expect("entry points must return JSON")
    }

    fn close(a: &serde_json::Value, b: f64) -> bool {
        a.as_f64().is_some_and(|a| (a - b).abs() < 1e-12)
    }

    // simple.nl: min x0  s.t.  x0^2 + x1^2 = 1,  x0 + x1 >= 0.

    #[test]
    fn eval_reports_values_gradients_and_the_jacobian() {
        call_load(SIMPLE_NL, "", "");
        let v = call_json(pounce_eval, &serde_json::json!({"x": [0.6, 0.8]}));
        assert!(close(&v["f"], 0.6), "{v}");
        assert!(
            close(&v["grad_f"][0], 1.0) && close(&v["grad_f"][1], 0.0),
            "{v}"
        );
        assert!(close(&v["g"][0], 1.0) && close(&v["g"][1], 1.4), "{v}");
        let jac = &v["jac"];
        let mut dense = [[0.0; 2]; 2];
        for k in 0..jac["vals"].as_array().unwrap().len() {
            let (r, c) = (
                jac["irow"][k].as_u64().unwrap(),
                jac["jcol"][k].as_u64().unwrap(),
            );
            dense[r as usize][c as usize] += jac["vals"][k].as_f64().unwrap();
        }
        assert_eq!(dense, [[1.2, 1.6], [1.0, 1.0]]);
    }

    #[test]
    fn eval_defaults_to_the_starting_point_and_checks_the_length() {
        call_load(SIMPLE_NL, "", "");
        let v = call_json(pounce_eval, &serde_json::json!({}));
        assert!(close(&v["f"], 0.5), "{v}");
        let bad = call_json(pounce_eval, &serde_json::json!({"x": [1.0]}));
        assert!(
            bad["error"].as_str().unwrap().contains("2 variables"),
            "{bad}"
        );
    }

    #[test]
    fn eval_slice_sweeps_two_variables_on_a_grid() {
        call_load(SIMPLE_NL, "", "");
        let v = call_json(
            pounce_eval_slice,
            &serde_json::json!({"i": 0, "j": 1, "range_i": [-1.0, 1.0], "range_j": [-2.0, 2.0],
                                "nx": 3, "ny": 5}),
        );
        assert_eq!(v["xi"], serde_json::json!([-1.0, 0.0, 1.0]));
        assert_eq!(v["xj"], serde_json::json!([-2.0, -1.0, 0.0, 1.0, 2.0]));
        let f = v["f"].as_array().unwrap();
        let g0 = v["g"]["0"].as_array().unwrap();
        let g1 = v["g"]["1"].as_array().unwrap();
        assert_eq!(f.len(), 15);
        // Row-major with xj outer: point k is (xi[k % 3], xj[k / 3]).
        for k in 0..15 {
            let (xi, xj) = ([-1.0, 0.0, 1.0][k % 3], -2.0 + (k / 3) as f64);
            assert!(close(&f[k], xi), "f[{k}] = {}", f[k]);
            assert!(close(&g0[k], xi * xi + xj * xj), "g0[{k}] = {}", g0[k]);
            assert!(close(&g1[k], xi + xj), "g1[{k}] = {}", g1[k]);
        }
        let only = call_json(
            pounce_eval_slice,
            &serde_json::json!({"i": 1, "j": 0, "range_i": [0.0, 1.0], "range_j": [0.0, 1.0],
                                "nx": 2, "ny": 2, "rows": [1]}),
        );
        assert!(
            only["g"].get("0").is_none() && only["g"]["1"].is_array(),
            "{only}"
        );
    }

    #[test]
    fn eval_slice_rejects_bad_requests() {
        call_load(SIMPLE_NL, "", "");
        let base = serde_json::json!({"i": 0, "j": 1, "range_i": [0.0, 1.0],
                                      "range_j": [0.0, 1.0], "nx": 3, "ny": 3});
        for (key, value, needle) in [
            ("j", serde_json::json!(0), "different"),
            ("i", serde_json::json!(7), "out of range"),
            ("range_i", serde_json::json!([1.0, 0.0]), "lo < hi"),
            ("nx", serde_json::json!(1), ">= 2"),
            ("nx", serde_json::json!(1000), "exceeds"),
            ("rows", serde_json::json!([2]), "out of range"),
        ] {
            let mut req = base.clone();
            req[key] = value;
            if key == "nx" && needle == "exceeds" {
                req["ny"] = serde_json::json!(1000);
            }
            let v = call_json(pounce_eval_slice, &req);
            let err = v["error"].as_str().unwrap_or_else(|| panic!("{key}: {v}"));
            assert!(err.contains(needle), "{key}: {err}");
        }
    }

    #[test]
    fn the_solve_report_describes_the_last_solve() {
        call_load(SIMPLE_NL, "", "");
        assert!(take_payload(pounce_solve_report()).unwrap() == "null");
        let result = call_solve("");
        let r: serde_json::Value =
            serde_json::from_str(&take_payload(pounce_solve_report()).unwrap()).unwrap();
        assert_eq!(r["schema"], "pounce.solve-report/v1");
        assert_eq!(r["solution"]["status"], result["status"]);
        assert_eq!(r["solution"]["engine"], "nlp");
        assert_eq!(r["statistics"]["final_objective"], result["objective"]);
        // Full detail: one row per iteration, and the iteration count the
        // result reports.
        let rows = r["iterations"].as_array().unwrap();
        assert_eq!(
            rows.len() as u64,
            result["iterations"].as_u64().unwrap() + 1
        );
        assert_eq!(r["problem"]["n_variables"], 2);
    }

    #[test]
    fn options_catalog_covers_the_registry() {
        let v: serde_json::Value =
            serde_json::from_str(&take_payload(pounce_options_catalog()).unwrap()).unwrap();
        let opts = v.as_array().unwrap();
        let app = IpoptApplication::new();
        assert_eq!(
            opts.len(),
            app.registered_options().registered_options_in_order().len()
        );
        let get = |name: &str| opts.iter().find(|o| o["name"] == name).unwrap().clone();
        assert_eq!(get("max_iter")["type"], "integer");
        assert_eq!(get("max_iter")["default"], 3000);
        // tol > 0: a strict lower bound and no upper one.
        let tol = get("tol");
        assert_eq!(
            (tol["lower"].as_f64(), tol["lower_strict"].as_bool()),
            (Some(0.0), Some(true))
        );
        assert!(tol["upper"].is_null());
        assert!(!get("mu_strategy")["valid"].as_array().unwrap().is_empty());
        assert!(
            opts.iter()
                .all(|o| o["short"].is_string() && o["long"].is_string())
        );
    }

    /// One recorded per-iteration call: what the host was passed, x copied.
    type Recorded = Vec<(IterateCall, Vec<f64>)>;

    /// Solve the loaded model with `opts`, recording every per-iteration
    /// call. `stop_at` is the iteration at which the host asks to stop.
    fn solve_recording(opts: &str, stop_at: Option<Index>) -> (serde_json::Value, Recorded) {
        let calls = Rc::new(RefCell::new(Vec::new()));
        let sink = Rc::clone(&calls);
        host::HOST.with(|h| {
            *h.borrow_mut() = Some(Box::new(move |c: &IterateCall, x: &[f64]| {
                sink.borrow_mut().push((*c, x.to_vec()));
                stop_at == Some(c.iter)
            }));
        });
        let r = call_solve(opts);
        host::HOST.with(|h| *h.borrow_mut() = None);
        let calls = calls.borrow().clone();
        (r, calls)
    }

    /// The solve result without its wall time, which no two solves share.
    fn without_wall_time(mut r: serde_json::Value) -> serde_json::Value {
        r.as_object_mut().unwrap().remove("wall_time_secs");
        r
    }

    #[test]
    fn the_host_is_called_at_every_iteration_with_the_sol_point_last() {
        call_load(SIMPLE_NL, "", "");
        let (r, calls) = solve_recording("print_level 0\nwasm_iterate_callback yes\n", None);
        assert_eq!(r["success"], true, "{r}");
        let iters: Vec<Index> = calls.iter().map(|(c, _)| c.iter).collect();
        let n = r["iterations"].as_i64().unwrap() as Index;
        assert_eq!(
            iters,
            (0..=n).collect::<Vec<_>>(),
            "one call per iteration from 0"
        );
        assert!(calls.iter().all(|(c, x)| !c.restoration && x.len() == 2));
        let (last, x) = calls.last().unwrap();
        let sol_x = LAST_SOLVE.with(|s| s.borrow().as_ref().unwrap().x.clone());
        assert_eq!(x, &sol_x, "the last call's x is the .sol primal block");
        let objective = r["objective"].as_f64().unwrap();
        assert!(
            (last.objective - objective).abs() < 1e-12,
            "{last:?} against {objective}"
        );
    }

    #[test]
    fn with_the_option_off_the_host_is_never_called_and_the_result_is_unchanged() {
        call_load(SIMPLE_NL, "", "");
        let (plain, calls) = solve_recording("print_level 0\n", None);
        assert!(calls.is_empty());
        let (off, calls) = solve_recording("print_level 0\nwasm_iterate_callback no\n", None);
        assert!(calls.is_empty());
        assert_eq!(without_wall_time(off), without_wall_time(plain.clone()));
        let (on, _) = solve_recording("print_level 0\nwasm_iterate_callback yes\n", None);
        assert_eq!(
            without_wall_time(on),
            without_wall_time(plain),
            "turning the call on does not change the solve"
        );
    }

    #[test]
    fn every_k_calls_at_the_multiples_of_k() {
        call_load(SIMPLE_NL, "", "");
        let (r, calls) = solve_recording(
            "print_level 0\nwasm_iterate_callback yes\nwasm_iterate_callback_every 3\n",
            None,
        );
        let n = r["iterations"].as_i64().unwrap() as Index;
        let iters: Vec<Index> = calls.iter().map(|(c, _)| c.iter).collect();
        assert_eq!(iters, (0..=n).step_by(3).collect::<Vec<_>>());
    }

    #[test]
    fn the_host_can_stop_the_solve() {
        call_load(SIMPLE_NL, "", "");
        let (r, calls) = solve_recording("print_level 0\nwasm_iterate_callback yes\n", Some(2));
        assert_eq!(r["status"], "UserRequestedStop", "{r}");
        assert_eq!(calls.last().map(|(c, _)| c.iter), Some(2));
        assert_eq!(r["iterations"], 2);
    }

    /// `simple.nl` plus `x2 = x1`, a linear equality presolve's linear-eq
    /// reduction eliminates a column with. The host still gets x in the
    /// model's three variables, and its last x is the `.sol` point.
    const SIMPLE_WITH_ELIMINABLE_NL: &str = "g3 1 1 0
 3 3 1 0 2
 1 0 0 0 0 0
 0 0
 2 0 0
 0 0 0 1
 0 0 0 0 0
 6 1
 0 0
 0 0 0 0 0
C0
o0
o5
v0
n2
o5
v1
n2
C1
n0
C2
n0
O0 0
n0
x3
0 0.5
1 0.5
2 0.5
r
4 1.0
2 0.0
4 0.0
b
0 -10 10
0 -10 10
0 -10 10
k2
2
5
J0 2
0 0
1 0
J1 2
0 1
1 1
J2 2
1 -1
2 1
G0 1
0 1
";

    #[test]
    fn under_presolve_elimination_x_is_the_models_and_ends_at_the_sol_point() {
        call_load(SIMPLE_WITH_ELIMINABLE_NL, "", "");
        let (r, calls) = solve_recording(
            "print_level 0\npresolve yes\npresolve_linear_eq_reduction yes\n\
             wasm_iterate_callback yes\n",
            None,
        );
        assert_eq!(r["success"], true, "{r}");
        // The branch under test: a column really was eliminated.
        assert!(
            r["presolve"]["eliminated_columns"].as_u64().unwrap_or(0) > 0,
            "no column eliminated, so this test reaches nothing: {r}"
        );
        assert!(!calls.is_empty());
        assert!(calls.iter().all(|(c, x)| c.restoration || x.len() == 3));
        let (last, x) = calls.last().unwrap();
        let sol_x = LAST_SOLVE.with(|s| s.borrow().as_ref().unwrap().x.clone());
        assert_eq!(x, &sol_x, "the last call's x is the .sol primal block");
        assert!((x[2] - x[1]).abs() < 1e-8, "{x:?}");
        let objective = r["objective"].as_f64().unwrap();
        assert!(
            (last.objective - objective).abs() < 1e-12,
            "{last:?} against {objective}"
        );
    }

    #[test]
    fn a_maximize_model_reports_its_own_objective() {
        // `max -x0` over the same rows is the same problem, solved as
        // `min x0`, so its objective is the negative of the plain one.
        let max_nl = SIMPLE_NL
            .replacen("O0 0", "O0 1", 1)
            .replacen("G0 1\n0 1", "G0 1\n0 -1", 1);
        call_load(&max_nl, "", "");
        let (r, calls) = solve_recording("print_level 0\nwasm_iterate_callback yes\n", None);
        assert_eq!(r["success"], true, "{r}");
        let objective = r["objective"].as_f64().unwrap();
        let last = calls.last().unwrap().0;
        assert!(
            (last.objective - objective).abs() < 1e-12,
            "{last:?} against {objective}"
        );
        assert!(
            objective > 0.0,
            "max -x0 at x0 = -1/sqrt(2) is positive: {objective}"
        );
    }
}
