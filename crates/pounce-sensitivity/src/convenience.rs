//! High-level "solve, then run sensitivity" entry point for callers
//! that don't want to write the [`set_on_converged`] callback +
//! [`PdSensBacksolver`] + [`IndexSchurData`] plumbing by hand.
//!
//! ## Parametric continuation with the SQP corrector
//!
//! For parametric NLP sweeps the Phase 5c playbook is:
//!
//! 1. Solve the base problem `min f(x; p₀)` with the IPM. Capture
//!    the converged primal `x*`, constraint multipliers `λ_g`, and
//!    bound multipliers `z_l`, `z_u` via the user TNLP's
//!    `finalize_solution`.
//! 2. Run `SensSolve::with_deltas(Δp)` to get the linear predictor
//!    `Δx ≈ ∂x*/∂p · Δp`.
//! 3. Update the parameter inside the TNLP and construct the
//!    SQP warm-start iterate:
//!    ```ignore
//!    use pounce_algorithm::sqp::{classify_working_set, SqpIterates};
//!    let lambda_x: Vec<f64> = z_l.iter().zip(z_u.iter())
//!        .map(|(l, u)| l - u).collect();
//!    let ws = classify_working_set(
//!        &lambda_x, &lambda_g, 0, // user `g` order: equalities found by bounds
//!        &x_predicted, &x_l, &x_u,
//!        &g_at_predicted, &g_l, &g_u,
//!        1e-8, 1e-6,
//!    );
//!    app.set_sqp_warm_start(SqpIterates {
//!        x: x_predicted,
//!        lambda_g,
//!        lambda_x,
//!        working: Some(ws),
//!    });
//!    app.options_mut().set_string_value("algorithm", "active-set-sqp", true, false)?;
//!    let status = app.optimize_tnlp(tnlp);  // SQP corrector
//!    ```
//! 4. The SQP corrector polishes the predictor to first-order KKT
//!    at the new parameter, typically in 0–3 outer iterations
//!    with the warm-started working set.
//!
//! [`set_on_converged`]: pounce_algorithm::IpoptApplication::set_on_converged
//! [`PdSensBacksolver`]: crate::PdSensBacksolver
//! [`IndexSchurData`]: crate::IndexSchurData
//!
//! Usage shape mirrors a builder:
//!
//! ```ignore
//! use pounce_sensitivity::{SensSolve, SensResult};
//!
//! let result: SensResult = SensSolve::new(vec![2, 3])
//!     .with_deltas(vec![0.1, 0.0])
//!     .with_reduced_hessian()
//!     .run(&mut app, tnlp)?;
//! ```
//!
//! Equivalent to ~50 lines of `on_converged` boilerplate (see
//! `pounce-sensitivity/tests/parametric_cpp.rs` for the long form).
//!
//! The pin layout assumed: the user has declared a set of equality
//! constraints in their TNLP of the form `g_i(x) - p_i = 0` and is
//! passing the 0-based indices `i` into `g(x)` as
//! `pin_constraint_indices`. Perturbing `p_i → p_i + Δp_i` produces a
//! first-order estimate of `Δx` that this module returns.

use crate::PdSensBacksolver;
use crate::backsolver::SensBacksolver;
use crate::barrier::BarrierIterate;
use crate::schur_data::IndexSchurData;
use crate::sens_app::{SensApplication, SensOptions};
use crate::vec_util::dense_to_vec;
use pounce_algorithm::IpoptApplication;
use pounce_common::types::{Index, Number};
use pounce_nlp::TNLP;
use pounce_nlp::return_codes::ApplicationReturnStatus;
use std::cell::RefCell;
use std::rc::Rc;

/// Builder collecting what the post-solve sensitivity step should
/// compute. Construct with [`Self::new`], chain `with_*`, then call
/// [`Self::run`].
pub struct SensSolve {
    pin_constraint_indices: Vec<Index>,
    deltas: Option<Vec<Number>>,
    compute_reduced_hessian: bool,
    rh_eigendecomp: bool,
    obj_scal: Number,
    boundcheck_eps: Option<Number>,
}

/// Output of [`SensSolve::run`]. The `status` field is the same value
/// that [`IpoptApplication::optimize_tnlp`] would have returned on its
/// own; sensitivity outputs are populated only when the solve
/// converged (`SolveSucceeded` or `SolvedToAcceptableLevel`).
///
/// **Sensitivity-stage failures are reported through [`Self::error`],
/// not `status`.** The underlying solve can converge (so `status` is
/// `SolveSucceeded`) yet the post-solve sensitivity step still fail —
/// e.g. a pinned index that isn't an equality, a backsolver/Schur
/// setup error, or `parametric_step` / reduced-Hessian failing. In
/// that case the requested outputs (`dx`, `reduced_hessian`, …) are
/// `None` *and* `error` is `Some(_)`. Callers must check `error` to
/// distinguish "sensitivity failed" from "sensitivity not requested"
/// (both leave the outputs `None`).
#[derive(Debug, Clone)]
pub struct SensResult {
    /// Pounce return status of the underlying solve.
    pub status: ApplicationReturnStatus,
    /// `Some(message)` when the post-solve sensitivity stage failed
    /// (despite a possibly-converged `status`). `None` when the
    /// sensitivity stage ran cleanly or was not requested. See the
    /// type-level note: this is the only signal that separates a
    /// sensitivity failure from a not-requested computation.
    pub error: Option<String>,
    /// Final primal iterate `x*`. Length `n`, in the model's variable
    /// order (a variable fixed by equal bounds at its fixed value). None when the solve
    /// failed before convergence. In the user's own units: a
    /// `user-scaling` change of variables is undone here, so this is
    /// `x`, never the algorithm's `x̃ = d ⊙ x` (gh#486).
    pub x: Option<Vec<Number>>,
    /// Final objective `f(x*)`. None when the solve failed.
    pub obj_val: Option<Number>,
    /// Δx for the requested perturbation. Length `n`, in the model's
    /// variable order; a variable fixed by equal bounds reads 0. (It was
    /// the solver's kept variables only, so with a fixed variable present
    /// every later entry sat on its neighbour's slot.) Only present
    /// when [`SensSolve::with_deltas`] was called and the solve
    /// converged.
    pub dx: Option<Vec<Number>>,
    /// Full KKT-space step (primals + slacks + duals stacked in the
    /// pounce compound-vector layout). Lower-level than `dx`; useful
    /// for cross-checking against upstream sIPOPT outputs. All blocks
    /// — including the bound-multiplier z/v rows — are in natural
    /// (unscaled) units (pounce#128); note upstream sIPOPT reports the
    /// scaled-space step when NLP scaling is active.
    pub dx_full: Option<Vec<Number>>,
    /// Reduced Hessian, length `n_params²`, column-major, in
    /// **natural (unscaled) units** — any NLP scaling baked into the
    /// converged KKT factor is undone, so `−inv` of this matrix is
    /// directly the parameter covariance of an estimation problem
    /// regardless of `nlp_scaling_method` (pounce#128). Only present
    /// when [`SensSolve::with_reduced_hessian`] was called and the
    /// solve converged.
    ///
    /// **Sign convention: this is `−H_R`, not `H_R`** (gh#937). Over
    /// pin rows `B K⁻¹ Bᵀ` is the multiplier sensitivity
    /// `∂λ/∂p = −∂²f*/∂p²`, which is why the covariance recipe above
    /// negates and why a well-posed minimum reports an all-negative
    /// spectrum in [`Self::reduced_hessian_eigenvalues`]. Negate to
    /// read curvature. Full account on
    /// [`crate::Solver::compute_reduced_hessian`].
    pub reduced_hessian: Option<Vec<Number>>,
    /// The reduced Hessian as the solver's internal scaled space sees
    /// it — `H̃_ij = (df / (dc_i·dc_j)) · H_ij` with `df =`
    /// [`Self::obj_scaling_factor`] and `dc =` [`Self::pin_g_scaling`].
    /// This is the value pounce returned before #128; kept for callers
    /// that calibrated against it. Present iff `reduced_hessian` is.
    ///
    /// Its **sign is not fixed**: it is `reduced_hessian` multiplied
    /// through by `df / (dc_i·dc_j)`, and `df` is negative under
    /// `obj_scaling_factor = −1` (a declared maximization), which flips
    /// it back to `+H̃_R`. Only the natural-units value is reliably
    /// `−H_R` (gh#937).
    pub reduced_hessian_scaled: Option<Vec<Number>>,
    /// Effective objective scaling factor `df` the IPM applied
    /// (`nlp_scaling_method` / `obj_scaling_factor`; 1.0 ⇔ none).
    /// Present whenever the solve converged.
    pub obj_scaling_factor: Option<Number>,
    /// Per-pin equality-row scaling factors `dc_i` (all 1.0 when no
    /// constraint scaling is active), ordered like
    /// `pin_constraint_indices`. Present whenever the solve converged.
    pub pin_g_scaling: Option<Vec<Number>>,
    /// Inertia-correction perturbations `(δ_x, δ_s, δ_c, δ_d)` baked
    /// into the converged KKT factor. All zero ⇔ the factor is
    /// unregularized and the natural-units sensitivity outputs invert
    /// the exact KKT matrix; nonzero ⇔ they are perturbed (and not
    /// exactly scaling-invariant) — check before trusting
    /// `-inv(reduced_hessian)` as a covariance on ill-conditioned
    /// problems. Present whenever the solve converged.
    pub kkt_perturbations: Option<[Number; 4]>,
    /// Eigenvalues of [`Self::reduced_hessian`] in ascending order,
    /// length `n_params`. Present only when
    /// [`SensSolve::with_reduced_hessian_eigen`] was called and the
    /// solve converged.
    ///
    /// That matrix is `−H_R` (gh#937), so these are **all negative at a
    /// well-posed minimum** and ascending order runs **stiffest mode
    /// first, softest last** — the reverse of what an identifiability
    /// read wants. Negate and reverse, or take the *trailing* entries
    /// as the soft directions.
    pub reduced_hessian_eigenvalues: Option<Vec<Number>>,
    /// Eigenvectors of [`Self::reduced_hessian`], length `n_params²`,
    /// column-major (column `j` is the eigenvector for
    /// `reduced_hessian_eigenvalues[j]`, so the *leading* columns are
    /// the stiff directions — see that field).
    /// Sign-pinned by [`pounce_linalg::symmetric_eigen`]: the
    /// largest-magnitude component of each column is positive, so a
    /// column read as a direction reproduces across builds.
    /// Present only when [`SensSolve::with_reduced_hessian_eigen`] was
    /// called and the solve converged.
    pub reduced_hessian_eigenvectors: Option<Vec<Number>>,
    /// Phase 5c §6 — converged user-space constraint multipliers
    /// `λ_g` (length `n_full_g`), in **natural (unscaled-Lagrangian)
    /// units**: lifted via `finalize_solution_lambda`, which inverts
    /// the c/d split, unwinds the per-row `c_scale`/`d_scale`
    /// constraint scaling, AND divides out `obj_scale_factor` — so
    /// the values match what the user TNLP's `finalize_solution`
    /// receives (and the C ABI / Python info dict's `mult_g`),
    /// independent of `nlp_scaling_method`. Suitable for direct
    /// hand-off to the SQP corrector via
    /// [`pounce_algorithm::sqp::classify_working_set`], and
    /// round-trip-consistent with warm starts:
    /// `initialize_starting_point` multiplies the user's λ back by
    /// `obj_scale_factor` on the way in. `None` when the solve
    /// didn't converge or the underlying NLP didn't expose
    /// `finalize_solution_lambda`.
    pub mult_g: Option<Vec<Number>>,
    /// Converged user-space lower-bound multipliers `z_L`, length
    /// `n_full_x`, divided by `obj_scale_factor` like
    /// [`Self::mult_g`] (via `finalize_solution_z_l`) — the same
    /// natural-units convention as the C ABI / Python info dict's
    /// `mult_x_L`. A `user-scaling` change of variables is undone on
    /// top of that (`z = d ⊙ z̃`, gh#486), since the bound
    /// multipliers are the one dual block the substitution moves.
    pub mult_x_l: Option<Vec<Number>>,
    /// Converged user-space upper-bound multipliers `z_U`, length
    /// `n_full_x`. Same convention (`finalize_solution_z_u` /
    /// `mult_x_U`).
    pub mult_x_u: Option<Vec<Number>>,
    /// Converged constraint values `g(x*)` lifted to user-space
    /// (length `n_full_g`). Used by `classify_working_set` to
    /// classify inequality rows against their `[g_l, g_u]` bounds.
    pub g: Option<Vec<Number>>,
}

impl SensSolve {
    /// New builder. `pin_constraint_indices` are 0-based indices into
    /// the user's `g(x)` identifying the parameter-pin equality
    /// constraints (`g_i(x) = p_i`).
    pub fn new(pin_constraint_indices: Vec<Index>) -> Self {
        Self {
            pin_constraint_indices,
            deltas: None,
            compute_reduced_hessian: false,
            rh_eigendecomp: false,
            obj_scal: 1.0,
            boundcheck_eps: None,
        }
    }

    /// Request a first-order sensitivity step `Δx ≈ ∂x*/∂p · Δp` for
    /// the given perturbations. Length must equal
    /// `pin_constraint_indices.len()`.
    pub fn with_deltas(mut self, deltas: Vec<Number>) -> Self {
        self.deltas = Some(deltas);
        self
    }

    /// Request the reduced Hessian `B K⁻¹ Bᵀ` at the converged
    /// solution, where `B` selects the parameter-pin rows and `K` is
    /// the **natural-units** (unscaled) KKT matrix — any active NLP
    /// scaling is undone by the backsolver (pounce#128). The
    /// solver-space value and the scaling factors are reported
    /// alongside in [`SensResult::reduced_hessian_scaled`] /
    /// [`SensResult::obj_scaling_factor`] /
    /// [`SensResult::pin_g_scaling`].
    ///
    /// Over pin rows that quantity is `−H_R`, not `H_R`; see
    /// [`SensResult::reduced_hessian`] (gh#937).
    pub fn with_reduced_hessian(mut self) -> Self {
        self.compute_reduced_hessian = true;
        self
    }

    /// In addition to the reduced Hessian, also compute its symmetric
    /// eigendecomposition (ascending eigenvalues, column-major
    /// eigenvectors). Implies [`Self::with_reduced_hessian`].
    /// Mirrors upstream `rh_eigendecomp`.
    ///
    /// The decomposed matrix is `−H_R`, so ascending order runs
    /// stiffest-first — see
    /// [`SensResult::reduced_hessian_eigenvalues`] (gh#937).
    pub fn with_reduced_hessian_eigen(mut self) -> Self {
        self.compute_reduced_hessian = true;
        self.rh_eigendecomp = true;
        self
    }

    /// Extra constant multiplier applied to the reduced Hessian.
    /// Default 1.0. **Deprecated in spirit since pounce#128**: the
    /// backsolver now undoes the IPM's NLP scaling itself, so this is
    /// no longer needed to recover natural units — it survives as a
    /// plain user-side multiplier for callers that scaled their
    /// objective *outside* pounce.
    pub fn with_obj_scal(mut self, obj_scal: Number) -> Self {
        self.obj_scal = obj_scal;
        self
    }

    /// Enable bound handling on the perturbed primal `x* + Δx`, the
    /// role of upstream `sens_boundcheck`: any coordinate that would
    /// leave its declared `[x_l, x_u]` by more than `eps` is pinned at
    /// that bound and the step is re-solved, repeating while new
    /// crossings appear — **up to 16 passes**, not a single clamp (see
    /// [`crate::boundcheck`]). It covers **variable bounds only**; for
    /// constraint rows that a step drives out of their bounds use
    /// `parametric_step_bounded`. Only applies when [`Self::with_deltas`]
    /// is also set.
    pub fn with_boundcheck(mut self, eps: Number) -> Self {
        self.boundcheck_eps = Some(eps);
        self
    }

    /// Solve `tnlp` with `app` and run the requested sensitivity
    /// computations. Returns a [`SensResult`] regardless of solve
    /// success; the `status` field reports the convergence outcome.
    ///
    /// **Side effect**: installs an `on_converged` callback on `app`,
    /// overwriting any previously set callback.
    pub fn run(self, app: &mut IpoptApplication, tnlp: Rc<RefCell<dyn TNLP>>) -> SensResult {
        let n_params = self.pin_constraint_indices.len();
        if let Some(d) = &self.deltas {
            assert_eq!(
                d.len(),
                n_params,
                "deltas.len() ({}) must equal pin_constraint_indices.len() ({})",
                d.len(),
                n_params,
            );
        }
        // gh#551 / gh#677: the sIPOPT option *names* reach this builder
        // too, not just the `with_*` methods. An options list is the
        // only channel a caller who configures pounce from an
        // `ipopt.opt` (or the Python `Problem`'s options) has, and
        // until this read site existed `compute_red_hessian=yes` there
        // did nothing at all. Options can only ADD to what the builder
        // asked for — except `run_sens=no`, which is the one spelling
        // of "do not take the step" upstream offers.
        let overrides = crate::options::SensOptionOverrides::from_options_list(app.options());
        let deltas = if overrides.suppresses_sens_step() {
            None
        } else {
            self.deltas.clone()
        };
        let want_dx = deltas.is_some();
        let want_rh = self.compute_reduced_hessian || overrides.wants_reduced_hessian();
        let want_eigen = self.rh_eigendecomp || overrides.wants_eigendecomp();
        let pin_indices = self.pin_constraint_indices.clone();
        let obj_scal = self.obj_scal;
        let boundcheck_eps = self.boundcheck_eps.or_else(|| overrides.boundcheck_eps());
        // The refinement's release test keeps the solve's own margin,
        // whatever `sens_bound_eps` says: that option is a primal
        // margin and a multiplier changing sign is not a primal event.
        let release_eps = crate::options::release_floor_from_options(app.options());

        // Side channel: the callback writes here, the outer caller
        // reads after optimize_tnlp returns. RefCell + Rc because the
        // callback closure outlives the call frame.
        let outbox: Rc<RefCell<CallbackOut>> = Rc::new(RefCell::new(CallbackOut::default()));
        let outbox_cb = Rc::clone(&outbox);
        // `set_on_converged` fires once per converged *attempt*, and when a
        // later attempt loses (the mu fallback, the gh#884 retry, the gh#983
        // scale audit) the reported answer is replayed from an earlier one.
        // `outbox` holds the firing in progress; each earlier firing is filed
        // here under its id, and the solve's reported firing is picked once
        // it returns. Writing every firing into one outbox handed back the
        // DISCARDED attempt's point and step beside the winner's status.
        let filed: Rc<RefCell<Vec<(u64, CallbackOut)>>> = Rc::new(RefCell::new(Vec::new()));
        let current: Rc<std::cell::Cell<Option<u64>>> = Rc::new(std::cell::Cell::new(None));
        let filed_cb = Rc::clone(&filed);
        let current_cb = Rc::clone(&current);

        app.set_on_converged(Box::new(move |data, cq, nlp, pd| {
            let id = data.borrow().on_converged_id;
            if let Some(prev) = current_cb.replace(id) {
                let done = std::mem::take(&mut *outbox_cb.borrow_mut());
                filed_cb.borrow_mut().push((prev, done));
            }
            let curr = match data.borrow().curr.clone() {
                Some(c) => c,
                None => {
                    outbox_cb.borrow_mut().error = Some("no current iterate at convergence".into());
                    return;
                }
            };

            // Always capture x and obj_val so the caller gets them
            // even when only the reduced Hessian was requested. `x` is
            // unscaled below, once the backsolver has read the change
            // of variables off the NLP (gh#486). Lifted to the model's
            // own order, so a variable the solve removed as fixed is
            // present at its fixed value: the iterate is var-x, and
            // reported as is it would be shorter than `n` with every
            // entry after a fixed variable on its neighbour's slot.
            let x_full = nlp.borrow().finalize_solution_x(&*curr.x);
            outbox_cb.borrow_mut().x = Some(x_full);
            outbox_cb.borrow_mut().obj_val = Some(cq.borrow_mut().curr_f());

            // Phase 5c §6 — also capture user-space multipliers +
            // constraint values so callers can wire the parametric
            // corrector via `classify_working_set` without a
            // separate IPM solve. The `finalize_solution_*` family
            // returns empty when the underlying NLP doesn't implement
            // lifting (defaults on `IpoptNlp` trait); we treat that as
            // "no user-space hand-off available".
            //
            // `finalize_solution_*` (NOT `pack_*_for_user`) is
            // deliberate: both invert the c/d split and unwind the
            // per-row `c_scale`/`d_scale`, but only the finalize
            // family also divides out `obj_scale_factor`, so the
            // multipliers land in the user's natural
            // (unscaled-Lagrangian) units even when gradient-based
            // NLP scaling fired — the same convention as the user
            // TNLP's `finalize_solution` / the Python info dict.
            // (`pack_*_for_user` feeds the scaled `eval_h` path;
            // using it here left the duals obj-scaled: pounce#11 F1.)
            //
            // `curr_c`/`curr_d` cache results into the NLP via
            // `eval_*` if not already computed; pull them BEFORE
            // we hold an immutable borrow on `nlp` so the cache
            // path has access to its own mut borrow.
            let g_curr = cq.borrow_mut().curr_c();
            let d_curr = cq.borrow_mut().curr_d();
            {
                let nlp_borrow = nlp.borrow();
                let lambda = nlp_borrow.finalize_solution_lambda(&*curr.y_c, &*curr.y_d);
                if !lambda.is_empty() {
                    outbox_cb.borrow_mut().mult_g = Some(lambda);
                }
                let z_l = nlp_borrow.finalize_solution_z_l(&*curr.z_l);
                if !z_l.is_empty() {
                    outbox_cb.borrow_mut().mult_x_l = Some(z_l);
                }
                let z_u = nlp_borrow.finalize_solution_z_u(&*curr.z_u);
                if !z_u.is_empty() {
                    outbox_cb.borrow_mut().mult_x_u = Some(z_u);
                }
                let g_user = nlp_borrow.pack_g_for_user(&*g_curr, &*d_curr);
                if !g_user.is_empty() {
                    outbox_cb.borrow_mut().g = Some(g_user);
                }
            }

            let n_x = curr.x.dim() as usize;

            let backsolver = match PdSensBacksolver::new(data, cq, nlp, Rc::clone(&pd)) {
                Ok(b) => b,
                Err(e) => {
                    outbox_cb.borrow_mut().error =
                        Some(format!("PdSensBacksolver::new failed: {e}"));
                    return;
                }
            };
            let n_full = backsolver.dim();

            // Every capture above reads the algorithm's own iterate or
            // an `IpoptNlp`-level report, and both sit BELOW the
            // `ScalingTnlp` that applied a `user-scaling` change of
            // variables — so under one they hold `x̃ = d ⊙ x` and the
            // matching `z̃ = z ⊘ d`, not the model's own units
            // (gh#486 stage 3). `finalize_solution_z_*` already
            // divided out `df`; what is left is the substitution.
            // `mult_g` and `g` need nothing: rows and their
            // multipliers are untouched by a change of variables.
            let d_var = backsolver.variable_scaling().map(|d| d.to_vec());
            let d_full = backsolver.variable_scaling_full().map(|d| d.to_vec());
            if let Some(d) = &d_full {
                if let Some(x) = outbox_cb.borrow_mut().x.as_mut() {
                    for (xi, &di) in x.iter_mut().zip(d.iter()) {
                        *xi /= di;
                    }
                }
            }
            if let Some(d) = &d_full {
                let mut out = outbox_cb.borrow_mut();
                let CallbackOut {
                    mult_x_l, mult_x_u, ..
                } = &mut *out;
                for z in [mult_x_l.as_mut(), mult_x_u.as_mut()].into_iter().flatten() {
                    for (zi, &di) in z.iter_mut().zip(d.iter()) {
                        *zi *= di;
                    }
                }
            }

            // Pin constraint indices are user-facing 0-based indices
            // into g(x); the matching y_c slot is found through the
            // NLP's c/d-split row map (pounce#128: a direct
            // `n_x + n_s + i` is wrong once inequalities precede the
            // pins in g).
            let (param_rows, pin_scales) = match backsolver.pin_rows_and_c_scales(&pin_indices) {
                Ok(rs) => rs,
                Err(e) => {
                    outbox_cb.borrow_mut().error = Some(e);
                    return;
                }
            };
            let df = backsolver.obj_scaling_factor();
            outbox_cb.borrow_mut().obj_scaling_factor = Some(df);
            outbox_cb.borrow_mut().pin_g_scaling = Some(pin_scales.clone());
            let perturbations = backsolver.kkt_perturbations();
            outbox_cb.borrow_mut().kkt_perturbations = Some(perturbations);
            // `sens_max_pdpert`: the step and the reduced Hessian both
            // invert the converged factor, so a factor the inertia
            // correction had to perturb answers for a nearby problem,
            // not this one. Only checked when something was actually
            // requested — an unset cap, or a caller who asked for
            // neither output, must see no error.
            if (want_dx || want_rh)
                && let Some(msg) = overrides.pdpert_refusal(&perturbations)
            {
                outbox_cb.borrow_mut().error = Some(msg);
                return;
            }
            let signs = vec![1; n_params];

            let a_data = match IndexSchurData::from_parts(param_rows, signs) {
                Ok(a) => a,
                Err(e) => {
                    outbox_cb.borrow_mut().error =
                        Some(format!("IndexSchurData::from_parts failed: {e:?}"));
                    return;
                }
            };

            let opts = SensOptions {
                run_sens: want_dx,
                compute_red_hessian: want_rh,
                rh_eigendecomp: want_eigen,
                obj_scal,
                ..SensOptions::default()
            };
            // the refinement re-solves against the same factor, so it
            // needs its own handle before the application takes one
            let backsolver_for_refine = backsolver.clone();
            let mut sens_app = SensApplication::new(a_data, backsolver, opts);

            if let Some(d) = &deltas {
                let mut dx_full = vec![0.0; n_full];
                let mut rhs_plain = vec![0.0; n_full];
                if !sens_app.parametric_rhs(d, &mut rhs_plain) {
                    outbox_cb.borrow_mut().error =
                        Some("SensApplication::parametric_rhs failed".into());
                    return;
                }
                if !sens_app.parametric_step(d, &mut dx_full) {
                    outbox_cb.borrow_mut().error =
                        Some("SensApplication::parametric_step failed".into());
                    return;
                }
                // Carry the step from the barrier problem's solution
                // toward the original problem's, the paper's equation
                // 11. `Solver::parametric_step` applies the same term,
                // and the two are asserted equal.
                {
                    let dims = backsolver_for_refine.block_dims();
                    let start = dims[0] + dims[1] + dims[2] + dims[3];
                    let end = start + dims[4] + dims[5] + dims[6] + dims[7];
                    let mut rhs = vec![0.0; n_full];
                    for (row, r) in rhs.iter_mut().enumerate().take(end).skip(start) {
                        *r = backsolver_for_refine.natural_mu(row);
                    }
                    // the same term on the right-hand side a release
                    // re-solves against, since the step carries it as a
                    // correction to the solution instead
                    for (r, m) in rhs_plain.iter_mut().zip(&rhs) {
                        *r += m * crate::solver::BARRIER_SIGN;
                    }
                    let mut bc = vec![0.0; n_full];
                    if !backsolver_for_refine.solve(&rhs, &mut bc) {
                        outbox_cb.borrow_mut().error =
                            Some("barrier correction backsolve failed".into());
                        return;
                    }
                    for (v, c) in dx_full.iter_mut().zip(bc.iter()) {
                        *v -= *c;
                    }
                }
                if let Some(eps) = boundcheck_eps {
                    // Hold every crossing coordinate AT its bound by
                    // pinning and re-solving, which is what upstream's
                    // `sens_boundcheck` does. The iterate and the NLP's
                    // bounds are in the solve's own coordinates while
                    // the step came back from the natural-units
                    // back-solve, so the bounds are brought into the
                    // step's units rather than the step into theirs
                    // (gh#486 stage 3).
                    let x_curr = dense_to_vec(&*curr.x);
                    let (mut lo, mut hi) = {
                        let nl = nlp.borrow();
                        crate::boundcheck::expand_bounds(
                            n_x,
                            &nl.px_l(),
                            &nl.px_u(),
                            nl.x_l(),
                            nl.x_u(),
                        )
                    };
                    let mut x_nat = x_curr.clone();
                    if let Some(d) = &d_var {
                        for i in 0..n_x {
                            let di = d[i];
                            if di == 0.0 || di == 1.0 {
                                continue;
                            }
                            x_nat[i] /= di;
                            let (a, b) = (lo[i] / di, hi[i] / di);
                            lo[i] = a.min(b);
                            hi[i] = a.max(b);
                        }
                    }
                    // The bound multipliers at the base point, so a
                    // bound the step drives negative can be released.
                    // Without these the refinement can only pin, and
                    // this surface would answer differently from
                    // `estimate(mode="fix_relax")` on the same model.
                    let mults = {
                        let dims = backsolver_for_refine.block_dims();
                        let z_l_off = dims[0] + dims[1] + dims[2] + dims[3];
                        let z_u_off = z_l_off + dims[4];
                        let mut out = Vec::new();
                        for (off, v) in [(z_l_off, &curr.z_l), (z_u_off, &curr.z_u)] {
                            for (k, &base) in dense_to_vec(&**v).iter().enumerate() {
                                out.push(crate::boundcheck::BoundMultiplier { row: off + k, base });
                            }
                        }
                        out
                    };
                    // Only a bound the solve holds can be released, and by
                    // a share of the multiplier it had, as
                    // `ConvergedSolve` reads both (gh#1450).
                    let refined = crate::boundcheck::held_multipliers(
                        &backsolver_for_refine,
                        &mults,
                        &x_nat[..n_x],
                        &lo,
                        &hi,
                    )
                    .ok_or_else(|| "sens_boundcheck: KKT backsolve failed".to_string())
                    .and_then(|held| {
                        crate::boundcheck::refine_step_with(
                            &backsolver_for_refine,
                            &dx_full,
                            &x_nat[..n_x],
                            &lo,
                            &hi,
                            &held,
                            &rhs_plain,
                            eps,
                            crate::boundcheck::ReleaseMargin::OfBase(release_eps),
                            16,
                        )
                    });
                    match refined {
                        Ok((refined, _rows, _stop)) => dx_full = refined,
                        Err(e) => {
                            outbox_cb.borrow_mut().error = Some(e);
                            return;
                        }
                    }
                }
                // `dx_full[..n_x]` is var-x: scatter it into the model's
                // order, a removed fixed variable reading 0. Read as is
                // it was shorter than `n`, every entry after a fixed
                // variable on its neighbour's slot (the defect the C and
                // Python session steps had).
                let dx_primal = {
                    let nl = nlp.borrow();
                    let mut out = vec![0.0; nl.n_full_x() as usize];
                    for (i, &v) in dx_full[..n_x].iter().enumerate() {
                        out[nl.var_x_to_full_x(i as Index) as usize] = v;
                    }
                    out
                };
                outbox_cb.borrow_mut().dx = Some(dx_primal);
                outbox_cb.borrow_mut().dx_full = Some(dx_full);
            }

            if want_rh {
                let mut hr = vec![0.0; n_params * n_params];
                if want_eigen {
                    let mut w = vec![0.0; n_params];
                    let mut v = vec![0.0; n_params * n_params];
                    if !sens_app.compute_reduced_hessian_eigen(&mut hr, &mut w, &mut v) {
                        outbox_cb.borrow_mut().error =
                            Some("SensApplication::compute_reduced_hessian_eigen failed".into());
                        return;
                    }
                    outbox_cb.borrow_mut().reduced_hessian_eigenvalues = Some(w);
                    outbox_cb.borrow_mut().reduced_hessian_eigenvectors = Some(v);
                } else if !sens_app.compute_reduced_hessian(&mut hr) {
                    outbox_cb.borrow_mut().error =
                        Some("SensApplication::compute_reduced_hessian failed".into());
                    return;
                }
                // Solver-space (pre-#128) value, reconstructed from
                // the natural-units H rather than re-solved.
                let mut hr_scaled = hr.clone();
                crate::reduced_hessian::scale_to_solver_space(&mut hr_scaled, df, &pin_scales);
                outbox_cb.borrow_mut().reduced_hessian = Some(hr);
                outbox_cb.borrow_mut().reduced_hessian_scaled = Some(hr_scaled);
            }
        }));

        let tnlp_bounds = Rc::clone(&tnlp);
        let status = crate::optimize_tnlp_for_sensitivity(app, tnlp);
        if let Some(last) = current.take() {
            let done = std::mem::take(&mut *outbox.borrow_mut());
            filed.borrow_mut().push((last, done));
        }
        let reported = app.reported_on_converged_id();
        let out = filed
            .borrow_mut()
            .drain(..)
            .find(|(id, _)| Some(*id) == reported)
            .map(|(_, o)| o)
            .unwrap_or_default();
        // A fixed variable `relax_bounds` kept in the solve carries the
        // linear solve's near-zero value; the model says it cannot move.
        let dx = out.dx.clone().map(|mut dx| {
            crate::solver::zero_fixed_columns(&mut dx, &tnlp_bounds);
            dx
        });
        SensResult {
            status,
            error: out.error.clone(),
            x: out.x.clone(),
            obj_val: out.obj_val,
            dx,
            dx_full: out.dx_full.clone(),
            reduced_hessian: out.reduced_hessian.clone(),
            reduced_hessian_scaled: out.reduced_hessian_scaled.clone(),
            obj_scaling_factor: out.obj_scaling_factor,
            pin_g_scaling: out.pin_g_scaling.clone(),
            kkt_perturbations: out.kkt_perturbations,
            reduced_hessian_eigenvalues: out.reduced_hessian_eigenvalues.clone(),
            reduced_hessian_eigenvectors: out.reduced_hessian_eigenvectors.clone(),
            mult_g: out.mult_g.clone(),
            mult_x_l: out.mult_x_l.clone(),
            mult_x_u: out.mult_x_u.clone(),
            g: out.g.clone(),
        }
    }
}

#[derive(Default)]
struct CallbackOut {
    x: Option<Vec<Number>>,
    obj_val: Option<Number>,
    dx: Option<Vec<Number>>,
    dx_full: Option<Vec<Number>>,
    reduced_hessian: Option<Vec<Number>>,
    reduced_hessian_scaled: Option<Vec<Number>>,
    obj_scaling_factor: Option<Number>,
    pin_g_scaling: Option<Vec<Number>>,
    kkt_perturbations: Option<[Number; 4]>,
    reduced_hessian_eigenvalues: Option<Vec<Number>>,
    reduced_hessian_eigenvectors: Option<Vec<Number>>,
    mult_g: Option<Vec<Number>>,
    mult_x_l: Option<Vec<Number>>,
    mult_x_u: Option<Vec<Number>>,
    g: Option<Vec<Number>>,
    error: Option<String>,
}
