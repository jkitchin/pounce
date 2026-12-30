//! User-facing `TNLP` trait — port of `Interfaces/IpTNLP.{hpp,cpp}`.
//!
//! The Rust shape replaces upstream's two-call `(iRow,jCol,values)`
//! convention with [`SparsityRequest`], a request enum carrying the
//! caller-supplied buffers. This is more typesafe (no NULL pointers,
//! buffer length is type-checked) and matches the eight-method API
//! upstream documents.
//!
//! The `IpoptData` / `IpoptCalculatedQuantities` / `IteratesVector`
//! parameters of `intermediate_callback` and `finalize_solution` are
//! introduced as opaque [`IpoptData`] / [`IpoptCq`] types; their full
//! field set lands in Phase 5.
//!
//! Trait objects: `dyn TNLP` is supported. Concrete callers store the
//! TNLP behind an `Rc<RefCell<dyn TNLP>>` (so eval methods can mutate
//! internal caches) — `pounce_algorithm::IpoptApplication` handles
//! wrapping.

use crate::alg_types::SolverReturn;
use crate::return_codes::AlgorithmMode;
use pounce_common::types::{Index, Number};
use std::collections::BTreeMap;

/// Linearity tags. Mirrors `TNLP::LinearityType` upstream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Linearity {
    Linear,
    NonLinear,
}

/// Index style for triplet I/O. Mirrors `TNLP::IndexStyleEnum`.
/// `Fortran` (1-based) is what MUMPS / HSL want directly; `C`
/// (0-based) is more natural for Rust user code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexStyle {
    C = 0,
    Fortran = 1,
}

/// Problem dimensions returned by [`TNLP::get_nlp_info`].
#[derive(Debug, Clone, Copy)]
pub struct NlpInfo {
    pub n: Index,
    pub m: Index,
    pub nnz_jac_g: Index,
    pub nnz_h_lag: Index,
    pub index_style: IndexStyle,
}

/// Variable / constraint metadata buckets, mirroring upstream's
/// `(StringMetaDataMapType, IntegerMetaDataMapType, NumericMetaDataMapType)`.
#[derive(Debug, Default, Clone)]
pub struct MetaData {
    pub strings: BTreeMap<String, Vec<String>>,
    pub integers: BTreeMap<String, Vec<Index>>,
    pub numerics: BTreeMap<String, Vec<Number>>,
}

/// Conventional [`MetaData::strings`] key for per-index human-readable
/// names (one entry per variable, or per constraint, in original
/// problem order). Mirrors upstream Ipopt's `"idx_names"` metadata
/// key. Carrying names this far lets the debugger report a near-singular
/// Jacobian row as the `mass_balance` equation instead of "row 3" —
/// the model-vs-index gap Lee et al. (2024,
/// <https://doi.org/10.69997/sct.147875>) flag as a key roadblock for
/// debugging equation-oriented models.
pub const IDX_NAMES: &str = "idx_names";

/// Bound-data target buffers passed into [`TNLP::get_bounds_info`].
#[derive(Debug)]
pub struct BoundsInfo<'a> {
    pub x_l: &'a mut [Number],
    pub x_u: &'a mut [Number],
    pub g_l: &'a mut [Number],
    pub g_u: &'a mut [Number],
}

/// Starting-point target buffers passed into [`TNLP::get_starting_point`].
/// Each `init_*` flag matches upstream — mostly false unless warm-starting.
#[derive(Debug)]
pub struct StartingPoint<'a> {
    pub init_x: bool,
    pub x: &'a mut [Number],
    pub init_z: bool,
    pub z_l: &'a mut [Number],
    pub z_u: &'a mut [Number],
    pub init_lambda: bool,
    pub lambda: &'a mut [Number],
}

/// Scaling-factor target buffers passed into [`TNLP::get_scaling_parameters`].
#[derive(Debug)]
pub struct ScalingRequest<'a> {
    pub obj_scaling: &'a mut Number,
    pub use_x_scaling: &'a mut bool,
    pub x_scaling: &'a mut [Number],
    pub use_g_scaling: &'a mut bool,
    pub g_scaling: &'a mut [Number],
    /// Whether the user gave constraint row `i` a factor. The caller fills
    /// it with `true`, so a TNLP that leaves it alone says every row in
    /// `g_scaling` was given, which is what every implementation meant
    /// before the slice existed. A TNLP that knows a row has no factor
    /// (an `.nl` row with no `scaling_factor` suffix entry) sets it to
    /// `false` and still writes a factor into `g_scaling`.
    ///
    /// Only `nlp_scaling_untagged_constr=gradient-based` reads it: those
    /// rows get the gradient-based row factor instead of the one written.
    /// It is read only when the TNLP returns `true` and sets
    /// `use_g_scaling`. Returning `false`, or leaving `use_g_scaling`
    /// unset, says no row has a factor. So a wrapper that adds rows of its
    /// own and wants them left alone returns `true`, sets `use_g_scaling`,
    /// and marks its rows `true` with factor 1, whatever its inner model
    /// answered. A pounce addition with no upstream counterpart.
    pub g_scaling_given: &'a mut [bool],
}

/// Mode discriminator for the structure / values calls of
/// [`TNLP::eval_jac_g`] and [`TNLP::eval_h`]. Replaces upstream's
/// `iRow != NULL` heuristic.
#[derive(Debug)]
pub enum SparsityRequest<'a> {
    /// First call: fill `irow` and `jcol` with the structure (the
    /// numbering style is whatever was returned in
    /// [`NlpInfo::index_style`]). The values array is absent.
    Structure {
        irow: &'a mut [Index],
        jcol: &'a mut [Index],
    },
    /// Subsequent calls: fill `values` with the entries of the matrix
    /// at the current `x` (and, for the Hessian, `lambda`,
    /// `obj_factor`).
    Values { values: &'a mut [Number] },
}

/// Solution as passed to [`TNLP::finalize_solution`].
#[derive(Debug)]
pub struct Solution<'a> {
    pub status: SolverReturn,
    pub x: &'a [Number],
    pub z_l: &'a [Number],
    pub z_u: &'a [Number],
    pub g: &'a [Number],
    pub lambda: &'a [Number],
    pub obj_value: Number,
}

/// Per-iteration callback payload for [`TNLP::intermediate_callback`].
#[derive(Debug, Clone, Copy)]
pub struct IterStats {
    pub mode: AlgorithmMode,
    pub iter: Index,
    pub obj_value: Number,
    pub inf_pr: Number,
    pub inf_du: Number,
    pub mu: Number,
    pub d_norm: Number,
    pub regularization_size: Number,
    pub alpha_du: Number,
    pub alpha_pr: Number,
    pub ls_trials: Index,
}

/// Forward-declared placeholder for `IpoptData`. Phase 5 fills this
/// in with the full mutable iterate-state structure; for Phase 3 it
/// is opaque.
#[derive(Debug, Default)]
pub struct IpoptData {
    _private: (),
}

/// Forward-declared placeholder for `IpoptCalculatedQuantities`.
/// Phase 5 fills this in.
#[derive(Debug, Default)]
pub struct IpoptCq {
    _private: (),
}

/// User-facing NLP interface — port of `class TNLP`. Object-safe.
///
/// Defaults provided for every method that upstream documents as
/// "default returns false / does nothing", so simple problems only
/// override the eight pure-virtual methods.
pub trait TNLP {
    /// **Required.** Problem dimensions and triplet index style.
    fn get_nlp_info(&mut self) -> Option<NlpInfo>;

    /// **Required.** Variable / constraint bounds.
    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool;

    /// **Required.** Initial primal (and optionally dual) point.
    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool;

    /// **Required.** Objective value at `x`.
    fn eval_f(&mut self, x: &[Number], new_x: bool) -> Option<Number>;

    /// **Required.** Objective gradient at `x` into `grad_f`.
    fn eval_grad_f(&mut self, x: &[Number], new_x: bool, grad_f: &mut [Number]) -> bool;

    /// **Required.** Constraint values `g(x)`.
    fn eval_g(&mut self, x: &[Number], new_x: bool, g: &mut [Number]) -> bool;

    /// **Required.** Jacobian of `g`. Sparsity vs. values selected by
    /// `mode`. `x` and `new_x` are unused on the structure call.
    fn eval_jac_g(&mut self, x: Option<&[Number]>, new_x: bool, mode: SparsityRequest<'_>) -> bool;

    /// **Required for exact Hessian, optional for L-BFGS.** Hessian
    /// of the Lagrangian. Default returns false (signals to %Ipopt
    /// that quasi-Newton must be used).
    fn eval_h(
        &mut self,
        _x: Option<&[Number]>,
        _new_x: bool,
        _obj_factor: Number,
        _lambda: Option<&[Number]>,
        _new_lambda: bool,
        _mode: SparsityRequest<'_>,
    ) -> bool {
        false
    }

    /// **Required.** Receives the final iterate after solve.
    fn finalize_solution(&mut self, sol: Solution<'_>, ip_data: &IpoptData, ip_cq: &IpoptCq);

    // ---- Optional methods (defaults match upstream's "do nothing") ----

    /// Provide variable/constraint metadata (e.g. `idx_names`).
    /// Default: no metadata.
    fn get_var_con_metadata(&mut self, _var: &mut MetaData, _con: &mut MetaData) -> bool {
        false
    }

    /// User-supplied scaling, used only when
    /// `nlp_scaling_method=user-scaling`. Default: declines.
    fn get_scaling_parameters(&mut self, _req: ScalingRequest<'_>) -> bool {
        false
    }

    /// Variable linearity tags (used by Bonmin, not by Ipopt).
    fn get_variables_linearity(&mut self, _types: &mut [Linearity]) -> bool {
        false
    }

    /// Per-variable linearity with respect to the **objective only** (a
    /// pounce extension; upstream has no objective-scoped query).
    /// `NonLinear` iff the objective's nonlinear part depends on the
    /// variable; a variable that enters the objective only linearly (or
    /// not at all) is `Linear` even when it is nonlinear in a
    /// constraint. Consumed by presolve's Phase-0 objective-coupling
    /// guard, which must not mistake constraint-only nonlinearity for
    /// objective coupling. Default: declines (slice untouched).
    fn get_objective_variables_linearity(&mut self, _types: &mut [Linearity]) -> bool {
        false
    }

    /// Constraint linearity tags. Used by adaptive-mu's
    /// `nlp_scaling_method=equilibration-based`.
    fn get_constraints_linearity(&mut self, _types: &mut [Linearity]) -> bool {
        false
    }

    /// Number of variables that appear nonlinearly. Returning -1
    /// means "treat all as nonlinear" (the Ipopt default).
    fn get_number_of_nonlinear_variables(&mut self) -> Index {
        -1
    }

    /// List of nonlinear variable indices, in the index style
    /// returned from [`Self::get_nlp_info`].
    fn get_list_of_nonlinear_variables(&mut self, _pos_nonlin_vars: &mut [Index]) -> bool {
        false
    }

    /// What this model can *prove* about the constancy of its own
    /// derivatives (gh #588, phase Q6).
    ///
    /// This is the auto-detection behind the four upstream hints
    /// `grad_f_constant` / `hessian_constant` / `jac_c_constant` /
    /// `jac_d_constant`. Where a model knows its own algebra — an `.nl`
    /// body the degree-≤2 recognizer reads exactly — it can establish
    /// the hint without being told, *and* it can establish that the hint
    /// is false, which is the case upstream honours anyway and pounce
    /// refuses.
    ///
    /// The default declines: everything
    /// [`DerivativeProof::Unknown`](crate::constant_derivatives::DerivativeProof::Unknown),
    /// no rows. That is the truthful answer for a TNLP that offers
    /// callbacks and no algebra — the C interface, the Python bridge,
    /// both GAMS links — and it is what makes a user's hint on such a
    /// model still count: `Unknown` means "not established", never
    /// "varies", and an asserted hint over `Unknown` is honoured on
    /// trust. See [`crate::constant_derivatives`] for the full table.
    ///
    /// A transparent decorator should forward the inner answer only if
    /// its transformation preserves both directions. Diagonal variable
    /// scaling does ([`crate::scaling_tnlp::ScalingTnlp`] forwards);
    /// presolve does not — it changes what the rows *are* — so a
    /// presolve wrapper must keep the declining default.
    fn derivative_proofs(&mut self) -> crate::constant_derivatives::DerivativeProofs {
        crate::constant_derivatives::DerivativeProofs::default()
    }

    /// Does POUNCE derive [`Self::eval_h`] itself from the model's algebra,
    /// rather than call something the user wrote?
    ///
    /// A caller who sets `hessian_approximation=limited-memory` on a model
    /// with callbacks has said not to call `eval_h` (gh#698): the callback may
    /// be expensive, wrong, or a stub. A model that answers `true` here has no
    /// such callback, and a limited-memory solve may read its Hessian for the
    /// two things a quasi-Newton matrix cannot show: that a converged point is
    /// a saddle, and that a block of the objective is below `tol` (gh#1405).
    ///
    /// The default is `false`. A decorator whose `eval_h` is built from the
    /// inner one should forward this.
    fn hessian_from_algebra(&self) -> bool {
        false
    }

    /// Does [`Self::intermediate_callback`] do anything with its payload?
    ///
    /// The algorithm assembles an [`IterStats`] for every fire, and on a
    /// solve whose callback is the no-op default that is pure overhead:
    /// `inf_du` assembles ∇L afresh (two `Jᵀy` products plus norms), 4.6% of
    /// a 53-iteration AC-OPF solve (gh#965). Returning `false` lets the
    /// algorithm skip the fire, the stats build, and the gh#870 trace-floor
    /// sink, which only ever feeds this callback back.
    ///
    /// The default is `true`, because Rust cannot tell whether an
    /// implementor overrode `intermediate_callback`: a `false` default would
    /// silently stop calling every user callback that exists. Return `false`
    /// only from a TNLP whose callback is the no-op, or provably ignores its
    /// argument. A decorator that forwards `intermediate_callback` must
    /// forward this too, or it keeps paying for a callback nobody reads.
    fn wants_intermediate_callback(&self) -> bool {
        true
    }

    /// A model whose functions are coupled to the barrier parameter: called
    /// by the interior-point loop after every `μ` update with the new `μ`.
    /// Return `true` when the model's functions changed as a result; the
    /// loop then discards every evaluation cached at the current point and
    /// resets the line search (the filter's entries were measured against
    /// the old functions). The bounds must not change.
    ///
    /// The complementarity driver's coupled continuation uses it: the
    /// Scholtes rows `G·H <= τ` tighten with `μ` inside one solve, rather
    /// than one solve per `τ` (`MpccTnlp`, `Lowering::Coupled`). The default
    /// is "nothing moved". A decorator must forward it, or the coupling
    /// silently stops at that layer.
    fn update_with_barrier(&mut self, _mu: Number) -> bool {
        false
    }

    /// Per-iteration intermediate callback. Returning false requests
    /// early termination with `User_Requested_Stop`.
    fn intermediate_callback(
        &mut self,
        _stats: IterStats,
        _ip_data: &IpoptData,
        _ip_cq: &IpoptCq,
    ) -> bool {
        true
    }

    /// Will [`Self::intermediate_callback`] read the live iterate
    /// ([`crate::live_iterate::with_current_user_iterate`], the C API's
    /// `GetIpoptCurrentIterate` / `GetIpoptCurrentViolations`)?
    ///
    /// The interior-point arm materialises that iterate before each fire
    /// only when this says yes, because doing so is not free: the bound
    /// multipliers of fixed variables are recovered from `∇f + Jᵀλ`
    /// (one gradient and one Jacobian evaluation), and a presolve layer
    /// re-evaluates the model to restore its removed rows. Upstream pays
    /// that on demand inside `get_curr_iterate`; pounce cannot, since the
    /// callback holds the TNLP those evaluations need.
    ///
    /// Default `false`, so a callback that only reads its [`IterStats`]
    /// (every Python solve fires one) costs nothing extra. The C
    /// interface answers `true` whenever a callback is registered. A
    /// decorator that forwards `intermediate_callback` must forward this
    /// too. The active-set SQP arm installs its iterate unconditionally.
    fn wants_current_iterate(&self) -> bool {
        false
    }

    /// Final metadata pass — called just before
    /// [`Self::finalize_solution`]. Default does nothing.
    fn finalize_metadata(&mut self, _var: &MetaData, _con: &MetaData) {}

    /// Whether this TNLP is already an explicit generic-presolve wrapper.
    ///
    /// This lets the application preserve the public `wrap_with_presolve`
    /// workflow when `presolve=yes` is also present in its options. Ordinary
    /// TNLPs and unrelated decorators return `false`.
    ///
    /// A transparent decorator around another TNLP should override this and
    /// forward `inner.borrow().is_presolve_wrapper()`. Otherwise the public
    /// solve entry point cannot see a presolve wrapper below the decorator and
    /// may add a second one.
    fn is_presolve_wrapper(&self) -> bool {
        false
    }

    /// The per-variable scaling factors this decorator applies, if it
    /// is a scaling wrapper (gh#486). Consumers that read the
    /// algorithm's iterate rather than the `finalize_solution` payload
    /// see scaled coordinates and need these to undo the substitution.
    /// A transparent decorator should forward the inner answer.
    fn scaling_factors(&self) -> Option<Vec<pounce_common::types::Number>> {
        None
    }

    /// A *proof* that this problem has no feasible point, if presolve found
    /// one. `None` (the default) means "not proved" — which is not the same as
    /// "feasible".
    ///
    /// This is the channel presolve previously lacked. Bound propagation and
    /// FBBT can both establish emptiness of the feasible region **exactly**,
    /// but with nowhere to report it they discarded the result and let the IPM
    /// re-derive a strictly weaker numerical verdict — a stationary point of
    /// the constraint violation, which for a nonconvex problem proves nothing
    /// globally. Surfacing the proof lets the solver distinguish *"proved
    /// infeasible"* from *"converged to a locally infeasible point"*.
    ///
    /// A transparent decorator around another TNLP should override this and
    /// forward `inner.borrow().presolve_infeasibility_proof()`, for the same
    /// reason [`Self::is_presolve_wrapper`] must be forwarded.
    fn presolve_infeasibility_proof(&self) -> Option<InfeasibilityProof> {
        None
    }

    /// Whether presolve found the equality rows rank-deficient under
    /// `presolve_licq_action=auto_l1`, which asks for the l1 penalty in that
    /// case. A transparent decorator should forward the inner answer.
    fn presolve_requests_l1_penalty(&self) -> bool {
        false
    }
}

/// How presolve established that the feasible region is empty.
///
/// Both variants are *proofs*, not heuristics — see the per-variant notes for
/// why each is sound in floating point. Anything less than a proof must not be
/// reported here; the numerical "converged to a locally infeasible point"
/// verdict has its own path.
///
/// `#[non_exhaustive]` (since gh#1277 added a third kind): a match outside
/// this crate needs a wildcard arm. To print a proof, use [`Self::summary`] or
/// [`Self::explanation`] rather than matching, so a new kind reads correctly
/// everywhere without touching every frontend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum InfeasibilityProof {
    /// Linear bound propagation drove some variable's bounds past each other
    /// (`x_l[j] > x_u[j]`). Over a box, propagating a linear row is exact, and
    /// the crossing must exceed a `1e-12` margin before it counts — so the
    /// test errs toward *not* declaring infeasibility.
    BoundPropagation,
    /// FBBT interval arithmetic emptied the feasible range of constraint
    /// `witness`. Sound because every interval operation is **outward
    /// rounded** (one ULP out on each side), so the computed interval always
    /// contains the true range: an empty computed interval means the true
    /// range is empty too.
    IntervalArithmetic {
        /// Index of the constraint whose range was proved empty.
        witness: usize,
    },
    /// Two linear constraints, `first` and `second`, are parallel (one is a
    /// multiple of the other, up to a residual bounded over the box) and
    /// their ranges, brought to one scale, do not intersect (gh#1277). Bound
    /// propagation cannot see this, because each row alone is satisfiable.
    /// The gap must exceed what the solver accepts by violating each row up
    /// to `max(constr_viol_tol, acceptable_constr_viol_tol)`, so a model
    /// POUNCE could call solved on any exit is never reported here.
    ParallelRows {
        /// Index of the first constraint of the contradictory pair.
        first: usize,
        /// Index of the second constraint of the contradictory pair.
        second: usize,
    },
}

impl InfeasibilityProof {
    /// How the proof was found, as a noun phrase: the form the `.sol` message
    /// carries after "detected by presolve: " (e.g. `bound propagation`,
    /// `parallel linear constraints 0 and 1`).
    pub fn summary(&self) -> String {
        match *self {
            Self::BoundPropagation => "bound propagation".to_string(),
            Self::IntervalArithmetic { witness } => {
                format!("interval arithmetic, constraint {witness}")
            }
            Self::ParallelRows { first, second } => {
                format!("parallel linear constraints {first} and {second}")
            }
        }
    }

    /// What the proof established, as a clause: the form the `EXIT:` line and
    /// the second-opinion ladder's narration carry.
    pub fn explanation(&self) -> String {
        match *self {
            Self::BoundPropagation => "bound propagation crossed a variable's bounds".to_string(),
            Self::IntervalArithmetic { witness } => {
                format!("interval arithmetic emptied constraint {witness}'s range")
            }
            Self::ParallelRows { first, second } => {
                format!("linear constraints {first} and {second} are parallel and contradict")
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tiny `min x[0]^2 + x[1]^2  s.t. x[0] + x[1] = 1` problem.
    /// Used as a smoke test that the trait is object-safe and the
    /// defaults compile.
    struct Mini;
    impl TNLP for Mini {
        fn get_nlp_info(&mut self) -> Option<NlpInfo> {
            Some(NlpInfo {
                n: 2,
                m: 1,
                nnz_jac_g: 2,
                nnz_h_lag: 2,
                index_style: IndexStyle::C,
            })
        }
        fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
            b.x_l.iter_mut().for_each(|v| *v = -1e19);
            b.x_u.iter_mut().for_each(|v| *v = 1e19);
            b.g_l[0] = 1.0;
            b.g_u[0] = 1.0;
            true
        }
        fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
            assert!(sp.init_x);
            sp.x[0] = 0.5;
            sp.x[1] = 0.5;
            true
        }
        fn eval_f(&mut self, x: &[Number], _new_x: bool) -> Option<Number> {
            Some(x[0] * x[0] + x[1] * x[1])
        }
        fn eval_grad_f(&mut self, x: &[Number], _new_x: bool, grad_f: &mut [Number]) -> bool {
            grad_f[0] = 2.0 * x[0];
            grad_f[1] = 2.0 * x[1];
            true
        }
        fn eval_g(&mut self, x: &[Number], _new_x: bool, g: &mut [Number]) -> bool {
            g[0] = x[0] + x[1];
            true
        }
        fn eval_jac_g(
            &mut self,
            _x: Option<&[Number]>,
            _new_x: bool,
            mode: SparsityRequest<'_>,
        ) -> bool {
            match mode {
                SparsityRequest::Structure { irow, jcol } => {
                    irow.copy_from_slice(&[0, 0]);
                    jcol.copy_from_slice(&[0, 1]);
                }
                SparsityRequest::Values { values } => {
                    values.copy_from_slice(&[1.0, 1.0]);
                }
            }
            true
        }
        fn finalize_solution(&mut self, _sol: Solution<'_>, _d: &IpoptData, _q: &IpoptCq) {}
    }

    #[test]
    fn tnlp_is_object_safe() {
        // The trait must be usable behind `dyn`; this also exercises
        // every default-impl method to make sure they compile.
        let mut t: Box<dyn TNLP> = Box::new(Mini);
        let info = t.get_nlp_info().expect("get_nlp_info");
        assert_eq!(info.n, 2);
        assert_eq!(info.m, 1);
        assert_eq!(info.index_style, IndexStyle::C);

        let mut x_l = [0.0; 2];
        let mut x_u = [0.0; 2];
        let mut g_l = [0.0; 1];
        let mut g_u = [0.0; 1];
        assert!(t.get_bounds_info(BoundsInfo {
            x_l: &mut x_l,
            x_u: &mut x_u,
            g_l: &mut g_l,
            g_u: &mut g_u
        }));
        assert_eq!(g_l[0], 1.0);

        let mut grad = [0.0; 2];
        assert!(t.eval_grad_f(&[3.0, 4.0], true, &mut grad));
        assert_eq!(grad, [6.0, 8.0]);

        // exact-Hessian default returns false
        let mut tmp_v = [0.0; 0];
        assert!(!t.eval_h(
            None,
            false,
            1.0,
            None,
            false,
            SparsityRequest::Values { values: &mut tmp_v }
        ));

        // Quasi-Newton info default
        assert_eq!(t.get_number_of_nonlinear_variables(), -1);
    }

    #[test]
    fn sparsity_request_round_trip() {
        let mut t = Mini;
        let mut irow = [0; 2];
        let mut jcol = [0; 2];
        assert!(t.eval_jac_g(
            None,
            false,
            SparsityRequest::Structure {
                irow: &mut irow,
                jcol: &mut jcol
            }
        ));
        assert_eq!(irow, [0, 0]);
        assert_eq!(jcol, [0, 1]);

        let mut vals = [0.0; 2];
        assert!(t.eval_jac_g(
            Some(&[1.0, 2.0]),
            true,
            SparsityRequest::Values { values: &mut vals }
        ));
        assert_eq!(vals, [1.0, 1.0]);
    }
}
