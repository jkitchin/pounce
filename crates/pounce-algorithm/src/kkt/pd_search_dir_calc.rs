//! PD search-direction calculator — port of
//! `Algorithm/IpPDSearchDirCalc.{hpp,cpp}`.
//!
//! Builds the right-hand side from the current iterate's KKT
//! residuals (gradient of Lagrangian, constraint values, relaxed
//! complementarities), optionally adds a Mehrotra corrector, then
//! calls `PdFullSpaceSolver::solve` to produce the search direction
//! `delta`.
//!
//! Two RHS modes:
//! * standard: z-blocks are the relaxed complementarities
//!   `s_L · z_L − μ`, …
//! * Mehrotra: z-blocks include the second-order term
//!   `(P_L^T Δx_aff) · Δz_aff_L + (s_L · z_L − μ)`.

use crate::ipopt_cq::IpoptCqHandle;
use crate::ipopt_data::IpoptDataHandle;
use crate::ipopt_nlp::IpoptNlp;
use crate::iterates_vector::{IteratesVector, IteratesVectorMut};
use crate::kkt::pd_full_space_solver::PdFullSpaceSolver;
use crate::kkt::search_dir_calc::SearchDirCalculator;
use pounce_common::types::Number;
use pounce_linalg::dense_vector::DenseVector;
use std::cell::{RefCell, RefMut};
use std::rc::Rc;

pub struct PdSearchDirCalc {
    /// Owned via `Rc<RefCell<…>>` so external callers (e.g. the
    /// post-converged sensitivity callback) can retain a cloned handle
    /// past the IPM call. During the IPM loop refcount is 1 and every
    /// internal call goes through `borrow_mut`; the runtime borrow
    /// check costs are negligible relative to the linear solve.
    pd_solver: Rc<RefCell<PdFullSpaceSolver>>,
    /// Skip the residual check on the search direction. Mirrors
    /// `fast_step_computation` (default false).
    pub fast_step_computation: bool,
    /// Mehrotra-style predictor-corrector step. Mirrors
    /// `mehrotra_algorithm` (default false in v1.0; flipped on by
    /// the adaptive-mu wiring in Phase 10).
    pub mehrotra_algorithm: bool,
    /// `gondzio_mcc` (gh#1324), off by default: targeted Gondzio
    /// multiple-centrality correction of a fraction-to-the-boundary
    /// truncated step. See [`Self::apply_gondzio_mcc`]. The builder sets
    /// it only under `mu_strategy = monotone` and never in restoration.
    pub gondzio_mcc: bool,
    /// `max_mcc` (gh#1324): most corrections per iteration.
    pub max_mcc: i32,
    /// `gondzio_mcc_feasibility_gate` (gh#1332): whether the corrector is
    /// held off while the iterate is far from feasible (see
    /// [`mcc::MAX_THETA_OVER_MU`]). On by default; `no` runs the
    /// published, ungated method.
    pub gondzio_mcc_feasibility_gate: bool,
}

/// Constants of the targeted centrality corrector (Gondzio 1996; Colombo &
/// Gondzio 2008), fixed as gh#1324 proposes rather than exposed as options.
pub(crate) mod mcc {
    use pounce_common::types::Number;
    /// Correct only a step whose primal fraction-to-the-boundary cap is
    /// below this.
    pub const TRIGGER_ALPHA: Number = 0.75;
    /// Step-length increment the corrector aims for (`δ_α`).
    pub const DELTA_ALPHA: Number = 0.25;
    /// Central-path box `[β_min μ, β_max μ]`.
    pub const BETA_MIN: Number = 0.1;
    pub const BETA_MAX: Number = 10.0;
    /// A correction must lengthen the primal step by this fraction of
    /// `δ_α`.
    pub const MIN_PRIMAL_GAIN: Number = 0.25;
    /// ...and may shorten the dual step by at most `max(0.05, α_D/2)`.
    pub const MAX_DUAL_LOSS_ABS: Number = 0.05;
    pub const MAX_DUAL_LOSS_REL: Number = 0.5;
    /// Correct only while the constraint violation is at most this
    /// multiple of μ (a pounce addition to the published method; see
    /// `apply_gondzio_mcc`).
    ///
    /// This mixes units: the violation is a 1-norm in the constraints' own
    /// units and μ a complementarity scale, so the gate sits at a
    /// different place on a model whose rows are rescaled. It is a
    /// measured heuristic for an opt-in option (it removed the three
    /// fixture-corpus failures listed at the gate), not a scale-invariant
    /// test. Pinned by `pounce-cli/tests/issue_1324_gondzio_mcc_gate.rs`.
    pub const MAX_THETA_OVER_MU: Number = 100.0;
    /// Stop correcting once the primal step reaches this.
    pub const STOP_ALPHA: Number = 0.95;
}

/// The complementarity shift `t` of one bound block (gh#1324 step 3).
///
/// At the probe step lengths `(ap, ad)` each pair's trial product
/// `v = (s + ap Δs)(z + ad Δz)` is compared with the box
/// `[β_min μ, β_max μ]`; only an out-of-box pair receives a nonzero target,
/// clipped to `±β_max μ`, and a pair whose trial slack and multiplier are
/// both non-positive is pushed up by the full `β_max μ`. Writes `t` into
/// `out` and returns how many entries are nonzero.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gondzio_shift(
    slack: &[Number],
    dslack: &[Number],
    z: &[Number],
    dz: &[Number],
    ap: Number,
    ad: Number,
    mu: Number,
    out: &mut [Number],
) -> usize {
    let lo = mcc::BETA_MIN * mu;
    let hi = mcc::BETA_MAX * mu;
    let t_max = hi;
    let mut nnz = 0;
    for i in 0..out.len() {
        let st = slack[i] + ap * dslack[i];
        let zt = z[i] + ad * dz[i];
        let v = st * zt;
        let t = if st <= 0.0 && zt <= 0.0 {
            t_max
        } else if v < lo {
            (lo - v).min(t_max)
        } else if v > hi {
            (hi - v).max(-t_max)
        } else {
            0.0
        };
        let t = if t.is_finite() { t } else { 0.0 };
        if t != 0.0 {
            nnz += 1;
        }
        out[i] = t;
    }
    nnz
}

/// Whether a corrected step replaces the current one (gh#1324 step 5):
/// barrier descent is kept when the step had it, the primal step grows by
/// at least `MIN_PRIMAL_GAIN · δ_α`, and the dual step does not shrink by
/// more than `max(0.05, α_D / 2)`.
pub(crate) fn gondzio_accepts(
    gtd_old: Number,
    gtd_new: Number,
    ap_old: Number,
    ad_old: Number,
    ap_new: Number,
    ad_new: Number,
) -> bool {
    if !(gtd_new.is_finite() && ap_new.is_finite() && ad_new.is_finite()) {
        return false;
    }
    if gtd_old < 0.0 && gtd_new >= 0.0 {
        return false;
    }
    let dual_floor = (ad_old - mcc::MAX_DUAL_LOSS_ABS).max(mcc::MAX_DUAL_LOSS_REL * ad_old);
    ap_new >= ap_old + mcc::MIN_PRIMAL_GAIN * mcc::DELTA_ALPHA && ad_new >= dual_floor
}

fn dense_values(v: &dyn pounce_linalg::Vector) -> Option<Vec<Number>> {
    v.as_any()
        .downcast_ref::<DenseVector>()
        .map(DenseVector::expanded_values)
}

impl PdSearchDirCalc {
    pub fn new(pd_solver: PdFullSpaceSolver) -> Self {
        Self {
            pd_solver: Rc::new(RefCell::new(pd_solver)),
            fast_step_computation: false,
            mehrotra_algorithm: false,
            gondzio_mcc: false,
            max_mcc: 2,
            gondzio_mcc_feasibility_gate: true,
        }
    }

    /// Clone the shared handle to the PD solver. Used by the
    /// post-converged sensitivity callback to retain a factor handle
    /// past the IPM call.
    pub fn pd_solver_rc(&self) -> Rc<RefCell<PdFullSpaceSolver>> {
        Rc::clone(&self.pd_solver)
    }

    /// Borrow the PD solver mutably. Caller is responsible for not
    /// holding two mutable borrows at once (single-thread, single-
    /// borrow access pattern — matches every existing call site).
    pub fn pd_solver_mut(&self) -> RefMut<'_, PdFullSpaceSolver> {
        self.pd_solver.borrow_mut()
    }

    /// Compute the search direction and write it back into
    /// `data.delta`. Returns `false` if the underlying linear solve
    /// fails. Mirrors `PDSearchDirCalculator::ComputeSearchDirection`.
    pub fn compute_search_direction(
        &mut self,
        data: &IpoptDataHandle,
        cq: &IpoptCqHandle,
        nlp: &Rc<RefCell<dyn IpoptNlp>>,
    ) -> bool {
        // `delta` is the previous iteration's step here: nothing clears it when
        // a trial point is accepted, and no μ oracle stores a step of its own in
        // it. The refinement below takes it from that start to the current
        // system's solution. Without refinement there is only the direct solve,
        // so `fast_step_computation` always does that one. (Upstream skips the
        // solve where `HaveDeltas()`, which `AcceptTrialPoint` resets.)
        let improve_solution = data.borrow().delta.is_some() && !self.fast_step_computation;

        let curr = {
            let d = data.borrow();
            d.curr
                .clone()
                .unwrap_or_else(|| panic!("PdSearchDirCalc: IpoptData::curr is unset"))
        };

        // Build RHS.
        let mut rhs = curr.make_new_zeroed();
        {
            let cq_ref = cq.borrow();
            rhs.x.copy(&*cq_ref.curr_grad_lag_with_damping_x());
            rhs.s.copy(&*cq_ref.curr_grad_lag_with_damping_s());
            rhs.y_c.copy(&*cq_ref.curr_c());
            rhs.y_d.copy(&*cq_ref.curr_d_minus_s());
        }

        let nbounds = {
            let n = nlp.borrow();
            n.x_l().dim() + n.x_u().dim() + n.d_l().dim() + n.d_u().dim()
        };

        // The Mehrotra corrector needs the affine (predictor) step, which
        // the adaptive-μ oracle stores in `data.delta_aff`. Several
        // legitimate paths leave it unset at this point even though
        // `mehrotra_algorithm` is on: the affine solve can fail and fall
        // back to the LOQO oracle (which computes no predictor step), the
        // probing iterate-quality guard can return early without one, or we
        // may be on an iteration before any affine step has been taken. In
        // those cases fall back to the plain primal-dual z-blocks rather
        // than panicking — the corrector is a second-order refinement, and
        // the plain direction is a valid (if less aggressive) step. If the
        // KKT system is genuinely unsolvable, `pd_solver.solve` below will
        // report it by returning `false`, which the caller surfaces as a
        // failed solve (`ErrorInStepComputation`) — a status callers can
        // catch, unlike a process-killing panic (gh #231).
        let delta_aff = if nbounds > 0 && self.mehrotra_algorithm {
            data.borrow().delta_aff.clone()
        } else {
            None
        };

        if let Some(delta_aff) = delta_aff {
            self.fill_mehrotra_z_blocks(&delta_aff, cq, nlp, &mut rhs);
        } else {
            if nbounds > 0 && self.mehrotra_algorithm {
                tracing::debug!(target: "pounce::algorithm",
                    "PdSearchDirCalc: Mehrotra corrector requested but no \
                     affine step available; using the plain primal-dual \
                     direction this iteration.");
            }
            let cq_ref = cq.borrow();
            rhs.z_l.copy(&*cq_ref.curr_relaxed_compl_x_l());
            rhs.z_u.copy(&*cq_ref.curr_relaxed_compl_x_u());
            rhs.v_l.copy(&*cq_ref.curr_relaxed_compl_s_l());
            rhs.v_u.copy(&*cq_ref.curr_relaxed_compl_s_u());
        }

        let frozen_rhs = rhs.freeze();

        // Allocate the search direction. If we are improving an
        // existing one, seed it with `−delta` (per upstream).
        let mut delta = frozen_rhs.make_new_zeroed();
        if improve_solution {
            let prev = {
                let d = data.borrow();
                let Some(p) = d.delta.clone() else {
                    unreachable!("PdSearchDirCalc: delta cleared between is_some() and clone()")
                };
                p
            };
            delta.add_one_vector(-1.0, &prev, 0.0);
        }

        let allow_inexact = self.fast_step_computation;
        let ok = self.pd_solver.borrow_mut().solve(
            data,
            cq,
            nlp,
            -1.0,
            0.0,
            &frozen_rhs,
            &mut delta,
            allow_inexact,
            improve_solution,
        );

        if ok {
            let mut delta = delta.freeze();
            if self.gondzio_mcc && self.max_mcc > 0 && nbounds > 0 {
                delta = self.apply_gondzio_mcc(data, cq, nlp, delta);
            }
            data.borrow_mut().set_delta(delta);
        }
        ok
    }

    /// Targeted Gondzio multiple-centrality correction (gh#1324).
    ///
    /// When the constraint violation is at most
    /// [`mcc::MAX_THETA_OVER_MU`]` · μ` and the primal
    /// fraction-to-the-boundary cap of `delta` is below
    /// [`mcc::TRIGGER_ALPHA`], probe step lengths `δ_α` longer, build the
    /// shift [`gondzio_shift`] on the pairs that leave the central-path box
    /// there, and solve `K Δ_c = (0, 0, 0, 0, t)` with the factorization
    /// `delta` was computed with. Because every block but the
    /// complementarity one is zero, `delta + Δ_c` satisfies the same
    /// linearized stationarity and feasibility rows as `delta`. The sum
    /// replaces `delta` only if [`gondzio_accepts`] says so; up to
    /// `max_mcc` rounds, stopping at the first rejection or once the
    /// primal step reaches [`mcc::STOP_ALPHA`]. The result still goes
    /// through the ordinary line search and fraction-to-the-boundary rule.
    fn apply_gondzio_mcc(
        &mut self,
        data: &IpoptDataHandle,
        cq: &IpoptCqHandle,
        nlp: &Rc<RefCell<dyn IpoptNlp>>,
        mut delta: IteratesVector,
    ) -> IteratesVector {
        let (tau, mu) = {
            let d = data.borrow();
            (d.curr_tau, d.curr_mu)
        };
        if !mu.is_finite() || mu <= 0.0 {
            return delta;
        }
        let alphas = |d: &IteratesVector| {
            let c = cq.borrow();
            (
                c.aff_step_alpha_primal_max(d, tau),
                c.aff_step_alpha_dual_max(d, tau),
            )
        };
        let gtd = |d: &IteratesVector| cq.borrow().curr_grad_barr_t_delta(&*d.x, &*d.s);
        let (mut ap, mut ad) = alphas(&delta);
        if ap.is_nan() || ap >= mcc::TRIGGER_ALPHA {
            return delta;
        }
        let mut gtd_cur = gtd(&delta);
        // Only near the barrier problem's feasible set: far from it the
        // step is limited by feasibility, not by complementarity imbalance,
        // and a correction there changes the path without cause. Measured
        // on the fixture corpus without this gate: `cresc4` (exact) went
        // from 69 iterations to the iteration limit, `cute_hs99exp` (L-BFGS)
        // likewise, and `dallass` (L-BFGS) to `ErrorInStepComputation`.
        //
        // `gondzio_mcc_feasibility_gate = no` (gh#1332) drops the gate and
        // runs the published method. The gate compares a 1-norm summed over
        // every constraint row with a multiple of μ, so it tightens per row
        // as the row count grows; on large collocation models it keeps the
        // corrector off for most of the solve. Normalizing it by the row
        // count was measured and rejected as the default: `θ/rows ≤ μ` kept
        // the three fixtures above but cost the gh#1324 Van der Pol model
        // its gain (16 → 15 iterations instead of 16 → 8), and
        // `θ/rows ≤ 100μ` reopened `cresc4` and `dallass`.
        if self.gondzio_mcc_feasibility_gate
            && cq.borrow().curr_constraint_violation() > mcc::MAX_THETA_OVER_MU * mu
        {
            return delta;
        }

        // Current slacks and bound multipliers do not change across rounds.
        let (slacks, mults) = {
            let c = cq.borrow();
            let iv = c.curr_iv();
            let slacks = [
                dense_values(&*c.curr_slack_x_l()),
                dense_values(&*c.curr_slack_x_u()),
                dense_values(&*c.curr_slack_s_l()),
                dense_values(&*c.curr_slack_s_u()),
            ];
            let mults = [
                dense_values(&*iv.z_l),
                dense_values(&*iv.z_u),
                dense_values(&*iv.v_l),
                dense_values(&*iv.v_u),
            ];
            (slacks, mults)
        };
        let (Some(slacks), Some(mults)) = (
            slacks.into_iter().collect::<Option<Vec<_>>>(),
            mults.into_iter().collect::<Option<Vec<_>>>(),
        ) else {
            return delta;
        };

        for round in 0..self.max_mcc {
            let probe_p = (ap + mcc::DELTA_ALPHA).min(1.0);
            let probe_d = (ad + mcc::DELTA_ALPHA).min(1.0);

            // Slack steps P_L^T Δx, −P_U^T Δx, P_L^T Δs, −P_U^T Δs.
            // `make_new_zeroed` allocates without initializing: set every
            // block the shift does not write.
            let mut rhs = delta.make_new_zeroed();
            rhs.x.set(0.0);
            rhs.s.set(0.0);
            rhs.y_c.set(0.0);
            rhs.y_d.set(0.0);
            let dslacks = {
                let n = nlp.borrow();
                let mut out: Vec<Option<Vec<Number>>> = Vec::with_capacity(4);
                let mut proj = |p: &dyn pounce_linalg::Matrix,
                                sign: Number,
                                src: &dyn pounce_linalg::Vector,
                                like: &dyn pounce_linalg::Vector| {
                    let mut v = like.make_new();
                    p.trans_mult_vector(sign, src, 0.0, &mut *v);
                    out.push(dense_values(&*v));
                };
                proj(&*n.px_l(), 1.0, &*delta.x, &*rhs.z_l);
                proj(&*n.px_u(), -1.0, &*delta.x, &*rhs.z_u);
                proj(&*n.pd_l(), 1.0, &*delta.s, &*rhs.v_l);
                proj(&*n.pd_u(), -1.0, &*delta.s, &*rhs.v_u);
                out
            };
            let dmults = [
                dense_values(&*delta.z_l),
                dense_values(&*delta.z_u),
                dense_values(&*delta.v_l),
                dense_values(&*delta.v_u),
            ];
            let mut nnz = 0usize;
            let mut ok_blocks = true;
            {
                let blocks: [&mut Box<dyn pounce_linalg::Vector>; 4] =
                    [&mut rhs.z_l, &mut rhs.z_u, &mut rhs.v_l, &mut rhs.v_u];
                for (k, blk) in blocks.into_iter().enumerate() {
                    let (Some(ds), Some(dz)) = (dslacks[k].as_ref(), dmults[k].as_ref()) else {
                        ok_blocks = false;
                        break;
                    };
                    let mut t = vec![0.0; ds.len()];
                    nnz +=
                        gondzio_shift(&slacks[k], ds, &mults[k], dz, probe_p, probe_d, mu, &mut t);
                    let Some(dv) = blk.as_any_mut().downcast_mut::<DenseVector>() else {
                        ok_blocks = false;
                        break;
                    };
                    dv.set_values(&t);
                }
            }
            if !ok_blocks || nnz == 0 {
                break;
            }

            let frozen_rhs = rhs.freeze();
            let mut corr = frozen_rhs.make_new_zeroed();
            // `alpha = +1`: the complementarity rows of K read
            // `Z Δs + S Δz`, so this solves `Z Δs_c + S Δz_c = t` with the
            // other rows of the system homogeneous.
            let solved = self.pd_solver.borrow_mut().solve(
                data,
                cq,
                nlp,
                1.0,
                0.0,
                &frozen_rhs,
                &mut corr,
                false,
                false,
            );
            if !solved {
                break;
            }
            corr.add_one_vector(1.0, &delta, 1.0);
            let cand = corr.freeze();
            let (ap_new, ad_new) = alphas(&cand);
            let gtd_new = gtd(&cand);
            let accept = gondzio_accepts(gtd_cur, gtd_new, ap, ad, ap_new, ad_new);
            tracing::debug!(target: "pounce::algorithm",
                round, nnz, ap, ad, ap_new, ad_new, gtd_cur, gtd_new, accept,
                "gondzio_mcc correction");
            if !accept {
                break;
            }
            delta = cand;
            ap = ap_new;
            ad = ad_new;
            gtd_cur = gtd_new;
            if ap >= mcc::STOP_ALPHA {
                break;
            }
        }
        delta
    }

    /// Affine (predictor) step — port of upstream's
    /// `IpAdaptiveMuUpdate::ComputeMuMehrotra` predictor solve. Builds
    /// the same RHS as [`Self::compute_search_direction`] except the
    /// z-blocks use the *unrelaxed* complementarity `s · z`
    /// (μ-target = 0) so the resulting step targets the affine-scaling
    /// system. The solution is stored in `data.delta_aff` for
    /// consumption by the Probing / Quality-Function oracles.
    ///
    /// Returns `false` if the linear solve fails.
    pub fn compute_affine_step(
        &mut self,
        data: &IpoptDataHandle,
        cq: &IpoptCqHandle,
        nlp: &Rc<RefCell<dyn IpoptNlp>>,
    ) -> bool {
        let curr = {
            let d = data.borrow();
            d.curr
                .clone()
                .unwrap_or_else(|| panic!("PdSearchDirCalc: IpoptData::curr is unset"))
        };

        let mut rhs = curr.make_new_zeroed();
        {
            let cq_ref = cq.borrow();
            // Upstream `IpQualityFunctionMuOracle.cpp:193-200` uses the
            // *plain* `curr_grad_lag_{x,s}` here, NOT the damped variant.
            // The `μ·κ_d·(P_L − P_U)` damping enters the main-step RHS
            // only — for the affine (predictor) RHS upstream wants the
            // gradient at μ=0.
            rhs.x.copy(&*cq_ref.curr_grad_lag_x());
            rhs.s.copy(&*cq_ref.curr_grad_lag_s());
            rhs.y_c.copy(&*cq_ref.curr_c());
            rhs.y_d.copy(&*cq_ref.curr_d_minus_s());
            // Affine RHS: complementarity blocks use `s·z` (μ=0),
            // not `s·z − μ`.
            rhs.z_l.copy(&*cq_ref.curr_compl_x_l());
            rhs.z_u.copy(&*cq_ref.curr_compl_x_u());
            rhs.v_l.copy(&*cq_ref.curr_compl_s_l());
            rhs.v_u.copy(&*cq_ref.curr_compl_s_u());
        }

        let frozen_rhs = rhs.freeze();
        let mut delta_aff = frozen_rhs.make_new_zeroed();

        // Upstream `IpQualityFunctionMuOracle.cpp:208` and
        // `IpProbingMuOracle.cpp:79` both pass `allow_inexact = true`
        // on the affine (predictor) solve: "we allow a somewhat
        // inexact solution here ... iterative refinement will be done
        // after mu is known". Skipping IR on the predictor saves
        // ~5-10x per-iter linsol work on Mehrotra runs.
        let ok = self.pd_solver.borrow_mut().solve(
            data,
            cq,
            nlp,
            -1.0,
            0.0,
            &frozen_rhs,
            &mut delta_aff,
            true,
            false,
        );

        if ok {
            data.borrow_mut().set_delta_aff(delta_aff.freeze());
        }
        ok
    }

    /// Pure centering step — port of upstream
    /// `IpQualityFunctionMuOracle.cpp::CalculateMu` lines 218-247. RHS
    /// is `(0, 0, 0, 0, μ̄·1, μ̄·1, μ̄·1, μ̄·1)` with μ̄ = `curr_avrg_compl`.
    /// Solution stored on `data.delta_cen` for the quality-function
    /// oracle's σ-bracket search.
    ///
    /// Returns `false` if the linear solve fails.
    pub fn compute_centering_step(
        &mut self,
        data: &IpoptDataHandle,
        cq: &IpoptCqHandle,
        nlp: &Rc<RefCell<dyn IpoptNlp>>,
    ) -> bool {
        let curr = {
            let d = data.borrow();
            d.curr
                .clone()
                .unwrap_or_else(|| panic!("PdSearchDirCalc: IpoptData::curr is unset"))
        };
        let avrg_compl = cq.borrow().curr_avrg_compl();

        let mut rhs = curr.make_new_zeroed();
        // x/s blocks: -avrg_compl · grad_kappa_times_damping_{x,s}, per
        // upstream IpQualityFunctionMuOracle.cpp:229-230. With kappa_d=0
        // (the default) these are zero, but kappa_d=1e-5 (default) makes
        // them nonzero on damped components and the centering direction
        // depends on them.
        {
            let cq_ref = cq.borrow();
            rhs.x
                .add_one_vector(-avrg_compl, &*cq_ref.grad_kappa_times_damping_x(), 0.0);
            rhs.s
                .add_one_vector(-avrg_compl, &*cq_ref.grad_kappa_times_damping_s(), 0.0);
        }
        rhs.y_c.set(0.0);
        rhs.y_d.set(0.0);
        rhs.z_l.set(avrg_compl);
        rhs.z_u.set(avrg_compl);
        rhs.v_l.set(avrg_compl);
        rhs.v_u.set(avrg_compl);

        let frozen_rhs = rhs.freeze();
        let mut delta_cen = frozen_rhs.make_new_zeroed();

        // Match upstream `IpQualityFunctionMuOracle.cpp:243`: IR is
        // deferred until mu is known, so we allow a somewhat inexact
        // centering solve here.
        let ok = self.pd_solver.borrow_mut().solve(
            data,
            cq,
            nlp,
            1.0,
            0.0,
            &frozen_rhs,
            &mut delta_cen,
            true,
            false,
        );

        if ok {
            data.borrow_mut().set_delta_cen(delta_cen.freeze());
        }
        ok
    }

    /// Solve the second-order-correction (SOC) linear system used by
    /// the filter line search to recover full-step acceptability when
    /// the Newton step grows the constraint violation. Mirrors the RHS
    /// assembly + `pd_solver_->Solve(-1.0, 0.0, ...)` block in upstream
    /// `IpFilterLSAcceptor.cpp:577-608`.
    ///
    /// The caller supplies the SOC right-hand sides for the equality and
    /// inequality blocks (`c_soc`, `dms_soc`); this method assembles the
    /// remaining six blocks using the current iterate's KKT residuals
    /// and returns the resulting `delta_soc`. `soc_method = 0` matches
    /// upstream's default (gradient blocks unscaled); `soc_method = 1`
    /// scales the gradient blocks by `alpha_primal_soc` to reuse a
    /// previously-tried correction.
    pub fn compute_soc_step(
        &mut self,
        data: &IpoptDataHandle,
        cq: &IpoptCqHandle,
        nlp: &Rc<RefCell<dyn IpoptNlp>>,
        c_soc: &dyn pounce_linalg::Vector,
        dms_soc: &dyn pounce_linalg::Vector,
        alpha_primal_soc: Number,
        soc_method: i32,
    ) -> Option<IteratesVector> {
        let curr = {
            let d = data.borrow();
            d.curr
                .clone()
                .unwrap_or_else(|| panic!("PdSearchDirCalc::compute_soc_step: curr is unset"))
        };
        let mut rhs = curr.make_new_zeroed();
        {
            let cq_ref = cq.borrow();
            rhs.x.copy(&*cq_ref.curr_grad_lag_with_damping_x());
            rhs.s.copy(&*cq_ref.curr_grad_lag_with_damping_s());
            if soc_method == 1 {
                rhs.x.scal(alpha_primal_soc);
                rhs.s.scal(alpha_primal_soc);
            }
            rhs.y_c.copy(c_soc);
            rhs.y_d.copy(dms_soc);
            rhs.z_l.copy(&*cq_ref.curr_relaxed_compl_x_l());
            rhs.z_u.copy(&*cq_ref.curr_relaxed_compl_x_u());
            rhs.v_l.copy(&*cq_ref.curr_relaxed_compl_s_l());
            rhs.v_u.copy(&*cq_ref.curr_relaxed_compl_s_u());
        }
        let frozen_rhs = rhs.freeze();
        let mut delta_soc = frozen_rhs.make_new_zeroed();
        let ok = self.pd_solver.borrow_mut().solve(
            data,
            cq,
            nlp,
            -1.0,
            0.0,
            &frozen_rhs,
            &mut delta_soc,
            false,
            false,
        );
        if ok { Some(delta_soc.freeze()) } else { None }
    }

    /// Mehrotra z-block:
    ///   tmp_zL =  P_L^T · Δx_aff;  tmp_zL ⊙= Δz_aff_L;  tmp_zL += relaxed_compl_x_L
    /// Symmetric for the U / s blocks.
    fn fill_mehrotra_z_blocks(
        &self,
        delta_aff: &IteratesVector,
        cq: &IpoptCqHandle,
        nlp: &Rc<RefCell<dyn IpoptNlp>>,
        rhs: &mut IteratesVectorMut,
    ) {
        let n = nlp.borrow();
        let cq_ref = cq.borrow();

        // z_L
        n.px_l()
            .trans_mult_vector(1.0, &*delta_aff.x, 0.0, &mut *rhs.z_l);
        rhs.z_l.element_wise_multiply(&*delta_aff.z_l);
        rhs.z_l.axpy(1.0, &*cq_ref.curr_relaxed_compl_x_l());

        // z_U
        n.px_u()
            .trans_mult_vector(-1.0, &*delta_aff.x, 0.0, &mut *rhs.z_u);
        rhs.z_u.element_wise_multiply(&*delta_aff.z_u);
        rhs.z_u.axpy(1.0, &*cq_ref.curr_relaxed_compl_x_u());

        // v_L
        n.pd_l()
            .trans_mult_vector(1.0, &*delta_aff.s, 0.0, &mut *rhs.v_l);
        rhs.v_l.element_wise_multiply(&*delta_aff.v_l);
        rhs.v_l.axpy(1.0, &*cq_ref.curr_relaxed_compl_s_l());

        // v_U
        n.pd_u()
            .trans_mult_vector(-1.0, &*delta_aff.s, 0.0, &mut *rhs.v_u);
        rhs.v_u.element_wise_multiply(&*delta_aff.v_u);
        rhs.v_u.axpy(1.0, &*cq_ref.curr_relaxed_compl_s_u());
    }
}

impl SearchDirCalculator for PdSearchDirCalc {}

// --- per-element helpers retained from the Phase-6 stub for
// downstream callers (CG-penalty path, restoration RHS unit tests).
// Not used by `compute_search_direction` itself.

pub fn mehrotra_corrector_lower(
    delta_aff_x_lo: Number,
    delta_aff_z: Number,
    relaxed_compl: Number,
) -> Number {
    delta_aff_x_lo * delta_aff_z + relaxed_compl
}

pub fn mehrotra_corrector_upper(
    delta_aff_x_up: Number,
    delta_aff_z: Number,
    relaxed_compl: Number,
) -> Number {
    -delta_aff_x_up * delta_aff_z + relaxed_compl
}

pub fn relaxed_complementarity(x: Number, z: Number, mu: Number) -> Number {
    x * z - mu
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relaxed_compl_at_central_path_is_zero() {
        assert_eq!(relaxed_complementarity(2.0, 0.5, 1.0), 0.0);
    }

    #[test]
    fn mehrotra_lower_combines_linearly() {
        assert_eq!(mehrotra_corrector_lower(1.0, 2.0, 0.5), 2.5);
    }

    /// gh#1324: each branch of the shift — in the box, below it, above it,
    /// clipped both ways, and both trial factors non-positive.
    #[test]
    fn gondzio_shift_targets_only_out_of_box_pairs() {
        let mu = 1.0;
        // Trial products at ap = ad = 1: 1, 0.01, 15, 1e-9, 1e3, and
        // (1 - 2)(1 - 2) with both factors negative.
        let slack = [1.0, 0.1, 5.0, 1e-3, 100.0, 1.0];
        let ds = [0.0, 0.0, 0.0, 0.0, 0.0, -2.0];
        let z = [1.0, 0.1, 3.0, 1e-6, 10.0, 1.0];
        let dz = [0.0, 0.0, 0.0, 0.0, 0.0, -2.0];
        let mut t = [9.0; 6];
        let nnz = gondzio_shift(&slack, &ds, &z, &dz, 1.0, 1.0, mu, &mut t);
        assert_eq!(t[0], 0.0, "in the box");
        assert!((t[1] - (0.1 - 0.01)).abs() < 1e-15, "below the box");
        assert!((t[2] - (10.0 - 15.0)).abs() < 1e-12, "above the box");
        assert!((t[3] - (0.1 - 1e-9)).abs() < 1e-15);
        assert_eq!(t[4], -10.0, "clipped to -beta_max mu");
        assert_eq!(t[5], 10.0, "both trial factors non-positive");
        assert_eq!(nnz, 5);
        // Probe step lengths enter the trial product.
        let mut t1 = [0.0; 1];
        gondzio_shift(&[1.0], &[-1.0], &[1.0], &[0.0], 0.95, 0.0, mu, &mut t1);
        assert!((t1[0] - (0.1 - 0.05)).abs() < 1e-15);
        // A non-finite target is dropped.
        let mut t2 = [0.0; 1];
        assert_eq!(
            gondzio_shift(
                &[Number::NAN],
                &[0.0],
                &[1.0],
                &[0.0],
                1.0,
                1.0,
                mu,
                &mut t2
            ),
            0
        );
        assert_eq!(t2[0], 0.0);
    }

    /// gh#1324: every rejection branch of the acceptance test.
    #[test]
    fn gondzio_accepts_each_branch() {
        // Accepted: descent kept, primal +0.1, dual unchanged.
        assert!(gondzio_accepts(-1.0, -0.5, 0.3, 0.8, 0.4, 0.8));
        // Descent lost.
        assert!(!gondzio_accepts(-1.0, 0.0, 0.3, 0.8, 0.4, 0.8));
        // Descent not required when the Newton step had none.
        assert!(gondzio_accepts(0.5, 1.0, 0.3, 0.8, 0.4, 0.8));
        // Primal gain below 0.25 * 0.25.
        assert!(!gondzio_accepts(-1.0, -1.0, 0.3, 0.8, 0.36, 0.8));
        assert!(gondzio_accepts(-1.0, -1.0, 0.3, 0.8, 0.3625, 0.8));
        // Dual loss: floor is max(ad - 0.05, ad / 2).
        assert!(gondzio_accepts(-1.0, -1.0, 0.3, 0.8, 0.4, 0.75));
        assert!(!gondzio_accepts(-1.0, -1.0, 0.3, 0.8, 0.4, 0.74));
        assert!(gondzio_accepts(-1.0, -1.0, 0.3, 0.06, 0.4, 0.03));
        assert!(!gondzio_accepts(-1.0, -1.0, 0.3, 0.06, 0.4, 0.029));
        // Non-finite candidate.
        assert!(!gondzio_accepts(-1.0, Number::NAN, 0.3, 0.8, 0.4, 0.8));
    }

    #[test]
    fn mehrotra_upper_negates_dx() {
        assert_eq!(mehrotra_corrector_upper(1.0, 2.0, 0.5), -1.5);
    }
}
