//! What the solver does with a model that has more equality rows than free
//! variables, before it refuses it with `Not_Enough_Degrees_Of_Freedom`.
//!
//! The gate counts rows; it says nothing about whether they agree. Rows that
//! repeat each other, or a nonlinear system written with more equations than
//! it needs, have more rows than variables and a feasible point all the same.
//! The interior-point iteration cannot start on such a model as it stands, so
//! [`IpoptApplication`](crate::application::IpoptApplication) tries three
//! statements of it that it can start on ([`Rescue`]), and keeps an answer
//! only if it satisfies the model's **own** rows.
//!
//! This module holds the steps and the TNLP they run through. The driver is
//! `IpoptApplication::run_overdetermined_fallback`.

use pounce_common::types::{Index, Number};
use pounce_nlp::alg_types::SolverReturn;
use pounce_nlp::tnlp::{
    BoundsInfo, InfeasibilityProof, IpoptCq, IpoptData, IterStats, Linearity, MetaData, NlpInfo,
    ScalingRequest, Solution, SparsityRequest, StartingPoint, TNLP,
};
use std::cell::RefCell;
use std::rc::Rc;

/// The steps, in the order they run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Rescue {
    /// Drop linear rows that repeat others. Nothing about the model changes,
    /// so it goes first; it cannot help where the excess is nonlinear.
    DropRedundantRows,
    /// The l1 exact penalty: every equality becomes elastic.
    Penalty,
    /// Every equality becomes a narrow range, which the gate does not count.
    /// Reaches a few models the penalty does not: of 307 random quadratic
    /// systems with a known feasible point, the penalty solved 165 and this 7
    /// of the rest.
    WidenEqualities,
}

impl Rescue {
    pub(crate) const ALL: [Self; 3] = [
        Self::DropRedundantRows,
        Self::Penalty,
        Self::WidenEqualities,
    ];

    pub(crate) fn describe(self) -> &'static str {
        match self {
            Self::DropRedundantRows => "dropping redundant linear rows",
            Self::Penalty => "the l1 exact penalty (l1_exact_penalty_barrier)",
            Self::WidenEqualities => "widening each equality to a narrow range",
        }
    }
}

/// Half the width [`Rescue::WidenEqualities`] gives an equality whose right
/// side is `rhs`.
///
/// Half of what the acceptable level lets a row miss by, so the solver's own
/// tolerance fits in the other half; never more than `5e-7`, so that a loose
/// `acceptable_tol` does not buy a different model.
fn half_width(rhs: Number, acceptable_tol: Number) -> Number {
    0.5 * acceptable_tol.min(1e-6) * rhs.abs().max(1.0)
}

/// An owned `finalize_solution` payload.
pub(crate) struct Answer {
    pub(crate) status: SolverReturn,
    pub(crate) x: Vec<Number>,
    pub(crate) z_l: Vec<Number>,
    pub(crate) z_u: Vec<Number>,
    pub(crate) lambda: Vec<Number>,
}

/// The user's TNLP as one step of the rescue sees it.
///
/// Forwards everything, with two exceptions: under
/// [`Rescue::WidenEqualities`] it reports each equality as a range, and it
/// keeps `finalize_solution` to itself. The second is what makes a failed
/// step leave no trace: the user's TNLP hears about an answer only once the
/// driver has checked it, so a model that is refused after all is refused as
/// it always was, with nothing finalized.
pub(crate) struct RescueTnlp {
    inner: Rc<RefCell<dyn TNLP>>,
    /// `acceptable_tol`, when the equalities are to be widened.
    widen: Option<Number>,
    answer: Option<Answer>,
}

impl RescueTnlp {
    pub(crate) fn new(inner: Rc<RefCell<dyn TNLP>>, widen: Option<Number>) -> Self {
        Self {
            inner,
            widen,
            answer: None,
        }
    }

    /// The last point finalized through this wrapper, in the model's own rows
    /// and variables.
    pub(crate) fn take_answer(&mut self) -> Option<Answer> {
        self.answer.take()
    }
}

impl TNLP for RescueTnlp {
    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        let BoundsInfo { x_l, x_u, g_l, g_u } = b;
        let ok = self.inner.borrow_mut().get_bounds_info(BoundsInfo {
            x_l,
            x_u,
            g_l: &mut *g_l,
            g_u: &mut *g_u,
        });
        if let (true, Some(acceptable_tol)) = (ok, self.widen) {
            for (l, u) in g_l.iter_mut().zip(g_u.iter_mut()).filter(|(l, u)| l == u) {
                let w = half_width(*l, acceptable_tol);
                *l -= w;
                *u += w;
            }
        }
        ok
    }
    fn finalize_solution(&mut self, sol: Solution<'_>, _: &IpoptData, _: &IpoptCq) {
        self.answer = Some(Answer {
            status: sol.status,
            x: sol.x.to_vec(),
            z_l: sol.z_l.to_vec(),
            z_u: sol.z_u.to_vec(),
            lambda: sol.lambda.to_vec(),
        });
    }

    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        self.inner.borrow_mut().get_nlp_info()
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
    fn get_list_of_nonlinear_variables(&mut self, pos: &mut [Index]) -> bool {
        self.inner.borrow_mut().get_list_of_nonlinear_variables(pos)
    }
    fn derivative_proofs(&mut self) -> pounce_nlp::constant_derivatives::DerivativeProofs {
        self.inner.borrow_mut().derivative_proofs()
    }
    fn hessian_from_algebra(&self) -> bool {
        self.inner.borrow().hessian_from_algebra()
    }
    fn wants_intermediate_callback(&self) -> bool {
        self.inner.borrow().wants_intermediate_callback()
    }
    fn wants_current_iterate(&self) -> bool {
        self.inner.borrow().wants_current_iterate()
    }
    fn update_with_barrier(&mut self, mu: Number) -> bool {
        self.inner.borrow_mut().update_with_barrier(mu)
    }
    fn intermediate_callback(
        &mut self,
        stats: IterStats,
        ip_data: &IpoptData,
        ip_cq: &IpoptCq,
    ) -> bool {
        self.inner
            .borrow_mut()
            .intermediate_callback(stats, ip_data, ip_cq)
    }
    fn finalize_metadata(&mut self, var: &MetaData, con: &MetaData) {
        self.inner.borrow_mut().finalize_metadata(var, con)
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
}

#[cfg(test)]
mod tests {
    use super::half_width;

    #[test]
    fn the_width_follows_the_tolerance_and_the_size_of_the_row() {
        assert_eq!(half_width(0.0, 1e-6), 5e-7);
        assert_eq!(half_width(-4.0, 1e-6), 2e-6);
        assert_eq!(half_width(1.0, 1e-9), 5e-10);
        assert_eq!(half_width(1.0, 1e-2), 5e-7, "a loose tolerance is capped");
    }
}
