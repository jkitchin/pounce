//! Run-wide evaluation counts (gh#1373).
//!
//! `SolveStatistics::num_*_evals` used to be copied from one attempt's
//! `OrigIpoptNlp` counters. Every path that solves the model again (the
//! μ-strategy fallback, the gh#983 scale audit, the gh#884 dual-divergence
//! retry, the second-opinion ladder, the complementarity driver's stages)
//! starts fresh counters, and the attempt that is reported is the only one
//! whose evaluations were reported: a promoted μ-fallback re-solve reported
//! 201 gradients for a solve whose model received 1122. Calls that bypass the
//! counted NLP (the scale audit's gradient at the returned point, the
//! ladder's probes, the square-system stage) were never counted at all.
//!
//! So the count is taken where the cost is paid: at the boundary of the
//! caller's model. [`RunEvalCounter`] holds one run's tally, reset when the
//! run starts; [`CountingTnlp`] forwards every `TNLP` call unchanged and adds
//! the evaluation calls to it. The application writes the tally into the
//! statistics once, after the run's verdict is decided, so no restore of an
//! earlier attempt's statistics can roll it back.
//!
//! Wrappers may nest (a driver wraps the model it calls directly, and a solve
//! the driver starts wraps what it is handed). Only the innermost counting
//! wrapper on a call path counts that call, so a model call is counted once
//! however many layers it passes through.

use pounce_common::types::{Index, Number};
use pounce_nlp::SolveStatistics;
use pounce_nlp::tnlp::{
    BoundsInfo, InfeasibilityProof, IpoptCq, IpoptData, IterStats, Linearity, MetaData, NlpInfo,
    ScalingRequest, Solution, SparsityRequest, StartingPoint, TNLP,
};
use std::cell::{Cell, RefCell};
use std::rc::Rc;

/// The evaluation calls one run made on the caller's model.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EvalTally {
    pub obj: Index,
    pub grad: Index,
    pub constr: Index,
    pub jac: Index,
    pub hess: Index,
}

impl EvalTally {
    /// Write this tally into the statistics' evaluation counts.
    pub fn write_into(&self, st: &mut SolveStatistics) {
        st.num_obj_evals = self.obj;
        st.num_obj_grad_evals = self.grad;
        st.num_constr_evals = self.constr;
        st.num_constr_jac_evals = self.jac;
        st.num_hess_evals = self.hess;
    }
}

/// One run's tally, shared by every [`CountingTnlp`] of that run.
#[derive(Debug, Default)]
pub struct RunEvalCounter {
    tally: Cell<EvalTally>,
    /// Set by a counting wrapper once it has forwarded a call; a wrapper
    /// further out on the same call path sees it and does not count again.
    counted_below: Cell<bool>,
    /// Whether a run has started on this counter. A statistics record is only
    /// overwritten from a counter that has one.
    started: Cell<bool>,
}

#[derive(Clone, Copy)]
enum Kind {
    Obj,
    Grad,
    Constr,
    Jac,
    Hess,
}

impl RunEvalCounter {
    /// Start a new run: zero the tally.
    pub fn start_run(&self) {
        self.tally.set(EvalTally::default());
        self.counted_below.set(false);
        self.started.set(true);
    }

    /// The tally so far.
    pub fn tally(&self) -> EvalTally {
        self.tally.get()
    }

    /// Whether [`Self::start_run`] has been called.
    pub fn started(&self) -> bool {
        self.started.get()
    }

    fn count<R>(&self, kind: Option<Kind>, call: impl FnOnce() -> R) -> R {
        let Some(kind) = kind else {
            return call();
        };
        self.counted_below.set(false);
        let r = call();
        if !self.counted_below.get() {
            let mut t = self.tally.get();
            match kind {
                Kind::Obj => t.obj += 1,
                Kind::Grad => t.grad += 1,
                Kind::Constr => t.constr += 1,
                Kind::Jac => t.jac += 1,
                Kind::Hess => t.hess += 1,
            }
            self.tally.set(t);
        }
        self.counted_below.set(true);
        r
    }
}

/// Forwards every call to `inner` unchanged, counting evaluation calls into
/// a [`RunEvalCounter`]. Structure requests (`SparsityRequest::Structure`)
/// are not evaluations and are not counted.
pub struct CountingTnlp {
    inner: Rc<RefCell<dyn TNLP>>,
    counter: Rc<RunEvalCounter>,
}

impl CountingTnlp {
    pub fn wrap(
        inner: Rc<RefCell<dyn TNLP>>,
        counter: Rc<RunEvalCounter>,
    ) -> Rc<RefCell<dyn TNLP>> {
        Rc::new(RefCell::new(CountingTnlp { inner, counter }))
    }
}

fn values(mode: &SparsityRequest<'_>) -> bool {
    matches!(mode, SparsityRequest::Values { .. })
}

impl TNLP for CountingTnlp {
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
        let inner = &self.inner;
        self.counter
            .count(Some(Kind::Obj), || inner.borrow_mut().eval_f(x, new_x))
    }

    fn eval_grad_f(&mut self, x: &[Number], new_x: bool, grad_f: &mut [Number]) -> bool {
        let inner = &self.inner;
        self.counter.count(Some(Kind::Grad), || {
            inner.borrow_mut().eval_grad_f(x, new_x, grad_f)
        })
    }

    fn eval_g(&mut self, x: &[Number], new_x: bool, g: &mut [Number]) -> bool {
        let inner = &self.inner;
        self.counter.count(Some(Kind::Constr), || {
            inner.borrow_mut().eval_g(x, new_x, g)
        })
    }

    fn eval_jac_g(&mut self, x: Option<&[Number]>, new_x: bool, mode: SparsityRequest<'_>) -> bool {
        let kind = values(&mode).then_some(Kind::Jac);
        let inner = &self.inner;
        self.counter
            .count(kind, || inner.borrow_mut().eval_jac_g(x, new_x, mode))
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
        let kind = values(&mode).then_some(Kind::Hess);
        let inner = &self.inner;
        self.counter.count(kind, || {
            inner
                .borrow_mut()
                .eval_h(x, new_x, obj_factor, lambda, new_lambda, mode)
        })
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

    fn derivative_proofs(&mut self) -> pounce_nlp::constant_derivatives::DerivativeProofs {
        self.inner.borrow_mut().derivative_proofs()
    }

    fn get_list_of_nonlinear_variables(&mut self, pos: &mut [Index]) -> bool {
        self.inner.borrow_mut().get_list_of_nonlinear_variables(pos)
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

    fn presolve_infeasibility_proof(&self) -> Option<InfeasibilityProof> {
        self.inner.borrow().presolve_infeasibility_proof()
    }

    fn presolve_requests_l1_penalty(&self) -> bool {
        self.inner.borrow().presolve_requests_l1_penalty()
    }

    // Transparent, not merely forwarding: a caller above reads these to see
    // what is underneath (see `SecondOpinionTnlp` in pounce-restoration).
    fn is_presolve_wrapper(&self) -> bool {
        self.inner.borrow().is_presolve_wrapper()
    }

    fn scaling_factors(&self) -> Option<Vec<Number>> {
        self.inner.borrow().scaling_factors()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Leaf;
    impl TNLP for Leaf {
        fn get_nlp_info(&mut self) -> Option<NlpInfo> {
            None
        }
        fn get_bounds_info(&mut self, _b: BoundsInfo<'_>) -> bool {
            false
        }
        fn get_starting_point(&mut self, _sp: StartingPoint<'_>) -> bool {
            false
        }
        fn eval_f(&mut self, _x: &[Number], _n: bool) -> Option<Number> {
            Some(0.0)
        }
        fn eval_grad_f(&mut self, _x: &[Number], _n: bool, _g: &mut [Number]) -> bool {
            true
        }
        fn eval_g(&mut self, _x: &[Number], _n: bool, _g: &mut [Number]) -> bool {
            true
        }
        fn eval_jac_g(&mut self, _x: Option<&[Number]>, _n: bool, _m: SparsityRequest<'_>) -> bool {
            true
        }
        fn eval_h(
            &mut self,
            _x: Option<&[Number]>,
            _n: bool,
            _o: Number,
            _l: Option<&[Number]>,
            _nl: bool,
            _m: SparsityRequest<'_>,
        ) -> bool {
            true
        }
        fn finalize_solution(&mut self, _s: Solution<'_>, _d: &IpoptData, _c: &IpoptCq) {}
    }

    /// A pounce-side wrapper whose `eval_f` calls the model below it twice
    /// and whose `eval_grad_f` answers without calling it.
    struct Lowered(Rc<RefCell<dyn TNLP>>);
    impl TNLP for Lowered {
        fn get_nlp_info(&mut self) -> Option<NlpInfo> {
            None
        }
        fn get_bounds_info(&mut self, _b: BoundsInfo<'_>) -> bool {
            false
        }
        fn get_starting_point(&mut self, _sp: StartingPoint<'_>) -> bool {
            false
        }
        fn eval_f(&mut self, x: &[Number], n: bool) -> Option<Number> {
            self.0.borrow_mut().eval_f(x, n);
            self.0.borrow_mut().eval_f(x, n)
        }
        fn eval_grad_f(&mut self, _x: &[Number], _n: bool, _g: &mut [Number]) -> bool {
            true
        }
        fn eval_g(&mut self, _x: &[Number], _n: bool, _g: &mut [Number]) -> bool {
            true
        }
        fn eval_jac_g(&mut self, _x: Option<&[Number]>, _n: bool, _m: SparsityRequest<'_>) -> bool {
            true
        }
        fn eval_h(
            &mut self,
            _x: Option<&[Number]>,
            _n: bool,
            _o: Number,
            _l: Option<&[Number]>,
            _nl: bool,
            _m: SparsityRequest<'_>,
        ) -> bool {
            true
        }
        fn finalize_solution(&mut self, _s: Solution<'_>, _d: &IpoptData, _c: &IpoptCq) {}
    }

    #[test]
    fn counts_values_calls_not_structure_calls() {
        let c = Rc::new(RunEvalCounter::default());
        c.start_run();
        let t = CountingTnlp::wrap(Rc::new(RefCell::new(Leaf)), Rc::clone(&c));
        let x = [0.0];
        let mut g = [0.0];
        let (mut ir, mut jc, mut v) = ([0], [0], [0.0]);
        let mut t = t.borrow_mut();
        t.eval_f(&x, true);
        t.eval_grad_f(&x, true, &mut g);
        t.eval_g(&x, true, &mut g);
        t.eval_jac_g(
            None,
            true,
            SparsityRequest::Structure {
                irow: &mut ir,
                jcol: &mut jc,
            },
        );
        t.eval_jac_g(Some(&x), true, SparsityRequest::Values { values: &mut v });
        t.eval_h(
            None,
            true,
            1.0,
            None,
            true,
            SparsityRequest::Structure {
                irow: &mut ir,
                jcol: &mut jc,
            },
        );
        t.eval_h(
            Some(&x),
            true,
            1.0,
            None,
            true,
            SparsityRequest::Values { values: &mut v },
        );
        assert_eq!(
            c.tally(),
            EvalTally {
                obj: 1,
                grad: 1,
                constr: 1,
                jac: 1,
                hess: 1
            }
        );
    }

    #[test]
    fn nested_wrappers_count_the_innermost_calls_once() {
        let c = Rc::new(RunEvalCounter::default());
        c.start_run();
        let model = CountingTnlp::wrap(Rc::new(RefCell::new(Leaf)), Rc::clone(&c));
        let outer = CountingTnlp::wrap(Rc::new(RefCell::new(Lowered(model))), Rc::clone(&c));
        let x = [0.0];
        let mut g = [0.0];
        outer.borrow_mut().eval_f(&x, true);
        // The model received two objective calls, not one and not three.
        assert_eq!(c.tally().obj, 2);
        // A call the wrapper below answers by itself is counted where it
        // stops: nothing beneath it counted, so the outer layer does.
        outer.borrow_mut().eval_grad_f(&x, true, &mut g);
        assert_eq!(c.tally().grad, 1);
        c.start_run();
        assert_eq!(c.tally(), EvalTally::default());
    }
}
