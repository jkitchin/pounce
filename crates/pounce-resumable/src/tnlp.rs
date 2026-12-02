//! The TNLP that lives on the solve stack and turns every evaluation into a
//! suspension of the coroutine.

use crate::{
    EvalKind, IterateSnapshot, IterationInfo, Reply, Request, Shared, TnlpSpec, is_restoration,
};
use pounce_common::types::{Index, Number};
use pounce_nlp::alg_types::SolverReturn;
use pounce_nlp::tnlp::{
    BoundsInfo, IndexStyle, IpoptCq, IpoptData, IterStats, NlpInfo, Solution, SparsityRequest,
    StartingPoint, TNLP,
};
use std::rc::Rc;

/// What `finalize_solution` last reported.
#[derive(Debug, Clone)]
pub struct FinalSolution {
    pub status: SolverReturn,
    pub x: Vec<Number>,
    pub obj_value: Number,
    pub g: Vec<Number>,
    pub lambda: Vec<Number>,
    pub z_l: Vec<Number>,
    pub z_u: Vec<Number>,
}

pub(crate) struct YieldingTnlp {
    spec: Rc<TnlpSpec>,
    shared: Rc<Shared>,
    yield_iterations: bool,
    want_iterate: bool,
}

impl YieldingTnlp {
    pub(crate) fn new(
        spec: Rc<TnlpSpec>,
        shared: Rc<Shared>,
        yield_iterations: bool,
        want_iterate: bool,
    ) -> Self {
        Self {
            spec,
            shared,
            yield_iterations,
            want_iterate,
        }
    }

    /// The caller's offered value of `kind` at exactly `x`, if any.
    fn offered(&self, kind: EvalKind, x: &[Number]) -> Option<Reply> {
        let offers = self.shared.offers.borrow();
        let (bits, value) = offers[kind as usize].as_ref()?;
        let same = bits.len() == x.len() && bits.iter().zip(x).all(|(b, v)| *b == v.to_bits());
        if !same {
            return None;
        }
        self.shared.offer_hits.set(self.shared.offer_hits.get() + 1);
        Some(value.clone())
    }

    /// An offered value if there is one, else suspend and ask.
    fn get(&self, kind: EvalKind, req: Request) -> Option<Reply> {
        let x = req.x().expect("evaluation requests carry x");
        match self.offered(kind, x) {
            Some(v) => Some(v),
            None => self.ask(req),
        }
    }

    /// Suspend the solve with `req` and return the caller's reply. `None`
    /// when the solve body is no longer running (the pipeline kept the TNLP
    /// past its return), which every caller maps to an evaluation failure.
    fn ask(&self, req: Request) -> Option<Reply> {
        let y = self.shared.yielder.get();
        if y.is_null() {
            return None;
        }
        // SAFETY: `yielder` is set at the top of the coroutine body to the
        // body's own `&Yielder`, which lives until the body returns, and is
        // cleared by a drop guard before that (also on unwind). A non-null
        // value therefore points at a live yielder, and we are running on
        // the coroutine stack it belongs to: every TNLP call comes from the
        // pipeline, which runs only inside the body.
        Some(unsafe { (*y).suspend(req) })
    }

    /// `kind` is `None` for the Hessian, which is never offered.
    fn ask_vector(&self, kind: Option<EvalKind>, req: Request, out: &mut [Number]) -> bool {
        let reply = match kind {
            Some(k) => self.get(k, req),
            None => self.ask(req),
        };
        match reply {
            Some(Reply::Vector(v)) if v.len() == out.len() => {
                out.copy_from_slice(&v);
                true
            }
            _ => false,
        }
    }
}

fn copy_index(dst: &mut [Index], src: &[Index]) {
    dst.copy_from_slice(src);
}

impl TNLP for YieldingTnlp {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        Some(NlpInfo {
            n: self.spec.n as Index,
            m: self.spec.m as Index,
            nnz_jac_g: self.spec.nnz_jac() as Index,
            nnz_h_lag: self.spec.nnz_hess() as Index,
            index_style: IndexStyle::C,
        })
    }

    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        b.x_l.copy_from_slice(&self.spec.x_l);
        b.x_u.copy_from_slice(&self.spec.x_u);
        b.g_l.copy_from_slice(&self.spec.g_l);
        b.g_u.copy_from_slice(&self.spec.g_u);
        true
    }

    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        if sp.init_x {
            sp.x.copy_from_slice(&self.spec.x0);
        }
        // Primal-only start, as the frontends do without a warm start.
        !(sp.init_z || sp.init_lambda)
    }

    fn eval_f(&mut self, x: &[Number], _new_x: bool) -> Option<Number> {
        match self.get(EvalKind::F, Request::F { x: x.to_vec() }) {
            Some(Reply::Scalar(v)) => Some(v),
            _ => None,
        }
    }

    fn eval_grad_f(&mut self, x: &[Number], _new_x: bool, grad_f: &mut [Number]) -> bool {
        self.ask_vector(
            Some(EvalKind::GradF),
            Request::GradF { x: x.to_vec() },
            grad_f,
        )
    }

    fn eval_g(&mut self, x: &[Number], _new_x: bool, g: &mut [Number]) -> bool {
        if self.spec.m == 0 {
            return true;
        }
        self.ask_vector(Some(EvalKind::G), Request::G { x: x.to_vec() }, g)
    }

    fn eval_jac_g(
        &mut self,
        x: Option<&[Number]>,
        _new_x: bool,
        mode: SparsityRequest<'_>,
    ) -> bool {
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                copy_index(irow, &self.spec.jac_rows);
                copy_index(jcol, &self.spec.jac_cols);
                true
            }
            SparsityRequest::Values { values } => {
                if values.is_empty() {
                    return true;
                }
                let Some(x) = x else { return false };
                self.ask_vector(
                    Some(EvalKind::JacG),
                    Request::JacG { x: x.to_vec() },
                    values,
                )
            }
        }
    }

    fn eval_h(
        &mut self,
        x: Option<&[Number]>,
        _new_x: bool,
        obj_factor: Number,
        lambda: Option<&[Number]>,
        _new_lambda: bool,
        mode: SparsityRequest<'_>,
    ) -> bool {
        let Some((rows, cols)) = self.spec.hess.as_ref() else {
            return false;
        };
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                copy_index(irow, rows);
                copy_index(jcol, cols);
                true
            }
            SparsityRequest::Values { values } => {
                if values.is_empty() {
                    return true;
                }
                let Some(x) = x else { return false };
                let lambda = lambda.map_or_else(|| vec![0.0; self.spec.m], <[Number]>::to_vec);
                self.ask_vector(
                    None,
                    Request::Hess {
                        x: x.to_vec(),
                        obj_factor,
                        lambda,
                    },
                    values,
                )
            }
        }
    }

    fn finalize_solution(&mut self, sol: Solution<'_>, _ip_data: &IpoptData, _ip_cq: &IpoptCq) {
        *self.shared.solution.borrow_mut() = Some(FinalSolution {
            status: sol.status,
            x: sol.x.to_vec(),
            obj_value: sol.obj_value,
            g: sol.g.to_vec(),
            lambda: sol.lambda.to_vec(),
            z_l: sol.z_l.to_vec(),
            z_u: sol.z_u.to_vec(),
        });
    }

    fn wants_intermediate_callback(&self) -> bool {
        self.yield_iterations
    }

    fn wants_current_iterate(&self) -> bool {
        self.want_iterate
    }

    fn intermediate_callback(
        &mut self,
        stats: IterStats,
        _ip_data: &IpoptData,
        _ip_cq: &IpoptCq,
    ) -> bool {
        if !self.yield_iterations {
            return true;
        }
        let restoration = is_restoration(stats.mode);
        // Read the iterate before suspending: the window it lives in is
        // swapped out while this solve is suspended.
        let iterate = (self.want_iterate && !restoration)
            .then(|| {
                let objective = pounce_nlp::live_iterate::unscaled_objective(stats.obj_value)
                    .unwrap_or(stats.obj_value);
                pounce_nlp::live_iterate::with_current_user_iterate(|it| {
                    Box::new(IterateSnapshot {
                        x: it.x.clone(),
                        objective,
                        g: it.g.clone(),
                        lambda: it.lambda.clone(),
                        z_l: it.z_l.clone(),
                        z_u: it.z_u.clone(),
                    })
                })
            })
            .flatten();
        let info = IterationInfo {
            iter: stats.iter,
            restoration,
            obj_value: stats.obj_value,
            inf_pr: stats.inf_pr,
            inf_du: stats.inf_du,
            mu: stats.mu,
            alpha_pr: stats.alpha_pr,
            alpha_du: stats.alpha_du,
            iterate,
        };
        // A solve whose body has ended has nobody to ask; let it run out.
        !matches!(
            self.ask(Request::Iteration(info)),
            Some(Reply::Continue(false))
        )
    }
}
