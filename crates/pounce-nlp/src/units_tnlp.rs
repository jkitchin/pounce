//! The same problem in other units: variables, rows and objective each measured
//! by a factor of its own.
//!
//! Tolerances are absolute numbers, so what one means depends on the units of
//! the model it is applied to. A driver that finds a model far from ordinary
//! size runs on [`UnitsTnlp`] instead, and the model it wraps sees nothing of
//! that: points, multipliers and live iterates arrive in its own units.

use crate::constant_derivatives::DerivativeProofs;
use crate::live_iterate::{self, UserIterate, UserIterateGuard};
use crate::tnlp::{
    BoundsInfo, IndexStyle, InfeasibilityProof, IpoptCq, IpoptData, IterStats, Linearity, MetaData,
    NlpInfo, ScalingRequest, Solution, SparsityRequest, StartingPoint, TNLP,
};
use pounce_common::types::{Index, Number};
use std::cell::RefCell;
use std::rc::Rc;

/// A limit at least this large is none (`nlp_upper_bound_inf`).
const BOUND_INF: Number = 1e19;

/// What one unit of each scaled quantity is: `x = x̂ · x_unit`,
/// `f = f̂ / f_factor`, `g = ĝ / g_factor`.
#[derive(Clone, Debug)]
pub struct Units {
    pub x: Vec<Number>,
    pub f: Number,
    pub g: Vec<Number>,
}

/// The power of two nearest to `v`, by which scaling is exact.
pub fn power_of_two(v: Number) -> Number {
    v.log2().round().exp2()
}

impl Units {
    /// `None` if every unit is 1.
    pub fn used(self) -> Option<Units> {
        let one = |v: &Number| *v == 1.0;
        let plain = self.x.iter().all(one) && one(&self.f) && self.g.iter().all(one);
        (!plain).then_some(self)
    }

    /// Scaled coordinates of `x`.
    pub fn enter(&self, x: &[Number]) -> Vec<Number> {
        x.iter().zip(&self.x).map(|(v, u)| v / u).collect()
    }

    /// The caller's coordinates of the scaled point `x`.
    pub fn leave(&self, x: &[Number]) -> Vec<Number> {
        x.iter().zip(&self.x).map(|(v, u)| v * u).collect()
    }

    pub fn objective(&self, f: Number) -> Number {
        f / self.f
    }

    /// Constraint multipliers of the caller's problem.
    pub fn lambda(&self, lambda: &[Number]) -> Vec<Number> {
        lambda
            .iter()
            .zip(&self.g)
            .map(|(l, r)| l * r / self.f)
            .collect()
    }

    /// Bound multipliers of the caller's problem.
    pub fn bound_duals(&self, z: &[Number]) -> Vec<Number> {
        z.iter()
            .zip(&self.x)
            .map(|(z, u)| z / (u * self.f))
            .collect()
    }

    /// The iterate a callback reads, in the caller's units. Entries a driver
    /// appended after the model's own have no unit and stay.
    fn leave_iterate(&self, mut it: UserIterate) -> UserIterate {
        for v in [&mut it.x, &mut it.x_l_alg, &mut it.x_u_alg] {
            times(v, &self.x);
        }
        for v in [&mut it.z_l, &mut it.z_u, &mut it.grad_lag_x] {
            (v.iter_mut().zip(&self.x)).for_each(|(z, u)| *z /= u * self.f);
        }
        (it.g.iter_mut().zip(&self.g)).for_each(|(g, r)| *g /= r);
        (it.lambda.iter_mut().zip(&self.g)).for_each(|(l, r)| *l *= r / self.f);
        // The factors are those of the scaled problem.
        it.scaling = None;
        it
    }
}

/// What the model's indices start at.
pub fn index_offset(info: &NlpInfo) -> usize {
    match info.index_style {
        IndexStyle::Fortran => 1,
        IndexStyle::C => 0,
    }
}

/// `inner` measured in [`Units`].
pub struct UnitsTnlp {
    inner: Rc<RefCell<dyn TNLP>>,
    units: Units,
    /// Factor of each Jacobian and Hessian entry, from their structure.
    jac: Vec<Number>,
    hess: Vec<Number>,
    x: Vec<Number>,
    offset: usize,
}

impl UnitsTnlp {
    /// `inner`, whose dimensions are `info`, measured in `units`, one for each
    /// of its variables and rows.
    pub fn new(inner: Rc<RefCell<dyn TNLP>>, units: Units, info: &NlpInfo) -> Self {
        Self {
            inner,
            x: vec![0.0; units.x.len()],
            units,
            jac: Vec::new(),
            hess: Vec::new(),
            offset: index_offset(info),
        }
    }

    fn set(&mut self, x: &[Number]) {
        self.x = self.units.leave(x);
    }
}

fn times(v: &mut [Number], by: &[Number]) {
    v.iter_mut().zip(by).for_each(|(v, b)| *v *= b);
}

impl TNLP for UnitsTnlp {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        self.inner.borrow_mut().get_nlp_info()
    }

    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        let ok = self.inner.borrow_mut().get_bounds_info(BoundsInfo {
            x_l: &mut *b.x_l,
            x_u: &mut *b.x_u,
            g_l: &mut *b.g_l,
            g_u: &mut *b.g_u,
        });
        // A limit beyond the sentinel is absent, and stays beyond it.
        let scale = |v: &mut [Number], by: &dyn Fn(usize) -> Number| {
            for (i, v) in v.iter_mut().enumerate() {
                if v.abs() < BOUND_INF {
                    *v *= by(i);
                }
            }
        };
        scale(b.x_l, &|j| 1.0 / self.units.x[j]);
        scale(b.x_u, &|j| 1.0 / self.units.x[j]);
        scale(b.g_l, &|i| self.units.g[i]);
        scale(b.g_u, &|i| self.units.g[i]);
        ok
    }

    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        let ok = self.inner.borrow_mut().get_starting_point(StartingPoint {
            init_x: sp.init_x,
            x: &mut *sp.x,
            init_z: sp.init_z,
            z_l: &mut *sp.z_l,
            z_u: &mut *sp.z_u,
            init_lambda: sp.init_lambda,
            lambda: &mut *sp.lambda,
        });
        let u = &self.units;
        for (j, unit) in u.x.iter().enumerate() {
            sp.x[j] /= unit;
            if sp.init_z {
                sp.z_l[j] *= unit * u.f;
                sp.z_u[j] *= unit * u.f;
            }
        }
        if sp.init_lambda {
            for (l, r) in sp.lambda.iter_mut().zip(&u.g) {
                *l *= u.f / r;
            }
        }
        ok
    }

    fn eval_f(&mut self, x: &[Number], new_x: bool) -> Option<Number> {
        self.set(x);
        let f = self.inner.borrow_mut().eval_f(&self.x, new_x)?;
        Some(f * self.units.f)
    }

    fn eval_grad_f(&mut self, x: &[Number], new_x: bool, grad_f: &mut [Number]) -> bool {
        self.set(x);
        let ok = self
            .inner
            .borrow_mut()
            .eval_grad_f(&self.x, new_x, &mut *grad_f);
        for (g, u) in grad_f.iter_mut().zip(&self.units.x) {
            *g *= u * self.units.f;
        }
        ok
    }

    fn eval_g(&mut self, x: &[Number], new_x: bool, g: &mut [Number]) -> bool {
        self.set(x);
        let ok = self.inner.borrow_mut().eval_g(&self.x, new_x, &mut *g);
        times(g, &self.units.g);
        ok
    }

    fn eval_jac_g(&mut self, x: Option<&[Number]>, new_x: bool, mode: SparsityRequest<'_>) -> bool {
        if let Some(x) = x {
            self.set(x);
        }
        let at = x.map(|_| self.x.as_slice());
        let mut inner = self.inner.borrow_mut();
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                let structure = SparsityRequest::Structure {
                    irow: &mut *irow,
                    jcol: &mut *jcol,
                };
                let ok = inner.eval_jac_g(at, new_x, structure);
                let (u, o) = (&self.units, self.offset);
                self.jac = irow
                    .iter()
                    .zip(jcol.iter())
                    .map(|(&i, &j)| u.g[i as usize - o] * u.x[j as usize - o])
                    .collect();
                ok
            }
            SparsityRequest::Values { values } => {
                let request = SparsityRequest::Values {
                    values: &mut *values,
                };
                let ok = inner.eval_jac_g(at, new_x, request);
                times(values, &self.jac);
                ok
            }
        }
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
        if let Some(x) = x {
            self.set(x);
        }
        let at = x.map(|_| self.x.as_slice());
        let lambda: Option<Vec<Number>> =
            lambda.map(|l| l.iter().zip(&self.units.g).map(|(l, r)| l * r).collect());
        let mut inner = self.inner.borrow_mut();
        let mut eval = |mode: SparsityRequest<'_>| {
            let obj_factor = obj_factor * self.units.f;
            inner.eval_h(at, new_x, obj_factor, lambda.as_deref(), new_lambda, mode)
        };
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                let ok = eval(SparsityRequest::Structure {
                    irow: &mut *irow,
                    jcol: &mut *jcol,
                });
                let (x, o) = (&self.units.x, self.offset);
                self.hess = irow
                    .iter()
                    .zip(jcol.iter())
                    .map(|(&i, &j)| x[i as usize - o] * x[j as usize - o])
                    .collect();
                ok
            }
            SparsityRequest::Values { values } => {
                let ok = eval(SparsityRequest::Values {
                    values: &mut *values,
                });
                times(values, &self.hess);
                ok
            }
        }
    }

    fn finalize_solution(&mut self, sol: Solution<'_>, ip_data: &IpoptData, ip_cq: &IpoptCq) {
        let u = &self.units;
        let g: Vec<Number> = sol.g.iter().zip(&u.g).map(|(g, r)| g / r).collect();
        self.inner.borrow_mut().finalize_solution(
            Solution {
                status: sol.status,
                x: &u.leave(sol.x),
                z_l: &u.bound_duals(sol.z_l),
                z_u: &u.bound_duals(sol.z_u),
                g: &g,
                lambda: &u.lambda(sol.lambda),
                obj_value: u.objective(sol.obj_value),
            },
            ip_data,
            ip_cq,
        )
    }

    fn get_var_con_metadata(&mut self, var: &mut MetaData, con: &mut MetaData) -> bool {
        self.inner.borrow_mut().get_var_con_metadata(var, con)
    }

    fn get_scaling_parameters(&mut self, req: ScalingRequest<'_>) -> bool {
        let ok = self
            .inner
            .borrow_mut()
            .get_scaling_parameters(ScalingRequest {
                obj_scaling: &mut *req.obj_scaling,
                use_x_scaling: &mut *req.use_x_scaling,
                x_scaling: &mut *req.x_scaling,
                use_g_scaling: &mut *req.use_g_scaling,
                g_scaling: &mut *req.g_scaling,
                g_scaling_given: &mut *req.g_scaling_given,
            });
        // The caller's factors apply to the caller's quantities.
        if ok {
            *req.obj_scaling /= self.units.f;
            if *req.use_x_scaling {
                times(req.x_scaling, &self.units.x);
            }
            if *req.use_g_scaling {
                for (s, r) in req.g_scaling.iter_mut().zip(&self.units.g) {
                    *s /= r;
                }
            }
        }
        ok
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

    /// What does not depend on `x` still does not.
    fn derivative_proofs(&mut self) -> DerivativeProofs {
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
        let stats = IterStats {
            obj_value: self.units.objective(stats.obj_value),
            ..stats
        };
        let lifted = live_iterate::current_user_iterate().map(|it| self.units.leave_iterate(it));
        let _installed = lifted.map(UserIterateGuard::install);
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

    fn presolve_infeasibility_proof(&self) -> Option<InfeasibilityProof> {
        self.inner.borrow().presolve_infeasibility_proof()
    }

    fn presolve_requests_l1_penalty(&self) -> bool {
        self.inner.borrow().presolve_requests_l1_penalty()
    }
}
