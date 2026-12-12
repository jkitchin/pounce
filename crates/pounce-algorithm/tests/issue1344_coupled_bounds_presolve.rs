//! gh#1344 — the reporter's toy: an `N`-interval collocation NLP whose
//! continuity pairs `x_{k,1} − x_{k+1,0} = 0` both carry `x ≥ 0`. On the
//! `x = 0` turnpike every such row and its two bounds are the rank-2, 3-row
//! block `[[1, −1], [1, 0], [0, 1]]`: LICQ fails exactly, `O(N)` times.
//!
//! The crossover is run four ways — plain, stabilized
//! (`crossover_stabilization`, now factored unlifted), presolved
//! (`sqp_qp_presolve`), and both — and every way must land on the same
//! point. With the presolve the step-3 QP has no dependent rows left, so it
//! needs no rank test; stabilized, the dependence is absorbed by `−σI`, so it
//! needs none either.

use pounce_algorithm::application::IpoptApplication;
use pounce_common::types::{Index, NLP_UPPER_BOUND_INF, Number};
use pounce_nlp::return_codes::ApplicationReturnStatus;
use pounce_nlp::tnlp::{
    BoundsInfo, IndexStyle, IpoptCq, IpoptData, NlpInfo, Solution, SparsityRequest, StartingPoint,
    TNLP,
};
use std::cell::RefCell;
use std::rc::Rc;

struct CoupledBoundsOcp {
    n_int: usize,
    dt: Number,
    obj: Number,
}

impl CoupledBoundsOcp {
    fn x0(&self, k: usize) -> usize {
        3 * k
    }
    fn x1(&self, k: usize) -> usize {
        3 * k + 1
    }
    fn u(&self, k: usize) -> usize {
        3 * k + 2
    }
}

impl TNLP for CoupledBoundsOcp {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        let n = 3 * self.n_int;
        let m = self.n_int + (self.n_int - 1);
        Some(NlpInfo {
            n: n as Index,
            m: m as Index,
            nnz_jac_g: (3 * self.n_int + 2 * (self.n_int - 1)) as Index,
            nnz_h_lag: (2 * self.n_int) as Index,
            index_style: IndexStyle::C,
        })
    }

    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        for k in 0..self.n_int {
            b.x_l[self.x0(k)] = 0.0;
            b.x_u[self.x0(k)] = NLP_UPPER_BOUND_INF;
            b.x_l[self.x1(k)] = 0.0;
            b.x_u[self.x1(k)] = NLP_UPPER_BOUND_INF;
            b.x_l[self.u(k)] = -1.0;
            b.x_u[self.u(k)] = 1.0;
        }
        b.x_l[self.x0(0)] = 1.0;
        b.x_u[self.x0(0)] = 1.0;
        b.g_l.fill(0.0);
        b.g_u.fill(0.0);
        true
    }

    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        for k in 0..self.n_int {
            sp.x[self.x0(k)] = 0.5;
            sp.x[self.x1(k)] = 0.5;
            sp.x[self.u(k)] = -0.5;
        }
        sp.x[self.x0(0)] = 1.0;
        true
    }

    fn eval_f(&mut self, x: &[Number], _: bool) -> Option<Number> {
        Some(
            (0..self.n_int)
                .map(|k| {
                    let u = x[self.u(k)];
                    0.5 * u * u + 2.0 * x[self.x0(k)] + 2.0 * x[self.x1(k)]
                })
                .sum(),
        )
    }

    fn eval_grad_f(&mut self, x: &[Number], _: bool, grad_f: &mut [Number]) -> bool {
        for k in 0..self.n_int {
            grad_f[self.x0(k)] = 2.0;
            grad_f[self.x1(k)] = 2.0;
            grad_f[self.u(k)] = x[self.u(k)];
        }
        true
    }

    fn eval_g(&mut self, x: &[Number], _: bool, g: &mut [Number]) -> bool {
        for k in 0..self.n_int {
            let (x0, x1, u) = (x[self.x0(k)], x[self.x1(k)], x[self.u(k)]);
            g[k] = x1 - x0 - self.dt * (u - x0 * x0);
        }
        for k in 0..(self.n_int - 1) {
            g[self.n_int + k] = x[self.x1(k)] - x[self.x0(k + 1)];
        }
        true
    }

    fn eval_jac_g(&mut self, x: Option<&[Number]>, _: bool, mode: SparsityRequest<'_>) -> bool {
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                let mut idx = 0;
                for k in 0..self.n_int {
                    for col in [self.x0(k), self.x1(k), self.u(k)] {
                        irow[idx] = k as Index;
                        jcol[idx] = col as Index;
                        idx += 1;
                    }
                }
                for k in 0..(self.n_int - 1) {
                    let row = (self.n_int + k) as Index;
                    irow[idx] = row;
                    jcol[idx] = self.x1(k) as Index;
                    idx += 1;
                    irow[idx] = row;
                    jcol[idx] = self.x0(k + 1) as Index;
                    idx += 1;
                }
            }
            SparsityRequest::Values { values } => {
                let x = x.unwrap();
                let mut idx = 0;
                for k in 0..self.n_int {
                    values[idx] = -1.0 + 2.0 * self.dt * x[self.x0(k)];
                    idx += 1;
                    values[idx] = 1.0;
                    idx += 1;
                    values[idx] = -self.dt;
                    idx += 1;
                }
                for _ in 0..(self.n_int - 1) {
                    values[idx] = 1.0;
                    idx += 1;
                    values[idx] = -1.0;
                    idx += 1;
                }
            }
        }
        true
    }

    fn eval_h(
        &mut self,
        _: Option<&[Number]>,
        _: bool,
        obj_factor: Number,
        lambda: Option<&[Number]>,
        _: bool,
        mode: SparsityRequest<'_>,
    ) -> bool {
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                for k in 0..self.n_int {
                    irow[2 * k] = self.x0(k) as Index;
                    jcol[2 * k] = self.x0(k) as Index;
                    irow[2 * k + 1] = self.u(k) as Index;
                    jcol[2 * k + 1] = self.u(k) as Index;
                }
            }
            SparsityRequest::Values { values } => {
                let lam = lambda.unwrap();
                for k in 0..self.n_int {
                    values[2 * k] = 2.0 * self.dt * lam[k];
                    values[2 * k + 1] = obj_factor;
                }
            }
        }
        true
    }

    fn finalize_solution(&mut self, s: Solution<'_>, _: &IpoptData, _: &IpoptCq) {
        self.obj = s.obj_value;
    }
}

#[test]
fn coupled_bounds_ocp_crossover_four_ways() {
    let mut objs = Vec::new();
    for (label, extra, rank_free) in [
        ("plain crossover", "", false),
        ("stabilized", "crossover_stabilization 1e-4\n", true),
        ("presolved", "sqp_qp_presolve yes\n", true),
        (
            "stabilized + presolved",
            "crossover_stabilization 1e-4\nsqp_qp_presolve yes\n",
            true,
        ),
    ] {
        let mut app = IpoptApplication::new();
        app.initialize_with_options_str(&format!(
            "print_level 0\nlinear_solver feral\ncrossover yes\n\
             sqp_qp_use_schur_updates yes\n{extra}"
        ))
        .unwrap();
        let tnlp = Rc::new(RefCell::new(CoupledBoundsOcp {
            n_int: 50,
            dt: 0.1,
            obj: Number::NAN,
        }));
        let status = app.optimize_tnlp(tnlp.clone());
        let rep = app.crossover_report().cloned().expect("crossover ran");
        let eqp = rep.eqp.as_ref().expect("step 3 ran");
        eprintln!(
            "{label:24} | {status:?} | {:?} | rank_tests={} | kkt={:.2e} | compl={:.2e} | f={}",
            rep.phase,
            eqp.rank_guard_calls,
            rep.kkt_after,
            rep.compl_after,
            tnlp.borrow().obj
        );
        assert_eq!(status, ApplicationReturnStatus::SolveSucceeded, "{label}");
        assert!(rep.kkt_after < 1e-10, "{label}: kkt {:e}", rep.kkt_after);
        assert!(
            rep.compl_after < 1e-10,
            "{label}: compl {:e}",
            rep.compl_after
        );
        if rank_free {
            assert_eq!(eqp.rank_guard_calls, 0, "{label}");
        }
        objs.push(tnlp.borrow().obj);
    }
    for o in &objs[1..] {
        assert!((o - objs[0]).abs() < 1e-9, "objectives {objs:?}");
    }
}
