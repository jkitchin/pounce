//! The fallback engine: the same problem as an NLP for POUNCE.
//!
//! Variables are `(va, vm, pg, qg)`. Constraints are the `2n` balances, then
//! the squared flow limits, then the angle differences.

use crate::network::{Network, mid};
use crate::solution::Point;
use pounce_rs::pounce_algorithm::application::{
    Ma57Config, default_backend_factory, feral_config_from_options,
};
use pounce_rs::pounce_restoration::resto_alg_builder::RestoAlgorithmBuilder;
use pounce_rs::pounce_restoration::resto_inner_solver::{
    InnerBackendFactoryFactory, make_default_restoration_factory_provider,
};
use pounce_rs::prelude::*;
use std::cell::RefCell;
use std::rc::Rc;

const INF: f64 = 2.0e19;

struct Acopf {
    net: Network,
    /// Branches with a flow limit, and with an angle limit.
    limited: Vec<usize>,
    angled: Vec<usize>,
    out: Option<Point>,
}

impl Acopf {
    fn n(&self) -> usize {
        self.net.buses.len()
    }

    fn ng(&self) -> usize {
        self.net.generators.len()
    }

    fn vars(&self) -> usize {
        2 * (self.n() + self.ng())
    }

    fn rows(&self) -> usize {
        2 * self.n() + 2 * self.limited.len() + self.angled.len()
    }

    fn flows(&self, l: usize, x: &[f64]) -> [[f64; 4]; 4] {
        let (b, n) = (&self.net.branches[l], self.n());
        b.flows(x[b.from] - x[b.to], x[n + b.from], x[n + b.to])
    }

    /// Visit the Jacobian as `(row, column, value)`, always in one order.
    /// Without `x` the values mean nothing.
    fn jacobian(&self, x: Option<&[f64]>, mut put: impl FnMut(usize, usize, f64)) {
        let (n, ng) = (self.n(), self.ng());
        let zero = [[0.0; 4]; 4];
        for (l, b) in self.net.branches.iter().enumerate() {
            let o = x.map_or(zero, |x| self.flows(l, x));
            let row = [2 * b.from, 2 * b.from + 1, 2 * b.to, 2 * b.to + 1];
            for (r, o) in row.into_iter().zip(&o) {
                put(r, b.from, o[1]);
                put(r, b.to, -o[1]);
                put(r, n + b.from, o[2]);
                put(r, n + b.to, o[3]);
            }
        }
        for (i, b) in self.net.buses.iter().enumerate() {
            let v = x.map_or(0.0, |x| x[n + i]);
            put(2 * i, n + i, 2.0 * b.gs * v);
            put(2 * i + 1, n + i, -2.0 * b.bs * v);
        }
        for (i, g) in self.net.generators.iter().enumerate() {
            put(2 * g.bus, 2 * n + i, -1.0);
            put(2 * g.bus + 1, 2 * n + ng + i, -1.0);
        }
        for (k, &l) in self.limited.iter().enumerate() {
            let b = &self.net.branches[l];
            let o = x.map_or(zero, |x| self.flows(l, x));
            for end in 0..2 {
                let (p, q) = (&o[2 * end], &o[2 * end + 1]);
                let d = |j: usize| 2.0 * (p[0] * p[j] + q[0] * q[j]);
                let r = 2 * n + 2 * k + end;
                put(r, b.from, d(1));
                put(r, b.to, -d(1));
                put(r, n + b.from, d(2));
                put(r, n + b.to, d(3));
            }
        }
        for (k, &l) in self.angled.iter().enumerate() {
            let b = &self.net.branches[l];
            let r = 2 * n + 2 * self.limited.len() + k;
            put(r, b.from, 1.0);
            put(r, b.to, -1.0);
        }
    }

    /// Visit the lower triangle of the Lagrangian Hessian the same way, given
    /// `x`, the objective factor and the multipliers.
    fn hessian(&self, at: Option<(&[f64], f64, &[f64])>, mut put: impl FnMut(usize, usize, f64)) {
        let n = self.n();
        let mut limit = vec![None; self.net.branches.len()];
        for (k, &l) in self.limited.iter().enumerate() {
            limit[l] = Some(2 * n + 2 * k);
        }
        for (l, b) in self.net.branches.iter().enumerate() {
            let mut h = [[0.0; 3]; 3];
            if let Some((x, _, y)) = at {
                let o = self.flows(l, x);
                let mut w = [
                    y[2 * b.from],
                    y[2 * b.from + 1],
                    y[2 * b.to],
                    y[2 * b.to + 1],
                ];
                let mu = limit[l].map_or([0.0; 2], |r| [y[r], y[r + 1]]);
                for (k, w) in w.iter_mut().enumerate() {
                    *w += 2.0 * mu[k / 2] * o[k][0];
                }
                h = b.flow_hessian(x[b.from] - x[b.to], x[n + b.from], x[n + b.to], w);
                for (k, o) in o.iter().enumerate() {
                    for i in 0..3 {
                        for j in 0..3 {
                            h[i][j] += 2.0 * mu[k / 2] * o[i + 1] * o[j + 1];
                        }
                    }
                }
            }
            // (variable, index in h, sign) of each branch variable.
            let v = [
                (b.from, 0, 1.0),
                (b.to, 0, -1.0),
                (n + b.from, 1, 1.0),
                (n + b.to, 2, 1.0),
            ];
            for (i, &(vi, hi, si)) in v.iter().enumerate() {
                for &(vj, hj, sj) in &v[..=i] {
                    put(vi.max(vj), vi.min(vj), si * sj * h[hi][hj]);
                }
            }
        }
        for (i, b) in self.net.buses.iter().enumerate() {
            let v = at.map_or(0.0, |(_, _, y)| {
                2.0 * (b.gs * y[2 * i] - b.bs * y[2 * i + 1])
            });
            put(n + i, n + i, v);
        }
        for (i, g) in self.net.generators.iter().enumerate() {
            put(
                2 * n + i,
                2 * n + i,
                at.map_or(0.0, |(_, s, _)| 2.0 * s * g.c2),
            );
        }
    }

    fn jacobian_len(&self) -> usize {
        16 * self.net.branches.len()
            + 2 * (self.n() + self.ng())
            + 8 * self.limited.len()
            + 2 * self.angled.len()
    }

    fn hessian_len(&self) -> usize {
        10 * self.net.branches.len() + self.n() + self.ng()
    }
}

/// Fill a request from one of the visitors.
fn answer(mode: SparsityRequest<'_>, visit: impl FnOnce(&mut dyn FnMut(usize, usize, f64))) {
    let mut k = 0;
    match mode {
        SparsityRequest::Structure { irow, jcol } => visit(&mut |i, j, _| {
            irow[k] = i as Index;
            jcol[k] = j as Index;
            k += 1;
        }),
        SparsityRequest::Values { values } => visit(&mut |_, _, v| {
            values[k] = v;
            k += 1;
        }),
    }
}

impl TNLP for Acopf {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        Some(NlpInfo {
            n: self.vars() as Index,
            m: self.rows() as Index,
            nnz_jac_g: self.jacobian_len() as Index,
            nnz_h_lag: self.hessian_len() as Index,
            index_style: IndexStyle::C,
        })
    }

    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        let (n, ng) = (self.n(), self.ng());
        let mut set = |i: usize, lo: f64, hi: f64| {
            b.x_l[i] = lo.max(-INF);
            b.x_u[i] = hi.min(INF);
        };
        for (i, bus) in self.net.buses.iter().enumerate() {
            set(i, -INF, INF);
            set(n + i, bus.vmin, bus.vmax);
        }
        for i in self.net.pinned() {
            set(i, 0.0, 0.0);
        }
        for (i, g) in self.net.generators.iter().enumerate() {
            set(2 * n + i, g.pmin, g.pmax);
            set(2 * n + ng + i, g.qmin, g.qmax);
        }
        b.g_l.fill(-INF);
        for (i, bus) in self.net.buses.iter().enumerate() {
            for (r, demand) in [(2 * i, bus.pd), (2 * i + 1, bus.qd)] {
                b.g_l[r] = -demand;
                b.g_u[r] = -demand;
            }
        }
        for (k, &l) in self.limited.iter().enumerate() {
            let s = self.net.branches[l].smax;
            b.g_u[2 * n + 2 * k..][..2].fill(s * s);
        }
        for (k, &l) in self.angled.iter().enumerate() {
            let r = 2 * n + 2 * self.limited.len() + k;
            b.g_l[r] = self.net.branches[l].dmin.max(-INF);
            b.g_u[r] = self.net.branches[l].dmax.min(INF);
        }
        true
    }

    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        let (n, ng) = (self.n(), self.ng());
        sp.x[..n].fill(0.0);
        for (i, b) in self.net.buses.iter().enumerate() {
            sp.x[n + i] = 1.0f64.clamp(b.vmin, b.vmax);
        }
        for (i, g) in self.net.generators.iter().enumerate() {
            sp.x[2 * n + i] = mid(g.pmin, g.pmax);
            sp.x[2 * n + ng + i] = mid(g.qmin, g.qmax);
        }
        true
    }

    fn eval_f(&mut self, x: &[f64], _new_x: bool) -> Option<f64> {
        Some(self.net.cost(&x[2 * self.n()..]))
    }

    fn eval_grad_f(&mut self, x: &[f64], _new_x: bool, grad: &mut [f64]) -> bool {
        grad.fill(0.0);
        for (i, g) in self.net.generators.iter().enumerate() {
            let k = 2 * self.n() + i;
            grad[k] = g.c1 + 2.0 * g.c2 * x[k];
        }
        true
    }

    fn eval_g(&mut self, x: &[f64], _new_x: bool, g: &mut [f64]) -> bool {
        let (n, ng) = (self.n(), self.ng());
        for (i, b) in self.net.buses.iter().enumerate() {
            let v = x[n + i];
            g[2 * i] = b.gs * v * v;
            g[2 * i + 1] = -b.bs * v * v;
        }
        for (l, b) in self.net.branches.iter().enumerate() {
            let o = self.flows(l, x);
            g[2 * b.from] += o[0][0];
            g[2 * b.from + 1] += o[1][0];
            g[2 * b.to] += o[2][0];
            g[2 * b.to + 1] += o[3][0];
        }
        for (i, gen_) in self.net.generators.iter().enumerate() {
            g[2 * gen_.bus] -= x[2 * n + i];
            g[2 * gen_.bus + 1] -= x[2 * n + ng + i];
        }
        for (k, &l) in self.limited.iter().enumerate() {
            let o = self.flows(l, x);
            g[2 * n + 2 * k] = o[0][0] * o[0][0] + o[1][0] * o[1][0];
            g[2 * n + 2 * k + 1] = o[2][0] * o[2][0] + o[3][0] * o[3][0];
        }
        for (k, &l) in self.angled.iter().enumerate() {
            let b = &self.net.branches[l];
            g[2 * n + 2 * self.limited.len() + k] = x[b.from] - x[b.to];
        }
        true
    }

    fn eval_jac_g(&mut self, x: Option<&[f64]>, _new_x: bool, mode: SparsityRequest<'_>) -> bool {
        answer(mode, |put| self.jacobian(x, put));
        true
    }

    fn eval_h(
        &mut self,
        x: Option<&[f64]>,
        _new_x: bool,
        factor: f64,
        lambda: Option<&[f64]>,
        _new_lambda: bool,
        mode: SparsityRequest<'_>,
    ) -> bool {
        let at = x.zip(lambda).map(|(x, y)| (x, factor, y));
        answer(mode, |put| self.hessian(at, put));
        true
    }

    fn finalize_solution(&mut self, sol: Solution<'_>, _d: &IpoptData, _q: &IpoptCq) {
        let (n, ng, nl) = (self.n(), self.ng(), self.net.branches.len());
        let (x, y) = (sol.x, sol.lambda);
        let mut p = Point {
            va: x[..n].to_vec(),
            vm: x[n..2 * n].to_vec(),
            pg: x[2 * n..2 * n + ng].to_vec(),
            qg: x[2 * n + ng..].to_vec(),
            lambda_p: (0..n).map(|i| y[2 * i]).collect(),
            lambda_q: (0..n).map(|i| y[2 * i + 1]).collect(),
            mu_s: vec![[0.0; 2]; nl],
            mu_angle: vec![0.0; nl],
        };
        for (k, &l) in self.limited.iter().enumerate() {
            p.mu_s[l] = [y[2 * n + 2 * k], y[2 * n + 2 * k + 1]];
        }
        for (k, &l) in self.angled.iter().enumerate() {
            p.mu_angle[l] = y[2 * n + 2 * self.limited.len() + k];
        }
        self.out = Some(p);
    }
}

fn problem(net: &Network) -> Acopf {
    let which = |f: &dyn Fn(&crate::Branch) -> bool| {
        (0..net.branches.len())
            .filter(|&l| f(&net.branches[l]))
            .collect()
    };
    Acopf {
        limited: which(&|b| b.smax.is_finite()),
        angled: which(&|b| b.dmin.is_finite() || b.dmax.is_finite()),
        net: net.clone(),
        out: None,
    }
}

/// Solve with POUNCE at its defaults: status, iterations and final point.
pub(crate) fn solve(
    net: &Network,
) -> Result<(ApplicationReturnStatus, i32, Option<Point>), String> {
    let mut app = IpoptApplication::new();
    app.initialize().map_err(|e| e.message)?;
    app.options_mut()
        .set_integer_value("print_level", 0, true, true)
        .map_err(|e| e.message)?;
    // A bare application has no restoration phase, and large networks need it.
    let feral = feral_config_from_options(app.options());
    let mint = move || -> InnerBackendFactoryFactory {
        let feral = feral.clone();
        Box::new(move || default_backend_factory(feral.clone(), Ma57Config::default()))
    };
    let provider = make_default_restoration_factory_provider(
        RestoAlgorithmBuilder::new(),
        app.algorithm_builder_from_options(),
        mint,
    );
    app.set_restoration_factory_provider(provider);
    let nlp = Rc::new(RefCell::new(problem(net)));
    let status = app.optimize_tnlp(Rc::clone(&nlp) as Rc<RefCell<dyn TNLP>>);
    let point = nlp.borrow_mut().out.take();
    Ok((status, app.statistics().iteration_count, point))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::type_complexity)]
mod tests {
    use super::*;

    /// Derivatives against central differences, at a point with every kind of
    /// constraint present and all multipliers nonzero.
    #[test]
    fn derivatives_match_finite_differences() {
        let text = include_str!("../tests/data/pglib_opf_case5_pjm.m");
        let mut net = Network::from_matpower("case5", text).unwrap();
        net.buses[1].gs = 0.3;
        net.buses[2].bs = -0.2;
        net.generators[0].c2 = 5.0;
        // A tap and a phase shift make the two directions of a branch differ.
        net.branches[0].flow[0] = [1.1, -2.0, 0.7];
        let mut nlp = problem(&net);
        assert!(!nlp.limited.is_empty() && !nlp.angled.is_empty());
        let (n, m) = (nlp.vars(), nlp.rows());
        let x: Vec<f64> = (0..n).map(|i| 0.9 + 0.13 * (i as f64).sin()).collect();
        let y: Vec<f64> = (0..m).map(|i| 1.0 + (i as f64).cos()).collect();
        let sigma = 0.7;

        let dense = |visit: &dyn Fn(&mut dyn FnMut(usize, usize, f64)), rows: usize| {
            let mut d = vec![vec![0.0; n]; rows];
            let mut count = 0;
            visit(&mut |i, j, v| {
                d[i][j] += v;
                count += 1;
            });
            (d, count)
        };
        let (jac, nj) = dense(&|put| nlp.jacobian(Some(&x), put), m);
        let (hes, nh) = dense(&|put| nlp.hessian(Some((&x, sigma, &y)), put), n);
        assert_eq!((nj, nh), (nlp.jacobian_len(), nlp.hessian_len()));

        // Gradient of the Lagrangian from the Jacobian, for the Hessian check.
        let h = 1e-6;
        for j in 0..n {
            let shifted = |s: f64| {
                let mut z = x.clone();
                z[j] += s * h;
                z
            };
            let (up, down) = (shifted(1.0), shifted(-1.0));
            let (mut gu, mut gd) = (vec![0.0; m], vec![0.0; m]);
            nlp.eval_g(&up, true, &mut gu);
            nlp.eval_g(&down, true, &mut gd);
            for i in 0..m {
                let fd = (gu[i] - gd[i]) / (2.0 * h);
                assert!(
                    (fd - jac[i][j]).abs() < 1e-6,
                    "jac {i} {j}: {fd} {}",
                    jac[i][j]
                );
            }
            let lagrangian = |nlp: &mut Acopf, z: &[f64]| {
                let mut g = vec![0.0; n];
                nlp.eval_grad_f(z, true, &mut g);
                g.iter_mut().for_each(|v| *v *= sigma);
                nlp.jacobian(Some(z), |r, c, v| g[c] += y[r] * v);
                g
            };
            let (lu, ld) = (lagrangian(&mut nlp, &up), lagrangian(&mut nlp, &down));
            for i in j..n {
                let fd = (lu[i] - ld[i]) / (2.0 * h);
                assert!(
                    (fd - hes[i][j]).abs() < 1e-5,
                    "hess {i} {j}: {fd} {}",
                    hes[i][j]
                );
            }
        }
    }
}
