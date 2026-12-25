//! The specialized engine: a primal-dual interior point method whose Newton
//! system is condensed, by formula, to one 4x4 block per bus.
//!
//! Slacks and multipliers of the inequalities, the generator outputs and the
//! branch flows are eliminated by hand, leaving `(va, vm, lambda_p,
//! lambda_q)` at each bus on the graph of the network, for [`BlockLdl`]. There
//! is no line search and no restoration: a run that does not converge is given
//! up, and the caller turns to the general solver.

use crate::block_ldl::{Block, BlockLdl};
use crate::network::{Network, mid};
use crate::solution::Point;
use rayon::prelude::*;

/// Convergence tolerance, per unit.
const TOL: f64 = 1e-6;
/// Runs that converge have needed 130 at most; the rest is left to POUNCE.
const MAX_ITER: usize = 200;
/// Fraction of the average complementarity each step aims for. Smaller values
/// took more iterations on most of the PGLIB networks of 10,000 buses and up,
/// and 0.1 stalled on `30000_goc`.
const CENTERING: f64 = 0.5;
/// Softens each inequality's barrier term, which bounds the condensed system
/// when a slack goes to zero.
const DUAL_REG: f64 = 1e-7;
/// Added to the balance rows' diagonal, against dependent balances.
const BALANCE_REG: f64 = 1e-9;
/// Holds the pinned angles at zero.
const PIN: f64 = 1e8;
/// Fraction of the way to the boundary.
const TAU: f64 = 0.9995;
/// Limits closer than this are spread, so that an interior exists.
const MIN_WIDTH: f64 = 2e-6;

/// How a run ended.
#[derive(Debug, Clone)]
pub(crate) struct Run {
    pub iterations: usize,
    /// `Err` says why there is no point.
    pub result: Result<Point, String>,
}

/// One inequality `h <= 0` with slack `z` and multiplier `mu`.
#[derive(Debug, Clone, Copy, Default)]
struct Row {
    h: f64,
    z: f64,
    mu: f64,
    on: bool,
}

impl Row {
    fn new(on: bool, h: f64) -> Self {
        if on {
            let z = if h < -1.0 { -h } else { 1.0 };
            Self {
                h,
                z,
                mu: 1.0 / z,
                on,
            }
        } else {
            Self::default()
        }
    }

    /// Weight of `J^T J` in the condensed Hessian.
    #[inline]
    fn sigma(&self) -> f64 {
        if self.on {
            1.0 / (self.z / self.mu + DUAL_REG)
        } else {
            0.0
        }
    }

    /// Weight of `J^T` in the condensed right-hand side.
    #[inline]
    fn rho(&self, barrier: f64) -> f64 {
        if self.on {
            (self.h + barrier / self.mu) * self.sigma()
        } else {
            0.0
        }
    }

    /// Step `(dz, dmu)` for a primal step that moves `h` by `jx`.
    #[inline]
    fn step(&self, jx: f64, barrier: f64) -> (f64, f64) {
        if !self.on {
            return (0.0, 0.0);
        }
        let dmu = self.sigma() * (jx + self.h + barrier / self.mu);
        ((barrier - self.z * dmu) / self.mu - self.z, dmu)
    }
}

/// Everything a branch adds to the Newton system.
#[derive(Debug, Clone, Copy, Default)]
struct BranchTerms {
    h: [[f64; 3]; 3],
    /// Gradient of the Lagrangian and condensed inequality part, `(d, vf, vt)`.
    grad: [f64; 3],
    rho: [f64; 3],
}

struct Limits {
    lo: f64,
    hi: f64,
}

fn spread(lo: f64, hi: f64) -> Limits {
    if hi - lo < MIN_WIDTH / 2.0 {
        let m = 0.5 * (lo + hi);
        Limits {
            lo: m - MIN_WIDTH / 2.0,
            hi: m + MIN_WIDTH / 2.0,
        }
    } else {
        Limits { lo, hi }
    }
}

/// Run on `net` from the flat start.
pub(crate) fn run(net: &Network) -> Run {
    Ipm::new(net).run()
}

/// The engine with the network's structure analyzed.
struct Ipm<'a> {
    net: &'a Network,
    ldl: BlockLdl<4>,
    pins: Vec<usize>,
    vlim: Vec<Limits>,
    plim: Vec<Limits>,
    qlim: Vec<Limits>,
    /// Row scale of each squared flow limit.
    weight: Vec<f64>,
}

impl<'a> Ipm<'a> {
    fn new(net: &'a Network) -> Self {
        // Block rows are the `to` buses, block columns the `from` buses.
        let edges: Vec<_> = net.branches.iter().map(|b| (b.to, b.from)).collect();
        Self {
            ldl: BlockLdl::analyze(net.buses.len(), &edges),
            pins: net.pinned(),
            vlim: net.buses.iter().map(|b| spread(b.vmin, b.vmax)).collect(),
            plim: net
                .generators
                .iter()
                .map(|g| spread(g.pmin, g.pmax))
                .collect(),
            qlim: net
                .generators
                .iter()
                .map(|g| spread(g.qmin, g.qmax))
                .collect(),
            weight: net
                .branches
                .iter()
                .map(|b| {
                    if b.smax.is_finite() {
                        0.5 / b.smax
                    } else {
                        1.0
                    }
                })
                .collect(),
            net,
        }
    }

    fn all_flows(&self, va: &[f64], vm: &[f64]) -> Vec<[[f64; 4]; 4]> {
        self.net
            .branches
            .par_iter()
            .with_min_len(512)
            .map(|b| b.flows(va[b.from] - va[b.to], vm[b.from], vm[b.to]))
            .collect()
    }

    /// The four inequalities of each branch: two flow, two angle limits.
    fn branch_h(&self, l: usize, o: &[[f64; 4]; 4], d: f64) -> [f64; 4] {
        let (b, w) = (&self.net.branches[l], self.weight[l]);
        let s2 = b.smax * b.smax;
        [
            w * (o[0][0] * o[0][0] + o[1][0] * o[1][0] - s2),
            w * (o[2][0] * o[2][0] + o[3][0] * o[3][0] - s2),
            d - b.dmax,
            b.dmin - d,
        ]
    }

    fn run(&mut self) -> Run {
        let net = self.net;
        let (n, ng, nl) = (net.buses.len(), net.generators.len(), net.branches.len());
        let scale = net.cost_scale();
        let mut p = Point {
            va: vec![0.0; n],
            vm: self.vlim.iter().map(|v| 1.0f64.clamp(v.lo, v.hi)).collect(),
            pg: self.plim.iter().map(|l| mid(l.lo, l.hi)).collect(),
            qg: self.qlim.iter().map(|l| mid(l.lo, l.hi)).collect(),
            lambda_p: vec![0.0; n],
            lambda_q: vec![0.0; n],
            mu_s: Vec::new(),
            mu_angle: Vec::new(),
        };
        let mut flows = self.all_flows(&p.va, &p.vm);
        // Row layout: four per branch, upper and lower voltage per bus, then
        // upper and lower P and Q per generator.
        let mut rb: Vec<[Row; 4]> = (0..nl)
            .map(|l| {
                let b = &net.branches[l];
                let h = self.branch_h(l, &flows[l], p.va[b.from] - p.va[b.to]);
                let on = [b.smax, b.smax, b.dmax, b.dmin].map(f64::is_finite);
                std::array::from_fn(|k| Row::new(on[k], h[k]))
            })
            .collect();
        let pair = |x: f64, l: &Limits| {
            [
                Row::new(l.hi.is_finite(), x - l.hi),
                Row::new(l.lo.is_finite(), l.lo - x),
            ]
        };
        let mut rv: Vec<[Row; 2]> =
            p.vm.iter()
                .zip(&self.vlim)
                .map(|(v, l)| pair(*v, l))
                .collect();
        let mut rp: Vec<[Row; 2]> =
            p.pg.iter()
                .zip(&self.plim)
                .map(|(v, l)| pair(*v, l))
                .collect();
        let mut rq: Vec<[Row; 2]> =
            p.qg.iter()
                .zip(&self.qlim)
                .map(|(v, l)| pair(*v, l))
                .collect();
        let active = (rb.iter().flatten())
            .chain(rv.iter().chain(&rp).chain(&rq).flatten())
            .filter(|r| r.on)
            .count()
            .max(1) as f64;

        let mut barrier = 1.0;
        let mut last_shift = 0.0f64;
        let mut diag: Vec<Block<4>> = vec![[[0.0; 4]; 4]; n];
        for iterations in 0..=MAX_ITER {
            let give_up = |why: &str| Run {
                iterations,
                result: Err(why.to_string()),
            };
            let terms: Vec<BranchTerms> = (0..nl)
                .into_par_iter()
                .with_min_len(256)
                .map(|l| self.branch_terms(l, &p, &flows[l], &rb[l], barrier))
                .collect();
            let off: Vec<Block<4>> = terms
                .par_iter()
                .zip(&flows)
                .with_min_len(1024)
                .map(|(t, o)| {
                    let h = &t.h;
                    [
                        [-h[0][0], -h[0][1], -o[0][1], -o[1][1]],
                        [h[0][2], h[1][2], o[0][3], o[1][3]],
                        [o[2][1], o[2][2], 0.0, 0.0],
                        [o[3][1], o[3][2], 0.0, 0.0],
                    ]
                })
                .collect();

            // Buses. `balance` is the violation, `grad` the gradient of the
            // Lagrangian in (va, vm), `rhs` the condensed right-hand side.
            let mut rhs = vec![[0.0; 4]; n];
            let mut grad = vec![[0.0; 2]; n];
            let mut balance = vec![[0.0; 2]; n];
            for (i, b) in net.buses.iter().enumerate() {
                let (v, lp, lq) = (p.vm[i], p.lambda_p[i], p.lambda_q[i]);
                balance[i] = [b.pd + b.gs * v * v, b.qd - b.bs * v * v];
                let shunt = 2.0 * (b.gs * lp - b.bs * lq);
                let [hi, lo] = &rv[i];
                let d = &mut diag[i];
                *d = [[0.0; 4]; 4];
                d[1][1] = shunt + hi.sigma() + lo.sigma();
                d[2][1] = 2.0 * b.gs * v;
                d[3][1] = -2.0 * b.bs * v;
                d[2][2] = -BALANCE_REG;
                d[3][3] = -BALANCE_REG;
                grad[i][1] = shunt * v + hi.mu - lo.mu;
                rhs[i][1] = lo.rho(barrier) - hi.rho(barrier);
            }
            for ((b, o), t) in net.branches.iter().zip(&flows).zip(&terms) {
                let (f, e) = (b.from, b.to);
                let d = &mut diag[f];
                d[0][0] += t.h[0][0];
                d[1][0] += t.h[0][1];
                d[1][1] += t.h[1][1];
                for k in 0..2 {
                    d[2 + k][0] += o[k][1];
                    d[2 + k][1] += o[k][2];
                    balance[f][k] += o[k][0];
                }
                let d = &mut diag[e];
                d[0][0] += t.h[0][0];
                d[1][0] -= t.h[0][2];
                d[1][1] += t.h[2][2];
                for k in 0..2 {
                    d[2 + k][0] -= o[2 + k][1];
                    d[2 + k][1] += o[2 + k][3];
                    balance[e][k] += o[2 + k][0];
                }
                grad[f][0] += t.grad[0];
                grad[e][0] -= t.grad[0];
                grad[f][1] += t.grad[1];
                grad[e][1] += t.grad[2];
                rhs[f][0] -= t.rho[0];
                rhs[e][0] += t.rho[0];
                rhs[f][1] -= t.rho[1];
                rhs[e][1] -= t.rho[2];
            }

            // Generators, each condensed onto its bus: (1/M, N) per output.
            let mut stationarity = 0.0f64;
            let mut gens = Vec::with_capacity(ng);
            for (i, g) in net.generators.iter().enumerate() {
                balance[g.bus][0] -= p.pg[i];
                balance[g.bus][1] -= p.qg[i];
                let mut condensed = [[0.0; 2]; 2];
                let slopes = [scale * (g.c1 + 2.0 * g.c2 * p.pg[i]), 0.0];
                let curves = [scale * 2.0 * g.c2, 0.0];
                let lambda = [p.lambda_p[g.bus], p.lambda_q[g.bus]];
                for (k, [hi, lo]) in [&rp[i], &rq[i]].into_iter().enumerate() {
                    let r = slopes[k] - lambda[k] + hi.mu - lo.mu;
                    stationarity = stationarity.max(r.abs());
                    let m = curves[k] + hi.sigma() + lo.sigma() + 1e-10;
                    if m <= 0.0 {
                        return give_up("a generator cost is concave");
                    }
                    let big_n = r + hi.rho(barrier) - lo.rho(barrier);
                    diag[g.bus][2 + k][2 + k] -= 1.0 / m;
                    rhs[g.bus][2 + k] -= big_n / m;
                    condensed[k] = [1.0 / m, big_n];
                }
                gens.push(condensed);
            }
            for i in 0..n {
                rhs[i][0] -= grad[i][0];
                rhs[i][1] -= grad[i][1];
                rhs[i][2] -= balance[i][0];
                rhs[i][3] -= balance[i][1];
            }
            for &i in &self.pins {
                grad[i][0] = 0.0;
                diag[i][0][0] += PIN;
            }

            // Convergence.
            let rows = || {
                (rb.iter().flatten())
                    .chain(rv.iter().chain(&rp).chain(&rq).flatten())
                    .filter(|r| r.on)
            };
            let largest = |m: f64, v: f64| m.max(v.abs());
            let mut feasibility = balance.iter().flatten().copied().fold(0.0, largest);
            let (mut complementarity, mut multiplier) = (0.0f64, 1.0f64);
            for r in rows() {
                feasibility = feasibility.max(r.h);
                complementarity = complementarity.max(r.z * r.mu);
                multiplier = multiplier.max(r.mu);
            }
            stationarity = grad.iter().flatten().copied().fold(stationarity, largest);
            multiplier = (p.lambda_p.iter().chain(&p.lambda_q))
                .copied()
                .fold(multiplier, largest);
            // `max` drops a NaN, so the sum is what catches one.
            let sum: f64 = balance.iter().chain(&grad).flatten().sum::<f64>() + barrier;
            if !(sum.is_finite() && feasibility < 1e12) {
                return give_up("diverged");
            }
            if iterations > 0
                && feasibility < TOL
                && stationarity < 10.0 * TOL * (multiplier / 100.0).max(1.0)
                && complementarity < TOL
            {
                for v in p.lambda_p.iter_mut().chain(&mut p.lambda_q) {
                    *v /= scale;
                }
                p.mu_s = rb
                    .iter()
                    .zip(&self.weight)
                    .map(|(r, w)| [r[0].mu * w / scale, r[1].mu * w / scale])
                    .collect();
                p.mu_angle = rb.iter().map(|r| (r[2].mu - r[3].mu) / scale).collect();
                return Run {
                    iterations,
                    result: Ok(p),
                };
            }
            if iterations == MAX_ITER {
                return give_up("iteration limit");
            }

            // Factor, shifting the primal diagonal until the inertia is that
            // of a minimum: two negative directions per bus.
            let mut shift = 0.0;
            for trial in 0.. {
                if self.ldl.factor(&diag, &off) == Ok(2 * n) {
                    break;
                }
                if trial == 25 {
                    return give_up("no usable factorization");
                }
                let next = if shift == 0.0 {
                    if last_shift == 0.0 {
                        1e-2
                    } else {
                        (last_shift / 3.0).max(1e-8)
                    }
                } else {
                    shift * if last_shift == 0.0 { 20.0 } else { 5.0 }
                };
                for d in &mut diag {
                    d[0][0] += next - shift;
                    d[1][1] += next - shift;
                }
                shift = next;
            }
            last_shift = shift;
            self.ldl.solve(&mut rhs);
            let dx = rhs;

            // Recover what was condensed, and the longest steps that keep
            // slacks and multipliers positive.
            let step = |r: &Row, jx: f64, a: &mut [f64; 2]| {
                let (dz, dmu) = r.step(jx, barrier);
                if dz < 0.0 {
                    a[0] = a[0].min(-TAU * r.z / dz);
                }
                if dmu < 0.0 {
                    a[1] = a[1].min(-TAU * r.mu / dmu);
                }
                (dz, dmu)
            };
            let mut a = [1.0f64; 2];
            let db: Vec<[(f64, f64); 4]> = (0..nl)
                .map(|l| {
                    let (b, o, w) = (&net.branches[l], &flows[l], 2.0 * self.weight[l]);
                    let (f, t) = (&dx[b.from], &dx[b.to]);
                    let d = f[0] - t[0];
                    let k: [f64; 4] =
                        std::array::from_fn(|k| o[k][1] * d + o[k][2] * f[1] + o[k][3] * t[1]);
                    let jx = [
                        w * (o[0][0] * k[0] + o[1][0] * k[1]),
                        w * (o[2][0] * k[2] + o[3][0] * k[3]),
                        d,
                        -d,
                    ];
                    std::array::from_fn(|k| step(&rb[l][k], jx[k], &mut a))
                })
                .collect();
            let mut simple =
                |r: &[Row; 2], d: f64| [step(&r[0], d, &mut a), step(&r[1], -d, &mut a)];
            let dv: Vec<_> = rv.iter().zip(&dx).map(|(r, d)| simple(r, d[1])).collect();
            let dg: Vec<[f64; 2]> = net
                .generators
                .iter()
                .zip(&gens)
                .map(|(g, c)| std::array::from_fn(|k| (dx[g.bus][2 + k] - c[k][1]) * c[k][0]))
                .collect();
            let dp: Vec<_> = rp.iter().zip(&dg).map(|(r, d)| simple(r, d[0])).collect();
            let dq: Vec<_> = rq.iter().zip(&dg).map(|(r, d)| simple(r, d[1])).collect();
            // In place of a line search: no wild moves in angle or voltage.
            let move_ = dx
                .iter()
                .fold(0.0f64, |m, d| m.max(d[0].abs()).max(2.0 * d[1].abs()));
            if a[0] * move_ > 5.0 {
                a[0] = 5.0 / move_;
            }

            let [ap, ad] = a;
            for (i, d) in dx.iter().enumerate() {
                p.va[i] += ap * d[0];
                p.vm[i] += ap * d[1];
                p.lambda_p[i] += ad * d[2];
                p.lambda_q[i] += ad * d[3];
            }
            for (i, d) in dg.iter().enumerate() {
                p.pg[i] += ap * d[0];
                p.qg[i] += ap * d[1];
            }
            flows = self.all_flows(&p.va, &p.vm);
            let mut total = 0.0;
            let mut advance = |r: &mut Row, (dz, dmu): (f64, f64), h: f64| {
                if r.on {
                    r.z += ap * dz;
                    r.mu += ad * dmu;
                    r.h = h;
                    total += r.z * r.mu;
                }
            };
            for l in 0..nl {
                let b = &net.branches[l];
                let h = self.branch_h(l, &flows[l], p.va[b.from] - p.va[b.to]);
                for k in 0..4 {
                    advance(&mut rb[l][k], db[l][k], h[k]);
                }
            }
            for (rows, steps, x, limits) in [
                (&mut rv, &dv, &p.vm, &self.vlim),
                (&mut rp, &dp, &p.pg, &self.plim),
                (&mut rq, &dq, &p.qg, &self.qlim),
            ] {
                for (((r, d), x), l) in rows.iter_mut().zip(steps).zip(x).zip(limits) {
                    advance(&mut r[0], d[0], x - l.hi);
                    advance(&mut r[1], d[1], l.lo - x);
                }
            }
            barrier = (CENTERING * total / active).max(0.1 * TOL);
        }
        unreachable!("the last iteration returns")
    }

    fn branch_terms(
        &self,
        l: usize,
        p: &Point,
        o: &[[f64; 4]; 4],
        rows: &[Row; 4],
        barrier: f64,
    ) -> BranchTerms {
        let b = &self.net.branches[l];
        let (f, t) = (b.from, b.to);
        let w2 = 2.0 * self.weight[l];
        let lambda = [p.lambda_p[f], p.lambda_q[f], p.lambda_p[t], p.lambda_q[t]];
        // The flow limits add their multipliers to those of the balances.
        let weight: [f64; 4] = std::array::from_fn(|k| lambda[k] + w2 * rows[k / 2].mu * o[k][0]);
        let mut h = b.flow_hessian(p.va[f] - p.va[t], p.vm[f], p.vm[t], weight);
        let mut grad: [f64; 3] =
            std::array::from_fn(|j| (0..4).map(|k| weight[k] * o[k][j + 1]).sum::<f64>());
        let mut rho = [0.0; 3];
        for (end, r) in rows[..2].iter().enumerate() {
            if !r.on {
                continue;
            }
            let (p, q) = (&o[2 * end], &o[2 * end + 1]);
            let jac: [f64; 3] = std::array::from_fn(|j| w2 * (p[0] * p[j + 1] + q[0] * q[j + 1]));
            let (sigma, r_rho) = (r.sigma(), r.rho(barrier));
            for i in 0..3 {
                rho[i] += jac[i] * r_rho;
                for j in 0..3 {
                    h[i][j] += w2 * r.mu * (p[i + 1] * p[j + 1] + q[i + 1] * q[j + 1])
                        + sigma * jac[i] * jac[j];
                }
            }
        }
        let [_, _, hi, lo] = rows;
        h[0][0] += hi.sigma() + lo.sigma();
        rho[0] += hi.rho(barrier) - lo.rho(barrier);
        grad[0] += hi.mu - lo.mu;
        BranchTerms { h, grad, rho }
    }
}
