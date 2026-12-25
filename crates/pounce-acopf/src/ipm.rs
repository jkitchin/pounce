//! The specialized engine: a primal-dual interior point method whose Newton
//! system is condensed, by formula, to one 4x4 block per bus.
//!
//! Slacks and multipliers of the inequalities, the generator outputs and the
//! branch flows are eliminated by hand, leaving `(va, vm, lambda_p,
//! lambda_q)` at each bus on the graph of the network, for [`BlockLdl`]. Each
//! factorization serves a predictor and a corrector step (Mehrotra). There
//! is no line search and no restoration: a run that does not converge is given
//! up, and the caller turns to the general solver.

use crate::block_ldl::{Block, BlockLdl};
use crate::network::{Network, mid};
use crate::solution::Point;
use rayon::prelude::*;

/// Convergence tolerance, per unit.
const TOL: f64 = 1e-6;
/// Runs that converge have needed 70 at most; the rest is left to POUNCE.
const MAX_ITER: usize = 120;
/// The same for a run from an earlier solution. Few that converge need more, and
/// the flat start comes next.
const MAX_WARM_ITER: usize = 40;
/// Fraction of the average complementarity to aim for when the corrector is
/// not used. With 0.1 `30000_goc` stalled.
const CENTERING: f64 = 0.5;
/// The corrector's second-order terms, at most this many times the target.
/// Without a limit three of the PGLIB networks tried were lost.
const CORRECTOR_LIMIT: f64 = 10.0;
/// A corrected step shorter than this is given up for a centered one.
const SHORT_STEP: f64 = 0.1;
/// Softens each inequality's barrier term, which bounds the condensed system
/// when a slack goes to zero.
const DUAL_REG: f64 = 1e-7;
/// Added to the balance rows' diagonal, against dependent balances.
const BALANCE_REG: f64 = 1e-9;
/// An earlier solution starts at complementarity 1, as the flat start does, when
/// its power imbalance is this fraction of the load, and nearer its limits when
/// it fits better.
const FULL_MISMATCH: f64 = 0.1;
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

    /// Replace slack and multiplier by the one pair with product `barrier` and
    /// the same difference. What was at its limit stays near it, and neither
    /// of the two is left at zero.
    fn back_off(&mut self, barrier: f64) {
        if !self.on {
            return;
        }
        let t = self.z - self.mu;
        let larger = 0.5 * (t.hypot(2.0 * barrier.sqrt()) + t.abs());
        (self.z, self.mu) = if t > 0.0 {
            (larger, barrier / larger)
        } else {
            (barrier / larger, larger)
        };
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

/// The longest primal and dual steps, 1 at most, that keep every slack and
/// multiplier positive.
fn longest<const N: usize>(rows: &[[Row; N]], steps: &[[RowStep; N]]) -> [f64; 2] {
    let mut a = [1.0f64; 2];
    for (r, (dz, dmu)) in rows.iter().flatten().zip(steps.iter().flatten()) {
        if *dz < 0.0 {
            a[0] = a[0].min(-TAU * r.z / dz);
        }
        if *dmu < 0.0 {
            a[1] = a[1].min(-TAU * r.mu / dmu);
        }
    }
    a
}

/// A step of slack and multiplier.
type RowStep = (f64, f64);

/// Every inequality: four per branch (flow at both ends, angle from above and
/// below), and an upper and a lower limit per voltage and generator output.
struct Rows {
    branch: Vec<[Row; 4]>,
    voltage: Vec<[Row; 2]>,
    p: Vec<[Row; 2]>,
    q: Vec<[Row; 2]>,
}

/// A step of everything.
struct Steps {
    /// `(va, vm, lambda_p, lambda_q)` at each bus.
    bus: Vec<[f64; 4]>,
    /// `(pg, qg)` of each generator.
    generator: Vec<[f64; 2]>,
    /// Of the [`Rows`].
    branch: Vec<[RowStep; 4]>,
    voltage: Vec<[RowStep; 2]>,
    p: Vec<[RowStep; 2]>,
    q: Vec<[RowStep; 2]>,
}

impl Rows {
    fn active(&self) -> impl Iterator<Item = &Row> {
        let pairs = self.voltage.iter().chain(&self.p).chain(&self.q);
        (self.branch.iter().flatten())
            .chain(pairs.flatten())
            .filter(|r| r.on)
    }

    /// [`longest`] over all rows.
    fn longest(&self, s: &Steps) -> [f64; 2] {
        (self.branch.par_chunks(CHUNK))
            .zip(s.branch.par_chunks(CHUNK))
            .map(|(r, d)| longest(r, d))
            .collect::<Vec<_>>()
            .into_iter()
            .chain([
                longest(&self.voltage, &s.voltage),
                longest(&self.p, &s.p),
                longest(&self.q, &s.q),
            ])
            .fold([1.0; 2], |a, b| [a[0].min(b[0]), a[1].min(b[1])])
    }

    /// Sum of slack times multiplier after steps of lengths `a`.
    fn total_after(&self, s: &Steps, a: [f64; 2]) -> f64 {
        fn total<const N: usize>(r: &[[Row; N]], s: &[[RowStep; N]], a: [f64; 2]) -> f64 {
            (r.iter().flatten().zip(s.iter().flatten()))
                .map(|(r, d)| (r.z + a[0] * d.0) * (r.mu + a[1] * d.1))
                .sum()
        }
        (self.branch.par_chunks(CHUNK))
            .zip(s.branch.par_chunks(CHUNK))
            .map(|(r, d)| total(r, d, a))
            .collect::<Vec<_>>()
            .iter()
            .sum::<f64>()
            + total(&self.voltage, &s.voltage, a)
            + total(&self.p, &s.p, a)
            + total(&self.q, &s.q, a)
    }
}

/// What a step is computed from.
struct Iterate<'a> {
    flows: &'a [[[f64; 4]; 4]],
    rows: &'a Rows,
    grad: &'a [[f64; 2]],
    balance: &'a [[f64; 2]],
    /// Per generator output: inverse Hessian and gradient.
    gens: &'a [[[f64; 2]; 2]],
}

/// Everything a branch adds to the Newton system.
#[derive(Debug, Clone, Copy, Default)]
struct BranchTerms {
    h: [[f64; 3]; 3],
    /// Gradient of the Lagrangian in `(d, vf, vt)`.
    grad: [f64; 3],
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

/// Run on `net` from `start`, or from the flat start without one.
pub(crate) fn run(net: &Network, start: Option<&Point>) -> Run {
    // On a worker thread, so that the many short parallel loops start fast.
    rayon::scope(|_| {
        // Block rows are the `to` buses, block columns the `from` buses.
        let edges: Vec<_> = net.branches.iter().map(|b| (b.to, b.from)).collect();
        let mut ldl = BlockLdl::analyze(net.buses.len(), &edges);
        let (buses, branches) = ldl.renumber();
        let order = Order::new(net, buses, branches);
        let sorted = order.apply(net);
        let mut run = Ipm::new(&sorted, ldl, order.new_buses(&net.pinned()))
            .run(start.map(|p| order.sort(p)));
        run.result = run.result.map(|p| order.restore(&p));
        run
    })
}

/// The network in the order the factorization visits it, which keeps what is
/// used together in cache. Each list holds old positions.
struct Order {
    buses: Vec<usize>,
    generators: Vec<usize>,
    branches: Vec<usize>,
    /// New position of each old bus.
    bus: Vec<usize>,
}

impl Order {
    fn new(net: &Network, buses: Vec<usize>, branches: Vec<usize>) -> Self {
        let mut bus = vec![0; buses.len()];
        for (i, &b) in buses.iter().enumerate() {
            bus[b] = i;
        }
        let mut generators: Vec<usize> = (0..net.generators.len()).collect();
        generators.sort_by_key(|&g| bus[net.generators[g].bus]);
        Self {
            buses,
            generators,
            branches,
            bus,
        }
    }

    fn new_buses(&self, old: &[usize]) -> Vec<usize> {
        old.iter().map(|&b| self.bus[b]).collect()
    }

    fn apply(&self, net: &Network) -> Network {
        let generator = |&g: &usize| {
            let mut g = net.generators[g].clone();
            g.bus = self.bus[g.bus];
            g
        };
        let branch = |&l: &usize| {
            let mut b = net.branches[l].clone();
            (b.from, b.to) = (self.bus[b.from], self.bus[b.to]);
            b
        };
        Network {
            name: net.name.clone(),
            base_mva: net.base_mva,
            buses: self.buses.iter().map(|&b| net.buses[b].clone()).collect(),
            generators: self.generators.iter().map(generator).collect(),
            branches: self.branches.iter().map(branch).collect(),
        }
    }

    fn sort(&self, p: &Point) -> Point {
        fn get<T: Copy>(v: &[T], old: &[usize]) -> Vec<T> {
            old.iter().map(|&i| v[i]).collect()
        }
        Point {
            va: get(&p.va, &self.buses),
            vm: get(&p.vm, &self.buses),
            pg: get(&p.pg, &self.generators),
            qg: get(&p.qg, &self.generators),
            lambda_p: get(&p.lambda_p, &self.buses),
            lambda_q: get(&p.lambda_q, &self.buses),
            mu_s: get(&p.mu_s, &self.branches),
            mu_angle: get(&p.mu_angle, &self.branches),
        }
    }

    fn restore(&self, p: &Point) -> Point {
        fn put<T: Copy + Default>(v: &[T], old: &[usize]) -> Vec<T> {
            let mut out = vec![T::default(); v.len()];
            for (v, &i) in v.iter().zip(old) {
                out[i] = *v;
            }
            out
        }
        Point {
            va: put(&p.va, &self.buses),
            vm: put(&p.vm, &self.buses),
            pg: put(&p.pg, &self.generators),
            qg: put(&p.qg, &self.generators),
            lambda_p: put(&p.lambda_p, &self.buses),
            lambda_q: put(&p.lambda_q, &self.buses),
            mu_s: put(&p.mu_s, &self.branches),
            mu_angle: put(&p.mu_angle, &self.branches),
        }
    }
}

/// Items per task in the parallel loops. Sums are taken over blocks of this
/// fixed size, so that results do not depend on how threads share the work.
const CHUNK: usize = 512;

/// The engine with the network's structure analyzed.
struct Ipm<'a> {
    net: &'a Network,
    ldl: BlockLdl<4>,
    pins: Vec<usize>,
    /// The branch ends at each bus, as twice the branch plus 0 for `from` and 1
    /// for `to`: those of bus `i` are `ends[at[i]..at[i + 1]]`.
    ends: Vec<usize>,
    at: Vec<usize>,
    vlim: Vec<Limits>,
    plim: Vec<Limits>,
    qlim: Vec<Limits>,
    /// Row scale of each squared flow limit.
    weight: Vec<f64>,
}

impl<'a> Ipm<'a> {
    fn new(net: &'a Network, ldl: BlockLdl<4>, pins: Vec<usize>) -> Self {
        let bus = |e: usize| {
            let b = &net.branches[e / 2];
            if e.is_multiple_of(2) { b.from } else { b.to }
        };
        let mut ends: Vec<usize> = (0..2 * net.branches.len()).collect();
        ends.sort_by_key(|&e| bus(e));
        let at = (0..=net.buses.len())
            .map(|i| ends.partition_point(|&e| bus(e) < i))
            .collect();
        Self {
            ldl,
            pins,
            ends,
            at,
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
            .with_min_len(CHUNK)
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

    /// Solve for the step that brings every complementarity product to
    /// `barrier`, less the products of the steps `first`.
    fn direction(&mut self, it: &Iterate<'_>, barrier: f64, first: Option<&Steps>) -> Steps {
        let (net, rows) = (self.net, it.rows);
        let limit = CORRECTOR_LIMIT * barrier;
        let aim = |step: Option<RowStep>| {
            barrier - step.map_or(0.0, |(dz, dmu)| (dz * dmu).clamp(-limit, limit))
        };
        let of_branch = |l: usize, k: usize| aim(first.map(|s| s.branch[l][k]));
        let of_voltage = |i: usize, k: usize| aim(first.map(|s| s.voltage[i][k]));
        let of_output = |i: usize, output: usize, k: usize| {
            aim(first.map(|s| if output == 0 { s.p[i][k] } else { s.q[i][k] }))
        };

        // What the inequalities add to the gradient, in (d, vf, vt).
        let rho: Vec<[f64; 3]> = (0..net.branches.len())
            .into_par_iter()
            .with_min_len(CHUNK)
            .map(|l| {
                let (o, w) = (&it.flows[l], 2.0 * self.weight[l]);
                let r: [f64; 4] = std::array::from_fn(|k| rows.branch[l][k].rho(of_branch(l, k)));
                let mut rho = std::array::from_fn(|j| {
                    let slope = |k: usize| o[k][0] * o[k][j + 1];
                    w * (r[0] * (slope(0) + slope(1)) + r[1] * (slope(2) + slope(3)))
                });
                rho[0] += r[2] - r[3];
                rho
            })
            .collect();
        let mut bus: Vec<[f64; 4]> = (0..net.buses.len())
            .into_par_iter()
            .with_min_len(CHUNK)
            .map(|i| {
                let [hi, lo] = &rows.voltage[i];
                let ([ga, gv], [bp, bq]) = (it.grad[i], it.balance[i]);
                let limits = hi.rho(of_voltage(i, 0)) - lo.rho(of_voltage(i, 1));
                let mut rhs = [-ga, -gv - limits, -bp, -bq];
                for &e in &self.ends[self.at[i]..self.at[i + 1]] {
                    let (rho, end) = (&rho[e / 2], e % 2);
                    rhs[0] -= [1.0, -1.0][end] * rho[0];
                    rhs[1] -= rho[1 + end];
                }
                rhs
            })
            .collect();
        let gradient: Vec<[f64; 2]> = (net.generators.iter().enumerate())
            .map(|(i, g)| {
                std::array::from_fn(|k| {
                    let [hi, lo] = if k == 0 { &rows.p[i] } else { &rows.q[i] };
                    let [inverse, gradient] = it.gens[i][k];
                    let all = gradient + hi.rho(of_output(i, k, 0)) - lo.rho(of_output(i, k, 1));
                    bus[g.bus][2 + k] -= inverse * all;
                    all
                })
            })
            .collect();
        self.ldl.solve(&mut bus);

        // Recover what was condensed.
        let branch = (0..net.branches.len())
            .into_par_iter()
            .with_min_len(CHUNK)
            .map(|l| {
                let (b, o, w) = (&net.branches[l], &it.flows[l], 2.0 * self.weight[l]);
                let (f, t) = (&bus[b.from], &bus[b.to]);
                let d = f[0] - t[0];
                let k: [f64; 4] =
                    std::array::from_fn(|k| o[k][1] * d + o[k][2] * f[1] + o[k][3] * t[1]);
                let jx = [
                    w * (o[0][0] * k[0] + o[1][0] * k[1]),
                    w * (o[2][0] * k[2] + o[3][0] * k[3]),
                    d,
                    -d,
                ];
                std::array::from_fn(|k| rows.branch[l][k].step(jx[k], of_branch(l, k)))
            })
            .collect();
        let generator: Vec<[f64; 2]> = (net.generators.iter().zip(&gradient).zip(it.gens))
            .map(|((g, all), c)| std::array::from_fn(|k| (bus[g.bus][2 + k] - all[k]) * c[k][0]))
            .collect();
        let pair =
            |r: &[Row; 2], d: f64, aim: [f64; 2]| [r[0].step(d, aim[0]), r[1].step(-d, aim[1])];
        let output = |rows: &[[Row; 2]], k: usize| {
            (rows.iter().zip(&generator).enumerate())
                .map(|(i, (r, d))| pair(r, d[k], [of_output(i, k, 0), of_output(i, k, 1)]))
                .collect()
        };
        Steps {
            branch,
            voltage: (rows.voltage.iter().zip(&bus).enumerate())
                .map(|(i, (r, d))| pair(r, d[1], [of_voltage(i, 0), of_voltage(i, 1)]))
                .collect(),
            p: output(&rows.p, 0),
            q: output(&rows.q, 1),
            bus,
            generator,
        }
    }

    /// The flat start: every inequality at complementarity 1.
    fn flat(&self) -> (Point, Rows) {
        let net = self.net;
        let n = net.buses.len();
        let middle = |l: &Limits| mid(l.lo, l.hi);
        let p = Point {
            va: vec![0.0; n],
            vm: self.vlim.iter().map(|v| 1.0f64.clamp(v.lo, v.hi)).collect(),
            pg: self.plim.iter().map(middle).collect(),
            qg: self.qlim.iter().map(middle).collect(),
            lambda_p: vec![0.0; n],
            lambda_q: vec![0.0; n],
            mu_s: Vec::new(),
            mu_angle: Vec::new(),
        };
        let pair = |(x, l): (&f64, &Limits)| {
            [
                Row::new(l.hi.is_finite(), x - l.hi),
                Row::new(l.lo.is_finite(), l.lo - x),
            ]
        };
        let rows = Rows {
            branch: self.branch_rows(&p, |_, on, h| {
                std::array::from_fn(|k| Row::new(on[k], h[k]))
            }),
            voltage: p.vm.iter().zip(&self.vlim).map(pair).collect(),
            p: p.pg.iter().zip(&self.plim).map(pair).collect(),
            q: p.qg.iter().zip(&self.qlim).map(pair).collect(),
        };
        (p, rows)
    }

    fn branch_rows(
        &self,
        p: &Point,
        row: impl Fn(usize, [bool; 4], [f64; 4]) -> [Row; 4],
    ) -> Vec<[Row; 4]> {
        let flows = self.all_flows(&p.va, &p.vm);
        (self.net.branches.iter().zip(&flows).enumerate())
            .map(|(l, (b, o))| {
                let on = [b.smax, b.smax, b.dmax, b.dmin].map(f64::is_finite);
                row(l, on, self.branch_h(l, o, p.va[b.from] - p.va[b.to]))
            })
            .collect()
    }

    /// Shift the angles so that those pinned are zero. The pins of an earlier
    /// solution may have been others.
    fn shift_to_pins(&self, va: &mut [f64]) {
        let mut shift = vec![None; va.len()];
        let mut reached = self.pins.clone();
        for &i in &self.pins {
            shift[i] = Some(va[i]);
        }
        while let Some(i) = reached.pop() {
            for &e in &self.ends[self.at[i]..self.at[i + 1]] {
                let b = &self.net.branches[e / 2];
                let other = b.from + b.to - i;
                if shift[other].is_none() {
                    shift[other] = shift[i];
                    reached.push(other);
                }
            }
        }
        for (v, s) in va.iter_mut().zip(shift) {
            *v -= s.unwrap_or(0.0);
        }
    }

    /// Start from an earlier solution, brought into the limits, with every
    /// inequality at the complementarity returned. The multipliers a
    /// [`Point`] leaves out follow from stationarity.
    fn warm(&self, mut p: Point) -> (Point, Rows, f64) {
        let net = self.net;
        let scale = net.cost_scale();
        for (x, limits) in [
            (&mut p.vm, &self.vlim),
            (&mut p.pg, &self.plim),
            (&mut p.qg, &self.qlim),
        ] {
            for (x, l) in x.iter_mut().zip(limits) {
                *x = x.clamp(l.lo, l.hi);
            }
        }
        for v in p.lambda_p.iter_mut().chain(&mut p.lambda_q) {
            *v *= scale;
        }
        self.shift_to_pins(&mut p.va);
        // Values and multipliers as they are, not yet positive.
        let raw = |on: bool, h: f64, mu: f64| {
            let (z, mu) = (-h, mu.max(0.0));
            if on {
                Row { h, z, mu, on }
            } else {
                Row::default()
            }
        };
        let branch = self.branch_rows(&p, |l, on, h| {
            let ([sf, st], angle) = (p.mu_s[l], p.mu_angle[l] * scale);
            let s = scale / self.weight[l];
            let mu = [sf * s, st * s, angle, -angle];
            std::array::from_fn(|k| raw(on[k], h[k], mu[k]))
        });
        // What the bus balances and the slope of the Lagrangian in the
        // voltages come to. A slope is what the variable's limits must cancel.
        let mut balance = vec![[0.0; 2]; net.buses.len()];
        let mut slope = vec![0.0; net.buses.len()];
        for (i, b) in net.buses.iter().enumerate() {
            let v = p.vm[i];
            balance[i] = [b.pd + b.gs * v * v, b.qd - b.bs * v * v];
            slope[i] = 2.0 * v * (b.gs * p.lambda_p[i] - b.bs * p.lambda_q[i]);
        }
        for (l, b) in net.branches.iter().enumerate() {
            let o = b.flows(p.va[b.from] - p.va[b.to], p.vm[b.from], p.vm[b.to]);
            let t = self.branch_terms(l, &p, &o, &branch[l]);
            slope[b.from] += t.grad[1];
            slope[b.to] += t.grad[2];
            for k in 0..2 {
                balance[b.from][k] += o[k][0];
                balance[b.to][k] += o[2 + k][0];
            }
        }
        let pair = |x: f64, slope: f64, l: &Limits| {
            [
                raw(l.hi.is_finite(), x - l.hi, -slope),
                raw(l.lo.is_finite(), l.lo - x, slope),
            ]
        };
        let (mut rows_p, mut rows_q) = (Vec::new(), Vec::new());
        for (i, g) in net.generators.iter().enumerate() {
            balance[g.bus][0] -= p.pg[i];
            balance[g.bus][1] -= p.qg[i];
            let cost = scale * (g.c1 + 2.0 * g.c2 * p.pg[i]);
            rows_p.push(pair(p.pg[i], cost - p.lambda_p[g.bus], &self.plim[i]));
            rows_q.push(pair(p.qg[i], -p.lambda_q[g.bus], &self.qlim[i]));
        }
        let mut rows = Rows {
            branch,
            voltage: (0..net.buses.len())
                .map(|i| pair(p.vm[i], slope[i], &self.vlim[i]))
                .collect(),
            p: rows_p,
            q: rows_q,
        };

        // The worse the start fits, the further from the limits it has to go:
        // near them the first steps would be tiny.
        let sum = |v: &mut dyn Iterator<Item = f64>| v.map(f64::abs).sum::<f64>();
        let load = sum(&mut net.buses.iter().flat_map(|b| [b.pd, b.qd]));
        let mismatch = sum(&mut balance.iter().flatten().copied()) / load.max(1e-6);
        let count = rows.active().count().max(1) as f64;
        let products = rows.active().map(|r| r.z.abs() * r.mu).sum::<f64>() / count;
        let barrier = (mismatch / FULL_MISMATCH)
            .powf(2.5)
            .max(products)
            .clamp(100.0 * TOL, 1.0);
        for r in (rows.branch.iter_mut().flatten()).chain(
            (rows.voltage.iter_mut())
                .chain(&mut rows.p)
                .chain(&mut rows.q)
                .flatten(),
        ) {
            r.back_off(barrier);
        }
        (p, rows, barrier)
    }

    fn run(&mut self, start: Option<Point>) -> Run {
        let net = self.net;
        let (n, ng, nl) = (net.buses.len(), net.generators.len(), net.branches.len());
        let scale = net.cost_scale();
        let limit = if start.is_some() {
            MAX_WARM_ITER
        } else {
            MAX_ITER
        };
        // With the average complementarity.
        let (mut p, mut rows, mut mean) = match start {
            Some(p) => self.warm(p),
            None => {
                let (p, rows) = self.flat();
                (p, rows, 1.0)
            }
        };
        let mut flows = self.all_flows(&p.va, &p.vm);
        let active = rows.active().count().max(1) as f64;

        let mut last_shift = 0.0f64;
        let mut diag: Vec<Block<4>> = vec![[[0.0; 4]; 4]; n];
        for iterations in 0..=limit {
            let give_up = |why: &str| Run {
                iterations,
                result: Err(why.to_string()),
            };
            let terms: Vec<BranchTerms> = (0..nl)
                .into_par_iter()
                .with_min_len(256)
                .map(|l| self.branch_terms(l, &p, &flows[l], &rows.branch[l]))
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
            // Lagrangian in (va, vm).
            let mut grad = vec![[0.0; 2]; n];
            let mut balance = vec![[0.0; 2]; n];
            (diag.par_iter_mut())
                .zip(&mut grad)
                .zip(&mut balance)
                .enumerate()
                .with_min_len(CHUNK)
                .for_each(|(i, ((d, grad), balance))| {
                    let (b, v) = (&net.buses[i], p.vm[i]);
                    *balance = [b.pd + b.gs * v * v, b.qd - b.bs * v * v];
                    let shunt = 2.0 * (b.gs * p.lambda_p[i] - b.bs * p.lambda_q[i]);
                    let [hi, lo] = &rows.voltage[i];
                    *d = [[0.0; 4]; 4];
                    d[1][1] = shunt + hi.sigma() + lo.sigma();
                    d[2][1] = 2.0 * b.gs * v;
                    d[3][1] = -2.0 * b.bs * v;
                    d[2][2] = -BALANCE_REG;
                    d[3][3] = -BALANCE_REG;
                    grad[1] = shunt * v + hi.mu - lo.mu;
                    for &e in &self.ends[self.at[i]..self.at[i + 1]] {
                        // `d` falls with the angle at the `to` end, whose
                        // voltage is the third variable of the branch.
                        let (t, o, end) = (&terms[e / 2], &flows[e / 2], e % 2);
                        let (sign, v) = ([1.0, -1.0][end], 1 + end);
                        d[0][0] += t.h[0][0];
                        d[1][0] += sign * t.h[0][v];
                        d[1][1] += t.h[v][v];
                        for k in 0..2 {
                            let o = &o[2 * end + k];
                            d[2 + k][0] += sign * o[1];
                            d[2 + k][1] += o[1 + v];
                            balance[k] += o[0];
                        }
                        grad[0] += sign * t.grad[0];
                        grad[1] += t.grad[v];
                    }
                });

            // Generators, each condensed onto its bus. Per output: the
            // inverse of its Hessian, and its gradient.
            let mut stationarity = 0.0f64;
            let mut gens = Vec::with_capacity(ng);
            for (i, g) in net.generators.iter().enumerate() {
                balance[g.bus][0] -= p.pg[i];
                balance[g.bus][1] -= p.qg[i];
                let mut condensed = [[0.0; 2]; 2];
                let slopes = [scale * (g.c1 + 2.0 * g.c2 * p.pg[i]), 0.0];
                let curves = [scale * 2.0 * g.c2, 0.0];
                let lambda = [p.lambda_p[g.bus], p.lambda_q[g.bus]];
                for (k, [hi, lo]) in [&rows.p[i], &rows.q[i]].into_iter().enumerate() {
                    let r = slopes[k] - lambda[k] + hi.mu - lo.mu;
                    stationarity = stationarity.max(r.abs());
                    let m = curves[k] + hi.sigma() + lo.sigma() + 1e-10;
                    if m <= 0.0 {
                        return give_up("a generator cost is concave");
                    }
                    diag[g.bus][2 + k][2 + k] -= 1.0 / m;
                    condensed[k] = [1.0 / m, r];
                }
                gens.push(condensed);
            }
            for &i in &self.pins {
                grad[i][0] = 0.0;
                diag[i][0][0] += PIN;
            }

            // Convergence.
            let largest = |m: f64, v: f64| m.max(v.abs());
            let mut feasibility = balance.iter().flatten().copied().fold(0.0, largest);
            let (mut complementarity, mut multiplier) = (0.0f64, 1.0f64);
            for r in rows.active() {
                feasibility = feasibility.max(r.h);
                complementarity = complementarity.max(r.z * r.mu);
                multiplier = multiplier.max(r.mu);
            }
            stationarity = grad.iter().flatten().copied().fold(stationarity, largest);
            multiplier = (p.lambda_p.iter().chain(&p.lambda_q))
                .copied()
                .fold(multiplier, largest);
            // `max` drops a NaN, so the sum is what catches one.
            let sum: f64 = balance.iter().chain(&grad).flatten().sum::<f64>() + mean;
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
                p.mu_s = (rows.branch.iter())
                    .zip(&self.weight)
                    .map(|(r, w)| [r[0].mu * w / scale, r[1].mu * w / scale])
                    .collect();
                p.mu_angle = (rows.branch.iter())
                    .map(|r| (r[2].mu - r[3].mu) / scale)
                    .collect();
                return Run {
                    iterations,
                    result: Ok(p),
                };
            }
            if iterations == limit {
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

            // Predict: aim for no complementarity at all. How close that would
            // get says what to aim for, and the products of its steps correct
            // the linearization. All of it reuses the factorization.
            let it = Iterate {
                flows: &flows,
                rows: &rows,
                grad: &grad,
                balance: &balance,
                gens: &gens,
            };
            let floor = 0.1 * TOL;
            let first = self.direction(&it, 0.0, None);
            let after = rows.total_after(&first, rows.longest(&first)) / active;
            let barrier = (mean * (after / mean).powi(3)).max(floor);
            let mut steps = self.direction(&it, barrier, Some(&first));
            let mut a = rows.longest(&steps);
            if a[0].min(a[1]) < SHORT_STEP {
                steps = self.direction(&it, (CENTERING * mean).max(floor), None);
                a = rows.longest(&steps);
            }
            // In place of a line search: no wild moves in angle or voltage.
            let move_ =
                (steps.bus.iter()).fold(0.0f64, |m, d| m.max(d[0].abs()).max(2.0 * d[1].abs()));
            if a[0] * move_ > 5.0 {
                a[0] = 5.0 / move_;
            }

            let [ap, ad] = a;
            for (i, d) in steps.bus.iter().enumerate() {
                p.va[i] += ap * d[0];
                p.vm[i] += ap * d[1];
                p.lambda_p[i] += ad * d[2];
                p.lambda_q[i] += ad * d[3];
            }
            for (i, d) in steps.generator.iter().enumerate() {
                p.pg[i] += ap * d[0];
                p.qg[i] += ap * d[1];
            }
            flows = self.all_flows(&p.va, &p.vm);
            let advance = |r: &mut Row, (dz, dmu): (f64, f64), h: f64| {
                if !r.on {
                    return 0.0;
                }
                r.z += ap * dz;
                r.mu += ad * dmu;
                r.h = h;
                r.z * r.mu
            };
            let mut total: f64 = (rows.branch.par_chunks_mut(CHUNK))
                .zip(steps.branch.par_chunks(CHUNK))
                .enumerate()
                .map(|(chunk, (rows, steps))| {
                    let mut total = 0.0;
                    for (i, (r, s)) in rows.iter_mut().zip(steps).enumerate() {
                        let l = chunk * CHUNK + i;
                        let b = &net.branches[l];
                        let h = self.branch_h(l, &flows[l], p.va[b.from] - p.va[b.to]);
                        for k in 0..4 {
                            total += advance(&mut r[k], s[k], h[k]);
                        }
                    }
                    total
                })
                .collect::<Vec<_>>()
                .iter()
                .sum();
            for (rows, steps, x, limits) in [
                (&mut rows.voltage, &steps.voltage, &p.vm, &self.vlim),
                (&mut rows.p, &steps.p, &p.pg, &self.plim),
                (&mut rows.q, &steps.q, &p.qg, &self.qlim),
            ] {
                for (((r, d), x), l) in rows.iter_mut().zip(steps).zip(x).zip(limits) {
                    total += advance(&mut r[0], d[0], x - l.hi);
                    total += advance(&mut r[1], d[1], l.lo - x);
                }
            }
            mean = total / active;
        }
        unreachable!("the last iteration returns")
    }

    fn branch_terms(&self, l: usize, p: &Point, o: &[[f64; 4]; 4], rows: &[Row; 4]) -> BranchTerms {
        let b = &self.net.branches[l];
        let (f, t) = (b.from, b.to);
        let w2 = 2.0 * self.weight[l];
        let lambda = [p.lambda_p[f], p.lambda_q[f], p.lambda_p[t], p.lambda_q[t]];
        // The flow limits add their multipliers to those of the balances.
        let weight: [f64; 4] = std::array::from_fn(|k| lambda[k] + w2 * rows[k / 2].mu * o[k][0]);
        let mut h = b.flow_hessian(p.va[f] - p.va[t], p.vm[f], p.vm[t], weight);
        let mut grad: [f64; 3] =
            std::array::from_fn(|j| (0..4).map(|k| weight[k] * o[k][j + 1]).sum::<f64>());
        for (end, r) in rows[..2].iter().enumerate() {
            if !r.on {
                continue;
            }
            let (p, q) = (&o[2 * end], &o[2 * end + 1]);
            let jac: [f64; 3] = std::array::from_fn(|j| w2 * (p[0] * p[j + 1] + q[0] * q[j + 1]));
            let sigma = r.sigma();
            for i in 0..3 {
                for j in 0..3 {
                    h[i][j] += w2 * r.mu * (p[i + 1] * p[j + 1] + q[i + 1] * q[j + 1])
                        + sigma * jac[i] * jac[j];
                }
            }
        }
        let [_, _, hi, lo] = rows;
        h[0][0] += hi.sigma() + lo.sigma();
        grad[0] += hi.mu - lo.mu;
        BranchTerms { h, grad }
    }
}
