//! A solution, whichever engine found it, and the check it has to pass.

use crate::network::{CaseError, Network};

/// An operating point with its multipliers. Per unit, angles in radians,
/// buses, generators and branches in the network's order. Multipliers are
/// in cost per unit of the constraint.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Point {
    pub va: Vec<f64>,
    pub vm: Vec<f64>,
    pub pg: Vec<f64>,
    pub qg: Vec<f64>,
    /// Of the balance `demand + shunt + flows - generation = 0`: the marginal
    /// cost of one more unit of demand at the bus.
    pub lambda_p: Vec<f64>,
    pub lambda_q: Vec<f64>,
    /// Of `P^2 + Q^2 <= smax^2` at each branch's two ends.
    pub mu_s: Vec<[f64; 2]>,
    /// Of the angle difference, upper minus lower.
    pub mu_angle: Vec<f64>,
}

impl Point {
    /// Whether this has a number for everything in `net`.
    pub(crate) fn validate(&self, net: &Network) -> Result<(), CaseError> {
        let (n, ng, nl) = (net.buses.len(), net.generators.len(), net.branches.len());
        let bad = |m: &str| Err(CaseError::Malformed(format!("the start {m}")));
        let per_bus = [&self.va, &self.vm, &self.lambda_p, &self.lambda_q];
        let per_generator = [&self.pg, &self.qg];
        if per_bus.iter().any(|v| v.len() != n)
            || per_generator.iter().any(|v| v.len() != ng)
            || self.mu_s.len() != nl
            || self.mu_angle.len() != nl
        {
            return bad("is of another network");
        }
        let mut all = (per_bus.iter().chain(&per_generator))
            .flat_map(|v| v.iter())
            .chain(self.mu_s.iter().flatten())
            .chain(&self.mu_angle);
        if !all.all(|v| v.is_finite()) {
            return bad("has a NaN or an infinity");
        }
        Ok(())
    }
}

/// How far a point is from satisfying the optimality conditions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Residuals {
    /// Largest violation of a balance or a limit, per unit or radians.
    pub primal: f64,
    /// Largest violation of stationarity and complementarity together, with
    /// the cost scaled so that the steepest generator has slope 100 at most.
    pub dual: f64,
}

impl Residuals {
    /// Whether both are within the given limits. NaN is not.
    pub fn within(&self, primal: f64, dual: f64) -> bool {
        self.primal <= primal && self.dual <= dual
    }
}

/// Distance between `x` and the box projection of a descent step: zero
/// exactly when `x` is in the box and `grad` pushes only against its limits.
fn natural(x: f64, grad: f64, lo: f64, hi: f64) -> f64 {
    (x - (x - grad).clamp(lo, hi)).abs()
}

/// Largest of two residuals, keeping a NaN.
fn worst(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

/// Measure `x` against the network itself, sharing no state with the engines:
/// neither their relaxed limits nor their convergence tests.
pub fn residuals(net: &Network, x: &Point) -> Residuals {
    let n = net.buses.len();
    let scale = net.cost_scale();
    let (mut primal, mut dual) = (0.0, 0.0);
    let mut balance: Vec<[f64; 2]> = Vec::with_capacity(n);
    // Gradient of the Lagrangian in (va, vm).
    let mut grad: Vec<[f64; 2]> = Vec::with_capacity(n);
    for (i, b) in net.buses.iter().enumerate() {
        let v = x.vm[i];
        balance.push([b.pd + b.gs * v * v, b.qd - b.bs * v * v]);
        let shunt = b.gs * x.lambda_p[i] - b.bs * x.lambda_q[i];
        grad.push([0.0, 2.0 * v * shunt]);
        primal = worst(primal, (b.vmin - v).max(v - b.vmax));
    }
    for (l, br) in net.branches.iter().enumerate() {
        let (f, t) = (br.from, br.to);
        let d = x.va[f] - x.va[t];
        let o = br.flows(d, x.vm[f], x.vm[t]);
        for (bus, k) in [(f, 0), (t, 2)] {
            balance[bus][0] += o[k][0];
            balance[bus][1] += o[k + 1][0];
        }
        let mut weight = [x.lambda_p[f], x.lambda_q[f], x.lambda_p[t], x.lambda_q[t]];
        for end in 0..2 {
            let (p, q, mu) = (o[2 * end][0], o[2 * end + 1][0], x.mu_s[l][end]);
            weight[2 * end] += 2.0 * p * mu;
            weight[2 * end + 1] += 2.0 * q * mu;
            if br.smax.is_finite() {
                let s = p.hypot(q);
                primal = worst(primal, s - br.smax);
                // The multiplier of `s <= smax`, in the cost unit.
                let m = 2.0 * s * mu * scale;
                dual = worst(dual, (br.smax - s).max(0.0).min(m.max(0.0)).max(-m));
            }
        }
        let g: [f64; 3] =
            std::array::from_fn(|j| (0..4).map(|k| weight[k] * o[k][j + 1]).sum::<f64>());
        let m = x.mu_angle[l];
        grad[f][0] += g[0] + m;
        grad[t][0] -= g[0] + m;
        grad[f][1] += g[1];
        grad[t][1] += g[2];
        primal = worst(primal, (br.dmin - d).max(d - br.dmax));
        dual = worst(dual, natural(d, -m * scale, br.dmin, br.dmax));
    }
    for (i, g) in net.generators.iter().enumerate() {
        let (p, q) = (x.pg[i], x.qg[i]);
        balance[g.bus][0] -= p;
        balance[g.bus][1] -= q;
        primal = worst(primal, (g.pmin - p).max(p - g.pmax));
        primal = worst(primal, (g.qmin - q).max(q - g.qmax));
        let rp = scale * (g.c1 + 2.0 * g.c2 * p - x.lambda_p[g.bus]);
        let rq = -scale * x.lambda_q[g.bus];
        dual = worst(dual, natural(p, rp, g.pmin, g.pmax));
        dual = worst(dual, natural(q, rq, g.qmin, g.qmax));
    }
    for i in net.pinned() {
        primal = worst(primal, x.va[i].abs());
        grad[i][0] = 0.0;
    }
    for (i, b) in net.buses.iter().enumerate() {
        primal = worst(primal, balance[i][0].abs());
        primal = worst(primal, balance[i][1].abs());
        dual = worst(dual, scale * grad[i][0].abs());
        dual = worst(dual, natural(x.vm[i], scale * grad[i][1], b.vmin, b.vmax));
    }
    Residuals { primal, dual }
}
