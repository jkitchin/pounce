//! The network model, in per unit, and the MATPOWER case reader.

use std::collections::HashMap;
use std::f64::consts::PI;

/// A bus: demand, shunt and voltage limits.
#[derive(Debug, Clone, PartialEq)]
pub struct Bus {
    /// The number the case file gives it.
    pub id: i64,
    pub pd: f64,
    pub qd: f64,
    pub gs: f64,
    pub bs: f64,
    pub vmin: f64,
    pub vmax: f64,
    /// Voltage angle fixed at zero.
    pub reference: bool,
}

/// An in-service generator with cost `c2 p^2 + c1 p + c0`, `p` in per unit.
#[derive(Debug, Clone, PartialEq)]
pub struct Generator {
    /// Index into [`Network::buses`].
    pub bus: usize,
    pub pmin: f64,
    pub pmax: f64,
    pub qmin: f64,
    pub qmax: f64,
    pub c2: f64,
    pub c1: f64,
    pub c0: f64,
}

/// An in-service branch. The four flows, in order `P` and `Q` leaving `from`,
/// then `P` and `Q` leaving `to`, are each
/// `a v^2 + vf vt (b cos d + c sin d)`, with `d` the angle difference and `v`
/// the voltage at the end the flow leaves.
#[derive(Debug, Clone, PartialEq)]
pub struct Branch {
    pub from: usize,
    pub to: usize,
    pub flow: [[f64; 3]; 4],
    /// Apparent power limit at both ends; infinite for none.
    pub smax: f64,
    /// Limits on the angle difference; infinite for none.
    pub dmin: f64,
    pub dmax: f64,
}

impl Branch {
    /// Each flow with its derivatives in `(d, vf, vt)`.
    #[inline]
    pub(crate) fn flows(&self, d: f64, vf: f64, vt: f64) -> [[f64; 4]; 4] {
        let (s, c) = d.sin_cos();
        std::array::from_fn(|k| {
            let [a, b, e] = self.flow[k];
            let w = b * c + e * s;
            let wd = e * c - b * s;
            let mut o = [vf * vt * w, vf * vt * wd, vt * w, vf * w];
            let (v, at) = if k < 2 { (vf, 2) } else { (vt, 3) };
            o[0] += a * v * v;
            o[at] += 2.0 * a * v;
            o
        })
    }

    /// Hessian in `(d, vf, vt)` of the flows weighted by `w`.
    #[inline]
    pub(crate) fn flow_hessian(&self, d: f64, vf: f64, vt: f64, w: [f64; 4]) -> [[f64; 3]; 3] {
        let (s, c) = d.sin_cos();
        let mut h = [[0.0; 3]; 3];
        for (k, w) in w.into_iter().enumerate() {
            let [a, b, e] = self.flow[k];
            let u = w * (b * c + e * s);
            let ud = w * (e * c - b * s);
            h[0][0] -= vf * vt * u;
            h[0][1] += vt * ud;
            h[0][2] += vf * ud;
            h[1][2] += u;
            let end = if k < 2 { 1 } else { 2 };
            h[end][end] += 2.0 * a * w;
        }
        h[1][0] = h[0][1];
        h[2][0] = h[0][2];
        h[2][1] = h[1][2];
        h
    }
}

/// A network ready to solve. Everything is per unit on `base_mva`.
#[derive(Debug, Clone, PartialEq)]
pub struct Network {
    pub name: String,
    pub base_mva: f64,
    pub buses: Vec<Bus>,
    pub generators: Vec<Generator>,
    pub branches: Vec<Branch>,
}

/// Why a case could not be read, or a network not be solved.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CaseError {
    /// The text is not a MATPOWER version 2 case this reader understands.
    Malformed(String),
    /// Valid, but outside the model: the answer would be to another problem.
    Unsupported(String),
}

impl std::fmt::Display for CaseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Malformed(m) => write!(f, "malformed case: {m}"),
            Self::Unsupported(m) => write!(f, "unsupported case: {m}"),
        }
    }
}

impl std::error::Error for CaseError {}

fn malformed<T>(m: impl Into<String>) -> Result<T, CaseError> {
    Err(CaseError::Malformed(m.into()))
}

/// The rows of `mpc.<name> = [ ... ];`, or `None` when there is no such table.
fn table(text: &str, name: &str) -> Result<Option<Vec<Vec<f64>>>, CaseError> {
    let Some(body) = assignment(text, name) else {
        return Ok(None);
    };
    let Some((body, _)) = body
        .trim_start()
        .strip_prefix('[')
        .and_then(|b| b.split_once(']'))
    else {
        return malformed(format!("mpc.{name} is not a [ ... ] table"));
    };
    let mut rows = Vec::new();
    for row in body.split([';', '\n']) {
        let row = row
            .split(|c: char| c.is_whitespace() || c == ',')
            .filter(|t| !t.is_empty())
            .map(|t| match t.to_ascii_lowercase().as_str() {
                "inf" => Ok(f64::INFINITY),
                "-inf" => Ok(f64::NEG_INFINITY),
                t => match t.parse::<f64>() {
                    Ok(v) if v.is_finite() => Ok(v),
                    _ => malformed(format!("mpc.{name}: `{t}` is not a number")),
                },
            })
            .collect::<Result<Vec<_>, _>>()?;
        if !row.is_empty() {
            rows.push(row);
        }
    }
    Ok(Some(rows))
}

/// The text after `mpc.<name> =`.
fn assignment<'a>(text: &'a str, name: &str) -> Option<&'a str> {
    let key = format!("mpc.{name}");
    text.match_indices(&key)
        .find_map(|(i, _)| text[i + key.len()..].trim_start().strip_prefix('='))
}

fn no_limit(v: f64) -> f64 {
    if v == 0.0 { f64::INFINITY } else { v }
}

impl Network {
    /// Read a MATPOWER version 2 case. Out-of-service equipment and isolated
    /// buses are dropped. Polynomial costs up to quadratic only; piecewise
    /// linear costs and in-service DC lines are refused.
    pub fn from_matpower(name: &str, text: &str) -> Result<Self, CaseError> {
        // Comments go first: they may hold brackets and semicolons.
        let text: String = text
            .lines()
            .map(|l| l.split('%').next().unwrap_or(""))
            .collect::<Vec<_>>()
            .join("\n");
        let base = assignment(&text, "baseMVA")
            .and_then(|t| t.split(';').next())
            .and_then(|t| t.trim().parse::<f64>().ok())
            .filter(|b| *b > 0.0 && b.is_finite());
        let Some(base) = base else {
            return malformed("no positive mpc.baseMVA");
        };
        let need = |name: &str, width: usize| -> Result<Vec<Vec<f64>>, CaseError> {
            let Some(rows) = table(&text, name)? else {
                return malformed(format!("no mpc.{name}"));
            };
            match rows.iter().position(|r| r.len() < width) {
                Some(i) => malformed(format!("mpc.{name} row {} has too few columns", i + 1)),
                None => Ok(rows),
            }
        };
        if let Some(rows) = table(&text, "dcline")?
            && rows.iter().any(|r| r.get(2).is_some_and(|s| *s > 0.0))
        {
            return Err(CaseError::Unsupported("in-service DC lines".into()));
        }

        let mut index = HashMap::new();
        let mut buses = Vec::new();
        for r in need("bus", 13)?.iter().filter(|r| r[1] != 4.0) {
            let id = r[0] as i64;
            if index.insert(id, buses.len()).is_some() {
                return malformed(format!("bus {id} appears twice"));
            }
            buses.push(Bus {
                id,
                pd: r[2] / base,
                qd: r[3] / base,
                gs: r[4] / base,
                bs: r[5] / base,
                vmax: r[11],
                vmin: r[12],
                reference: r[1] == 3.0,
            });
        }

        let gens = need("gen", 10)?;
        let costs = need("gencost", 4)?;
        if costs.len() < gens.len() {
            return malformed("fewer gencost rows than generators");
        }
        if costs.len() > gens.len() {
            return Err(CaseError::Unsupported("reactive power costs".into()));
        }
        let mut generators = Vec::new();
        for (r, k) in gens.iter().zip(&costs) {
            let Some(&bus) = index.get(&(r[0] as i64)).filter(|_| r[7] > 0.0) else {
                continue;
            };
            let terms = k[3] as usize;
            if k[0] != 2.0 {
                return Err(CaseError::Unsupported("piecewise linear costs".into()));
            }
            let Some(c) = k.get(4..4 + terms) else {
                return malformed("a gencost row is shorter than its term count");
            };
            // Highest order first; anything above quadratic must be zero.
            let coefficient = |order: usize| -> f64 {
                if order < terms {
                    c[terms - 1 - order]
                } else {
                    0.0
                }
            };
            if (3..terms).any(|o| coefficient(o) != 0.0) {
                return Err(CaseError::Unsupported("costs above quadratic".into()));
            }
            generators.push(Generator {
                bus,
                pmax: r[8] / base,
                pmin: r[9] / base,
                qmax: r[3] / base,
                qmin: r[4] / base,
                c2: coefficient(2) * base * base,
                c1: coefficient(1) * base,
                c0: coefficient(0),
            });
        }

        let mut branches = Vec::new();
        for r in need("branch", 13)?.iter().filter(|r| r[10] > 0.0) {
            let (Some(&from), Some(&to)) = (index.get(&(r[0] as i64)), index.get(&(r[1] as i64)))
            else {
                continue;
            };
            let z2 = r[2] * r[2] + r[3] * r[3];
            if z2 == 0.0 {
                return Err(CaseError::Unsupported(format!(
                    "zero-impedance branch {} - {}",
                    r[0], r[1]
                )));
            }
            let (g, b, half) = (r[2] / z2, -r[3] / z2, r[4] / 2.0);
            let tau = if r[8] == 0.0 { 1.0 } else { r[8] };
            let (s, c) = (r[9] * PI / 180.0).sin_cos();
            // Conjugates of the transfer admittances, seen from each end.
            let (fr, fi) = (-(g * c - b * s) / tau, (g * s + b * c) / tau);
            let (tr, ti) = (-(g * c + b * s) / tau, (b * c - g * s) / tau);
            // MATPOWER: both zero, or a full turn, means no limit.
            let (lo, hi) = (r[11], r[12]);
            let free = lo == 0.0 && hi == 0.0;
            branches.push(Branch {
                from,
                to,
                flow: [
                    [g / (tau * tau), fr, -fi],
                    [-(b + half) / (tau * tau), fi, fr],
                    [g, tr, ti],
                    [-(b + half), ti, -tr],
                ],
                smax: no_limit(r[5] / base),
                dmin: if free || lo <= -360.0 {
                    f64::NEG_INFINITY
                } else {
                    lo * PI / 180.0
                },
                dmax: if free || hi >= 360.0 {
                    f64::INFINITY
                } else {
                    hi * PI / 180.0
                },
            });
        }
        let net = Self {
            name: name.to_string(),
            base_mva: base,
            buses,
            generators,
            branches,
        };
        net.validate()?;
        Ok(net)
    }

    /// Check what both engines rely on. [`crate::solve`] calls it, so a
    /// network built by hand is held to the same rules.
    pub fn validate(&self) -> Result<(), CaseError> {
        let n = self.buses.len();
        if n == 0 || self.generators.is_empty() {
            return malformed("needs at least one bus and one generator");
        }
        for b in &self.buses {
            if !(b.vmin > 0.0 && b.vmin <= b.vmax && b.vmax.is_finite()) {
                return malformed(format!("bus {} has bad voltage limits", b.id));
            }
            if ![b.pd, b.qd, b.gs, b.bs].iter().all(|v| v.is_finite()) {
                return malformed(format!("bus {} has a non-finite value", b.id));
            }
        }
        for (i, g) in self.generators.iter().enumerate() {
            let ordered = g.pmin <= g.pmax && g.qmin <= g.qmax;
            if g.bus >= n || !ordered || ![g.c2, g.c1, g.c0].iter().all(|v| v.is_finite()) {
                return malformed(format!("generator {} has bad data", i + 1));
            }
        }
        for (i, l) in self.branches.iter().enumerate() {
            if l.from >= n || l.to >= n || l.from == l.to {
                return malformed(format!("branch {} has bad ends", i + 1));
            }
            if !(l.smax > 0.0 && l.dmin <= l.dmax && l.flow.iter().flatten().all(|v| v.is_finite()))
            {
                return malformed(format!("branch {} has bad data", i + 1));
            }
        }
        Ok(())
    }

    /// The buses whose angle is fixed: the reference buses, plus one in every
    /// island without any, where the angle is only defined up to a shift.
    pub(crate) fn pinned(&self) -> Vec<usize> {
        fn root(up: &mut [usize], mut i: usize) -> usize {
            while up[i] != i {
                up[i] = up[up[i]];
                i = up[i];
            }
            i
        }
        let n = self.buses.len();
        let mut up: Vec<usize> = (0..n).collect();
        for l in &self.branches {
            let (a, b) = (root(&mut up, l.from), root(&mut up, l.to));
            up[a] = b;
        }
        let mut has = vec![false; n];
        let mut pins: Vec<usize> = (0..n).filter(|&i| self.buses[i].reference).collect();
        for &i in &pins {
            has[root(&mut up, i)] = true;
        }
        for i in 0..n {
            let r = root(&mut up, i);
            if !has[r] {
                has[r] = true;
                pins.push(i);
            }
        }
        pins
    }

    /// Generation cost at `pg`.
    pub fn cost(&self, pg: &[f64]) -> f64 {
        self.generators
            .iter()
            .zip(pg)
            .map(|(g, p)| g.c0 + p * (g.c1 + p * g.c2))
            .sum()
    }

    /// The factor both engines scale the objective by, and the unit the
    /// optimality residual is measured in.
    pub(crate) fn cost_scale(&self) -> f64 {
        let steepest = self
            .generators
            .iter()
            .map(|g| (g.c1 + 2.0 * g.c2 * mid(g.pmin, g.pmax)).abs())
            .fold(0.0, f64::max);
        100.0 / steepest.max(100.0)
    }
}

/// Middle of a range, or its point nearest zero when it is unbounded.
pub(crate) fn mid(lo: f64, hi: f64) -> f64 {
    if lo.is_finite() && hi.is_finite() {
        0.5 * (lo + hi)
    } else {
        0.0f64.clamp(lo, hi)
    }
}
