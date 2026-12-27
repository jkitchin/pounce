//! Solving a problem whose rows or objective are tiny in the caller's units in
//! units of its own.
//!
//! `tol` is an absolute number, so what it means depends on the units it is
//! read in:
//!
//! * A row whose terms are all near `1e-9` holds to `tol = 1e-8` at any point at
//!   all. A model written in tonnes where the amounts are milligrams was
//!   reported `Optimal` at a point that violated its rows by their own size.
//! * The duality gap is in units of the objective's value. With an objective
//!   near `1e-12` a gap within `tol` says nothing, and where the stopping rule
//!   does tighten `tol` with the objective ([`crate::qp::objective_units`]) the
//!   iteration chases residuals of `1e-20` beside constraint data of order one
//!   and never gets there.
//!
//! Every variable, every row and the objective have a natural size, in which the
//! terms of the model are near one. [`Fit`] reads them off the data as the
//! least-squares fit in the logarithm, of the coefficients, the right-hand side
//! and the cost together. Restating the model in other units moves the fit by
//! exactly those units, so the problem that is solved does not depend on them.
//! (Ruiz equilibration does not have that property: a variable's scale is not
//! determined by a row of its own such as a bound, whose scale is free, and it
//! stays part way between the caller's unit and the natural one.)
//!
//! The rows of a cone are scaled only by what maps the cone onto itself:
//!
//! * orthant: every row by a factor of its own;
//! * second-order: all rows by one factor, and a boost, which multiplies
//!   `s₀ + s_k` by `1/t` and `s₀ − s_k` by `t`. A quadratic constraint
//!   `‖Fx‖² ≤ u` is written `((u + 1)/2, (u − 1)/2, Fx)`: with `u` near `1e8`
//!   one factor makes the `1` vanish beside `tol`, and the boost restores it;
//! * semidefinite: entry `(i, j)` by `d_i d_j`;
//! * power, `|s₀| ≤ s₁^α s₂^(1−α)`: `s₁` and `s₂` by a factor each;
//! * exponential: all rows by one factor.

use crate::cones::ConeSpec;
use crate::ipm::QpWarmStart;
use crate::qp::{BOUND_INF, QpProblem, QpSolution, QpStatus, Triplet};
use std::collections::BTreeMap;

/// Size of the largest objective term, or coefficient, below which a problem is
/// solved in its own units. This is not the optimal value.
///
/// The gap is held to an absolute `tol` and `x` is good to about its square
/// root, so with `tol = 1e-8` an objective of `1e-4` left `x` two digits. Above
/// this value the data is used as given, bit for bit: an objective within a
/// factor ten of one is in ordinary units, and there is nothing to gain.
const SMALL_OBJECTIVE: f64 = 0.1;

/// Size of a row's largest term below which a problem is solved in its own
/// units. A residual within `tol = 1e-8` leaves a row this small five digits.
const SMALL_ROW: f64 = 1e-3;

/// A row this much smaller than the largest is what rounding left of a
/// cancelled one. Its size says nothing and it stays as small as it is.
const ROW_NOISE: f64 = 1e-13;

/// A bound or a right-hand side this large stands for none, by the convention
/// of the NLP arm, and is no size. A box of `2e19` made it the size of both
/// variables of an LP, beside which a row that was off by half its terms held.
const NO_LIMIT: f64 = 1e19;

/// Factors outside `1 / FACTOR_MAX ..= FACTOR_MAX` are not units.
const FACTOR_MAX: f64 = 1e100;

/// How much larger than its other terms a row's right-hand side may stay. One
/// beyond that belongs to a row that is far from active, and sets its scale.
const LOOSE_ROW: f64 = 1e3;

/// The boost of a second-order cone in the plane of rows `first` and `other`:
/// `s_first + sign · s_other` is multiplied by `1/t` and `s_first − sign · s_other`
/// by `t`.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Boost {
    first: usize,
    other: usize,
    sign: f64,
    t: f64,
}

impl Boost {
    /// The boosted pair. The matrix is symmetric, so the multipliers of the
    /// boosted rows go back to the caller's by the same map.
    fn apply(&self, first: f64, other: f64) -> (f64, f64) {
        let sum = (first + self.sign * other) / self.t;
        let difference = (first - self.sign * other) * self.t;
        (
            0.5 * (sum + difference),
            0.5 * self.sign * (sum - difference),
        )
    }

    fn inverse(&self) -> Boost {
        Boost {
            t: 1.0 / self.t,
            ..*self
        }
    }

    fn on(&self, v: &mut [f64]) {
        (v[self.first], v[self.other]) = self.apply(v[self.first], v[self.other]);
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Units {
    /// `x_j = x[j] · x̂_j`.
    x: Vec<f64>,
    /// The scaled equality rows are `a[i]` times the caller's.
    a: Vec<f64>,
    /// The scaled inequality rows are `g[i]` times the caller's, then boosted.
    g: Vec<f64>,
    boosts: Vec<Boost>,
    /// The objective is `obj` times the scaled problem's.
    obj: f64,
}

/// `2^u`, `u` rounded.
fn exp2(u: f64) -> f64 {
    2.0_f64.powi(u.round() as i32)
}

/// One equation of the fit: `Σ coef[k] · u[at[k]] ≈ rhs`, of weight `w`.
struct Term {
    at: [usize; 3],
    coef: [f64; 3],
    rhs: f64,
    w: f64,
}

impl Term {
    fn error(&self, u: &[f64]) -> f64 {
        (0..3).map(|k| self.coef[k] * u[self.at[k]]).sum::<f64>() - self.rhs
    }
}

/// The least-squares solution, in powers of two, of
///
/// ```text
/// log|A_ij| + x_j + r_i ≈ 0,         log|b_i| + r_i ≈ 0,   (rows of G, h alike)
/// log|P_jk| + x_j + x_k − v ≈ 0,     log|c_j| + x_j − v ≈ 0,   x_j ≈ log|bound|
/// ```
///
/// over the sizes `x`, the row scales `r` and the size `v` of the objective.
struct Fit {
    terms: Vec<Term>,
    /// Number of unknowns. Slot `len` stands for one that is not there.
    len: usize,
}

/// A size is needed to a factor of two or so.
const FIT_TOL: f64 = 0.1;
const FIT_ITERATIONS: usize = 50;

/// Passes of the fit. Each after the first gives a term that is `e` powers of
/// two from it the weight `FIT_NEAR / e`, so that a coefficient left by rounding
/// and a bound that means "none" do not set the size of anything.
const FIT_PASSES: usize = 4;
const FIT_NEAR: f64 = 4.0;

impl Fit {
    fn add(&mut self, at: [usize; 3], coef: [f64; 3], val: f64, sign: f64, w: f64) {
        if val != 0.0 && val.abs() < NO_LIMIT {
            let rhs = sign * val.abs().log2();
            self.terms.push(Term { at, coef, rhs, w });
        }
    }

    /// What the data leaves open stays at zero, the caller's units: the
    /// iteration starts there and moves within the range of the equations.
    fn solve(&self) -> Vec<f64> {
        let mut u = vec![0.0; self.len + 1];
        for pass in 0..FIT_PASSES {
            let weights: Vec<f64> = (self.terms.iter())
                .map(|t| match t.error(&u).abs() {
                    e if pass > 0 && e > FIT_NEAR => t.w * FIT_NEAR / e,
                    _ => t.w,
                })
                .collect();
            self.improve(&mut u, &weights);
        }
        u
    }

    /// Conjugate gradients on the normal equations, the diagonal as the
    /// preconditioner.
    fn improve(&self, u: &mut [f64], weights: &[f64]) {
        let len = self.len;
        let mut diag = vec![0.0_f64; len + 1];
        let mut r = vec![0.0_f64; len + 1];
        for (t, w) in self.terms.iter().zip(weights) {
            let e = w * t.error(u);
            for k in 0..3 {
                r[t.at[k]] -= t.coef[k] * e;
                // The same unknown can stand in two slots.
                let same: f64 = (0..3)
                    .filter(|l| t.at[*l] == t.at[k])
                    .map(|l| t.coef[l])
                    .sum();
                diag[t.at[k]] += w * t.coef[k] * same;
            }
        }
        let mut p = vec![0.0_f64; len + 1];
        let mut q = vec![0.0_f64; len + 1];
        let mut rz = 0.0;
        for it in 0..FIT_ITERATIONS {
            let z = |i: usize| if diag[i] > 0.0 { r[i] / diag[i] } else { 0.0 };
            // The preconditioned residual is about the step still to go.
            if (0..len).all(|i| z(i).abs() < FIT_TOL) {
                break;
            }
            let rz_new: f64 = (0..len).map(|i| r[i] * z(i)).sum();
            let beta = if it == 0 { 0.0 } else { rz_new / rz };
            rz = rz_new;
            for i in 0..len {
                p[i] = z(i) + beta * p[i];
            }
            q.fill(0.0);
            for (t, w) in self.terms.iter().zip(weights) {
                let e = w * (0..3).map(|k| t.coef[k] * p[t.at[k]]).sum::<f64>();
                for k in 0..3 {
                    q[t.at[k]] += t.coef[k] * e;
                }
            }
            let pq: f64 = (0..len).map(|i| p[i] * q[i]).sum();
            if !(pq > 0.0) {
                break;
            }
            let alpha = rz / pq;
            for i in 0..len {
                u[i] += alpha * p[i];
                r[i] -= alpha * q[i];
            }
        }
    }
}

/// Factors `s`, powers of two, that bring the entries `s_i·s_j·K_ij` of a
/// symmetric matrix as close to one as they go. Up to the rounding they are the
/// same whatever units its rows are in, so what is done to `s·K·s` is as well.
pub(crate) fn symmetric_scale<'a>(
    len: usize,
    entries: impl Iterator<Item = (&'a (usize, usize), &'a f64)>,
) -> Vec<f64> {
    let mut fit = Fit {
        terms: Vec::new(),
        len,
    };
    for (&(r, c), v) in entries {
        fit.add([r, c, len], [1.0, 1.0, 0.0], *v, -1.0, 1.0);
    }
    fit.solve()[..len].iter().map(|u| exp2(*u)).collect()
}

/// The scale of one inequality row, as `Σ coef · u[at]` over the fit's unknowns.
type RowScale = [(usize, f64); 2];

/// The plane a second-order cone over the rows `first..first + len` is boosted
/// in: a row whose coefficients are those of the first row up to sign, so that
/// the sum and the difference of the two are the simpler pair.
fn boost_plane(rows: &[Vec<(usize, f64)>], first: usize, len: usize) -> Option<(usize, f64)> {
    let size = |v: &[(usize, f64)]| -> Vec<(usize, f64)> {
        v.iter().map(|(j, a)| (*j, a.abs())).collect()
    };
    let head = size(&rows[first]);
    if head.is_empty() {
        return None;
    }
    let other = (first + 1..first + len).find(|k| size(&rows[*k]) == head)?;
    let same = rows[first]
        .iter()
        .zip(&rows[other])
        .filter(|(a, b)| a.1 == b.1)
        .count();
    Some((other, if 2 * same >= head.len() { 1.0 } else { -1.0 }))
}

impl Units {
    /// The natural units of `prob`, whose inequality rows are in the product of
    /// `cones`, and in the orthant beyond them. `None` if the data does not
    /// give any.
    pub(crate) fn of(prob: &QpProblem, cones: &[ConeSpec]) -> Option<Units> {
        let (n, me, mi) = (prob.n, prob.m_eq(), prob.m_ineq());
        let covered: usize = cones.iter().map(|c| c.dim()).sum();
        if covered > mi {
            return None;
        }
        // The rows of `G` by column, which only a second-order cone needs.
        let mut g = prob.g.clone();
        let mut h = prob.h.clone();
        let mut rows: Vec<Vec<(usize, f64)>> = Vec::new();
        if cones.iter().any(|c| matches!(c, ConeSpec::SecondOrder(_))) {
            rows.resize(mi, Vec::new());
            for t in g.iter().filter(|t| t.val != 0.0) {
                rows[t.row].push((t.col, t.val));
            }
            rows.iter_mut().for_each(|r| r.sort_by_key(|(j, _)| *j));
        }

        // Number the unknowns: `x`, the equality rows, the objective, the cones.
        let v = n + me;
        let mut len = v + 1;
        let mut scales: Vec<RowScale> = Vec::with_capacity(mi);
        let mut boosts = Vec::new();
        let mut new = || {
            len += 1;
            len - 1
        };
        let free = cones
            .iter()
            .copied()
            .chain([ConeSpec::Nonneg(mi - covered)]);
        for cone in free {
            let first = scales.len();
            match cone {
                ConeSpec::Nonneg(d) => {
                    scales.extend((0..d).map(|_| [(new(), 1.0), (0, 0.0)]));
                }
                ConeSpec::Exponential => {
                    let all = new();
                    scales.extend([[(all, 1.0), (0, 0.0)]; 3]);
                }
                ConeSpec::SecondOrder(d) => {
                    let all = new();
                    scales.extend(std::iter::repeat_n([(all, 1.0), (0, 0.0)], d));
                    if d > 1
                        && let Some((other, sign)) = boost_plane(&rows, first, d)
                    {
                        let t = new();
                        scales[first][1] = (t, -1.0);
                        scales[other][1] = (t, 1.0);
                        boosts.push((
                            t,
                            Boost {
                                first,
                                other,
                                sign,
                                t: 1.0,
                            },
                        ));
                    }
                }
                ConeSpec::Psd(d) => {
                    let of: Vec<usize> = (0..d).map(|_| new()).collect();
                    for j in 0..d {
                        scales.extend((j..d).map(|i| [(of[i], 1.0), (of[j], 1.0)]));
                    }
                }
                ConeSpec::Power(alpha) => {
                    let (one, two) = (new(), new());
                    scales.push([(one, alpha), (two, 1.0 - alpha)]);
                    scales.push([(one, 1.0), (0, 0.0)]);
                    scales.push([(two, 1.0), (0, 0.0)]);
                }
            }
        }
        // The two rows of a boost are fitted as their sum and difference.
        for (_, b) in &boosts {
            let pair = |first: f64, other: f64| (first + b.sign * other, first - b.sign * other);
            g.retain(|t| t.row != b.first && t.row != b.other);
            for ((j, p), (_, q)) in rows[b.first].iter().zip(&rows[b.other]) {
                let (sum, difference) = pair(*p, *q);
                g.push(Triplet::new(b.first, *j, sum));
                g.push(Triplet::new(b.other, *j, difference));
            }
            (h[b.first], h[b.other]) = pair(h[b.first], h[b.other]);
        }

        let mut fit = Fit {
            terms: Vec::new(),
            len,
        };
        let none = len;
        let one = [1.0, 1.0, 0.0];
        for t in &prob.a {
            fit.add([t.col, n + t.row, none], one, t.val, -1.0, 1.0);
        }
        for (i, b) in prob.b.iter().enumerate() {
            fit.add([none, n + i, none], one, *b, -1.0, 1.0);
        }
        for t in &g {
            let [(p, cp), (q, cq)] = scales[t.row];
            fit.add([t.col, p, q], [1.0, cp, cq], t.val, -1.0, 1.0);
        }
        for (h, [(p, cp), (q, cq)]) in h.iter().zip(&scales) {
            fit.add([none, *p, *q], [0.0, *cp, *cq], *h, -1.0, 1.0);
        }
        for t in &prob.p_lower {
            fit.add([t.row, t.col, v], [1.0, 1.0, -1.0], t.val, -1.0, 1.0);
        }
        for (j, c) in prob.c.iter().enumerate() {
            fit.add([j, none, v], [1.0, 0.0, -1.0], *c, -1.0, 1.0);
        }
        // A bound is a row of its own. Its scale is eliminated, which leaves
        // half the weight.
        for (j, b) in prob.lb.iter().enumerate().chain(prob.ub.iter().enumerate()) {
            fit.add([j, none, none], [1.0, 0.0, 0.0], *b, 1.0, 0.5);
        }
        let u = fit.solve();
        let x: Vec<f64> = u[..n].iter().map(|u| exp2(*u)).collect();

        // A row with a scale of its own is measured by its largest term.
        let size_rows = |ts: &[Triplet], rhs: &[f64]| {
            let mut size: Vec<f64> = rhs
                .iter()
                .map(|v| {
                    if v.abs() < NO_LIMIT {
                        v.abs() / LOOSE_ROW
                    } else {
                        0.0
                    }
                })
                .collect();
            for t in ts {
                size[t.row] = size[t.row].max(t.val.abs() * x[t.col]);
            }
            size
        };
        let a = size_rows(&prob.a, &prob.b);
        let g = size_rows(&prob.g, &prob.h);
        let most = a.iter().chain(&g).fold(0.0_f64, |m, v| m.max(*v));
        let factor = |size: f64| match size {
            v if v > most * ROW_NOISE => exp2(-v.log2()),
            _ if most > 0.0 => exp2(-most.log2()),
            _ => 1.0,
        };
        let mut rows: Vec<f64> = g.iter().map(|v| factor(*v)).collect();
        let mut row = 0;
        for cone in cones {
            let of = row..row + cone.dim();
            row = of.end;
            if matches!(cone, ConeSpec::Nonneg(_)) {
                continue;
            }
            let size = g[of.clone()].iter().fold(0.0_f64, |m, v| m.max(*v));
            for i in of.clone() {
                let [(p, cp), (q, cq)] = scales[i];
                rows[i] = match cone {
                    _ if size <= most * ROW_NOISE => factor(size),
                    ConeSpec::SecondOrder(_) => exp2(u[p]),
                    // Each factor is rounded, not their product.
                    _ => 2.0_f64.powf(cp * u[p].round() + cq * u[q].round()),
                };
            }
            boosts.retain(|(_, b)| !of.contains(&b.first) || size > most * ROW_NOISE);
        }
        let linear = (prob.c.iter().zip(&x)).fold(0.0_f64, |m, (c, x)| m.max((c * x).abs()));
        let obj = prob
            .p_lower
            .iter()
            .fold(linear, |m, t| m.max((t.val * x[t.row] * x[t.col]).abs()));
        let units = Units {
            a: a.into_iter().map(factor).collect(),
            g: rows,
            boosts: (boosts.into_iter())
                .map(|(t, b)| Boost { t: exp2(u[t]), ..b })
                .collect(),
            obj: if obj > 0.0 { exp2(obj.log2()) } else { 1.0 },
            x,
        };
        let usable = |v: f64| v > 1.0 / FACTOR_MAX && v < FACTOR_MAX;
        let all = (units.x.iter().chain(&units.a).chain(&units.g).copied())
            .chain(units.boosts.iter().map(|b| b.t))
            .chain([units.obj]);
        all.into_iter().all(usable).then_some(units)
    }

    /// The size of the objective's largest term.
    pub(crate) fn objective(&self) -> f64 {
        self.obj
    }

    /// Whether solving `prob` as given is wasted: its objective is small in
    /// value, so that a gap within `tol` says nothing, or in its coefficients,
    /// to which the stopping rule tightens `tol`.
    pub(crate) fn small_objective(&self, prob: &QpProblem) -> bool {
        let unit = crate::qp::cost_unit(prob);
        unit > 0.0 && unit.min(self.obj) < SMALL_OBJECTIVE
    }

    /// Whether `tol` in the caller's units means about what it does in these.
    pub(crate) fn ordinary(&self, prob: &QpProblem) -> bool {
        let x_max = self.x.iter().fold(0.0_f64, |m, x| m.max(*x));
        // A row's factor is the inverse of its size, a bound's size is its
        // variable's. Stationarity in `x_j` has the size of the objective per
        // unit of `x_j`.
        let bounded = |j: usize| prob.lb_of(j).abs().min(prob.ub_of(j).abs()) < NO_LIMIT;
        self.a.iter().chain(&self.g).all(|r| *r <= 1.0 / SMALL_ROW)
            && (0..self.x.len()).all(|j| self.x[j] >= SMALL_ROW || !bounded(j))
            && self.obj >= SMALL_OBJECTIVE
            && self.obj / x_max >= SMALL_ROW
    }

    /// The largest KKT residual of `sol` in these units.
    pub(crate) fn kkt_error(&self, prob: &QpProblem, cones: &[ConeSpec], sol: &QpSolution) -> f64 {
        let point = self.scale_warm_start(&QpWarmStart {
            x: sol.x.clone(),
            y: sol.y.clone(),
            z: sol.z.clone(),
            z_lb: sol.z_lb.clone(),
            z_ub: sol.z_ub.clone(),
        });
        let sol = QpSolution {
            x: point.x,
            y: point.y,
            z: point.z,
            z_lb: point.z_lb,
            z_ub: point.z_ub,
            iterates: Vec::new(),
            ..*sol
        };
        sol.kkt_residuals_conic(&self.scale(prob), cones)
            .kkt_error()
    }

    pub(crate) fn scale(&self, prob: &QpProblem) -> QpProblem {
        let rows = |ts: &[Triplet], r: &[f64]| -> Vec<Triplet> {
            ts.iter()
                .map(|t| Triplet::new(t.row, t.col, t.val * (r[t.row] * self.x[t.col])))
                .collect()
        };
        let times = |v: &[f64], f: &[f64]| v.iter().zip(f).map(|(v, f)| v * f).collect();
        let bounds = |v: &[f64]| -> Vec<f64> {
            v.iter()
                .zip(&self.x)
                .map(|(&b, x)| if b.abs() < BOUND_INF { b / x } else { b })
                .collect()
        };
        let mut g = rows(&prob.g, &self.g);
        let mut h: Vec<f64> = times(&prob.h, &self.g);
        if !self.boosts.is_empty() {
            let mut pair: BTreeMap<(usize, usize), (f64, f64)> = BTreeMap::new();
            let boost_of: BTreeMap<usize, usize> = (self.boosts.iter().enumerate())
                .flat_map(|(k, b)| [(b.first, k), (b.other, k)])
                .collect();
            g.retain(|t| {
                let Some(&k) = boost_of.get(&t.row) else {
                    return true;
                };
                let (first, other) = pair.entry((k, t.col)).or_default();
                *(if t.row == self.boosts[k].first {
                    first
                } else {
                    other
                }) += t.val;
                false
            });
            for ((k, col), (first, other)) in pair {
                let b = &self.boosts[k];
                let (first, other) = b.apply(first, other);
                g.push(Triplet::new(b.first, col, first));
                g.push(Triplet::new(b.other, col, other));
            }
            self.boosts.iter().for_each(|b| b.on(&mut h));
        }
        QpProblem {
            n: prob.n,
            p_lower: prob
                .p_lower
                .iter()
                .map(|t| {
                    let f = self.x[t.row] / self.obj * self.x[t.col];
                    Triplet::new(t.row, t.col, t.val * f)
                })
                .collect(),
            c: prob
                .c
                .iter()
                .zip(&self.x)
                .map(|(c, x)| c * (x / self.obj))
                .collect(),
            a: rows(&prob.a, &self.a),
            b: times(&prob.b, &self.a),
            g,
            h,
            lb: bounds(&prob.lb),
            ub: bounds(&prob.ub),
        }
    }

    /// Whether a KKT system regularized by `reg` can have resolved a scaled
    /// solution this large: the curvature that put it there is about `1 / ‖x̂‖`,
    /// and a smaller one than `reg` is hidden behind it.
    pub(crate) fn resolve(&self, x: &[f64], reg: f64) -> bool {
        x.iter().all(|v| v.abs() * reg <= 1.0)
    }

    /// The caller's objective constant in the scaled problem's units.
    pub(crate) fn scale_objective(&self, v: f64) -> f64 {
        v / self.obj
    }

    pub(crate) fn scale_warm_start(&self, warm: &QpWarmStart) -> QpWarmStart {
        let map = |v: &[f64], f: &[f64], by: &dyn Fn(f64) -> f64| -> Vec<f64> {
            v.iter().zip(f).map(|(v, f)| v * by(*f)).collect()
        };
        let row = |r: f64| 1.0 / (self.obj * r);
        let bound = |x: f64| x / self.obj;
        let mut z = map(&warm.z, &self.g, &row);
        if !z.is_empty() {
            self.boosts.iter().for_each(|b| b.inverse().on(&mut z));
        }
        QpWarmStart {
            x: map(&warm.x, &self.x, &|x| 1.0 / x),
            y: map(&warm.y, &self.a, &row),
            z,
            z_lb: map(&warm.z_lb, &self.x, &bound),
            z_ub: map(&warm.z_ub, &self.x, &bound),
        }
    }

    /// Map a solution of the scaled problem back.
    pub(crate) fn restore(&self, mut sol: QpSolution) -> QpSolution {
        let times = |v: &mut [f64], f: &[f64], by: &dyn Fn(f64) -> f64| {
            v.iter_mut().zip(f).for_each(|(v, f)| *v *= by(*f));
        };
        // A Farkas ray proves `Aᵀy + Gᵀz = z_lb − z_ub` with `bᵀy + hᵀz < 0`:
        // the objective is not in it, and its length is arbitrary.
        let dual = if sol.status == QpStatus::PrimalInfeasible {
            1.0
        } else {
            self.obj
        };
        times(&mut sol.x, &self.x, &|x| x);
        times(&mut sol.y, &self.a, &|r| dual * r);
        if !sol.z.is_empty() {
            self.boosts.iter().for_each(|b| b.on(&mut sol.z));
        }
        times(&mut sol.z, &self.g, &|r| dual * r);
        times(&mut sol.z_lb, &self.x, &|x| dual / x);
        times(&mut sol.z_ub, &self.x, &|x| dual / x);
        sol.obj *= self.obj;
        for it in &mut sol.iterates {
            it.objective *= self.obj;
        }
        sol
    }
}
