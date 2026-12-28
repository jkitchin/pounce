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
//! robust fit in the logarithm, of the coefficients, the right-hand side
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
use std::cell::RefCell;
use std::collections::hash_map::DefaultHasher;
use std::collections::{BTreeMap, VecDeque};
use std::hash::{Hash, Hasher};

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

/// A row this much smaller than the largest may be what rounding left of a
/// cancelled one. Those that surely are have been cleared
/// ([`without_rows_left_over`]). One that was multiplied by a number since can
/// still be told from most data ([`whole_ratio`]). Its size is taken to say
/// nothing, it stays as small as it is, and these units are not used first
/// ([`Units::doubtful_rows`]).
const ROW_NOISE: f64 = 1e-13;

/// A row with a larger number than this is data, whatever the others are:
/// `x₁ + x₂ = x₃` beside one of `1e14`.
const LEFT: f64 = 1e-8;

/// A coefficient this much smaller than what it is added to is the rounding of
/// a computed one.
const ROUNDING: f64 = 1e-13;

/// The size of a few roundings of numbers near one.
const ROUNDINGS: f64 = 1e-14;

/// A constant this much smaller than the terms it is with asks for what zero
/// does, to within `tol` where those are near one.
pub(crate) const NOTHING: f64 = 1e-8;

/// The same for a limit on one variable alone. Its size is stated, and
/// `5e-10 ≤ x ≤ 1e-9` beside variables near one is data.
const NOTHING_ALONE: f64 = 1e-11;

/// A bound or a right-hand side this large stands for none, by the convention
/// of the NLP arm, and is no size. A box of `2e19` made it the size of both
/// variables of an LP, beside which a row that was off by half its terms held.
const NO_LIMIT: f64 = 1e19;

/// Factors outside `1 / FACTOR_MAX ..= FACTOR_MAX` are not units.
const FACTOR_MAX: f64 = 1e100;

/// How much larger than its other terms a row's right-hand side may stay. One
/// beyond that belongs to a row that is far from active, and sets its scale.
const LOOSE_ROW: f64 = 1e3;

/// Weight in the fit of the nearer end of a box around zero, or its only one.
/// The variable can be of any size beyond it: `x ≥ −1e-8` is `x ≥ 0` relaxed,
/// and with the full weight a model with such bounds (QSCFXM1 at
/// `bound_relax_factor = 1e-8`) was taken for one in units of `1e-8`. It still
/// decides where nothing else does.
const NEAR_END: f64 = 0.01;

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
    /// The sum of the objective's terms at `x`.
    value: f64,
    /// Whether a row was taken for rounding.
    doubtful_rows: bool,
}

/// `prob` with every row cleared that is what rounding left of a cancelled one,
/// `None` if it has none. A row inside a cone other than the orthant is kept.
///
/// A combination of rows less itself leaves the difference of two nearly equal
/// numbers, which is exact and has few significant bits: `−2^−57`, or `5·2^−56`.
/// The largest number of such a row had 18 at most in random combinations and
/// eliminations of rows in ordinary units, and 35 with units over eight decades.
/// Data has all 53, and written with one to three decimal digits no fewer than
/// 48. Multiplied by a number since, the row has as many, in ratios of small
/// whole numbers ([`whole_ratio`]); one of a size that rounding has beside
/// numbers near one is cleared too. Data written with up to six digits is in
/// such ratios as well, and nothing tells it apart: [`rows_not_held`] says so to
/// the caller. A cleared row reads `0 = 0` or `0 ≤ 1`.
pub(crate) fn without_rows_left_over(prob: &QpProblem, cones: &[ConeSpec]) -> Option<QpProblem> {
    /// More significant bits than this are data.
    const BITS: u32 = 36;
    let bits = |v: f64| match mantissa(v).to_bits() & ((1 << 52) - 1) {
        0 => 1,
        fraction => 53 - fraction.trailing_zeros(),
    };
    // The largest number of each column, the right-hand side last, and of each
    // row.
    let (n, me) = (prob.n, prob.m_eq());
    if cones.iter().map(|c| c.dim()).sum::<usize>() > prob.m_ineq() {
        return None;
    }
    let entries = || {
        let a = prob.a.iter().map(|t| (t.row, t.col, t.val));
        let g = prob.g.iter().map(|t| (me + t.row, t.col, t.val));
        let rhs = prob.b.iter().chain(&prob.h).enumerate();
        let rhs = rhs.filter(|(_, v)| v.abs() < NO_LIMIT);
        a.chain(g).chain(rhs.map(|(i, v)| (i, n, *v)))
    };
    let mut column = vec![0.0_f64; n + 1];
    let mut row = vec![0.0_f64; me + prob.m_ineq()];
    for (i, j, v) in entries() {
        column[j] = column[j].max(v.abs());
        row[i] = row[i].max(v.abs());
    }
    let few_bits = |v: f64| v <= LEFT && bits(v) <= BITS;
    let mut left: Vec<bool> = (row.iter())
        .map(|v| *v > 0.0 && (few_bits(*v) || *v <= ROUNDINGS))
        .collect();
    for (i, v) in prob.h.iter().enumerate() {
        left[me + i] &= *v < NO_LIMIT;
    }
    let mut first = me;
    for cone in cones {
        let of = first..first + cone.dim();
        first = of.end;
        if !matches!(cone, ConeSpec::Nonneg(_)) {
            left[of].fill(false);
        }
    }
    if !left.contains(&true) {
        return None;
    }
    for (i, j, v) in entries() {
        left[i] = left[i]
            && v.abs() <= ROW_NOISE * column[j]
            && (v == 0.0 || few_bits(row[i]) || whole_ratio(v, row[i]));
    }
    if !left.contains(&true) {
        return None;
    }
    let mut cleared = prob.clone();
    // The zeros stay, for a factorization that knows the pattern.
    for (first, ts) in [(0, &mut cleared.a), (me, &mut cleared.g)] {
        for t in ts.iter_mut().filter(|t| left[first + t.row]) {
            t.val = 0.0;
        }
    }
    for (first, rhs, empty) in [(0, &mut cleared.b, 0.0), (me, &mut cleared.h, 1.0)] {
        (rhs.iter_mut().zip(&left[first..]))
            .filter(|(_, left)| **left)
            .for_each(|(v, _)| *v = empty);
    }
    Some(cleared)
}

/// How many rows of an LP or QP that may be rounding, cleared or in doubt
/// ([`Units::doubtful_rows`]), `sol` does not satisfy in units of their own.
/// Nothing tells tiny data in round numbers from a remainder.
pub(crate) fn rows_not_held(prob: &QpProblem, sol: &QpSolution) -> usize {
    if without_rows_left_over(prob, &[]).is_none() && !Units::has_doubtful_rows(prob) {
        return 0;
    }
    let Some(units) = Units::of_every_row(prob, &[]) else {
        return 0;
    };
    let (scaled, sol) = (units.scale(prob), units.scale_solution(sol));
    let mut a = scaled.b.iter().map(|v| -v).collect::<Vec<_>>();
    let mut g = scaled.h.iter().map(|v| -v).collect::<Vec<_>>();
    scaled.a_mul_add(&sol.x, &mut a);
    scaled.g_mul_add(&sol.x, &mut g);
    let mut largest = vec![0.0_f64; a.len() + g.len()];
    let g_rows = prob.g.iter().map(|t| (a.len() + t.row, t.val));
    for (i, v) in prob.a.iter().map(|t| (t.row, t.val)).chain(g_rows) {
        largest[i] = largest[i].max(v.abs());
    }
    let off = a.iter().map(|v| v.abs()).chain(g.iter().copied());
    (off.zip(&largest))
        .filter(|(off, largest)| **largest > 0.0 && **largest <= LEFT && *off > 1e-4)
        .count()
}

/// `|v|` times the power of two that brings it into `[1, 2)`.
fn mantissa(v: f64) -> f64 {
    let normal = if v.is_subnormal() {
        v * 2.0_f64.powi(64)
    } else {
        v
    };
    f64::from_bits(normal.to_bits() & ((1 << 52) - 1) | 1.0_f64.to_bits())
}

/// Whether `v` is to `of` as two whole numbers up to `2^20` and a power of two.
///
/// What a cancellation leaves stays so when the row is multiplied by a number.
/// The simplest fraction had a denominator below `2^20.3` for each of 8800 such
/// rows but some eliminated in units over eight decades, and above `2^22` for
/// data that is random or in random units. `1.5e-15·x₁ ≤ 2.5e-15·x₂` is data that
/// passes for a remainder.
fn whole_ratio(v: f64, of: f64) -> bool {
    let ratio = mantissa(v) / mantissa(of);
    // The convergents `p / q` of its continued fraction.
    let (mut p, mut q) = ([1.0, ratio.floor()], [0.0, 1.0]);
    let mut rest = ratio.fract();
    while (ratio - p[1] / q[1]).abs() > 4.0 * f64::EPSILON * ratio {
        let next = rest.recip().floor();
        rest = rest.recip().fract();
        p = [p[1], next * p[1] + p[0]];
        q = [q[1], next * q[1] + q[0]];
        if q[1].is_nan() || q[1] > 1048576.0 {
            return false;
        }
    }
    true
}

/// The size of what is `v` at a point and can be `most`: an amount that is a
/// millionth of that is where a solve stops short of zero.
fn or_most(v: f64, most: f64) -> f64 {
    if v > 1e-6 * most { v } else { most }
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

/// The fit, in powers of two, of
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

/// A right-hand side or a bound.
struct Constant {
    /// Its term in the fit.
    term: usize,
    of: Beside,
    /// `log2` of it.
    size: f64,
    /// Whether it keeps what it is beside from zero. `x ≤ 1e15` says nothing
    /// about the size of `x`, and `x ≥ 10` does.
    forces: bool,
    /// Whether it is a limit on one variable alone: a bound, or an inequality
    /// with one entry. A size that is stated is not to be taken for the noise of
    /// a sum. An equality with one entry, `x = 0`, is as often the noise of one.
    alone: bool,
    side: f64,
}

/// What a [`Constant`] is beside.
enum Beside {
    Equality(usize),
    Inequality(usize),
    Variable(usize),
}

/// A size is needed to a factor of two or so: the iteration ends when no
/// unknown moves by more than this.
const FIT_TOL: f64 = 0.05;
const FIT_ITERATIONS: usize = 100;

/// A term's square counts up to this many powers of two from the fit, its
/// distance beyond, so that a coefficient left by rounding and a bound that
/// means "none" do not set the size of anything.
const FIT_NEAR: f64 = 4.0;

/// Steps of the line search, which is in one variable on a convex function that
/// is quadratic in pieces.
const FIT_LINE: usize = 6;

impl Fit {
    fn add(&mut self, at: [usize; 3], coef: [f64; 3], val: f64, sign: f64, w: f64) {
        if val != 0.0 && val.abs() < NO_LIMIT {
            let rhs = sign * val.abs().log2();
            self.terms.push(Term { at, coef, rhs, w });
        }
    }

    /// Weight of term `t` at error `e` in the quadratic that touches the loss there.
    fn weight(t: &Term, e: f64) -> f64 {
        match e.abs() {
            e if e > FIT_NEAR => t.w * FIT_NEAR / e,
            _ => t.w,
        }
    }

    /// [`Fit::solve`] without the constants that are the rounding of a zero.
    ///
    /// Of the rows of `QSCSD8` 198 have `1.1e-16` for a right-hand side and one
    /// has 5. With all of them the variables came out at `1e-15`, a size at
    /// which the 198 contradict one another. Such a constant is next to nothing
    /// beside its row where the others are met.
    fn solve_past_rounding(
        &mut self,
        prob: &QpProblem,
        constants: &[Constant],
        limits: &[(f64, f64)],
    ) -> Vec<f64> {
        let mut u = self.solve();
        let weights: Vec<f64> = constants.iter().map(|c| self.terms[c.term].w).collect();
        let mut dropped = vec![false; constants.len()];
        for _ in 0..4 {
            // The size of each constant beside the terms it is with, and of the
            // `x_j` that the cost and the curvature ask for beside `x_j`.
            let largest = |ts: &[Triplet], rows: usize| {
                let mut most = vec![f64::NEG_INFINITY; rows];
                for t in ts.iter().filter(|t| t.val != 0.0) {
                    most[t.row] = most[t.row].max(t.val.abs().log2() + u[t.col]);
                }
                most
            };
            let a = largest(&prob.a, prob.m_eq());
            let g = largest(&prob.g, prob.m_ineq());
            let beside: Vec<f64> = (constants.iter())
                .map(|c| match c.of {
                    Beside::Equality(i) => c.size - a[i],
                    Beside::Inequality(k) => c.size - g[k],
                    Beside::Variable(j) => c.size - u[j],
                })
                .collect();
            let mut curved = vec![f64::NEG_INFINITY; prob.n];
            for t in prob.p_lower.iter().filter(|t| t.val != 0.0) {
                for (j, k) in [(t.row, t.col), (t.col, t.row)] {
                    curved[j] = curved[j].max(t.val.abs().log2() + u[k]);
                }
            }
            // What a limit on the variable keeps it from is not asked for: with
            // `x ≥ 0` a cost of `1e9` beside a curvature of 1 asks for zero.
            let asked = (prob.c.iter().zip(&curved).zip(limits))
                .filter(|((c, p), _)| **c != 0.0 && p.is_finite())
                .map(|((c, p), limits)| (c, c.abs().log2() - p, limits))
                .filter(|(c, size, (lo, up))| match **c > 0.0 {
                    true => *lo <= 0.0 && lo.abs().log2() >= *size,
                    false => *up >= 0.0 && up.abs().log2() >= *size,
                })
                .map(|(_, size, _)| size);
            // A bound that the cost drives a variable to may be out of reach, so
            // it speaks only against what is rounding beside it.
            let driven = |c: &Constant| match c.of {
                Beside::Variable(j) if prob.c[j] < 0.0 => c.side == prob.ub_of(j),
                Beside::Variable(j) if prob.c[j] > 0.0 => c.side == prob.lb_of(j),
                _ => false,
            };
            let most = (constants.iter().zip(&beside))
                .filter(|(c, v)| (c.forces || driven(c)) && v.is_finite())
                .map(|(c, v)| match c.forces {
                    true => *v,
                    false => *v + (ROUNDINGS / NOTHING).log2(),
                })
                .chain(asked)
                .fold(0.0_f64, f64::max);
            let now: Vec<bool> = (constants.iter().zip(&beside))
                .map(|(c, v)| {
                    let nothing = if c.alone { NOTHING_ALONE } else { NOTHING };
                    *v <= most + nothing.log2()
                })
                .collect();
            if now == dropped {
                break;
            }
            for ((c, w), out) in constants.iter().zip(&weights).zip(&now) {
                self.terms[c.term].w = if *out { 0.0 } else { *w };
            }
            dropped = now;
            u = self.solve();
        }
        u
    }

    /// Nonlinear conjugate gradients on the loss, which is convex: where it
    /// ends does not depend on the units it starts from. Fitting squares with
    /// weights renewed after each fit was still 6 orders of magnitude short of
    /// it after 4 fits on a node LP.
    ///
    /// What the data leaves open stays at zero, the caller's units: the
    /// iteration starts there and moves within the range of the equations.
    fn solve(&self) -> Vec<f64> {
        let len = self.len;
        let zeros = || vec![0.0_f64; len + 1];
        let (mut u, mut p, mut last) = (zeros(), zeros(), zeros());
        let mut errors: Vec<f64> = self.terms.iter().map(|t| t.error(&u)).collect();
        let mut along = vec![0.0_f64; self.terms.len()];
        let mut rz = 0.0;
        for it in 0..FIT_ITERATIONS {
            let (mut diag, mut r) = (zeros(), zeros());
            for (t, e) in self.terms.iter().zip(&errors) {
                let w = Self::weight(t, *e);
                for k in 0..3 {
                    r[t.at[k]] -= t.coef[k] * w * e;
                    // The same unknown can stand in two slots.
                    let same: f64 = (0..3)
                        .filter(|l| t.at[*l] == t.at[k])
                        .map(|l| t.coef[l])
                        .sum();
                    diag[t.at[k]] += w * t.coef[k] * same;
                }
            }
            let z = |i: usize| if diag[i] > 0.0 { r[i] / diag[i] } else { 0.0 };
            let new: f64 = (0..len).map(|i| r[i] * z(i)).sum();
            let overlap: f64 = (0..len).map(|i| last[i] * z(i)).sum();
            let mut beta = if it == 0 {
                0.0
            } else {
                ((new - overlap) / rz).max(0.0)
            };
            if (0..len).map(|i| r[i] * (z(i) + beta * p[i])).sum::<f64>() <= 0.0 {
                beta = 0.0;
            }
            for i in 0..len {
                p[i] = z(i) + beta * p[i];
            }
            rz = new;
            last = r;
            for (a, t) in along.iter_mut().zip(&self.terms) {
                *a = (0..3).map(|k| t.coef[k] * p[t.at[k]]).sum();
            }
            let mut step = 0.0_f64;
            for _ in 0..FIT_LINE {
                let (mut slope, mut curvature) = (0.0, 0.0);
                for ((t, e), a) in self.terms.iter().zip(&errors).zip(&along) {
                    let e = e + step * a;
                    let w = Self::weight(t, e);
                    slope -= w * e * a;
                    curvature += w * a * a;
                }
                if !(curvature > 0.0) {
                    break;
                }
                let by = slope / curvature;
                step += by;
                if by.abs() <= 1e-2 * step.abs() {
                    break;
                }
            }
            let mut moved = 0.0_f64;
            for i in 0..len {
                u[i] += step * p[i];
                moved = moved.max((step * p[i]).abs());
            }
            if !(moved > FIT_TOL) {
                break;
            }
            for (e, a) in errors.iter_mut().zip(&along) {
                *e += step * a;
            }
        }
        u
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

/// The rows of each second-order cone that its constant rows alone put outside.
/// By how much is a width in the caller's units, as for any other constant row,
/// so the cone keeps them.
fn outside_by_constants(prob: &QpProblem, cones: &[ConeSpec]) -> Vec<std::ops::Range<usize>> {
    let mut constant = vec![true; prob.m_ineq()];
    for t in prob.g.iter().filter(|t| t.val != 0.0) {
        constant[t.row] = false;
    }
    let mut row = 0;
    let mut out = Vec::new();
    for cone in cones {
        let of = row..row + cone.dim();
        row = of.end;
        if matches!(cone, ConeSpec::SecondOrder(d) if *d > 0) && constant[of.start] {
            let tail = (of.start + 1..of.end).filter(|k| constant[*k]);
            if prob.h[of.start] < tail.fold(0.0_f64, |norm, k| norm.hypot(prob.h[k])) {
                out.push(of);
            }
        }
    }
    out
}

/// Removes the coefficients of `g` that are the rounding of a factor: nothing
/// beside another one in the same column, in a row that shares its scale. The
/// factor of a quadratic row is full of them where it should be zero, and they
/// say nothing about units.
fn drop_rounding(g: &mut Vec<Triplet>, scales: &[RowScale]) {
    let key = |t: &Triplet| {
        let [(p, cp), (q, cq)] = scales[t.row];
        (t.col, p, cp.to_bits(), q, cq.to_bits())
    };
    let mut largest = std::collections::HashMap::new();
    for t in g.iter() {
        let size: &mut f64 = largest.entry(key(t)).or_insert(0.0);
        *size = size.max(t.val.abs());
    }
    g.retain(|t| t.val.abs() > ROUNDING * largest[&key(t)]);
}

/// How many problems' units are kept: a solve goes back and forth between the
/// problem as given, presolved, and each of these scaled.
const KEEP: usize = 6;

thread_local! {
    /// The units last read on this thread, the latest used first.
    static KEPT: RefCell<VecDeque<([u64; 2], Option<Units>)>> = const { RefCell::new(VecDeque::new()) };
}

/// 128 bits that tell all that [`Units::read`] is given from anything else.
fn fingerprint(prob: &QpProblem, cones: &[ConeSpec], row_noise: f64) -> [u64; 2] {
    [0_u64, 1].map(|salt| {
        let mut to = DefaultHasher::new();
        (salt, prob.n, row_noise.to_bits()).hash(&mut to);
        for ts in [&prob.p_lower, &prob.a, &prob.g] {
            ts.len().hash(&mut to);
            for t in ts {
                (t.row, t.col, t.val.to_bits()).hash(&mut to);
            }
        }
        for vs in [&prob.c, &prob.b, &prob.h, &prob.lb, &prob.ub] {
            vs.len().hash(&mut to);
            vs.iter().for_each(|v| v.to_bits().hash(&mut to));
        }
        for cone in cones {
            std::mem::discriminant(cone).hash(&mut to);
            match cone {
                ConeSpec::Nonneg(n) | ConeSpec::SecondOrder(n) | ConeSpec::Psd(n) => {
                    n.hash(&mut to)
                }
                ConeSpec::Power(alpha) => alpha.to_bits().hash(&mut to),
                ConeSpec::Exponential => {}
            }
        }
        to.finish()
    })
}

impl Units {
    /// The natural units of `prob`, whose inequality rows are in the product of
    /// `cones`, and in the orthant beyond them. `None` if the data does not
    /// give any.
    pub(crate) fn of(prob: &QpProblem, cones: &[ConeSpec]) -> Option<Units> {
        Self::kept_or_read(prob, cones, ROW_NOISE)
    }

    /// [`Units::of`] with every row taken for data, however small.
    pub(crate) fn of_every_row(prob: &QpProblem, cones: &[ConeSpec]) -> Option<Units> {
        Self::kept_or_read(prob, cones, 0.0)
    }

    /// [`Units::read`], or what it gave the last time for the same data. One solve
    /// asks for the units of each problem that it handles many times: to choose
    /// them, for the stopping rule and for every residual that is reported.
    fn kept_or_read(prob: &QpProblem, cones: &[ConeSpec], row_noise: f64) -> Option<Units> {
        let key = fingerprint(prob, cones, row_noise);
        let kept = KEPT.with_borrow_mut(|kept| {
            let at = kept.iter().position(|(k, _)| *k == key)?;
            let entry = kept.remove(at)?;
            kept.push_front(entry);
            kept.front().map(|(_, units)| units.clone())
        });
        kept.unwrap_or_else(|| {
            let units = Self::read(prob, cones, row_noise);
            KEPT.with_borrow_mut(|kept| {
                kept.truncate(KEEP - 1);
                kept.push_front((key, units.clone()));
            });
            units
        })
    }

    fn read(prob: &QpProblem, cones: &[ConeSpec], row_noise: f64) -> Option<Units> {
        let (n, me, mi) = (prob.n, prob.m_eq(), prob.m_ineq());
        let covered: usize = cones.iter().map(|c| c.dim()).sum();
        if covered > mi {
            return None;
        }
        let short = outside_by_constants(prob, cones);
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
        let mut orthant = vec![false; mi];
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
                    orthant[first..first + d].fill(true);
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
        if cones.iter().any(|c| !matches!(c, ConeSpec::Nonneg(_))) {
            drop_rounding(&mut g, &scales);
        }
        let mut diagonal = vec![0.0_f64; n];
        for t in prob.p_lower.iter().filter(|t| t.row == t.col) {
            diagonal[t.row] += t.val;
        }
        // As for a factor: next to nothing beside the two curvatures.
        let rounding = |t: &Triplet| {
            let size = diagonal[t.row].abs().sqrt() * diagonal[t.col].abs().sqrt();
            t.row != t.col && t.val.abs() <= ROUNDING * size
        };

        let mut fit = Fit {
            terms: Vec::new(),
            len,
        };
        let none = len;
        let one = [1.0, 1.0, 0.0];
        for t in &prob.a {
            fit.add([t.col, n + t.row, none], one, t.val, -1.0, 1.0);
        }
        // The constants of the model: what each is beside, and whether it keeps
        // that from zero.
        let mut constants: Vec<Constant> = Vec::new();
        let mut g_terms = vec![0; prob.m_ineq()];
        for t in g.iter().filter(|t| t.val != 0.0) {
            g_terms[t.row] += 1;
        }
        let mut note = |fit: &Fit, of: Beside, val: f64, forces: bool| {
            if val != 0.0 && val.abs() < NO_LIMIT {
                constants.push(Constant {
                    term: fit.terms.len(),
                    size: val.abs().log2(),
                    forces,
                    alone: match of {
                        Beside::Equality(_) => false,
                        Beside::Inequality(k) => g_terms[k] == 1,
                        Beside::Variable(_) => true,
                    },
                    of,
                    side: val,
                });
            }
        };
        for (i, b) in prob.b.iter().enumerate() {
            note(&fit, Beside::Equality(i), *b, true);
            fit.add([none, n + i, none], one, *b, -1.0, 1.0);
        }
        for t in &g {
            let [(p, cp), (q, cq)] = scales[t.row];
            fit.add([t.col, p, q], [1.0, cp, cq], t.val, -1.0, 1.0);
        }
        for (k, (h, [(p, cp), (q, cq)])) in h.iter().zip(&scales).enumerate() {
            if !short.iter().any(|of| of.contains(&k)) {
                if orthant[k] {
                    note(&fit, Beside::Inequality(k), *h, *h < 0.0);
                }
                fit.add([none, *p, *q], [0.0, *cp, *cq], *h, -1.0, 1.0);
            }
        }
        for t in prob.p_lower.iter().filter(|t| !rounding(t)) {
            fit.add([t.row, t.col, v], [1.0, 1.0, -1.0], t.val, -1.0, 1.0);
        }
        for (j, c) in prob.c.iter().enumerate() {
            fit.add([j, none, v], [1.0, 0.0, -1.0], *c, -1.0, 1.0);
        }
        // A bound is a row of its own. Its scale is eliminated, which leaves
        // half the weight.
        for j in 0..n {
            let (lo, up) = (prob.lb_of(j), prob.ub_of(j));
            let around_zero = lo <= 0.0 && up >= 0.0;
            for (end, other) in [(lo, up), (up, lo)] {
                let far = other.abs() < NO_LIMIT && end.abs() >= other.abs();
                let w = if around_zero && !far { NEAR_END } else { 0.5 };
                let nearer = end.abs() <= other.abs();
                note(&fit, Beside::Variable(j), end, !around_zero && nearer);
                fit.add([j, none, none], [1.0, 0.0, 0.0], end, 1.0, w);
            }
        }
        let mut limits: Vec<(f64, f64)> = (0..n).map(|j| (prob.lb_of(j), prob.ub_of(j))).collect();
        for t in (g.iter()).filter(|t| t.val != 0.0 && orthant[t.row] && g_terms[t.row] == 1) {
            let (limit, (lo, up)) = (h[t.row] / t.val, &mut limits[t.col]);
            match t.val > 0.0 {
                true => *up = up.min(limit),
                false => *lo = lo.max(limit),
            }
        }
        let u = fit.solve_past_rounding(prob, &constants, &limits);
        let x: Vec<f64> = u[..n].iter().map(|u| exp2(*u)).collect();

        // A row with a scale of its own is measured by its largest term, a
        // constant one, whose violation is a width in the caller's units, by
        // none.
        let size_rows = |ts: &[Triplet], rhs: &[f64]| {
            let mut largest = vec![0.0_f64; rhs.len()];
            for t in ts {
                largest[t.row] = largest[t.row].max(t.val.abs() * x[t.col]);
            }
            let of = |(size, h): (f64, &f64)| {
                let h = if h.abs() < NO_LIMIT { h.abs() } else { 0.0 };
                (size > 0.0).then(|| size.max(h / LOOSE_ROW))
            };
            largest.into_iter().zip(rhs).map(of).collect::<Vec<_>>()
        };
        let a = size_rows(&prob.a, &prob.b);
        let g = size_rows(&prob.g, &prob.h);
        let most = (a.iter().chain(&g).flatten()).fold(0.0_f64, |m, v| m.max(*v));
        // A row of `1e-320` beside one near one is no remainder of it, but no
        // factor brings it to its size. It stays small too.
        let beyond = (1.0 / FACTOR_MAX).min(most * row_noise);
        let doubtful = |ts: &[Triplet], rhs: &[f64], size: &[Option<f64>]| {
            let mut doubtful: Vec<bool> = (size.iter())
                .map(|size| size.is_some_and(|v| v <= most * row_noise && v > beyond))
                .collect();
            if doubtful.contains(&true) {
                let mut largest: Vec<f64> = rhs.to_vec();
                for t in ts {
                    if t.val.abs() > largest[t.row].abs() {
                        largest[t.row] = t.val;
                    }
                }
                let of_rhs = rhs.iter().copied().enumerate();
                for (i, v) in ts.iter().map(|t| (t.row, t.val)).chain(of_rhs) {
                    doubtful[i] = doubtful[i]
                        && largest[i].abs() <= LEFT
                        && (v == 0.0 || whole_ratio(v, largest[i]));
                }
            }
            doubtful
        };
        let mut small_a = doubtful(&prob.a, &prob.b, &a);
        let mut small_g = doubtful(&prob.g, &prob.h, &g);
        let doubtful_rows = small_a.iter().chain(&small_g).any(|v| *v);
        for (small, size) in [(&mut small_a, &a), (&mut small_g, &g)] {
            for (small, size) in small.iter_mut().zip(size) {
                *small |= size.is_some_and(|v| v <= beyond);
            }
        }
        let factor = |(size, small): (&Option<f64>, &bool)| match size {
            Some(_) if *small => exp2(-most.log2()),
            Some(v) => exp2(-v.log2()),
            None => 1.0,
        };
        let mut rows: Vec<f64> = g.iter().zip(&small_g).map(factor).collect();
        let mut row = 0;
        for cone in cones {
            let of = row..row + cone.dim();
            row = of.end;
            if matches!(cone, ConeSpec::Nonneg(_)) {
                continue;
            }
            let size = (g[of.clone()].iter().flatten().copied()).reduce(f64::max);
            let own = of.clone().any(|i| g[i].is_some() && !small_g[i]);
            let short = short.contains(&of);
            for i in of.clone() {
                let [(p, cp), (q, cq)] = scales[i];
                rows[i] = match cone {
                    _ if short => 1.0,
                    _ if !own => factor((&size, &true)),
                    ConeSpec::SecondOrder(_) => exp2(u[p]),
                    // Each factor is rounded, not their product.
                    _ => 2.0_f64.powf(cp * u[p].round() + cq * u[q].round()),
                };
            }
            boosts.retain(|(_, b)| !of.contains(&b.first) || (own && !short));
        }
        let linear = prob.c.iter().zip(&x).map(|(c, x)| (c * x).abs());
        let quadratic = (prob.p_lower.iter()).map(|t| (t.val * x[t.row] * x[t.col]).abs());
        let (obj, value) =
            (linear.chain(quadratic)).fold((0.0_f64, 0.0), |(most, sum), v| (most.max(v), sum + v));
        let units = Units {
            a: a.iter().zip(&small_a).map(factor).collect(),
            g: rows,
            boosts: (boosts.into_iter())
                .map(|(t, b)| Boost { t: exp2(u[t]), ..b })
                .collect(),
            obj: if obj > 0.0 { exp2(obj.log2()) } else { 1.0 },
            value,
            x,
            doubtful_rows,
        };
        let usable = |v: f64| v > 1.0 / FACTOR_MAX && v < FACTOR_MAX;
        let all = (units.x.iter().chain(&units.a).chain(&units.g).copied())
            .chain(units.boosts.iter().map(|b| b.t))
            .chain([units.obj]);
        all.into_iter().all(usable).then_some(units)
    }

    /// Whether some rows are so small beside the others that they were taken for
    /// rounding. A solve as given gets both kinds right far more often than not:
    /// its regularization hides rows of `1e-17` and leaves those of `1e-8`.
    pub(crate) fn doubtful_rows(&self) -> bool {
        self.doubtful_rows
    }

    /// [`Units::doubtful_rows`] of an LP or QP, without the fit for one whose
    /// rows are ordinary or of like size as they are given.
    pub(crate) fn has_doubtful_rows(prob: &QpProblem) -> bool {
        let mut a = vec![0.0_f64; prob.m_eq()];
        let mut g = vec![0.0_f64; prob.m_ineq()];
        for (rows, ts) in [(&mut a, &prob.a), (&mut g, &prob.g)] {
            for t in ts {
                rows[t.row] = rows[t.row].max(t.val.abs());
            }
        }
        let sizes = || a.iter().chain(&g).filter(|v| **v > 0.0);
        let most = sizes().fold(0.0_f64, |m, v| m.max(*v));
        sizes().any(|v| *v <= LEFT && *v < 1e-8 * most)
            && Units::of(prob, &[]).is_some_and(|units| units.doubtful_rows())
    }

    /// The size of the objective's largest term.
    pub(crate) fn objective(&self) -> f64 {
        self.obj
    }

    /// How many times larger a residual can be in the caller's units, and at
    /// least one.
    pub(crate) fn largest(&self) -> f64 {
        let rows = self.a.iter().chain(&self.g).map(|r| 1.0 / r);
        rows.chain(self.x.iter().copied()).fold(1.0, f64::max)
    }

    /// Units read off an answer `x` to an LP or QP, `None` at zero. The size of
    /// `x_j` is the most it can be and still not stand out in a row it is in,
    /// nor in the objective. That of a row is its largest term at `x`, or, where
    /// all of them are next to nothing, at those sizes.
    ///
    /// No constant has a say in them, so none that is noise does. Every size
    /// changes with the units the model is stated in as `x_j` does itself.
    pub(crate) fn at_point(prob: &QpProblem, x: &[f64]) -> Option<Units> {
        /// How many rows away a size is felt.
        const PASSES: usize = 2;
        let point: Vec<f64> = x.iter().map(|v| v.abs()).collect();
        let mut size = point.clone();
        if size.len() != prob.n || !size.iter().all(|v| v.is_finite()) {
            return None;
        }
        let rows = |ts: &[Triplet], size: &[f64], rows: usize| {
            let mut row = vec![0.0_f64; rows];
            for t in ts {
                row[t.row] = row[t.row].max(t.val.abs() * size[t.col]);
            }
            row
        };
        // Not the terms of the curvature one by one: on the way along a ray they
        // grow with its square and cancel.
        let mut px = vec![0.0; prob.n];
        prob.p_mul_add(x, &mut px);
        let curved: f64 = px.iter().zip(x).map(|(p, x)| p * x).sum();
        let linear = prob.c.iter().zip(x).map(|(c, x)| (c * x).abs());
        let value = linear.sum::<f64>() + curved.abs();
        // By its cost and by its curvature.
        let mut unseen: Vec<f64> = prob.c.iter().map(|c| value / c.abs()).collect();
        for t in (prob.p_lower.iter()).filter(|t| t.row == t.col && t.val != 0.0) {
            unseen[t.row] = unseen[t.row].min((value / t.val.abs()).sqrt());
        }
        for _ in 0..PASSES {
            let a = rows(&prob.a, &size, prob.m_eq());
            let g = rows(&prob.g, &size, prob.m_ineq());
            for (ts, row) in [(&prob.a, &a), (&prob.g, &g)] {
                for t in ts.iter().filter(|t| t.val != 0.0) {
                    size[t.col] = size[t.col].max(row[t.row] / t.val.abs());
                }
            }
            for (size, most) in size.iter_mut().zip(&unseen).filter(|(_, v)| v.is_finite()) {
                *size = size.max(*most);
            }
        }
        let unit = |v: f64| {
            if v > 0.0 && v.is_finite() {
                exp2(v.log2())
            } else {
                1.0
            }
        };
        let x: Vec<f64> = size.iter().map(|v| unit(*v)).collect();
        let of_rows = |ts: &[Triplet], m: usize| -> Vec<f64> {
            let (at_x, at_most) = (rows(ts, &point, m), rows(ts, &x, m));
            let sizes = at_x.into_iter().zip(at_most);
            sizes
                .map(|(v, most)| 1.0 / unit(or_most(v, most)))
                .collect()
        };
        let (a, g) = (
            of_rows(&prob.a, prob.m_eq()),
            of_rows(&prob.g, prob.m_ineq()),
        );
        (value > 0.0).then(|| Units {
            a,
            g,
            boosts: Vec::new(),
            obj: unit(value),
            value,
            x,
            doubtful_rows: false,
        })
    }

    /// The error of `sol` in these units, which are those of [`Units::at_point`]
    /// it: its KKT residuals, nothing taken off for rounding, and what the rows
    /// it violates are worth by their multipliers beside the objective.
    pub(crate) fn error_at_point(&self, prob: &QpProblem, sol: &QpSolution) -> f64 {
        let mut a = prob.b.iter().map(|v| -v).collect::<Vec<_>>();
        let mut g = prob.h.iter().map(|v| -v).collect::<Vec<_>>();
        prob.a_mul_add(&sol.x, &mut a);
        prob.g_mul_add(&sol.x, &mut g);
        let equalities = a.iter().zip(&sol.y).map(|(r, y)| (r * y).abs());
        let inequalities = g.iter().zip(&sol.z).map(|(r, z)| r.max(0.0) * z.abs());
        let worth: f64 = equalities.chain(inequalities).sum();
        self.raw_kkt_error(prob, sol).max(worth / self.obj)
    }

    /// How far apart the rows and bounds that the Farkas ray `(y, z)` combines
    /// are beside their terms at `x`, in these units, which are those of
    /// [`Units::at_point`] it.
    pub(crate) fn contradiction(
        &self,
        prob: &QpProblem,
        x: &[f64],
        (y, z): (&[f64], &[f64]),
    ) -> f64 {
        let (lb, ub) = crate::certificate::farkas_bound_multipliers(prob, y, z);
        let mut apart = 0.0;
        let mut size = 0.0;
        let mut add = |multiplier: f64, side: f64, unit: f64| {
            if multiplier != 0.0 {
                apart -= multiplier * side;
                size += multiplier.abs() * unit;
            }
        };
        for (multipliers, sides, factors) in [(y, &prob.b, &self.a), (z, &prob.h, &self.g)] {
            for ((multiplier, side), factor) in multipliers.iter().zip(sides).zip(factors) {
                add(*multiplier, *side, 1.0 / factor);
            }
        }
        for (j, (x, most)) in x.iter().zip(&self.x).enumerate() {
            let size = or_most(x.abs(), *most);
            add(lb[j], -prob.lb_of(j), size);
            add(ub[j], prob.ub_of(j), size);
        }
        apart / size
    }

    /// Whether solving `prob` as given is wasted: its objective is small in
    /// value, so that a gap within `tol` says nothing, or in its coefficients,
    /// to which the stopping rule tightens `tol`.
    pub(crate) fn small_objective(&self, prob: &QpProblem) -> bool {
        let unit = crate::qp::cost_unit(prob);
        unit > 0.0 && unit.min(self.value) < SMALL_OBJECTIVE
    }

    /// Whether the objective, which is small, is all that is not near one.
    pub(crate) fn near_one_but_for_objective(&self, prob: &QpProblem) -> bool {
        let near_one = |v: &f64| (SMALL_ROW..=1.0 / SMALL_ROW).contains(v);
        self.obj < SMALL_OBJECTIVE
            && !self.doubtful_rows
            && !self.small_rows(prob)
            && self.x.iter().all(near_one)
    }

    /// Units that differ from the caller's in the objective alone, if that is
    /// small. A model whose rows and variables are near one keeps them bit for
    /// bit: with all of them restated CONT-300 of Maros-Meszaros took 31
    /// iterations for 15. In any other the variables' sizes are in doubt, and the
    /// objective's is that of its coefficients.
    pub(crate) fn objective_only(&self, prob: &QpProblem) -> Option<Units> {
        let unit = crate::qp::cost_unit(prob);
        if self.near_one_but_for_objective(prob) {
            Some(self.of_objective(self.obj))
        } else {
            (unit > 0.0 && unit < SMALL_OBJECTIVE).then(|| self.of_objective(exp2(unit.log2())))
        }
    }

    /// Units that are one but for the objective's.
    fn of_objective(&self, obj: f64) -> Units {
        Units {
            x: vec![1.0; self.x.len()],
            a: vec![1.0; self.a.len()],
            g: vec![1.0; self.g.len()],
            boosts: Vec::new(),
            obj,
            ..self.clone()
        }
    }

    /// Whether `tol` in the caller's units means about what it does in these.
    pub(crate) fn ordinary(&self, prob: &QpProblem) -> bool {
        let x_max = self.x.iter().fold(0.0_f64, |m, x| m.max(*x));
        // Stationarity in `x_j` has the size of the objective per unit of `x_j`.
        !self.small_rows(prob) && self.obj >= SMALL_OBJECTIVE && self.obj / x_max >= SMALL_ROW
    }

    /// Whether a row or a bound is small in the caller's units.
    fn small_rows(&self, prob: &QpProblem) -> bool {
        // A row's factor is the inverse of its size, a bound's size is its
        // variable's.
        let bounded = |j: usize| prob.lb_of(j).abs().min(prob.ub_of(j).abs()) < NO_LIMIT;
        self.a.iter().chain(&self.g).any(|r| *r > 1.0 / SMALL_ROW)
            || (0..self.x.len()).any(|j| self.x[j] < SMALL_ROW && bounded(j))
    }

    /// `sol` in these units.
    fn scale_solution(&self, sol: &QpSolution) -> QpSolution {
        let point = self.scale_warm_start(&QpWarmStart {
            x: sol.x.clone(),
            y: sol.y.clone(),
            z: sol.z.clone(),
            z_lb: sol.z_lb.clone(),
            z_ub: sol.z_ub.clone(),
        });
        QpSolution {
            x: point.x,
            y: point.y,
            z: point.z,
            z_lb: point.z_lb,
            z_ub: point.z_ub,
            iterates: Vec::new(),
            ..*sol
        }
    }

    /// [`Units::kkt_error`] with nothing taken off for rounding. At a point on
    /// its way to infinity all of the error can be that.
    pub(crate) fn raw_kkt_error(&self, prob: &QpProblem, sol: &QpSolution) -> f64 {
        let sol = self.scale_solution(sol);
        sol.kkt_residuals(&self.scale(prob)).kkt_error()
    }

    /// The largest violation of a row, a cone or a bound in these units.
    pub(crate) fn primal_error(
        &self,
        prob: &QpProblem,
        cones: &[ConeSpec],
        sol: &QpSolution,
    ) -> f64 {
        let sol = self.scale_solution(sol);
        let r = sol.kkt_residuals_conic(&self.scale(prob), cones);
        r.primal_infeasibility.max(r.bound_violation)
    }

    /// The largest KKT residual of `sol` in these units.
    pub(crate) fn kkt_error(&self, prob: &QpProblem, cones: &[ConeSpec], sol: &QpSolution) -> f64 {
        let sol = self.scale_solution(sol);
        let prob = self.scale(prob);
        if !cones.iter().all(|c| matches!(c, ConeSpec::Nonneg(_))) {
            return sol.kkt_residuals_conic(&prob, cones).kkt_error();
        }
        // Read as the solver reports it: a multiplier split between two copies
        // of a row is no error, and neither is rounding. Not divided by a unit
        // of the objective, which is one here.
        let r = sol.kkt_residuals_above_floor(&prob);
        let (dual, gap) = crate::qp::report_units(&prob);
        (r.primal_infeasibility.max(r.bound_violation))
            .max(r.dual_infeasibility * dual)
            .max(r.complementarity * gap)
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

#[cfg(test)]
mod tests {
    use super::*;

    /// What is kept is what is read, also where two models differ in one number
    /// or in their cones alone, and after others have taken its place.
    #[test]
    fn the_units_kept_are_those_of_the_same_data() {
        let model = |b: f64, ub: f64| QpProblem {
            n: 2,
            p_lower: vec![Triplet::new(0, 0, 1e-6)],
            c: vec![1e-4, 1e3],
            a: vec![Triplet::new(0, 0, 1e-9), Triplet::new(0, 1, 1e-3)],
            b: vec![b],
            g: vec![Triplet::new(0, 0, 1.0), Triplet::new(1, 1, 1e5)],
            h: vec![1e6, 1.0],
            lb: vec![0.0; 2],
            ub: vec![1e9, ub],
        };
        let soc = [ConeSpec::SecondOrder(2)];
        let models: Vec<QpProblem> = (0..2 * KEEP as i32)
            .flat_map(|k| [model(10_f64.powi(k), 1.0), model(1.0, 10_f64.powi(k + 1))])
            .collect();
        for _ in 0..2 {
            for prob in &models {
                for cones in [&[][..], &soc] {
                    for (noise, kept) in [
                        (ROW_NOISE, Units::of(prob, cones)),
                        (0.0, Units::of_every_row(prob, cones)),
                        (ROW_NOISE, Units::of(prob, cones)),
                    ] {
                        assert_eq!(kept, Units::read(prob, cones, noise));
                    }
                }
            }
        }
        KEPT.with_borrow(|kept| assert_eq!(kept.len(), KEEP));
        let mut seen: Vec<[u64; 2]> = (models.iter())
            .flat_map(|p| [fingerprint(p, &[], 0.0), fingerprint(p, &soc, 0.0)])
            .collect();
        let all = seen.len();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), all);
    }
}
