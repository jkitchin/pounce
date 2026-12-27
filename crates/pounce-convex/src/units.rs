//! Solving a problem whose objective is tiny in the caller's units in units of
//! its own.
//!
//! The stopping rule tightens `tol` with the unit of the objective's
//! coefficients ([`crate::qp::objective_units`]), so the *verdict* does not
//! depend on it. That leaves two gaps:
//!
//! * The iteration still runs on the data as given. With `‖P‖, ‖c‖ ~ 1e-12` it
//!   chases residuals of `1e-20` beside constraint data of order one, never
//!   gets there, and ends at the iteration limit with an `x` that is wrong in
//!   the first digit.
//! * The duality gap is in units of the objective's *value*, coefficient times
//!   `x`. For `x ~ 1e-6` that is far below the coefficient, and a gap within
//!   `tol` says nothing: the solve stopped after a few steps, reported
//!   `Optimal`, and `x` was wrong by as much as its own size.
//!
//! Substituting `x = ω x̂` and dividing the objective by its natural value `v`
//! removes both. The feasible set and the rows are untouched, so this is valid
//! for every cone. Both factors are powers of two and at most one, so the
//! substitution is exact, and `tol` on the scaled problem is never looser on
//! the gap than `tol` on the original.

use crate::ipm::QpWarmStart;
use crate::qp::{BOUND_INF, QpProblem, QpSolution, QpStatus, Triplet};

/// Size of the largest objective term, as [`Units::of`] estimates it, below which
/// a problem is solved in its own units. This is not the optimal value.
///
/// The gap is held to an absolute `tol` and `x` is good to about its square
/// root, so with `tol = 1e-8` an objective of `1e-4` left `x` two digits. Above
/// this value the data is used as given, bit for bit: an objective within a
/// factor ten of one is in ordinary units, and there is nothing to gain.
const SMALL_OBJECTIVE: f64 = 0.1;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Units {
    /// `x = x_unit · x̂`.
    x: f64,
    /// The objective is `obj` times the scaled problem's.
    obj: f64,
}

/// The largest power of two that is at most `v`, for a positive normal `v`.
fn pow2(v: f64) -> f64 {
    2.0_f64.powi(v.log2().floor() as i32)
}

impl Units {
    /// The units to solve `prob` in, or `None` to solve it as given.
    pub(crate) fn of(prob: &QpProblem) -> Option<Units> {
        if smallest_objective(prob) >= SMALL_OBJECTIVE {
            return None;
        }
        let sizes = variable_sizes(prob);
        let x = sizes.iter().fold(0.0_f64, |m, v| m.max(*v)).min(1.0);
        let x = if x > f64::MIN_POSITIVE { pow2(x) } else { 1.0 };
        // An objective is a sum of `c_j x_j` and `P_ij x_i x_j`. A variable
        // larger than one is taken at one, as `x_unit` is.
        let size = |j: usize| sizes[j].min(1.0);
        let linear = prob
            .c
            .iter()
            .enumerate()
            .fold(0.0_f64, |m, (j, c)| m.max(c.abs() * size(j)));
        let obj = prob.p_lower.iter().fold(linear, |m, t| {
            m.max(t.val.abs() * size(t.row) * size(t.col))
        });
        if !(obj > f64::MIN_POSITIVE && obj < SMALL_OBJECTIVE) {
            return None;
        }
        Some(Units { x, obj: pow2(obj) })
    }

    pub(crate) fn scale(&self, prob: &QpProblem) -> QpProblem {
        let times = |ts: &[Triplet], f: f64| -> Vec<Triplet> {
            ts.iter()
                .map(|t| Triplet::new(t.row, t.col, t.val * f))
                .collect()
        };
        let bounds = |v: &[f64]| -> Vec<f64> {
            v.iter()
                .map(|&b| if b.abs() < BOUND_INF { b / self.x } else { b })
                .collect()
        };
        QpProblem {
            n: prob.n,
            p_lower: times(&prob.p_lower, self.x / self.obj * self.x),
            c: prob.c.iter().map(|v| v * (self.x / self.obj)).collect(),
            a: times(&prob.a, self.x),
            b: prob.b.clone(),
            g: times(&prob.g, self.x),
            h: prob.h.clone(),
            lb: bounds(&prob.lb),
            ub: bounds(&prob.ub),
        }
    }

    /// Whether the rows, and so a proof that they cannot hold, are the caller's.
    pub(crate) fn keep_rows(&self) -> bool {
        self.x == 1.0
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
        let times = |v: &[f64], f: f64| v.iter().map(|a| a * f).collect::<Vec<_>>();
        QpWarmStart {
            x: times(&warm.x, 1.0 / self.x),
            y: times(&warm.y, 1.0 / self.obj),
            z: times(&warm.z, 1.0 / self.obj),
            z_lb: times(&warm.z_lb, self.x / self.obj),
            z_ub: times(&warm.z_ub, self.x / self.obj),
        }
    }

    /// Map a solution of the scaled problem back.
    pub(crate) fn restore(&self, mut sol: QpSolution) -> QpSolution {
        let times = |v: &mut [f64], f: f64| v.iter_mut().for_each(|a| *a *= f);
        // A Farkas ray proves `Aᵀy + Gᵀz = z_lb − z_ub` with `bᵀy + hᵀz < 0`:
        // the objective is not in it, and its length is arbitrary.
        let dual = if sol.status == QpStatus::PrimalInfeasible {
            1.0
        } else {
            self.obj
        };
        times(&mut sol.x, self.x);
        times(&mut sol.y, dual);
        times(&mut sol.z, dual);
        times(&mut sol.z_lb, dual / self.x);
        times(&mut sol.z_ub, dual / self.x);
        sol.obj *= self.obj;
        for it in &mut sol.iterates {
            it.objective *= self.obj;
        }
        sol
    }
}

/// A value the objective's natural size is not below: every coefficient at the
/// smallest `‖x‖∞` its row, box or curvature admits. Costs one pass over the
/// data, and settles the question for every problem in ordinary units.
fn smallest_objective(prob: &QpProblem) -> f64 {
    let max_abs = |v: &[f64]| v.iter().fold(0.0_f64, |m, a| m.max(a.abs()));
    let mut x = 0.0_f64;
    let mut see = |v: f64| {
        if v.is_finite() {
            x = x.max(v);
        }
    };
    for (rows, rhs) in [(&prob.a, &prob.b), (&prob.g, &prob.h)] {
        let mut most = vec![0.0_f64; rhs.len()];
        for t in rows {
            most[t.row] = most[t.row].max(t.val.abs());
        }
        for (m, r) in most.iter().zip(rhs) {
            see(r.abs() / m);
        }
    }
    for b in prob.lb.iter().chain(&prob.ub) {
        if b.abs() < BOUND_INF {
            see(b.abs());
        }
    }
    let p = prob.p_lower.iter().fold(0.0_f64, |m, t| m.max(t.val.abs()));
    let c = max_abs(&prob.c);
    see(c / p);
    let x = if x > 0.0 { x.min(1.0) } else { 1.0 };
    c.max(p * x) * x
}

/// The size each variable is expected to reach, read off the equilibrated data:
/// there every coefficient is about one, so the largest right-hand side, bound
/// or unconstrained minimizer is the size of the scaled variables, and the
/// column scales carry it to each of them. Infinite when the data does not say.
///
/// A variable may turn out larger, along a direction flatter than any
/// coefficient says; see [`Units::resolve`].
fn variable_sizes(prob: &QpProblem) -> Vec<f64> {
    let (scaled, scaling) = crate::equilibrate::equilibrate(prob);
    let mut size = 0.0_f64;
    let bounds = scaled.lb.iter().chain(&scaled.ub);
    for v in scaled.b.iter().chain(&scaled.h).chain(bounds) {
        if v.abs() < BOUND_INF {
            size = size.max(v.abs());
        }
    }
    let mut diag = vec![0.0_f64; prob.n];
    for t in scaled.p_lower.iter().filter(|t| t.row == t.col) {
        diag[t.row] += t.val;
    }
    for (c, d) in scaled.c.iter().zip(&diag) {
        if *d > 0.0 {
            size = size.max(c.abs() / d);
        }
    }
    if size == 0.0 {
        size = f64::INFINITY;
    }
    scaling.dcol().iter().map(|d| d * size).collect()
}
