//! Which inequality rows and variable bounds hold a returned point in place.
//!
//! The active set a sensitivity is built on has to be read off an
//! interior-point solution, and no such solution carries an exact zero. An
//! *inactive* constraint keeps the multiplier `z = μ/s`, so comparing `z` with a
//! fixed number compares `μ/s` with it: at the default tolerance a slack of
//! `0.02` leaves `z ≈ 2e-7`, above the `1e-7` that used to decide, and the
//! constraint was pinned. Multiply the objective by `1e3` and slacks of `1`
//! were pinned too. `dx/db` came back wrong by its own size with nothing
//! reported.
//!
//! # The test: one full step towards complementarity
//!
//! Take the Newton step on the optimality conditions that aims every product
//! `s·z` at zero (the affine-scaling step) and look at which half of each pair
//! it removes. Its linearized complementarity reads
//!
//! ```text
//!   ds/s + dz/z = −1
//! ```
//!
//! so the share `t = −ds/s = 1 + dz/z` says how much of the pair's collapse is
//! paid by the slack. At a strictly complementary point `t → 1` for a
//! constraint that holds the solution and `t → 0` for one that does not, with
//! an error of order `μ`; at a kink, where both factors vanish together, `t`
//! sits in between (`½` on the central path). The indicator is due to Tapia
//! (El-Bakry, Tapia & Zhang, *SIAM Review* 36, 1994).
//!
//! `t` is a ratio of a step to the quantity it changes, so it has no units: it
//! is the same number however the variables, the rows and the objective are
//! scaled. That is the property a threshold on `z` cannot have.

use crate::qp::{BOUND_INF, QpProblem, QpSolution};
use pounce_linsol::SparseSymLinearSolverInterface;
use std::collections::BTreeMap;

/// A constraint whose share is above this holds the solution. Well below `½`,
/// so a weakly active constraint counts as active (and is reported as weak).
///
/// Measured on 12 000 random LPs and strictly convex QPs of 2 to 9 variables
/// whose active set was chosen first, with slacks and multipliers from `1e-3`
/// to 1 and the objective in units from `1e-3` to `1e6`, solved at the default
/// `tol`:
///
/// | constraint | how many | share, smallest and largest |
/// |---|---|---|
/// | active | 35 718 | `0.507` … `1.65` |
/// | kink | 8 105 | `0.431` … `1.04` |
/// | inactive | 54 641 | `−0.24` … `0.121` |
///
/// The populations approach each other as `tol` is loosened. At `1e-6`, this
/// value misreads 122 of 65 776 constraints. At `0.1` it was 528, nearly all of
/// them inactive ones read as active. At `1e-4` no value separates them.
const HELD_MIN: f64 = 0.25;

/// Shares strictly between these belong to a kink: neither the slack nor the
/// multiplier accounts for the whole pair.
///
/// In the measurement above this reports 8 102 of the 8 105 kinks, along with
/// 0.9% of the active and 1.0% of the inactive constraints. 96% of those have a
/// multiplier or a slack below `1e-2`.
const WEAK_BAND: (f64, f64) = (0.01, 0.99);

/// Regularization of the equilibrated step matrix; refinement removes it.
const STEP_REG: f64 = 1e-13;

/// Relative residual above which the step is not evidence of anything. It is
/// for a matrix that is singular to working precision: on the problems above no
/// residual is larger than `1e-12`.
const STEP_RESIDUAL_MAX: f64 = 1e-2;

/// The share `t` of each constraint, `NaN` where the pair carries no multiplier
/// to divide by.
pub(crate) struct Shares {
    pub rows: Vec<f64>,
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
    /// The share of each [`StepRow`]; `NaN` for the ones that only couple.
    pub cone: Vec<f64>,
}

/// The step in `x`, and the point it starts from.
struct StepAt<'a> {
    x: &'a [f64],
    dx: &'a [f64],
}

impl StepAt<'_> {
    /// One pair's share, from whichever half of the pair says it accurately.
    ///
    /// `−ds/s` and `1 + dz/z` are the same number, but only until they are
    /// rounded. A free row's `z` is `1e−11` next to multipliers of size one, and
    /// the error of `dz` is a fraction of those: `1 + dz/z` is then anything
    /// between 0 and 1. `ds/s` has the same trouble at a row that is held. So
    /// this takes the half that is the larger part of what it is made of: the
    /// slack of its terms, or `z` of the forces it balances (`force`, see
    /// [`relative_row_force`]). An appreciable `z` is always good enough, and
    /// where the solution is zero the slack's terms are no measure of anything.
    fn share(&self, row: &[(usize, f64)], slack: f64, dual: f64, force: f64, dz: f64) -> f64 {
        let along = |v: &[f64]| row.iter().map(|&(j, g)| g * v[j]).sum::<f64>();
        let extent = row_extent(row, slack + along(self.x), self.x);
        if force <= NEGLIGIBLE_REL && relative(slack.abs(), extent) > force {
            along(self.dx) / slack
        } else {
            1.0 + slack.signum() * dz / dual
        }
    }
}

/// A row that a cone block adds to the step. See [`crate::faces`].
#[derive(Debug, Clone)]
pub(crate) enum StepRow {
    /// A complementary pair, as an inequality row and its multiplier are.
    Pair {
        /// In `x` coordinates, as a row of `G` is.
        row: Vec<(usize, f64)>,
        slack: f64,
        dual: f64,
    },
    /// A coupling with no pair of its own: the row's value changes by
    /// `compliance` times the row's multiplier.
    Tie {
        row: Vec<(usize, f64)>,
        compliance: f64,
    },
}

impl StepRow {
    fn row(&self) -> &[(usize, f64)] {
        match self {
            StepRow::Pair { row, .. } | StepRow::Tie { row, .. } => row,
        }
    }
}

/// Relative size below which a slack or a multiplier counts as negligible when
/// the pair is read without the step. A pair with a negligible slack and an
/// appreciable multiplier is binding, full stop.
pub(crate) const NEGLIGIBLE_REL: f64 = 1e-3;

/// Whether a constraint is active, from its multiplier relative to the forces
/// it balances (`z_rel`), its slack relative to the terms it is the difference
/// of (`s_rel`), and its [`Shares`] entry when the step could be computed.
///
/// A constraint that binds with an appreciable multiplier is active whatever
/// the step says. The step cannot speak there when the constraint gradients are
/// dependent: a row that repeats an equality has a slack no step can move, so
/// its multiplier is the half that goes and `t` reads `0`.
pub(crate) fn is_held(z_rel: f64, s_rel: f64, active_tol: f64, share: Option<f64>) -> bool {
    if z_rel <= active_tol {
        return false;
    }
    if z_rel > NEGLIGIBLE_REL && s_rel <= NEGLIGIBLE_REL {
        return true;
    }
    share.is_none_or(|t| t.is_nan() || t > HELD_MIN)
}

/// `value` as a fraction of `scale`. A zero scale leaves nothing to compare
/// with: a zero value is then negligible and any other is not.
pub(crate) fn relative(value: f64, scale: f64) -> f64 {
    if value <= 0.0 { 0.0 } else { value / scale }
}

/// What the share says about weak activity: `Some(true)` at a kink,
/// `Some(false)` when the constraint is plainly slack, `None` when it is held or
/// when there is nothing to read.
pub(crate) fn weak_by_share(share: Option<f64>) -> Option<bool> {
    let t = share.filter(|t| !t.is_nan())?;
    if t <= WEAK_BAND.0 {
        Some(false)
    } else if t < WEAK_BAND.1 {
        Some(true)
    } else {
        None
    }
}

/// Take the step and return every constraint's share, or `None` when the step's
/// system cannot be solved.
///
/// `orthant` marks the rows of `G` that are ordinary inequalities (`None`: all
/// of them). `cone_rows` stand for the others.
pub(crate) fn complementarity_shares(
    prob: &QpProblem,
    sol: &QpSolution,
    gx: &[f64],
    orthant: Option<&[bool]>,
    cone_rows: &[StepRow],
    backend: Box<dyn SparseSymLinearSolverInterface>,
) -> Option<Shares> {
    let n = prob.n;
    let m_eq = prob.m_eq();
    let m_in = prob.m_ineq();

    let mut entries: BTreeMap<(usize, usize), f64> = BTreeMap::new();
    let mut add = |r: usize, c: usize, v: f64| {
        *entries.entry((r.max(c), r.min(c))).or_insert(0.0) += v;
    };
    let mut rhs = vec![0.0; n];
    for i in 0..n {
        add(i, i, 0.0);
    }
    for t in &prob.p_lower {
        add(t.row, t.col, t.val);
    }

    // Variable bounds, eliminated into the diagonal. A bound the point is on or
    // past has no slack left to give up: hold the variable instead.
    let mut on_bound = vec![false; n];
    for j in 0..n {
        let x = sol.x[j];
        for (bound, z, s, sign) in [
            (prob.lb_of(j), sol.z_lb[j], x - prob.lb_of(j), -1.0),
            (prob.ub_of(j), sol.z_ub[j], prob.ub_of(j) - x, 1.0),
        ] {
            if bound.abs() >= BOUND_INF || z <= 0.0 {
                continue;
            }
            if s <= 0.0 {
                on_bound[j] = true;
            } else {
                add(j, j, z / s);
                rhs[j] += sign * z;
            }
        }
    }

    let mut next = n;
    for t in &prob.a {
        add(n + t.row, t.col, t.val);
    }
    next += m_eq;
    let first_cone_row = next;
    for r in cone_rows {
        for &(c, v) in r.row() {
            add(next, c, v);
        }
        next += 1;
    }
    for (j, _) in on_bound.iter().enumerate().filter(|&(_, &on)| on) {
        add(next, j, 1.0);
        next += 1;
    }
    let mut row_index = vec![usize::MAX; m_in];
    for (i, index) in row_index.iter_mut().enumerate() {
        if orthant.is_none_or(|o| o[i]) && sol.z[i] > 0.0 {
            *index = next;
            next += 1;
        }
    }
    let dim = next;
    rhs.resize(dim, 0.0);
    for i in n..dim {
        add(i, i, 0.0);
    }
    for (k, r) in (first_cone_row..).zip(cone_rows) {
        match *r {
            // A negative slack is one that is zero to the accuracy of the
            // solve, or an error. Its size decides, as it does for a positive
            // one.
            StepRow::Pair { slack, dual, .. } => {
                add(k, k, -slack.abs() / dual);
                rhs[k] = slack;
            }
            StepRow::Tie { compliance, .. } => add(k, k, -compliance),
        }
    }
    for t in &prob.g {
        if row_index[t.row] != usize::MAX {
            add(row_index[t.row], t.col, t.val);
        }
    }
    for (i, &k) in row_index.iter().enumerate() {
        if k != usize::MAX {
            let s = (prob.h[i] - gx[i]).max(0.0);
            add(k, k, -s / sol.z[i]);
            rhs[k] = s;
        }
    }

    let (step, residual) =
        crate::sensitivity::solve_symmetric_once(dim, n, &entries, STEP_REG, rhs, backend)?;
    if residual > STEP_RESIDUAL_MAX || step.iter().any(|v| !v.is_finite()) {
        return None;
    }

    let bound_share = |bound: f64, z: f64, s: f64, ds: f64| {
        if bound.abs() >= BOUND_INF || z <= 0.0 {
            f64::NAN
        } else if s <= 0.0 {
            1.0
        } else {
            -ds / s
        }
    };
    let at = StepAt {
        x: &sol.x,
        dx: &step[..n],
    };
    let mut g_rows = vec![Vec::new(); m_in];
    for t in &prob.g {
        g_rows[t.row].push((t.col, t.val));
    }
    let row_forces = column_forces(prob, sol, orthant);
    let all_forces = column_forces(prob, sol, None);
    Some(Shares {
        lower: (0..n)
            .map(|j| {
                let lb = prob.lb_of(j);
                bound_share(lb, sol.z_lb[j], sol.x[j] - lb, step[j])
            })
            .collect(),
        upper: (0..n)
            .map(|j| {
                let ub = prob.ub_of(j);
                bound_share(ub, sol.z_ub[j], ub - sol.x[j], -step[j])
            })
            .collect(),
        rows: row_index
            .iter()
            .enumerate()
            .map(|(i, &k)| {
                if k == usize::MAX {
                    return f64::NAN;
                }
                let (row, z) = (&g_rows[i], sol.z[i]);
                let slack = (prob.h[i] - gx[i]).max(0.0);
                let force = relative_row_force(row, &row_forces, z);
                at.share(row, slack, z, force, step[k])
            })
            .collect(),
        cone: cone_rows
            .iter()
            .zip(&step[first_cone_row..])
            .map(|(r, &dz)| match r {
                StepRow::Pair { row, slack, dual } => {
                    let force = relative_row_force(row, &all_forces, *dual);
                    at.share(row, *slack, *dual, force, dz)
                }
                StepRow::Tie { .. } => f64::NAN,
            })
            .collect(),
    })
}

/// The size of the terms row `i`'s slack is the difference of.
pub(crate) fn row_extent(row: &[(usize, f64)], h: f64, x: &[f64]) -> f64 {
    row.iter()
        .fold(h.abs(), |m, &(j, v)| m.max((v * x[j]).abs()))
}

/// For each column, the largest single force in its stationarity equation at
/// `sol`: the objective gradient's terms, `Aᵀy`, `Gᵀz` over the `orthant` rows,
/// and the bound multipliers.
pub(crate) fn column_forces(
    prob: &QpProblem,
    sol: &QpSolution,
    orthant: Option<&[bool]>,
) -> Vec<f64> {
    let mut t: Vec<f64> = (0..prob.n)
        .map(|j| {
            let c = prob.c.get(j).copied().unwrap_or(0.0).abs();
            c.max(sol.z_lb[j].abs()).max(sol.z_ub[j].abs())
        })
        .collect();
    for p in &prob.p_lower {
        t[p.row] = t[p.row].max((p.val * sol.x[p.col]).abs());
        t[p.col] = t[p.col].max((p.val * sol.x[p.row]).abs());
    }
    if !sol.y.is_empty() {
        for a in &prob.a {
            t[a.col] = t[a.col].max((a.val * sol.y[a.row]).abs());
        }
    }
    for g in &prob.g {
        if orthant.is_none_or(|o| o[g.row]) {
            t[g.col] = t[g.col].max((g.val * sol.z[g.row]).abs());
        }
    }
    t
}

/// Row `i`'s multiplier relative to the forces at the columns it touches: the
/// largest `z_i·|G_ij| / T_j`. Zero for a row that exerts no force.
pub(crate) fn relative_row_force(row: &[(usize, f64)], forces: &[f64], z: f64) -> f64 {
    row.iter()
        .filter(|&&(j, _)| forces[j] > 0.0)
        .fold(0.0, |m, &(j, v)| m.max(z * v.abs() / forces[j]))
}

/// Lengths the data gives each variable, zero where it gives none.
struct DataLengths {
    /// How large a variable is: the smallest an equality row's right-hand side
    /// or the variable's own minimizer (`c/P`) names, or its limit if that is
    /// smaller still.
    sizes: Vec<f64>,
    /// How large it is not: the smallest an inequality or a bound names. Second
    /// best, because many a bound is a large number that stands for "none".
    limits: Vec<f64>,
}

impl DataLengths {
    /// Each candidate is a quotient in the variable's own units, so the lengths
    /// follow the units exactly.
    fn of(prob: &QpProblem) -> DataLengths {
        let smaller = |least: &mut f64, v: f64| {
            if v > 0.0 && v < *least {
                *least = v;
            }
        };
        let mut limits = vec![BOUND_INF; prob.n];
        for t in &prob.g {
            smaller(&mut limits[t.col], (prob.h[t.row] / t.val).abs());
        }
        for (j, l) in limits.iter_mut().enumerate() {
            smaller(l, prob.lb_of(j).abs());
            smaller(l, prob.ub_of(j).abs());
        }

        let mut sizes = vec![f64::INFINITY; prob.n];
        for t in &prob.a {
            smaller(&mut sizes[t.col], (prob.b[t.row] / t.val).abs());
        }
        let mut curvature = vec![0.0_f64; prob.n];
        for t in prob.p_lower.iter().filter(|t| t.row == t.col) {
            curvature[t.row] += t.val;
        }
        for ((l, c), p) in sizes.iter_mut().zip(&prob.c).zip(&curvature) {
            smaller(l, (c / p).abs());
        }

        for (size, limit) in sizes.iter_mut().zip(&mut limits) {
            *size = if size.is_finite() {
                size.min(*limit)
            } else {
                0.0
            };
            if *limit >= BOUND_INF {
                *limit = 0.0;
            }
        }
        DataLengths { sizes, limits }
    }
}

/// The smallest positive value, or zero.
fn least(values: impl Iterator<Item = f64>) -> f64 {
    let m = values.filter(|v| *v > 0.0).fold(f64::INFINITY, f64::min);
    if m.is_finite() { m } else { 0.0 }
}

/// Sizes to compare a slack and a multiplier with that do not come from the
/// slack or the multiplier.
///
/// A slack times a multiplier is an amount of objective, whatever units the row
/// and the variables are in. That makes the terms of the objective the one scale
/// that fits every row. They are taken at the solution and, because the solution
/// may be zero, at the lengths the data gives.
pub(crate) struct Scales<'a> {
    x: &'a [f64],
    data: DataLengths,
    /// The largest term of the objective, or of `bᵀy`. Zero when the data gives
    /// none, and a multiplier has nothing to be compared with.
    objective: f64,
}

/// The size of the terms a slack is the difference of.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Extent {
    /// At the solution, or as the data has it where that is larger.
    pub size: f64,
    /// Whether the data has one. If not, the terms may be round-off themselves,
    /// as they are at the solution `x = 0` of a problem with `b = h = 0`.
    pub from_data: bool,
}

impl<'a> Scales<'a> {
    pub(crate) fn of(prob: &QpProblem, sol: &'a QpSolution) -> Scales<'a> {
        let terms = |x: &[f64]| -> Vec<f64> {
            let linear = prob.c.iter().zip(x).map(|(c, x)| c * x);
            let quadratic = prob.p_lower.iter().map(|t| t.val * x[t.row] * x[t.col]);
            linear.chain(quadratic).map(f64::abs).collect()
        };
        let largest = |v: Vec<f64>| v.into_iter().fold(0.0_f64, f64::max);

        let data = DataLengths::of(prob);
        let mut objective = largest(terms(&data.sizes));
        if objective == 0.0 {
            objective = least(terms(&data.limits).into_iter());
        }
        if objective > 0.0 {
            let dual = prob.b.iter().zip(&sol.y).map(|(b, y)| (b * y).abs());
            objective = dual.fold(objective.max(largest(terms(&sol.x))), f64::max);
        }
        Scales {
            x: &sol.x,
            data,
            objective,
        }
    }

    /// The extent of a slack in these rows, which share one unit. The data's
    /// share is its smallest nonzero one, because it is an estimate and the one
    /// at the solution is not.
    pub(crate) fn extent(&self, rows: &[Vec<(usize, f64)>], h: &[f64]) -> Extent {
        let at = |x: &[f64]| -> Vec<f64> {
            rows.iter()
                .zip(h)
                .map(|(row, &h)| row_extent(row, if h.abs() < BOUND_INF { h } else { 0.0 }, x))
                .collect()
        };
        let mut data = least(at(&self.data.sizes).into_iter());
        if data == 0.0 {
            data = least(at(&self.data.limits).into_iter());
        }
        Extent {
            size: at(self.x).into_iter().fold(data, f64::max),
            from_data: data > 0.0,
        }
    }

    /// Slack, multiplier and their product for a pair whose slack has this
    /// extent, each as a fraction of the size it could have. `None` when the
    /// data gives no such size.
    pub(crate) fn relative(&self, slack: f64, dual: f64, extent: Extent) -> Option<[f64; 3]> {
        (extent.from_data && self.objective > 0.0).then(|| {
            [
                slack / extent.size,
                dual * extent.size / self.objective,
                slack * dual / self.objective,
            ]
        })
    }
}
