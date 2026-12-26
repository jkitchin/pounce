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
const HELD_MIN: f64 = 0.1;

/// Shares strictly between these belong to a kink: neither the slack nor the
/// multiplier accounts for the whole pair.
const WEAK_BAND: (f64, f64) = (0.01, 0.99);

/// Regularization of the equilibrated step matrix; refinement removes it.
const STEP_REG: f64 = 1e-13;

/// Relative residual above which the step is not evidence of anything.
const STEP_RESIDUAL_MAX: f64 = 1e-2;

/// The share `t` of each constraint, `NaN` where the pair carries no multiplier
/// to divide by.
pub(crate) struct Shares {
    pub rows: Vec<f64>,
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
}

/// Relative size below which a slack or a multiplier counts as negligible when
/// the pair is read without the step. A pair with a negligible slack and an
/// appreciable multiplier is binding, full stop.
const NEGLIGIBLE_REL: f64 = 1e-3;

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
/// of them). `face_rows` and `curvature` describe the active faces of the cone
/// blocks, which the step holds fixed.
pub(crate) fn complementarity_shares(
    prob: &QpProblem,
    sol: &QpSolution,
    gx: &[f64],
    orthant: Option<&[bool]>,
    face_rows: &[Vec<(usize, f64)>],
    curvature: &[(usize, usize, f64)],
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
    for &(r, c, v) in curvature {
        add(r, c, v);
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
    for row in face_rows {
        for &(c, v) in row {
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
                    f64::NAN
                } else {
                    1.0 + step[k] / sol.z[i]
                }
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
