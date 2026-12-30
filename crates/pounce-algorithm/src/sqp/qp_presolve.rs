//! QP-level doubleton-equality presolve for SQP step QPs
//! (`sqp_qp_presolve`, gh#1344).
//!
//! Collocation, flowsheet and aliased models link copies of a variable by
//! two-variable equalities `a₁xₐ + a₂x_b = b` — Radau end-stage continuity
//! `x_{k,3} − x_{k+1,0} = 0` — and bound both copies. When those bounds are
//! active the step QP's active Jacobian holds the rank-2, 3-row block
//! `[[1, −1], [1, 0], [0, 1]]`: LICQ fails exactly, and the active-set QP
//! pays for it in rank tests, prunes, or a stabilization lift.
//!
//! This module removes that structure from each linearized QP before it is
//! solved, exactly. Every fixed variable (`xl = xu`) and every equality row
//! with exactly two nonzeros (processed in row order, merging the two
//! variables' components when they differ) defines an affine bijection
//!
//! ```text
//!     p = M p̃ + c,      M with at most one nonzero per row,
//! ```
//!
//! from the survivors `p̃` onto the points satisfying the eliminated rows.
//! The reduced QP is
//!
//! ```text
//!     min ½ p̃ᵀ(MᵀHM)p̃ + (Mᵀ(g + Hc))ᵀp̃
//!     s.t. bl_K − J_K c ≤ J_K M p̃ ≤ bu_K − J_K c,    l̃ ≤ p̃ ≤ ũ
//! ```
//!
//! over the kept rows `K`, where each survivor's box is the intersection of
//! the boxes of the variables it represents. `M` has full column rank, so
//! the congruence keeps `H`'s inertia on every subspace, and the feasible
//! sets correspond one to one: the reduction changes the QP's size, not its
//! solution. Duplicate bounds on coupled copies collapse into one survivor
//! bound, which is what removes the LICQ failure.
//!
//! The eliminated rows form a spanning forest of each merged component
//! (a row joining two variables already in one component is kept, not
//! eliminated), rooted at its survivor. After the reduced solve
//!
//! * `p = M p̃ + c`;
//! * each survivor bound multiplier goes to the variable whose bound defined
//!   it, divided by that variable's coefficient (sign flips included);
//! * the eliminated rows' multipliers come from the stationarity rows
//!   `Hp + g + Jᵀλ − z = 0` by peeling the forest from its leaves — each leaf
//!   is touched by one remaining eliminated row, which that leaf's row
//!   determines — and the reduced stationarity makes the root's row hold;
//! * a fixed variable's multiplier is its stationarity residual.
//!
//! It fails closed: a contradiction between coupled bounds, a pivot or
//! coefficient outside `[PIVOT_MIN, PIVOT_MAX]`, a kept row left with no
//! entry, or nothing to eliminate, and the QP is solved unreduced as before.
//! A low-rank lifted subproblem is not reduced. A stabilized one is reduced
//! first and stabilized again over its kept rows, so the eliminated rows are
//! held exactly and only the kept ones are regularized.

use crate::sqp::qp_assembly::{SqpQpData, Triplet};
use pounce_common::types::{Index, NLP_LOWER_BOUND_INF, NLP_UPPER_BOUND_INF, Number};
use pounce_qp::{BoundStatus, ConsStatus, QpSolution, WorkingSet, h_times_x};
use std::collections::BTreeMap;

/// Smallest and largest `|γ|` of one elimination `p_e = γ p_k + δ`, and the
/// range any variable's composed coefficient `|α|` on its survivor must stay
/// in. Past
/// them a row is kept rather than eliminated, so the reduction never builds
/// a badly scaled `M`.
const PIVOT_MIN: Number = 1e-6;
const PIVOT_MAX: Number = 1e6;

/// A doubleton row whose larger coefficient is below this fraction of the
/// Jacobian's largest entry (or of 1) is numerically empty and is kept, not
/// eliminated. A bilinear row linearized where its variables are ~1e-22 has
/// entries ~1e-21 whose ratio passes the pivot test; eliminating through it
/// is exact on paper, but its multiplier is a residual divided by 1e-21
/// (3e24 on `ssebnln`, against 1.2e3 from the unreduced QP).
const ROW_MIN_REL: Number = 1e-8;

/// A reduced row coefficient at most this many machine epsilons of the
/// magnitudes that summed to it is cancellation round-off, and is zero.
const CANCEL_EPS: Number = 64.0 * Number::EPSILON;

/// A replayed elimination (see [`PresolvePlan`]) keeps its eliminated
/// variable only while that variable's composed coefficient is at least this
/// fraction of the row's larger one. Below it the fresh planner would pick
/// the other side, and the replay declines rather than pivot on it.
const REPLAY_PIVOT_RATIO: Number = 1.0 / 16.0;

/// Relative tolerance on an empty intersection of coupled bounds. Beyond it
/// the coupled boxes contradict each other and the presolve declines (the
/// unreduced QP then reports the infeasibility in its own terms); within it
/// the survivor is fixed at the lower value.
const BOX_TOL: Number = 1e-12;

/// Slack on the KKT test of a lifted optimum, in units of the QP solver's
/// own `feas_tol` / `opt_tol`: the reduced QP met them on its own scaling,
/// which `M` changes by up to `PIVOT_MAX`.
const LIFT_KKT_SLACK: Number = 1e3;

/// Whether a reduced solve's outcome is final. The reduction is exact, but
/// its QP is not the same numerical problem: `MᵀHM` is rescaled by up to
/// `PIVOT_MAX²`, so its KKT system can fail to factor or stall on a QP the
/// unreduced path solves. Only an optimum, a cut-off by the time limit, or
/// an expired deadline is kept; anything else is solved again unreduced.
pub(crate) fn reduced_outcome_is_final(sol: &Result<QpSolution, pounce_qp::QpError>) -> bool {
    match sol {
        Ok(s) => matches!(
            s.status,
            pounce_qp::QpStatus::Optimal | pounce_qp::QpStatus::TimeLimit
        ),
        Err(e) => matches!(e, pounce_qp::QpError::DeadlineExpired),
    }
}

/// Which side of a variable's box a survivor's bound came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Side {
    Lower,
    Upper,
}

/// One end of a survivor's box: its value and the original variable bound
/// that defines it.
#[derive(Debug, Clone, Copy)]
struct End {
    val: Number,
    owner: Option<(usize, Side)>,
}

/// An eliminated row: `a_i p_i + a_j p_j = b`.
#[derive(Debug, Clone, Copy)]
struct ElimRow {
    row: usize,
    i: usize,
    j: usize,
    a_i: Number,
    a_j: Number,
}

/// One elimination of a [`PresolvePlan`]: row `row`, whose two columns are
/// `i < j`, eliminated through the survivor of `j` when `eliminate_j`, else
/// through that of `i`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PlanStep {
    row: usize,
    i: usize,
    j: usize,
    eliminate_j: bool,
}

/// The choices a reduction made, apart from values: which variables were
/// fixed, which rows it eliminated, and which side of each (gh#1345 P5).
///
/// The fresh planner decides each side from the current coefficients, so
/// across SQP iterations, whose Jacobians move, it can pick a different
/// side or row and hand the step QP a reduced QP on different variables:
/// on the issue's collocation model ~15 columns drifted per iteration, and
/// each drift was a fresh symbolic analysis of the reduced KKT. Replayed
/// ([`QpPresolve::build_replaying`]), a plan makes the same choices against
/// the new values, and so the same survivors and kept rows, as long as each
/// still holds: the same fixed variables, each planned row still an
/// equality doubleton on the same two columns, and each pivot within
/// [`REPLAY_PIVOT_RATIO`] of the row's larger coefficient and inside every
/// bound the fresh planner checks. A replay that fails a check declines as a
/// whole, and the reduction is planned afresh. Every check is one the fresh
/// planner applies too, so each replayed elimination is as exact as a fresh
/// one; but a replay can pivot on a coefficient between 1/16 and 1/10 of its
/// row's larger one, which the fresh planner never picks. A plan is kept
/// only from a reduction whose solve was kept: one that fell back to the
/// unreduced QP is dropped, and the next step QP is planned afresh.
///
/// After its own steps a replay plans every other row fresh, so the plan
/// only grows while it holds. Without that a plan made at an iterate where
/// few rows qualified held the reduction at that size for the rest of the
/// run: on `pooling_rt2stp` (L-BFGS) a one-elimination plan replayed for 20
/// step QPs where the fresh planner eliminated two to five rows. A new step
/// changes the reduced pattern once; the steps before it keep theirs.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PresolvePlan {
    n: usize,
    m: usize,
    fixed: Vec<usize>,
    steps: Vec<PlanStep>,
}

/// The affine reduction of one step QP; see the module docs.
pub(crate) struct QpPresolve {
    n: usize,
    m: usize,
    /// Per original variable: reduced column (`None` for a fixed one),
    /// coefficient `α`, offset `β` — `p_v = α p̃_col + β`.
    rep: Vec<(Option<usize>, Number, Number)>,
    /// Kept rows, in order; reduced row `r'` is `kept[r']`.
    kept: Vec<usize>,
    /// Original row → reduced row.
    row_map: Vec<Option<usize>>,
    elim: Vec<ElimRow>,
    /// Per reduced column: its survivor, and the owners of its box ends.
    survivor: Vec<usize>,
    lo_owner: Vec<Option<(usize, Side)>>,
    up_owner: Vec<Option<(usize, Side)>>,
    /// Per reduced column: whether its box is a single point.
    point_box: Vec<bool>,
    /// `½cᵀHc + gᵀc`: full objective minus reduced objective.
    obj_const: Number,
    /// The choices this reduction made, for the next step QP to replay.
    plan: PresolvePlan,
}

fn finite_lo(v: Number) -> bool {
    v > NLP_LOWER_BOUND_INF
}
fn finite_up(v: Number) -> bool {
    v < NLP_UPPER_BOUND_INF
}

/// Rows of the 1-based triplet `a` as `(col, value)` lists with duplicates
/// summed. An entry whose value is zero stays: the reduced Jacobian keeps
/// `a`'s structure, or its pattern would move with the iterate (gh#1485).
fn rows_of(m: usize, a: &pounce_linalg::triplet::GenTMatrix) -> Vec<Vec<(usize, Number)>> {
    let mut rows: Vec<BTreeMap<usize, Number>> = vec![BTreeMap::new(); m];
    let (ir, jc, av) = (a.irows(), a.jcols(), a.values());
    for k in 0..av.len() {
        *rows[(ir[k] - 1) as usize]
            .entry((jc[k] - 1) as usize)
            .or_insert(0.0) += av[k];
    }
    rows.into_iter().map(|r| r.into_iter().collect()).collect()
}

/// The two nonzero entries of a row that has exactly two.
fn doubleton(row: &[(usize, Number)]) -> Option<[(usize, Number); 2]> {
    let mut nonzero = row.iter().copied().filter(|&(_, v)| v != 0.0);
    match (nonzero.next(), nonzero.next(), nonzero.next()) {
        (Some(a), Some(b), None) => Some([a, b]),
        _ => None,
    }
}

/// The scale of a feasibility tolerance on `lo ≤ · ≤ up`: the larger finite
/// side, at least 1. An infinite side is the ±1e19 sentinel and must not
/// enter it, or a one-sided row or bound would tolerate any violation.
fn bound_scale(lo: Number, up: Number) -> Number {
    let finite = |v: Number, is: bool| if is { v.abs() } else { 0.0 };
    finite(lo, finite_lo(lo))
        .max(finite(up, finite_up(up)))
        .max(1.0)
}

/// Whether a lifted optimum is a KKT point of the full QP `data` with row
/// bounds `bl` / `bu`: primal feasible on every row and bound, and
/// stationary, `Hp + g + Jᵀλ − z ≈ 0`, to [`LIFT_KKT_SLACK`] times the QP
/// tolerances. The reduction is exact in exact arithmetic only. Through a
/// nearly cancelling substitution (two nearly parallel rows, which the full
/// QP correctly calls infeasible) the reduced QP can end `Optimal` at a step
/// of 1e11 that satisfies neither; one that fails here is solved unreduced.
///
/// Stationarity is measured against `max(1, ‖g‖∞, ‖Hp‖∞)`, deliberately
/// not against the `Jᵀλ` terms: a multiplier that rounding has blown up
/// cancels to a residual of its own size and must fail. Under stabilization
/// a row may miss its bound by `σ|λ − λ₀|`, which the stabilized QP allows.
pub(crate) fn lifted_is_kkt(
    data: &SqpQpData,
    bl: &[Number],
    bu: &[Number],
    sol: &QpSolution,
    opts: &pounce_qp::QpOptions,
) -> bool {
    let (n, m) = (data.n, data.m);
    let (p, lam, z) = (&sol.x, &sol.lambda_g, &sol.lambda_x);
    if p.len() != n || lam.len() != m || z.len() != n {
        return false;
    }
    let feas = LIFT_KKT_SLACK * opts.feas_tol;
    let stab = data.stabilization().unwrap_or(0.0);
    let lam0 = data.stabilization_multipliers();
    let mut jp = vec![0.0; m];
    let mut r = h_times_x(data.unlifted_h(), p);
    let hp_inf = r.iter().fold(0.0, |a: Number, v| a.max(v.abs()));
    let (ir, jc, av) = (data.a.irows(), data.a.jcols(), data.a.values());
    for t in 0..av.len() {
        let (i, j) = ((ir[t] - 1) as usize, (jc[t] - 1) as usize);
        jp[i] += av[t] * p[j];
        r[j] += av[t] * lam[i];
    }
    for i in 0..m {
        let slack = stab * (lam[i].abs() + lam0.map_or(0.0, |l| l[i].abs()));
        let tol = feas * bound_scale(bl[i], bu[i]) + slack;
        if !(jp[i] >= bl[i] - tol && jp[i] <= bu[i] + tol) {
            return false;
        }
    }
    let g_inf = data.g[..n].iter().fold(0.0, |a: Number, v| a.max(v.abs()));
    let stat = LIFT_KKT_SLACK * opts.opt_tol * g_inf.max(hp_inf).max(1.0);
    (0..n).all(|v| {
        let tol = feas * bound_scale(data.xl[v], data.xu[v]);
        let res = r[v] + data.g[v] - z[v];
        p[v] >= data.xl[v] - tol && p[v] <= data.xu[v] + tol && res.abs() <= stat
    })
}

impl QpPresolve {
    /// Reduce `data` with general-row bounds `bl` / `bu` (its own, or the
    /// second-order correction's re-centred ones). `None` when there is
    /// nothing to reduce or the reduction declines; see the module docs.
    pub(crate) fn build(
        data: &SqpQpData,
        bl: &[Number],
        bu: &[Number],
    ) -> Option<(Self, SqpQpData)> {
        Self::build_planned(data, bl, bu, None)
    }

    /// [`Self::build`], replaying `prior` first when there is one (see
    /// [`PresolvePlan`]); the flag says whether the replay held. A replay
    /// that declines falls back to a fresh plan.
    pub(crate) fn build_replaying(
        data: &SqpQpData,
        bl: &[Number],
        bu: &[Number],
        prior: Option<&PresolvePlan>,
    ) -> Option<(Self, SqpQpData, bool)> {
        if let Some(plan) = prior
            && let Some((pre, reduced)) = Self::build_planned(data, bl, bu, Some(plan))
        {
            return Some((pre, reduced, true));
        }
        Self::build_planned(data, bl, bu, None).map(|(pre, reduced)| (pre, reduced, false))
    }

    /// The choices this reduction made.
    pub(crate) fn plan(&self) -> &PresolvePlan {
        &self.plan
    }

    fn build_planned(
        data: &SqpQpData,
        bl: &[Number],
        bu: &[Number],
        prior: Option<&PresolvePlan>,
    ) -> Option<(Self, SqpQpData)> {
        if data.is_low_rank() {
            return None;
        }
        let (n, m) = (data.n, data.m);
        if prior.is_some_and(|p| p.n != n || p.m != m) {
            return None;
        }
        let (xl, xu) = (&data.xl[..n], &data.xu[..n]);
        let (bl, bu) = (&bl[..m], &bu[..m]);
        let rows = rows_of(m, &data.a);
        let row_min = ROW_MIN_REL
            * rows
                .iter()
                .flatten()
                .fold(1.0, |a: Number, &(_, v)| a.max(v.abs()));

        // Every variable starts as its own survivor with its own box.
        let mut rep: Vec<(usize, Number, Number)> = (0..n).map(|v| (v, 1.0, 0.0)).collect();
        let mut fixed = vec![false; n];
        let mut members: Vec<Vec<usize>> = (0..n).map(|v| vec![v]).collect();
        let mut lo: Vec<End> = (0..n)
            .map(|v| End {
                val: xl[v],
                owner: finite_lo(xl[v]).then_some((v, Side::Lower)),
            })
            .collect();
        let mut up: Vec<End> = (0..n)
            .map(|v| End {
                val: xu[v],
                owner: finite_up(xu[v]).then_some((v, Side::Upper)),
            })
            .collect();
        let mut n_fixed = 0;
        for v in 0..n {
            if finite_lo(xl[v]) && finite_up(xu[v]) && xl[v] == xu[v] {
                fixed[v] = true;
                rep[v] = (usize::MAX, 0.0, xl[v]);
                members[v].clear();
                n_fixed += 1;
            }
        }
        let fixed_list: Vec<usize> = (0..n).filter(|&v| fixed[v]).collect();
        if prior.is_some_and(|p| p.fixed != fixed_list) {
            return None;
        }

        // Fresh, every row in order, each side chosen here; replayed, the
        // plan's rows in its order, each side as planned, then every other
        // row fresh, so a plan made where few rows qualified grows as more
        // do instead of holding the reduction at its first size. A check a
        // fresh planner skips a row on ends a replay at a planned row (see
        // `PresolvePlan`) and skips the row at any other.
        let mut order: Vec<(usize, Option<PlanStep>)> = Vec::with_capacity(m);
        if let Some(p) = prior {
            order.extend(p.steps.iter().map(|&s| (s.row, Some(s))));
        }
        let mut planned_row = vec![false; m];
        for &(r, _) in &order {
            planned_row[r] = true;
        }
        order.extend((0..m).filter(|&r| !planned_row[r]).map(|r| (r, None)));
        let mut elim = Vec::new();
        let mut steps = Vec::new();
        let mut eliminated_row = vec![false; m];
        for (r, planned) in order {
            macro_rules! skip {
                () => {
                    if planned.is_some() {
                        return None;
                    } else {
                        continue;
                    }
                };
            }
            let (lo_b, up_b) = (bl[r], bu[r]);
            if !(finite_lo(lo_b) && finite_up(up_b) && lo_b == up_b) {
                skip!();
            }
            let Some([(i, a_i), (j, a_j)]) = doubleton(&rows[r]) else {
                skip!();
            };
            if planned.is_some_and(|s| (s.i, s.j) != (i, j)) {
                return None;
            }
            if fixed[i] || fixed[j] || a_i.abs().max(a_j.abs()) < row_min {
                skip!();
            }
            let ((si, ali, bei), (sj, alj, bej)) = (rep[i], rep[j]);
            if si == sj {
                skip!();
            }
            // a_i(α_i p_si + β_i) + a_j(α_j p_sj + β_j) = b.
            let (ci, cj) = (a_i * ali, a_j * alj);
            let rhs = lo_b - a_i * bei - a_j * bej;
            // Eliminate the survivor with the larger pivot; between pivots
            // within a factor of 10, the smaller component, so a long chain
            // is not re-pointed member by member at every link.
            let eliminate_j = match planned {
                Some(s) => {
                    let pivot = if s.eliminate_j { cj } else { ci };
                    if pivot.abs() < REPLAY_PIVOT_RATIO * ci.abs().max(cj.abs()) {
                        return None;
                    }
                    s.eliminate_j
                }
                None => {
                    let comparable = ci.abs().max(cj.abs()) <= 10.0 * ci.abs().min(cj.abs());
                    if comparable {
                        members[sj].len() <= members[si].len()
                    } else {
                        cj.abs() > ci.abs()
                    }
                }
            };
            let (e, k, ce, ck) = if eliminate_j {
                (sj, si, cj, ci)
            } else {
                (si, sj, ci, cj)
            };
            let gamma = -ck / ce;
            let delta = rhs / ce;
            if !(gamma.is_finite() && delta.is_finite())
                || gamma.abs() < PIVOT_MIN
                || gamma.abs() > PIVOT_MAX
                || members[e].iter().any(|&v| {
                    // Bounded from below too: `lift_solution` divides a
                    // survivor's bound multiplier by `α`, so a chain of
                    // small pivots composing to a tiny `α` would blow the
                    // multiplier up.
                    let alpha = (rep[v].1 * gamma).abs();
                    !(PIVOT_MIN..=PIVOT_MAX).contains(&alpha)
                })
            {
                skip!();
            }
            // p_e = γ p_k + δ: map e's box onto p_k and intersect.
            let (from_lo, from_up) = if gamma > 0.0 {
                (lo[e], up[e])
            } else {
                (up[e], lo[e])
            };
            let map = |end: End, finite: bool| -> Option<End> {
                finite.then(|| End {
                    val: (end.val - delta) / gamma,
                    owner: end.owner,
                })
            };
            let new_lo = map(from_lo, from_lo.owner.is_some());
            let new_up = map(from_up, from_up.owner.is_some());
            let (mut klo, mut kup) = (lo[k], up[k]);
            if let Some(c) = new_lo
                && (klo.owner.is_none() || c.val > klo.val)
            {
                klo = c;
            }
            if let Some(c) = new_up
                && (kup.owner.is_none() || c.val < kup.val)
            {
                kup = c;
            }
            if klo.owner.is_some() && kup.owner.is_some() && klo.val > kup.val {
                let scale = 1.0 + klo.val.abs().max(kup.val.abs());
                if klo.val - kup.val > BOX_TOL * scale {
                    // Coupled bounds contradict: decline, fail closed.
                    return None;
                }
                kup.val = klo.val;
            }
            lo[k] = klo;
            up[k] = kup;
            let moved = std::mem::take(&mut members[e]);
            for &v in &moved {
                let (_, a, b) = rep[v];
                rep[v] = (k, a * gamma, a * delta + b);
            }
            members[k].extend(moved);
            eliminated_row[r] = true;
            steps.push(PlanStep {
                row: r,
                i,
                j,
                eliminate_j,
            });
            elim.push(ElimRow {
                row: r,
                i,
                j,
                a_i,
                a_j,
            });
        }
        if elim.is_empty() && n_fixed == 0 {
            return None;
        }

        // Reduced columns: the survivors, in variable order.
        let mut col_of = vec![usize::MAX; n];
        let mut survivor = Vec::new();
        for v in 0..n {
            if !fixed[v] && rep[v].0 == v {
                col_of[v] = survivor.len();
                survivor.push(v);
            }
        }
        let k = survivor.len();
        if k == 0 {
            return None;
        }
        let rep: Vec<(Option<usize>, Number, Number)> = rep
            .iter()
            .map(|&(s, a, b)| ((s != usize::MAX).then(|| col_of[s]), a, b))
            .collect();
        let c: Vec<Number> = rep.iter().map(|r| r.2).collect();

        // Kept rows: J_K M, bounds shifted by J_K c.
        let mut kept = Vec::new();
        let mut row_map = vec![None; m];
        let (mut jir, mut jjc, mut jv) = (Vec::new(), Vec::new(), Vec::new());
        let (mut rbl, mut rbu) = (Vec::new(), Vec::new());
        for (r, row) in rows.iter().enumerate() {
            if eliminated_row[r] {
                continue;
            }
            // Per reduced column: the coefficient, and the sum of the
            // magnitudes of the terms that formed it.
            let mut entries: BTreeMap<usize, (Number, Number)> = BTreeMap::new();
            let mut jc_r = 0.0;
            for &(v, a) in row {
                let (col, alpha, beta) = rep[v];
                jc_r += a * beta;
                if let Some(col) = col {
                    let e = entries.entry(col).or_insert((0.0, 0.0));
                    e.0 += a * alpha;
                    e.1 += (a * alpha).abs();
                }
            }
            // A coefficient the merges cancelled is zero, not the round-off
            // it evaluates to: `6x0 − 14x1` under `x1 = (3/7)x0` leaves
            // ~9e-16, and a row `9e-16·p̃ = ε` would pin `p̃` to garbage or
            // make the reduced KKT nearly singular where the unreduced path
            // would have rank-tested the dependent row away. It stays in the
            // pattern as a zero, like an entry that is zero in `J` itself:
            // dropped, it would come and go with the iterate, and each change
            // is a new symbolic analysis of the reduced KKT (gh#1485).
            let entries: BTreeMap<usize, Number> = entries
                .into_iter()
                .map(|(c, (v, mag))| (c, if v.abs() > CANCEL_EPS * mag { v } else { 0.0 }))
                .collect();
            if entries.values().all(|&v| v == 0.0) && row.iter().any(|&(_, a)| a != 0.0) {
                // A row on fixed variables only, or one the merges cancelled:
                // nothing left to pose it on. Decline rather than drop it. A
                // row that is zero in `J` itself is kept, as it was there.
                return None;
            }
            let rr = kept.len();
            row_map[r] = Some(rr);
            kept.push(r);
            for (col, v) in entries {
                jir.push((rr + 1) as Index);
                jjc.push((col + 1) as Index);
                jv.push(v);
            }
            rbl.push(if finite_lo(bl[r]) {
                bl[r] - jc_r
            } else {
                NLP_LOWER_BOUND_INF
            });
            rbu.push(if finite_up(bu[r]) {
                bu[r] - jc_r
            } else {
                NLP_UPPER_BOUND_INF
            });
        }
        let mk = kept.len();

        // MᵀHM, and Mᵀ(g + Hc).
        let h = data.unlifted_h();
        let mut hm: BTreeMap<(usize, usize), Number> = BTreeMap::new();
        let (hi, hj, hv) = (h.irows(), h.jcols(), h.values());
        for t in 0..hv.len() {
            let (i, j) = ((hi[t] - 1) as usize, (hj[t] - 1) as usize);
            let ((Some(ci), ai, _), (Some(cj), aj, _)) = (rep[i], rep[j]) else {
                continue;
            };
            let v = ai * aj * hv[t];
            let key = (ci.max(cj), ci.min(cj));
            let add = if i != j && ci == cj { 2.0 * v } else { v };
            *hm.entry(key).or_insert(0.0) += add;
        }
        let hc = h_times_x(h, &c);
        let g = &data.g[..n];
        let mut rg = vec![0.0; k];
        for v in 0..n {
            if let (Some(col), a, _) = rep[v] {
                rg[col] += a * (g[v] + hc[v]);
            }
        }
        let obj_const = c
            .iter()
            .zip(hc.iter().zip(g))
            .map(|(ci, (hci, gi))| ci * (0.5 * hci + gi))
            .sum();

        let (mut rxl, mut rxu) = (Vec::with_capacity(k), Vec::with_capacity(k));
        let (mut lo_owner, mut up_owner) = (Vec::with_capacity(k), Vec::with_capacity(k));
        let mut point_box = Vec::with_capacity(k);
        for &s in &survivor {
            rxl.push(if lo[s].owner.is_some() {
                lo[s].val
            } else {
                NLP_LOWER_BOUND_INF
            });
            rxu.push(if up[s].owner.is_some() {
                up[s].val
            } else {
                NLP_UPPER_BOUND_INF
            });
            lo_owner.push(lo[s].owner);
            up_owner.push(up[s].owner);
            point_box
                .push(lo[s].owner.is_some() && up[s].owner.is_some() && lo[s].val == up[s].val);
        }

        let (hir, hjc, hvals): (Vec<Index>, Vec<Index>, Vec<Number>) = hm
            .into_iter()
            .map(|((i, j), v)| ((i + 1) as Index, (j + 1) as Index, v))
            .fold(
                (vec![], vec![], vec![]),
                |(mut a, mut b, mut c), (i, j, v)| {
                    a.push(i);
                    b.push(j);
                    c.push(v);
                    (a, b, c)
                },
            );
        let mut reduced = SqpQpData::build(
            &vec![0.0; k],
            &rg,
            &vec![0.0; mk],
            &rbl,
            &rbu,
            &rxl,
            &rxu,
            Triplet {
                n_rows: mk,
                n_cols: k,
                irow: jir,
                jcol: jjc,
                vals: jv,
            },
            Triplet {
                n_rows: k,
                n_cols: k,
                irow: hir,
                jcol: hjc,
                vals: hvals,
            },
            data.hessian_inertia,
        );
        if let (Some(sigma), Some(lam)) = (data.stabilization(), data.stabilization_multipliers()) {
            let lam_k: Vec<Number> = kept.iter().map(|&r| lam[r]).collect();
            reduced = reduced.stabilize(sigma, &lam_k);
        }
        Some((
            Self {
                n,
                m,
                rep,
                kept,
                row_map,
                elim,
                survivor,
                lo_owner,
                up_owner,
                point_box,
                obj_const,
                plan: PresolvePlan {
                    n,
                    m,
                    fixed: fixed_list,
                    steps,
                },
            },
            reduced,
        ))
    }

    /// Per original variable, its reduced one; `None` for a fixed variable.
    pub(crate) fn var_map(&self) -> Vec<Option<usize>> {
        self.rep.iter().map(|&(col, _, _)| col).collect()
    }

    /// Per reduced variable, the original variable it is named after.
    pub(crate) fn survivors(&self) -> &[usize] {
        &self.survivor
    }

    /// Per reduced row, its original row.
    pub(crate) fn kept_rows(&self) -> &[usize] {
        &self.kept
    }

    /// Original row count.
    pub(crate) fn n_rows(&self) -> usize {
        self.m
    }

    /// Reduced dimensions `(n, m)`.
    pub(crate) fn reduced_dims(&self) -> (usize, usize) {
        (self.survivor.len(), self.kept.len())
    }

    /// A working set in the original dimensions projected onto the reduced
    /// QP: kept rows keep their status; a survivor bound is active when the
    /// original bound that defines it is.
    pub(crate) fn reduce_working_set(&self, w: &WorkingSet) -> WorkingSet {
        let k = self.survivor.len();
        let mut out = WorkingSet::cold(k, self.kept.len());
        for (rr, &r) in self.kept.iter().enumerate() {
            out.constraints[rr] = w
                .constraints
                .get(r)
                .copied()
                .unwrap_or(ConsStatus::Inactive);
        }
        let holds = |owner: Option<(usize, Side)>| {
            owner.is_some_and(|(v, side)| match (w.bounds.get(v).copied(), side) {
                (Some(BoundStatus::Fixed), _) => true,
                (Some(BoundStatus::AtLower), Side::Lower) => true,
                (Some(BoundStatus::AtUpper), Side::Upper) => true,
                _ => false,
            })
        };
        for col in 0..k {
            out.bounds[col] = match (holds(self.lo_owner[col]), holds(self.up_owner[col])) {
                _ if self.point_box[col] => BoundStatus::Fixed,
                // Both ends of a proper interval: not a hint the QP can pin.
                (true, true) => BoundStatus::AtLower,
                (true, false) => BoundStatus::AtLower,
                (false, true) => BoundStatus::AtUpper,
                (false, false) => BoundStatus::Inactive,
            };
        }
        out
    }

    /// The reduced QP's solution (in the reduced subproblem's own, unlifted
    /// dimensions) as a solution of `data`'s QP; see the module docs.
    pub(crate) fn lift_solution(&self, data: &SqpQpData, sol: QpSolution) -> QpSolution {
        let (n, m) = (self.n, self.m);
        let expand = |xr: &[Number], offset: bool| -> Vec<Number> {
            self.rep
                .iter()
                .map(|&(col, a, b)| col.map_or(0.0, |c| a * xr[c]) + if offset { b } else { 0.0 })
                .collect()
        };
        let p = expand(&sol.x, true);

        let mut lambda_g = vec![0.0; m];
        for (rr, &r) in self.kept.iter().enumerate() {
            lambda_g[r] = sol.lambda_g[rr];
        }
        // Survivor bound multipliers to the bound that defines each.
        let mut z = vec![0.0; n];
        let mut bounds = vec![BoundStatus::Inactive; n];
        for col in 0..self.survivor.len() {
            let zr = sol.lambda_x[col];
            let status = sol.working.bounds[col];
            // An active one-sided status names the bound; the multiplier's
            // sign only decides where the status does not (`Fixed`, both
            // sides active, or inactive). Sign first would let a round-off
            // `zr = +1e-17` on a survivor `AtUpper` mark its variable
            // `AtLower`, or drop the status when there is no lower owner,
            // and the next warm start would pin the wrong bound.
            let by_sign = || {
                if zr > 0.0 {
                    self.lo_owner[col]
                } else if zr < 0.0 {
                    self.up_owner[col]
                } else {
                    None
                }
            };
            let owner = match status {
                BoundStatus::AtLower => self.lo_owner[col],
                BoundStatus::AtUpper => self.up_owner[col],
                BoundStatus::Fixed => by_sign().or(self.lo_owner[col]),
                BoundStatus::Inactive => by_sign(),
            };
            if let Some((v, side)) = owner {
                z[v] = zr / self.rep[v].1;
                if status.is_active() {
                    bounds[v] = match side {
                        Side::Lower => BoundStatus::AtLower,
                        Side::Upper => BoundStatus::AtUpper,
                    };
                }
            }
        }

        // ρ = Hp + g + J_Kᵀλ_K − z; the eliminated rows' multipliers cancel
        // it, peeled from the leaves of their forest.
        let h = data.unlifted_h();
        let mut rho = h_times_x(h, &p);
        for v in 0..n {
            rho[v] += data.g[v] - z[v];
        }
        let (ir, jc, av) = (data.a.irows(), data.a.jcols(), data.a.values());
        for t in 0..av.len() {
            let r = (ir[t] - 1) as usize;
            if self.row_map[r].is_some() {
                rho[(jc[t] - 1) as usize] += av[t] * lambda_g[r];
            }
        }
        let mut incident: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (e, row) in self.elim.iter().enumerate() {
            incident[row.i].push(e);
            incident[row.j].push(e);
        }
        let mut degree: Vec<usize> = incident.iter().map(Vec::len).collect();
        let mut used = vec![false; self.elim.len()];
        let is_root = |v: usize| self.rep[v].0.is_some_and(|c| self.survivor[c] == v);
        let mut queue: Vec<usize> = (0..n).filter(|&v| degree[v] == 1 && !is_root(v)).collect();
        while let Some(v) = queue.pop() {
            let Some(&e) = incident[v].iter().find(|&&e| !used[e]) else {
                continue;
            };
            used[e] = true;
            let row = self.elim[e];
            let (a_v, w, a_w) = if row.i == v {
                (row.a_i, row.j, row.a_j)
            } else {
                (row.a_j, row.i, row.a_i)
            };
            let lam = -rho[v] / a_v;
            lambda_g[row.row] = lam;
            rho[v] = 0.0;
            rho[w] += a_w * lam;
            degree[v] -= 1;
            degree[w] -= 1;
            if degree[w] == 1 && !is_root(w) {
                queue.push(w);
            }
        }
        // A fixed variable's multiplier is its stationarity residual.
        for v in 0..n {
            if self.rep[v].0.is_none() {
                z[v] = rho[v];
                bounds[v] = BoundStatus::Fixed;
            }
        }

        let mut constraints = vec![ConsStatus::Equality; m];
        for (rr, &r) in self.kept.iter().enumerate() {
            constraints[r] = sol.working.constraints[rr];
        }
        QpSolution {
            x: p,
            lambda_g,
            lambda_x: z,
            working: WorkingSet {
                bounds,
                constraints,
            },
            obj: sol.obj + self.obj_const,
            unbounded_ray: sol.unbounded_ray.as_deref().map(|d| expand(d, false)),
            status: sol.status,
            stats: sol.stats,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sqp::sqp_alg::solve_subproblem_qp;
    use crate::sqp::step_qp_solver::StepQpSolver;
    use pounce_qp::{HessianInertia, ParametricActiveSetSolver, QpOptions, QpStatus};

    const INF: Number = NLP_UPPER_BOUND_INF;

    fn feral_solver() -> StepQpSolver {
        ParametricActiveSetSolver::new(Box::new(pounce_feral::FeralSolverInterface::new())).into()
    }

    /// A step QP shaped like the issue's collocation toy: per interval `k`
    /// a start state `a_k`, an end copy `e_k` and a control `u_k`, the
    /// dynamics row `e_k − a_k − dt·u_k = d_k` (three nonzeros, kept), the
    /// continuity doubleton `e_k − a_{k+1} = 0` (eliminated), bounds on both
    /// copies, and `a_0` fixed. `push` > 0 drives every state to its bound,
    /// where each continuity row and its two bounds are the LICQ-failing
    /// block of the issue.
    fn collocation(n_int: usize, push: Number, b_cont: Number) -> SqpQpData {
        let n = 3 * n_int;
        let m = 2 * n_int - 1;
        let (a, e, u) = (|k: usize| 3 * k, |k: usize| 3 * k + 1, |k: usize| 3 * k + 2);
        let dt = 0.1;
        let (mut ir, mut jc, mut v) = (vec![], vec![], vec![]);
        let mut put = |r: usize, c: usize, x: Number| {
            ir.push((r + 1) as Index);
            jc.push((c + 1) as Index);
            v.push(x);
        };
        for k in 0..n_int {
            put(k, a(k), -1.0 - 0.05 * k as Number);
            put(k, e(k), 1.0);
            put(k, u(k), -dt);
        }
        for k in 0..n_int - 1 {
            put(n_int + k, e(k), 1.0);
            put(n_int + k, a(k + 1), -1.0);
        }
        let jac = Triplet {
            n_rows: m,
            n_cols: n,
            irow: ir,
            jcol: jc,
            vals: v,
        };
        let (mut hi, mut hj, mut hv) = (vec![], vec![], vec![]);
        for i in 0..n {
            hi.push((i + 1) as Index);
            hj.push((i + 1) as Index);
            hv.push(if i % 3 == 2 { 1.0 } else { 0.2 });
        }
        // An off-diagonal coupling across a continuity pair.
        hi.push((a(1) + 1) as Index);
        hj.push((e(0) + 1) as Index);
        hv.push(0.05);
        let hess = Triplet {
            n_rows: n,
            n_cols: n,
            irow: hi,
            jcol: hj,
            vals: hv,
        };
        let mut grad = vec![0.0; n];
        let (mut xl, mut xu) = (vec![0.0; n], vec![INF; n]);
        for k in 0..n_int {
            grad[a(k)] = push;
            grad[e(k)] = push;
            grad[u(k)] = 0.1;
            xl[u(k)] = -1.0;
            xu[u(k)] = 1.0;
        }
        xl[a(0)] = 0.3;
        xu[a(0)] = 0.3;
        let mut b = vec![0.0; m];
        for (k, bk) in b.iter_mut().enumerate().take(n_int) {
            *bk = 0.01 * k as Number;
        }
        for bk in b.iter_mut().skip(n_int) {
            *bk = b_cont;
        }
        SqpQpData::build(
            &vec![0.0; n],
            &grad,
            &vec![0.0; m],
            &b,
            &b,
            &xl,
            &xu,
            jac,
            hess,
            HessianInertia::Psd,
        )
    }

    fn solve(data: &SqpQpData) -> (QpSolution, u32) {
        let mut solver = feral_solver();
        let opts = QpOptions {
            max_iter: 1000,
            ..QpOptions::sqp_subproblem()
        };
        let sol = solve_subproblem_qp(&mut solver, data, data.as_qp(), None, &opts, None, "test")
            .unwrap();
        (sol, solver.diagnostics().rank_guard_calls)
    }

    /// The KKT conditions of `data`'s unlifted QP at `sol`, to `tol`:
    /// stationarity `Hp + g + Jᵀλ − z = 0`, feasibility, and a bound
    /// multiplier only on a bound that holds, with the right sign.
    fn assert_kkt(data: &SqpQpData, sol: &QpSolution, tol: Number) {
        let (n, m) = (data.n, data.m);
        let p = &sol.x;
        assert_eq!((p.len(), sol.lambda_g.len(), sol.lambda_x.len()), (n, m, n));
        let mut r = h_times_x(data.unlifted_h(), p);
        let mut jp = vec![0.0; m];
        let (ir, jc, av) = (data.a.irows(), data.a.jcols(), data.a.values());
        for t in 0..av.len() {
            let (i, j) = ((ir[t] - 1) as usize, (jc[t] - 1) as usize);
            r[j] += av[t] * sol.lambda_g[i];
            jp[i] += av[t] * p[j];
        }
        for v in 0..n {
            r[v] += data.g[v] - sol.lambda_x[v];
            assert!(r[v].abs() < tol, "stationarity at {v}: {:e}", r[v]);
            assert!(
                p[v] >= data.xl[v] - tol && p[v] <= data.xu[v] + tol,
                "box {v}"
            );
            let z = sol.lambda_x[v];
            if z > tol {
                assert!(
                    (p[v] - data.xl[v]).abs() < tol,
                    "z_{v} > 0 off its lower bound"
                );
            }
            if z < -tol {
                assert!(
                    (p[v] - data.xu[v]).abs() < tol,
                    "z_{v} < 0 off its upper bound"
                );
            }
        }
        for i in 0..m {
            assert!(
                jp[i] >= data.bl[i] - tol && jp[i] <= data.bu[i] + tol,
                "row {i}"
            );
        }
    }

    #[test]
    fn reduction_eliminates_the_continuity_rows_and_the_fixed_state() {
        let data = collocation(6, 2.0, 0.0);
        let (pre, reduced) = QpPresolve::build(&data, &data.bl, &data.bu).unwrap();
        // 6 doubletons gone (5 continuity + none else), a_0 fixed: n 18 → 12,
        // m 11 → 6.
        assert_eq!(pre.reduced_dims(), (12, 6));
        assert_eq!((reduced.n, reduced.m), (12, 6));
        // Each merged pair has one lower bound left on its survivor.
        assert!(reduced.xl.iter().all(|&l| l > NLP_LOWER_BOUND_INF));
    }

    /// The presolved solve reaches the same step and objective as the full
    /// one, and its lifted multipliers satisfy the full QP's KKT conditions
    /// — eliminated rows' multipliers and fixed variables' included.
    #[test]
    fn presolved_step_is_a_kkt_point_of_the_full_qp() {
        for (push, b_cont) in [(2.0, 0.0), (-0.3, 0.0), (2.0, 0.02)] {
            let data = collocation(8, push, b_cont);
            let (full, _) = solve(&data);
            let data_p = collocation(8, push, b_cont).with_presolve(true);
            let (pre, _) = solve(&data_p);
            assert_eq!(full.status, QpStatus::Optimal);
            assert_eq!(pre.status, QpStatus::Optimal);
            let dp = full
                .x
                .iter()
                .zip(&pre.x)
                .fold(0.0_f64, |a, (x, y)| a.max((x - y).abs()));
            assert!(dp < 1e-8, "step differs by {dp:e} (push={push})");
            assert!((full.obj - pre.obj).abs() < 1e-8, "objective");
            assert_kkt(&data, &pre, 1e-8);
            // Every eliminated row is reported active.
            for k in 8..15 {
                assert_eq!(pre.working.constraints[k], ConsStatus::Equality);
            }
        }
    }

    /// With the eliminated rows' targets moved (as a second-order
    /// correction re-centres them), the reduction follows the bounds it is
    /// given.
    #[test]
    fn presolve_uses_the_row_bounds_it_is_handed() {
        let data = collocation(5, 1.0, 0.0).with_presolve(true);
        let mut bl = data.bl.clone();
        for b in bl.iter_mut().skip(5) {
            *b = -0.05;
        }
        let bu = bl.clone();
        let mut solver = feral_solver();
        let opts = QpOptions::sqp_subproblem();
        let qp = data.as_qp_with_row_bounds(&bl, &bu);
        let sol = solve_subproblem_qp(&mut solver, &data, qp, None, &opts, None, "soc").unwrap();
        assert_eq!(sol.status, QpStatus::Optimal);
        let a = |k: usize| 3 * k;
        let e = |k: usize| 3 * k + 1;
        for k in 0..4 {
            assert!((sol.x[e(k)] - sol.x[a(k + 1)] + 0.05).abs() < 1e-10);
        }
    }

    /// Stabilized and presolved: the reduced QP is stabilized over its kept
    /// rows, the eliminated ones held exactly.
    #[test]
    fn presolve_composes_with_stabilization() {
        let data = collocation(8, 2.0, 0.0);
        let lam = vec![0.1; data.m];
        let sigma = 1e-8;
        let stab = collocation(8, 2.0, 0.0)
            .with_presolve(true)
            .stabilize(sigma, &lam);
        let (pre, reduced) = QpPresolve::build(&stab, &stab.bl, &stab.bu).unwrap();
        assert_eq!(reduced.stabilization(), Some(sigma));
        assert_eq!(pre.reduced_dims().1, reduced.m);
        let (sol, _) = solve(&stab);
        assert_eq!(sol.status, QpStatus::Optimal);
        // The continuity rows hold exactly; the step is the unstabilized one
        // up to `O(σ·|λ|)` per kept row.
        for k in 0..7 {
            assert!((sol.x[3 * k + 1] - sol.x[3 * (k + 1)]).abs() < 1e-10);
        }
        let (full, _) = solve(&data);
        let dp = full
            .x
            .iter()
            .zip(&sol.x)
            .fold(0.0_f64, |a, (x, y)| a.max((x - y).abs()));
        assert!(dp < 1e-5, "{dp:e}");
    }

    #[test]
    fn working_sets_map_both_ways() {
        let data = collocation(4, 2.0, 0.0);
        let (pre, _) = QpPresolve::build(&data, &data.bl, &data.bu).unwrap();
        let mut w = WorkingSet::cold(data.n, data.m);
        // e_0 at its lower bound: the survivor of {e_0, a_1} is active.
        w.bounds[1] = BoundStatus::AtLower;
        w.constraints[0] = ConsStatus::Equality;
        let wr = pre.reduce_working_set(&w);
        assert_eq!(wr.bounds.iter().filter(|b| b.is_active()).count(), 1);
        assert_eq!(wr.constraints[0], ConsStatus::Equality);
    }

    /// Coupled bounds that contradict (`e_0 ≥ 0`, `a_1 ≤ −1`, `e_0 = a_1`)
    /// decline the reduction rather than pose an infeasible box.
    #[test]
    fn contradictory_coupled_bounds_decline() {
        let mut data = collocation(3, 1.0, 0.0);
        data.xu[3] = -1.0;
        data.xl[3] = -2.0;
        assert!(QpPresolve::build(&data, &data.bl, &data.bu).is_none());
    }

    /// `H = I`, `g = 1`, `x ≥ 0`, and one equality row `a x_i + b x_j = 0`
    /// per `(i, a, j, b)`, eliminated in that order.
    fn doubletons(len: usize, rows: &[(usize, Number, usize, Number)]) -> SqpQpData {
        let m = rows.len();
        let (mut ir, mut jc, mut v) = (vec![], vec![], vec![]);
        for (r, &(i, a, j, b)) in rows.iter().enumerate() {
            ir.extend([(r + 1) as Index, (r + 1) as Index]);
            jc.extend([(i + 1) as Index, (j + 1) as Index]);
            v.extend([a, b]);
        }
        let jac = Triplet {
            n_rows: m,
            n_cols: len,
            irow: ir,
            jcol: jc,
            vals: v,
        };
        let idx: Vec<Index> = (1..=len as Index).collect();
        let hess = Triplet {
            n_rows: len,
            n_cols: len,
            irow: idx.clone(),
            jcol: idx,
            vals: vec![1.0; len],
        };
        SqpQpData::build(
            &vec![0.0; len],
            &vec![1.0; len],
            &vec![0.0; m],
            &vec![0.0; m],
            &vec![0.0; m],
            &vec![0.0; len],
            &vec![INF; len],
            jac,
            hess,
            HessianInertia::Psd,
        )
    }

    /// `x_i − 20 x_{i+1} = 0` for `i < 4` eliminates `x_{i+1} = 0.05 x_i`
    /// down to `α = 0.05⁴ = 6.25e-6` on `x_4`, every link's own `γ` in
    /// range. Then `50 x_0 − x_5 = 0` eliminates `x_0`'s whole group onto
    /// `x_5` with `γ = 0.02`, also in range, which composes `x_4`'s `α` to
    /// `1.25e-7`.
    fn small_alpha_merge() -> SqpQpData {
        let mut rows: Vec<_> = (0..4).map(|i| (i, 1.0, i + 1, -20.0)).collect();
        rows.push((0, 50.0, 5, -1.0));
        doubletons(6, &rows)
    }

    /// Review of gh#1344: the composed `|α|` is bounded from below as well
    /// as above. Each link's `γ` is checked, but a group merged onto a new
    /// survivor multiplies every member's `α` by that merge's `γ`, and
    /// `lift_solution` divides a survivor's bound multiplier by `α`.
    #[test]
    fn a_merge_that_would_compose_alpha_below_pivot_min_is_declined() {
        let data = small_alpha_merge();
        let (pre, _) = QpPresolve::build(&data, &data.bl, &data.bu).unwrap();
        for (v, &(col, alpha, _)) in pre.rep.iter().enumerate() {
            if col.is_some() {
                assert!(
                    (PIVOT_MIN..=PIVOT_MAX).contains(&alpha.abs()),
                    "x_{v} carries α = {alpha:e}"
                );
            }
        }
        // The chain is eliminated, the merge row kept.
        assert_eq!(pre.reduced_dims(), (2, 1));
        let (sol, _) = solve(&small_alpha_merge().with_presolve(true));
        assert_eq!(sol.status, QpStatus::Optimal);
        assert_kkt(&data, &sol, 1e-8);
    }

    /// Review of gh#1344: the reduced QP's `hess_inf` is its own `MᵀHM`'s,
    /// not the original's: `ipm_seeded_step_qp` scales its PSD-certificate
    /// tolerance by it.
    #[test]
    fn reduced_hess_inf_is_the_reduced_hessians() {
        let data = doubletons(4, &[(0, 1.0, 1, -20.0), (1, 1.0, 2, -20.0)]);
        let (_, reduced) = QpPresolve::build(&data, &data.bl, &data.bu).unwrap();
        let max = reduced
            .unlifted_h()
            .values()
            .iter()
            .fold(0.0, |a: Number, v| a.max(v.abs()));
        assert_eq!(reduced.hess_inf, max);
        assert!(reduced.hess_inf > data.hess_inf, "H = I merges to 1 + Σα²");
    }

    /// Only an optimum, a time-limit cut-off or an expired deadline from the
    /// reduced QP is final; anything else is solved again unreduced.
    #[test]
    fn which_reduced_outcomes_are_final() {
        use pounce_qp::QpError;
        let (base, _) = solve(&doubletons(2, &[(0, 1.0, 1, -20.0)]));
        let with = |status| {
            Ok(QpSolution {
                status,
                ..base.clone()
            })
        };
        assert!(reduced_outcome_is_final(&with(QpStatus::Optimal)));
        assert!(reduced_outcome_is_final(&with(QpStatus::TimeLimit)));
        assert!(reduced_outcome_is_final(&Err(QpError::DeadlineExpired)));
        for status in [
            QpStatus::MaxIter,
            QpStatus::NumericalError,
            QpStatus::Infeasible,
            QpStatus::Unbounded,
        ] {
            assert!(!reduced_outcome_is_final(&with(status)), "{status:?}");
        }
    }

    /// Two-variable equality rows `rows[r] = (a, b, rhs)`: `a x_0 + b x_1 =
    /// rhs`, `H = I`, `g = 0`, `x` free.
    fn pair_rows(rows: &[(Number, Number, Number)]) -> SqpQpData {
        let m = rows.len();
        let (mut ir, mut jc, mut v) = (vec![], vec![], vec![]);
        for (r, &(a, b, _)) in rows.iter().enumerate() {
            ir.extend([(r + 1) as Index, (r + 1) as Index]);
            jc.extend([1, 2]);
            v.extend([a, b]);
        }
        let rhs: Vec<Number> = rows.iter().map(|r| r.2).collect();
        SqpQpData::build(
            &[0.0, 0.0],
            &[0.0, 0.0],
            &vec![0.0; m],
            &rhs,
            &rhs,
            &[NLP_LOWER_BOUND_INF; 2],
            &[INF; 2],
            Triplet {
                n_rows: m,
                n_cols: 2,
                irow: ir,
                jcol: jc,
                vals: v,
            },
            Triplet {
                n_rows: 2,
                n_cols: 2,
                irow: vec![1, 2],
                jcol: vec![1, 2],
                vals: vec![1.0, 1.0],
            },
            HessianInertia::Psd,
        )
    }

    /// `ssebnln` in review of gh#1344: a bilinear row linearized where its
    /// variables are ~1e-22 has entries ~1e-21. Their ratio passes the pivot
    /// test, but eliminating through the row made its multiplier a residual
    /// divided by 1e-21: 3e24, against 1.2e3 unreduced, and the SQP stopped
    /// at dual infeasibility 396 instead of converging. Such a row is kept.
    #[test]
    fn a_numerically_empty_doubleton_is_kept() {
        let data = pair_rows(&[(1.5e-21, -4.7e-22, 0.0)]);
        assert!(QpPresolve::build(&data, &data.bl, &data.bu).is_none());
        // The same row at ordinary scale is eliminated.
        let data = pair_rows(&[(1.5, -0.47, 0.0)]);
        assert!(QpPresolve::build(&data, &data.bl, &data.bu).is_some());
    }

    /// `infeasible_equalities` (L-BFGS) in review of gh#1344: two nearly
    /// parallel equality rows. Substituting the first into the second
    /// cancels it to a coefficient of ~1e-8, and the reduced QP ended
    /// `Optimal` at a step of ~1e11 that is a KKT point of nothing. The
    /// lifted answer is now checked against the full QP and, failing,
    /// solved unreduced: the presolved solve reports what the plain one does.
    #[test]
    fn a_lifted_answer_that_is_no_kkt_point_is_solved_unreduced() {
        let rows = [
            (4.009716556889212e4, 4.009716556888027e4, 1.0),
            (1.0, 1.0, 2.0),
        ];
        let data = pair_rows(&rows);
        let (pre, reduced) = QpPresolve::build(&data, &data.bl, &data.bu).unwrap();
        let (red, _) = solve(&reduced);
        let lifted = pre.lift_solution(&data, red);
        if lifted.status == QpStatus::Optimal {
            assert!(
                !lifted_is_kkt(
                    &data,
                    &data.bl,
                    &data.bu,
                    &lifted,
                    &QpOptions::sqp_subproblem()
                ),
                "lifted step {:?} passed the KKT test",
                lifted.x
            );
        }
        let (plain, _) = solve(&pair_rows(&rows));
        let (presolved, _) = solve(&pair_rows(&rows).with_presolve(true));
        assert_eq!(presolved.status, plain.status);
        assert_ne!(
            plain.status,
            QpStatus::Optimal,
            "the rows contradict each other"
        );
    }

    /// The KKT test passes every lifted optimum of the well-posed QPs above.
    #[test]
    fn sound_lifted_optima_pass_the_kkt_test() {
        let opts = QpOptions::sqp_subproblem();
        for data in [
            collocation(8, 2.0, 0.0),
            collocation(8, -0.3, 0.02),
            small_alpha_merge(),
        ] {
            let (pre, reduced) = QpPresolve::build(&data, &data.bl, &data.bu).unwrap();
            let (red, _) = solve(&reduced);
            let lifted = pre.lift_solution(&data, red);
            assert_eq!(lifted.status, QpStatus::Optimal);
            assert!(lifted_is_kkt(&data, &data.bl, &data.bu, &lifted, &opts));
        }
    }

    /// Review of gh#1344: a kept row that the merges cancel only up to
    /// round-off. `3x0 − 7x1 = 0` eliminates `x1 = (3/7)x0`, and the kept
    /// `7.8x0 − 18.2x1 = 0` (2.6 times it) then evaluates to `1.8e-15·x0 =
    /// 0` rather than to an empty row. (`6x0 − 14x1` happens to cancel
    /// exactly in IEEE arithmetic, as unit coefficients do, so neither shows
    /// it.) The cancelled row must reach the decline, as an exact
    /// cancellation does, so the dependent pair is left to the unreduced
    /// QP's rank test.
    #[test]
    fn a_row_cancelled_to_round_off_is_declined() {
        assert_ne!(7.8 - 18.2 * (3.0 / 7.0), 0.0, "the pair leaves round-off");
        for rows in [
            [(3.0, -7.0, 0.0), (7.8, -18.2, 0.0)],
            [(3.0, -7.0, 0.0), (6.0, -14.0, 0.0)],
            [(1.0, -1.0, 0.0), (2.0, -2.0, 0.0)],
        ] {
            let data = pair_rows(&rows);
            assert!(
                QpPresolve::build(&data, &data.bl, &data.bu).is_none(),
                "{rows:?}"
            );
        }
    }

    /// Review of gh#1344: the lifted-answer KKT test scaled its feasibility
    /// tolerance by `max(|lo|, |up|)`, which on a one-sided row or bound is
    /// the 1e19 sentinel, so it accepted any violation of `J_i p ≥ 0` or
    /// `p_v ≥ 0`. Each step below is stationary (`Hp + g + Jᵀλ − z = 0`)
    /// and violates only a one-sided constraint, so only the feasibility
    /// test can reject it.
    #[test]
    fn the_kkt_test_rejects_a_violated_one_sided_row_or_bound() {
        let opts = QpOptions::sqp_subproblem();
        let (base, _) = solve(&pair_rows(&[(1.0, -1.0, 0.0)]));
        let with = |x: Vec<Number>, lambda_g: Vec<Number>, lambda_x: Vec<Number>| QpSolution {
            x,
            lambda_g,
            lambda_x,
            ..base.clone()
        };
        // `x0 − x1 = 0` and `x0 + x1 ≥ 0`, `H = I`, `g = 0`, `x` free.
        let row = SqpQpData::build(
            &[0.0, 0.0],
            &[0.0, 0.0],
            &[0.0, 0.0],
            &[0.0, 0.0],
            &[0.0, INF],
            &[NLP_LOWER_BOUND_INF; 2],
            &[INF; 2],
            Triplet {
                n_rows: 2,
                n_cols: 2,
                irow: vec![1, 1, 2, 2],
                jcol: vec![1, 2, 1, 2],
                vals: vec![1.0, -1.0, 1.0, 1.0],
            },
            Triplet {
                n_rows: 2,
                n_cols: 2,
                irow: vec![1, 2],
                jcol: vec![1, 2],
                vals: vec![1.0, 1.0],
            },
            HessianInertia::Psd,
        );
        // p = (−1, −1): Hp = (−1, −1) cancelled by λ = (0, 1); row 2 is −2.
        let bad = with(vec![-1.0, -1.0], vec![0.0, 1.0], vec![0.0, 0.0]);
        assert!(!lifted_is_kkt(&row, &row.bl, &row.bu, &bad, &opts));
        let good = with(vec![0.0, 0.0], vec![0.0, 0.0], vec![0.0, 0.0]);
        assert!(lifted_is_kkt(&row, &row.bl, &row.bu, &good, &opts));

        // `p_0 ≥ 0` with no upper bound, `p_1` free, the equality row.
        let mut bound = pair_rows(&[(1.0, -1.0, 0.0)]);
        bound.xl[0] = 0.0;
        // p = (−1, −1): Hp = (−1, −1) cancelled by λ = −1 and z = (−2, 0).
        let bad = with(vec![-1.0, -1.0], vec![-1.0], vec![-2.0, 0.0]);
        assert!(!lifted_is_kkt(&bound, &bound.bl, &bound.bu, &bad, &opts));
    }

    /// Review of gh#1344: a survivor `AtUpper` whose multiplier is round-off
    /// of the wrong sign. Picking the owner bound by sign first marked the
    /// variable `AtLower` while it sat at its upper bound, and the next warm
    /// start pinned the wrong side. The active status now names the bound.
    #[test]
    fn an_active_status_names_the_owner_bound_whatever_the_multiplier_sign() {
        // `x0 − x1 = 0`; `x0 ≤ 1` and `x1 ≥ −5`, so the survivor's box is
        // `[−5, 1]` with its upper end owned by `x0`, its lower by `x1`.
        let mut data = pair_rows(&[(1.0, -1.0, 0.0)]);
        data.xu[0] = 1.0;
        data.xl[1] = -5.0;
        let (pre, reduced) = QpPresolve::build(&data, &data.bl, &data.bu).unwrap();
        assert_eq!(pre.reduced_dims(), (1, 0));
        let (base, _) = solve(&reduced);
        let alpha = pre.rep[0].1;
        let at_upper = |zr: Number| QpSolution {
            x: vec![(1.0 - pre.rep[0].2) / alpha],
            lambda_x: vec![zr],
            working: WorkingSet {
                bounds: vec![if alpha > 0.0 {
                    BoundStatus::AtUpper
                } else {
                    BoundStatus::AtLower
                }],
                constraints: vec![],
            },
            ..base.clone()
        };
        for zr in [1e-17, -1e-17, 0.0] {
            let lifted = pre.lift_solution(&data, at_upper(zr));
            assert_eq!(
                lifted.working.bounds,
                vec![BoundStatus::AtUpper, BoundStatus::Inactive],
                "zr = {zr:e}"
            );
        }
    }

    /// Survivor variables of a reduction, by original index.
    fn survivors(pre: &QpPresolve) -> Vec<usize> {
        pre.survivor.clone()
    }

    /// gh#1345 P5: a value change that flips the fresh planner's choice
    /// leaves a replayed plan's. `x0 − 1.2 x1 = 0` has comparable pivots, and
    /// the fresh planner eliminates `x1` (the tie goes to `j`).
    /// `12 x0 − x1 = 0` has them a factor 12 apart, and the fresh planner
    /// eliminates `x0`, the larger pivot: another survivor, and another
    /// reduced QP. Replayed, the first plan still eliminates `x1`, whose
    /// pivot is 1/12 of the row's larger coefficient, inside
    /// `REPLAY_PIVOT_RATIO`.
    #[test]
    fn a_replayed_plan_keeps_its_survivors_where_a_fresh_one_moves() {
        let first = doubletons(3, &[(0, 1.0, 1, -1.2)]);
        let (pre1, _) = QpPresolve::build(&first, &first.bl, &first.bu).unwrap();
        assert_eq!(survivors(&pre1), vec![0, 2]);

        let moved = doubletons(3, &[(0, 12.0, 1, -1.0)]);
        let (fresh, _) = QpPresolve::build(&moved, &moved.bl, &moved.bu).unwrap();
        assert_eq!(survivors(&fresh), vec![1, 2], "the fresh plan did not move");

        let (pre2, reduced, replayed) =
            QpPresolve::build_replaying(&moved, &moved.bl, &moved.bu, Some(pre1.plan())).unwrap();
        assert!(replayed);
        assert_eq!(survivors(&pre2), survivors(&pre1));
        assert_eq!(pre2.plan(), pre1.plan());
        assert_eq!((reduced.n, reduced.m), (2, 0));
    }

    /// A replay that holds also plans every other row fresh, so the plan
    /// grows as rows come to qualify: row 1 is an inequality when the plan is
    /// made and an equality at the next step QP. Row 0's step is replayed
    /// (its coefficients moved so the fresh planner would eliminate the
    /// other side), and row 1 is added after it.
    #[test]
    fn a_replayed_plan_grows_by_rows_that_come_to_qualify() {
        let first = doubletons(4, &[(0, 1.0, 1, -1.2), (2, 1.0, 3, -1.0)]);
        let bu = vec![0.0, 1.0];
        let (pre1, _) = QpPresolve::build(&first, &first.bl, &bu).unwrap();
        assert_eq!(survivors(&pre1), vec![0, 2, 3]);

        let moved = doubletons(4, &[(0, 12.0, 1, -1.0), (2, 1.0, 3, -1.0)]);
        let (pre2, reduced, replayed) =
            QpPresolve::build_replaying(&moved, &moved.bl, &moved.bu, Some(pre1.plan())).unwrap();
        assert!(replayed);
        assert_eq!(
            survivors(&pre2),
            vec![0, 2],
            "row 0 not replayed or row 1 not added"
        );
        assert_eq!(pre2.plan().steps[..1], pre1.plan().steps[..]);
        assert_eq!(pre2.plan().steps.len(), 2);
        assert_eq!((reduced.n, reduced.m), (2, 0));
    }

    /// The other branch: a replay that no longer holds is planned afresh,
    /// whichever check it fails. A pivot of 1/20 of the row's larger
    /// coefficient is past `REPLAY_PIVOT_RATIO`; a row that is no longer an
    /// equality, a newly fixed variable, or another shape ends it too.
    #[test]
    fn a_replay_that_no_longer_holds_is_planned_afresh() {
        let first = doubletons(3, &[(0, 1.0, 1, -1.2)]);
        let (pre1, _) = QpPresolve::build(&first, &first.bl, &first.bu).unwrap();
        let plan = pre1.plan();

        let small_pivot = doubletons(3, &[(0, 20.0, 1, -1.0)]);
        let (pre, _, replayed) =
            QpPresolve::build_replaying(&small_pivot, &small_pivot.bl, &small_pivot.bu, Some(plan))
                .unwrap();
        assert!(!replayed);
        assert_eq!(survivors(&pre), vec![1, 2]);

        // The row relaxed to an inequality: nothing to eliminate at all.
        let bu = vec![1.0];
        assert!(QpPresolve::build_replaying(&first, &first.bl, &bu, Some(plan)).is_none());

        // A variable newly fixed: the replay declines, the fresh plan fixes
        // it and still eliminates the row.
        let mut fixed = doubletons(3, &[(0, 1.0, 1, -1.2)]);
        fixed.xl[2] = 0.5;
        fixed.xu[2] = 0.5;
        let (pre, _, replayed) =
            QpPresolve::build_replaying(&fixed, &fixed.bl, &fixed.bu, Some(plan)).unwrap();
        assert!(!replayed);
        assert_eq!(survivors(&pre), vec![0]);

        // Another shape.
        let wider = doubletons(4, &[(0, 1.0, 1, -1.2)]);
        let (_, _, replayed) =
            QpPresolve::build_replaying(&wider, &wider.bl, &wider.bu, Some(plan)).unwrap();
        assert!(!replayed);
    }

    /// `x0 − x1 = 0` and one more equality, `kept · x = rhs`, over three
    /// variables in `[−1, 1]`, `H = I`. Every coefficient is stored, zero or
    /// not, as a model's fixed Jacobian structure is.
    fn pair_and_kept(pair: [Number; 3], kept: [Number; 3], rhs: Number) -> SqpQpData {
        SqpQpData::build(
            &[0.0; 3],
            &[0.0, 0.0, -1.0],
            &[0.0; 2],
            &[0.0, rhs],
            &[0.0, rhs],
            &[-1.0; 3],
            &[1.0; 3],
            Triplet {
                n_rows: 2,
                n_cols: 3,
                irow: vec![1, 1, 1, 2, 2, 2],
                jcol: vec![1, 2, 3, 1, 2, 3],
                vals: [pair, kept].concat(),
            },
            Triplet {
                n_rows: 3,
                n_cols: 3,
                irow: vec![1, 2, 3],
                jcol: vec![1, 2, 3],
                vals: vec![1.0; 3],
            },
            HessianInertia::Psd,
        )
    }

    /// gh#1485: a replayed plan keeps the reduced Jacobian's pattern, not
    /// only its size, when a kept row's coefficient is zero at one iterate
    /// and not at the next. Each half is one way that happens: the entry is
    /// zero in `J` itself, or the merge of `x0` and `x1` cancels it. Either
    /// was dropped, so the QP solver analysed a new pattern. The zero leaves
    /// the answer alone. The pair's stored zero on `x2` does not stop it
    /// from being eliminated.
    #[test]
    fn a_replayed_plan_keeps_the_jacobian_pattern_across_zeros() {
        let pair = [1.0, -1.0, 0.0];
        for (zero, moved) in [
            ([1.0, 1.0, 0.0], [1.0, 1.0, 1e-3]),
            ([1.0, -1.0, 1.0], [1.0, -0.9, 1.0]),
            // To round-off: 0.1 + 0.2 − 0.3 is not zero in floating point.
            ([0.1 + 0.2, -0.3, 1.0], [1.0, -0.9, 1.0]),
        ] {
            let first = pair_and_kept(pair, zero, 0.5);
            let (pre1, red1) = QpPresolve::build(&first, &first.bl, &first.bu).unwrap();
            assert_eq!((red1.n, red1.m), (2, 1), "{zero:?}");
            assert_eq!(
                red1.a.values().iter().filter(|&&v| v == 0.0).count(),
                1,
                "precondition: {zero:?} has one zero once reduced"
            );

            let next = pair_and_kept(pair, moved, 0.5);
            let (_, red2, replayed) =
                QpPresolve::build_replaying(&next, &next.bl, &next.bu, Some(pre1.plan())).unwrap();
            assert!(replayed, "{zero:?}");
            assert_eq!(red1.a.irows(), red2.a.irows(), "{zero:?}");
            assert_eq!(red1.a.jcols(), red2.a.jcols(), "{zero:?}");

            let (sol, _) = solve(&red1);
            let lifted = pre1.lift_solution(&first, sol);
            assert_eq!(lifted.status, QpStatus::Optimal, "{zero:?}");
            assert_kkt(&first, &lifted, 1e-8);
        }
    }

    /// A row that is zero in `J` itself is posed as it is there, on its
    /// stored zeros. Only a row the reduction emptied declines
    /// (`a_row_cancelled_to_round_off_is_declined`).
    #[test]
    fn a_row_that_is_zero_before_the_reduction_is_kept() {
        let data = pair_and_kept([1.0, -1.0, 0.0], [0.0; 3], 0.0);
        let (pre, reduced) = QpPresolve::build(&data, &data.bl, &data.bu).unwrap();
        assert_eq!(pre.kept_rows(), &[1]);
        assert_eq!(reduced.a.values(), &[0.0, 0.0]);
    }

    /// The other branch of keeping a plan: a reduced solve that is not kept
    /// (here the reduced QP is infeasible, so the unreduced one is solved)
    /// leaves no plan on the solver, and a plan an earlier QP left is dropped.
    #[test]
    fn a_reduction_whose_solve_falls_back_leaves_no_plan() {
        let mut solver = feral_solver();
        let opts = QpOptions {
            max_iter: 1000,
            ..QpOptions::sqp_subproblem()
        };
        let feasible = doubletons(3, &[(0, 1.0, 1, -1.2)]).with_presolve(true);
        solve_subproblem_qp(
            &mut solver,
            &feasible,
            feasible.as_qp(),
            None,
            &opts,
            None,
            "test",
        )
        .unwrap();
        assert!(solver.presolve_plan().is_some());

        // x0 = 1.2 x1 (eliminated), and x0 + x2 <= -1 with every x >= 0.
        let mut infeasible = doubletons(3, &[(0, 1.0, 1, -1.2), (0, 1.0, 2, 1.0)]);
        infeasible.bl[1] = -INF;
        infeasible.bu[1] = -1.0;
        let infeasible = infeasible.with_presolve(true);
        assert!(
            QpPresolve::build(&infeasible, &infeasible.bl, &infeasible.bu).is_some(),
            "the presolve must reduce this QP for the test to reach the fallback"
        );
        let sol = solve_subproblem_qp(
            &mut solver,
            &infeasible,
            infeasible.as_qp(),
            None,
            &opts,
            None,
            "test",
        );
        assert!(!matches!(&sol, Ok(s) if s.status == QpStatus::Optimal));
        assert!(
            solver.presolve_plan().is_none(),
            "a plan whose reduced solve fell back was kept"
        );
    }

    /// End to end through `solve_subproblem_qp`: two consecutive step QPs on
    /// one solver, the second with the moved coefficients. The second is
    /// reduced by replaying the first's plan, which the solver kept, and
    /// its lifted step is the unreduced QP's KKT point.
    #[test]
    fn consecutive_step_qps_on_one_solver_replay_the_plan() {
        let mut solver = feral_solver();
        let opts = QpOptions {
            max_iter: 1000,
            ..QpOptions::sqp_subproblem()
        };
        let grad_push = |rows: &[(usize, Number, usize, Number)]| {
            let mut d = doubletons(3, rows);
            d.g[2] = -1.0;
            d.with_presolve(true)
        };
        let first = grad_push(&[(0, 1.0, 1, -1.2)]);
        solve_subproblem_qp(
            &mut solver,
            &first,
            first.as_qp(),
            None,
            &opts,
            None,
            "test",
        )
        .unwrap();
        let plan1 = solver.presolve_plan().cloned().expect("no plan kept");

        let moved = grad_push(&[(0, 12.0, 1, -1.0)]);
        let sol = solve_subproblem_qp(
            &mut solver,
            &moved,
            moved.as_qp(),
            None,
            &opts,
            None,
            "test",
        )
        .unwrap();
        assert_eq!(sol.status, QpStatus::Optimal);
        assert_kkt(&moved, &sol, 1e-8);
        let plan2 = solver.presolve_plan().cloned().unwrap();
        assert_eq!(plan2, plan1, "the second step QP did not replay the plan");
    }
}
