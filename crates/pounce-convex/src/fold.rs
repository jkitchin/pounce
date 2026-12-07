//! **LP folding** for the convex presolve (gh#1246, finding 3).
//!
//! An LP often has symmetry: columns that are interchangeable because every
//! row treats them alike, with the same cost and box. OSA-60 is the standard
//! example: after the rest of presolve it still has 57 591 columns, but only
//! a fraction of them are distinct up to such a permutation. Folding solves
//! one LP over the classes instead of the original, and lifts its answer
//! back exactly.
//!
//! # The partition
//!
//! Columns and rows are coloured, starting from what a symmetry must
//! preserve: a column's cost and box, a row's kind (equality or inequality)
//! and right-hand side. Each round then splits a class whose members see
//! different coloured neighbours: a column's new colour is its old one plus
//! the multiset of `(row colour, coefficient)` over its entries, and a row's
//! likewise over its columns. When a round splits nothing the partition is
//! **equitable**: every column of class `P` has the same multiset of
//! coefficients into every row class `Q`, and every row of `Q` the same into
//! every column class `P`. Rounds compare the multisets through a hash, for
//! speed, and the settled partition is then checked exactly, bit for bit:
//! a hash collision makes the fold be refused, never wrong. No tolerance is
//! used anywhere, so coefficients that differ in the last bit are different
//! colours.
//!
//! # The folded LP and the lift
//!
//! Write `Â[Q,P] = Σ_{j∈P} a_ij` for any row `i ∈ Q`, which is the same for
//! every `i ∈ Q` by equitability. The folded LP has one column `x̂_P` per
//! column class, with cost `|P|·c_P` and the class's box, and one row per
//! row class, `Σ_P Â[Q,P]·x̂_P (=, ≤) b_Q`. Then:
//!
//! - **Primal.** `x_j = x̂_P` for `j ∈ P` satisfies every original row `i ∈ Q`
//!   exactly as `x̂` satisfies row `Q`, with the same objective.
//! - **Dual.** Counting the weight between `Q` and `P` both ways,
//!   `|Q|·Â[Q,P] = |P|·Σ_{i∈Q} a_ij` for any `j ∈ P`. So `y_i = ŷ_Q/|Q|` and
//!   `z_j = ẑ_P/|P|` (row and bound multipliers alike) turn the folded
//!   stationarity row of `P`, divided by `|P|`, into the original one of
//!   every `j ∈ P`. Complementarity holds pair by pair, since the slacks are
//!   the folded ones and the multipliers are positive multiples.
//!
//! The lift is linear in the duals and uses no objective, so a Farkas ray of
//! the folded LP lifts by the same formulas to one of the original.
//!
//! # Scope
//!
//! LPs only (`P = 0`): with a quadratic term the folded objective is not the
//! original one under the lift. It runs only on the interior-point route
//! ([`crate::presolve::ImpliedBounds::Drop`]): the lifted point is a class
//! average, not a vertex, which a simplex or active-set engine would have to
//! undo. And it runs last, once, on the problem the rest of presolve leaves:
//! a fold that removed rows nothing else could see is not followed by
//! another fixpoint.

use crate::qp::{BOUND_INF, NEG_INF, POS_INF, QpProblem, QpSolution, Triplet};
use std::collections::HashMap;

/// Most refinement rounds a fold may take. Each round costs one pass over
/// the nonzeros; a partition still splitting after this many is abandoned,
/// since a partition that is not yet equitable cannot be folded.
const MAX_ROUNDS: usize = 200;

/// Smallest share of columns and rows a fold must remove to be attempted
/// further. Refinement only ever splits classes, so once a round leaves more
/// than `1 − MIN_SHRINK` of the nodes in classes of their own, the fold can
/// remove less than that share whatever the remaining rounds do. A model
/// with no symmetry then costs about one round, not many.
const MIN_SHRINK: f64 = 0.05;

/// Which class each original column and row belongs to, and how large each
/// class is: everything postsolve needs.
#[derive(Clone, Debug)]
pub(crate) struct FoldPlan {
    /// Folded column of each original column.
    pub col_class: Vec<u32>,
    /// Members of each folded column.
    pub col_size: Vec<u32>,
    /// Folded equality row of each original equality row.
    pub eq_class: Vec<u32>,
    pub eq_size: Vec<u32>,
    /// Folded inequality row of each original inequality row.
    pub ineq_class: Vec<u32>,
    pub ineq_size: Vec<u32>,
}

impl FoldPlan {
    /// Folded columns, equality rows and inequality rows.
    pub fn dims(&self) -> (usize, usize, usize) {
        (
            self.col_size.len(),
            self.eq_size.len(),
            self.ineq_size.len(),
        )
    }

    /// The smallest member of each class, ascending: the original column or
    /// row each folded one stands for.
    pub fn representatives(class: &[u32], classes: usize) -> Vec<usize> {
        let mut rep = vec![usize::MAX; classes];
        for (i, &k) in class.iter().enumerate() {
            if rep[k as usize] == usize::MAX {
                rep[k as usize] = i;
            }
        }
        rep
    }
}

/// A coefficient as an exact, sign-of-zero-free key.
fn key(v: f64) -> u64 {
    (v + 0.0).to_bits()
}

/// A bound as an exact key, with every absent side the same.
fn bound_key(v: f64, lower: bool) -> u64 {
    if lower && v <= -BOUND_INF {
        key(NEG_INF)
    } else if !lower && v >= BOUND_INF {
        key(POS_INF)
    } else {
        key(v)
    }
}

/// Number the distinct keys in order of first appearance, so the numbering
/// is deterministic and each class is numbered after its smallest member's
/// predecessors: class ids ascend with their representatives.
fn number<K: std::hash::Hash + Eq>(keys: impl Iterator<Item = K>) -> (Vec<u32>, usize) {
    let mut ids: HashMap<K, u32> = HashMap::new();
    let out = keys
        .map(|k| {
            let next = ids.len() as u32;
            *ids.entry(k).or_insert(next)
        })
        .collect();
    (out, ids.len())
}

/// Entries of `triplets` grouped by `major` index, minor-sorted, duplicate
/// entries summed and exact zeros dropped.
fn grouped(entries: impl Iterator<Item = (usize, usize, f64)>, m: usize) -> Vec<Vec<(u32, f64)>> {
    let mut out: Vec<Vec<(u32, f64)>> = vec![Vec::new(); m];
    for (major, minor, v) in entries {
        out[major].push((minor as u32, v));
    }
    for list in &mut out {
        list.sort_by_key(|&(k, _)| k);
        let mut merged: Vec<(u32, f64)> = Vec::with_capacity(list.len());
        for &(k, v) in list.iter() {
            match merged.last_mut() {
                Some(last) if last.0 == k => last.1 += v,
                _ => merged.push((k, v)),
            }
        }
        merged.retain(|&(_, v)| v != 0.0);
        *list = merged;
    }
    out
}

/// A 64-bit finalizer (splitmix64's), so that summing the mixed entries of a
/// multiset gives a hash that does not depend on their order.
fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Split `colour` by the multiset of `(neighbour colour, coefficient)` each
/// node sees. Returns the new colouring and its class count.
///
/// The multiset is compared through an order-free hash, so a round neither
/// allocates nor sorts. A collision can only merge two nodes that should
/// have been split; [`equitable`] catches that once refinement has settled.
fn refine(colour: &[u32], adj: &[Vec<(u32, f64)>], other: &[u32]) -> (Vec<u32>, usize) {
    number(adj.iter().zip(colour).map(|(list, &c)| {
        let h = list.iter().fold(0u64, |h, &(k, v)| {
            h.wrapping_add(mix(mix(other[k as usize] as u64) ^ key(v)))
        });
        (c, h)
    }))
}

/// Is `colour` equitable over `adj`, compared exactly: does every node see
/// the same multiset of `(neighbour colour, coefficient)` as the first
/// member of its class?
fn equitable(colour: &[u32], classes: usize, adj: &[Vec<(u32, f64)>], other: &[u32]) -> bool {
    let sig = |i: usize| {
        let mut s: Vec<(u32, u64)> = adj[i]
            .iter()
            .map(|&(k, v)| (other[k as usize], key(v)))
            .collect();
        s.sort_unstable();
        s
    };
    let mut first: Vec<Option<Vec<(u32, u64)>>> = vec![None; classes];
    (0..colour.len()).all(|i| {
        let s = sig(i);
        match &first[colour[i] as usize] {
            Some(f) => *f == s,
            None => {
                first[colour[i] as usize] = Some(s);
                true
            }
        }
    })
}

/// The coarsest equitable partition of `prob`'s columns and rows refining
/// cost, box, row kind and right-hand side, or `None` when it is trivial or
/// would remove less than [`MIN_SHRINK`] of the model, `prob` is not an LP,
/// or refinement did not settle within [`MAX_ROUNDS`] or by `deadline`.
pub(crate) fn plan(prob: &QpProblem, deadline: Option<std::time::Instant>) -> Option<FoldPlan> {
    if !prob.p_lower.is_empty() || prob.n == 0 {
        return None;
    }
    let (n, m_eq, m_ineq) = (prob.n, prob.m_eq(), prob.m_ineq());
    let m = m_eq + m_ineq;
    // Rows numbered equalities first.
    let entries = || {
        prob.a
            .iter()
            .map(|t| (t.row, t.col, t.val))
            .chain(prob.g.iter().map(|t| (m_eq + t.row, t.col, t.val)))
    };
    let rows = grouped(entries(), m);
    let cols = grouped(entries().map(|(r, c, v)| (c, r, v)), n);

    let (mut col, mut n_col) = number((0..n).map(|j| {
        (
            key(prob.c[j]),
            bound_key(prob.lb_of(j), true),
            bound_key(prob.ub_of(j), false),
        )
    }));
    let (mut row, mut n_row) = number((0..m).map(|i| {
        if i < m_eq {
            (0u8, key(prob.b[i]))
        } else {
            (1u8, key(prob.h[i - m_eq]))
        }
    }));
    let too_fine =
        |n_col: usize, n_row: usize| (n_col + n_row) as f64 > (1.0 - MIN_SHRINK) * (n + m) as f64;
    let mut settled = false;
    for _ in 0..MAX_ROUNDS {
        if too_fine(n_col, n_row) || deadline.is_some_and(|d| std::time::Instant::now() >= d) {
            return None;
        }
        let (next_col, next_n_col) = refine(&col, &cols, &row);
        let (next_row, next_n_row) = refine(&row, &rows, &next_col);
        let split = next_n_col > n_col || next_n_row > n_row;
        (col, n_col, row, n_row) = (next_col, next_n_col, next_row, next_n_row);
        if !split {
            settled = true;
            break;
        }
    }
    if !settled
        || too_fine(n_col, n_row)
        || !equitable(&col, n_col, &cols, &row)
        || !equitable(&row, n_row, &rows, &col)
    {
        return None;
    }
    // Renumber rows within each kind. A row class never mixes kinds: the
    // kind is part of the initial colour.
    let (eq_class, n_eq) = number(row[..m_eq].iter().copied());
    let (ineq_class, n_ineq) = number(row[m_eq..].iter().copied());
    let sizes = |class: &[u32], k: usize| {
        let mut s = vec![0u32; k];
        for &c in class {
            s[c as usize] += 1;
        }
        s
    };
    Some(FoldPlan {
        col_size: sizes(&col, n_col),
        col_class: col,
        eq_size: sizes(&eq_class, n_eq),
        eq_class,
        ineq_size: sizes(&ineq_class, n_ineq),
        ineq_class,
    })
}

/// The folded LP, or `None` when folding would leave a row with no entries
/// (its coefficients cancel within a class), which the solver should not be
/// handed and which presolve, having already run, would not remove.
pub(crate) fn reduce(prob: &QpProblem, plan: &FoldPlan) -> Option<QpProblem> {
    let (n_hat, m_eq_hat, m_ineq_hat) = plan.dims();
    let col_rep = FoldPlan::representatives(&plan.col_class, n_hat);
    let eq_rep = FoldPlan::representatives(&plan.eq_class, m_eq_hat);
    let ineq_rep = FoldPlan::representatives(&plan.ineq_class, m_ineq_hat);
    // Row `Q` of the folded LP is its representative row, with each entry
    // added into its column's class, in column order.
    let fold_rows = |triplets: &[Triplet], m: usize, rep: &[usize]| -> Option<Vec<Triplet>> {
        let by_row = grouped(triplets.iter().map(|t| (t.row, t.col, t.val)), m);
        let mut acc = vec![0.0f64; n_hat];
        let mut seen = vec![false; n_hat];
        let mut out = Vec::new();
        for (q, &r) in rep.iter().enumerate() {
            let mut touched: Vec<u32> = Vec::new();
            for &(j, v) in &by_row[r] {
                let p = plan.col_class[j as usize];
                if !seen[p as usize] {
                    seen[p as usize] = true;
                    touched.push(p);
                }
                acc[p as usize] += v;
            }
            touched.sort_unstable();
            let before = out.len();
            for p in touched {
                let v = acc[p as usize];
                if v != 0.0 {
                    out.push(Triplet::new(q, p as usize, v));
                }
                acc[p as usize] = 0.0;
                seen[p as usize] = false;
            }
            if out.len() == before {
                return None;
            }
        }
        Some(out)
    };
    let a = fold_rows(&prob.a, prob.m_eq(), &eq_rep)?;
    let g = fold_rows(&prob.g, prob.m_ineq(), &ineq_rep)?;
    Some(QpProblem {
        n: n_hat,
        p_lower: Vec::new(),
        c: col_rep
            .iter()
            .zip(&plan.col_size)
            .map(|(&j, &s)| s as f64 * prob.c[j])
            .collect(),
        a,
        b: eq_rep.iter().map(|&i| prob.b[i]).collect(),
        g,
        h: ineq_rep.iter().map(|&i| prob.h[i]).collect(),
        lb: col_rep.iter().map(|&j| prob.lb_of(j)).collect(),
        ub: col_rep.iter().map(|&j| prob.ub_of(j)).collect(),
    })
}

/// Lift a solution of the folded LP to the original (see the module docs).
/// Linear in the duals and objective-free, so it lifts a Farkas ray too.
pub(crate) fn postsolve(plan: &FoldPlan, red: &QpSolution) -> QpSolution {
    let at = |v: &[f64], k: u32| v.get(k as usize).copied().unwrap_or(0.0);
    let share = |v: &[f64], class: &[u32], size: &[u32]| -> Vec<f64> {
        class
            .iter()
            .map(|&k| at(v, k) / size[k as usize] as f64)
            .collect()
    };
    QpSolution {
        status: red.status,
        x: plan.col_class.iter().map(|&k| at(&red.x, k)).collect(),
        y: share(&red.y, &plan.eq_class, &plan.eq_size),
        z: share(&red.z, &plan.ineq_class, &plan.ineq_size),
        z_lb: share(&red.z_lb, &plan.col_class, &plan.col_size),
        z_ub: share(&red.z_ub, &plan.col_class, &plan.col_size),
        obj: red.obj,
        iters: red.iters,
        iterates: red.iterates.clone(),
    }
}

/// Sum an original-space vector over each class: the folded multiplier that
/// lifts back to it when it is constant on classes (a warm start's duals).
pub(crate) fn gather_sum(v: &[f64], class: &[u32], classes: usize) -> Vec<f64> {
    let mut out = vec![0.0; classes];
    for (i, &k) in class.iter().enumerate() {
        if let Some(x) = v.get(i) {
            out[k as usize] += x;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two interchangeable columns in one row fold to one.
    #[test]
    fn interchangeable_columns_fold() {
        let p = QpProblem {
            n: 3,
            p_lower: vec![],
            c: vec![1.0, 1.0, 2.0],
            a: vec![],
            b: vec![],
            g: vec![
                Triplet::new(0, 0, -1.0),
                Triplet::new(0, 1, -1.0),
                Triplet::new(0, 2, -1.0),
            ],
            h: vec![-1.0],
            lb: vec![0.0; 3],
            ub: vec![POS_INF; 3],
        };
        let plan = plan(&p, None).expect("columns 0 and 1 are interchangeable");
        assert_eq!(plan.col_class, vec![0, 0, 1]);
        let r = reduce(&p, &plan).unwrap();
        assert_eq!(r.n, 2);
        assert_eq!(r.c, vec![2.0, 2.0]);
        assert_eq!(r.g.len(), 2);
        assert_eq!(r.g[0].val, -2.0);
    }

    /// A last-bit difference in one coefficient is a different column.
    #[test]
    fn coefficients_are_compared_exactly() {
        let v = 1.0f64;
        let w = f64::from_bits(v.to_bits() + 1);
        let p = QpProblem {
            n: 2,
            p_lower: vec![],
            c: vec![1.0, 1.0],
            a: vec![Triplet::new(0, 0, v), Triplet::new(0, 1, w)],
            b: vec![1.0],
            g: vec![],
            h: vec![],
            lb: vec![0.0; 2],
            ub: vec![POS_INF; 2],
        };
        assert!(plan(&p, None).is_none());
    }

    /// Columns that cancel within a row of their own class fold to an empty
    /// row, and the fold is refused rather than hand the solver `0 ≤ h`.
    #[test]
    fn a_row_that_cancels_is_not_folded() {
        // x0 − x1 ≤ 1 and x1 − x0 ≤ 1: interchangeable columns, equal rows.
        let p = QpProblem {
            n: 2,
            p_lower: vec![],
            c: vec![1.0, 1.0],
            a: vec![],
            b: vec![],
            g: vec![
                Triplet::new(0, 0, 1.0),
                Triplet::new(0, 1, -1.0),
                Triplet::new(1, 0, -1.0),
                Triplet::new(1, 1, 1.0),
            ],
            h: vec![1.0, 1.0],
            lb: vec![0.0; 2],
            ub: vec![POS_INF; 2],
        };
        let plan = plan(&p, None).expect("the partition folds");
        assert_eq!(plan.dims(), (1, 0, 1));
        assert!(reduce(&p, &plan).is_none());
    }

    /// A colouring that merged nodes seeing different neighbours, as a hash
    /// collision would, is caught by the exact check.
    #[test]
    fn a_merged_colouring_is_not_equitable() {
        // Column 0 sees one row of class 0 with coefficient 1, column 1 sees
        // it with coefficient 2; both coloured 0.
        let cols = vec![vec![(0u32, 1.0)], vec![(0u32, 2.0)]];
        let row = vec![0u32];
        assert!(!equitable(&[0, 0], 1, &cols, &row));
        assert!(equitable(&[0, 1], 2, &cols, &row));
    }
}
