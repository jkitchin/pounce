//! Contradictory parallel linear rows (gh#1277).
//!
//! Bound propagation and redundancy detection look at one row at a time, so
//! a pair like `x0 + x1 = 1`, `x0 + x1 = 2` passes both: over the box
//! `[-10, 10]²` the activity `x0 + x1` ranges over `[-20, 20]`, which contains
//! each right-hand side. Only the pair is contradictory. Left to the solver,
//! the model is degenerate everywhere (the two rows are parallel, so LICQ
//! fails at every point), and measured on gh#1277's example the base solve
//! spends 249 iterations reaching `Infeasible_Problem_Detected` and the
//! second-opinion ladder 5,035 more confirming it.
//!
//! # The test
//!
//! For two linear rows with the same sparsity pattern,
//!
//! ```text
//!   lo_i <= a_i . x <= hi_i        lo_j <= a_j . x <= hi_j
//! ```
//!
//! take the scale `s = a_j[p] / a_i[p]` at row `i`'s largest coefficient and
//! the residual `r = a_j - s a_i`. Every feasible `x` has
//! `a_j . x = s (a_i . x) + r . x`, with `s (a_i . x)` in `s [lo_i, hi_i]`
//! (`[P, Q]`, swapped when `s < 0`) and `|r . x| <= R`, where `R` bounds
//! `Σ |r_k| |x_k|` over the declared box. So the pair is infeasible whenever
//!
//! ```text
//!   lo_j - Q > R      or      P - hi_j > R .
//! ```
//!
//! This is one aggregation of two rows, evaluated with interval reasoning;
//! nothing about it is specific to exact parallelism. Exact parallelism is
//! just the case where `R = 0`, and then the verdict does not depend on the
//! box at all, which is why the issue's example is caught with free
//! variables too.
//!
//! # Tolerances
//!
//! * **Exact parallelism** is decided without rounding: `a_j = s a_i` holds in
//!   real arithmetic iff every cross product `a_j[k] a_i[p]` equals
//!   `a_i[k] a_j[p]`, compared exactly through the products' fma error terms.
//!   Then `R = 0`. Comparing against a float `s` would not do: `1 / 1e-15` is
//!   not representable, so `(1e-15, 1e-15)` and `(1, 1)` leave a residual
//!   against every float ratio and would need a box to prove anything.
//! * **"Parallel"** decides only which pairs are *examined*, never whether a
//!   verdict is sound: a pair is a candidate when every `|r_k|` is at most
//!   [`PARALLEL_TOL`] relative to row `j`'s largest coefficient. The residual
//!   is computed with a fused multiply-add, so the computed `r_k` is the
//!   exact residual rounded once, and `R` is inflated by that rounding. A
//!   candidate with `r_k != 0` on a variable with no finite bound has
//!   `R = ∞` and proves nothing, which is right: `x0 + x1 = 1` and
//!   `x0 + (1 + 1e-15) x1 = 2` intersect at `x1 = 1e15`.
//! * **"Empty"** means empty at the solver's own acceptance, not merely in
//!   exact arithmetic (#380: a model POUNCE would call solved must never be
//!   called proved infeasible). The loosest exit, `Solved_To_Acceptable_Level`,
//!   accepts a point that violates each row by up to
//!   `acceptable_constr_viol_tol` (`1e-2` by default; the strict exit uses
//!   `constr_viol_tol`, `1e-4`), so `v` is the larger of the two, an absolute
//!   quantity in the row's own units. Two parallel rows `a . x` and `s a . x` both satisfied to
//!   within `v` need the gap, in row `j`'s units, to be at most `v (1 + |s|)`
//!   (`v` from row `j` itself, `|s| v` from row `i` carried into row `j`'s
//!   units). So the pair is certified only when
//!
//!   ```text
//!     gap - R > v (1 + |s|) .
//!   ```
//!
//!   A first version certified above `tol` (`1e-8`, row-relative). Measured:
//!   with the issue's rows at `x0 + x1 = 1` and `= 1 + 1e-6` (or `1e-7`),
//!   the solve without presolve ends `Solved_To_Acceptable_Level`, and that
//!   version reported the same model with `presolve=yes` as proved
//!   infeasible (`201`). Review of gh#1278 then pointed out that a margin at
//!   `constr_viol_tol` alone leaves a window up to `2e-2` where the
//!   acceptable exit could still be reached; it was not reached on the
//!   issue's model at any gap from `2e-4` to `3e-2` (all ended locally
//!   infeasible), but one model is not a bound, so the margin covers it. The price is that the verdict is no longer invariant under row
//!   scaling, and that is the point: `1e-15 (x0 + x1) = 2e-15` is violated
//!   by `1e-15` at any point of `x0 + x1 = 1`, which the solver accepts, so
//!   no proof may be issued for it. A second, relative test at `tol` guards
//!   the rounding in `s`, `P`, `Q` (a few ulps of the row's magnitude): at a
//!   right-hand side near `1e12`, an absolute gap of `1e-3` is float noise.
//!
//! The verdict then goes through presolve's witness gate like every other
//! certified one, which withdraws it if one of its sample points (the start,
//! the box's midpoint and its two corners) satisfies every constraint at the
//! solver's acceptance.
//!
//! Bound propagation's crossing margin stays at `tol`. Variable bounds are
//! hard for the interior point (relaxed only by `bound_relax_factor`), so a
//! crossing above `tol` is not one the solver can accept: measured on
//! `x0 >= 1 + 1e-7` with `x0 <= 1`, and on `x0 + x1 >= 2 + 1e-7` with both
//! `<= 1`, the solve without presolve fails (`Restoration_Failed`) rather than
//! accepting a point. Two soft rows are what the solver can split a gap
//! across, which is why this pass needs the wider margin and that one does
//! not.
//!
//! # What this pass does not do
//!
//! A *consistent* parallel pair (`x0 + x1 = 1` twice) is left in place. It
//! could be merged, which would also remove the rank deficiency, but a merged
//! row needs its multiplier split back between the two originals in the
//! postsolve, and the row-drop path presolve has today reports a dropped row
//! with a zero multiplier, which is only correct when the kept row carries the
//! binding bound. This pass changes no row, no bound and no trajectory: on a
//! model it does not prove infeasible, presolve's output is bit-for-bit what
//! it was.
//!
//! Nor does it test whether the right-hand side of the linear equality block
//! lies in its column space (a rank-revealing factorization of `[A | b]`),
//! which would catch every inconsistent linear equality system and not only
//! duplicated rows. That needs a factorization and a rank tolerance, and a
//! proof built on a numerical rank is a different kind of claim from the two
//! this crate certifies.

use std::collections::HashMap;

use crate::bound_tighten::{INF_BOUND, LinearRow};
use pounce_common::tolerance::is_negligible;
use pounce_common::types::{Index, Number};

/// Largest `|r_k| / max_k |a_j[k]|` at which a pair is examined. Not a
/// soundness parameter (see the module docs); it keeps the pass to pairs that
/// are parallel in the sense a reader means, where the residual is rounding
/// or nearly so.
pub const PARALLEL_TOL: Number = 1e-9;

/// Cap on the pairs compared across all sparsity groups. A model with many
/// rows on one pattern (a family of sums over the same variables) would
/// otherwise cost `O(k²)`. Reaching the cap stops the search, which can only
/// withhold a proof.
const MAX_PAIRS: usize = 2_000_000;

/// A contradictory pair, by inner row index (`first < second`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParallelContradiction {
    pub first: usize,
    pub second: usize,
}

/// One row, canonicalized: entries sorted by column, duplicate columns summed,
/// exact zeros dropped.
struct Canon {
    row: usize,
    cols: Vec<Index>,
    vals: Vec<Number>,
    lo: Number,
    hi: Number,
    norm: Number,
}

fn canonicalize(row: usize, lr: &LinearRow) -> Option<Canon> {
    let lo_open = lr.lo <= -INF_BOUND;
    let hi_open = lr.hi >= INF_BOUND;
    if lo_open && hi_open {
        return None;
    }
    let mut e: Vec<(Index, Number)> = lr.entries.clone();
    e.sort_by_key(|&(j, _)| j);
    let mut cols: Vec<Index> = Vec::with_capacity(e.len());
    let mut vals: Vec<Number> = Vec::with_capacity(e.len());
    for (j, a) in e {
        if !a.is_finite() {
            return None;
        }
        if let (Some(&last), Some(v)) = (cols.last(), vals.last_mut())
            && last == j
        {
            *v += a;
        } else {
            cols.push(j);
            vals.push(a);
        }
    }
    let keep: Vec<usize> = (0..cols.len()).filter(|&k| vals[k] != 0.0).collect();
    if keep.is_empty() {
        return None;
    }
    let cols: Vec<Index> = keep.iter().map(|&k| cols[k]).collect();
    let vals: Vec<Number> = keep.iter().map(|&k| vals[k]).collect();
    let norm = vals.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    if !norm.is_finite() {
        return None;
    }
    Some(Canon {
        row,
        cols,
        vals,
        lo: if lo_open { Number::NEG_INFINITY } else { lr.lo },
        hi: if hi_open { Number::INFINITY } else { lr.hi },
        norm,
    })
}

/// `|x_k|`'s bound over the box, or `∞` when either side is absent.
fn abs_bound(x_l: Number, x_u: Number) -> Number {
    if x_l <= -INF_BOUND || x_u >= INF_BOUND || !x_l.is_finite() || !x_u.is_finite() {
        Number::INFINITY
    } else {
        x_l.abs().max(x_u.abs())
    }
}

/// Whether `a * b == c * d` exactly, in real arithmetic. Each product is
/// split into its rounded value and its exact rounding error (TwoProduct by
/// fma); that pair is canonical, so two exact products agree iff both halves
/// do. A product that overflows or lands in the subnormal range, where the
/// error term is no longer exact, answers `false`, which only withholds the
/// exact path.
fn same_product(a: Number, b: Number, c: Number, d: Number) -> bool {
    let (p, q) = (a * b, c * d);
    let normal = |v: Number| {
        v.is_finite() && (v == 0.0 || v.abs() >= Number::MIN_POSITIVE * 4.0 / Number::EPSILON)
    };
    if !normal(p) || !normal(q) {
        return false;
    }
    p == q && a.mul_add(b, -p) == c.mul_add(d, -q)
}

/// Whether rows `i` and `j` (same pattern) contradict each other over the box.
fn pair_contradicts(
    i: &Canon,
    j: &Canon,
    x_l: &[Number],
    x_u: &[Number],
    tol: Number,
    viol_tol: Number,
) -> bool {
    // Pivot at row i's largest coefficient: the ratio is then as well
    // conditioned as the pair allows.
    let Some(p) = (0..i.vals.len()).max_by(|&a, &b| i.vals[a].abs().total_cmp(&i.vals[b].abs()))
    else {
        return false;
    };
    let s = j.vals[p] / i.vals[p];
    if !s.is_finite() || s == 0.0 {
        return false;
    }
    // Exactly proportional rows need no box. Tested on cross products, not on
    // `s`: `1 / 1e-15` is not representable, so `(1e-15, 1e-15)` and `(1, 1)`
    // leave a nonzero fma residual against any float ratio although they are
    // exactly parallel.
    let exact = (0..i.vals.len()).all(|k| same_product(j.vals[k], i.vals[p], i.vals[k], j.vals[p]));
    // Otherwise: residual of row j against s·row i, rounded once (fma), so
    // the true residual is within half an ulp of each computed entry.
    let mut r_bound = 0.0_f64;
    for k in 0..i.vals.len() {
        if exact {
            break;
        }
        let r = i.vals[k].mul_add(-s, j.vals[k]);
        if r.abs() > PARALLEL_TOL * j.norm {
            return false;
        }
        if r != 0.0 {
            let xb = abs_bound(x_l[i.cols[k] as usize], x_u[i.cols[k] as usize]);
            if !xb.is_finite() {
                return false;
            }
            r_bound += r.abs() * (1.0 + Number::EPSILON) * xb;
        }
    }
    // s·[lo_i, hi_i], reordered when s < 0. `∞ · s` keeps its meaning.
    let (p_lo, q_hi) = if s > 0.0 {
        (s * i.lo, s * i.hi)
    } else {
        (s * i.hi, s * i.lo)
    };
    let gap_above = j.lo - q_hi; // row j sits above s·row i
    let gap_below = p_lo - j.hi; // row j sits below s·row i
    let gap = gap_above.max(gap_below);
    if gap.is_nan() || gap <= 0.0 {
        return false;
    }
    // What the solver accepts: each row violated by up to `viol_tol` in its
    // own units, row i's share carried into row j's units by `|s|`.
    let accept = viol_tol * (1.0 + s.abs());
    let gap = gap - r_bound - accept;
    if !gap.is_finite() || gap <= 0.0 {
        return false;
    }
    // Measure the gap in units of row j's largest coefficient, against the
    // finite bounds that produced it.
    let finite = |v: Number| if v.is_finite() { v.abs() } else { 0.0 };
    let scale = finite(j.lo)
        .max(finite(j.hi))
        .max(finite(p_lo))
        .max(finite(q_hi))
        / j.norm;
    !is_negligible(gap / j.norm, scale, tol)
}

/// Find a pair of linear rows that no point satisfies together, if any.
///
/// `rows` pairs each candidate row with its inner row index. `x_l`/`x_u` are
/// the *declared* box (only consulted for pairs that are not exactly
/// parallel). `viol_tol` is the largest per-row violation the solver accepts
/// on any exit (`max(constr_viol_tol, acceptable_constr_viol_tol)`): a gap
/// it could close by violating each row that much is not certified. `tol` is the
/// relative rounding guard (see the module docs).
pub fn find_parallel_contradiction(
    rows: &[(usize, &LinearRow)],
    x_l: &[Number],
    x_u: &[Number],
    tol: Number,
    viol_tol: Number,
) -> Option<ParallelContradiction> {
    let mut groups: HashMap<Vec<Index>, Vec<Canon>> = HashMap::new();
    for &(row, lr) in rows {
        if let Some(c) = canonicalize(row, lr) {
            groups.entry(c.cols.clone()).or_default().push(c);
        }
    }
    // Deterministic order: the lowest-indexed contradictory pair wins,
    // whatever the hash map's iteration order.
    let mut keyed: Vec<&Vec<Canon>> = groups.values().filter(|g| g.len() > 1).collect();
    keyed.sort_by_key(|g| g[0].row);
    let mut best: Option<ParallelContradiction> = None;
    let mut pairs = 0usize;
    'groups: for group in keyed {
        for b in 1..group.len() {
            for a in 0..b {
                pairs += 1;
                if pairs > MAX_PAIRS {
                    break 'groups;
                }
                let (ri, rj) = (&group[a], &group[b]);
                if pair_contradicts(ri, rj, x_l, x_u, tol, viol_tol) {
                    let found = ParallelContradiction {
                        first: ri.row.min(rj.row),
                        second: ri.row.max(rj.row),
                    };
                    // Every pair of the group is examined, not just up to the
                    // first hit: scanning in `(b, a)` order finds the pair
                    // with the lowest `second` first, which is not the
                    // lowest pair (review of gh#1278).
                    if best.is_none_or(|b| (found.first, found.second) < (b.first, b.second)) {
                        best = Some(found);
                    }
                }
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(entries: &[(Index, Number)], lo: Number, hi: Number) -> LinearRow {
        LinearRow {
            entries: entries.to_vec(),
            lo,
            hi,
        }
    }

    const FREE_L: [Number; 2] = [-1e19, -1e19];
    const FREE_U: [Number; 2] = [1e19, 1e19];

    fn find(rows: &[LinearRow], x_l: &[Number], x_u: &[Number]) -> Option<ParallelContradiction> {
        let indexed: Vec<(usize, &LinearRow)> = rows.iter().enumerate().collect();
        find_parallel_contradiction(&indexed, x_l, x_u, 1e-8, VIOL)
    }

    /// The registered defaults' `max(constr_viol_tol, acceptable_constr_viol_tol)`.
    const VIOL: Number = 1e-2;

    /// gh#1277's pair, on the box and on free variables: exact parallelism
    /// needs no box.
    #[test]
    fn inconsistent_parallel_equalities_are_proved() {
        let rows = [
            row(&[(0, 1.0), (1, 1.0)], 1.0, 1.0),
            row(&[(0, 1.0), (1, 1.0)], 2.0, 2.0),
        ];
        let hit = Some(ParallelContradiction {
            first: 0,
            second: 1,
        });
        assert_eq!(find(&rows, &[-10.0, -10.0], &[10.0, 10.0]), hit);
        assert_eq!(find(&rows, &FREE_L, &FREE_U), hit);
    }

    /// The consistent branch: the same pair with equal right-hand sides, and
    /// a parallel pair whose ranges overlap, prove nothing.
    #[test]
    fn consistent_parallel_rows_are_not_proved() {
        let dup = [
            row(&[(0, 1.0), (1, 1.0)], 1.0, 1.0),
            row(&[(0, 1.0), (1, 1.0)], 1.0, 1.0),
        ];
        assert_eq!(find(&dup, &FREE_L, &FREE_U), None);
        let overlap = [
            row(&[(0, 1.0), (1, 1.0)], 1.0, 3.0),
            row(&[(0, 2.0), (1, 2.0)], 5.0, 1e19),
        ];
        assert_eq!(find(&overlap, &FREE_L, &FREE_U), None);
    }

    /// The non-parallel branch: same pattern, different direction. These two
    /// meet at one point, so nothing may be proved.
    #[test]
    fn non_parallel_rows_are_not_examined() {
        let rows = [
            row(&[(0, 1.0), (1, 1.0)], 1.0, 1.0),
            row(&[(0, 1.0), (1, -1.0)], 2.0, 2.0),
        ];
        assert_eq!(find(&rows, &FREE_L, &FREE_U), None);
    }

    /// `s·x0 + s·x1 = 2s` against `x0 + x1 = 1`, for `s` across thirty orders,
    /// either sign and either order. Any point of `x0 + x1 = 1` violates the
    /// scaled row by exactly `|s|`, so the solver accepts the pair whenever
    /// `|s| <= v (1 + |s|)`, i.e. `|s| <= v / (1 - v)`: a proof is issued
    /// exactly above that, and the verdict depends on `s` only through it.
    #[test]
    fn verdict_follows_what_the_solver_accepts_at_every_row_scale() {
        let threshold = VIOL / (1.0 - VIOL);
        for k in -15..=15 {
            for sign in [1.0, -1.0] {
                let s = sign * 10.0_f64.powi(k);
                let proved = s.abs() > threshold;
                let rows = [
                    row(&[(0, 1.0), (1, 1.0)], 1.0, 1.0),
                    row(&[(0, s), (1, s)], 2.0 * s, 2.0 * s),
                ];
                assert_eq!(find(&rows, &FREE_L, &FREE_U).is_some(), proved, "s = {s:e}");
                let rows = [rows[1].clone(), rows[0].clone()];
                assert_eq!(
                    find(&rows, &FREE_L, &FREE_U).is_some(),
                    proved,
                    "s = {s:e}, swapped"
                );
                // The consistent copy is never proved.
                let rows = [
                    row(&[(0, 1.0), (1, 1.0)], 1.0, 1.0),
                    row(&[(0, s), (1, s)], s, s),
                ];
                assert_eq!(find(&rows, &FREE_L, &FREE_U), None, "s = {s:e}, consistent");
            }
        }
    }

    /// #380, measured: with the second row at `1 + 1e-6` or `1 + 1e-7`, the
    /// solve without presolve ends `Solved_To_Acceptable_Level`, so neither
    /// gap may be certified, nor any the acceptable exit could close
    /// (`2e-2` across two rows at the default). A gap beyond that is.
    #[test]
    fn a_gap_the_solver_accepts_is_not_proved() {
        let pair = |gap: Number| {
            [
                row(&[(0, 1.0), (1, 1.0)], 1.0, 1.0),
                row(&[(0, 1.0), (1, 1.0)], 1.0 + gap, 1.0 + gap),
            ]
        };
        for gap in [1e-10, 1e-7, 1e-6, 1e-3, 1e-2, 1.9e-2] {
            assert_eq!(find(&pair(gap), &FREE_L, &FREE_U), None, "gap {gap:e}");
        }
        for gap in [2.1e-2, 0.1, 1.0] {
            assert!(find(&pair(gap), &FREE_L, &FREE_U).is_some(), "gap {gap:e}");
        }
        // A looser tolerance widens what is accepted.
        let rows = pair(0.1);
        let indexed: Vec<(usize, &LinearRow)> = rows.iter().enumerate().collect();
        assert_eq!(
            find_parallel_contradiction(&indexed, &FREE_L, &FREE_U, 1e-8, 1e-1),
            None
        );
    }

    /// The relative guard: at right-hand sides near `1e12`, a gap of `1`
    /// clears the absolute margin but sits twelve digits down, below `tol`
    /// relative to the data, so it is not a contradiction.
    #[test]
    fn a_gap_at_the_rounding_level_of_the_bounds_is_not_proved() {
        let rows = [
            row(&[(0, 1.0), (1, 1.0)], 1e12, 1e12),
            row(&[(0, 1.0), (1, 1.0)], 1e12 + 1.0, 1e12 + 1.0),
        ];
        assert_eq!(find(&rows, &FREE_L, &FREE_U), None);
        let rows = [
            row(&[(0, 1.0), (1, 1.0)], 1e12, 1e12),
            row(&[(0, 1.0), (1, 1.0)], 1e12 + 1e5, 1e12 + 1e5),
        ];
        assert!(find(&rows, &FREE_L, &FREE_U).is_some());
    }

    /// Nearly parallel rows meet somewhere: on free variables nothing is
    /// proved, and on a box that excludes the meeting point the residual's
    /// bound decides.
    #[test]
    fn near_parallel_rows_use_the_box() {
        let rows = [
            row(&[(0, 1.0), (1, 1.0)], 1.0, 1.0),
            row(&[(0, 1.0), (1, 1.0 + 1e-12)], 2.0, 2.0),
        ];
        // They meet at x1 = 1e12.
        assert_eq!(find(&rows, &FREE_L, &FREE_U), None);
        // Inside |x| <= 10 they do not.
        assert!(find(&rows, &[-10.0, -10.0], &[10.0, 10.0]).is_some());
        // A box wide enough to hold the meeting point proves nothing.
        assert_eq!(find(&rows, &[-1e13, -1e13], &[1e13, 1e13]), None);
    }

    /// One-sided rows: `x0 + x1 >= 3` and `x0 + x1 <= 1` contradict, and the
    /// negated copy `-x0 - x1 >= -1` is the same row.
    #[test]
    fn inequality_pairs_and_negative_scale() {
        let rows = [
            row(&[(0, 1.0), (1, 1.0)], 3.0, 1e19),
            row(&[(0, -1.0), (1, -1.0)], -1.0, 1e19),
        ];
        assert!(find(&rows, &FREE_L, &FREE_U).is_some());
        let ok = [
            row(&[(0, 1.0), (1, 1.0)], 3.0, 1e19),
            row(&[(0, -1.0), (1, -1.0)], -5.0, 1e19),
        ];
        assert_eq!(find(&ok, &FREE_L, &FREE_U), None);
    }

    /// Duplicate Jacobian entries are summed before the pattern is compared.
    #[test]
    fn duplicate_entries_are_summed() {
        let rows = [
            row(&[(1, 0.5), (0, 1.0), (1, 0.5)], 1.0, 1.0),
            row(&[(0, 1.0), (1, 1.0)], 2.0, 2.0),
        ];
        assert!(find(&rows, &FREE_L, &FREE_U).is_some());
    }

    /// Within one group too: rows `0 ∈ [0, 1]`, `1 = 0`, `2 = 1`, `3 = 5`
    /// on one pattern contradict as `(1, 2)`, `(0, 3)`, `(1, 3)` and `(2, 3)`;
    /// the first found in scan order is `(1, 2)`, the lowest is `(0, 3)`.
    #[test]
    fn reports_the_lowest_pair_within_a_group() {
        let rows = [
            row(&[(0, 1.0)], 0.0, 1.0),
            row(&[(0, 1.0)], 0.0, 0.0),
            row(&[(0, 1.0)], 1.0, 1.0),
            row(&[(0, 1.0)], 5.0, 5.0),
        ];
        assert_eq!(
            find(&rows, &FREE_L, &FREE_U),
            Some(ParallelContradiction {
                first: 0,
                second: 3
            })
        );
    }

    /// The lowest pair is reported, whatever the group order.
    #[test]
    fn reports_the_lowest_pair() {
        let rows = [
            row(&[(0, 1.0)], 0.0, 1.0),
            row(&[(1, 1.0)], 5.0, 5.0),
            row(&[(0, 2.0)], 1.0, 2.0),
            row(&[(1, 1.0)], 6.0, 6.0),
        ];
        assert_eq!(
            find(&rows, &FREE_L, &FREE_U),
            Some(ParallelContradiction {
                first: 1,
                second: 3
            })
        );
    }
}
