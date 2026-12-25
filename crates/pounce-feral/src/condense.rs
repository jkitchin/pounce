//! Automatic condensation of a sparse symmetric indefinite matrix.
//!
//! Low-degree variables are eliminated by 1x1 and 2x2 pivots before the
//! matrix reaches the backend, which then factors a smaller system. The
//! pivots are *found*, not declared: nothing here knows about slacks, line
//! flows or any other model structure.
//!
//! [`Condenser::analyze`] picks the sequence with the current values, and
//! records it as a flat program of slot indices. [`Condenser::refactor`]
//! replays that program on new values with the same pattern and re-checks
//! every pivot, so a sequence that has gone bad is reported, never used.
//! Inertia is preserved exactly (Sylvester): the eliminated blocks' signs
//! plus those of the reduced matrix.
//!
//! # Re-analysis
//!
//! A pivot that fails its replay test costs a new analysis. Three ways to
//! avoid that were tried and dropped:
//!
//! - Holding a failed pivot back and eliminating it with its parent, as a
//!   block. Analyses went from 26 to 25 on a lap-time collocation model, 9 to
//!   6 on `6470_rte` and 5 to 4 on `10192_epigrids`; wall time moved by 6% on
//!   the second and not measurably elsewhere.
//! - Keeping failed pivots in the reduced matrix. That changes its pattern,
//!   so each change costs a symbolic analysis there instead.
//! - Accepting far smaller pivots (1e-12). Almost no analyses are left, but
//!   `ssebnln` then ends in `RestorationFailed` and `deb7` takes 835
//!   iterations instead of 114.

use feral::CscMatrix;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

const NONE: u32 = u32::MAX;

/// Tuning of [`Condenser`].
#[derive(Debug, Clone, Copy)]
pub struct CondenseParams {
    /// Largest number of neighbours a pivot may have when eliminated.
    pub max_degree: usize,
    /// Relative pivot threshold applied when a pivot is chosen.
    pub choose_tol: f64,
    /// Looser threshold applied when a recorded pivot is replayed.
    pub replay_tol: f64,
}

impl Default for CondenseParams {
    fn default() -> Self {
        Self {
            max_degree: 12,
            choose_tol: 1e-4,
            // Pounce's own FERAL pivot threshold. Refinement against the
            // original matrix recovers what a pivot this small loses; a
            // tighter test re-analyzes far more often for the same steps.
            replay_tol: 1e-8,
        }
    }
}

/// One eliminated pivot: nodes `p` and (for a 2x2) `q`, and the ranges of
/// its neighbours and of its update targets.
#[derive(Debug, Clone, Copy)]
struct Pivot {
    p: u32,
    q: u32,
    pq_slot: u32,
    nbr: u32,
    m: u32,
    tgt: u32,
}

/// A recorded elimination plus the numeric values of its latest replay.
#[derive(Debug)]
pub struct Condenser {
    n: usize,
    /// Value slot of each stored entry of the input matrix.
    entry_slot: Vec<u32>,
    n_slots: usize,
    pivots: Vec<Pivot>,
    /// Neighbour node, and the slots holding its entries against p and q.
    /// The last slot is a permanent zero, standing for a missing entry.
    nbr_node: Vec<u32>,
    nbr_p: Vec<u32>,
    nbr_q: Vec<u32>,
    /// Lower-triangle update targets of each pivot, column by column.
    targets: Vec<u32>,
    /// Kept nodes, in order, and the slot of each reduced entry.
    kept: Vec<u32>,
    reduced_slot: Vec<u32>,
    reduced: CscMatrix,
    vals: Vec<f64>,
    /// `D^-1` per pivot as (pp, pq, qq), and `B D^-1` per neighbour.
    dinv: Vec<[f64; 3]>,
    w: Vec<[f64; 2]>,
    negative: usize,
}

/// `v - u`, with a result that is only the rounding error of a full
/// cancellation read as the zero it stands for. A singular matrix (a repeated
/// constraint row) condenses to exact zeros in exact arithmetic; left as
/// noise, the backend's equilibration scales them up to ordinary pivots and
/// the singularity goes unreported.
#[inline]
fn cancel_sub(v: f64, u: f64) -> f64 {
    let d = v - u;
    if d.abs() <= 16.0 * f64::EPSILON * u.abs() {
        0.0
    } else {
        d
    }
}

/// `D^-1` of a 1x1 pivot that passes `|d| >= tol * max|b|`.
#[inline]
fn accept_1x1(d: f64, bmax: f64, tol: f64) -> Option<f64> {
    (d != 0.0 && d.is_finite() && d.abs() >= tol * bmax).then(|| 1.0 / d)
}

/// `D^-1` of a 2x2 pivot that passes the Duff-Reid growth test: no entry of
/// `|D^-1| [bp; bq]` above `1/tol`, and a determinant that is not the
/// result of cancellation.
#[inline]
fn accept_2x2(a: f64, b: f64, c: f64, bp: f64, bq: f64, tol: f64) -> Option<[f64; 3]> {
    let (ac, bb) = (a * c, b * b);
    let det = ac - bb;
    if !det.is_finite() || det.abs() <= 1e-8 * (ac.abs() + bb) || det == 0.0 {
        return None;
    }
    let inv = [c / det, -b / det, a / det];
    let g1 = inv[0].abs() * bp + inv[1].abs() * bq;
    let g2 = inv[1].abs() * bp + inv[2].abs() * bq;
    (g1.max(g2) * tol <= 1.0).then_some(inv)
}

/// Negative eigenvalues of `[a b; b c]`, given its determinant's sign.
#[inline]
fn negatives_2x2(a: f64, b: f64, c: f64) -> usize {
    if a * c - b * b < 0.0 {
        1
    } else if a + c < 0.0 {
        2
    } else {
        0
    }
}

/// Slot of edge `(a, b)`, if there is one.
#[inline]
fn find(adj: &[Vec<(u32, u32)>], a: u32, b: u32) -> Option<u32> {
    let (s, t) = if adj[a as usize].len() <= adj[b as usize].len() {
        (a, b)
    } else {
        (b, a)
    };
    adj[s as usize]
        .iter()
        .find(|&&(v, _)| v == t)
        .map(|&(_, slot)| slot)
}

impl Condenser {
    /// Choose and perform the elimination on `a` (lower triangle).
    /// `None` when the matrix cannot be represented (more than `u32` slots).
    pub fn analyze(a: &CscMatrix, params: &CondenseParams) -> Option<Self> {
        let n = a.n;
        let nnz = a.values.len();
        if n + nnz >= (NONE / 2) as usize {
            return None;
        }
        // Slots 0..n are the diagonal; off-diagonal slots follow.
        let mut vals = vec![0.0; n];
        let mut adj: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n];
        let mut entry_slot = vec![0u32; nnz];
        for j in 0..n {
            for k in a.col_ptr[j]..a.col_ptr[j + 1] {
                let i = a.row_idx[k];
                if i == j {
                    entry_slot[k] = j as u32;
                    vals[j] += a.values[k];
                } else {
                    let slot = vals.len() as u32;
                    entry_slot[k] = slot;
                    vals.push(a.values[k]);
                    adj[i].push((j as u32, slot));
                    adj[j].push((i as u32, slot));
                }
            }
        }
        let tol = params.choose_tol;
        let maxd = params.max_degree;
        let mut dead = vec![false; n];
        // A 2x2 takes two, so stopping at three leaves the backend a matrix.
        let mut live = n;
        let mut heap: BinaryHeap<Reverse<(u32, u32)>> = (0..n)
            .filter(|&i| adj[i].len() <= maxd)
            .map(|i| Reverse((adj[i].len() as u32, i as u32)))
            .collect();
        let mut pivots: Vec<Pivot> = Vec::new();
        let (mut nbr_node, mut nbr_p, mut nbr_q) = (Vec::new(), Vec::new(), Vec::new());
        let mut targets: Vec<u32> = Vec::new();
        let (mut dinv, mut w): (Vec<[f64; 3]>, Vec<[f64; 2]>) = (Vec::new(), Vec::new());
        let mut negative = 0;
        let mut union: Vec<(u32, u32, u32)> = Vec::new();
        let bmax_of = |adj: &[Vec<(u32, u32)>], vals: &[f64], i: u32, skip: u32| {
            adj[i as usize]
                .iter()
                .filter(|&&(v, _)| v != skip)
                .fold(0.0f64, |m, &(_, s)| m.max(vals[s as usize].abs()))
        };
        while live > 2 {
            let Some(Reverse((deg, p))) = heap.pop() else {
                break;
            };
            let pu = p as usize;
            if dead[pu] || adj[pu].len() != deg as usize {
                continue;
            }
            // Best pivot at p: the 1x1, or the 2x2 with fewest neighbours.
            let one = accept_1x1(vals[pu], bmax_of(&adj, &vals, p, NONE), tol);
            // (neighbours, partner, slot, inverse)
            let mut two: Option<(usize, u32, u32, [f64; 3])> = None;
            if one.is_none() {
                for &(q, slot) in &adj[pu] {
                    let extra = adj[q as usize].len();
                    if extra > maxd + 1 {
                        continue;
                    }
                    let common = adj[pu]
                        .iter()
                        .filter(|&&(v, _)| v != q && find(&adj, v, q).is_some())
                        .count();
                    let m = adj[pu].len() - 1 + extra - 1 - common;
                    if m > maxd || two.as_ref().is_some_and(|t| t.0 <= m) {
                        continue;
                    }
                    if let Some(inv) = accept_2x2(
                        vals[pu],
                        vals[slot as usize],
                        vals[q as usize],
                        bmax_of(&adj, &vals, p, q),
                        bmax_of(&adj, &vals, q, p),
                        tol,
                    ) {
                        two = Some((m, q, slot, inv));
                    }
                }
            }
            union.clear();
            let (q, pq_slot, inv) = match (one, two) {
                (Some(d), _) => {
                    union.extend(adj[pu].iter().map(|&(v, s)| (v, s, NONE)));
                    negative += usize::from(vals[pu] < 0.0);
                    (NONE, NONE, [d, 0.0, 0.0])
                }
                (None, Some((_, q, slot, inv))) => {
                    union.extend(
                        adj[pu]
                            .iter()
                            .filter(|&&(v, _)| v != q)
                            .map(|&(v, s)| (v, s, NONE)),
                    );
                    for &(v, s) in adj[q as usize].iter().filter(|&&(v, _)| v != p) {
                        match union.iter_mut().find(|u| u.0 == v) {
                            Some(u) => u.2 = s,
                            None => union.push((v, NONE, s)),
                        }
                    }
                    negative += negatives_2x2(vals[pu], vals[slot as usize], vals[q as usize]);
                    (q, slot, inv)
                }
                (None, None) => continue,
            };
            // Detach the pivot.
            for &(v, _, _) in &union {
                adj[v as usize].retain(|&(u, _)| u != p && u != q);
            }
            dead[pu] = true;
            live -= 1;
            adj[pu] = Vec::new();
            if q != NONE {
                live -= 1;
                dead[q as usize] = true;
                adj[q as usize] = Vec::new();
            }
            let m = union.len();
            pivots.push(Pivot {
                p,
                q,
                pq_slot,
                nbr: nbr_node.len() as u32,
                m: m as u32,
                tgt: targets.len() as u32,
            });
            dinv.push(inv);
            let val = |vals: &[f64], s: u32| if s == NONE { 0.0 } else { vals[s as usize] };
            let first = w.len();
            for &(v, sp, sq) in &union {
                nbr_node.push(v);
                nbr_p.push(sp);
                nbr_q.push(sq);
                let (bp, bq) = (val(&vals, sp), val(&vals, sq));
                w.push([inv[0] * bp + inv[1] * bq, inv[1] * bp + inv[2] * bq]);
            }
            for c in 0..m {
                let (vc, sp, sq) = union[c];
                let (bp, bq) = (val(&vals, sp), val(&vals, sq));
                for r in c..m {
                    let slot = if r == c {
                        vc
                    } else {
                        let vr = union[r].0;
                        find(&adj, vc, vr).unwrap_or_else(|| {
                            let s = vals.len() as u32;
                            vals.push(0.0);
                            adj[vc as usize].push((vr, s));
                            adj[vr as usize].push((vc, s));
                            s
                        })
                    };
                    targets.push(slot);
                    let wr = w[first + r];
                    let u = wr[0] * bp + wr[1] * bq;
                    vals[slot as usize] = cancel_sub(vals[slot as usize], u);
                }
            }
            for &(v, _, _) in &union {
                let d = adj[v as usize].len();
                if d <= maxd {
                    heap.push(Reverse((d as u32, v)));
                }
            }
        }
        if vals.len() >= (NONE / 2) as usize || targets.len() >= NONE as usize {
            return None;
        }
        // The permanent zero slot, and the reduced matrix.
        let zero = vals.len() as u32;
        vals.push(0.0);
        for s in nbr_p.iter_mut().chain(nbr_q.iter_mut()) {
            if *s == NONE {
                *s = zero;
            }
        }
        let kept: Vec<u32> = (0..n as u32).filter(|&i| !dead[i as usize]).collect();
        let mut new_id = vec![NONE; n];
        for (k, &i) in kept.iter().enumerate() {
            new_id[i as usize] = k as u32;
        }
        let mut col_ptr = vec![0usize];
        let (mut row_idx, mut reduced_slot) = (Vec::new(), Vec::new());
        let mut col: Vec<(u32, u32)> = Vec::new();
        for (k, &i) in kept.iter().enumerate() {
            col.clear();
            col.push((k as u32, i));
            col.extend(
                adj[i as usize]
                    .iter()
                    .map(|&(v, s)| (new_id[v as usize], s))
                    .filter(|&(r, _)| r > k as u32),
            );
            col.sort_unstable();
            for &(r, s) in &col {
                row_idx.push(r as usize);
                reduced_slot.push(s);
            }
            col_ptr.push(row_idx.len());
        }
        let values = reduced_slot.iter().map(|&s| vals[s as usize]).collect();
        Some(Self {
            n,
            entry_slot,
            n_slots: vals.len(),
            pivots,
            nbr_node,
            nbr_p,
            nbr_q,
            targets,
            reduced: CscMatrix {
                n: kept.len(),
                col_ptr,
                row_idx,
                values,
            },
            kept,
            reduced_slot,
            vals,
            dinv,
            w,
            negative,
        })
    }

    /// Replay the elimination on new values of the same pattern. `false`
    /// when a pivot no longer passes: the factor is then unusable and the
    /// caller must [`Self::analyze`] again.
    pub fn refactor(&mut self, a: &CscMatrix, params: &CondenseParams) -> bool {
        debug_assert_eq!(a.values.len(), self.entry_slot.len());
        let tol = params.replay_tol;
        self.vals.clear();
        self.vals.resize(self.n_slots, 0.0);
        let vals = &mut self.vals[..];
        for (&s, &v) in self.entry_slot.iter().zip(&a.values) {
            vals[s as usize] += v;
        }
        self.negative = 0;
        for (k, pv) in self.pivots.iter().enumerate() {
            let (lo, m) = (pv.nbr as usize, pv.m as usize);
            let sp = &self.nbr_p[lo..lo + m];
            let w = &mut self.w[lo..lo + m];
            let mut t = pv.tgt as usize;
            if pv.q == NONE {
                let d = vals[pv.p as usize];
                let bmax = sp
                    .iter()
                    .fold(0.0f64, |x, &s| x.max(vals[s as usize].abs()));
                let Some(inv) = accept_1x1(d, bmax, tol) else {
                    return false;
                };
                self.dinv[k] = [inv, 0.0, 0.0];
                self.negative += usize::from(d < 0.0);
                for (wi, &s) in w.iter_mut().zip(sp) {
                    *wi = [inv * vals[s as usize], 0.0];
                }
                for c in 0..m {
                    let b = vals[sp[c] as usize];
                    for wr in &w[c..] {
                        let v = &mut vals[self.targets[t] as usize];
                        *v = cancel_sub(*v, wr[0] * b);
                        t += 1;
                    }
                }
            } else {
                let sq = &self.nbr_q[lo..lo + m];
                let (a0, b0, c0) = (
                    vals[pv.p as usize],
                    vals[pv.pq_slot as usize],
                    vals[pv.q as usize],
                );
                let (mut bp, mut bq) = (0.0f64, 0.0f64);
                for i in 0..m {
                    bp = bp.max(vals[sp[i] as usize].abs());
                    bq = bq.max(vals[sq[i] as usize].abs());
                }
                let Some(inv) = accept_2x2(a0, b0, c0, bp, bq, tol) else {
                    return false;
                };
                self.dinv[k] = inv;
                self.negative += negatives_2x2(a0, b0, c0);
                for i in 0..m {
                    let (x, y) = (vals[sp[i] as usize], vals[sq[i] as usize]);
                    w[i] = [inv[0] * x + inv[1] * y, inv[1] * x + inv[2] * y];
                }
                for c in 0..m {
                    let (x, y) = (vals[sp[c] as usize], vals[sq[c] as usize]);
                    for wr in &w[c..] {
                        let v = &mut vals[self.targets[t] as usize];
                        *v = cancel_sub(*v, wr[0] * x + wr[1] * y);
                        t += 1;
                    }
                }
            }
        }
        for (v, &s) in self.reduced.values.iter_mut().zip(&self.reduced_slot) {
            *v = vals[s as usize];
        }
        true
    }

    /// The matrix left for the backend (lower triangle).
    pub fn reduced(&self) -> &CscMatrix {
        &self.reduced
    }

    /// Order of the original matrix.
    pub fn dim(&self) -> usize {
        self.n
    }

    /// Negative eigenvalues contributed by the eliminated pivots.
    pub fn negative(&self) -> usize {
        self.negative
    }

    /// Condense a right-hand side in place and return its kept part.
    pub fn forward(&self, b: &mut [f64], kept: &mut Vec<f64>) {
        for pv in &self.pivots {
            let r = pv.nbr as usize..(pv.nbr + pv.m) as usize;
            let bp = b[pv.p as usize];
            let bq = if pv.q == NONE { 0.0 } else { b[pv.q as usize] };
            for (&v, w) in self.nbr_node[r.clone()].iter().zip(&self.w[r]) {
                b[v as usize] -= w[0] * bp + w[1] * bq;
            }
        }
        kept.clear();
        kept.extend(self.kept.iter().map(|&i| b[i as usize]));
    }

    /// Expand the reduced solution over the condensed right-hand side `b`.
    pub fn backward(&self, kept: &[f64], b: &mut [f64]) {
        for (&i, &x) in self.kept.iter().zip(kept) {
            b[i as usize] = x;
        }
        for (pv, inv) in self.pivots.iter().zip(&self.dinv).rev() {
            let r = pv.nbr as usize..(pv.nbr + pv.m) as usize;
            let (mut sp, mut sq) = (0.0, 0.0);
            for (&v, w) in self.nbr_node[r.clone()].iter().zip(&self.w[r]) {
                let x = b[v as usize];
                sp += w[0] * x;
                sq += w[1] * x;
            }
            let bp = b[pv.p as usize];
            if pv.q == NONE {
                b[pv.p as usize] = inv[0] * bp - sp;
            } else {
                let bq = b[pv.q as usize];
                b[pv.p as usize] = inv[0] * bp + inv[1] * bq - sp;
                b[pv.q as usize] = inv[1] * bp + inv[2] * bq - sq;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use feral::Solver;

    /// Lower triangle of a saddle-point matrix with the shapes the pivots
    /// have to tell apart: a slack with a large diagonal (1x1), a free
    /// variable defined by an equality row (zero diagonals on both, so only
    /// the 2x2 works), and a dense-ish core.
    fn saddle(k: usize, shift: f64) -> CscMatrix {
        let (mut r, mut c, mut v) = (vec![], vec![], vec![]);
        let mut put = |i: usize, j: usize, x: f64| {
            r.push(i.max(j));
            c.push(i.min(j));
            v.push(x);
        };
        for i in 0..k {
            let (x, d, s, y1, y2) = (i, k + i, 2 * k + i, 3 * k + i, 4 * k + i);
            put(x, x, 2.0 + shift);
            put(d, d, 0.0);
            put(s, s, 50.0 + i as f64);
            put(y1, y1, 0.0);
            put(y2, y2, -1e-8);
            put(y1, d, -1.0);
            put(y1, x, 1.5 + shift);
            // Every other `d` appears in its defining row alone, which is
            // the case only a 2x2 can eliminate.
            if i % 2 == 0 {
                put(y2, d, 1.0);
            }
            put(y2, s, -1.0);
            if i > 0 {
                put(x, x - 1, 0.5);
                put(y1, x - 1, 0.7);
            }
        }
        CscMatrix::from_triplets(5 * k, &r, &c, &v).unwrap()
    }

    fn check(c: &Condenser, a: &CscMatrix) {
        let mut full = Solver::new();
        full.factor(a, None);
        let mut red = Solver::new();
        red.factor(c.reduced(), None);
        assert_eq!(
            c.negative() + red.num_negative_eigenvalues(),
            full.num_negative_eigenvalues()
        );
        let want: Vec<f64> = (0..a.n).map(|i| (i % 7) as f64 - 3.0).collect();
        let mut b = vec![0.0; a.n];
        a.symv(&want, &mut b);
        let mut kept = Vec::new();
        c.forward(&mut b, &mut kept);
        let x = red.solve(&kept).unwrap();
        c.backward(&x, &mut b);
        for (g, w) in b.iter().zip(&want) {
            assert!((g - w).abs() < 1e-8, "{g} vs {w}");
        }
    }

    #[test]
    fn analyze_and_replay_preserve_inertia_and_solution() {
        let p = CondenseParams::default();
        let a = saddle(40, 0.0);
        let mut c = Condenser::analyze(&a, &p).unwrap();
        assert!(c.reduced().n < a.n / 3, "kept {}", c.reduced().n);
        // Both pivot kinds must be reached, or this tests half the code.
        assert!(c.pivots.iter().any(|q| q.q == NONE));
        assert!(c.pivots.iter().any(|q| q.q != NONE));
        check(&c, &a);
        let a2 = saddle(40, 0.3);
        assert!(c.refactor(&a2, &p));
        check(&c, &a2);
    }

    #[test]
    fn replay_refuses_a_pivot_that_vanished() {
        let p = CondenseParams::default();
        let a = saddle(40, 0.0);
        let mut c = Condenser::analyze(&a, &p).unwrap();
        let mut bad = saddle(40, 0.0);
        bad.values.fill(0.0);
        assert!(!c.refactor(&bad, &p));
    }

    #[test]
    fn tiny_matrix_keeps_something_for_the_backend() {
        let a = CscMatrix::from_triplets(3, &[0, 1, 2], &[0, 1, 2], &[1.0, -2.0, 3.0]).unwrap();
        let c = Condenser::analyze(&a, &CondenseParams::default()).unwrap();
        assert!(c.reduced().n >= 1);
        check(&c, &a);
    }
}
