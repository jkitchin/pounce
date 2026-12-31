//! Chordal-graph analysis for sparse SDP decomposition (Phase H7 sparsity).
//!
//! The range-space chordal decomposition of a sparse PSD constraint
//! `smat(s) ⪰ 0` (with `s` supported on a pattern `E`) rewrites it as a sum
//! of clique-supported PSD blocks (Agler–Helton–McCullough–Rodman): for a
//! **chordal** `E` with maximal cliques `C₁…C_p`,
//!
//! ```text
//!   s ⪰ 0   ⟺   s = Σ_k Tᵀ_{C_k} S_k T_{C_k},   S_k ⪰ 0,
//! ```
//!
//! where `T_{C_k}` selects the rows/cols in clique `C_k`. This module does
//! the graph part: take the aggregate sparsity pattern, compute a **chordal
//! extension** by symbolic elimination (natural order + fill), and read off
//! the **maximal cliques** — the data the conic-program reformulation needs.
//!
//! The elimination is the textbook one (Vandenberghe & Andersen, *Chordal
//! Graphs and Semidefinite Optimization*, §4): eliminating vertex `v` makes
//! its still-present higher-ordered neighbors a clique (adding fill edges);
//! `clique(v) = {v} ∪ higher-neighbors(v)` in the filled graph, and the
//! maximal such sets are the maximal cliques of the chordal completion.
//!
//! The dual side is [`Chordal::complete`]: the split solve determines the dual
//! matrix only on the pattern, with every clique block `⪰ 0`, and on a chordal
//! pattern those entries extend to a full `Z ⪰ 0` (Grone, Johnson, Sá &
//! Wolkowicz, 1984).

use std::collections::BTreeSet;

use pounce_linalg::symmetric_eigen;

/// The chordal completion of a sparsity pattern: its maximal cliques (each a
/// sorted, ascending vertex list).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chordal {
    pub n: usize,
    /// Maximal cliques of the chordal completion, each sorted ascending.
    pub cliques: Vec<Vec<usize>>,
}

impl Chordal {
    /// Whether the completion is a single clique covering everything — i.e.
    /// the pattern is (effectively) dense, so decomposition buys nothing.
    pub fn is_single_block(&self) -> bool {
        self.cliques.len() == 1 && self.cliques[0].len() == self.n
    }

    /// Fill in the entries of the symmetric matrix `z` (row-major `n×n`) that
    /// lie in no clique so that the whole is positive semidefinite. Entries
    /// inside a clique are read, never written.
    ///
    /// Going down the elimination order, vertex `v` meets the already completed
    /// block of `U = {v+1, …}` in its higher neighbors `S`, a clique, and
    ///
    /// ```text
    ///   Z[v, U∖S] = Z[v,S] · Z[S,S]⁻¹ · Z[S, U∖S]
    /// ```
    ///
    /// leaves the Schur complement of `U` in `U ∪ {v}` equal to that of `S` in
    /// the clique `S ∪ {v}`, which is `≥ 0`. A dual on the boundary of the cone
    /// has a singular `Z[S,S]`, and one from an interior-point solve has clique
    /// blocks indefinite by its residual, so the recursion runs on `Z + δI`,
    /// `δ` just enough to make every clique block positive definite. The result
    /// has `λ_min(Z) ≥ −δ`: no further outside the cone than the clique blocks
    /// were.
    ///
    /// `z` is left as it is if it holds a non-finite value or an eigensolve
    /// fails.
    pub(crate) fn complete(&self, z: &mut [f64]) {
        let n = self.n;
        let scale = z.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        if scale == 0.0 || !z.iter().all(|v| v.is_finite()) {
            return;
        }
        let block = |z: &[f64], idx: &[usize]| -> Vec<f64> {
            idx.iter()
                .flat_map(|&i| idx.iter().map(move |&j| (i, j)))
                .map(|(i, j)| z[i * n + j])
                .collect()
        };
        // The higher neighbors of each vertex in the filled graph.
        let mut higher: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
        let mut lowest = 0.0_f64;
        for c in &self.cliques {
            for (a, &v) in c.iter().enumerate() {
                higher[v].extend(&c[a + 1..]);
            }
            let k = c.len();
            let (mut vals, mut vecs) = (vec![0.0; k], vec![0.0; k * k]);
            if !symmetric_eigen(&block(z, c), k, &mut vals, &mut vecs) {
                return;
            }
            lowest = lowest.min(vals[0]);
        }
        let floor = 16.0 * n as f64 * f64::EPSILON * scale;
        let shift = floor - lowest;

        let mut out = z.to_vec();
        for v in (0..n).rev() {
            let s: Vec<usize> = higher[v].iter().copied().collect();
            if s.is_empty() {
                continue;
            }
            let k = s.len();
            // g = Q (Λ + δ)⁻¹ Qᵀ Z[S,v] for Z[S,S] = QΛQᵀ, factor by factor: the
            // inverse as a matrix would spread the rounding of its large
            // entries out of the nearly singular directions.
            let (mut vals, mut q) = (vec![0.0; k], vec![0.0; k * k]);
            if !symmetric_eigen(&block(&out, &s), k, &mut vals, &mut q) {
                return;
            }
            let mut g = vec![0.0; k];
            for (l, q) in vals.iter().zip(q.chunks_exact(k)) {
                let along: f64 = q.iter().zip(&s).map(|(q, &t)| q * out[t * n + v]).sum();
                let c = along / (l + shift).max(floor);
                g.iter_mut().zip(q).for_each(|(g, q)| *g += c * q);
            }
            for u in (v + 1..n).filter(|u| !higher[v].contains(u)) {
                let e: f64 = g.iter().zip(&s).map(|(g, &t)| g * out[t * n + u]).sum();
                out[v * n + u] = e;
                out[u * n + v] = e;
            }
        }
        z.copy_from_slice(&out);
    }
}

/// Compute the chordal completion (maximal cliques) of the undirected graph
/// on `0..n` with the given `edges` (off-diagonal pattern entries). The
/// natural elimination order `0,1,…,n−1` is used; for SDPs whose variables
/// are already laid out band-like this is a good order, and correctness does
/// not depend on it (any order yields a valid — if larger — chordal cover).
pub fn analyze(n: usize, edges: &[(usize, usize)]) -> Chordal {
    // Adjacency as sorted sets.
    let mut adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
    for &(a, b) in edges {
        if a != b {
            adj[a].insert(b);
            adj[b].insert(a);
        }
    }

    // Symbolic elimination in natural order, accumulating fill. `clique(v)`
    // is `{v}` plus the neighbors of `v` that are eliminated later.
    let mut clique_sets: Vec<BTreeSet<usize>> = Vec::with_capacity(n);
    for v in 0..n {
        let higher: Vec<usize> = adj[v].iter().copied().filter(|&u| u > v).collect();
        // Make the higher neighbors a clique (fill edges).
        for i in 0..higher.len() {
            for j in (i + 1)..higher.len() {
                let (a, b) = (higher[i], higher[j]);
                adj[a].insert(b);
                adj[b].insert(a);
            }
        }
        let mut c: BTreeSet<usize> = higher.into_iter().collect();
        c.insert(v);
        clique_sets.push(c);
    }

    // Keep only the maximal sets (drop any that is a subset of another).
    let mut maximal: Vec<Vec<usize>> = Vec::new();
    for (i, ci) in clique_sets.iter().enumerate() {
        let subsumed = clique_sets
            .iter()
            .enumerate()
            .any(|(j, cj)| j != i && ci.len() < cj.len() && ci.is_subset(cj));
        // Among equal-size duplicates keep the first occurrence only.
        let dup_earlier = clique_sets[..i].iter().any(|cj| cj == ci);
        if !subsumed && !dup_earlier {
            maximal.push(ci.iter().copied().collect());
        }
    }

    Chordal {
        n,
        cliques: maximal,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sorted(mut cliques: Vec<Vec<usize>>) -> Vec<Vec<usize>> {
        cliques.iter_mut().for_each(|c| c.sort_unstable());
        cliques.sort();
        cliques
    }

    #[test]
    fn path_graph_cliques_are_consecutive_pairs() {
        // 0–1–2–3 (already chordal): maximal cliques {0,1},{1,2},{2,3}.
        let c = analyze(4, &[(0, 1), (1, 2), (2, 3)]);
        assert!(!c.is_single_block());
        assert_eq!(sorted(c.cliques), vec![vec![0, 1], vec![1, 2], vec![2, 3]]);
    }

    #[test]
    fn two_disjoint_edges_give_two_cliques() {
        // 0–1 and 2–3: block-diagonal pattern → cliques {0,1},{2,3}.
        let c = analyze(4, &[(0, 1), (2, 3)]);
        assert_eq!(sorted(c.cliques), vec![vec![0, 1], vec![2, 3]]);
    }

    #[test]
    fn dense_triangle_is_single_block() {
        // Fully connected 3-vertex graph → one clique {0,1,2}.
        let c = analyze(3, &[(0, 1), (0, 2), (1, 2)]);
        assert!(c.is_single_block());
        assert_eq!(sorted(c.cliques), vec![vec![0, 1, 2]]);
    }

    #[test]
    fn cycle_gets_chordal_fill() {
        // 4-cycle 0–1–2–3–0 is NOT chordal; natural-order elimination fills
        // chord(s) so the completion's cliques cover it. Eliminating 0 (nbrs
        // 1,3) adds edge 1–3; the maximal cliques become {0,1,3} and {1,2,3}.
        let c = analyze(4, &[(0, 1), (1, 2), (2, 3), (3, 0)]);
        let cl = sorted(c.cliques);
        // Every original edge must sit inside some clique.
        for &(a, b) in &[(0, 1), (1, 2), (2, 3), (3, 0)] {
            assert!(
                cl.iter().any(|c| c.contains(&a) && c.contains(&b)),
                "edge ({a},{b}) not covered by {cl:?}"
            );
        }
        // And it genuinely decomposed (no single 4-clique).
        assert!(cl.iter().all(|c| c.len() < 4));
    }

    fn min_eig(z: &[f64], n: usize) -> f64 {
        let (mut vals, mut vecs) = (vec![0.0; n], vec![0.0; n * n]);
        assert!(symmetric_eigen(z, n, &mut vals, &mut vecs));
        vals[0]
    }

    /// `B Bᵀ` with the entries outside every clique dropped, and `B` of
    /// `rank` columns from a fixed recurrence.
    fn partial(c: &Chordal, rank: usize) -> Vec<f64> {
        let n = c.n;
        let mut seed = 0.37_f64;
        let b: Vec<f64> = (0..n * rank)
            .map(|_| {
                seed = (seed * 997.0 + 0.123).fract();
                2.0 * seed - 1.0
            })
            .collect();
        let mut z = vec![0.0; n * n];
        for (i, j) in (0..n).flat_map(|i| (0..n).map(move |j| (i, j))) {
            if c.cliques.iter().any(|c| c.contains(&i) && c.contains(&j)) {
                z[i * n + j] = (0..rank).map(|r| b[i * rank + r] * b[j * rank + r]).sum();
            }
        }
        z
    }

    #[test]
    fn completion_is_psd_and_keeps_the_cliques() {
        let band = |n: usize| (1..n).map(|i| (i - 1, i)).collect::<Vec<_>>();
        let mut wide = band(7);
        wide.extend((2..7).map(|i| (i - 2, i)));
        let patterns = [
            analyze(6, &band(6)),
            analyze(7, &wide),
            // Arrow: vertex 5 meets every other one.
            analyze(6, &(0..5).map(|i| (i, 5)).collect::<Vec<_>>()),
            // A cycle, completed with fill.
            analyze(5, &[(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]),
            // Two components: the entries between them stay zero.
            analyze(5, &[(0, 1), (1, 2), (3, 4)]),
        ];
        for c in &patterns {
            // Rank 1 and 2 make every separator block singular or nearly so.
            for rank in 1..=c.n {
                let given = partial(c, rank);
                let mut z = given.clone();
                c.complete(&mut z);
                assert!(min_eig(&z, c.n) > -1e-12, "{c:?} rank {rank}");
                for (i, j) in (0..c.n).flat_map(|i| (0..c.n).map(move |j| (i, j))) {
                    let (got, want) = (z[i * c.n + j], given[i * c.n + j]);
                    let inside = c.cliques.iter().any(|q| q.contains(&i) && q.contains(&j));
                    assert!(!inside || got == want, "{c:?}: clique entry changed");
                    assert_eq!(got, z[j * c.n + i], "symmetric");
                }
            }
        }
        // Zeros outside the pattern would not do.
        let path = &patterns[0];
        assert!(min_eig(&partial(path, 1), 6) < -1e-2);
    }

    /// Clique blocks indefinite by `δ`, as an interior-point residual leaves
    /// them: the completion is outside the cone by no more than that.
    #[test]
    fn completion_does_not_amplify_an_indefinite_clique() {
        let c = analyze(6, &[(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]);
        for delta in [1e-4, 1e-8, 1e-12] {
            let mut z = partial(&c, 1);
            for i in 0..6 {
                z[i * 6 + i] -= delta;
            }
            c.complete(&mut z);
            let low = min_eig(&z, 6);
            assert!(low > -1.01 * delta - 1e-13, "δ = {delta}: λ_min = {low}");
        }
    }

    #[test]
    fn completion_leaves_nothing_to_do_alone() {
        let c = analyze(3, &[(0, 1), (1, 2)]);
        let mut zero = vec![0.0; 9];
        c.complete(&mut zero);
        assert_eq!(zero, vec![0.0; 9]);
        let bad = vec![1.0, f64::NAN, 0.0, f64::NAN, 1.0, 0.5, 0.0, 0.5, 1.0];
        let mut z = bad.clone();
        c.complete(&mut z);
        assert!(z.iter().zip(&bad).all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    #[test]
    fn isolated_vertices_are_singleton_cliques() {
        // No edges: each vertex is its own clique.
        let c = analyze(3, &[]);
        assert_eq!(sorted(c.cliques), vec![vec![0], vec![1], vec![2]]);
    }
}
