//! Sparse symmetric factorization on fixed-size dense blocks.
//!
//! For matrices whose graph is a network with a small dense block per node:
//! `B = 4` for polar ACOPF (angle, voltage, two balance multipliers), and any
//! other `B` for another network. The method is multifrontal `L D L^T` with a
//! minimum-degree order chosen once from the graph. Numerical pivoting stays
//! *inside* a node's block; there is none between nodes, which is what makes
//! it fast and why the caller has to check inertia and residuals.
//!
//! Fronts are stored in postorder, so a subtree is a contiguous slice and the
//! tree recursion can hand disjoint `&mut` slices to threads.

// Index loops over fixed-size blocks read as the matrix formulas they are.
#![allow(clippy::needless_range_loop)]

use rayon::prelude::*;
use std::collections::BTreeSet;
use std::sync::Mutex;

/// A dense row-major block.
pub type Block<const B: usize> = [[f64; B]; B];

/// A zero pivot: the matrix is singular, or needs pivoting between nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZeroPivot;

/// Columns grouped into one front at most.
const MAX_FRONT: usize = 24;
/// Block products in a front's border update above which threads share it.
const PARALLEL_FRONT: usize = 20_000;

/// Where a stored entry comes from, `diag[src]` or `off[src - n]`, and where in
/// the front's factor it goes.
#[derive(Debug, Clone, Copy)]
struct Entry {
    at: u32,
    src: u32,
    transpose: bool,
}

#[derive(Debug, Default)]
struct Front<const B: usize> {
    /// First column (in elimination order) and number of columns.
    first: usize,
    cols: usize,
    /// Rows below, and where each sits in the parent's front.
    border: Vec<usize>,
    to_parent: Vec<u32>,
    entries: Vec<Entry>,
    /// Fronts in the subtree rooted here, itself included, and their work.
    subtree: usize,
    work: f64,
    /// The factor, one row of `cols` blocks after another (the first `cols`
    /// rows are lower triangular), and the inverse pivots.
    f: Vec<Block<B>>,
    pivot: Vec<Block<B>>,
    /// What the elimination leaves on the border: the lower triangle, column
    /// by column. Only held until the parent has added it in.
    rest: Vec<Block<B>>,
    /// Right-hand side, then solution, over columns and border.
    x: Vec<[f64; B]>,
}

impl<const B: usize> Front<B> {
    fn rows(&self) -> usize {
        self.cols + self.border.len()
    }

    /// Position of column or row `i` in this front.
    fn locate(&self, i: usize) -> usize {
        if i < self.first + self.cols {
            i - self.first
        } else {
            self.cols + self.border.partition_point(|&b| b < i)
        }
    }
}

/// Buffers for the borders and other scratch, one set per thread, by size
/// class. Used last in, first out, so that they are mostly in cache; the
/// borders of a whole tree would not be.
#[derive(Debug, Default)]
struct Pool<const B: usize>(Vec<Mutex<[Vec<Vec<Block<B>>>; 24]>>);

impl<const B: usize> Pool<B> {
    fn mine(&self) -> Option<std::sync::MutexGuard<'_, [Vec<Vec<Block<B>>>; 24]>> {
        // Never waits while there are as many sets as threads.
        let thread = rayon::current_thread_index().unwrap_or(0);
        self.0.get(thread % self.0.len().max(1))?.lock().ok()
    }

    /// At least `len` blocks, with arbitrary contents.
    fn take(&self, len: usize) -> Vec<Block<B>> {
        if len == 0 {
            return Vec::new();
        }
        let size = len.next_power_of_two();
        let class = size.trailing_zeros() as usize;
        self.mine()
            .and_then(|mut p| p.get_mut(class)?.pop())
            .unwrap_or_else(|| vec![[[0.0; B]; B]; size])
    }

    fn give(&self, buffer: Vec<Block<B>>) {
        if !buffer.is_empty()
            && let Some(mut pool) = self.mine()
            && let Some(class) = pool.get_mut(buffer.len().trailing_zeros() as usize)
        {
            class.push(buffer);
        }
    }
}

/// The factorization: symbolic structure plus the latest numeric values.
#[derive(Debug)]
pub struct BlockLdl<const B: usize> {
    n: usize,
    perm: Vec<usize>,
    fronts: Vec<Front<B>>,
    pool: Pool<B>,
}

/// Minimum-degree order by exact elimination, and each step's neighbours.
fn minimum_degree(n: usize, edges: &[(usize, usize)]) -> (Vec<usize>, Vec<Vec<usize>>) {
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &(a, b) in edges {
        adj[a].push(b);
        adj[b].push(a);
    }
    let mut queue = BTreeSet::new();
    for (v, a) in adj.iter_mut().enumerate() {
        a.sort_unstable();
        a.dedup();
        queue.insert((a.len(), v));
    }
    let mut order = Vec::with_capacity(n);
    let mut below = Vec::with_capacity(n);
    let mut merged = Vec::new();
    while let Some((_, v)) = queue.pop_first() {
        let nbrs = std::mem::take(&mut adj[v]);
        for &u in &nbrs {
            queue.remove(&(adj[u].len(), u));
            merged.clear();
            let (mut i, mut j) = (0, 0);
            let a = &adj[u];
            while i < a.len() || j < nbrs.len() {
                let x = a.get(i).copied().unwrap_or(usize::MAX);
                let y = nbrs.get(j).copied().unwrap_or(usize::MAX);
                let m = x.min(y);
                i += usize::from(x == m);
                j += usize::from(y == m);
                if m != u && m != v {
                    merged.push(m);
                }
            }
            adj[u].clone_from(&merged);
            queue.insert((adj[u].len(), u));
        }
        order.push(v);
        below.push(nbrs);
    }
    (order, below)
}

/// Inverse of a symmetric block (lower triangle read) and its number of
/// negative eigenvalues: Gauss-Jordan with Bunch-Parlett pivoting.
#[inline(always)]
fn invert<const B: usize>(a: &Block<B>) -> Option<(Block<B>, usize)> {
    let mut d = [[0.0; B]; B];
    for i in 0..B {
        for j in 0..=i {
            d[i][j] = a[i][j];
            d[j][i] = a[i][j];
        }
    }
    let mut done = [false; B];
    let (mut left, mut negative) = (B, 0);
    while left > 0 {
        let (mut diag, mut p) = (0.0f64, 0);
        let (mut off, mut q, mut r) = (0.0f64, 0, 0);
        for i in 0..B {
            if done[i] {
                continue;
            }
            if d[i][i].abs() > diag {
                (diag, p) = (d[i][i].abs(), i);
            }
            for j in 0..i {
                if !done[j] && d[i][j].abs() > off {
                    (off, q, r) = (d[i][j].abs(), i, j);
                }
            }
        }
        let largest = diag.max(off);
        if !(largest > 0.0 && largest.is_finite()) {
            return None;
        }
        let old = d;
        if diag >= 0.6404 * off {
            let e = 1.0 / old[p][p];
            negative += usize::from(e < 0.0);
            for i in 0..B {
                for j in 0..B {
                    d[i][j] = match (i == p, j == p) {
                        (true, true) => -e,
                        (true, false) => old[p][j] * e,
                        (false, true) => old[i][p] * e,
                        (false, false) => old[i][j] - old[i][p] * e * old[p][j],
                    };
                }
            }
            done[p] = true;
            left -= 1;
        } else {
            // The pivot rule makes this determinant negative.
            let (aa, bb, cc) = (old[q][q], old[q][r], old[r][r]);
            let det = aa * cc - bb * bb;
            let (e0, e1, e2) = (cc / det, -bb / det, aa / det);
            negative += 1;
            for i in 0..B {
                let u = old[i][q] * e0 + old[i][r] * e1;
                let v = old[i][q] * e1 + old[i][r] * e2;
                if i == q || i == r {
                    continue;
                }
                for j in 0..B {
                    if j != q && j != r {
                        d[i][j] = old[i][j] - u * old[q][j] - v * old[r][j];
                    }
                }
                (d[i][q], d[q][i]) = (u, u);
                (d[i][r], d[r][i]) = (v, v);
            }
            (d[q][q], d[r][r]) = (-e0, -e2);
            (d[q][r], d[r][q]) = (-e1, -e1);
            done[q] = true;
            done[r] = true;
            left -= 2;
        }
    }
    for row in &mut d {
        for v in row {
            *v = -*v;
        }
    }
    Some((d, negative))
}

/// `target[i] -= sum over k of l[i * stride + k] * w[k]`.
type Update<const B: usize> =
    fn(target: &mut [Block<B>], l: &[Block<B>], stride: usize, w: &[Block<B>]);

#[inline(always)]
fn update<const B: usize>(target: &mut [Block<B>], l: &[Block<B>], stride: usize, w: &[Block<B>]) {
    if w.is_empty() {
        return;
    }
    for (t, l) in target.iter_mut().zip(l.chunks(stride)) {
        for (l, w) in l.iter().zip(w) {
            for x in 0..B {
                for z in 0..B {
                    let s = l[x][z];
                    for y in 0..B {
                        t[x][y] -= s * w[z][y];
                    }
                }
            }
        }
    }
}

/// [`update`] for 4x4 blocks, three at a time: their twelve rows stay in
/// registers over the whole sum. Compilers do not find this by themselves.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn update_avx2<const B: usize>(
    target: &mut [Block<B>],
    l: &[Block<B>],
    stride: usize,
    w: &[Block<B>],
) {
    use std::arch::x86_64::*;
    let m = w.len();
    if B != 4 || m == 0 || target.is_empty() {
        return update(target, l, stride, w);
    }
    assert!(m <= stride && l.len() >= (target.len() - 1) * stride + m);
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    /// # Safety
    /// For `B = 4`: `t` points at `N` blocks, `w` at `m`, and `l` at `N` runs
    /// of `m` blocks, `stride` apart.
    unsafe fn blocks<const N: usize>(
        t: *mut f64,
        l: *const f64,
        stride: usize,
        w: *const f64,
        m: usize,
    ) {
        // SAFETY: every offset below stays inside what the caller promises.
        unsafe {
            let mut sum = [[_mm256_setzero_pd(); 4]; N];
            for k in 0..m {
                let w = w.add(16 * k);
                for z in 0..4 {
                    let wz = _mm256_loadu_pd(w.add(4 * z));
                    for (n, sum) in sum.iter_mut().enumerate() {
                        for (x, sum) in sum.iter_mut().enumerate() {
                            let l = _mm256_broadcast_sd(&*l.add(16 * (n * stride + k) + 4 * x + z));
                            *sum = _mm256_fmadd_pd(l, wz, *sum);
                        }
                    }
                }
            }
            for (n, sum) in sum.iter().enumerate() {
                for (x, sum) in sum.iter().enumerate() {
                    let t = t.add(16 * n + 4 * x);
                    _mm256_storeu_pd(t, _mm256_sub_pd(_mm256_loadu_pd(t), *sum));
                }
            }
        }
    }
    let mut i = 0;
    while i < target.len() {
        let t = target[i..].as_mut_ptr().cast::<f64>();
        let l = l[i * stride..].as_ptr().cast::<f64>();
        let w = w.as_ptr().cast::<f64>();
        // SAFETY: a block is 16 contiguous numbers since `B` is 4, `target`
        // has the blocks asked for, and `l` was checked to have the runs.
        unsafe {
            if i + 3 <= target.len() {
                blocks::<3>(t, l, stride, w, m);
                i += 3;
            } else {
                blocks::<1>(t, l, stride, w, m);
                i += 1;
            }
        }
    }
}

/// The best [`Update`] this processor can run.
fn best_update<const B: usize>() -> Update<B> {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: the features were just detected.
        return |target, l, stride, w| unsafe { update_avx2(target, l, stride, w) };
    }
    update
}

/// Eliminate the columns of one assembled front, left-looking: a block column
/// takes the updates of all pivots before it in one pass. Returns the number
/// of negative pivots, or `None` at a zero one.
fn eliminate<const B: usize>(f: &mut Front<B>, pool: &Pool<B>, update: Update<B>) -> Option<usize> {
    let (cols, rows, border) = (f.cols, f.rows(), f.border.len());
    let l = &mut f.f[..];
    // The transposed factor before scaling, laid out like the factor, and the
    // current column.
    let mut scratch = pool.take(rows * cols + rows);
    let (w, column) = scratch.split_at_mut(rows * cols);
    let mut negative = 0;
    for c in 0..cols {
        let col = &mut column[c..rows];
        for (i, a) in (c..).zip(col.iter_mut()) {
            *a = l[i * cols + c];
        }
        update(col, &l[c * cols..], cols, &w[c * cols..][..c]);
        let (inv, neg) = invert(&col[0])?;
        negative += neg;
        f.pivot[c] = inv;
        for (i, a) in (c..).zip(col.iter()).skip(1) {
            let s = &mut l[i * cols + c];
            *s = [[0.0; B]; B];
            let t = &mut w[i * cols + c];
            for x in 0..B {
                for z in 0..B {
                    for y in 0..B {
                        s[x][y] += a[x][z] * inv[z][y];
                    }
                    t[z][x] = a[x][z];
                }
            }
        }
    }
    let (l, w) = (&*l, &*w);
    let border_column = |(c, rest): (usize, &mut [Block<B>])| {
        let row = (cols + c) * cols;
        update(&mut rest[c..], &l[row..], cols, &w[row..][..cols]);
    };
    if border * border * cols > PARALLEL_FRONT {
        (f.rest.par_chunks_exact_mut(border).take(border).enumerate())
            .with_min_len(4)
            .for_each(border_column);
    } else if border > 0 {
        (f.rest.chunks_exact_mut(border).take(border).enumerate()).for_each(border_column);
    }
    pool.give(scratch);
    Some(negative)
}

/// Run `op` on the child subtrees of a front (or the roots of a forest),
/// given the slice of all fronts below it.
fn for_each_child<const B: usize, R: Send>(
    mut below: &mut [Front<B>],
    parallel: bool,
    op: &(impl Fn(&mut [Front<B>]) -> R + Sync),
) -> Vec<R> {
    let mut kids = Vec::new();
    while let Some(last) = below.last() {
        let (rest, kid) = below.split_at_mut(below.len() - last.subtree);
        kids.push(kid);
        below = rest;
    }
    if parallel && kids.len() > 1 {
        kids.into_par_iter().map(op).collect()
    } else {
        kids.into_iter().map(op).collect()
    }
}

/// What every front of a factorization needs.
struct Job<'a, const B: usize> {
    diag: &'a [Block<B>],
    off: &'a [Block<B>],
    /// Subtrees with more work than this go to threads of their own.
    grain: f64,
    pool: &'a Pool<B>,
    update: Update<B>,
}

fn children<const B: usize>(mut below: &[Front<B>]) -> impl Iterator<Item = &Front<B>> {
    std::iter::from_fn(move || {
        let kid = below.last()?;
        below = &below[..below.len() - kid.subtree];
        Some(kid)
    })
}

impl<const B: usize> BlockLdl<B> {
    /// Order the graph and lay out the fronts. `edges` are the off-diagonal
    /// blocks, in the order [`Self::factor`] takes their values; the same pair
    /// may appear more than once.
    ///
    /// # Panics
    /// If an edge is a self-loop or names a node outside `0..n`.
    pub fn analyze(n: usize, edges: &[(usize, usize)]) -> Self {
        assert!(
            edges.iter().all(|&(a, b)| a != b && a < n && b < n),
            "edges must join two different nodes below {n}"
        );
        let (order, below) = minimum_degree(n, edges);
        let mut step = vec![0; n];
        for (k, &v) in order.iter().enumerate() {
            step[v] = k;
        }
        let parent: Vec<Option<usize>> = below
            .iter()
            .map(|b| b.iter().map(|&u| step[u]).min())
            .collect();
        let mut kids: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut stack: Vec<(usize, usize)> = Vec::new();
        for (k, p) in parent.iter().enumerate() {
            match p {
                Some(p) => kids[*p].push(k),
                None => stack.push((k, 0)),
            }
        }
        let mut post = Vec::with_capacity(n);
        while let Some((k, next)) = stack.last_mut() {
            if let Some(&c) = kids[*k].get(*next) {
                *next += 1;
                stack.push((c, 0));
            } else {
                post.push(*k);
                stack.pop();
            }
        }
        // From here on, everything is numbered by postorder position.
        let mut place = vec![0; n];
        for (i, &k) in post.iter().enumerate() {
            place[k] = i;
        }
        let perm: Vec<usize> = post.iter().map(|&k| order[k]).collect();
        let mut position = vec![0; n];
        for (i, &v) in perm.iter().enumerate() {
            position[v] = i;
        }
        let up: Vec<Option<usize>> = post.iter().map(|&k| parent[k].map(|p| place[p])).collect();
        let rows: Vec<&Vec<usize>> = post.iter().map(|&k| &below[k]).collect();

        let mut fronts: Vec<Front<B>> = Vec::new();
        let mut front_of = vec![0; n];
        let mut k = 0;
        while k < n {
            let first = k;
            // Join a column to its parent when that adds almost no zeros.
            while up[k] == Some(k + 1)
                && rows[k].len() + 1 >= rows[k + 1].len()
                && k + 1 - first < MAX_FRONT
            {
                k += 1;
            }
            let last = k;
            let mut border: Vec<usize> = (first..=last)
                .flat_map(|j| rows[j].iter().map(|&u| position[u]))
                .filter(|&u| u > last)
                .collect();
            border.sort_unstable();
            border.dedup();
            front_of[first..=last].fill(fronts.len());
            fronts.push(Front {
                first,
                cols: last + 1 - first,
                border,
                ..Front::default()
            });
            k += 1;
        }
        for s in 0..fronts.len() {
            let (cols, m) = (fronts[s].cols, fronts[s].rows());
            fronts[s].subtree += 1;
            fronts[s].work += (cols * m * m) as f64 + 8.0;
            fronts[s].f = vec![[[0.0; B]; B]; cols * m];
            fronts[s].pivot = vec![[[0.0; B]; B]; cols];
            fronts[s].x = vec![[0.0; B]; m];
            if let Some(&b) = fronts[s].border.first() {
                let p = front_of[b];
                let map = fronts[s]
                    .border
                    .iter()
                    .map(|&i| {
                        let at = fronts[p].locate(i);
                        debug_assert!(at < fronts[p].rows());
                        at as u32
                    })
                    .collect();
                fronts[s].to_parent = map;
                fronts[p].subtree += fronts[s].subtree;
                fronts[p].work += fronts[s].work;
            }
        }
        let mut place_entry = |row: usize, col: usize, src: usize| {
            let (a, b) = (position[row], position[col]);
            let (i, j) = (a.max(b), a.min(b));
            let front = &mut fronts[front_of[j]];
            let at = front.locate(i) * front.cols + front.locate(j);
            front.entries.push(Entry {
                at: at as u32,
                src: src as u32,
                transpose: a < b,
            });
        };
        for v in 0..n {
            place_entry(v, v, v);
        }
        for (e, &(row, col)) in edges.iter().enumerate() {
            place_entry(row, col, n + e);
        }
        Self {
            n,
            perm,
            fronts,
            pool: Pool::default(),
        }
    }

    /// Renumber nodes and edges in the order [`Self::factor`] reads them, so
    /// that a caller who stores its data in that order has it in cache.
    /// Returns the old numbers of the nodes and of the edges, in the new order;
    /// from here on every argument is in the new order.
    pub fn renumber(&mut self) -> (Vec<usize>, Vec<usize>) {
        let nodes = self.perm.clone();
        let mut new = vec![0; self.n];
        for (i, &v) in nodes.iter().enumerate() {
            new[v] = i;
            self.perm[i] = i;
        }
        let mut edges = Vec::new();
        for e in self.fronts.iter_mut().flat_map(|f| &mut f.entries) {
            let src = e.src as usize;
            e.src = if src < self.n {
                new[src]
            } else {
                edges.push(src - self.n);
                self.n + edges.len() - 1
            } as u32;
        }
        (nodes, edges)
    }

    /// Stored blocks in the factor.
    pub fn factor_blocks(&self) -> usize {
        self.fronts.iter().map(|f| f.cols * f.rows()).sum()
    }

    fn grain(&self) -> f64 {
        let total: f64 = children(&self.fronts).map(|f| f.work).sum();
        // Below about a tenth of a millisecond a thread costs more than it saves.
        (total / (16 * rayon::current_num_threads()) as f64).max(20_000.0)
    }

    /// Factor the matrix with diagonal blocks `diag` (lower triangles read)
    /// and, for edge `(a, b)`, the block in row `a`, column `b`. Returns the
    /// number of negative eigenvalues.
    pub fn factor(&mut self, diag: &[Block<B>], off: &[Block<B>]) -> Result<usize, ZeroPivot> {
        assert_eq!(diag.len(), self.n);
        let update = best_update();
        let threads = rayon::current_num_threads();
        self.pool.0.resize_with(threads, Mutex::default);
        let grain = self.grain();
        let pool = &self.pool;
        let job = &Job {
            diag,
            off,
            grain,
            pool,
            update,
        };
        for_each_child(&mut self.fronts, true, &|t| Self::factor_subtree(t, job))
            .into_iter()
            .sum::<Option<usize>>()
            .ok_or(ZeroPivot)
    }

    fn factor_subtree(tree: &mut [Front<B>], job: &Job<'_, B>) -> Option<usize> {
        let (f, below) = tree.split_last_mut()?;
        let negative = for_each_child(below, f.work > job.grain, &|t| Self::factor_subtree(t, job))
            .into_iter()
            .sum::<Option<usize>>();
        let (cols, border) = (f.cols, f.border.len());
        f.f.fill([[0.0; B]; B]);
        for e in &f.entries {
            let src = e.src as usize;
            let v = if src < job.diag.len() {
                &job.diag[src]
            } else {
                &job.off[src - job.diag.len()]
            };
            let d = &mut f.f[e.at as usize];
            for i in 0..B {
                for j in 0..B {
                    d[i][j] += if e.transpose { v[j][i] } else { v[i][j] };
                }
            }
        }
        f.rest = job.pool.take(border * border);
        for c in 0..border {
            f.rest[c * border + c..(c + 1) * border].fill([[0.0; B]; B]);
        }
        let mut below = below;
        while let Some(last) = below.len().checked_sub(1) {
            let kid = &mut below[last];
            let (n, subtree) = (kid.border.len(), kid.subtree);
            let rest = std::mem::take(&mut kid.rest);
            // Empty below a zero pivot, which ends the factorization.
            for (j, &pj) in kid
                .to_parent
                .iter()
                .enumerate()
                .filter(|_| !rest.is_empty())
            {
                let from = &rest[j * n + j..(j + 1) * n];
                let pj = pj as usize;
                for (v, &pi) in from.iter().zip(&kid.to_parent[j..]) {
                    let pi = pi as usize;
                    let d = if pj < cols {
                        &mut f.f[pi * cols + pj]
                    } else {
                        &mut f.rest[(pj - cols) * border + pi - cols]
                    };
                    for i in 0..B {
                        for k in 0..B {
                            d[i][k] += v[i][k];
                        }
                    }
                }
            }
            job.pool.give(rest);
            below = &mut below[..last + 1 - subtree];
        }
        Some(negative? + eliminate(f, job.pool, job.update)?)
    }

    /// Solve with the latest factorization, in place.
    pub fn solve(&mut self, b: &mut [[f64; B]]) {
        assert_eq!(b.len(), self.n);
        let grain = self.grain() * 2.0;
        let (perm, rhs) = (&self.perm, &*b);
        for_each_child(&mut self.fronts, true, &|t| {
            Self::forward(t, perm, rhs, grain);
            Self::backward(t, None, grain);
        });
        for f in &self.fronts {
            for (j, x) in f.x[..f.cols].iter().enumerate() {
                b[self.perm[f.first + j]] = *x;
            }
        }
    }

    fn forward(tree: &mut [Front<B>], perm: &[usize], b: &[[f64; B]], grain: f64) {
        let Some((f, below)) = tree.split_last_mut() else {
            return;
        };
        for_each_child(below, f.work > grain, &|t| {
            Self::forward(t, perm, b, grain);
        });
        let (cols, rows) = (f.cols, f.rows());
        for (j, x) in f.x.iter_mut().enumerate() {
            *x = if j < cols {
                b[perm[f.first + j]]
            } else {
                [0.0; B]
            };
        }
        for kid in children(below) {
            for (v, &p) in kid.x[kid.cols..].iter().zip(&kid.to_parent) {
                for i in 0..B {
                    f.x[p as usize][i] += v[i];
                }
            }
        }
        for i in 1..rows {
            let (y, x) = f.x.split_at_mut(i);
            let x = &mut x[0];
            for (l, y) in f.f[i * cols..][..i.min(cols)].iter().zip(y) {
                for p in 0..B {
                    for q in 0..B {
                        x[p] -= l[p][q] * y[q];
                    }
                }
            }
        }
    }

    fn backward(tree: &mut [Front<B>], parent: Option<&[[f64; B]]>, grain: f64) {
        let Some((f, below)) = tree.split_last_mut() else {
            return;
        };
        let (cols, rows) = (f.cols, f.rows());
        if let Some(px) = parent {
            for (x, &p) in f.x[cols..].iter_mut().zip(&f.to_parent) {
                *x = px[p as usize];
            }
        }
        for (d, x) in f.pivot.iter().zip(&mut f.x) {
            let y = *x;
            for p in 0..B {
                x[p] = (0..B).map(|q| d[p][q] * y[q]).sum();
            }
        }
        for i in (1..rows).rev() {
            let (x, y) = f.x.split_at_mut(i);
            let y = &y[0];
            for (l, x) in f.f[i * cols..][..i.min(cols)].iter().zip(x) {
                for p in 0..B {
                    for q in 0..B {
                        x[q] -= l[p][q] * y[p];
                    }
                }
            }
        }
        let x = &f.x[..];
        for_each_child(below, f.work > grain, &|t| {
            Self::backward(t, Some(x), grain);
        });
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    /// A deterministic value in `-0.5..0.5`.
    fn noise(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*seed >> 33) as f64 / (1u64 << 31) as f64 - 0.5
    }

    /// Residual and inertia against a construction that fixes both: block
    /// diagonally dominant, `B - neg` positive and `neg` negative directions
    /// per node.
    fn check<const B: usize>(n: usize, edges: &[(usize, usize)], neg: usize) {
        let mut seed = 7;
        let off: Vec<Block<B>> = edges
            .iter()
            .map(|_| std::array::from_fn(|_| std::array::from_fn(|_| noise(&mut seed))))
            .collect();
        let mut diag = vec![[[0.0; B]; B]; n];
        for d in &mut diag {
            for i in 0..B {
                for j in 0..i {
                    d[i][j] = noise(&mut seed);
                    d[j][i] = d[i][j];
                }
                d[i][i] = if i < neg { -400.0 } else { 400.0 };
            }
        }
        let mut ldl = BlockLdl::<B>::analyze(n, edges);
        assert_eq!(ldl.factor(&diag, &off), Ok(neg * n));
        let want: Vec<[f64; B]> = (0..n)
            .map(|_| std::array::from_fn(|_| noise(&mut seed)))
            .collect();
        let mut b = vec![[0.0; B]; n];
        for v in 0..n {
            for i in 0..B {
                for j in 0..B {
                    b[v][i] += diag[v][i][j] * want[v][j];
                }
            }
        }
        for (e, &(r, c)) in edges.iter().enumerate() {
            for i in 0..B {
                for j in 0..B {
                    b[r][i] += off[e][i][j] * want[c][j];
                    b[c][j] += off[e][i][j] * want[r][i];
                }
            }
        }
        ldl.solve(&mut b);
        for (g, w) in b.iter().flatten().zip(want.iter().flatten()) {
            assert!((g - w).abs() < 1e-12, "{g} vs {w}");
        }
    }

    #[test]
    fn grid_with_repeated_edges_and_several_block_sizes() {
        let (w, h) = (30, 20);
        let mut edges = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let v = y * w + x;
                if x + 1 < w {
                    // Both orientations, so transposed entries are reached.
                    edges.push(if y % 2 == 0 { (v, v + 1) } else { (v + 1, v) });
                }
                if y + 1 < h {
                    edges.push((v, v + w));
                }
            }
        }
        edges.push((0, 1));
        edges.push((1, 0));
        check::<4>(w * h, &edges, 2);
        check::<2>(w * h, &edges, 1);
        check::<3>(w * h, &edges, 0);
        check::<1>(w * h, &edges, 1);
    }

    #[test]
    fn a_front_large_enough_to_be_shared_by_threads() {
        // Everything connected: a front of 24 columns with 46 rows below.
        let n = 70;
        assert!((n - MAX_FRONT) * (n - MAX_FRONT) * MAX_FRONT > PARALLEL_FRONT);
        let edges: Vec<_> = (0..n).flat_map(|i| (0..i).map(move |j| (i, j))).collect();
        check::<4>(n, &edges, 2);
        check::<3>(n, &edges, 1);
    }

    #[test]
    fn renumbering_changes_nothing_but_the_order() {
        let edges = [(3, 0), (1, 4), (0, 1), (2, 3), (4, 2), (1, 3)];
        let diag: Vec<Block<2>> = (0..5)
            .map(|i| [[9.0 + i as f64, 1.0], [1.0, -8.0]])
            .collect();
        let off: Vec<Block<2>> = (0..6).map(|i| [[i as f64, 0.5], [-1.0, 2.0]]).collect();
        let rhs: Vec<[f64; 2]> = (0..5).map(|i| [i as f64, 1.0]).collect();
        let mut plain = BlockLdl::analyze(5, &edges);
        let mut x = rhs.clone();
        assert_eq!(plain.factor(&diag, &off), Ok(5));
        plain.solve(&mut x);
        let mut ldl = BlockLdl::analyze(5, &edges);
        let (nodes, order) = ldl.renumber();
        let diag: Vec<_> = nodes.iter().map(|&v| diag[v]).collect();
        let off: Vec<_> = order.iter().map(|&e| off[e]).collect();
        let mut y: Vec<_> = nodes.iter().map(|&v| rhs[v]).collect();
        assert_eq!(ldl.factor(&diag, &off), Ok(5));
        ldl.solve(&mut y);
        assert_eq!(y, nodes.iter().map(|&v| x[v]).collect::<Vec<_>>());
    }

    #[test]
    fn forest_isolated_nodes_and_a_long_chain() {
        check::<4>(5, &[(0, 1), (3, 4)], 2);
        check::<4>(3, &[], 1);
        let chain: Vec<_> = (0..5000).map(|i| (i, i + 1)).collect();
        check::<2>(5001, &chain, 1);
    }

    #[test]
    fn zero_diagonals_pivot_inside_the_block() {
        // [[0,1],[1,0]] needs a 2x2 pivot: one negative eigenvalue.
        let mut ldl = BlockLdl::<2>::analyze(1, &[]);
        assert_eq!(ldl.factor(&[[[0.0, 1.0], [1.0, 0.0]]], &[]), Ok(1));
        let mut b = [[3.0, 5.0]];
        ldl.solve(&mut b);
        assert_eq!(b, [[5.0, 3.0]]);
        assert_eq!(ldl.factor(&[[[0.0; 2]; 2]], &[]), Err(ZeroPivot));
        assert_eq!(ldl.factor(&[[[f64::NAN; 2]; 2]], &[]), Err(ZeroPivot));
    }
}
