//! An active PSD block of the active-set polish ([`crate::nonsym_polish`]).
//!
//! At a strictly complementary optimum a PSD block has `S` of nullity `k` and
//! `Z` of rank `k` on its null space. Near such an `S` the cone is the set
//! where one smooth `k×k` matrix function is PSD: with `[V₀, V₁]` a fixed
//! orthonormal basis, `V₀` (nearly) spanning the null space, and
//! `B = V₁ᵀSV₁ ≻ 0`,
//!
//! ```text
//!   F(S) = V₀ᵀSV₀ − V₀ᵀSV₁ B⁻¹ V₁ᵀSV₀          (a Schur complement)
//!   S ⪰ 0  ⟺  F(S) ⪰ 0,     S has nullity k  ⟺  F(S) = 0.
//! ```
//!
//! With `U = V₀ − V₁B⁻¹V₁ᵀSV₀` and a multiplier `Y ⪰ 0` of order `k`,
//!
//! ```text
//!   dF = Uᵀ dS U,       Z = U Y Uᵀ,
//!   −d²⟨Y, F⟩[dS, dS] = 2·tr(Z dS T dS) ≥ 0,     T = V₁B⁻¹V₁ᵀ,
//! ```
//!
//! which is the shape of the polish's other active blocks (`ψ(s) = 0`,
//! `z = λ∇ψ`, `−∇²ψ` PSD) with `k(k+1)/2` multipliers instead of one. `k = n`
//! is the apex `S = 0`, where `V₁` is empty and `F` is linear.

use crate::cones::psd::{PsdCone, smat, svec, sym_apply};
use pounce_linalg::symmetric_eigen;

/// Columns of `G` a PSD block may touch and still be polished. Its curvature
/// couples each pair of them, so beyond this the polish system would be
/// larger than the KKT system the solve itself factors.
pub(crate) const MAX_COLS: usize = 2000;

/// `aᵀ·b` for row-major `a` (`m×p`) and `b` (`m×q`).
fn tmul(a: &[f64], b: &[f64], m: usize, p: usize, q: usize) -> Vec<f64> {
    let mut c = vec![0.0; p * q];
    for i in 0..m {
        for j in 0..p {
            let aij = a[i * p + j];
            for (cv, bv) in c[j * q..(j + 1) * q].iter_mut().zip(&b[i * q..]) {
                *cv += aij * bv;
            }
        }
    }
    c
}

/// `a·b` for row-major `a` (`m×p`) and `b` (`p×q`).
fn mul(a: &[f64], b: &[f64], m: usize, p: usize, q: usize) -> Vec<f64> {
    let mut c = vec![0.0; m * q];
    for i in 0..m {
        for j in 0..p {
            let aij = a[i * p + j];
            for (cv, bv) in c[i * q..(i + 1) * q].iter_mut().zip(&b[j * q..]) {
                *cv += aij * bv;
            }
        }
    }
    c
}

/// Inverse of a symmetric positive definite matrix, `None` if it is not one.
fn spd_inverse(b: &[f64], r: usize) -> Option<Vec<f64>> {
    let mut l = b.to_vec();
    for j in 0..r {
        for i in j..r {
            let dot: f64 = (0..j).map(|q| l[i * r + q] * l[j * r + q]).sum();
            let d = b[i * r + j] - dot;
            if i > j {
                l[i * r + j] = d / l[j * r + j];
            } else if d > 0.0 && d.is_finite() {
                l[j * r + j] = d.sqrt();
            } else {
                return None;
            }
        }
    }
    let mut inv = vec![0.0; r * r];
    let mut e = vec![0.0; r];
    for c in 0..r {
        e.fill(0.0);
        e[c] = 1.0;
        for i in 0..r {
            let dot: f64 = (0..i).map(|q| l[i * r + q] * e[q]).sum();
            e[i] = (e[i] - dot) / l[i * r + i];
        }
        for i in (0..r).rev() {
            let dot: f64 = (i + 1..r).map(|q| l[q * r + i] * e[q]).sum();
            e[i] = (e[i] - dot) / l[i * r + i];
        }
        for i in 0..r {
            inv[i * r + c] = e[i];
        }
    }
    Some(inv)
}

/// `smat(s) − smat(z)`'s eigenvalues (ascending) and eigenvectors (columns of
/// a row-major `n×n`). At a complementary pair they are the eigenvalues of `S`
/// and the negated ones of `Z`, on a common basis.
fn split_basis(s: &[f64], z: &[f64], n: usize) -> Option<(Vec<f64>, Vec<f64>)> {
    let d: Vec<f64> = s.iter().zip(z).map(|(a, b)| a - b).collect();
    let mut m = vec![0.0; n * n];
    smat(&d, n, &mut m);
    let (mut vals, mut q) = (vec![0.0; n], vec![0.0; n * n]);
    if !symmetric_eigen(&m, n, &mut vals, &mut q) {
        return None;
    }
    // `symmetric_eigen` returns column-major eigenvectors.
    let basis = (0..n * n).map(|e| q[(e % n) * n + e / n]).collect();
    Some((vals, basis))
}

/// The nullity of `S` read off the pair: how many directions have a smaller
/// primal eigenvalue than dual one (`z` already scaled to the units of `s`).
/// `0` when the eigensolve fails, which the polish's own checks then judge.
pub(crate) fn guess_nullity(s: &[f64], z: &[f64], n: usize) -> usize {
    split_basis(s, z, n).map_or(0, |(vals, _)| vals.iter().filter(|&&v| v < 0.0).count())
}

/// The lower-triangle entries `(row, column, value)` of a sparse symmetric
/// matrix.
type SymEntries = Vec<(usize, usize, f64)>;

/// One active block: its basis, and `G`'s columns as symmetric matrices.
pub(crate) struct PsdActive {
    /// Row offset of the block in `G`/`h`.
    pub off: usize,
    /// Position of its first multiplier among the polish unknowns.
    pub col: usize,
    n: usize,
    k: usize,
    v0: Vec<f64>,
    v1: Vec<f64>,
    /// `(column, lower-triangle entries of smat(G_k e_column))`, by column.
    cols: Vec<(usize, SymEntries)>,
}

/// `F` and its first derivative at a point.
pub(crate) struct PsdEval {
    /// `svec(F(S))`.
    pub psi: Vec<f64>,
    /// `U`, `n×k`.
    u: Vec<f64>,
    /// `B⁻¹`.
    binv: Vec<f64>,
}

impl PsdActive {
    /// A block of order `n` held at nullity `k ≥ 1`, with its basis from the
    /// pair `(s, z)` (`z` scaled as in [`guess_nullity`]). `row_of_g` lists
    /// `G`'s entries by row. `None` past [`MAX_COLS`].
    pub(crate) fn new(
        (off, n, k, col): (usize, usize, usize, usize),
        s: &[f64],
        z: &[f64],
        row_of_g: &[Vec<(usize, f64)>],
    ) -> Option<Self> {
        let (_, basis) = split_basis(s, z, n)?;
        let part = |from: usize, to: usize| -> Vec<f64> {
            (0..n)
                .flat_map(|i| basis[i * n + from..i * n + to].iter().copied())
                .collect()
        };
        let mut by_col = std::collections::BTreeMap::<usize, SymEntries>::new();
        let mut row = off;
        for q in 0..n {
            for p in q..n {
                let w = if p == q {
                    1.0
                } else {
                    std::f64::consts::FRAC_1_SQRT_2
                };
                for &(j, v) in &row_of_g[row] {
                    by_col.entry(j).or_default().push((p, q, w * v));
                }
                row += 1;
            }
        }
        (by_col.len() <= MAX_COLS).then(|| PsdActive {
            off,
            col,
            n,
            k,
            v0: part(0, k),
            v1: part(k, n),
            cols: by_col.into_iter().collect(),
        })
    }

    /// Rows of the block.
    pub(crate) fn dim(&self) -> usize {
        self.n * (self.n + 1) / 2
    }

    /// Number of multipliers, `k(k+1)/2`.
    pub(crate) fn n_mult(&self) -> usize {
        self.k * (self.k + 1) / 2
    }

    /// The columns of `G` the block touches, ascending.
    pub(crate) fn columns(&self) -> impl Iterator<Item = usize> + '_ {
        self.cols.iter().map(|(j, _)| *j)
    }

    /// `svec(Y)` for the block's `z`: `V₀ᵀU = I`, so `Y = V₀ᵀZV₀`.
    pub(crate) fn multiplier(&self, z: &[f64]) -> Vec<f64> {
        let (n, k) = (self.n, self.k);
        let mut m = vec![0.0; n * n];
        smat(z, n, &mut m);
        let y = tmul(&self.v0, &mul(&m, &self.v0, n, n, k), n, k, k);
        let mut out = vec![0.0; self.n_mult()];
        svec(&y, k, &mut out);
        out
    }

    /// `F` at the block's `s`. `None` where `B` is not positive definite: `S`
    /// is then outside the region the basis describes.
    pub(crate) fn eval(&self, s: &[f64]) -> Option<PsdEval> {
        let (n, k, r) = (self.n, self.k, self.n - self.k);
        let mut m = vec![0.0; n * n];
        smat(s, n, &mut m);
        let sv0 = mul(&m, &self.v0, n, n, k);
        let sv1 = mul(&m, &self.v1, n, n, r);
        let binv = spd_inverse(&tmul(&self.v1, &sv1, n, r, r), r)?;
        let c = tmul(&self.v1, &sv0, n, r, k);
        let bc = mul(&binv, &c, r, r, k);
        let mut u = self.v0.clone();
        for (a, b) in u.iter_mut().zip(mul(&self.v1, &bc, n, r, k)) {
            *a -= b;
        }
        let mut f = tmul(&self.v0, &sv0, n, k, k);
        for (a, b) in f.iter_mut().zip(tmul(&c, &bc, r, k, k)) {
            *a -= b;
        }
        let mut psi = vec![0.0; self.n_mult()];
        svec(&f, k, &mut psi);
        Some(PsdEval { psi, u, binv })
    }

    /// `svec(U Y Uᵀ)`, the block's `z`.
    pub(crate) fn dual(&self, ev: &PsdEval, y: &[f64]) -> Vec<f64> {
        let (n, k) = (self.n, self.k);
        let mut ym = vec![0.0; k * k];
        smat(y, k, &mut ym);
        let uy = mul(&ev.u, &ym, n, k, k);
        let mut m = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                let v = (0..k).map(|q| uy[i * k + q] * ev.u[j * k + q]).sum();
                m[i * n + j] = v;
                m[j * n + i] = v;
            }
        }
        let mut z = vec![0.0; self.dim()];
        svec(&m, n, &mut z);
        z
    }

    /// `Y` with its negative eigenvalues dropped, `None` if one is below
    /// `−floor`: the block does not belong on the boundary there.
    pub(crate) fn clip(&self, y: &[f64], floor: f64) -> Option<Vec<f64>> {
        if PsdCone::new(self.k).min_eig(y) < -floor {
            return None;
        }
        let mut m = vec![0.0; self.k * self.k];
        smat(y, self.k, &mut m);
        let mut out = vec![0.0; self.n_mult()];
        svec(&sym_apply(&m, self.k, |l| l.max(0.0))?, self.k, &mut out);
        Some(out)
    }

    /// The block's part of the Jacobian. `jac(c, a, v)` receives
    /// `v = ∂F_a/∂s · G_k e_j` for the `c`-th of [`Self::columns`], and
    /// `curv(c₁, c₂, v)`, `c₁ ≥ c₂`, the entries of `G_kᵀ(−∇²⟨Y, F⟩)G_k`.
    pub(crate) fn jacobian(
        &self,
        ev: &PsdEval,
        y: &[f64],
        mut jac: impl FnMut(usize, usize, f64),
        mut curv: impl FnMut(usize, usize, f64),
    ) {
        let (k, r) = (self.k, self.n - self.k);
        // UᵀD·R for the sparse symmetric D and a dense R with `w` columns.
        let congruence = |d: &[(usize, usize, f64)], right: &[f64], w: usize| {
            let mut out = vec![0.0; k * w];
            let mut add = |p: usize, q: usize, v: f64| {
                for a in 0..k {
                    let ua = v * ev.u[p * k + a];
                    for b in 0..w {
                        out[a * w + b] += ua * right[q * w + b];
                    }
                }
            };
            for &(p, q, v) in d {
                add(p, q, v);
                if p != q {
                    add(q, p, v);
                }
            }
            out
        };
        let mut ym = vec![0.0; k * k];
        smat(y, k, &mut ym);
        let mut row = vec![0.0; self.n_mult()];
        let mut ns: Vec<Vec<f64>> = Vec::with_capacity(self.cols.len());
        for (c, (_, d)) in self.cols.iter().enumerate() {
            svec(&congruence(d, &ev.u, k), k, &mut row);
            for (a, &v) in row.iter().enumerate() {
                jac(c, a, v);
            }
            // N = UᵀDV₁; the curvature of columns i, j is 2⟨Y N_i B⁻¹, N_j⟩.
            let nc = congruence(d, &self.v1, r);
            let q = mul(&mul(&ym, &nc, k, k, r), &ev.binv, k, r, r);
            ns.push(nc);
            for (c2, n2) in ns.iter().enumerate() {
                let v: f64 = q.iter().zip(n2).map(|(a, b)| a * b).sum();
                curv(c, c2, 2.0 * v);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `S` of order 4 near nullity 2 on a skew basis, and a `Z` on (nearly)
    /// that null space, as `svec`s.
    fn pair() -> (Vec<f64>, Vec<f64>) {
        let n = 4;
        let outer = |vs: &[([f64; 4], f64)]| {
            let mut m = vec![0.0; n * n];
            for (v, w) in vs {
                for i in 0..n {
                    for j in 0..n {
                        m[i * n + j] += w * v[i] * v[j];
                    }
                }
            }
            let mut out = vec![0.0; 10];
            svec(&m, n, &mut out);
            out
        };
        let (a, b) = ([1.0, 1.0, 0.0, 0.0], [0.0, 1.0, 1.0, -1.0]);
        let (c, d) = ([1.0, -1.0, 1.0, 0.0], [1.0, -1.0, 0.0, -1.0]);
        let s = outer(&[(a, 1.3), (b, 0.7), (c, 1e-3), ([0.0, 0.0, 0.0, 1.0], 2e-3)]);
        (s, outer(&[(c, 0.9), (d, 0.4)]))
    }

    /// `G = I`, so column `j` is the `j`-th `svec` unit vector.
    fn block(s: &[f64], z: &[f64]) -> PsdActive {
        let g: Vec<Vec<(usize, f64)>> = (0..10).map(|i| vec![(i, 1.0)]).collect();
        PsdActive::new((0, 4, 2, 0), s, z, &g).unwrap()
    }

    #[test]
    fn nullity_is_read_off_the_pair() {
        let (s, z) = pair();
        assert_eq!(guess_nullity(&s, &z, 4), 2);
        assert_eq!(guess_nullity(&s, &[0.0; 10], 4), 0);
        assert_eq!(guess_nullity(&[0.0; 3], &[1.0, 0.0, 1.0], 2), 2);
    }

    /// `jacobian`'s first derivative against differences of `F`, and its
    /// curvature against differences of `z = ∇⟨Y, F⟩`, which also ties
    /// [`PsdActive::dual`] to `F`.
    #[test]
    fn derivatives_match_finite_differences() {
        let (s, z) = pair();
        let p = block(&s, &z);
        let y = [0.8, 0.3, 0.5];
        let ev = p.eval(&s).unwrap();
        let mut j = vec![[0.0; 3]; 10];
        let mut h = vec![[0.0; 10]; 10];
        p.jacobian(
            &ev,
            &y,
            |c, a, v| j[c][a] = v,
            |a, b, v| {
                h[a][b] = v;
                h[b][a] = v;
            },
        );
        let z0 = p.dual(&ev, &y);
        let e = 1e-6;
        for c in 0..10 {
            let at = |t: f64| {
                let mut q = s.clone();
                q[c] += t;
                p.eval(&q).unwrap()
            };
            let (up, dn) = (at(e), at(-e));
            for a in 0..3 {
                let fd = (up.psi[a] - dn.psi[a]) / (2.0 * e);
                assert!((fd - j[c][a]).abs() < 1e-7, "dF {c},{a}: {fd} {}", j[c][a]);
            }
            let by_j: f64 = (0..3).map(|a| y[a] * j[c][a]).sum();
            assert!((by_j - z0[c]).abs() < 1e-12, "z {c}");
            let (zu, zd) = (p.dual(&up, &y), p.dual(&dn, &y));
            for d in 0..10 {
                let fd = -(zu[d] - zd[d]) / (2.0 * e);
                assert!((fd - h[c][d]).abs() < 1e-6, "H {c},{d}: {fd} {}", h[c][d]);
            }
        }
    }

    #[test]
    fn a_block_over_too_many_columns_is_left_alone() {
        let row0 = |cols: usize| -> Vec<Vec<(usize, f64)>> {
            let mut g = vec![Vec::new(); 3];
            g[0] = (0..cols).map(|j| (j, 1.0)).collect();
            g
        };
        let (s, z) = ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
        assert!(PsdActive::new((0, 2, 1, 0), &s, &z, &row0(MAX_COLS)).is_some());
        assert!(PsdActive::new((0, 2, 1, 0), &s, &z, &row0(MAX_COLS + 1)).is_none());
    }

    #[test]
    fn eval_refuses_a_point_off_its_basis() {
        let (s, z) = pair();
        let p = block(&s, &z);
        let neg: Vec<f64> = s.iter().map(|v| -v).collect();
        assert!(p.eval(&neg).is_none());
    }

    #[test]
    fn a_negative_multiplier_is_clipped_only_within_the_floor() {
        let (s, z) = pair();
        let p = block(&s, &z);
        assert!(p.clip(&[1.0, 0.0, -1e-3], 1e-12).is_none());
        let y = p.clip(&[1.0, 0.0, -1e-14], 1e-12).unwrap();
        assert!(y[2].abs() < 1e-15 && (y[0] - 1.0).abs() < 1e-14);
    }
}
