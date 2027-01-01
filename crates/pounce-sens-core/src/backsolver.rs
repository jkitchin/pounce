//! `SensBacksolver` trait — abstract backsolver against a converged KKT factor.
//!
//! Mirrors upstream
//! [`SensBacksolver.hpp`](../../../ref/Ipopt/contrib/sIPOPT/src/SensBacksolver.hpp).
//!
//! # What this is
//!
//! After pounce's IPM converges, the KKT factor `K` is stored on the
//! algorithm side (`pounce-algorithm::kkt::PdFullSpaceSolver`).
//! sIPOPT runs a small number of backsolves against that factor to
//! build the sensitivity matrix `P = K⁻¹ A` (see
//! [`crate::p_calculator::PCalculator`]). The trait surface is just
//! "solve `K · lhs = rhs`"; concrete impls plug in either the real
//! `AugSystemSolver` (Phase B.2) or a synthetic dense-LU backsolver
//! (Phase B.1, this file, for unit testing the sensitivity math).
//!
//! Upstream `SensSimpleBacksolver` is the analogous wrapper around
//! Ipopt's `AugSystemSolver`
//! ([`SensSimpleBacksolver.{hpp,cpp}`](../../../ref/Ipopt/contrib/sIPOPT/src/SensSimpleBacksolver.hpp)).

use pounce_common::types::Number;

/// Solve `K · lhs = rhs` against the converged KKT factor. Returns
/// `false` on failure (e.g. backend reports `Singular`).
///
/// Mirrors `Ipopt::SensBacksolver::Solve`
/// ([`SensBacksolver.hpp:28-31`](../../../ref/Ipopt/contrib/sIPOPT/src/SensBacksolver.hpp)).
/// Pounce takes flat `&[Number]` / `&mut [Number]` rather than
/// upstream's block-structured `IteratesVector` because the
/// sensitivity-side data is naturally flat; if the algorithm-side
/// wrapper in Phase B.2 needs the block layout it converts before
/// calling.
pub trait SensBacksolver {
    /// Size of the linear system in entries (length of `lhs` and
    /// `rhs`). The backsolver's notion of "full state" — pounce's
    /// IPM uses the compound `(x, s, λ_c, λ_d, z_l, z_u, v_l, v_u)`
    /// concatenation here.
    fn dim(&self) -> usize;

    /// Solve `K · lhs = rhs`. The implementation may use `rhs` as
    /// scratch; callers should treat it as moved-from on return.
    /// `lhs` must have length `self.dim()`.
    ///
    /// The solve has to be refined against the matrix, as Ipopt's and
    /// pounce's are. At a converged barrier iterate a bound held on its
    /// constraint gives `K` a diagonal entry many orders above the rest, and
    /// the activity classification's reduced curvature is a difference taken
    /// against that entry. An unrefined solve loses the digits that entry
    /// costs. On a model whose diagonal reaches `1e11`, it kept two or three.
    fn solve(&self, rhs: &[Number], lhs: &mut [Number]) -> bool;

    /// [`Self::solve`] for `n_rhs` right-hand sides at once, each
    /// `self.dim()` long and stored one after another in `rhs` and
    /// `lhs`.
    ///
    /// The default solves them one at a time. An engine that can
    /// back-solve several right-hand sides in one pass overrides it, and
    /// the activity classification's per-coordinate refinement is where
    /// that pays off.
    fn solve_many(&self, rhs: &[Number], lhs: &mut [Number], n_rhs: usize) -> bool {
        let dim = self.dim();
        if rhs.len() != n_rhs * dim || lhs.len() != n_rhs * dim {
            return false;
        }
        rhs.chunks(dim.max(1))
            .zip(lhs.chunks_mut(dim.max(1)))
            .take(n_rhs)
            .all(|(r, l)| self.solve(r, l))
    }

    /// Per-row factor carrying a quantity read off the converged
    /// iterate into the units [`Self::solve`] answers in, indexed by
    /// compound KKT row. `None` when the solve ran unscaled, which is
    /// the identity.
    ///
    /// This is the same `F` the natural-units back-solve applies to
    /// its result, so a bound multiplier read raw off `curr.z_l` and
    /// multiplied by `f[row]` agrees with the `z` rows of a step this
    /// backsolver returns. The two disagree by `d/df` otherwise, and
    /// mixing them puts a scaled right-hand side into a Schur
    /// complement whose other rows are natural, which moves every
    /// coordinate of the answer rather than one.
    fn natural_units_factor(&self) -> Option<&[Number]> {
        None
    }

    /// The variable behind each bound-multiplier row. `None` when the
    /// backsolver cannot report it, which leaves
    /// [`crate::boundcheck::refine_step_onto_bounds`] with no way to
    /// release and so pinning only.
    ///
    /// A release re-factors with that variable's `sigma` removed, so it
    /// needs to know which variable each row belongs to and which side
    /// it bounds.
    fn bound_rows(&self) -> Option<&[BoundRow]> {
        None
    }

    /// Solve against the system with the bounds named by `released` --
    /// compound multiplier rows -- taken out of the active set.
    ///
    /// This re-factors, and has to. An active bound puts
    /// `sigma = z / s` on the x diagonal, and on a tightly converged
    /// bound that term is large enough to destroy the released system's
    /// information in the converged factor: recovering it from there
    /// needs the difference of two quantities agreeing to about
    /// `eps * sigma`, so the released answer comes out *worse* the
    /// better the solve converged. Re-factoring with the term removed
    /// is what buys those digits back, and one factorization still sits
    /// an order of magnitude under a re-solve.
    ///
    /// This solves in the released *system* and does nothing to the
    /// right-hand side, so it is the right call for every solve the
    /// refinement makes once a bound is out -- including the unit
    /// vectors a Schur complement is built from, which carry no
    /// multiplier to move.
    ///
    /// `false` by default, which leaves the refinement pinning only.
    fn solve_released(&self, _released: &[usize], _rhs: &[Number], _lhs: &mut [Number]) -> bool {
        false
    }

    /// [`Self::solve_released`] against a *parametric* right-hand side,
    /// which additionally needs the released multipliers moved onto
    /// their variables' x rows.
    ///
    /// Dropping `sigma` gives the released matrix; this gives the
    /// released right-hand side to go with it. Only the step itself
    /// gets this treatment -- applying it to a Schur complement's unit
    /// vectors would shift a right-hand side that has no multiplier in
    /// it to begin with.
    fn solve_released_step(
        &self,
        _released: &[usize],
        _rhs: &[Number],
        _lhs: &mut [Number],
    ) -> bool {
        false
    }

    /// [`Self::solve_released`] with each **primal** KKT row in
    /// `pinned` carrying an extra diagonal stiff enough to hold that
    /// coordinate in place.
    ///
    /// This is not the pin the walk applies -- that one is a Schur row
    /// on top of the factored system, and it is exact. This is the
    /// *operator* that pin is applied to, for the case where the
    /// released system on its own has no inverse for a Schur
    /// complement to be built from: releasing a bound takes its
    /// `Sigma` off the diagonal, and on a model with no curvature two
    /// released variables sharing a constraint are left with linearly
    /// dependent stationarity rows (gh#930).
    ///
    /// Adding the diagonal back regularizes exactly those rows, and
    /// costs nothing in accuracy, because the Schur pin then holds the
    /// same coordinates at zero: `Eᵀw = 0` annihilates the term that
    /// was added, so the pinned system solved is the released one
    /// after all. The diagonal has to be *reachable* -- large enough
    /// that the regularized operator is invertible, small enough that
    /// the row's own couplings survive it, which is the gh#737
    /// ceiling.
    ///
    /// `false` by default, which leaves the caller reporting the
    /// Schur pin's failure.
    fn solve_released_pinned(
        &self,
        _released: &[usize],
        _pinned: &[usize],
        _rhs: &[Number],
        _lhs: &mut [Number],
    ) -> bool {
        false
    }

    /// Whether [`Self::solve_released`] is implemented.
    fn supports_release(&self) -> bool {
        false
    }

    /// Write `rhs - K lhs` for the system [`Self::solve_released`] solves
    /// with the same `released`, every one of them zero in `lhs`. Rows the
    /// engine does not measure are zero in `out`; the constraint rows have
    /// to be among the measured ones.
    ///
    /// A factor is that of a matrix a little off from `K`, by rounding or by
    /// a regularization, and what that leaves of an entry that is exactly
    /// zero is the same every time it is asked. One more pass takes it down
    /// by orders of magnitude and leaves an entry that is there alone, which
    /// is how the two are told apart.
    ///
    /// `false` by default, for an engine whose entries are not to be told
    /// apart this way.
    fn residual(
        &self,
        _released: &[usize],
        _rhs: &[Number],
        _lhs: &[Number],
        _out: &mut [Number],
    ) -> bool {
        false
    }
}

/// A borrowed engine is an engine, so the calculations that hold one by
/// value, such as [`crate::sens_app::SensApplication`], take a reference to
/// an engine the caller keeps. Every method forwards, the defaulted ones
/// included, so a reference never answers with a default its engine
/// overrides.
impl<B: SensBacksolver + ?Sized> SensBacksolver for &B {
    fn dim(&self) -> usize {
        (**self).dim()
    }
    fn solve(&self, rhs: &[Number], lhs: &mut [Number]) -> bool {
        (**self).solve(rhs, lhs)
    }
    fn solve_many(&self, rhs: &[Number], lhs: &mut [Number], n_rhs: usize) -> bool {
        (**self).solve_many(rhs, lhs, n_rhs)
    }
    fn natural_units_factor(&self) -> Option<&[Number]> {
        (**self).natural_units_factor()
    }
    fn bound_rows(&self) -> Option<&[BoundRow]> {
        (**self).bound_rows()
    }
    fn solve_released(&self, released: &[usize], rhs: &[Number], lhs: &mut [Number]) -> bool {
        (**self).solve_released(released, rhs, lhs)
    }
    fn solve_released_step(&self, released: &[usize], rhs: &[Number], lhs: &mut [Number]) -> bool {
        (**self).solve_released_step(released, rhs, lhs)
    }
    fn solve_released_pinned(
        &self,
        released: &[usize],
        pinned: &[usize],
        rhs: &[Number],
        lhs: &mut [Number],
    ) -> bool {
        (**self).solve_released_pinned(released, pinned, rhs, lhs)
    }
    fn supports_release(&self) -> bool {
        (**self).supports_release()
    }
    fn residual(
        &self,
        released: &[usize],
        rhs: &[Number],
        lhs: &[Number],
        out: &mut [Number],
    ) -> bool {
        (**self).residual(released, rhs, lhs, out)
    }
}

/// One bound-multiplier row of the compound KKT vector, resolved to
/// the primal quantity it constrains.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoundRow {
    /// Row of the compound KKT vector holding the multiplier.
    pub row: usize,
    /// **Primal KKT row** of the quantity that bound constrains: a
    /// row of the `x` block for a variable bound (`z_l` / `z_u`), and
    /// a row of the `s` block for a constraint's limit (`v_l` /
    /// `v_u`), which bounds the slack rather than a variable.
    ///
    /// The field is named for the case it had when only variable
    /// bounds were reported, and below `dims[0]` the two spaces
    /// coincide, so a var-x reader that never sees a slack row is
    /// still correct. That is not an accident to rely on quietly:
    /// **a consumer that indexes a var-x-length vector with this must
    /// first check `var_row < dims[0]`**, because a slack row's value
    /// is a valid index into nothing. `Solver::weakly_active_bounds`
    /// and `step_along_path`'s base-activity table both carry that
    /// check explicitly.
    pub var_row: usize,
    /// `true` for a lower bound (`z_l` / `v_l`), `false` for an upper
    /// (`z_u` / `v_u`). The primal row carries the two with opposite
    /// signs.
    pub lower: bool,
}

/// Synthetic dense-LU backsolver. Used in this crate's tests to
/// validate the sensitivity math against known-good linear-algebra
/// answers without standing up the full pounce IPM. Phase B.2 ships
/// a real `pounce-algorithm`-backed implementation; this stays for
/// regression tests and as a reference for the trait contract.
///
/// Stores a row-major `n × n` matrix and reuses an in-place
/// Gaussian-elimination LU factor with partial pivoting. Numerical
/// stability is fine for the small problem sizes the unit tests
/// exercise (n ≤ 16).
#[derive(Debug, Clone)]
pub struct DenseLuBacksolver {
    n: usize,
    /// Factored `K` in row-major order: contains `L` (unit lower)
    /// and `U` (upper) packed in-place per Doolittle.
    lu: Vec<Number>,
    /// Row-permutation order: row `piv[i]` of the original `K`
    /// ended up in row `i` of the factor.
    piv: Vec<usize>,
}

impl DenseLuBacksolver {
    /// Build from a row-major `n × n` matrix. Returns `Err(())` if
    /// the matrix is exactly singular at LU time (zero pivot after
    /// pivoting).
    pub fn from_dense(n: usize, a_row_major: &[Number]) -> Result<Self, ()> {
        if a_row_major.len() != n * n {
            return Err(());
        }
        let mut lu = a_row_major.to_vec();
        let mut piv: Vec<usize> = (0..n).collect();
        for k in 0..n {
            // Partial pivot: find row with largest |lu[r,k]| for r >= k.
            let mut best = k;
            let mut best_mag = lu[k * n + k].abs();
            for r in (k + 1)..n {
                let mag = lu[r * n + k].abs();
                if mag > best_mag {
                    best = r;
                    best_mag = mag;
                }
            }
            if best_mag == 0.0 {
                return Err(());
            }
            if best != k {
                piv.swap(k, best);
                for j in 0..n {
                    let tmp = lu[k * n + j];
                    lu[k * n + j] = lu[best * n + j];
                    lu[best * n + j] = tmp;
                }
            }
            // Eliminate below pivot.
            let inv_p = 1.0 / lu[k * n + k];
            for r in (k + 1)..n {
                let m = lu[r * n + k] * inv_p;
                lu[r * n + k] = m;
                for j in (k + 1)..n {
                    let upd = lu[k * n + j];
                    lu[r * n + j] -= m * upd;
                }
            }
        }
        Ok(Self { n, lu, piv })
    }
}

impl SensBacksolver for DenseLuBacksolver {
    fn dim(&self) -> usize {
        self.n
    }

    fn solve(&self, rhs: &[Number], lhs: &mut [Number]) -> bool {
        if rhs.len() != self.n || lhs.len() != self.n {
            return false;
        }
        // Apply row permutation first.
        for i in 0..self.n {
            lhs[i] = rhs[self.piv[i]];
        }
        // Forward solve: L · y = P · rhs (L unit lower in `lu`).
        for i in 0..self.n {
            let mut s = lhs[i];
            for j in 0..i {
                s -= self.lu[i * self.n + j] * lhs[j];
            }
            lhs[i] = s;
        }
        // Back solve: U · x = y.
        for i in (0..self.n).rev() {
            let mut s = lhs[i];
            for j in (i + 1)..self.n {
                s -= self.lu[i * self.n + j] * lhs[j];
            }
            let p = self.lu[i * self.n + i];
            if p == 0.0 {
                return false;
            }
            lhs[i] = s / p;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Solve the small symmetric system `A x = b`:
    ///   2 -1  0 | 1
    ///  -1  2 -1 | 0
    ///   0 -1  2 | 0
    /// Closed-form: x = (3/4, 1/2, 1/4).
    #[test]
    fn dense_lu_solves_3x3_symmetric() {
        #[rustfmt::skip]
        let a = vec![
             2.0, -1.0,  0.0,
            -1.0,  2.0, -1.0,
             0.0, -1.0,  2.0,
        ];
        let solver = DenseLuBacksolver::from_dense(3, &a).expect("factor");
        let b = [1.0, 0.0, 0.0];
        let mut x = [0.0; 3];
        assert!(solver.solve(&b, &mut x));
        assert!((x[0] - 0.75).abs() < 1e-12, "x[0] = {}", x[0]);
        assert!((x[1] - 0.50).abs() < 1e-12, "x[1] = {}", x[1]);
        assert!((x[2] - 0.25).abs() < 1e-12, "x[2] = {}", x[2]);
    }

    /// Pivoting check: a matrix whose first pivot is zero (must swap
    /// rows). Direct closed-form: A x = b for
    ///   0  1  | 2     →  x = (2, 1) after swap
    ///   1  0  | 1
    #[test]
    fn dense_lu_handles_zero_first_pivot() {
        let a = vec![0.0, 1.0, 1.0, 0.0];
        let solver = DenseLuBacksolver::from_dense(2, &a).expect("factor");
        let b = [2.0, 1.0];
        let mut x = [0.0; 2];
        assert!(solver.solve(&b, &mut x));
        assert!((x[0] - 1.0).abs() < 1e-12, "x[0] = {}", x[0]);
        assert!((x[1] - 2.0).abs() < 1e-12, "x[1] = {}", x[1]);
    }

    #[test]
    fn dense_lu_rejects_singular_matrix() {
        // Rank-deficient: rows are linearly dependent.
        let a = vec![1.0, 2.0, 2.0, 4.0];
        assert!(DenseLuBacksolver::from_dense(2, &a).is_err());
    }

    #[test]
    fn solve_rejects_wrong_dim() {
        let a = vec![1.0, 0.0, 0.0, 1.0];
        let s = DenseLuBacksolver::from_dense(2, &a).expect("ok");
        let b = [1.0];
        let mut x = [0.0; 2];
        assert!(!s.solve(&b, &mut x));
    }
}
