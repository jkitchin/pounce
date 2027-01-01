//! Holding the parametric sensitivity step inside the variable bounds.
//!
//! Mirrors upstream
//! [`SensStdStepCalculator::BoundCheck`](https://github.com/coin-or/Ipopt/blob/master/contrib/sIPOPT/src/SensStdStepCalc.cpp),
//! which is what `sens_boundcheck` turns on.
//!
//! A step can point outside the box. Clipping the offending coordinate
//! back to its bound is cheap, but it leaves every other coordinate at
//! its linear-predictor value, so the result satisfies the bounds and
//! no longer satisfies the constraints. On upstream's own parametric
//! example that costs an order of magnitude against a full re-solve.
//!
//! [`refine_step_onto_bounds`] instead adds a row pinning the offending
//! coordinate at its bound and re-solves, so the others move with it.
//! [`worst_violation`] picks which coordinate that is and
//! [`expand_bounds`] puts the bounds in a form both can read.
//!
//! # Both halves, and why each matters
//!
//! Upstream's fix-relax is two cases (Pirnay, Lopez-Negrete and Biegler
//! 2012, section 2.5), and the name refers to both. Its equation 17
//! pins a variable the step carries past a bound, activating it. Its
//! equation 18 sets a bound multiplier to zero when the step drives it
//! negative, deactivating that bound so the variable can move.
//!
//! They fail differently. Without the pin, a crossing variable is
//! clamped and every other one keeps a value computed as though it had
//! not been. Without the release, a variable sitting on a bound stays
//! there however hard the perturbation pulls it off, because the linear
//! step preserves complementarity. Measured against sIPOPT on a model
//! whose bound wants to release, that second case is the difference
//! between returning 0.0 and 1.667.
//!
//! Both are solved the same way: add the row, re-solve the augmented
//! system through the Schur complement over the added rows, which is
//! what the paper's equations 19 through 22 describe.

use crate::schur_data::IndexSchurData;
use pounce_common::types::{Index, Number};
use pounce_linalg::Vector;
use pounce_linalg::expansion_matrix::ExpansionMatrix;
use std::rc::Rc;

/// Expand the compressed bound vectors into full var-x arrays, with
/// infinities where a variable has no bound on that side.
///
/// The compressed form pairs an [`ExpansionMatrix`] with a dense vector
/// holding only the bounded slots. Reading it repeatedly means holding
/// a borrow of the NLP, which a caller that also re-solves cannot do,
/// so this copies once.
pub fn expand_bounds(
    n_x: usize,
    px_l: &Rc<dyn pounce_linalg::Matrix>,
    px_u: &Rc<dyn pounce_linalg::Matrix>,
    x_l: &dyn Vector,
    x_u: &dyn Vector,
) -> (Vec<Number>, Vec<Number>) {
    let mut lo = vec![Number::NEG_INFINITY; n_x];
    let mut hi = vec![Number::INFINITY; n_x];
    for (pm, src, dst) in [(px_l, x_l, &mut lo), (px_u, x_u, &mut hi)] {
        let Some(em) = pm.as_any().downcast_ref::<ExpansionMatrix>() else {
            continue;
        };
        let vals = compressed_values(src);
        for (ci, &full_pos) in em.expanded_pos_indices().iter().enumerate() {
            let i = full_pos as usize;
            if let (true, Some(&v)) = (i < n_x, vals.get(ci)) {
                dst[i] = v;
            }
        }
    }
    (lo, hi)
}

/// Every coordinate whose predicted value leaves its bound, as
/// `(index, the bound it leaves, how far past it)`, worst first.
///
/// This is the half of the bound check that fix-relax keeps. The clamp
/// above answers "put it back", which loses the other coordinates; the
/// refinement needs "which ones, and where do they belong", and then
/// re-solves with those coordinates pinned so the rest respond.
///
/// Upstream's `BoundCheck` collects the whole list in one sweep and
/// its caller pins all of it before re-solving, which is what makes
/// the loop terminate on its own rather than on a pass budget: pinning
/// the single worst one per pass needs as many passes as there are
/// crossings, so on a model with more crossings than passes the budget
/// decides the answer (gh#732).
///
/// The list is ordered by overshoot rather than by index so the pins do
/// not depend on how the model was written, and ties keep index order.
/// `skip` names coordinates already pinned by an earlier pass, which
/// sit ON their bound and would otherwise be picked again.
pub fn bound_violations(
    x_curr: &[Number],
    dx: &[Number],
    lo: &[Number],
    hi: &[Number],
    eps: Number,
    skip: &[usize],
) -> Vec<(usize, Number, Number)> {
    let mut out: Vec<(usize, Number, Number)> = Vec::new();
    for i in 0..x_curr.len().min(dx.len()) {
        if skip.contains(&i) {
            continue;
        }
        let trial = x_curr[i] + dx[i];
        let (bound, over) = if trial < lo[i] {
            (lo[i], lo[i] - trial)
        } else if trial > hi[i] {
            (hi[i], trial - hi[i])
        } else {
            continue;
        };
        if over > eps {
            out.push((i, bound, over));
        }
    }
    // stable, so equal overshoots keep index order
    out.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
    out
}

/// The coordinate whose predicted value leaves its bound by the most,
/// as `(index, the bound it leaves)`. The head of
/// [`bound_violations`].
pub fn worst_violation(
    x_curr: &[Number],
    dx: &[Number],
    lo: &[Number],
    hi: &[Number],
    eps: Number,
    skip: &[usize],
) -> Option<(usize, Number)> {
    bound_violations(x_curr, dx, lo, hi, eps, skip)
        .first()
        .map(|&(i, bound, _)| (i, bound))
}

/// Extract dense values from a `dyn Vector` that wraps a `DenseVector`.
/// Returns an empty vector when the downcast fails (and the bound
/// vector is just treated as having no entries — the boundcheck then
/// silently no-ops, matching upstream's behavior when bounds aren't
/// represented as DenseVectors).
fn compressed_values(v: &dyn Vector) -> Vec<Number> {
    use pounce_linalg::dense_vector::DenseVector;
    match v.as_any().downcast_ref::<DenseVector>() {
        // `expanded_values` (not `values`) so a homogeneous bound
        // vector — e.g. every lower bound 0 — materializes its scalar
        // instead of tripping `DenseVector::values`'s
        // `!homogeneous` debug_assert (L16).
        Some(dv) => dv.expanded_values(),
        None => Vec::new(),
    }
}

// Quieter index-typed signature helper for callers that pass usize-
// dimensioned slices but receive Index-counted bound dimensions.
#[doc(hidden)]
pub fn _index_to_usize(i: Index) -> usize {
    i as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    use pounce_linalg::Vector;
    use pounce_linalg::dense_vector::{DenseVector, DenseVectorSpace};
    use pounce_linalg::expansion_matrix::{ExpansionMatrix, ExpansionMatrixSpace};

    fn make_dv(values: &[Number]) -> DenseVector {
        let space = DenseVectorSpace::new(values.len() as Index);
        let mut dv = DenseVector::new(space);
        dv.values_mut().copy_from_slice(values);
        dv
    }

    /// A homogeneous DenseVector of length `dim`, every entry `scalar`.
    /// Built via `Vector::set`, which puts the vector in homogeneous
    /// representation (no materialized storage) — the state under which
    /// `DenseVector::values()` debug_asserts.
    fn make_homogeneous_dv(dim: Index, scalar: Number) -> DenseVector {
        let space = DenseVectorSpace::new(dim);
        let mut dv = DenseVector::new(space);
        dv.set(scalar);
        assert!(dv.is_homogeneous());
        dv
    }

    /// `(px, compressed)` for a bound present on the given positions.
    fn expansion(n: Index, positions: &[Index]) -> Rc<dyn pounce_linalg::Matrix> {
        let space = ExpansionMatrixSpace::new(n, positions.len() as Index, positions, 0);
        Rc::new(ExpansionMatrix::new(space)) as Rc<dyn pounce_linalg::Matrix>
    }

    #[test]
    fn expand_bounds_puts_infinity_where_a_bound_is_absent() {
        // only x1 has a lower bound, only x2 an upper one
        let (lo, hi) = expand_bounds(
            3,
            &expansion(3, &[1]),
            &expansion(3, &[2]),
            &make_dv(&[-2.0]),
            &make_dv(&[7.0]),
        );
        assert_eq!(lo, vec![Number::NEG_INFINITY, -2.0, Number::NEG_INFINITY]);
        assert_eq!(hi, vec![Number::INFINITY, Number::INFINITY, 7.0]);
    }

    #[test]
    fn expand_bounds_materializes_a_homogeneous_vector() {
        // every lower bound 0, stored as a scalar rather than an array
        let (lo, _) = expand_bounds(
            2,
            &expansion(2, &[0, 1]),
            &expansion(2, &[]),
            &make_homogeneous_dv(2, 0.0),
            &make_dv(&[]),
        );
        assert_eq!(lo, vec![0.0, 0.0]);
    }

    #[test]
    fn worst_violation_takes_the_largest_overshoot_not_the_first() {
        let x = [0.5, 0.5, 0.5];
        let dx = [-0.6, -2.0, -0.7];
        let lo = [0.0, 0.0, 0.0];
        let hi = [10.0, 10.0, 10.0];
        // x1 is out by 1.5, x0 by 0.1, x2 by 0.2
        let (i, bound) = worst_violation(&x, &dx, &lo, &hi, 1e-9, &[]).unwrap();
        assert_eq!(i, 1);
        assert_eq!(bound, 0.0);
    }

    #[test]
    fn worst_violation_skips_what_is_already_pinned() {
        let x = [0.5, 0.5];
        let dx = [-0.6, -2.0];
        let lo = [0.0, 0.0];
        let hi = [10.0, 10.0];
        let (i, _) = worst_violation(&x, &dx, &lo, &hi, 1e-9, &[1]).unwrap();
        assert_eq!(i, 0, "the worst one is pinned, so the next is taken");
    }

    #[test]
    fn worst_violation_reports_an_upper_bound_too() {
        let x = [0.5];
        let dx = [3.0];
        let (i, bound) = worst_violation(&x, &dx, &[0.0], &[1.0], 1e-9, &[]).unwrap();
        assert_eq!((i, bound), (0, 1.0));
    }

    #[test]
    fn worst_violation_is_none_inside_the_bounds_and_within_eps() {
        let x = [0.5];
        assert!(worst_violation(&x, &[0.1], &[0.0], &[1.0], 1e-9, &[]).is_none());
        // just outside, but under the tolerance
        assert!(worst_violation(&x, &[0.5 + 1e-12], &[0.0], &[1.0], 1e-9, &[]).is_none());
    }

    #[test]
    fn bound_violations_returns_every_crossing_worst_first() {
        let x = [0.5, 0.5, 0.5, 0.5];
        let dx = [-0.6, -2.0, -0.7, 0.1];
        let lo = [0.0; 4];
        let hi = [10.0; 4];
        let v = bound_violations(&x, &dx, &lo, &hi, 1e-9, &[]);
        // x3 stays inside; the other three are out by 0.1, 1.5 and 0.2
        assert_eq!(
            v.iter().map(|&(i, _, _)| i).collect::<Vec<_>>(),
            vec![1, 2, 0],
            "the whole list, ordered by overshoot",
        );
        assert_eq!(v[0].1, 0.0, "and each carries the bound it left");
    }

    #[test]
    fn bound_violations_leaves_out_what_is_already_pinned() {
        let x = [0.5, 0.5];
        let dx = [-0.6, -2.0];
        let v = bound_violations(&x, &dx, &[0.0, 0.0], &[10.0, 10.0], 1e-9, &[1]);
        assert_eq!(v.len(), 1);
        assert_eq!(v[0].0, 0, "the pinned coordinate is not offered again");
    }

    /// `K` for a two-row system where holding row 0 drags row 1 by
    /// `lever`: solving `K y = e0` gives `y = (1, -lever)`.
    fn lever_backsolver(lever: Number) -> crate::backsolver::DenseLuBacksolver {
        crate::backsolver::DenseLuBacksolver::from_dense(2, &[1.0, 0.0, lever, 1.0])
            .expect("nonsingular")
    }

    #[test]
    fn a_refinement_that_ends_further_out_returns_the_unrefined_step() {
        // Row 0 is 0.1 below its bound, and the pin that repairs it
        // throws row 1 a thousand times further out than that. The pass
        // limit stops the loop before it can pin row 1 as well, so what
        // it has to return is worse than what it started from —
        // gh#732's "return the unrefined step" guard, which the pin's
        // own achievement check cannot see, since row 0 lands exactly
        // where it was asked to.
        let bs = lever_backsolver(1000.0);
        let dx_plain = [-0.1, 0.0];
        let (dx, rows, stop) = refine_step_onto_bounds(
            &bs,
            &dx_plain,
            &[0.0, 0.0],
            &[0.0, -1e-3],
            &[Number::INFINITY, 1e-3],
            &[],
            &[0.0, 0.0],
            1e-9,
            1e-9,
            1,
        )
        .expect("refinement");
        assert_eq!(stop, RefineStop::WorseThanPlain);
        assert!(rows.is_empty(), "nothing is reported as constrained");
        assert_eq!(dx, dx_plain.to_vec(), "the unrefined step comes back");
    }

    #[test]
    fn a_pass_whose_correction_is_out_of_scale_is_refused() {
        // The same shape with the lever at 1e10: the pin is achieved to
        // the last digit and the correction is 1e9 times the step it
        // corrects, which is a near-singular solve rather than a
        // repair. A check that reads only the pinned row accepts it.
        let bs = lever_backsolver(1e10);
        let dx_plain = [-0.1, 0.0];
        let (dx, rows, stop) = refine_step_onto_bounds(
            &bs,
            &dx_plain,
            &[0.0, 0.0],
            &[0.0, Number::NEG_INFINITY],
            &[Number::INFINITY, Number::INFINITY],
            &[],
            &[0.0, 0.0],
            1e-9,
            1e-9,
            8,
        )
        .expect("refinement");
        assert_eq!(stop, RefineStop::DegreesOfFreedom);
        assert!(
            rows.is_empty(),
            "the pass was refused, so nothing is pinned"
        );
        assert_eq!(dx, dx_plain.to_vec());
    }

    /// A backsolver whose release half is scripted: the plain solves go
    /// through a `DenseLuBacksolver`, `solve_released_step` answers
    /// from `steps` keyed by how many rows are released — a missing
    /// entry is a factorization that failed — and every call to it is
    /// counted.
    #[derive(Clone)]
    struct ScriptedRelease {
        base: crate::backsolver::DenseLuBacksolver,
        rows: Vec<crate::backsolver::BoundRow>,
        steps: std::collections::BTreeMap<usize, Vec<Number>>,
        calls: Rc<std::cell::Cell<usize>>,
    }

    impl crate::backsolver::SensBacksolver for ScriptedRelease {
        fn dim(&self) -> usize {
            self.base.dim()
        }
        fn solve(&self, rhs: &[Number], lhs: &mut [Number]) -> bool {
            self.base.solve(rhs, lhs)
        }
        fn bound_rows(&self) -> Option<&[crate::backsolver::BoundRow]> {
            Some(&self.rows)
        }
        fn supports_release(&self) -> bool {
            true
        }
        fn solve_released(&self, _released: &[usize], rhs: &[Number], lhs: &mut [Number]) -> bool {
            self.base.solve(rhs, lhs)
        }
        fn solve_released_step(
            &self,
            released: &[usize],
            _rhs: &[Number],
            lhs: &mut [Number],
        ) -> bool {
            self.calls.set(self.calls.get() + 1);
            match self.steps.get(&released.len()) {
                Some(s) => {
                    lhs.copy_from_slice(s);
                    true
                }
                None => false,
            }
        }
    }

    /// `min x^2/2 + x` over `x >= 0`, held at its bound with a multiplier
    /// of 1, and the row of a released multiplier as an interior-point
    /// factor gives it: `-(z/s) dx`.
    #[derive(Clone)]
    struct OneBound([crate::backsolver::BoundRow; 1]);

    impl crate::backsolver::SensBacksolver for OneBound {
        fn dim(&self) -> usize {
            2
        }
        fn solve(&self, rhs: &[Number], lhs: &mut [Number]) -> bool {
            lhs.copy_from_slice(&[0.0, -rhs[0]]);
            true
        }
        fn bound_rows(&self) -> Option<&[crate::backsolver::BoundRow]> {
            Some(&self.0)
        }
        fn supports_release(&self) -> bool {
            true
        }
        fn solve_released(&self, _released: &[usize], rhs: &[Number], lhs: &mut [Number]) -> bool {
            lhs.copy_from_slice(&[rhs[0], -1e10 * rhs[0]]);
            true
        }
    }

    #[test]
    fn a_bound_the_walk_releases_ends_with_no_multiplier() {
        let bs = OneBound([crate::backsolver::BoundRow {
            row: 1,
            var_row: 0,
            lower: true,
        }]);
        let held = [BoundMultiplier { row: 1, base: 1.0 }];
        let inf = Number::INFINITY;
        let (step, segments) = step_along_path(
            &bs,
            &[2.0, 0.0],
            &[0.0],
            &[0.0],
            &[inf],
            &held,
            8,
            &[],
            &[],
            &[],
            1e-9,
        )
        .expect("a step");
        assert_eq!(segments.len(), 1, "{segments:?}");
        assert!((segments[0].at - 0.5).abs() < 1e-12 && !segments[0].pinned);
        assert!((step[0] - 1.0).abs() < 1e-12, "{step:?}");
        assert!((step[1] + 1.0).abs() < 1e-12, "{step:?}");
    }

    /// `n × n` identity with `lever` at `(1, 0)`, so solving `K y = e0`
    /// gives `y = (1, -lever, 0, …)`: pinning row 0 drags row 1.
    fn lever_matrix(n: usize, lever: Number) -> Vec<Number> {
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            a[i * n + i] = 1.0;
        }
        a[n] = lever;
        a
    }

    #[test]
    fn a_release_batch_that_makes_the_step_worse_backs_off_to_one() {
        // Two multipliers are negative. Releasing both takes x0 five
        // below its lower bound; releasing the one that reached zero
        // first alone settles. The batch has to earn its place the way the pin
        // batch does — without that, the CSTR of notebook 36 released
        // 56 bounds where 41 were right and the step came back worse
        // than not refining at all (gh#734 review).
        //
        // The second multiplier belongs to a variable in units `c` times
        // larger. At `c = 10` it ends at -5 and is the more negative of the
        // two, and it still reached zero later (gh#1450).
        for c in [1.0, 10.0] {
            let calls = Rc::new(std::cell::Cell::new(0));
            let bs = ScriptedRelease {
                base: crate::backsolver::DenseLuBacksolver::from_dense(4, &lever_matrix(4, 0.0))
                    .expect("nonsingular"),
                rows: vec![
                    crate::backsolver::BoundRow {
                        row: 2,
                        var_row: 0,
                        lower: true,
                    },
                    crate::backsolver::BoundRow {
                        row: 3,
                        var_row: 1,
                        lower: true,
                    },
                ],
                steps: [
                    (2usize, vec![-5.0, 0.0, 0.0, 0.0]),
                    (1usize, vec![0.0, 0.0, 0.0, 0.0]),
                ]
                .into_iter()
                .collect(),
                calls: Rc::clone(&calls),
            };
            let mults = [
                BoundMultiplier { row: 2, base: 1.0 },
                BoundMultiplier { row: 3, base: c },
            ];
            // z2 = 1 - 2 = -1 and z3 = c (1 - 1.5) = -c/2, so both want out
            let (dx, rows, stop) = refine_step_onto_bounds(
                &bs,
                &[0.0, 0.0, -2.0, -1.5 * c],
                &[0.0, 0.0],
                &[0.0, 0.0],
                &[Number::INFINITY, Number::INFINITY],
                &mults,
                &[0.0; 4],
                1e-9,
                1e-9,
                8,
            )
            .expect("refinement");
            assert_eq!(rows, vec![2], "the first to reach zero, alone");
            assert_eq!(stop, RefineStop::Settled);
            assert_eq!(dx, vec![0.0, 0.0, -1.0, 0.0], "and its multiplier is zero");
        }
    }

    /// A quadratic in `x` and `w = c · y`, with `y` coupled to `x`. The step
    /// carries `x` one below its bound and leaves `y` where it is, and
    /// putting `x` back moves `y` by a half, which is `c / 2` in `w`. At
    /// `c = 1e6` that is `5e5` times the largest entry of the step, and the
    /// pass costs as much as the perturbation did, no more (gh#1450).
    #[test]
    fn a_healthy_pass_is_not_refused_in_small_units() {
        for c in [1.0, 1e6] {
            let k = [2.0, 1.0 / c, 1.0 / c, 2.0 / (c * c)];
            let bs = crate::backsolver::DenseLuBacksolver::from_dense(2, &k).expect("nonsingular");
            let (dx, rows, stop) = refine_step_onto_bounds(
                &bs,
                &[-1.0, 0.0],
                &[0.0, 0.0],
                &[0.0, Number::NEG_INFINITY],
                &[Number::INFINITY; 2],
                &[],
                // what the step answers, `K · (-1, 0)`
                &[-2.0, -1.0 / c],
                1e-9,
                1e-9,
                8,
            )
            .expect("refinement");
            assert_eq!((rows, stop), (vec![0], RefineStop::Settled), "c = {c:e}");
            assert!(dx[0].abs() < 1e-9, "c = {c:e}: {dx:?}");
            assert!((dx[1] / c + 0.5).abs() < 1e-9, "c = {c:e}: {dx:?}");
        }
    }

    /// A multiplier driven from `1e-12` to `-1e-12` has changed sign as
    /// clearly as one driven from `1` to `-1`. A fixed margin of `1e-9` sees
    /// only the second, and a share of the base value sees both.
    #[test]
    fn a_relative_release_margin_reads_a_multiplier_of_any_size() {
        for size in [1.0, 1e-12] {
            let released = |release: ReleaseMargin| {
                let bs = ScriptedRelease {
                    base: crate::backsolver::DenseLuBacksolver::from_dense(
                        2,
                        &lever_matrix(2, 0.0),
                    )
                    .expect("nonsingular"),
                    rows: vec![crate::backsolver::BoundRow {
                        row: 1,
                        var_row: 0,
                        lower: true,
                    }],
                    steps: [(1usize, vec![0.0, 0.0])].into_iter().collect(),
                    calls: Rc::new(std::cell::Cell::new(0)),
                };
                refine_step_with(
                    &bs,
                    &[0.0, -2.0 * size],
                    &[0.0],
                    &[0.0],
                    &[Number::INFINITY],
                    &[BoundMultiplier { row: 1, base: size }],
                    &[0.0; 2],
                    1e-9,
                    release,
                    8,
                )
                .expect("refinement")
                .1
            };
            assert_eq!(released(ReleaseMargin::OfBase(1e-9)), vec![1], "{size:e}");
            let absolute = released(ReleaseMargin::Absolute(1e-9));
            assert_eq!(absolute.is_empty(), size < 1e-9, "{size:e}: {absolute:?}");
        }
    }

    /// The primal margin and the release threshold are two numbers.
    /// A caller who says ten is on the bound has said nothing about
    /// whether a multiplier at minus one has changed sign, and with one
    /// number a wide `bound_eps` would stop every release on the model.
    #[test]
    fn a_wide_primal_margin_does_not_stop_a_release() {
        let make = || ScriptedRelease {
            base: crate::backsolver::DenseLuBacksolver::from_dense(4, &lever_matrix(4, 0.0))
                .expect("nonsingular"),
            rows: vec![
                crate::backsolver::BoundRow {
                    row: 2,
                    var_row: 0,
                    lower: true,
                },
                crate::backsolver::BoundRow {
                    row: 3,
                    var_row: 1,
                    lower: true,
                },
            ],
            steps: [
                (2usize, vec![-5.0, 0.0, 0.0, 0.0]),
                (1usize, vec![0.0, 0.0, 0.0, 0.0]),
            ]
            .into_iter()
            .collect(),
            calls: Rc::new(std::cell::Cell::new(0)),
        };
        let mults = [
            BoundMultiplier { row: 2, base: 1.0 },
            BoundMultiplier { row: 3, base: 1.0 },
        ];
        // z2 = 1 - 2 = -1 and z3 = -0.5 both want out. A primal margin
        // of ten is wider than anything here, and both releases still
        // happen. Both, rather than the one the sibling test above
        // settles on: the accept guard compares overshoot against the
        // primal margin, and five below a bound is inside ten, so the
        // batch stands. That is the guard reading the caller's margin,
        // which is the one number a caller who widens it has changed.
        let (_, rows, stop) = refine_step_onto_bounds(
            &make(),
            &[0.0, 0.0, -2.0, -1.5],
            &[0.0, 0.0],
            &[0.0, 0.0],
            &[Number::INFINITY, Number::INFINITY],
            &mults,
            &[0.0; 4],
            10.0,
            1e-9,
            8,
        )
        .expect("refinement");
        assert_eq!(rows, vec![2, 3], "the release reads its own threshold");
        assert_eq!(stop, RefineStop::Settled);
        // And the other way: a release threshold of ten is the one
        // thing that stops it, with the primal margin back at its floor.
        let (_, rows, _) = refine_step_onto_bounds(
            &make(),
            &[0.0, 0.0, -2.0, -1.5],
            &[0.0, 0.0],
            &[0.0, 0.0],
            &[Number::INFINITY, Number::INFINITY],
            &mults,
            &[0.0; 4],
            1e-9,
            10.0,
            8,
        )
        .expect("refinement");
        assert!(rows.is_empty(), "nothing is negative past ten");
    }

    #[test]
    fn a_release_the_factorization_refuses_is_not_asked_for_twice() {
        // The one negative multiplier cannot be released at all. The
        // pins carry on without it, and the loop neither asks for that
        // factorization again on every later pass nor reports the pass
        // limit for something no budget reaches.
        let calls = Rc::new(std::cell::Cell::new(0));
        let bs = ScriptedRelease {
            base: crate::backsolver::DenseLuBacksolver::from_dense(4, &lever_matrix(4, 1.0))
                .expect("nonsingular"),
            rows: vec![crate::backsolver::BoundRow {
                row: 2,
                var_row: 0,
                lower: true,
            }],
            // no entry for any size: every released factorization fails
            steps: std::collections::BTreeMap::new(),
            calls: Rc::clone(&calls),
        };
        let mults = [BoundMultiplier { row: 2, base: 1.0 }];
        // x0 is 1.0 below its bound and z2 = 1 - 2 = -1 wants out.
        // Pinning x0 drags x1 to -1, under ITS bound of -0.5, so a
        // second pass follows and would ask for the release again.
        let (_dx, rows, stop) = refine_step_onto_bounds(
            &bs,
            &[-1.0, 0.0, -2.0, 0.0],
            &[0.0, 0.0],
            &[0.0, -0.5],
            &[Number::INFINITY, Number::INFINITY],
            &mults,
            &[0.0; 4],
            1e-9,
            1e-9,
            8,
        )
        .expect("refinement");
        assert_eq!(calls.get(), 1, "asked for once, then barred");
        assert_eq!(
            stop,
            RefineStop::DegreesOfFreedom,
            "a bound that cannot leave the active set is not the pass limit",
        );
        assert_eq!(rows, vec![0, 1], "and the pins it could place still stand");
    }
}

/// A bound multiplier the step can drive negative: where it sits in the
/// compound KKT vector, and its value at the base point.
///
/// A negative multiplier means the bound should no longer be active,
/// which is the second half of upstream's fix-relax (its equation 18).
pub struct BoundMultiplier {
    /// Row of the compound KKT vector holding this multiplier.
    pub row: usize,
    /// Its value at the converged point, read raw off `curr.z_l` /
    /// `curr.z_u`, so in the coordinates the solve ran in rather than
    /// the model's own. [`refine_step_onto_bounds`] converts it with
    /// the backsolver's own `F`, so every caller hands over the same
    /// raw value and none of them needs to know the convention.
    pub base: Number,
}

/// Why [`refine_step_onto_bounds`] stopped.
///
/// Only [`RefineStop::Settled`] says the refinement finished: the
/// violation list emptied, which is the loop's own termination
/// condition. Every other value says the step returned is the last one
/// a pass could achieve, and names what stopped it, so a caller can
/// tell a limit it may raise from one it cannot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefineStop {
    /// Nothing is outside a bound and no bound multiplier is negative.
    Settled,
    /// `max_iter` passes were spent with the list still not empty. A
    /// safety limit rather than a budget: a pass now takes every
    /// violation it can see, so reaching this means the conditions kept
    /// moving and the answer is whatever the last pass reached.
    IterationLimit,
    /// A pass could not be solved or could not be achieved: the
    /// conditions have exhausted the problem's degrees of freedom, and
    /// no step holds them all. No budget helps.
    DegreesOfFreedom,
    /// The refinement ended further outside the bounds than the step it
    /// started from, so the unrefined step was returned and no rows are
    /// reported as constrained.
    WorseThanPlain,
}

impl RefineStop {
    /// A stable short name, for a caller reporting this across a
    /// language boundary.
    pub fn as_str(self) -> &'static str {
        match self {
            RefineStop::Settled => "settled",
            RefineStop::IterationLimit => "iteration_limit",
            RefineStop::DegreesOfFreedom => "degrees_of_freedom",
            RefineStop::WorseThanPlain => "worse_than_plain",
        }
    }
}

/// How far a pass's correction may exceed the step it corrects before
/// the pass is refused. The singular case a dense LU does not report
/// comes back around `1e15`, so this only has to sit above the
/// leverage a real pin can have — moving one coordinate onto its bound
/// can legitimately move another by orders of magnitude more.
///
/// A pass is refused only when it is past this on two measures:
///
/// - The largest entry of the correction against the largest of the step
///   and the pinned distances. The entries carry different units, so one
///   variable measured in units `1e6` times smaller than the others puts a
///   healthy correction past it (gh#1450).
/// - What the pins cost against what the perturbation did, `λ·d` against
///   `r·dx`, with `d` the pinned distances, `λ` the forces that hold them
///   and `r` the right-hand side `dx` answers. Both are in the objective's
///   units whatever the variables are in. On its own it refuses a healthy
///   pass where the perturbation costs nothing to first order, so `r·dx`
///   is near zero.
///
/// Measured on the second: `13.5` and `25.5` on gh#1450's passes, the same
/// at `c = 1e6` and `1e8` where the first reads `9e3` to `2.5e6`; `9.3e15`
/// on the pin past the degrees of freedom in `parametric_cpp.rs`; and
/// `1.9e9` on that file's healthy three-pin pass, where the first reads
/// `4.7`.
const CORRECTION_SCALE_LIMIT: Number = 1e4;

/// How much further outside the bounds the refinement may end than the
/// step it started from before the unrefined step is returned instead.
/// A refinement that leaves a coordinate this much further out has not
/// repaired an active set, whatever it achieved on the rows it pinned.
const WORSE_THAN_PLAIN_FACTOR: Number = 10.0;

/// The refinement's release threshold: how far negative the step has to
/// drive a bound multiplier before its bound is released, from the
/// solve's own `bound_relax_factor`.
///
/// Never a caller's `bound_eps`. That is a primal margin, and a
/// multiplier changing sign is not a primal event — reading one number
/// for both is what let a `bound_eps` of `1e-2` stop every release on a
/// model whose multipliers are of order `1e-3`.
///
/// The floor is `1e-9`, which is also what an unset or unreadable
/// `bound_relax_factor` resolves to, since that is the floor by
/// definition. Three callers reach this: `Solver::bound_context` off the
/// recorded state, and the CLI and `SensSolve` off the options list through
/// `options::release_floor_from_options` — all three in `pounce-sensitivity`,
/// which depends on this crate, so they cannot be intra-doc links from here.
/// One derivation, so they cannot drift on what the solve's own margin
/// is.
///
/// At a barrier solve all three read it as a share of the multiplier the
/// bound had, [`ReleaseMargin::OfBase`].
pub fn release_floor(bound_relax_factor: Number) -> Number {
    bound_relax_factor.abs().max(1e-9)
}

/// How far negative a step has to drive a bound multiplier before its bound
/// is released.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ReleaseMargin {
    /// Below a fixed value, in the model's own units.
    Absolute(Number),
    /// Below this share of the multiplier the bound had at the base point.
    /// A multiplier carries the units of the objective over those of the
    /// variable, so a fixed value stops every release on a model with
    /// multipliers below it, and one variable in other units is enough to
    /// put them there (gh#1450).
    ///
    /// Every multiplier passed with it has to belong to a bound the base
    /// point holds ([`held_multipliers`]). At an inactive bound the base
    /// value is of order `mu`, and the linearized one turns negative
    /// whenever the slack more than doubles.
    OfBase(Number),
}

/// The multipliers of the bounds a converged barrier solve holds, by
/// [`crate::barrier::slack_exponents`], from the multipliers of all of them.
/// `None` when the back-solve behind that fails.
///
/// `multipliers` are in the solve's own coordinates and come back in them.
/// `x_curr`, `lo` and `hi` are in the model's units, over the `x` block or
/// over `x` and `s`, and a bound outside the range they cover is not
/// reported. Which bounds a solve holds does not depend on the model's
/// units, where a multiplier outweighing its slack does.
pub fn held_multipliers<B: crate::backsolver::SensBacksolver + ?Sized>(
    backsolver: &B,
    multipliers: &[BoundMultiplier],
    x_curr: &[Number],
    lo: &[Number],
    hi: &[Number],
) -> Option<Vec<BoundMultiplier>> {
    use crate::barrier::{HELD_EXPONENT, slack_exponents};
    let n_p = x_curr.len().min(lo.len()).min(hi.len());
    let rows: Vec<crate::backsolver::BoundRow> = backsolver
        .bound_rows()
        .unwrap_or_default()
        .iter()
        .filter(|b| b.var_row < n_p)
        .copied()
        .collect();
    let f = backsolver.natural_units_factor();
    let mut base = vec![0.0; backsolver.dim()];
    base[..n_p].copy_from_slice(&x_curr[..n_p]);
    for m in multipliers {
        base[m.row] = m.base * f.map_or(1.0, |f| f[m.row]);
    }
    let exponents = slack_exponents(backsolver, &rows, &base, lo, hi)?;
    let held: std::collections::HashSet<usize> = rows
        .iter()
        .zip(&exponents)
        .filter(|&(_, &t)| t >= HELD_EXPONENT)
        .map(|(b, _)| b.row)
        .collect();
    Some(
        multipliers
            .iter()
            .filter(|m| held.contains(&m.row))
            .map(|m| BoundMultiplier {
                row: m.row,
                base: m.base,
            })
            .collect(),
    )
}

/// The base multipliers in the model's units and the sense in which every
/// one of them is positive, with the factor, `1` or `-1`, that carries a
/// multiplier row of a step into it.
///
/// The model's own multiplier of an active bound is negative when the solve
/// maximized, `obj_scaling_factor < 0`: it multiplies the gradient of an
/// objective that grows where a minimized one falls. Every test on a
/// multiplier here asks how far it is from zero and which way it moves, and
/// each of them is written for a minimization.
fn minimized_multipliers<B: crate::backsolver::SensBacksolver + ?Sized>(
    backsolver: &B,
    multipliers: &[BoundMultiplier],
) -> (Vec<BoundMultiplier>, Number) {
    let f = backsolver.natural_units_factor();
    let factor = |row: usize| f.map_or(1.0, |f| f[row]);
    // The objective's factor is in every one of them. A single negative one
    // is a constraint row the user scaled by a negative number.
    let maximized = !multipliers.is_empty() && multipliers.iter().all(|m| factor(m.row) < 0.0);
    let sense = if maximized { -1.0 } else { 1.0 };
    let list = multipliers
        .iter()
        .map(|m| BoundMultiplier {
            row: m.row,
            base: m.base * factor(m.row) * sense,
        })
        .collect();
    (list, sense)
}

/// Repair the active set the step implies, by pinning and releasing.
///
/// Returns the refined step, the compound rows it constrained, and why
/// it stopped. This is upstream's fix-relax, both cases:
///
/// * a variable the step carries past a bound is pinned AT that bound,
///   which activates it (their equation 17);
/// * a bound multiplier the step drives negative is set to zero, which
///   deactivates that bound and lets the variable move (equation 18).
///
/// Without the second, a variable sitting on a bound at the base point
/// stays there however hard the perturbation pulls it off, because the
/// step holds complementarity. Measured on a model whose bound wants to
/// release, that is the difference between 0.0 and 1.667.
///
/// # One list per pass
///
/// A pass takes EVERY violation it can see — every coordinate outside
/// a bound and every multiplier driven negative — and constrains all of
/// them before re-solving, which is upstream's `BoundCheck` filling one
/// `x_bound_violations_idx` and its caller's `while (bounds_violated)`
/// re-solving over the lot. The loop then ends on its own, when the
/// list comes back empty.
///
/// Where one batch asks for more than the degrees of freedom left can
/// hold, the crossing the step makes first is held alone and the rest are
/// looked at again under it.
///
/// Taking only the worst one per pass, which this did until gh#732,
/// needs as many passes as there are crossings. On a model with more
/// crossings than passes `max_iter` stopped the loop rather than the
/// violations doing it, so the budget picked the answer: on the CSTR of
/// notebook 36 the pin count equalled the budget at every budget tried,
/// and at 100 pins — half that problem's degrees of freedom — the
/// refined step came back 8.6 times worse than the unrefined one.
/// `max_iter` is a safety limit now, and a stop of
/// [`RefineStop::IterationLimit`] is what says it fired.
///
/// Each pass adds its conditions and re-solves the augmented system
/// carrying all of them, against the original factorization, so its
/// correction is measured from the base step rather than the previous
/// pass. Adding successive corrections counts the earlier ones twice.
/// The Schur complement over those rows is what upstream's equations 19
/// through 22 describe. The factorization is never rebuilt for a pin,
/// which is what makes this cheaper than a re-solve; the Schur
/// complement is rebuilt from scratch each pass, so a pass carrying `k`
/// conditions costs one dense `k × k` solve and `k + 1` back-solves.
/// Collecting the list makes `k` the number of crossings rather than
/// the pass index, so the same repair costs passes instead of pins.
///
/// A release is not a Schur row here, unlike upstream, which puts the
/// multiplier's row in the same list as the primal violations. It
/// re-factors with that bound's `sigma` dropped, because an active
/// bound's `sigma = z / s` grows as the solve converges and destroys
/// the released system's information in the converged factor: computing
/// a release from the held factor gets *worse* the better the solve
/// converged, 2e-4 off at `tol = 1e-10` against 7e-9 at `1e-6`. What
/// gh#732 fixes about a release is that the pins now survive it: their
/// right-hand sides are re-measured against the re-solved base instead
/// of the pin set being cleared, which is where that issue's budget
/// table got its discontinuity. A pin batch that cannot be solved
/// leaves the releases of its own pass standing for the same reason —
/// a release repairs the active set on its own terms.
///
/// The release batch backs off the way the pin batch does, and for a
/// sharper reason. A pin adds a condition, so an over-large batch shows
/// up as an augmented system that cannot be solved. A release REMOVES
/// one: every bound taken out is stiffness that is no longer holding
/// its variable, and a batch that takes too many carries variables off
/// bounds they were sitting on, with nothing left to pin them back.
/// That has no failed solve to report it — on notebook 36's CSTR it was
/// 56 releases where 41 were right, and the step came back worse than
/// not refining at all. So a batch of more than one is kept only when
/// the step it produces is no further outside the bounds than the one
/// in hand.
///
/// `multipliers` carry their base values in the solve's own
/// coordinates. They are converted here, once, with the backsolver's
/// [`SensBacksolver::natural_units_factor`], so they agree with the `z`
/// rows of `dx_plain` before either is used.
///
/// # Two margins
///
/// `eps` is the primal margin: how far outside a bound a coordinate has
/// to end to count as having left it, which decides what a pass pins
/// and what the two guards below compare overshoot against.
/// `release_eps` is the dual one: how far negative the step has to
/// drive a bound multiplier before the bound is released. They are two
/// numbers because a caller who widens the primal margin is saying
/// what counts as on the bound, and that says nothing about whether a
/// multiplier at `-5e-3` has changed sign. With one number, a
/// `bound_eps` of `1e-2` would stop every release on a model whose
/// multipliers are of order `1e-3`, and return the wrong active set
/// without saying so.
///
/// The two guards below stay on `eps`, since they compare primal
/// overshoot and a caller who widened the primal margin has said that
/// about overshoot too. The consequence is worth knowing before you
/// widen it: both guards scale with `eps`, so a margin far above the
/// model's own scale takes them out of the picture — at `eps = 10.0`
/// the second reads `worst_over(dx) > 100.0`, and
/// [`RefineStop::WorseThanPlain`] cannot be reached. A margin wide
/// enough to pin nothing is also wide enough to accept any release
/// batch it produces.
///
/// # Two guards, independent of the loop
///
/// A pass is refused when its correction is out of scale with the step
/// it corrects ([`CORRECTION_SCALE_LIMIT`] says how that is read), not
/// only when a pinned row misses its target. Checking
/// the pinned rows alone is what let gh#732's 100 pins each land within
/// `1e-3` of where they were asked to go while the step as a whole came
/// back unusable: hitting the pinned coordinates says nothing about
/// what the correction did to the other 1300.
///
/// And the unrefined step is returned when the refinement ends further
/// outside the bounds than it started, which costs nothing since
/// `dx_plain` is already in scope. Repairing an active set that leaves
/// the box further out than not repairing it at all has failed on its
/// own terms.
pub fn refine_step_onto_bounds<B>(
    backsolver: &B,
    dx_plain: &[Number],
    x_curr: &[Number],
    lo: &[Number],
    hi: &[Number],
    multipliers: &[BoundMultiplier],
    rhs_plain: &[Number],
    eps: Number,
    release_eps: Number,
    max_iter: usize,
) -> Result<(Vec<Number>, Vec<usize>, RefineStop), String>
where
    B: crate::backsolver::SensBacksolver + Clone,
{
    refine_step_with(
        backsolver,
        dx_plain,
        x_curr,
        lo,
        hi,
        multipliers,
        rhs_plain,
        eps,
        ReleaseMargin::Absolute(release_eps),
        max_iter,
    )
}

/// [`refine_step_onto_bounds`] with the release test the caller names.
#[allow(clippy::too_many_arguments)]
pub fn refine_step_with<B>(
    backsolver: &B,
    dx_plain: &[Number],
    x_curr: &[Number],
    lo: &[Number],
    hi: &[Number],
    multipliers: &[BoundMultiplier],
    rhs_plain: &[Number],
    eps: Number,
    release: ReleaseMargin,
    max_iter: usize,
) -> Result<(Vec<Number>, Vec<usize>, RefineStop), String>
where
    B: crate::backsolver::SensBacksolver + Clone,
{
    use crate::sens_app::{SensApplication, SensOptions};

    let n_full = dx_plain.len();
    let mut dx = dx_plain.to_vec();
    // Into the units the step is in, before either is read. `F` is
    // indexed by compound row, the same space `BoundMultiplier::row`
    // lives in.
    let (multipliers, sense) = minimized_multipliers(backsolver, multipliers);
    let multipliers = &multipliers[..];
    let bound_rows = backsolver.bound_rows();
    let can_release = backsolver.supports_release() && rhs_plain.len() == n_full;

    // How far outside its bounds the worst coordinate of a step sits.
    let worst_over = |d: &[Number]| {
        bound_violations(x_curr, d, lo, hi, eps, &[])
            .first()
            .map_or(0.0, |&(_, _, over)| over)
    };

    // Which multiplier rows the step drives negative, the one that reaches
    // zero earliest along the step first, ignoring any already out of the
    // active set and any the factorization has already refused to release.
    // Earliest is most negative as a share of the base value. The raw
    // values carry their variables' units and rank differently in others
    // (gh#1450).
    let releasable = |dx: &[Number], released: &[usize], refused: &[usize]| -> Vec<usize> {
        if !can_release {
            return Vec::new();
        }
        let mut v: Vec<(usize, Number)> = multipliers
            .iter()
            .filter(|m| !released.contains(&m.row) && !refused.contains(&m.row))
            .filter(|m| bound_rows.is_some_and(|br| br.iter().any(|b| b.row == m.row)))
            .map(|m| {
                let below = match release {
                    ReleaseMargin::Absolute(e) => e,
                    ReleaseMargin::OfBase(share) => share * m.base.abs(),
                };
                (m.row, m.base + sense * dx[m.row], below, m.base.abs())
            })
            .filter(|&(_, v, below, _)| v < -below)
            .map(|(row, v, _, base)| (row, v / base))
            .collect();
        v.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        v.into_iter().map(|(r, _)| r).collect()
    };

    // The step under the given conditions, or `None` when the augmented
    // system cannot deliver it. `Err` is reserved for a malformed
    // condition set, which is a caller's bug rather than a refusal.
    let solve_pins = |pins: &[(usize, Number)],
                      released: &[usize],
                      dx_base: &[Number]|
     -> Result<Option<Vec<Number>>, String> {
        if pins.is_empty() {
            return Ok(Some(dx_base.to_vec()));
        }
        let rows: Vec<Index> = pins.iter().map(|&(r, _)| r as Index).collect();
        // Measured from the base step, which moves whenever the
        // released set does, so a pin outlives a release.
        let rhs: Vec<Number> = pins
            .iter()
            .map(|&(r, bound)| (x_curr[r] + dx_base[r]) - bound)
            .collect();
        let signs = vec![1; rows.len()];
        let mk = |r: Vec<Index>| {
            IndexSchurData::from_parts(r, signs.clone()).map_err(|e| format!("{e:?}"))
        };
        let opts = SensOptions {
            run_sens: true,
            ..SensOptions::default()
        };
        // Against the released operator, not the converged one: once a
        // bound is out of the active set, every later condition has to
        // be solved in the system that reflects that.
        let view = ReleasedView {
            base: backsolver.clone(),
            rows: released.to_vec(),
            pinned: Vec::new(),
        };
        let mut pin_app = SensApplication::new(mk(rows.clone())?, view, opts);
        let mut du = vec![0.0; rows.len()];
        let mut corr = vec![0.0; n_full];
        if !pin_app.run_sens_step(&mk(rows)?, &rhs, &mut du, &mut corr) {
            // An exactly singular augmented system, where the two
            // guards below catch the near-singular case.
            return Ok(None);
        }

        // A healthy pass lands its conditions within a few parts per
        // million, so this is not an accuracy check: it is for the
        // singular case, where a dense LU returns a solution around
        // 1e15 rather than reporting it.
        let achieved = pins
            .iter()
            .zip(rhs.iter())
            .all(|(&(r, _), &want)| (corr[r] + want).abs() <= 1e-3 * want.abs().max(1.0));
        if !achieved {
            return Ok(None);
        }
        // Achieving every pinned row says nothing about what the
        // correction did to the rest of the vector (gh#732), so the
        // correction's own size is checked too.
        let inf = |v: &[Number]| v.iter().fold(0.0_f64, |a, b| a.max(b.abs()));
        let scale = inf(dx_base).max(inf(&rhs)).max(1.0);
        if !(inf(&corr) <= CORRECTION_SCALE_LIMIT * scale) {
            // The rows of the bound multipliers are left out: their
            // equations are products, so an entry there times a multiplier
            // is not in the objective's units.
            let products: std::collections::HashSet<usize> = bound_rows
                .unwrap_or_default()
                .iter()
                .map(|b| b.row)
                .collect();
            let base: Number = rhs_plain
                .iter()
                .zip(dx_base)
                .enumerate()
                .filter(|(i, _)| !products.contains(i))
                .map(|(_, (r, d))| r * d)
                .sum();
            let pinning: Number = du.iter().zip(&rhs).map(|(l, d)| l * d).sum();
            if !(pinning.abs() <= CORRECTION_SCALE_LIMIT * base.abs()) {
                return Ok(None);
            }
        }
        Ok(Some(
            dx_base
                .iter()
                .zip(corr.iter())
                .map(|(b, c)| b + c)
                .collect(),
        ))
    };

    // The base step with `set` added to the released bounds, or `None`
    // when the released system cannot be factored.
    let apply_releases = |released: &[usize], set: &[usize]| -> Option<(Vec<usize>, Vec<Number>)> {
        let mut trial = released.to_vec();
        trial.extend_from_slice(set);
        let mut base = vec![0.0; n_full];
        if !backsolver.solve_released_step(&trial, rhs_plain, &mut base) {
            return None;
        }
        // A released bound's multiplier is zero by construction; its
        // own row of the re-solved step is a by-product of the
        // complementarity row the factor still carries.
        for &r in &trial {
            if let Some(m) = multipliers.iter().find(|m| m.row == r) {
                base[r] = -sense * m.base;
            }
        }
        Some((trial, base))
    };

    // (var-x row, the bound it is held at). The right-hand side is
    // re-derived from the base step each pass rather than stored, so a
    // release moves the pins with it instead of clearing them.
    let mut pins: Vec<(usize, Number)> = Vec::new();
    // Multiplier rows taken out of the active set. Unlike a pin these
    // never become a Schur condition: they change the operator, so the
    // step is re-solved against a factorization that does not carry
    // their `sigma` at all.
    let mut released: Vec<usize> = Vec::new();
    // The step corrections are measured from. It moves whenever the
    // released set does, since that is a different system.
    let mut dx_base = dx_plain.to_vec();
    // Bounds whose release the factorization would not deliver. Barred
    // rather than retried: the same factorization would be asked for
    // again every pass until the limit, and the limit is not what
    // stopped it.
    let mut refused_releases: Vec<usize> = Vec::new();
    let mut stop = RefineStop::IterationLimit;

    for _ in 0..max_iter {
        let taken: Vec<usize> = pins.iter().map(|&(r, _)| r).collect();
        let fresh_pins = bound_violations(x_curr, &dx, lo, hi, eps, &taken);
        let fresh_releases = releasable(&dx, &released, &refused_releases);
        if fresh_pins.is_empty() && fresh_releases.is_empty() {
            // A bound whose release was refused is still one the step
            // wants out of the active set. The loop has nothing left to
            // try for it, which is not the same as having settled.
            stop = if releasable(&dx, &released, &[]).is_empty() {
                RefineStop::Settled
            } else {
                RefineStop::DegreesOfFreedom
            };
            break;
        }

        if !fresh_releases.is_empty() {
            // A release is not a condition on the step, it is a
            // different system: re-solve with those bounds' `sigma`
            // gone, and measure the pins from the step that produces.
            //
            // The batch backs off the way the pin batch below does.
            // Taking every negative multiplier at once can release more
            // stiffness than the step wanted: on notebook 36's CSTR, 56
            // releases where 41 were right carried five `v1` intervals
            // off the bound they had been sitting on, with no degrees
            // of freedom left to pin them back (gh#734 review). So the
            // batch is kept only when the step it produces is no
            // further outside the bounds than the one in hand, and
            // otherwise the multiplier that reached zero first goes alone
            // and the next pass re-measures the rest under it.
            let before = worst_over(&dx);
            let mut sets: Vec<&[usize]> = vec![&fresh_releases[..]];
            if fresh_releases.len() > 1 {
                sets.push(&fresh_releases[..1]);
            }
            let mut taken: Option<(Vec<usize>, Vec<Number>, Vec<Number>)> = None;
            for (k, set) in sets.iter().enumerate() {
                let Some((trial, base)) = apply_releases(&released, set) else {
                    continue;
                };
                let Some(step) = solve_pins(&pins, &trial, &base)? else {
                    continue;
                };
                // A single release is the smallest step the loop can
                // take toward a bound that has to leave the active set,
                // so it is taken whether or not it helps: refusing it
                // would leave a negative multiplier with nothing left
                // to do about it. The guard at the end still has the
                // last word on what comes back.
                let alone = k + 1 == sets.len();
                if alone || worst_over(&step) <= before.max(eps) {
                    taken = Some((trial, base, step));
                    break;
                }
            }
            match taken {
                Some((trial, base, step)) => {
                    released = trial;
                    dx_base = base;
                    dx = step;
                }
                None => {
                    // The released system could not be factored, or
                    // could not carry the pins already placed.
                    refused_releases.extend_from_slice(&fresh_releases);
                    if fresh_pins.is_empty() {
                        stop = RefineStop::DegreesOfFreedom;
                        break;
                    }
                }
            }
            if fresh_pins.is_empty() {
                // The release phase already produced this pass's step.
                continue;
            }
        }

        // What the pin batch can undo, snapshotted BELOW the release
        // phase so a release is not among it. Both halves of that
        // matter and they are separable (gh#734 review bisected them):
        // keeping `released` is what leaves the bounds out of the
        // active set at all, and snapshotting `dx` here rather than
        // above is what leaves the STEP the release produced. Roll back
        // only the first and the rows come back while the answer stays
        // the plain step's; roll back both and a sound release is
        // discarded because the pins that came with it did not fit. A
        // release repairs the active set on its own terms.
        let keep_pins = pins.clone();
        let keep_dx = dx.clone();
        pins.extend(fresh_pins.iter().map(|&(i, bound, _)| (i, bound)));
        let mut next = solve_pins(&pins, &released, &dx_base)?;
        if next.is_none() && fresh_pins.len() > 1 {
            // The batch asked for more than the remaining degrees of
            // freedom hold. Keep the crossing the step makes first and let
            // the next pass re-measure the rest under it. First is the
            // largest share of its own movement a coordinate spends past
            // its bound. The largest distance past, which this was until
            // gh#1450, is another coordinate in other units: on the
            // `recycle` fixture it chose the temperature limit in kelvin
            // and the feed limit in kilokelvin, and only one of the two
            // settled.
            let share = |&(i, _, over): &(usize, Number, Number)| over / keep_dx[i].abs();
            let mut first = fresh_pins[0];
            for p in &fresh_pins[1..] {
                if share(p) > share(&first) {
                    first = *p;
                }
            }
            pins.truncate(keep_pins.len());
            pins.push((first.0, first.1));
            next = solve_pins(&pins, &released, &dx_base)?;
        }
        match next {
            Some(step) => dx = step,
            None => {
                pins = keep_pins;
                dx = keep_dx;
                stop = RefineStop::DegreesOfFreedom;
                break;
            }
        }
    }

    // The loop can also run out of passes on the one that settled it,
    // which is not the limit firing. And what is left can be a bound
    // the factorization refused to release, which no budget reaches.
    if stop == RefineStop::IterationLimit {
        let taken: Vec<usize> = pins.iter().map(|&(r, _)| r).collect();
        let pins_left = !bound_violations(x_curr, &dx, lo, hi, eps, &taken).is_empty();
        let rel_left = releasable(&dx, &released, &[]);
        if !pins_left && rel_left.is_empty() {
            stop = RefineStop::Settled;
        } else if !pins_left && rel_left.iter().all(|r| refused_releases.contains(r)) {
            stop = RefineStop::DegreesOfFreedom;
        }
    }

    // Whatever stopped it, a refinement that ends further outside the
    // bounds than the step it started from has failed on its own terms.
    let plain_worst = worst_over(dx_plain);
    if worst_over(&dx) > WORSE_THAN_PLAIN_FACTOR * plain_worst.max(eps) {
        return Ok((dx_plain.to_vec(), Vec::new(), RefineStop::WorseThanPlain));
    }

    let mut out = released.clone();
    out.extend(pins.into_iter().map(|(r, _)| r));
    Ok((dx, out, stop))
}

/// The converged backsolver with a set of bounds out of the active set,
/// so the pin machinery can run against the released system without
/// knowing that is what it is doing.
#[derive(Clone)]
struct ReleasedView<B: crate::backsolver::SensBacksolver + Clone> {
    base: B,
    rows: Vec<usize>,
    /// Primal rows whose diagonal the *operator* stiffens, empty for
    /// the ordinary released view. See
    /// [`crate::backsolver::SensBacksolver::solve_released_pinned`]:
    /// this is not the pin, it is the regularization that lets the pin
    /// be applied at all (gh#930).
    pinned: Vec<usize>,
}

impl<B: crate::backsolver::SensBacksolver + Clone> crate::backsolver::SensBacksolver
    for ReleasedView<B>
{
    fn dim(&self) -> usize {
        self.base.dim()
    }
    fn solve(&self, rhs: &[Number], lhs: &mut [Number]) -> bool {
        if !self.pinned.is_empty() {
            return self
                .base
                .solve_released_pinned(&self.rows, &self.pinned, rhs, lhs);
        }
        // Nothing released is the converged system, so ask for it
        // directly: routing an empty set through `solve_released` asks
        // a backsolver that cannot release for something it does not
        // need to do, and the ones that can already short-circuit it.
        if self.rows.is_empty() {
            return self.base.solve(rhs, lhs);
        }
        self.base.solve_released(&self.rows, rhs, lhs)
    }
    fn natural_units_factor(&self) -> Option<&[Number]> {
        self.base.natural_units_factor()
    }
    fn bound_rows(&self) -> Option<&[crate::backsolver::BoundRow]> {
        self.base.bound_rows()
    }
    fn supports_release(&self) -> bool {
        self.base.supports_release()
    }
    fn solve_released(&self, released: &[usize], rhs: &[Number], lhs: &mut [Number]) -> bool {
        self.base.solve_released(released, rhs, lhs)
    }
    fn solve_released_step(&self, released: &[usize], rhs: &[Number], lhs: &mut [Number]) -> bool {
        self.base.solve_released_step(released, rhs, lhs)
    }
}

/// A bound this far out is the reader's absent-bound sentinel rather
/// than a bound, and a step cannot cross it.
const NO_BOUND_LO: Number = -1e19;
/// Mirror of [`NO_BOUND_LO`].
const NO_BOUND_HI: Number = 1e19;
/// A segment shorter than this has not advanced the path, so the
/// rows changed at its start stay barred from changing back.
const PATH_MIN_SEGMENT: Number = 1e-12;

/// How many times the walk may re-run after finding its own answer
/// outside the box.
///
/// This is not a tuned number. A pass that adds nothing stops the
/// loop, the only rows it can add are entries of the base-activity
/// table, and a row already watched is never added twice -- so the
/// loop cannot run more times than that table has entries, and
/// passing the table's length as the budget makes the exhausted arm
/// unreachable by construction rather than unreached by luck. That
/// matters because the exhausted arm returns an error, and an error
/// on a correct model would be a regression the corpus could not see.
///
/// Measured for the record, by capping this to `.min(1)` and
/// re-running: a budget of **1** clears every Rust test in
/// `pounce-sens-core`, `pounce-sensitivity` and `pounce-py`, both
/// gh#928 files included -- 0 failures. The bound below is therefore
/// slack over that population; it is here so that "the budget ran
/// out" is a statement about the model rather than about this
/// constant.
fn path_box_repair_budget(base_active_rows: usize) -> usize {
    base_active_rows
}

/// One breakpoint the path stopped at.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PathSegment {
    /// Fraction of the perturbation applied when this segment ended,
    /// measured from the base point.
    pub at: Number,
    /// Var-x row of the variable whose bound status changed, whatever
    /// the kind of change. A release is detected on the bound's
    /// multiplier row, but it is recorded here by the variable it
    /// frees, so a caller never needs the multiplier layout to read
    /// the record.
    pub var_row: usize,
    /// `true` when the bound involved is the variable's lower bound.
    pub lower: bool,
    /// `true` when the variable reached the bound and is held there
    /// from this fraction on, `false` when it left it: either a bound
    /// active at the base whose multiplier reached zero, or a hold
    /// this path added earlier whose multiplier crossed zero.
    ///
    /// A weakly active bound can be recorded `true` at a fraction of
    /// essentially zero, and that does not contradict the variable
    /// having been on it at the base point: what the working set
    /// gained there is the HOLD. Undecided, the bound sat in the
    /// factorization as an order-one penalty that does not enforce it
    /// (gh#852).
    pub pinned: bool,
}

/// A variable the path holds at a bound it reached, with the
/// accumulated multiplier on its Schur row. The multiplier starts at
/// zero where the hold is added, exactly the crossing, takes a sign on
/// the segment after, and the hold drops where it crosses zero again,
/// which is the "drop" half of add-and-drop.
#[derive(Clone, Copy, Debug)]
struct PathHold {
    /// Var-x row held.
    row: usize,
    /// `true` when the bound held is the variable's lower bound. The
    /// record reads this, and so does the exchange, which has to know
    /// which sign of `mult` is a multiplier pressing the right way.
    lower: bool,
    /// Accumulated Schur-row multiplier: the force of `K w - E du = r`,
    /// valid while it has the sign of [`Self::inward`].
    mult: Number,
}

impl PathHold {
    /// The sign of the force that keeps a coordinate inside its bound.
    /// `sense` is [`minimized_multipliers`]'s: where the solve maximized, a
    /// positive force moves a coordinate down.
    fn inward(lower: bool, sense: Number) -> Number {
        if lower { sense } else { -sense }
    }
}

/// Apply the perturbation a little at a time, stopping wherever the
/// active set changes.
///
/// [`refine_step_onto_bounds`] decides every condition at the base
/// point. This advances instead: it takes the fraction of the
/// perturbation that reaches the first breakpoint, applies that one
/// change, and continues from there with the remainder under the new
/// active set. The result is piecewise linear in the parameter, which
/// is the exact solution for a QP, whose solution is piecewise affine
/// in the parameter. For an NLP it stays a predictor, because nothing
/// is re-linearized between breakpoints.
///
/// Three kinds of breakpoint end a segment, all ratio tests on
/// quantities the step already carries. A variable strictly inside its
/// bounds reaches one, and is held there. A bound active at the base
/// has its multiplier reach zero, and the variable leaves it. A hold
/// this path added earlier has its multiplier cross zero, and the
/// variable leaves that bound too: the direction changes at every
/// breakpoint, so a bound reached under one direction may stop binding
/// under a later one.
///
/// A bound can also be reached where the working set already decides
/// that coordinate: every degree of freedom is held, so one more hold
/// would be a combination of the ones in place and the system that
/// carries them all has no solution. There the bound goes in and
/// another comes out at the same fraction, the one whose multiplier
/// the new bound's force takes to zero first, and two segments are
/// recorded, or more where a limit is in place twice. When no
/// multiplier can be taken to zero, no point satisfies the bounds past
/// that fraction (under the linearized constraints, for an NLP), and
/// the walk says so with an error.
///
/// Releasing a base-active bound needs no right-hand-side shift,
/// unlike the base-point refinement. The path stops exactly where the
/// multiplier reaches zero, so there is nothing left to drive to zero.
/// Dropping a hold needs no re-factorization at all, since the hold is
/// a Schur row rather than a term in the held factor.
///
/// `weak_rows` names the bound-multiplier rows the activity
/// classifier could not certify as strongly active. Those rows sit in
/// the factorization with an order-one sigma that bends the direction
/// without enforcing the bound, so the walk is allowed to reach one
/// and hold it, releasing the row as it does. Every other base-active
/// bound stays unreachable: its sigma is order `1/mu`, its variable
/// cannot move off the bound, and a Schur hold there would enforce
/// the same bound twice through a near-singular complement.
///
/// Returns the accumulated step and the breakpoints crossed. When
/// `max_iter` segments are used and another change lies before the
/// target, the remainder is taken in one step under the active set
/// reached, since stopping short would answer a perturbation the caller
/// did not ask for. [`walk_path`] returns the fraction where that
/// happened. The segment count does not say it: the count can exceed
/// `max_iter` without the walk having been capped, because a bound the
/// box repair below adds to the watch list brings a breakpoint the caller
/// did not budget for, and extends the cap by one.
#[allow(clippy::too_many_arguments)]
pub fn step_along_path<B>(
    backsolver: &B,
    rhs_plain: &[Number],
    x_curr: &[Number],
    lo: &[Number],
    hi: &[Number],
    multipliers: &[BoundMultiplier],
    max_iter: usize,
    forced_active: &[usize],
    initial_holds: &[(usize, bool)],
    weak_rows: &[usize],
    eps: Number,
) -> Result<(Vec<Number>, Vec<PathSegment>), String>
where
    B: crate::backsolver::SensBacksolver + Clone,
{
    walk_path(
        backsolver,
        rhs_plain,
        x_curr,
        lo,
        hi,
        multipliers,
        max_iter,
        forced_active,
        initial_holds,
        weak_rows,
        eps,
    )
    .map(|w| (w.step, w.segments))
}

/// What [`walk_path`] returns.
#[derive(Clone, Debug)]
pub struct PathWalk {
    /// The accumulated step over the compound KKT vector.
    pub step: Vec<Number>,
    /// The breakpoints crossed.
    pub segments: Vec<PathSegment>,
    /// The fraction of the perturbation applied when the cap stopped the
    /// walk with another active-set change still before the target. The
    /// step past this fraction is one linear step under the active set
    /// reached there. `None` when the walk reached the target.
    pub stopped_at: Option<Number>,
}

/// [`step_along_path`], with the fraction where the cap stopped the walk.
#[allow(clippy::too_many_arguments)]
pub fn walk_path<B>(
    backsolver: &B,
    rhs_plain: &[Number],
    x_curr: &[Number],
    lo: &[Number],
    hi: &[Number],
    multipliers: &[BoundMultiplier],
    max_iter: usize,
    forced_active: &[usize],
    initial_holds: &[(usize, bool)],
    weak_rows: &[usize],
    eps: Number,
) -> Result<PathWalk, String>
where
    B: crate::backsolver::SensBacksolver + Clone,
{
    let n_full = backsolver.dim();
    // The PRIMAL PREFIX, not the `x` block. `bound_context` hands over
    // a box spanning `x` then `s`, which are contiguous in the
    // compound vector, because a limit written as a constraint row is
    // a bound on the slack and has to be watched like any other
    // (gh#928). Everything below indexes the box, the base point and
    // the step by the same primal KKT row, so one length covers all
    // three and the walk needs no second index space.
    let n_p = x_curr.len().min(lo.len()).min(hi.len());
    if rhs_plain.len() != n_full {
        return Err("step_along_path: rhs length is not the KKT dimension".into());
    }
    // The same conversion the refinement makes, for the same reason:
    // these arrive in the solve's coordinates and get compared against
    // the z rows of a step, which are in the model's.
    let (mult_nat, sense) = minimized_multipliers(backsolver, multipliers);
    let bound_rows: Option<Vec<crate::backsolver::BoundRow>> =
        backsolver.bound_rows().map(|b| b.to_vec());
    let can_release = backsolver.supports_release();

    // Which bounds the factorization enforces, decided once. Active
    // means the multiplier dominates the slack. A converged interior
    // point never sits ON a bound: an active bound's slack is order mu
    // over the multiplier, so testing slack against `eps` calls every
    // active bound inactive and the path never releases anything.
    // Complementarity splits the two sides cleanly, z of order one
    // against slack of order mu on the active side and the reverse on
    // the inactive, which is the same split the activity classifier
    // draws.
    //
    // The split is evaluated at the BASE point, which is what makes
    // deciding it here, before the loop, correct rather than a cache:
    // activity of a multiplier row is a property of the factorization,
    // whose sigma for this bound was frozen at the base, and a bound
    // inactive there is represented by a Schur-row hold if the path
    // reaches it, never by its multiplier row. Testing accumulated
    // values instead let a near-bound inactive multiplier drift past
    // its shrinking slack mid-path and "release" a bound that was
    // never held, putting a departure in the record for a variable
    // that was not on that bound.
    //
    // What stays live at every consumer is the released list: a
    // base-active bound whose row has been released is no longer in
    // the factorization, from that fraction on.
    let mut base_active_row: Vec<[Option<usize>; 2]> = vec![[None, None]; n_p];
    if let Some(rows) = bound_rows.as_ref() {
        for br in rows {
            // `var_row` is a primal KKT row, so this is a range check
            // against the box the caller supplied, not a block filter.
            // A caller that hands over an `x`-only box still gets the
            // old behaviour: its constraint-row bounds fall out here.
            if br.var_row >= n_p {
                continue;
            }
            let slack_base = if br.lower {
                x_curr[br.var_row] - lo[br.var_row]
            } else {
                hi[br.var_row] - x_curr[br.var_row]
            };
            if !slack_base.is_finite() {
                continue;
            }
            if (can_release && hi[br.var_row] - lo[br.var_row] <= eps)
                || forced_active.contains(&br.row)
                || mult_nat
                    .iter()
                    .any(|m| m.row == br.row && m.base > slack_base)
            {
                let side = if br.lower { 0 } else { 1 };
                base_active_row[br.var_row][side] = Some(br.row);
            }
        }
    }
    // A coordinate whose bounds are within the box check's margin of each
    // other, as a fixed variable's are, has nowhere to go. It neither
    // leaves a bound nor arrives at one.
    let closed: Vec<bool> = (lo.iter().zip(hi))
        .map(|(l, h)| can_release && h - l <= eps)
        .collect();
    // Further apart than that, and closer than the split can tell, as
    // relaxed bounds are, both read active as well. The far one's
    // multiplier is `mu` over the gap and its slack the gap itself. The
    // spring the factorization has for it is soft, and lets the coordinate
    // out of the box once it has to carry the force of the near one. So
    // that one goes on the watch list below instead.
    let mut soft_rows: Vec<usize> = Vec::new();
    for (sides, closed) in base_active_row.iter_mut().zip(&closed) {
        if let [Some(l), Some(u)] = *sides
            && can_release
            && !closed
        {
            let base = |r| (mult_nat.iter().find(|m| m.row == r)).map_or(0.0, |m| m.base);
            let far = usize::from(base(l) >= base(u));
            soft_rows.extend(sides[far].take());
        }
    }
    let base_active_rows: Vec<usize> = (base_active_row.iter().zip(&closed))
        .filter(|(_, closed)| !**closed)
        .flat_map(|(sides, _)| sides.iter().flatten().copied())
        .collect();

    // The walk owes its caller a point inside the box, and the reach
    // scan above is the only thing that keeps that promise. A bound the
    // factorization enforces only SOFTLY -- sigma of order one rather
    // than order 1/mu -- is skipped by that scan as though it were
    // held, and then holds nothing, so the direction carries the
    // variable straight through it and no breakpoint is recorded
    // (gh#852). `weak_rows` is the caller's list of exactly those
    // bounds, and it is only ever as good as the activity classifier
    // that built it: where the Hessian diagonal falls below the
    // identification floor every bound classifies UNIDENTIFIED,
    // `weakly_active_bounds` returns an empty list, and the scan skips
    // a bound nothing is holding. That is not an exotic model -- it is
    // every LP, and every model whose cost is linear in the coordinate
    // that reaches the bound.
    //
    // So the walk does not rely on being told. It runs, compares its
    // own answer against the box, and treats a base-active bound the
    // answer CROSSED as proof that the factorization did not enforce
    // it -- measured on the result rather than inferred from a
    // curvature that, in this regime, is precisely what cannot be
    // measured. Such a bound joins the watch list and the walk repeats
    // with a breakpoint available there.
    //
    // Seeded from `weak_rows` rather than replacing it. Measured: the
    // box check below rediscovers most of what the seed supplies, but
    // not all -- a stale sigma that damps a coordinate at a later
    // breakpoint is a RATE error, and the coordinate never leaves its
    // box, so there is nothing for a box check to observe. The seed
    // catches what the classifier can name and the check catches what
    // it cannot.
    //
    // The watch list only grows and is bounded by the number of bound
    // rows, so this terminates; the cap is a budget on factorizations,
    // not the termination argument.
    //
    // A re-walk that FAILS is reported, not swallowed. The tempting
    // thing is to keep the answer already in hand, but that answer is
    // out of the box -- being out of the box is why there was a second
    // walk at all -- and handing it back silently is precisely the
    // defect this loop exists to remove. A caller told the repair
    // failed can re-solve; a caller handed a point past a generator's
    // rating with no breakpoint and no error cannot even know to ask.
    //
    // A pass that cannot GROW the list is a different matter and keeps
    // its answer. There the violated coordinate has no base-active
    // bound row on the side it left, so the reach scan was already
    // watching that bound and the walk stopped where it could: the
    // overshoot is some other condition -- an exhausted `max_iter`,
    // most likely -- and not the one this loop claims to fix. Erroring
    // there would change behaviour on a condition the fix has no
    // evidence about.
    let mut setup = WalkSetup {
        rhs_plain,
        x_curr,
        lo,
        hi,
        n_p,
        n_full,
        max_iter,
        mult_nat,
        sense,
        bound_rows,
        can_release,
        base_active_row,
        base_active_rows,
        initial_holds,
        closed,
        eps,
    };
    let mut watch: Vec<usize> = weak_rows.to_vec();
    watch.extend(soft_rows.iter().filter(|r| !weak_rows.contains(r)));
    let seeded = watch.len();
    let budget = path_box_repair_budget(setup.base_active_row.iter().flatten().flatten().count());
    // The factorization lets a coordinate with no room between its bounds
    // give way by a little, and through the constraints that brings another
    // one to its bound early. Where a walk fails, it is made once more with
    // those coordinates held exactly, at the price of a back-solve for each.
    let walk = |setup: &WalkSetup<'_>, watch: &mut Vec<usize>| {
        walk_once(backsolver, setup, watch).or_else(|e| {
            let sides = setup.base_active_row.iter().zip(&setup.closed);
            let held_softly: Vec<usize> = sides
                .filter(|(_, closed)| **closed)
                .flat_map(|(sides, _)| sides.iter().flatten().copied())
                .filter(|r| !watch.contains(r))
                .collect();
            if held_softly.is_empty() {
                return Err(e);
            }
            watch.extend(held_softly);
            walk_once(backsolver, setup, watch)
        })
    };
    let mut best = walk(&setup, &mut watch)?;
    // The segments the caller's `max_iter` budgets are the path's own
    // active-set changes. A row the repair adds to the watch list brings a
    // breakpoint of its own -- the walk reaches that bound and holds it --
    // which the caller never asked for and could not have counted. Charged
    // to the caller's cap, those breakpoints cut the walk short, and a
    // truncated walk takes the rest of the perturbation in one step past
    // every bound it has not reached: notebook 36, case A, made 12 changes
    // inside a cap of 16, the repair added 13 held bounds the answer had
    // leaked past by 8.7e-9 to 2.8e-6, and the re-walk stopped at 16 with
    // v1 at -0.128 against a minimum of 0.167, returned without an error
    // because it was capped. With room it finishes at 25 segments, inside
    // the box, on the pre-repair answer. So each added row extends the
    // cap by one. `max_iter = 0` is the plain linear step by request and
    // stays exactly that.
    let caller_cap = max_iter;
    for _ in 0..budget {
        let mut grew = false;
        for (i, _, _) in bound_violations(
            setup.x_curr,
            &best.step[..setup.n_p],
            setup.lo,
            setup.hi,
            eps,
            &[],
        ) {
            // Which side it left, read off the answer rather than the
            // base point: the base point is ON the bound here, so its
            // slack cannot say which way the walk went.
            let side = usize::from(setup.x_curr[i] + best.step[i] > setup.hi[i]);
            if let Some(r) = setup.base_active_row[i][side]
                && !watch.contains(&r)
            {
                watch.push(r);
                grew = true;
            }
        }
        if !grew {
            break;
        }
        if caller_cap > 0 {
            setup.max_iter = caller_cap + (watch.len() - seeded);
        }
        best = walk(&setup, &mut watch).map_err(|e| {
            format!(
                "step_along_path: the walk left the box and the repair failed \
                 (watching {watch:?}): {e}"
            )
        })?;
    }

    // The walk owes its caller a point inside the box, so an answer
    // still outside one here is wrong however it got there -- the
    // repair ran out of budget, or the crossing was at a bound the
    // base-point split did not call active and so there was no row to
    // add. Returning it is exactly gh#928's own failure mode, a
    // violation with nothing in the record naming it, so say so
    // instead. The budget arm is unreachable by construction (see
    // `path_box_repair_budget`); the no-row-to-add arm is reachable in
    // principle and is not reached by any fixture in the corpus. That
    // is the reason to report rather than to trust them.
    //
    // Except when the caller capped the walk. `max_iter` is a cap on
    // segments, and a walk that spent it stopped early BY REQUEST:
    // `max_iter = 0` is the plain linear step, which is outside the
    // box whenever the bound binds, and was a legal thing to ask for
    // before this repair existed. Measured, not reasoned: on the
    // gh#928 LP reproducer `max_iter = 0` returns a point 1e-2 past
    // the bound, and turning that into an error would blame the
    // repair for the caller's own budget. A truncated walk keeps the
    // old contract; only an untruncated one makes the promise. The cap
    // read here is the extended one: a walk that ran out of segments only
    // because the repair's own breakpoints used them was not capped by
    // the caller.
    if best.stopped_at.is_some() {
        return Ok(best);
    }
    let left = bound_violations(
        setup.x_curr,
        &best.step[..setup.n_p],
        setup.lo,
        setup.hi,
        eps,
        &[],
    );
    if let Some((i, bnd, past)) = left.first() {
        // `i` is a primal KKT row, so it names a variable only while
        // it is inside the `x` block; past that it is a constraint's
        // own slack. Saying which costs nothing and saves the reader
        // from reading a slack index as a variable index (gh#450).
        return Err(format!(
            "step_along_path: the walk ended outside primal row {i}'s bound \
             {bnd} by {past:e} and the repair could not reach it \
             (watched {} rows over at most {budget} passes, \
             {} segments of a {} cap). Rows below the `x` block's \
             length are variables; at or above it they are constraint \
             slacks, so read the row against `block_dims()`.",
            watch.len(),
            best.segments.len(),
            setup.max_iter
        ));
    }
    Ok(best)
}

/// Everything [`walk_once`] reads that a repair pass does not change:
/// the base point, its box, and the base-activity split decided once
/// above. Bundled rather than passed loose because the walk runs more
/// than once and the argument list is the part that would drift.
struct WalkSetup<'a> {
    rhs_plain: &'a [Number],
    x_curr: &'a [Number],
    lo: &'a [Number],
    hi: &'a [Number],
    /// Length of the primal prefix (`x` then `s`) the box covers.
    n_p: usize,
    n_full: usize,
    max_iter: usize,
    mult_nat: Vec<BoundMultiplier>,
    /// See [`minimized_multipliers`].
    sense: Number,
    bound_rows: Option<Vec<crate::backsolver::BoundRow>>,
    can_release: bool,
    base_active_row: Vec<[Option<usize>; 2]>,
    base_active_rows: Vec<usize>,
    initial_holds: &'a [(usize, bool)],
    /// Per primal row, whether its two bounds leave it no room.
    closed: Vec<bool>,
    /// How far outside its bound a coordinate may end.
    eps: Number,
}

/// One pass of the walk, under the weak-row set it is given.
///
/// Split out of [`step_along_path`] so the box check there can run it
/// again with a bound the first pass proved unheld. Every pass starts
/// from the base point: the accumulated step, the holds and the
/// released list are all local, so a repair pass is a fresh walk and
/// not a continuation of the one that missed the crossing.
fn walk_once<B>(backsolver: &B, su: &WalkSetup<'_>, weak_rows: &[usize]) -> Result<PathWalk, String>
where
    B: crate::backsolver::SensBacksolver + Clone,
{
    let rhs_plain = su.rhs_plain;
    let x_curr = su.x_curr;
    let lo = su.lo;
    let hi = su.hi;
    let n_p = su.n_p;
    let n_full = su.n_full;
    let max_iter = su.max_iter;
    let mult_nat = &su.mult_nat;
    let sense = su.sense;
    let bound_rows = &su.bound_rows;
    let can_release = su.can_release;
    let base_active_row = &su.base_active_row;
    let base_active_rows = &su.base_active_rows;
    let initial_holds = su.initial_holds;

    // The multiplier row of one side of a primal row.
    let multiplier_row_of = |var_row: usize, lower: bool| {
        let rows = bound_rows.as_ref()?;
        rows.iter()
            .find(|b| b.var_row == var_row && b.lower == lower)
            .map(|b| b.row)
    };
    let base_of = |row: usize| mult_nat.iter().find(|m| m.row == row).map(|m| m.base);
    // What the bound at multiplier row `row` presses with after the
    // accumulated step `acc`, positive while it is active.
    let held_force = |row: usize, acc: &[Number]| {
        base_of(row).unwrap_or(0.0) + sense * acc.get(row).copied().unwrap_or(0.0)
    };
    // Take the hold on `row` out, and the multiplier it took over from the
    // factorization with it. Returns the side it held.
    let drop_hold = |holds: &mut Vec<PathHold>, acc: &mut [Number], released: &[usize], row| {
        let Some(k) = holds.iter().position(|h| h.row == row) else {
            return Err("step_along_path: dropped a hold that does not exist".to_string());
        };
        let lower = holds.remove(k).lower;
        if let Some(r) = multiplier_row_of(row, lower)
            && let Some(base) = base_of(r)
            && released.contains(&r)
        {
            acc[r] = -sense * base;
        }
        Ok(lower)
    };

    let mut acc = vec![0.0; n_full];
    let mut t = 0.0_f64;
    // Seeded state from the directional-derivative decision at a
    // degenerate base point. A weakly active row the direction holds
    // arrives released, since its order-one sigma is wrong once the
    // direction later changes, and pinned through a Schur hold with
    // zero accumulated multiplier, exactly as a hold added at fraction
    // zero would, so the drop test can end it later like any other. A
    // weakly active row the direction leaves goes into the
    // base-activity table below instead, so the release scan frees it
    // at the fraction where its multiplier actually reaches zero:
    // essentially zero at an exact kink, and partway along the step
    // when the held solve sits inside the ambiguous band, where the
    // bound is genuinely active for the first stretch. Deciding those
    // rows at fraction zero released them a sixth of a step early on
    // the CSTR held at 75% of the breakpoint fraction, and overshot
    // tenfold against the walk's own release. A leaver is not a
    // one-way door, though: `weak_rows` keeps it reachable, so a
    // direction that turns out to press into it is a breakpoint and
    // the walk takes the bound back there (gh#852).
    //
    // A coordinate with no room between its bounds stays where it is by
    // the factorization, both bounds of it, and its multipliers go through
    // zero with nothing happening. Where the factorization turned out too
    // soft for that, which puts it on the watch list, a hold that never
    // drops replaces them.
    let closed = &su.closed;
    let rows_of = |i: usize| base_active_row[i].iter().flatten().copied();
    let fixed: Vec<usize> = (0..n_p)
        .filter(|&i| closed[i] && rows_of(i).any(|r| weak_rows.contains(&r)))
        .collect();
    let seeded = || initial_holds.iter().filter(|h| !closed[h.0]);
    let mut holds: Vec<PathHold> = seeded()
        .copied()
        .chain(fixed.iter().map(|&i| (i, true)))
        .map(|(row, lower)| PathHold {
            row,
            lower,
            mult: 0.0,
        })
        .collect();
    let mut released: Vec<usize> = seeded()
        .filter_map(|&(var_row, lower)| multiplier_row_of(var_row, lower))
        .chain(fixed.iter().flat_map(|&i| rows_of(i)))
        .collect();
    let mut segments: Vec<PathSegment> = Vec::new();
    // The bounds in place, by the factorization or by a hold.
    let working_set = |released: &[usize], holds: &[PathHold]| -> Vec<(usize, bool)> {
        let of_base = base_active_row.iter().enumerate().flat_map(|(i, sides)| {
            let in_place = |side: usize| sides[side].is_some_and(|r| !released.contains(&r));
            (0..2).filter_map(move |side| in_place(side).then_some((i, side == 0)))
        });
        let mut set: Vec<_> = of_base
            .chain(holds.iter().map(|h| (h.row, h.lower)))
            .collect();
        set.sort_unstable();
        set.dedup();
        set
    };
    // The working sets the path has been under at the fraction it ends at.
    // A zero-length segment is where cycling comes from, so it does not
    // return to one of them there. The list clears as soon as the path
    // advances: barring a change any longer makes it miss real breakpoints
    // in the following segment, which showed up as a released variable
    // whose next bound crossing went unrecorded.
    //
    // Barring a bound that changed once is too much. Where more bounds meet
    // than there are coordinates, one can have to come back once another
    // has left.
    let mut visited: Vec<Vec<(usize, bool)>> = Vec::new();
    // Bounds whose arrival would end under one of them, which shows only
    // once it is known what leaves.
    let mut barred: Vec<(usize, bool)> = Vec::new();
    // Bounds the walk found no room to hold, reached by a movement that
    // leaves the coordinate inside the box check's margin at the target.
    let mut grazed: Vec<(usize, bool)> = Vec::new();
    let mut last_beta = 1.0_f64;

    /// What the earliest breakpoint found so far does.
    #[derive(Clone, Copy, PartialEq)]
    enum Event {
        ReachLower,
        ReachUpper,
        ReleaseBase,
        DropHold,
    }

    /// A bound that can leave for one the walk reaches.
    #[derive(Clone, Copy)]
    struct Leaver {
        var_row: usize,
        lower: bool,
        /// Its multiplier row where the factorization holds it, `None`
        /// where the walk does.
        base_row: Option<usize>,
    }

    // One pass more than the cap. The last pass applies no change: it
    // looks for the next one, so a walk that needed exactly `max_iter`
    // changes is told apart from one the cap stopped.
    let mut stopped_at = None;
    let mut changes = 0;
    loop {
        if last_beta > PATH_MIN_SEGMENT {
            visited.clear();
            barred.clear();
        }
        let here = working_set(&released, &holds);
        if !visited.contains(&here) {
            visited.push(here.clone());
        }
        // Whether these would be a working set the path has left here.
        let returns = |released: &[usize], holds: &[PathHold]| {
            let next = working_set(released, holds);
            next != here && visited.contains(&next)
        };
        let moved = visited.len() == 1;
        let held: Vec<usize> = holds.iter().map(|h| h.row).collect();
        let (PinnedStep { mut d, du, .. }, operator) =
            preferred_direction(backsolver, rhs_plain, &released, &held)?;
        // A released bound's multiplier is zero from here on. Its own row
        // of the solve is a by-product of the complementarity row.
        for &r in &released {
            d[r] = 0.0;
        }
        let remaining = 1.0 - t;
        if remaining <= 0.0 {
            break;
        }

        // Whether the rest of the step under this direction leaves the
        // coordinate inside the box check's margin of a bound.
        let start: Vec<Number> = acc[..n_p].to_vec();
        let grazes = |i: usize, lower: bool| {
            let end = x_curr[i] + start[i] + remaining * d[i];
            (if lower { lo[i] - end } else { end - hi[i] }) <= su.eps
        };

        let mut best: Option<(Number, usize, Event)> = None;
        let mut offer = |beta: Number, row: usize, ev: Event| {
            if !beta.is_finite() || beta < 0.0 || beta > remaining {
                return;
            }
            match best {
                Some((b, _, _)) if b <= beta => {}
                _ => best = Some((beta, row, ev)),
            }
        };

        // A free variable reaching a bound, or a weakly active one
        // reaching it again. A bound the held factorization actually
        // enforces is not reachable this way: its variable sits
        // essentially on it already, and holding it AGAIN through a
        // Schur row would enforce the same bound twice. Such a bound
        // leaves the active set only through its own multiplier's
        // release below. "Actually enforces" is the distinction the
        // `factor_holds` comment below draws, and it is narrower than
        // "active at the base".
        for i in 0..n_p {
            if closed[i] || holds.iter().any(|h| h.row == i) {
                continue;
            }
            // Base activity was decided once, at the table above; only
            // the released exclusion is live, since a released bound
            // left the factorization mid-path.
            //
            // A weakly active row is the exception, and gh#852 is what
            // it costs to leave it out. Its sigma is order ONE, not
            // order 1/mu: the factorization carries the bound as a
            // finite penalty that bends the direction and does not
            // enforce anything, so a direction that drives the
            // variable outside its bound does exactly that, with no
            // breakpoint to stop it. Excluding it here left the
            // coupled kink's walk with nothing to report and the
            // crossing coordinate outside its box, repaired downstream
            // only by a clamp, which moves that coordinate and leaves
            // every neighbour at the one-sided value.
            let factor_holds = |lower_side: bool| -> bool {
                let side = if lower_side { 0 } else { 1 };
                base_active_row[i][side]
                    .is_some_and(|r| !released.contains(&r) && !weak_rows.contains(&r))
            };
            let v = x_curr[i] + acc[i];
            // A coordinate already on its bound, or past it by what the
            // solve was willing to leave, reaches it at once. The ratio
            // comes out negative there, and dropping it let the walk carry
            // the coordinate away on the wrong side.
            let free_to_reach = |lower: bool| {
                let arrived = || {
                    let mut holds = holds.clone();
                    holds.push(PathHold {
                        row: i,
                        lower,
                        mult: 0.0,
                    });
                    returns(&released, &holds)
                };
                let passed = grazed.contains(&(i, lower)) && grazes(i, lower);
                !factor_holds(lower)
                    && !passed
                    && (moved || !barred.contains(&(i, lower)) && !arrived())
            };
            if d[i] < 0.0 && lo[i] > NO_BOUND_LO && free_to_reach(true) {
                offer((v - lo[i]).max(0.0) / -d[i], i, Event::ReachLower);
            }
            if d[i] > 0.0 && hi[i] < NO_BOUND_HI && free_to_reach(false) {
                offer((hi[i] - v).max(0.0) / d[i], i, Event::ReachUpper);
            }
        }
        // A bound active at the base whose multiplier reaches zero.
        // Base activity comes from the table above; which rows have
        // since been released stays a live check.
        if can_release {
            for m in mult_nat {
                if released.contains(&m.row) || !base_active_rows.contains(&m.row) {
                    continue;
                }
                let (z, rate) = (held_force(m.row, &acc), sense * d[m.row]);
                let left = || {
                    let mut released = released.clone();
                    released.push(m.row);
                    returns(&released, &holds)
                };
                if rate < 0.0 && (moved || !left()) {
                    offer(z.max(0.0) / -rate, m.row, Event::ReleaseBase);
                }
            }
        }
        // A hold this path added whose multiplier crosses zero. The
        // rate is the row's `du` under the current direction.
        for (k, h) in holds.iter().enumerate() {
            let side = PathHold::inward(h.lower, sense);
            let rate = side * du[k];
            let left = || {
                let mut holds = holds.clone();
                holds.remove(k);
                returns(&released, &holds)
            };
            if rate < 0.0 && !closed[h.row] && (moved || !left()) {
                offer((side * h.mult).max(0.0) / -rate, h.row, Event::DropHold);
            }
        }

        let Some((beta, row, ev)) = best else {
            // Nothing changes before the target, so the rest is one step.
            for (a, dv) in acc.iter_mut().zip(d.iter()) {
                *a += remaining * dv;
            }
            break;
        };
        if changes == max_iter {
            // The cap is spent and a change lies before the target, so
            // the rest is one step under the active set reached.
            for (a, dv) in acc.iter_mut().zip(d.iter()) {
                *a += remaining * dv;
            }
            stopped_at = Some(t);
            break;
        }

        for (a, dv) in acc.iter_mut().zip(d.iter()) {
            *a += beta * dv;
        }
        for (k, h) in holds.iter_mut().enumerate() {
            h.mult += beta * du[k];
        }
        last_beta = beta;
        t += beta;
        let (var_row, lower) = match ev {
            Event::ReachLower | Event::ReachUpper => {
                let lower = ev == Event::ReachLower;
                // A weakly active bound the walk reaches leaves the
                // factorization at the same fraction, which is the
                // treatment `initial_holds` already gets and for the
                // same reason: from here on the Schur hold is what
                // enforces the bound, and the row's order-one sigma is
                // a second, softer copy of it built at a base point
                // whose direction no longer applies. While the hold
                // stands the two are indistinguishable -- the hold
                // takes the coordinate's movement to zero and sigma
                // multiplies exactly that -- so what the release is
                // for is the fraction AFTER the hold drops, where the
                // coordinate moves again and a stale order-one sigma
                // damps it. The base-activity table is not the test
                // here: sigma is in the factor for every bound, and a
                // weak row lands on either side of that table's
                // multiplier-against-slack comparison.
                let reached_row = multiplier_row_of(row, lower);
                let mut operator = Some(operator);
                let inward = PathHold::inward(lower, sense);
                let mut mult = 0.0;
                // On copies, since nothing may be changed where the
                // multipliers run out before there is room.
                let mut room = (acc.clone(), released.clone(), holds.clone());
                let mut gone: Vec<(usize, bool)> = Vec::new();
                let in_factor = |r: &usize| {
                    can_release
                        && !released.contains(r)
                        && (weak_rows.contains(r) || base_active_rows.contains(r))
                };
                // The hold takes the force of a bound that leaves the
                // factorization over. A bound the box check put on the
                // watch list can arrive with one of order one, and a hold
                // that started at zero would drop that much too early.
                let mut take_over = |r: usize| {
                    room.1.push(r);
                    // The factor the direction came from still carries the
                    // row, so the response below needs its own.
                    operator = None;
                    inward * held_force(r, &acc).max(0.0)
                };
                if let Some(r) = reached_row.filter(in_factor) {
                    mult += take_over(r);
                }
                // At one of its bounds the coordinate is not at the other.
                // Where the two are close together the factorization can
                // have both.
                if let Some(r) = multiplier_row_of(row, !lower).filter(in_factor) {
                    mult -= take_over(r);
                    if base_active_rows.contains(&r) {
                        gone.push((row, !lower));
                    }
                }
                let enforced = |released: &[usize]| -> Vec<(usize, usize)> {
                    (base_active_row.iter().enumerate())
                        .flat_map(|(i, sides)| sides.iter().flatten().map(move |&r| (r, i)))
                        .filter(|(r, _)| !released.contains(r) && !weak_rows.contains(r))
                        .collect()
                };
                // The working set may already decide this coordinate.
                // Holding it as well would put a combination of the
                // holds in place into the Schur complement, which is
                // then singular: the direction that comes back is
                // rounding error over rounding error, and the point
                // it leads to is wrong with nothing in the record
                // saying so. The force at the new bound moves
                // nothing here. What it moves is the multipliers, so
                // the ratio test runs on those, and the first one it
                // takes to zero leaves. That is enough unless a limit is
                // in place more than once, as a bound and as a row say:
                // then every copy of it has to go.
                let found = loop {
                    let (acc, released, holds) = &mut room;
                    let held: Vec<usize> = holds.iter().map(|h| h.row).collect();
                    let response = UnitForce::at(
                        backsolver,
                        row,
                        n_full,
                        released,
                        &held,
                        operator.take().as_ref(),
                    )?;
                    if !response.is_dependent(row, &enforced(released)) {
                        break true;
                    }
                    let mut leaving: Vec<(Number, Leaver)> = Vec::new();
                    let mut offer = |tau: Number, out: Leaver| {
                        if tau.is_finite() {
                            leaving.push((tau, out));
                        }
                    };
                    for (k, h) in holds.iter().enumerate() {
                        let side = PathHold::inward(h.lower, sense);
                        let rate = side * inward * response.hold_rate(k);
                        if rate < 0.0 && !closed[h.row] {
                            let out = Leaver {
                                var_row: h.row,
                                lower: h.lower,
                                base_row: None,
                            };
                            offer((side * h.mult).max(0.0) / -rate, out);
                        }
                    }
                    if can_release {
                        for b in bound_rows.iter().flatten() {
                            if released.contains(&b.row)
                                || !base_active_rows.contains(&b.row)
                                || base_of(b.row).is_none()
                            {
                                continue;
                            }
                            let rate = sense * inward * response.rate(b.row);
                            if rate < 0.0 {
                                let out = Leaver {
                                    var_row: b.var_row,
                                    lower: b.lower,
                                    base_row: Some(b.row),
                                };
                                offer(held_force(b.row, acc).max(0.0) / -rate, out);
                            }
                        }
                    }
                    let first = leaving.iter().min_by(|a, b| a.0.total_cmp(&b.0));
                    let Some(&(tau, out)) = first else {
                        break false;
                    };
                    // The multipliers alone. A primal entry of the
                    // response is the distance a bound of the base point
                    // gives way, which is the barrier's doing and not
                    // the model's.
                    let force = inward * tau;
                    for (a, w) in acc.iter_mut().zip(response.step()).skip(n_p) {
                        *a += force * w;
                    }
                    for (k, h) in holds.iter_mut().enumerate() {
                        h.mult += force * response.hold_rate(k);
                    }
                    mult += force;
                    match out.base_row {
                        Some(r) => released.push(r),
                        None => {
                            drop_hold(holds, acc, released, out.var_row)?;
                        }
                    }
                    gone.push((out.var_row, out.lower));
                };
                if !found {
                    // A target that puts the coordinate on its bound
                    // reaches it a rounding error early, and one the
                    // working set decides drifts by as much. What is left
                    // carries it no further out than the box check lets
                    // pass, so nothing has to leave for it.
                    if grazes(row, lower) {
                        grazed.push((row, lower));
                        continue;
                    }
                    return Err(format!(
                        "step_along_path: no point satisfies every bound past \
                         fraction {t} of the perturbation: primal row {row} \
                         reaches its {} bound there, and the equality \
                         constraints and the other active bounds leave it no \
                         room. Rows below the `x` block's length are \
                         variables; at or above it they are constraint \
                         slacks, so read the row against `block_dims()`.",
                        if lower { "lower" } else { "upper" }
                    ));
                }
                room.2.push(PathHold { row, lower, mult });
                let next = working_set(&room.1, &room.2);
                if !gone.is_empty() && beta <= PATH_MIN_SEGMENT && visited.contains(&next) {
                    barred.push((row, lower));
                    continue;
                }
                (acc, released, holds) = room;
                for (var_row, lower) in gone {
                    segments.push(PathSegment {
                        at: t,
                        var_row,
                        lower,
                        pinned: false,
                    });
                }
                (row, lower)
            }
            Event::ReleaseBase => {
                // The release scan only offers rows it found bound
                // metadata for, so this lookup cannot miss.
                let Some(br) = bound_rows
                    .as_ref()
                    .and_then(|rows| rows.iter().find(|b| b.row == row))
                else {
                    return Err("step_along_path: released a row with no bound metadata".into());
                };
                released.push(row);
                (br.var_row, br.lower)
            }
            Event::DropHold => (row, drop_hold(&mut holds, &mut acc, &released, row)?),
        };
        changes += 1;
        barred.clear();
        segments.push(PathSegment {
            at: t,
            var_row,
            lower,
            pinned: matches!(ev, Event::ReachLower | Event::ReachUpper),
        });
    }

    Ok(PathWalk {
        step: acc,
        segments,
        stopped_at,
    })
}

/// The step for the whole perturbation under the active set the path
/// has reached: released bounds out of the operator with their
/// multipliers constrained to stay at zero, and held variables kept
/// where they are.
///
/// The multiplier constraint is not optional. The re-factored released
/// operator drops the bound's diagonal term, but the factor's
/// complementarity row for that bound still couples the direction
/// through the base slack and multiplier it was built from, and
/// without the constraint the released direction is measurably wrong:
/// on a two-variable QP the free direction after a release came back
/// [1.154, 0.194] against the analytic [1.227, 0.454].
/// A bound the classifier labeled weakly active or ambiguous at the
/// base point. A weakly active bound has the variable on the bound
/// with a multiplier of the same order as the slack, both order
/// sqrt(mu). The solution map has a kink there, and no single linear
/// step is right for both sides. An ambiguous bound may be a kink on a
/// coupled coordinate (gh#763) or an inactive bound with a small slack.
#[derive(Clone, Copy, Debug)]
pub struct WeakBound {
    /// Bound-multiplier row in the compound KKT vector.
    pub row: usize,
    /// Var-x row of the variable the bound covers.
    pub var_row: usize,
    /// `true` when the bound is the variable's lower bound.
    pub lower: bool,
    /// `true` when the classifier labeled the bound [`AMBIGUOUS`],
    /// `false` when it labeled it [`WEAKLY_ACTIVE`].
    ///
    /// [`AMBIGUOUS`]: crate::activity::AMBIGUOUS
    /// [`WEAKLY_ACTIVE`]: crate::activity::WEAKLY_ACTIVE
    pub ambiguous: bool,
}

/// Which operator a caller wants the walk's Schur pin applied to.
///
/// The pin is the same in all three cases: solve `K w - E du = r`
/// subject to `Eᵀ w = 0`. What varies is the `K` it rides on, and
/// [`Preferred`](PathOperator::Preferred) is the only one a solver
/// should use -- the other two exist so a test can name the operator
/// it is measuring instead of inferring which one ran.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PathOperator {
    /// The plain released system, falling back to the regularized one
    /// when it fails or does not hold the pins. What the walk uses.
    Preferred,
    /// The plain released system, and nothing else. Fails outright on
    /// a working set that leaves it singular.
    Plain,
    /// The released system with the pinned rows' diagonals raised
    /// until it is invertible. Always answers where the plain one
    /// does, with the same answer, at the cost of a refactorization
    /// per solve.
    Regularized,
}

/// Pin residual (see [`pin_residual`]) below which the plain operator
/// is taken without trying the regularized one.
///
/// It is a **shortcut threshold, not a correctness one**: above it
/// both operators are run and the one that holds the pins better is
/// returned, so setting it too low costs a refactorization and never
/// costs an answer. Its job is to keep the common case -- a walk whose
/// Schur pin works -- on the cached factorization.
///
/// The two populations it sits between were measured on the gh#928
/// two-soft-bounds model, over the pinned solves its three curvature
/// arms take:
///
/// ```text
/// pin took     0, 1.4e-16, 1.5e-16, 1.8e-16, 1.9e-16   (n = 14)
/// pin missed   8.1e-9, 1.0e-1, 1.0e0   (n = 3, plus one outright refusal)
/// ```
///
/// `1e-11` is five orders above the worst residual a pin that took
/// leaves and three below the smallest one it misses by. An earlier
/// draft used `1e-8` and let the `8.1e-9` case through -- which is how
/// that row came to be measured rather than assumed.
const PIN_TAKE_RTOL: Number = 1e-11;

/// How much of the pinned rows' motion the correction failed to
/// remove, as a fraction of the motion it was asked to remove.
///
/// `want` is what those rows read *before* the correction, which is
/// the pin's own right-hand side. Referencing the residual to it, and
/// not to the step as a whole, is the whole point: the compound
/// vector's multiplier rows run at `Sigma` scale -- `1e11` on the
/// gh#930 fixture -- so a residual divided by `max |d|` reads `3e-12`
/// on a pin that missed its target by 200%.
fn pin_residual(d: &[Number], pinned: &[usize], want: &[Number]) -> Number {
    let after = pinned
        .iter()
        .filter_map(|&i| d.get(i))
        .fold(0.0, |a: Number, v| a.max(v.abs()));
    if after == 0.0 {
        return 0.0;
    }
    let before = want.iter().fold(0.0, |a: Number, v| a.max(v.abs()));
    after / before.max(after)
}

/// The step for the whole perturbation under the active set the path
/// has reached, taking whichever of the two operators actually holds
/// the pins.
///
/// The Schur complement is `-Eᵀ K⁻¹ E` on the *released* system, so
/// `K⁻¹` has to exist before a single hold is applied. Releasing a
/// bound takes that bound's `Sigma` off the diagonal, and on a model
/// with no curvature there two released variables sharing a constraint
/// are left with linearly dependent stationarity rows (gh#930).
/// Putting the diagonal back where the holds sit regularizes exactly
/// those rows and changes no answer, since the pin the Schur
/// complement then applies holds those coordinates at zero and
/// annihilates the term that was added.
///
/// **The plain operator does not always announce that it was
/// singular.** How loudly it fails depends on how rank-deficient it
/// is, which is a property of the model rather than of the defect: on
/// the gh#930 fixture two zero-curvature released rows coincide and
/// the augmented solve refuses outright, while adding curvature to a
/// *third* variable leaves the deficiency at one, the factorization
/// absorbs it, and the answer comes back `Ok` with the held variable
/// `1e-5` off its bound -- the silent half of the same defect. So the
/// choice between the operators is made on the pinned rows'
/// **residual**, not on whether the solve returned an error.
///
/// The regularized operator is second because it is not free. It is a
/// different matrix from the plain released one, so taking it costs a
/// factorization of its own, and the factorization cache holds one
/// matrix, so every switch between the two operators re-factors. A
/// walk whose Schur pin works must keep taking the plain one.
///
/// The last two arms never return less than the old contract did: a
/// direction the plain operator produced is still returned when
/// neither operator holds the pins, so a caller that used to get an
/// answer and let [`step_along_path`]'s box repair judge it still
/// does.
pub fn path_direction<B>(
    backsolver: &B,
    rhs_plain: &[Number],
    released: &[usize],
    pinned: &[usize],
) -> Result<(Vec<Number>, Vec<Number>), String>
where
    B: crate::backsolver::SensBacksolver + Clone,
{
    preferred_direction(backsolver, rhs_plain, released, pinned).map(|(s, _)| (s.d, s.du))
}

/// [`path_direction`], with the operator it settled on, so a second
/// right-hand side on the same working set costs back-solves only.
fn preferred_direction<B>(
    backsolver: &B,
    rhs_plain: &[Number],
    released: &[usize],
    pinned: &[usize],
) -> Result<(PinnedStep, PinnedOperator<B>), String>
where
    B: crate::backsolver::SensBacksolver + Clone,
{
    let plain = path_direction_on(backsolver, rhs_plain, released, pinned, false);
    if matches!(&plain, Ok((s, _)) if s.residual <= PIN_TAKE_RTOL) {
        return plain;
    }
    let reg = path_direction_on(backsolver, rhs_plain, released, pinned, true);
    match (plain, reg) {
        (Ok(p), Ok(r)) => Ok(if r.0.residual < p.0.residual { r } else { p }),
        (Ok(p), Err(_)) => Ok(p),
        (Err(_), Ok(r)) => Ok(r),
        (Err(e), Err(_)) => Err(e),
    }
}

/// One solve of `K w - E du = r` with `Eᵀ w = 0`.
struct PinnedStep {
    /// `w`, over the compound KKT vector.
    d: Vec<Number>,
    /// `du`, one force per pinned row.
    du: Vec<Number>,
    /// [`pin_residual`] of the solve.
    residual: Number,
    /// `K⁻¹ r`, what the pins corrected.
    free: Vec<Number>,
}

type PinDriver<B> = crate::schur_driver::DenseGenSchurDriver<
    crate::p_calculator::IndexPCalculator<ReleasedView<B>>,
    ReleasedView<B>,
>;

/// A released system with a set of rows pinned, its Schur complement
/// factored, ready for any number of right-hand sides.
struct PinnedOperator<B: crate::backsolver::SensBacksolver + Clone> {
    view: ReleasedView<B>,
    released: Vec<usize>,
    pinned: Vec<usize>,
    /// `None` when nothing is pinned.
    driver: Option<PinDriver<B>>,
}

impl<B: crate::backsolver::SensBacksolver + Clone> PinnedOperator<B> {
    fn solve(&self, rhs: &[Number]) -> Result<PinnedStep, String> {
        use crate::backsolver::SensBacksolver;
        use crate::step_calc::{SensStepCalc, StdStepCalc};

        let n_full = self.view.dim();
        let mut free = vec![0.0; n_full];
        if !self.view.solve(rhs, &mut free) {
            return Err("step_along_path: back-solve failed".into());
        }
        let Some(driver) = &self.driver else {
            return Ok(PinnedStep {
                d: free.clone(),
                du: Vec::new(),
                residual: 0.0,
                free,
            });
        };
        // Hold each variable where the path left it, on its bound, by
        // asking the augmented system for the correction that takes its
        // further movement to zero.
        let want: Vec<Number> = self.pinned.iter().map(|&i| free[i]).collect();
        let mut du = vec![0.0; self.pinned.len()];
        let mut corr = vec![0.0; n_full];
        if !StdStepCalc::new(driver, driver.pcalc()).compute_step(&want, &mut du, &mut corr) {
            return Err(self.augmented_failure());
        }
        let d: Vec<Number> = free.iter().zip(&corr).map(|(f, c)| f + c).collect();
        let residual = pin_residual(&d, &self.pinned, &want);
        Ok(PinnedStep {
            d,
            du,
            residual,
            free,
        })
    }

    fn augmented_failure(&self) -> String {
        format!(
            "step_along_path: augmented solve failed (holds {:?}, released {:?})",
            self.pinned, self.released
        )
    }
}

/// [`path_direction`] against one of the two operators the pin can be
/// applied to: the plain released system, or that system with the
/// pinned rows' diagonals raised enough to make it invertible.
///
/// Both take the *same* Schur pin afterwards, so both answer the same
/// question and report the hold forces in the same units -- which is
/// what lets a walk that switches between them mid-path keep
/// accumulating one multiplier per hold.
fn path_direction_on<B>(
    backsolver: &B,
    rhs_plain: &[Number],
    released: &[usize],
    pinned: &[usize],
    regularized: bool,
) -> Result<(PinnedStep, PinnedOperator<B>), String>
where
    B: crate::backsolver::SensBacksolver + Clone,
{
    use crate::schur_driver::{DenseGenSchurDriver, SchurDriver};

    let view = ReleasedView {
        base: backsolver.clone(),
        rows: released.to_vec(),
        pinned: if regularized {
            pinned.to_vec()
        } else {
            Vec::new()
        },
    };
    let mut op = PinnedOperator {
        view,
        released: released.to_vec(),
        pinned: pinned.to_vec(),
        driver: None,
    };
    if !pinned.is_empty() {
        let rows: Vec<Index> = pinned.iter().map(|&r| r as Index).collect();
        let data = IndexSchurData::from_parts(rows.clone(), vec![1; rows.len()])
            .map_err(|e| format!("{e:?}"))?;
        let pcalc = crate::p_calculator::IndexPCalculator::new(op.view.clone(), data.clone());
        let mut driver = DenseGenSchurDriver::new(pcalc);
        if !driver.schur_build_and_factor(&data) {
            return Err(op.augmented_failure());
        }
        op.driver = Some(driver);
    }
    let step = op.solve(rhs_plain)?;
    Ok((step, op))
}

/// A compliance this far below what it was before the holds were
/// applied is the rounding error of a row they already decide.
///
/// Both numbers are the movement of one row per unit of force on that
/// row, so their ratio carries no units. Measured over 1,558 reaches on
/// random QPs: a row the holds do not decide keeps 1e-7 of its
/// compliance or more, and one they do decide keeps 1e-25 to 2e-11. A row
/// decided by the holds together with a bound the factorization enforces
/// is in between, and [`GIVES_WAY`] is what names it.
const DEPENDENT_RTOL: Number = 1e-9;

/// Share of a row's compliance that is the give of the bounds the
/// factorization enforces, above which those bounds decide the row.
///
/// The factorization holds a bound by a stiff spring, `Sigma = z / s`, and
/// the work a unit force does on the row is stored in those springs and in
/// the model's curvature. Where the model leaves the row free the springs
/// take a share of order `1/Sigma`, and where it does not they take all of
/// it. The movement is not the model's then, and it is not small either:
/// through a constraint with a long lever it moved a variable by `5e-3`.
const GIVES_WAY: Number = 0.5;

/// Two solves that should agree to rounding agree to this, or the
/// quantity they return is itself rounding error.
const RESOLVED_RTOL: Number = 1e-3;

/// The scale of the second of [`UnitForce`]'s two solves. Not a power
/// of two, so that the same solve rounds differently.
const SECOND_FORCE: Number = -0.7;

/// What a unit force on one primal row does to the walk's working set:
/// how far the row itself yields, and how fast each multiplier moves.
///
/// Solved twice, with right-hand sides that round differently, and the
/// second one refined where the engine has a
/// [`residual`](crate::backsolver::SensBacksolver::residual). A
/// quantity that is zero in exact arithmetic comes back as rounding
/// error, or as what a regularized factor leaves of it, and there is no
/// scale to call it small against: a row that the equality constraints
/// alone decide has no larger compliance of its own to compare with.
/// Neither survives the second solve, and a real response does. What is too
/// small for the residual to see is zero as well.
struct UnitForce {
    one: PinnedStep,
    two: PinnedStep,
}

impl UnitForce {
    fn at<B>(
        backsolver: &B,
        row: usize,
        n_full: usize,
        released: &[usize],
        pinned: &[usize],
        operator: Option<&PinnedOperator<B>>,
    ) -> Result<Self, String>
    where
        B: crate::backsolver::SensBacksolver + Clone,
    {
        let mut force = vec![0.0; n_full];
        force[row] = 1.0;
        let own;
        let (one, op) = match operator {
            Some(op) => (op.solve(&force)?, op),
            None => {
                own = preferred_direction(backsolver, &force, released, pinned)?;
                (own.0, &own.1)
            }
        };
        force[row] = SECOND_FORCE;
        let mut two = op.solve(&force)?;
        for (&r, du) in pinned.iter().zip(&two.du) {
            force[r] += du;
        }
        let mut residual = vec![0.0; n_full];
        if backsolver.residual(released, &force, &two.d, &mut residual) {
            // Refinement leaves alone what the residual cannot see. The row
            // moves by so little there that the residual is the same with
            // that movement taken out.
            let mut alone = vec![0.0; n_full];
            alone[row] = std::mem::take(&mut two.d[row]);
            let (mut without, mut part) = (residual.clone(), vec![0.0; n_full]);
            let unseen = backsolver.residual(released, &force, &two.d, &mut without)
                && without == residual
                && backsolver.residual(released, &vec![0.0; n_full], &alone, &mut part)
                && part.iter().any(|&v| v != 0.0);
            two.d[row] = alone[row];
            let more = op.solve(&residual)?;
            for (v, c) in two.d.iter_mut().zip(&more.d) {
                *v += c;
            }
            for (v, c) in two.du.iter_mut().zip(&more.du) {
                *v += c;
            }
            if unseen {
                two.d[row] = 0.0;
            }
        }
        Ok(Self { one, two })
    }

    /// `a` where the two solves agree on it, zero where they do not.
    fn resolved(a: Number, b: Number) -> Number {
        let b = b / SECOND_FORCE;
        if (a - b).abs() <= RESOLVED_RTOL * a.abs().max(b.abs()) {
            a
        } else {
            0.0
        }
    }

    /// Whether the working set already decides where `row` sits.
    /// `enforced` lists the bounds the factorization holds, as
    /// (multiplier row, primal row).
    fn is_dependent(&self, row: usize, enforced: &[(usize, usize)]) -> bool {
        let yields = Self::resolved(self.one.d[row], self.two.d[row]).abs();
        let springs: Number = (enforced.iter())
            .map(|&(r, i)| (self.rate(r) * self.one.d[i]).abs())
            .sum();
        yields <= DEPENDENT_RTOL * self.one.free[row].abs() || springs >= GIVES_WAY * yields
    }

    fn step(&self) -> &[Number] {
        &self.one.d
    }

    /// Rate of entry `i` of the compound vector.
    fn rate(&self, i: usize) -> Number {
        Self::resolved(self.one.d[i], self.two.d[i])
    }

    /// Rate of the `k`-th hold's multiplier.
    fn hold_rate(&self, k: usize) -> Number {
        Self::resolved(self.one.du[k], self.two.du[k])
    }
}

/// [`path_direction`] against an operator the caller names.
///
/// [`PathOperator::Preferred`] is exactly [`path_direction`]; the
/// other two skip the choice. The walk itself always takes
/// `Preferred`.
pub fn path_direction_with<B>(
    backsolver: &B,
    rhs_plain: &[Number],
    released: &[usize],
    pinned: &[usize],
    operator: PathOperator,
) -> Result<(Vec<Number>, Vec<Number>), String>
where
    B: crate::backsolver::SensBacksolver + Clone,
{
    match operator {
        PathOperator::Preferred => path_direction(backsolver, rhs_plain, released, pinned),
        PathOperator::Plain => path_direction_on(backsolver, rhs_plain, released, pinned, false)
            .map(|(s, _)| (s.d, s.du)),
        PathOperator::Regularized => {
            path_direction_on(backsolver, rhs_plain, released, pinned, true)
                .map(|(s, _)| (s.d, s.du))
        }
    }
}
