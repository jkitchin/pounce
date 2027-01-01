//! A maximization read as the minimization the engine ran.
//!
//! With `obj_scaling_factor < 0` the engine minimized the model's objective
//! times a negative number. Its own multipliers are the positive ones an
//! interior-point iteration keeps, and carried into the model's units they
//! are negative, since there they multiply the gradient of an objective that
//! is being maximized. A calculation that keeps an iterate in the model's
//! units and its multipliers positive, as the corrector does, cannot start
//! from them.

use pounce_common::types::Number;

use crate::backsolver::{BoundRow, SensBacksolver};
use crate::barrier::{ActivityData, BarrierIterate, EngineScaling, KktOperator, ModelMaps};

/// An engine that maximized, with the model's objective negated: the same
/// solution, and multipliers of the opposite sign.
///
/// Negating the objective negates the stationarity rows, and every
/// multiplier. A complementarity row is a slack times a multiplier, so its
/// right-hand side turns with it. The constraint rows and the primal entries
/// stay as they are. So `K' = R K C` with `R` and `C` diagonal and every
/// entry `1` or `-1`.
pub(crate) struct Minimized<'a, E: ?Sized> {
    bs: &'a E,
    /// [`BarrierIterate::scaled_rhs_factor`] of the turned model.
    rhs_factor: Vec<Number>,
    /// [`SensBacksolver::natural_units_factor`] of the turned model.
    units_factor: Vec<Number>,
    /// `-1` on the rows that turn.
    rows: Vec<Number>,
    /// `-1` on the unknowns that turn.
    unknowns: Vec<Number>,
}

impl<'a, E: BarrierIterate + ?Sized> Minimized<'a, E> {
    /// `None` when `bs` minimized the model's own objective, which needs no
    /// turning.
    pub(crate) fn of(bs: &'a E) -> Option<Self> {
        let (e, f) = (bs.scaled_rhs_factor()?, bs.natural_units_factor()?);
        // A stationarity row's factor is the objective's over the
        // variable's own, and that one is positive.
        if !(*e.first()? < 0.0) {
            return None;
        }
        let off = bs.offsets();
        let turned = |kept: std::ops::Range<usize>| -> Vec<Number> {
            (0..off[8])
                .map(|i| if kept.contains(&i) { 1.0 } else { -1.0 })
                .collect()
        };
        let (rows, unknowns) = (turned(off[2]..off[4]), turned(0..off[2]));
        Some(Self {
            bs,
            rhs_factor: times(e, &rows),
            units_factor: times(f, &unknowns),
            rows,
            unknowns,
        })
    }

    /// A step or an iterate carried between the two models. Its own inverse.
    pub(crate) fn turned(&self, v: &[Number]) -> Vec<Number> {
        times(v, &self.unknowns)
    }

    fn solve_by(
        &self,
        rhs: &[Number],
        lhs: &mut [Number],
        solve: impl FnOnce(&[Number], &mut [Number]) -> bool,
    ) -> bool {
        if rhs.len() != self.rows.len() || lhs.len() != self.unknowns.len() {
            return false;
        }
        let ok = solve(&times(rhs, &self.rows), lhs);
        lhs.iter_mut()
            .zip(&self.unknowns)
            .for_each(|(l, c)| *l *= c);
        ok
    }
}

fn times(v: &[Number], by: &[Number]) -> Vec<Number> {
    v.iter().zip(by).map(|(v, b)| v * b).collect()
}

impl<E: BarrierIterate + ?Sized> SensBacksolver for Minimized<'_, E> {
    fn dim(&self) -> usize {
        self.bs.dim()
    }

    fn solve(&self, rhs: &[Number], lhs: &mut [Number]) -> bool {
        self.solve_by(rhs, lhs, |r, l| self.bs.solve(r, l))
    }

    fn natural_units_factor(&self) -> Option<&[Number]> {
        Some(&self.units_factor)
    }

    fn bound_rows(&self) -> Option<&[BoundRow]> {
        self.bs.bound_rows()
    }
}

impl<E: BarrierIterate + ?Sized> BarrierIterate for Minimized<'_, E> {
    fn block_dims(&self) -> [usize; 8] {
        self.bs.block_dims()
    }

    // The engine frame is the same one on both sides, so everything stated
    // in it passes through.
    fn barrier_mu(&self) -> Number {
        self.bs.barrier_mu()
    }

    fn converged_iterate(&self, out: &mut [Number]) -> Result<(), String> {
        self.bs.converged_iterate(out)
    }

    fn scaled_rhs_factor(&self) -> Option<&[Number]> {
        Some(&self.rhs_factor)
    }

    fn barrier_residual(&self, point: &[Number], out: &mut [Number]) -> Result<(), String> {
        self.bs.barrier_residual(point, out)
    }

    fn corrector_operator<'a>(
        &'a self,
        predicted: &[Number],
        pinned: &[(usize, Number)],
        exact_hessian: bool,
    ) -> Result<Box<dyn KktOperator + 'a>, String> {
        let op = self
            .bs
            .corrector_operator(&self.turned(predicted), pinned, exact_hessian)?;
        Ok(Box::new(MinimizedOperator { view: self, op }))
    }

    fn activity_data(&self) -> Result<ActivityData, String> {
        self.bs.activity_data()
    }

    fn model_maps(&self) -> Result<ModelMaps, String> {
        self.bs.model_maps()
    }

    fn scaling(&self) -> EngineScaling {
        self.bs.scaling()
    }

    fn primal_bounds(&self) -> Result<(Vec<Number>, Vec<Number>), String> {
        self.bs.primal_bounds()
    }

    fn kkt_perturbations(&self) -> Option<[Number; 4]> {
        self.bs.kkt_perturbations()
    }
}

/// The corrector's operator, turned like the engine it came from.
struct MinimizedOperator<'a, E: ?Sized> {
    view: &'a Minimized<'a, E>,
    op: Box<dyn KktOperator + 'a>,
}

impl<E: BarrierIterate + ?Sized> KktOperator for MinimizedOperator<'_, E> {
    fn solve(&self, rhs: &[Number], lhs: &mut [Number]) -> bool {
        self.view.solve_by(rhs, lhs, |r, l| self.op.solve(r, l))
    }
}
