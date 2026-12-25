//! One model written in other units: a TNLP decorator that substitutes each
//! variable `x_i = shift_i + scale_i · w_i` below the solver.
//!
//! The solver sees `w` and nothing of the substitution, as it would if the
//! user had written the model in those units. `pounce_nlp`'s own scaling
//! wrapper reports its factors, and the sensitivity layer undoes them, so it
//! cannot stand in for a model that was written differently.

use pounce_common::types::{Index, Number};
use pounce_nlp::TNLP;
use pounce_nlp::tnlp::{
    BoundsInfo, IndexStyle, IpoptCq, IpoptData, NlpInfo, Solution, SparsityRequest, StartingPoint,
};

/// The bound magnitude the solver reads as no bound.
const NO_BOUND: Number = 1e19;

/// `inner` in the variables `w`, where `x = shift + scale · w`, with its rows
/// multiplied by `rows` and its objective by `objective`.
pub struct ChangeOfVariables<T: TNLP> {
    inner: T,
    shift: Vec<Number>,
    scale: Vec<Number>,
    rows: Vec<Number>,
    objective: Number,
    /// Added to both limits of each row, in the inner model's units.
    row_shift: Vec<Number>,
    jac: Vec<(usize, usize)>,
    hess: Vec<(usize, usize)>,
}

fn zero_based(v: &[Index], base: Index) -> Vec<usize> {
    v.iter().map(|&i| (i - base) as usize).collect()
}

impl<T: TNLP> ChangeOfVariables<T> {
    /// The identity over `inner`, for the setters below to change.
    pub fn new(mut inner: T) -> Self {
        let info = inner.get_nlp_info().expect("nlp info");
        let (n, m) = (info.n as usize, info.m as usize);
        let base = match info.index_style {
            IndexStyle::C => 0,
            IndexStyle::Fortran => 1,
        };
        let mut r = vec![0 as Index; info.nnz_jac_g as usize];
        let mut c = r.clone();
        assert!(inner.eval_jac_g(
            None,
            false,
            SparsityRequest::Structure {
                irow: &mut r,
                jcol: &mut c,
            },
        ));
        let jac = zero_based(&r, base).into_iter().zip(zero_based(&c, base));
        let jac = jac.collect();
        let mut r = vec![0 as Index; info.nnz_h_lag as usize];
        let mut c = r.clone();
        assert!(inner.eval_h(
            None,
            false,
            1.0,
            None,
            false,
            SparsityRequest::Structure {
                irow: &mut r,
                jcol: &mut c,
            },
        ));
        let hess = zero_based(&r, base).into_iter().zip(zero_based(&c, base));
        let hess = hess.collect();
        Self {
            inner,
            shift: vec![0.0; n],
            scale: vec![1.0; n],
            rows: vec![1.0; m],
            objective: 1.0,
            row_shift: vec![0.0; m],
            jac,
            hess,
        }
    }

    /// Writes variable `i` as `x_i = shift + scale · w_i`. A negative
    /// `scale` turns its upper bound into a lower one.
    pub fn variable(mut self, i: usize, shift: Number, scale: Number) -> Self {
        self.shift[i] = shift;
        self.scale[i] = scale;
        self
    }

    /// Multiplies row `g` by `factor`.
    pub fn row(mut self, g: usize, factor: Number) -> Self {
        self.rows[g] = factor;
        self
    }

    /// Multiplies the objective by `factor`.
    pub fn objective(mut self, factor: Number) -> Self {
        self.objective = factor;
        self
    }

    /// Moves both limits of row `g` by `by`, in the inner model's units.
    pub fn move_row(mut self, g: usize, by: Number) -> Self {
        self.row_shift[g] = by;
        self
    }

    /// The inner model's point at `w`.
    pub fn x_of(&self, w: &[Number]) -> Vec<Number> {
        w.iter()
            .enumerate()
            .map(|(i, &w)| self.shift[i] + self.scale[i] * w)
            .collect()
    }
}

impl<T: TNLP> TNLP for ChangeOfVariables<T> {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        self.inner.get_nlp_info()
    }

    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        if !self.inner.get_bounds_info(BoundsInfo {
            x_l: &mut *b.x_l,
            x_u: &mut *b.x_u,
            g_l: &mut *b.g_l,
            g_u: &mut *b.g_u,
        }) {
            return false;
        }
        for i in 0..b.x_l.len() {
            let to = |v: Number| {
                if v.abs() >= NO_BOUND {
                    v
                } else {
                    (v - self.shift[i]) / self.scale[i]
                }
            };
            let (lo, hi) = (to(b.x_l[i]), to(b.x_u[i]));
            (b.x_l[i], b.x_u[i]) = if self.scale[i] > 0.0 {
                (lo, hi)
            } else {
                let flip = |v: Number| if v.abs() >= NO_BOUND { -v } else { v };
                (flip(hi), flip(lo))
            };
        }
        for g in 0..b.g_l.len() {
            for v in [&mut b.g_l[g], &mut b.g_u[g]] {
                if v.abs() < NO_BOUND {
                    *v = (*v + self.row_shift[g]) * self.rows[g];
                }
            }
        }
        true
    }

    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        assert!(!sp.init_z && !sp.init_lambda, "a primal start only");
        if !self.inner.get_starting_point(StartingPoint {
            init_x: sp.init_x,
            x: &mut *sp.x,
            init_z: false,
            z_l: &mut *sp.z_l,
            z_u: &mut *sp.z_u,
            init_lambda: false,
            lambda: &mut *sp.lambda,
        }) {
            return false;
        }
        for (i, x) in sp.x.iter_mut().enumerate() {
            *x = (*x - self.shift[i]) / self.scale[i];
        }
        true
    }

    fn eval_f(&mut self, w: &[Number], new_x: bool) -> Option<Number> {
        let x = self.x_of(w);
        self.inner.eval_f(&x, new_x).map(|f| f * self.objective)
    }

    fn eval_grad_f(&mut self, w: &[Number], new_x: bool, grad_f: &mut [Number]) -> bool {
        let x = self.x_of(w);
        let ok = self.inner.eval_grad_f(&x, new_x, grad_f);
        for (g, s) in grad_f.iter_mut().zip(&self.scale) {
            *g *= s * self.objective;
        }
        ok
    }

    fn eval_g(&mut self, w: &[Number], new_x: bool, g: &mut [Number]) -> bool {
        let x = self.x_of(w);
        let ok = self.inner.eval_g(&x, new_x, g);
        for (g, r) in g.iter_mut().zip(&self.rows) {
            *g *= r;
        }
        ok
    }

    fn eval_jac_g(&mut self, w: Option<&[Number]>, new_x: bool, mode: SparsityRequest<'_>) -> bool {
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                self.inner
                    .eval_jac_g(None, new_x, SparsityRequest::Structure { irow, jcol })
            }
            SparsityRequest::Values { values } => {
                let x = w.map(|w| self.x_of(w));
                let ok = self.inner.eval_jac_g(
                    x.as_deref(),
                    new_x,
                    SparsityRequest::Values {
                        values: &mut *values,
                    },
                );
                for (v, &(r, c)) in values.iter_mut().zip(&self.jac) {
                    *v *= self.rows[r] * self.scale[c];
                }
                ok
            }
        }
    }

    fn eval_h(
        &mut self,
        w: Option<&[Number]>,
        new_x: bool,
        obj_factor: Number,
        lambda: Option<&[Number]>,
        new_lambda: bool,
        mode: SparsityRequest<'_>,
    ) -> bool {
        match mode {
            SparsityRequest::Structure { irow, jcol } => self.inner.eval_h(
                None,
                new_x,
                obj_factor,
                None,
                new_lambda,
                SparsityRequest::Structure { irow, jcol },
            ),
            SparsityRequest::Values { values } => {
                let x = w.map(|w| self.x_of(w));
                let y: Option<Vec<Number>> =
                    lambda.map(|y| y.iter().zip(&self.rows).map(|(y, r)| y * r).collect());
                let ok = self.inner.eval_h(
                    x.as_deref(),
                    new_x,
                    obj_factor * self.objective,
                    y.as_deref(),
                    new_lambda,
                    SparsityRequest::Values {
                        values: &mut *values,
                    },
                );
                for (v, &(r, c)) in values.iter_mut().zip(&self.hess) {
                    *v *= self.scale[r] * self.scale[c];
                }
                ok
            }
        }
    }

    fn finalize_solution(&mut self, _: Solution<'_>, _: &IpoptData, _: &IpoptCq) {}
}
