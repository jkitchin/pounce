//! [`UnitsTnlp`] states the model it wraps in other units, and hands it back
//! what is its own.
//!
//! Derivatives are checked against differences of the wrapper's own values, for
//! both index styles: a factor taken off the wrong row or column shows there and
//! nowhere in a solve, which still ends, at the wrong point or late.

use pounce_common::types::{Index, Number};
use pounce_nlp::tnlp::{
    BoundsInfo, IndexStyle, IpoptCq, IpoptData, NlpInfo, ScalingRequest, Solution, SparsityRequest,
    StartingPoint, TNLP,
};
use pounce_nlp::units_tnlp::{Units, UnitsTnlp};
use std::cell::RefCell;
use std::rc::Rc;

/// `min x0³ x1 + x0` s.t. `1 <= x0 x1² <= 2`, `x0 + 2 x1 >= -3`, `x0 >= 0.5`.
struct Model {
    style: IndexStyle,
    /// `x`, `z_l`, `z_u`, `g`, `lambda` and `[f]` as handed back.
    back: Rc<RefCell<Vec<Vec<Number>>>>,
}

impl Model {
    fn at(&self, i: &[Index], out: &mut [Index]) {
        let off = Index::from(self.style == IndexStyle::Fortran);
        for (o, i) in out.iter_mut().zip(i) {
            *o = i + off;
        }
    }
}

impl TNLP for Model {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        Some(NlpInfo {
            n: 2,
            m: 2,
            nnz_jac_g: 4,
            nnz_h_lag: 3,
            index_style: self.style,
        })
    }
    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        b.x_l.copy_from_slice(&[0.5, -2e19]);
        b.x_u.copy_from_slice(&[2e19, 2e19]);
        b.g_l.copy_from_slice(&[1.0, -3.0]);
        b.g_u.copy_from_slice(&[2.0, 2e19]);
        true
    }
    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        sp.x.copy_from_slice(&[1.5, 0.7]);
        if sp.init_lambda {
            sp.lambda.copy_from_slice(&[0.3, -0.2]);
        }
        if sp.init_z {
            sp.z_l.copy_from_slice(&[0.4, 0.0]);
            sp.z_u.fill(0.0);
        }
        true
    }
    fn eval_f(&mut self, x: &[Number], _: bool) -> Option<Number> {
        Some(x[0].powi(3) * x[1] + x[0])
    }
    fn eval_grad_f(&mut self, x: &[Number], _: bool, g: &mut [Number]) -> bool {
        g.copy_from_slice(&[3.0 * x[0] * x[0] * x[1] + 1.0, x[0].powi(3)]);
        true
    }
    fn eval_g(&mut self, x: &[Number], _: bool, g: &mut [Number]) -> bool {
        g.copy_from_slice(&[x[0] * x[1] * x[1], x[0] + 2.0 * x[1]]);
        true
    }
    fn eval_jac_g(&mut self, x: Option<&[Number]>, _: bool, mode: SparsityRequest<'_>) -> bool {
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                self.at(&[1, 0, 1, 0], irow);
                self.at(&[1, 0, 0, 1], jcol);
            }
            SparsityRequest::Values { values } => {
                let x = x.unwrap();
                values.copy_from_slice(&[2.0, x[1] * x[1], 1.0, 2.0 * x[0] * x[1]]);
            }
        }
        true
    }
    fn eval_h(
        &mut self,
        x: Option<&[Number]>,
        _: bool,
        s: Number,
        l: Option<&[Number]>,
        _: bool,
        mode: SparsityRequest<'_>,
    ) -> bool {
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                self.at(&[1, 0, 1], irow);
                self.at(&[1, 0, 0], jcol);
            }
            SparsityRequest::Values { values } => {
                let (x, l) = (x.unwrap(), l.unwrap());
                values.copy_from_slice(&[
                    2.0 * l[0] * x[0],
                    s * 6.0 * x[0] * x[1],
                    s * 3.0 * x[0] * x[0] + 2.0 * l[0] * x[1],
                ]);
            }
        }
        true
    }
    fn get_scaling_parameters(&mut self, r: ScalingRequest<'_>) -> bool {
        *r.obj_scaling = 3.0;
        *r.use_x_scaling = true;
        r.x_scaling.copy_from_slice(&[5.0, 7.0]);
        *r.use_g_scaling = true;
        r.g_scaling.copy_from_slice(&[11.0, 13.0]);
        true
    }
    fn finalize_solution(&mut self, s: Solution<'_>, _: &IpoptData, _: &IpoptCq) {
        *self.back.borrow_mut() = [s.x, s.z_l, s.z_u, s.g, s.lambda, &[s.obj_value]]
            .map(<[Number]>::to_vec)
            .to_vec();
    }
}

const X: [Number; 2] = [1024.0, 0.125];
const F: Number = 32.0;
const G: [Number; 2] = [0.5, 256.0];

type Back = Rc<RefCell<Vec<Vec<Number>>>>;

fn wrapped(style: IndexStyle) -> (UnitsTnlp, Back) {
    let back = Back::default();
    let mut model = Model {
        style,
        back: Rc::clone(&back),
    };
    let info = model.get_nlp_info().unwrap();
    let units = Units {
        x: X.to_vec(),
        f: F,
        g: G.to_vec(),
    };
    let t = UnitsTnlp::new(Rc::new(RefCell::new(model)), units, &info);
    (t, back)
}

fn close(a: &[Number], b: &[Number]) {
    assert_eq!(a.len(), b.len());
    for (a, b) in a.iter().zip(b) {
        assert!((a - b).abs() <= 1e-6 * b.abs().max(1e-3), "{a} against {b}");
    }
}

/// Dense `rows × 2` matrix of the triplets the wrapper reports.
fn dense(
    rows: usize,
    off: Index,
    nnz: usize,
    mut eval: impl FnMut(SparsityRequest<'_>) -> bool,
) -> Vec<[Number; 2]> {
    let (mut i, mut j, mut v) = (vec![0; nnz], vec![0; nnz], vec![0.0; nnz]);
    assert!(eval(SparsityRequest::Structure {
        irow: &mut i,
        jcol: &mut j
    }));
    assert!(eval(SparsityRequest::Values { values: &mut v }));
    let mut out = vec![[0.0; 2]; rows];
    for ((i, j), v) in i.iter().zip(&j).zip(&v) {
        out[(i - off) as usize][(j - off) as usize] += v;
    }
    out
}

#[test]
fn values_and_derivatives_agree() {
    for style in [IndexStyle::C, IndexStyle::Fortran] {
        let (mut t, _) = wrapped(style);
        let off = Index::from(style == IndexStyle::Fortran);
        let u = [1.5, 0.7];
        let at = [u[0] / X[0], u[1] / X[1]];
        assert_eq!(t.eval_f(&at, true), Some(F * (u[0].powi(3) * u[1] + u[0])));
        let mut g = [0.0; 2];
        assert!(t.eval_g(&at, true, &mut g));
        assert_eq!(g, [G[0] * (u[0] * u[1] * u[1]), G[1] * (u[0] + 2.0 * u[1])]);

        let lambda = [0.3, -0.2];
        let jac = dense(2, off, 4, |m| t.eval_jac_g(Some(&at), true, m));
        let hess = dense(2, off, 3, |m| {
            t.eval_h(Some(&at), true, 1.7, Some(&lambda), true, m)
        });
        let mut grad = [0.0; 2];
        assert!(t.eval_grad_f(&at, true, &mut grad));
        for j in 0..2 {
            let h = 1e-6 * at[j];
            let side = |t: &mut UnitsTnlp, s: Number| {
                let mut p = at;
                p[j] += s * h;
                let (mut g, mut d) = ([0.0; 2], [0.0; 2]);
                let f = t.eval_f(&p, true).unwrap();
                assert!(t.eval_g(&p, true, &mut g) && t.eval_grad_f(&p, true, &mut d));
                let jac = dense(2, off, 4, |m| t.eval_jac_g(Some(&p), true, m));
                // The gradient of the Lagrangian.
                let l = [0, 1].map(|k| 1.7 * d[k] + lambda[0] * jac[0][k] + lambda[1] * jac[1][k]);
                (f, g, l)
            };
            let (a, b) = (side(&mut t, 1.0), side(&mut t, -1.0));
            close(&[grad[j]], &[(a.0 - b.0) / (2.0 * h)]);
            for i in 0..2 {
                close(&[jac[i][j]], &[(a.1[i] - b.1[i]) / (2.0 * h)]);
                let lower = if i >= j { hess[i][j] } else { hess[j][i] };
                close(&[lower], &[(a.2[i] - b.2[i]) / (2.0 * h)]);
            }
        }
    }
}

#[test]
fn bounds_and_start_are_stated_in_the_units() {
    let (mut t, _) = wrapped(IndexStyle::C);
    let (mut x_l, mut x_u, mut g_l, mut g_u) = ([0.0; 2], [0.0; 2], [0.0; 2], [0.0; 2]);
    assert!(t.get_bounds_info(BoundsInfo {
        x_l: &mut x_l,
        x_u: &mut x_u,
        g_l: &mut g_l,
        g_u: &mut g_u,
    }));
    // A limit that stands for none is not measured in anything.
    assert_eq!((x_l, x_u), ([0.5 / X[0], -2e19], [2e19, 2e19]));
    assert_eq!((g_l, g_u), ([G[0], -3.0 * G[1]], [2.0 * G[0], 2e19]));

    let (mut x, mut z_l, mut z_u, mut lambda) = ([0.0; 2], [0.0; 2], [0.0; 2], [0.0; 2]);
    assert!(t.get_starting_point(StartingPoint {
        init_x: true,
        x: &mut x,
        init_z: true,
        z_l: &mut z_l,
        z_u: &mut z_u,
        init_lambda: true,
        lambda: &mut lambda,
    }));
    close(&x, &[1.5 / X[0], 0.7 / X[1]]);
    close(&z_l, &[0.4 * F * X[0], 0.0]);
    close(&lambda, &[0.3 * F / G[0], -0.2 * F / G[1]]);
}

/// The model's factors are for its own quantities: `3 f`, `5 x0`, `11 g0`.
#[test]
fn the_models_scaling_factors_still_scale_the_same_quantities() {
    let (mut t, _) = wrapped(IndexStyle::C);
    let (mut obj, mut use_x, mut use_g) = (1.0, false, false);
    let (mut x, mut g, mut given) = ([1.0; 2], [1.0; 2], [true; 2]);
    assert!(t.get_scaling_parameters(ScalingRequest {
        obj_scaling: &mut obj,
        use_x_scaling: &mut use_x,
        x_scaling: &mut x,
        use_g_scaling: &mut use_g,
        g_scaling: &mut g,
        g_scaling_given: &mut given,
    }));
    assert!(use_x && use_g);
    assert_eq!(obj * F, 3.0);
    assert_eq!([x[0] / X[0], x[1] / X[1]], [5.0, 7.0]);
    assert_eq!([g[0] * G[0], g[1] * G[1]], [11.0, 13.0]);
}

#[test]
fn the_answer_goes_back_in_the_models_units() {
    let (mut t, back) = wrapped(IndexStyle::C);
    t.finalize_solution(
        Solution {
            status: pounce_nlp::alg_types::SolverReturn::Success,
            x: &[1.5 / X[0], 0.7 / X[1]],
            z_l: &[0.4 * F * X[0], 0.0],
            z_u: &[0.0, 0.6 * F * X[1]],
            g: &[0.735 * G[0], 2.9 * G[1]],
            lambda: &[0.3 * F / G[0], -0.2 * F / G[1]],
            obj_value: 3.8625 * F,
        },
        &IpoptData::default(),
        &IpoptCq::default(),
    );
    let want = [
        vec![1.5, 0.7],
        vec![0.4, 0.0],
        vec![0.0, 0.6],
        vec![0.735, 2.9],
        vec![0.3, -0.2],
        vec![3.8625],
    ];
    for (got, want) in back.borrow().iter().zip(&want) {
        close(got, want);
    }
    assert_eq!(back.borrow().len(), want.len());
}
