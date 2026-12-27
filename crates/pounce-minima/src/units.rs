//! The units a search runs in.
//!
//! The search and its local solves compare with fixed numbers: a solve stops at
//! a residual of `1e-8`, a curvature below `1e-6` is flat, a flooding bump
//! without a Hessian is `2` high. On a model in SI units, with lengths of
//! `1e-10` m and energies of `1e-19` J, each of them is met by every point of
//! the box, and saddles and slopes came back as minima.
//!
//! [`Units::of`] reads the sizes of the problem off its box and off its
//! derivatives at a few sampled points. Where they are far from `1` the search
//! runs on [`pounce_nlp::units_tnlp::UnitsTnlp`], the same problem with its variables, objective and
//! rows measured in those sizes, and everything it reports is converted back.
//! A problem of ordinary size is searched as it is.

use crate::options::{Method, MinimaOptions};
use crate::sampling::Sampler;
use pounce_common::types::{Index, Number};
use pounce_nlp::tnlp::{NlpInfo, SparsityRequest, TNLP};
use pounce_nlp::units_tnlp::{Units, index_offset, power_of_two};
use std::cell::RefCell;
use std::ops::RangeInclusive;
use std::rc::Rc;

/// Box widths that are left alone. A wide box is more often a loose limit than
/// the size of its variable, so the upper end is generous.
const WIDTHS: RangeInclusive<Number> = 1e-2..=1e6;
/// The width a box is scaled to, about.
const WIDTH: Number = 4.0;
/// Sizes of `∇f` and of a constraint's gradient, per unit of the scaled
/// variables, that are left alone.
const SLOPES: RangeInclusive<Number> = 1e-4..=1e6;
/// Points sampled for a size out of [`SLOPES`].
const SAMPLES: usize = 9;
/// The sampled slopes of a function that has a size are within this factor of
/// their median. Those of a well in a plain, which is flat to `1e-20` nearly
/// everywhere and has slope 1 where it matters, are not.
const SPREAD: Number = 1e4;

/// Dimensions and bounds, as the search has read them.
pub(crate) struct Shape<'a> {
    pub(crate) info: &'a NlpInfo,
    pub(crate) x0: &'a [Number],
    pub(crate) x_l: &'a [Number],
    pub(crate) x_u: &'a [Number],
    pub(crate) has_box: bool,
}

/// What a search asks of [`Units`].
pub(crate) trait SearchUnits: Sized {
    /// The units of `base`, or `None` if it is of ordinary size. Samples it only
    /// if its derivatives at `x0` are not.
    fn of(
        base: &Rc<RefCell<dyn TNLP>>,
        p: &Shape<'_>,
        cfg: &MinimaOptions,
        should_stop: &dyn Fn() -> bool,
    ) -> Option<Self>;

    /// `cfg` with the lengths and heights it gives, which are in the caller's
    /// units, in these. A length shared by all variables becomes one of each.
    /// `step` and `psd_tol` have no field of that kind and stay as they are.
    fn options(&self, cfg: &MinimaOptions) -> MinimaOptions;

    /// What `tol`, a curvature in the caller's units, is along each variable.
    fn curvature(&self, tol: Number) -> Vec<Number>;
}

impl SearchUnits for Units {
    fn of(
        base: &Rc<RefCell<dyn TNLP>>,
        p: &Shape<'_>,
        cfg: &MinimaOptions,
        should_stop: &dyn Fn() -> bool,
    ) -> Option<Units> {
        let (n, m) = (p.info.n as usize, p.info.m as usize);
        // Without a box nothing says how long the variables are.
        let x: Vec<Number> = (0..n)
            .map(|j| p.x_u[j] - p.x_l[j])
            .map(|w| {
                if p.has_box && w > 0.0 && !WIDTHS.contains(&w) {
                    power_of_two(w / WIDTH)
                } else {
                    1.0
                }
            })
            .collect();
        let mut units = Units {
            x,
            f: 1.0,
            g: vec![1.0; m],
        };
        if should_stop() {
            return units.used();
        }
        let first = slopes(base, p, &units.x, p.x0);
        let ordinary = |v: &Number| SLOPES.contains(v);
        if !first.iter().all(ordinary) {
            // A sampler of its own: the search's draws the same starts whether
            // or not the problem is measured first.
            let mut sampler = Sampler::new(cfg.seed, true);
            let mut seen: Vec<Vec<Number>> = first.iter().map(|v| vec![*v]).collect();
            for _ in 0..SAMPLES {
                if should_stop() {
                    break;
                }
                let at = sampler.sample(p.x0, p.x_l, p.x_u, p.has_box, 1.0);
                for (s, v) in seen.iter_mut().zip(slopes(base, p, &units.x, &at)) {
                    s.push(v);
                }
            }
            let size = |v: &mut Vec<Number>| {
                v.retain(|v| v.is_finite() && *v > 0.0);
                v.sort_by(Number::total_cmp);
                let (max, mid) = (v.last()?, v.get(v.len() / 2)?);
                (!ordinary(mid) && *max <= SPREAD * mid).then(|| power_of_two(1.0 / mid))
            };
            let factors: Vec<Number> = seen.iter_mut().map(|v| size(v).unwrap_or(1.0)).collect();
            units.f = factors[0];
            units.g.copy_from_slice(&factors[1..]);
        }
        units.used()
    }

    fn options(&self, cfg: &MinimaOptions) -> MinimaOptions {
        let height = |v: Option<f64>| v.map(|v| v * self.f);
        let lengths = |all: Option<f64>, each: &Option<Vec<f64>>| {
            each.as_ref()
                .map(|v| self.enter(v))
                .or_else(|| all.map(|v| self.x.iter().map(|u| v / u).collect()))
        };
        MinimaOptions {
            sigma_per_dim: lengths(cfg.sigma, &cfg.sigma_per_dim),
            length_per_dim: lengths(cfg.length, &cfg.length_per_dim),
            amplitude: height(cfg.amplitude),
            amp_fallback: height(cfg.amp_fallback),
            // A pole is added to `f`, or to `(f − f_ref)²` in a tunnel.
            eta: match cfg.method {
                Method::Tunneling => height(height(cfg.eta)),
                _ => height(cfg.eta),
            },
            temperature: height(cfg.temperature),
            ..cfg.clone()
        }
    }

    fn curvature(&self, tol: Number) -> Vec<Number> {
        self.x.iter().map(|u| tol * self.f * u * u).collect()
    }
}

/// `max_i |∂_i f| x_i` at `at`, then the same of every constraint. NaN for one
/// that could not be evaluated.
fn slopes(
    base: &Rc<RefCell<dyn TNLP>>,
    p: &Shape<'_>,
    x_unit: &[Number],
    at: &[Number],
) -> Vec<Number> {
    let (n, m, nnz) = (
        p.info.n as usize,
        p.info.m as usize,
        p.info.nnz_jac_g as usize,
    );
    let mut out = vec![Number::NAN; m + 1];
    let mut b = base.borrow_mut();
    let mut grad = vec![0.0; n];
    if b.eval_grad_f(at, true, &mut grad) {
        out[0] = grad
            .iter()
            .zip(x_unit)
            .fold(0.0, |a: Number, (g, u)| a.max((g * u).abs()));
    }
    if m == 0 {
        return out;
    }
    let mut irow = vec![0 as Index; nnz];
    let mut jcol = vec![0 as Index; nnz];
    let mut vals = vec![0.0; nnz];
    let structure = SparsityRequest::Structure {
        irow: &mut irow,
        jcol: &mut jcol,
    };
    if b.eval_jac_g(None, false, structure)
        && b.eval_jac_g(
            Some(at),
            false,
            SparsityRequest::Values { values: &mut vals },
        )
    {
        let offset = index_offset(p.info);
        out[1..].fill(0.0);
        for ((&i, &j), v) in irow.iter().zip(&jcol).zip(vals) {
            let size = &mut out[1 + i as usize - offset];
            *size = size.max((v * x_unit[j as usize - offset]).abs());
        }
    }
    out
}
