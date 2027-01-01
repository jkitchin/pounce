//! Rays for cone blocks that their constant rows alone make infeasible.
//!
//! A row with no variable in it pins its slack at `h_i`. Where the pinned
//! slacks of one PSD, exponential or power block cannot be completed to a point
//! of the cone, some `z ∈ K*` that is zero on the other rows has `hᵀz < 0`, and
//! `(0, z)` is an exact Farkas certificate: `Gᵀz` is identically zero. See
//! `ipm::constant_row_certificate`, which has the orthant and second-order
//! cases and says why the iteration cannot certify any of them.

use crate::cones::ConeSpec;
use crate::cones::psd::svec_index;
use crate::presolve::EMPTY_ROW_TOL;
use pounce_linalg::symmetric_eigen;

/// `z ∈ K*` at unit `∞`-norm, zero on every row with `used`, with `hᵀz < 0` by
/// more than `EMPTY_ROW_TOL × (1 + Σ|hᵢzᵢ|)`; `None` if none of the rays tried
/// is one.
///
/// The rays tried leave out what only a limit of rays proves, such as
/// `|x| ≤ y^α z^{1−α}` with `y = 0`, `x = 1` and `z` free.
pub(crate) fn separating_ray(spec: &ConeSpec, h: &[f64], used: &[bool]) -> Option<Vec<f64>> {
    let constant = |i: usize| !used[i];
    if (0..h.len()).any(|i| constant(i) && !h[i].is_finite()) {
        return None;
    }
    let rays = match *spec {
        ConeSpec::Psd(n) => psd_rays(n, h, &constant),
        ConeSpec::Exponential => exponential_rays(h, &constant),
        ConeSpec::Power(alpha) => power_rays(alpha, h, &constant),
        ConeSpec::Nonneg(_) | ConeSpec::SecondOrder(_) => Vec::new(),
    };
    rays.into_iter()
        .filter_map(|z| {
            let size = z.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            if !(size > 0.0 && size.is_finite()) {
                return None;
            }
            let z: Vec<f64> = z.iter().map(|v| v / size).collect();
            let (value, terms) = (z.iter().zip(h))
                .filter(|(z, _)| **z != 0.0)
                .fold((0.0, 0.0), |(v, t), (z, h)| (v + z * h, t + (z * h).abs()));
            (-value > EMPTY_ROW_TOL * (1.0 + terms)).then_some((value, z))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, z)| z)
}

/// `svec(vvᵀ)` for the lowest eigenvector `v` of principal submatrices all of
/// whose entries are constant: each constant `1×1` and `2×2` one, and from
/// every index the one that taking each later index that fits leads to.
fn psd_rays(n: usize, h: &[f64], constant: &dyn Fn(usize) -> bool) -> Vec<Vec<f64>> {
    let at = |i: usize, j: usize| svec_index(n, i.max(j), i.min(j));
    let entry = |i: usize, j: usize| {
        let r = if i == j {
            1.0
        } else {
            std::f64::consts::FRAC_1_SQRT_2
        };
        r * h[at(i, j)]
    };
    let fixed: Vec<usize> = (0..n).filter(|&i| constant(at(i, i))).collect();
    let mut sets: Vec<Vec<usize>> = Vec::new();
    let mut large: Vec<Vec<usize>> = Vec::new();
    for (k, &i) in fixed.iter().enumerate() {
        if entry(i, i) < 0.0 {
            sets.push(vec![i]);
        }
        let mut all = vec![i];
        for &j in &fixed[k + 1..] {
            if constant(at(i, j)) && entry(i, j).powi(2) > entry(i, i) * entry(j, j) {
                sets.push(vec![i, j]);
            }
            if all.iter().all(|&l| constant(at(l, j))) {
                all.push(j);
            }
        }
        if all.len() > 2 && !large.iter().any(|l| all.iter().all(|i| l.contains(i))) {
            large.push(all);
        }
    }
    sets.append(&mut large);
    let ray = |set: Vec<usize>| {
        let k = set.len();
        let mut m = vec![0.0; k * k];
        for (a, &i) in set.iter().enumerate() {
            for (b, &j) in set.iter().enumerate() {
                m[a * k + b] = entry(i, j);
            }
        }
        let (mut vals, mut vecs) = (vec![0.0; k], vec![0.0; k * k]);
        if !symmetric_eigen(&m, k, &mut vals, &mut vecs) || vals[0] >= 0.0 {
            return None;
        }
        // Column-major, in ascending order.
        let v = &vecs[..k];
        let mut z = vec![0.0; h.len()];
        for (a, &i) in set.iter().enumerate() {
            for (b, &j) in set.iter().enumerate().take(a + 1) {
                let r = if a == b {
                    1.0
                } else {
                    std::f64::consts::SQRT_2
                };
                z[at(i, j)] = r * v[a] * v[b];
            }
        }
        Some(z)
    };
    sets.into_iter().filter_map(ray).collect()
}

/// `K = cl{(x, y, z) : y e^{x/y} ≤ z, y > 0}`. Its dual holds `(0, 1, 0)`,
/// `(0, 0, 1)` and, for every `r`, `(−1, r − 1, e^{−r})`: the plane that touches
/// `K` along `x/y = r`.
fn exponential_rays(h: &[f64], constant: &dyn Fn(usize) -> bool) -> Vec<Vec<f64>> {
    let (x, y, z) = (h[0], h[1], h[2]);
    let mut rays = sign_rays(constant);
    let touching = |r: f64| {
        let big = r.min(0.0).exp();
        vec![-big, big * (r - 1.0), (-r.max(0.0)).exp()]
    };
    if constant(0) && constant(2) {
        // `x ≤ y ln(z/y)` has its largest right side, `z/e`, at `y = z/e`.
        rays.push(vec![-1.0, 0.0, (-1.0_f64).exp()]);
        if constant(1) {
            // Least of the value `−x + (r − 1)y + e^{−r}z`, where the plane
            // touches beside the point, and, for `y = 0`, far enough out.
            rays.extend([(z / y).ln(), x / y, (2.0 * z / x).ln()].map(touching));
        }
    }
    rays
}

/// `K = {(x, y, z) : |x| ≤ y^α z^{1−α}, y, z ≥ 0}`. Its dual holds `(0, 1, 0)`,
/// `(0, 0, 1)` and, for every `k > 0`, `(±1, αk, (1 − α)k^{−α/(1−α)})`.
fn power_rays(alpha: f64, h: &[f64], constant: &dyn Fn(usize) -> bool) -> Vec<Vec<f64>> {
    let (x, y, z) = (h[0], h[1], h[2]);
    let mut rays = sign_rays(constant);
    if (0..3).all(constant) && x != 0.0 {
        let b = 1.0 - alpha;
        let ks = [
            // Least of the value `−|x| + αky + (1 − α)k^{−α/(1−α)}z`.
            (z / y).powf(b),
            // With one of `y`, `z` zero, where the other's term is `|x|/2`.
            x.abs() / (2.0 * alpha * y),
            (2.0 * b * z / x.abs()).powf(b / alpha),
            1.0,
        ];
        rays.extend(
            ks.into_iter()
                .filter(|k| *k > 0.0 && k.is_finite())
                .map(|k| vec![-x.signum(), alpha * k, b * k.powf(-alpha / b)]),
        );
    }
    rays
}

/// Both cones ask for `y ≥ 0` and `z ≥ 0`.
fn sign_rays(constant: &dyn Fn(usize) -> bool) -> Vec<Vec<f64>> {
    (1..3)
        .filter(|&i| constant(i))
        .map(|i| (0..3).map(|j| f64::from(u8::from(i == j))).collect())
        .collect()
}
