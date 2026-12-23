//! The second-order test that tells a constrained minimum from a saddle
//! (gh#1426).
//!
//! At a stationary point the Hessian that has to be positive semidefinite is
//! the *Lagrangian's*, and only along the directions the active constraints
//! leave open. The objective's own Hessian says neither: `-(x - 0.3)²` on
//! `[0, 1]` is concave everywhere and has a minimum at each bound.

use pounce_common::types::Number;

/// How close to a limit counts as on it, relative to `max(1, |limit|)`. Loose
/// on purpose: an interior-point answer sits a barrier width off its bound,
/// and a limit counted by mistake gets a zero multiplier, which [`STRONG`]
/// then treats as inactive.
const ACTIVE_TOL: Number = 1e-5;

/// A multiplier below this share of the gradient scale does not hold its
/// constraint shut. Such a weakly active limit leaves the direction off it
/// open, so its direction stays in the test.
const STRONG: Number = 1e-6;

/// Stationarity the fitted multipliers must reach, relative to the gradient
/// scale, before the active set is believed.
const FIT_TOL: Number = 1e-3;

/// Relative cut below which a constraint gradient counts as dependent on the
/// ones before it.
const RANK_TOL: Number = 1e-6;

/// Which limits hold a point, for a variable or a constraint row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Activity {
    Inactive,
    /// On an inequality limit; whether it matters depends on its multiplier.
    Limit,
    /// An equality (or a fixed variable): closed whatever the multiplier.
    Equality,
}

fn activity(v: Number, lo: Number, hi: Number, inf: Number) -> Activity {
    if lo == hi {
        return Activity::Equality;
    }
    let near = |b: Number| b.abs() < inf && (v - b).abs() <= ACTIVE_TOL * b.abs().max(1.0);
    if near(lo) || near(hi) {
        Activity::Limit
    } else {
        Activity::Inactive
    }
}

/// First-order data of the problem at one point. `jac` is row-major `m×n`.
pub struct Point<'a> {
    pub x: &'a [Number],
    pub x_l: &'a [Number],
    pub x_u: &'a [Number],
    pub g: &'a [Number],
    pub g_l: &'a [Number],
    pub g_u: &'a [Number],
    pub grad: &'a [Number],
    pub jac: &'a [Number],
    /// Limits at or beyond this magnitude are absent.
    pub inf: Number,
}

/// What holds a stationary point: the constraint multipliers (`m` long, zero
/// off the active set) and an orthonormal basis of the closed directions.
pub struct Held {
    pub lambda: Vec<Number>,
    closed: Vec<Vec<Number>>,
}

fn dot(a: &[Number], b: &[Number]) -> Number {
    a.iter().zip(b).map(|(p, q)| p * q).sum()
}

fn norm(a: &[Number]) -> Number {
    dot(a, a).sqrt()
}

/// Fit multipliers to `∇f + Jᵀλ + z = 0` on the active set and collect the
/// directions it closes. `None` when no multipliers make the point stationary,
/// so the active set read off `p` cannot be the one holding it.
pub fn held(p: &Point<'_>) -> Option<Held> {
    let n = p.x.len();
    let m = p.g.len();
    let cols: Vec<Activity> = (0..n)
        .map(|i| activity(p.x[i], p.x_l[i], p.x_u[i], p.inf))
        .collect();
    let rows: Vec<(usize, Activity)> = (0..m)
        .map(|j| (j, activity(p.g[j], p.g_l[j], p.g_u[j], p.inf)))
        .filter(|&(_, a)| a != Activity::Inactive)
        .collect();
    let scale = p.grad.iter().fold(1.0, |a: Number, v| a.max(v.abs()));

    // A bound's multiplier takes up whatever is left in its own column, so
    // only the columns off a bound determine the rows' multipliers.
    let free: Vec<usize> = (0..n).filter(|&i| cols[i] == Activity::Inactive).collect();
    let a: Vec<Vec<Number>> = rows
        .iter()
        .map(|&(j, _)| free.iter().map(|&i| p.jac[j * n + i]).collect())
        .collect();
    let b: Vec<Number> = free.iter().map(|&i| -p.grad[i]).collect();
    let fitted = least_squares(&a, &b)?;
    let mut lambda = vec![0.0; m];
    for (&(j, _), v) in rows.iter().zip(fitted) {
        lambda[j] = v;
    }

    let mut reduced = p.grad.to_vec();
    for &(j, _) in &rows {
        for (i, r) in reduced.iter_mut().enumerate() {
            *r += lambda[j] * p.jac[j * n + i];
        }
    }
    if free.iter().any(|&i| !(reduced[i].abs() <= FIT_TOL * scale)) {
        return None;
    }

    // Bounds first: their directions are exact coordinate vectors.
    let mut closed: Vec<Vec<Number>> = Vec::new();
    for i in 0..n {
        let shut = match cols[i] {
            Activity::Inactive => false,
            Activity::Limit => reduced[i].abs() > STRONG * scale,
            Activity::Equality => true,
        };
        if shut {
            let mut e = vec![0.0; n];
            e[i] = 1.0;
            closed.push(e);
        }
    }
    for &(j, act) in &rows {
        let row = &p.jac[j * n..(j + 1) * n];
        let size = norm(row);
        let shut = act == Activity::Equality || lambda[j].abs() * size > STRONG * scale;
        if !shut || size == 0.0 {
            continue;
        }
        let mut d: Vec<Number> = row.iter().map(|v| v / size).collect();
        // Twice: one pass of Gram-Schmidt loses orthogonality on a nearly
        // dependent row.
        for _ in 0..2 {
            for q in &closed {
                let c = dot(q, &d);
                d.iter_mut().zip(q).for_each(|(v, qv)| *v -= c * qv);
            }
        }
        let left = norm(&d);
        if left > RANK_TOL {
            d.iter_mut().for_each(|v| *v /= left);
            closed.push(d);
        }
    }
    Some(Held { lambda, closed })
}

/// Minimum-norm `λ` minimizing `‖Aᵀλ − b‖`, with `a` holding `A`'s rows.
fn least_squares(a: &[Vec<Number>], b: &[Number]) -> Option<Vec<Number>> {
    let k = b.len();
    if a.is_empty() || k == 0 {
        return Some(vec![0.0; a.len()]);
    }
    // `λ = A (AᵀA)⁺ b`, on rows of unit length so that a row's units do not
    // decide its rank.
    let sizes: Vec<Number> = a.iter().map(|r| norm(r)).collect();
    let mut ata = vec![0.0; k * k];
    for (r, &s) in a.iter().zip(&sizes) {
        if s == 0.0 {
            continue;
        }
        for i in 0..k {
            for j in 0..k {
                ata[i * k + j] += r[i] / s * (r[j] / s);
            }
        }
    }
    let mut w = vec![0.0; k];
    let mut v = vec![0.0; k * k];
    if !pounce_linalg::symmetric_eigen(&ata, k, &mut w, &mut v) {
        return None;
    }
    let cut = RANK_TOL * RANK_TOL * w.iter().fold(0.0, |a: Number, e| a.max(e.abs()));
    let mut y = vec![0.0; k];
    for (e, &we) in w.iter().enumerate() {
        if we > cut {
            // Eigenvectors are the columns of the column-major `v`.
            let q = &v[e * k..(e + 1) * k];
            let c = dot(q, b) / we;
            y.iter_mut().zip(q).for_each(|(yi, qi)| *yi += c * qi);
        }
    }
    Some(
        a.iter()
            .zip(&sizes)
            .map(|(r, &s)| if s == 0.0 { 0.0 } else { dot(r, &y) / (s * s) })
            .collect(),
    )
}

/// Smallest eigenvalue of the row-major `n×n` symmetric `h` on the directions
/// `held` leaves open; `+∞` when it leaves none. `None` if the
/// eigendecomposition fails.
pub fn min_open_curvature(h: &[Number], n: usize, held: Option<&Held>) -> Option<Number> {
    let closed = held.map_or(&[][..], |h| &h.closed);
    if closed.len() >= n {
        return Some(Number::INFINITY);
    }
    let mut a = h.to_vec();
    if !closed.is_empty() {
        // `P H P + c (I − P)`, with `P` the projector onto the open
        // directions: the closed ones move to the eigenvalue `c`, above
        // everything `H` has.
        for q in closed {
            for r in a.chunks_exact_mut(n) {
                let c = dot(r, q);
                r.iter_mut().zip(q).for_each(|(v, qv)| *v -= c * qv);
            }
        }
        for q in closed {
            let mut c = vec![0.0; n];
            for (r, qi) in a.chunks_exact(n).zip(q) {
                c.iter_mut().zip(r).for_each(|(cj, v)| *cj += qi * v);
            }
            for (r, qi) in a.chunks_exact_mut(n).zip(q) {
                r.iter_mut().zip(&c).for_each(|(v, cj)| *v -= qi * cj);
            }
        }
        let above = 1.0 + norm(h);
        for q in closed {
            for (r, qi) in a.chunks_exact_mut(n).zip(q) {
                r.iter_mut()
                    .zip(q)
                    .for_each(|(v, qj)| *v += above * qi * qj);
            }
        }
    }
    let mut w = vec![0.0; n];
    let mut v = vec![0.0; n * n];
    pounce_linalg::symmetric_eigen(&a, n, &mut w, &mut v)
        .then(|| w.iter().cloned().fold(Number::INFINITY, Number::min))
}

#[cfg(test)]
mod tests {
    use super::*;

    const INF: Number = 1e19;

    fn point<'a>(
        x: &'a [Number],
        bx: (&'a [Number], &'a [Number]),
        g: (&'a [Number], &'a [Number], &'a [Number]),
        grad: &'a [Number],
        jac: &'a [Number],
    ) -> Point<'a> {
        Point {
            x,
            x_l: bx.0,
            x_u: bx.1,
            g: g.0,
            g_l: g.1,
            g_u: g.2,
            grad,
            jac,
            inf: INF,
        }
    }

    const NO_ROWS: (&[Number], &[Number], &[Number]) = (&[], &[], &[]);
    const FREE2: (&[Number], &[Number]) = (&[-INF, -INF], &[INF, INF]);

    #[test]
    fn nothing_active_is_the_plain_eigenvalue() {
        let h = [1.0, 2.0, 2.0, 1.0];
        let held = held(&point(&[0.0, 0.0], FREE2, NO_ROWS, &[0.0, 0.0], &[])).unwrap();
        for held in [None, Some(&held)] {
            let e = min_open_curvature(&h, 2, held).unwrap();
            assert!((e + 1.0).abs() < 1e-12, "{e}");
        }
    }

    /// `x₀` on its lower bound with curvature `diag(-2, h₁)`: a bound with a
    /// multiplier closes `x₀`, one without does not, and `x₁` always counts.
    #[test]
    fn a_bound_closes_its_direction_only_with_a_multiplier() {
        let bx: (&[Number], &[Number]) = (&[0.0, -INF], &[1.0, INF]);
        for (g0, h1, want) in [(0.6, 3.0, 3.0), (0.6, -5.0, -5.0), (0.0, 3.0, -2.0)] {
            let grad = [g0, 0.0];
            let held = held(&point(&[1e-8, 0.4], bx, NO_ROWS, &grad, &[])).unwrap();
            let e = min_open_curvature(&[-2.0, 0.0, 0.0, h1], 2, Some(&held)).unwrap();
            assert!((e - want).abs() < 1e-12, "{e} vs {want}");
        }
    }

    #[test]
    fn a_fixed_variable_is_closed_without_a_multiplier() {
        let bx: (&[Number], &[Number]) = (&[2.0, -INF], &[2.0, INF]);
        let held = held(&point(&[2.0, 0.0], bx, NO_ROWS, &[0.0, 0.0], &[])).unwrap();
        let e = min_open_curvature(&[-2.0, 0.0, 0.0, 1.0], 2, Some(&held)).unwrap();
        assert!((e - 1.0).abs() < 1e-12, "{e}");
    }

    /// The two points of gh#1426's circle model: `x³ − 3xy²` on
    /// `x² + y² = 1` at `(-1, 0)` (minimum) and `(1, 0)` (maximum).
    #[test]
    fn a_curved_equality_uses_the_lagrangian_on_its_tangent() {
        for (x, lam, want) in [(-1.0, 1.5, 9.0), (1.0, -1.5, -9.0)] {
            let at = [x, 0.0];
            let jac = [2.0 * x, 0.0];
            let p = point(&at, FREE2, (&[1.0], &[1.0], &[1.0]), &[3.0, 0.0], &jac);
            let held = held(&p).unwrap();
            assert!((held.lambda[0] - lam).abs() < 1e-12);
            let h = [6.0 * x + 2.0 * lam, 0.0, 0.0, -6.0 * x + 2.0 * lam];
            let e = min_open_curvature(&h, 2, Some(&held)).unwrap();
            assert!((e - want).abs() < 1e-12, "{e} vs {want}");
        }
    }

    /// An inequality row, active with a multiplier, active without, and slack.
    #[test]
    fn an_inequality_row_closes_only_when_it_pushes() {
        let h = [-1.0, 0.0, 0.0, 4.0];
        for (g, gx, want) in [(0.0, 1.0, 4.0), (0.0, 0.0, -1.0), (0.5, 0.0, -1.0)] {
            let grad = [gx, 0.0];
            let (at, row) = ([g, 0.0], [g]);
            let p = point(&at, FREE2, (&row, &[0.0], &[INF]), &grad, &[1.0, 0.0]);
            let held = held(&p).unwrap();
            let e = min_open_curvature(&h, 2, Some(&held)).unwrap();
            assert!((e - want).abs() < 1e-12, "{e} vs {want}");
        }
    }

    /// A repeated row (no unique multiplier) closes one direction, not two,
    /// and a vertex closes everything.
    #[test]
    fn dependent_rows_and_vertices() {
        let g: (&[Number], &[Number], &[Number]) = (&[0.0, 0.0], &[0.0, 0.0], &[INF, INF]);
        let twice = [1.0, 1.0, 2.0, 2.0];
        let p = point(&[0.0, 0.0], FREE2, g, &[1.0, 1.0], &twice);
        let h = held(&p).unwrap();
        assert_eq!(h.closed.len(), 1);
        let e = min_open_curvature(&[-1.0, 0.0, 0.0, -1.0], 2, Some(&h)).unwrap();
        assert!((e + 1.0).abs() < 1e-12, "{e}");

        let vertex = [1.0, 0.0, 0.0, 1.0];
        let h = held(&point(&[0.0, 0.0], FREE2, g, &[1.0, 1.0], &vertex)).unwrap();
        assert_eq!(
            min_open_curvature(&[-1.0, 0.0, 0.0, -1.0], 2, Some(&h)),
            Some(Number::INFINITY)
        );
    }

    #[test]
    fn a_point_no_multiplier_explains_has_no_active_set() {
        assert!(held(&point(&[0.5, 0.0], FREE2, NO_ROWS, &[1.0, 0.0], &[])).is_none());
    }
}
