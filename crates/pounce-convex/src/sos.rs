//! Sum-of-squares (SOS) **global lower bounds** for polynomial minimization
//! — the first step of polynomial global optimization on the SDP solver.
//!
//! For a polynomial `p(x)`, the SOS relaxation of `min_x p(x)` is
//!
//! ```text
//!   max γ   s.t.   p(x) − γ  is a sum of squares,
//! ```
//!
//! and `p(x) − γ` is SOS iff there is a PSD Gram matrix `Q ⪰ 0` with
//! `p(x) − γ = z(x)ᵀ Q z(x)`, where `z(x)` is the vector of monomials up to
//! degree `d = ⌈deg p / 2⌉`. Matching the coefficient of each monomial `xᵅ`
//! turns this into a semidefinite program:
//!
//! ```text
//!   max γ   s.t.   Σ_{βᵢ+βⱼ = α} Q_{ij} = p_α − γ·[α = 0],   Q ⪰ 0.
//! ```
//!
//! The optimal `γ*` is a **certified global lower bound**: `γ* ≤ min_x p(x)`
//! always, with equality whenever `p − p*` is itself SOS (e.g. univariate
//! polynomials, quadratics, and many low-degree cases — by Hilbert's
//! theorem not *every* nonnegative polynomial is SOS, so in general `γ*` can
//! be a strict lower bound). This is built as a conic program (one
//! [`crate::ConeSpec::Psd`] block plus coefficient-matching equalities) and
//! solved through [`crate::solve_socp_ipm`]'s engine, in the units
//! [`PolyProblem::equilibrated`] picks: a program made of a polynomial's
//! coefficients has no others, and a coefficient that is round-off is not one.

use crate::ConeSpec;
use crate::cones::psd::svec_index;
use crate::ipm::{QpOptions, solve_socp_ipm_as_scaled};
use crate::qp::{QpProblem, QpSolution, QpStatus, Triplet};
use pounce_linalg::symmetric_eigen;
use pounce_linsol::SparseSymLinearSolverInterface;
use std::collections::{BTreeMap, HashMap};

/// A sparse multivariate polynomial over `n_vars` variables: a list of
/// `(exponent vector, coefficient)` terms. The exponent vector has length
/// `n_vars`; e.g. over `(x, y)` the term `3·x²y` is `(vec![2, 1], 3.0)`.
#[derive(Debug, Clone)]
pub struct Polynomial {
    pub n_vars: usize,
    pub terms: Vec<(Vec<usize>, f64)>,
}

impl Polynomial {
    pub fn new(n_vars: usize, terms: Vec<(Vec<usize>, f64)>) -> Self {
        Polynomial { n_vars, terms }
    }

    /// Total degree (the largest term-exponent sum); `0` for a constant.
    pub fn degree(&self) -> usize {
        self.terms
            .iter()
            .map(|(e, _)| e.iter().sum::<usize>())
            .max()
            .unwrap_or(0)
    }

    /// Coefficients keyed by exponent vector (summing any duplicate terms).
    fn coeff_map(&self) -> HashMap<Vec<usize>, f64> {
        let mut m: HashMap<Vec<usize>, f64> = HashMap::new();
        for (e, c) in &self.terms {
            *m.entry(e.clone()).or_insert(0.0) += c;
        }
        m
    }

    /// Largest coefficient magnitude (∞-norm of the coefficient vector, after
    /// summing duplicate terms). `0.0` for the zero polynomial.
    fn coeff_inf_norm(&self) -> f64 {
        self.coeff_map().values().fold(0.0, |m, c| m.max(c.abs()))
    }

    /// Evaluate the polynomial at a point `x` (length `n_vars`).
    fn eval(&self, x: &[f64]) -> f64 {
        self.terms
            .iter()
            .map(|(e, c)| c * Self::monomial(e, x))
            .sum()
    }

    /// Triangle-inequality magnitude bound `Σ|cᵢ|·∏ₖ|xₖ|^{eₖ}` at `x` — an upper
    /// bound on `|eval(x)|` used to set a scale-invariant feasibility tolerance.
    fn eval_magnitude(&self, x: &[f64]) -> f64 {
        self.terms
            .iter()
            .map(|(e, c)| c.abs() * Self::monomial(e, x).abs())
            .sum()
    }

    /// An upper bound on the value at `x`: [`Self::eval`] and what rounding can
    /// have taken from it. Far out in a level valley a polynomial is the
    /// difference of large terms, and `eval` alone finds `-0.01` where it is `0`.
    fn eval_upper(&self, x: &[f64]) -> f64 {
        self.eval(x) + 16.0 * f64::EPSILON * self.eval_magnitude(x)
    }

    /// The partial derivative by variable `j`.
    fn derivative(&self, j: usize) -> Polynomial {
        let terms = self.terms.iter().filter(|(e, _)| e[j] > 0);
        Polynomial {
            n_vars: self.n_vars,
            terms: terms
                .map(|(e, c)| {
                    let mut lower = e.clone();
                    lower[j] -= 1;
                    (lower, c * e[j] as f64)
                })
                .collect(),
        }
    }

    /// `∏ₖ xₖ^{eₖ}` for a single exponent vector at `x`.
    fn monomial(e: &[usize], x: &[f64]) -> f64 {
        e.iter()
            .enumerate()
            .map(|(k, &pw)| x[k].powi(pw as i32))
            .product()
    }

    /// If this polynomial is a single variable bound `a·xⱼ + c ≥ 0`, the bound
    /// it imposes: `(j, value, is_upper)`.
    ///
    /// `a > 0` reads as the lower bound `xⱼ ≥ −c/a`, `a < 0` as the upper bound
    /// `xⱼ ≤ −c/a`. Anything else — two variables, a higher-degree term, an
    /// extra monomial — is not a box side and returns `None`. Used to find a
    /// variable's range for domain normalization (see
    /// [`PolyProblem::equilibrated`]).
    fn as_variable_bound(&self) -> Option<(usize, f64, bool)> {
        let mut linear: Option<(usize, f64)> = None;
        let mut constant = 0.0;
        for (e, c) in &self.coeff_map() {
            if *c == 0.0 {
                continue;
            }
            match e.iter().sum::<usize>() {
                0 => constant += c,
                1 => {
                    let j = e.iter().position(|&p| p == 1)?;
                    // A second linear term means two variables are coupled.
                    if linear.is_some() {
                        return None;
                    }
                    linear = Some((j, *c));
                }
                _ => return None,
            }
        }
        let (j, a) = linear?;
        Some((j, -constant / a, a < 0.0))
    }

    /// If this polynomial is `c − a·xⱼ² ≥ 0` with `a, c > 0`, the symmetric
    /// range it imposes: `(j, √(c/a))`, i.e. `|xⱼ| ≤ √(c/a)`.
    ///
    /// The idiomatic way to write a ball/box side in an SOS model, and common
    /// enough that missing it would leave obviously-bounded problems
    /// uncertifiable (`min −x s.t. 1 − x² ≥ 0` is the textbook example).
    fn as_variable_square_bound(&self) -> Option<(usize, f64)> {
        let mut square: Option<(usize, f64)> = None;
        let mut constant = 0.0;
        for (e, c) in &self.coeff_map() {
            if *c == 0.0 {
                continue;
            }
            match e.iter().sum::<usize>() {
                0 => constant += c,
                2 => {
                    // Must be `xⱼ²`, not a cross term `xⱼxₖ`.
                    let j = e.iter().position(|&p| p == 2)?;
                    if square.is_some() {
                        return None;
                    }
                    square = Some((j, *c));
                }
                _ => return None,
            }
        }
        let (j, a) = square?;
        // `c − a·xⱼ² ≥ 0` bounds xⱼ only when the square enters negatively and
        // the constant is nonnegative.
        if a >= 0.0 || constant < 0.0 {
            return None;
        }
        Some((j, (constant / -a).sqrt()))
    }

    /// Substitute `xⱼ = shiftⱼ + scaleⱼ·uⱼ` into this polynomial, returning it
    /// as a polynomial in `u`.
    ///
    /// Each monomial `∏ⱼ xⱼ^{eⱼ}` expands binomially, one variable at a time:
    /// `(shiftⱼ + scaleⱼuⱼ)^{eⱼ} = Σₖ C(eⱼ,k)·shiftⱼ^{eⱼ−k}·scaleⱼ^k·uⱼ^k`.
    /// Terms are accumulated through a `BTreeMap` so the result is ordered
    /// deterministically regardless of the input term order.
    fn affine_substitute(&self, shift: &[f64], scale: &[f64]) -> Polynomial {
        let n = self.n_vars;
        let mut acc: BTreeMap<Vec<usize>, f64> = BTreeMap::new();
        for (e, c) in &self.terms {
            let mut cur: Vec<(Vec<usize>, f64)> = vec![(vec![0usize; n], *c)];
            for j in 0..n {
                let ej = e[j];
                if ej == 0 {
                    continue;
                }
                let mut next = Vec::with_capacity(cur.len() * (ej + 1));
                let mut binom = 1.0_f64;
                for k in 0..=ej {
                    let w = binom * shift[j].powi((ej - k) as i32) * scale[j].powi(k as i32);
                    if w != 0.0 {
                        for (m, cc) in &cur {
                            let mut m2 = m.clone();
                            m2[j] += k;
                            next.push((m2, cc * w));
                        }
                    }
                    // C(e, k+1) = C(e, k)·(e−k)/(k+1).
                    binom = binom * (ej - k) as f64 / (k + 1) as f64;
                }
                cur = next;
            }
            for (m, cc) in cur {
                *acc.entry(m).or_insert(0.0) += cc;
            }
        }
        Polynomial {
            n_vars: n,
            terms: acc.into_iter().filter(|(_, c)| *c != 0.0).collect(),
        }
    }

    /// [`Self::affine_substitute`] without the coefficients that cancelled down
    /// to round-off: about its own minimizer a polynomial has terms that are
    /// zero, and `1e-14·u` is no term to fit a scale to.
    fn moved_to(&self, shift: &[f64], scale: &[f64]) -> Polynomial {
        let abs = |v: &[f64]| v.iter().map(|v| v.abs()).collect::<Vec<_>>();
        let sizes = Polynomial {
            n_vars: self.n_vars,
            terms: self
                .terms
                .iter()
                .map(|(e, c)| (e.clone(), c.abs()))
                .collect(),
        }
        .affine_substitute(&abs(shift), &abs(scale))
        .coeff_map();
        let mut moved = self.affine_substitute(shift, scale);
        moved
            .terms
            .retain(|(e, c)| c.abs() > 16.0 * f64::EPSILON * sizes[e]);
        moved
    }

    /// This polynomial with every coefficient divided by `s`.
    fn scaled(&self, s: f64) -> Polynomial {
        Polynomial {
            n_vars: self.n_vars,
            terms: self.terms.iter().map(|(e, c)| (e.clone(), c / s)).collect(),
        }
    }
}

/// A constrained polynomial program `min p(x) s.t. gᵢ(x) ≥ 0, hⱼ(x) = 0`.
#[derive(Debug, Clone)]
pub struct PolyProblem {
    pub n_vars: usize,
    pub objective: Polynomial,
    /// Inequality constraints `gᵢ(x) ≥ 0`.
    pub inequalities: Vec<Polynomial>,
    /// Equality constraints `hⱼ(x) = 0`.
    pub equalities: Vec<Polynomial>,
}

impl PolyProblem {
    pub fn new(objective: Polynomial) -> Self {
        let n_vars = objective.n_vars;
        PolyProblem {
            n_vars,
            objective,
            inequalities: Vec::new(),
            equalities: Vec::new(),
        }
    }

    /// Add an inequality `g(x) ≥ 0`.
    pub fn ge(mut self, g: Polynomial) -> Self {
        self.inequalities.push(g);
        self
    }

    /// Add an equality `h(x) = 0`.
    pub fn eq(mut self, h: Polynomial) -> Self {
        self.equalities.push(h);
        self
    }

    /// Whether a candidate point `x` lies in the feasible set
    /// `K = {gᵢ(x) ≥ 0, hⱼ(x) = 0}`, to a scale-invariant tolerance.
    ///
    /// Each constraint is judged on a *relative* margin: a point is infeasible
    /// only when `gᵢ(x) < −tol·(1 + ‖gᵢ‖(x))` (or `|hⱼ(x)| > tol·(1 + ‖hⱼ‖(x))`),
    /// where `‖·‖(x)` is the triangle-inequality magnitude bound at `x`. This
    /// tolerates the ~1e-4 inaccuracy of moment-extracted atoms (a binding
    /// constraint reads `gᵢ ≈ 0`) while still catching a clear violation.
    fn is_feasible(&self, x: &[f64], tol: f64) -> bool {
        let ineq_ok = self
            .inequalities
            .iter()
            .all(|g| g.eval(x) >= -tol * (1.0 + g.eval_magnitude(x)));
        let eq_ok = self
            .equalities
            .iter()
            .all(|h| h.eval(x).abs() <= tol * (1.0 + h.eval_magnitude(x)));
        ineq_ok && eq_ok
    }

    /// Coefficient-equilibrated copy for conditioning the moment SDP (gh #124),
    /// plus the objective scale `s_obj` by which a recovered lower bound must be
    /// multiplied to undo the scaling.
    ///
    /// Each polynomial is divided by its own largest coefficient magnitude.
    /// This is value- and minimizer-preserving: dividing the objective by a
    /// constant `s_obj > 0` divides every objective value (and hence the bound
    /// `γ*`) by `s_obj` without moving `argmin`, and dividing a constraint
    /// `gᵢ ≥ 0` / `hⱼ = 0` by a positive constant leaves the feasible set
    /// unchanged. The net effect is an O(1)-coefficient problem whose moment
    /// matrix stays well conditioned: on the standard degree-8 Goldstein-Price
    /// benchmark (coefficients spanning 144..23616) the raw problem returns NaN
    /// (`numerical_failure` / `iteration_limit`) while the equilibrated one
    /// certifies the exact bound in ~2 s. A zero/empty polynomial scales by
    /// `1.0` (nothing to do).
    fn equilibrated(&self) -> (PolyProblem, Rescaling) {
        self.equilibrated_about(None)
    }

    /// [`Self::equilibrated`] for a solution known to lie at `place`, a centre
    /// and a radius per variable: a variable without a box gets the one for its
    /// origin and at least the other for its scale.
    fn equilibrated_about(&self, place: Option<&[(f64, f64)]>) -> (PolyProblem, Rescaling) {
        let (mut shift, mut scale, boxed) = self.domain_normalization();
        let free: Vec<usize> = (0..self.n_vars).filter(|&j| !boxed[j]).collect();
        // Domain first, coefficients second: the substitution rewrites every
        // coefficient, so equilibrating before it would be undone.
        let mut moved = match place {
            None => self.map(|p| p.affine_substitute(&shift, &scale)),
            Some(place) => {
                for &j in &free {
                    shift[j] = place[j].0;
                }
                self.map(|p| p.moved_to(&shift, &scale))
            }
        };
        if !free.is_empty() {
            let mut r = moved.unboxed_scales(&free);
            for &j in &free {
                if let Some(place) = place {
                    r[j] = r[j].max(place[j].1.log2().ceil().exp2());
                }
                scale[j] = r[j];
            }
            moved = moved.map(|p| p.affine_substitute(&vec![0.0; self.n_vars], &r));
        }
        moved.in_units(shift, scale, free.is_empty())
    }

    /// This program in the units `x = shift + scale·u`.
    fn about(&self, shift: Vec<f64>, scale: Vec<f64>) -> (PolyProblem, Rescaling) {
        self.map(|p| p.moved_to(&shift, &scale))
            .in_units(shift, scale, false)
    }

    /// Divide each polynomial by its largest coefficient. The program is in the
    /// units `x = shift + scale·u` already.
    fn in_units(&self, shift: Vec<f64>, scale: Vec<f64>, boxed: bool) -> (PolyProblem, Rescaling) {
        let size = |p: &Polynomial| {
            let s = p.coeff_inf_norm();
            if s > 0.0 { s } else { 1.0 }
        };
        (
            self.map(|p| p.scaled(size(p))),
            Rescaling {
                s_obj: size(&self.objective),
                shift,
                scale,
                boxed,
            },
        )
    }

    /// Points of the feasible set with a low objective: where a local solve from
    /// each of `starts` ends, and what the constraints it violates could be worth
    /// there. Those that end outside the feasible set are left out.
    ///
    /// The method is an augmented Lagrangian: with `t = λ − ρ·c(x)`, clamped at
    /// zero for an inequality, it minimizes `p + Σ (t² − λ²)/2ρ` by Newton steps
    /// on the Hessian with its eigenvalues made positive, then takes `t` for `λ`.
    fn descend(&self, starts: Vec<Vec<f64>>) -> Vec<(Vec<f64>, f64)> {
        const MAX_ROUNDS: usize = 12;
        const MAX_STEPS: usize = 100;
        const MAX_HALVINGS: usize = 40;
        /// The first `ρ`, its factor after a round that does not bring the
        /// constraints ten times closer, and what counts as satisfied.
        const PENALTY: f64 = 10.0;
        const FEASIBLE: f64 = 1e-9;
        let n = self.n_vars;
        let all = || {
            let constraints = self.inequalities.iter().chain(&self.equalities);
            std::iter::once(&self.objective).chain(constraints)
        };
        let grads: Vec<Vec<Polynomial>> = all()
            .map(|p| (0..n).map(|i| p.derivative(i)).collect())
            .collect();
        let hessians: Vec<Vec<Polynomial>> = (grads.iter())
            .map(|g| (0..n * n).map(|k| g[k / n].derivative(k % n)).collect())
            .collect();
        let constraints: Vec<&Polynomial> = all().skip(1).collect();
        let forces = |x: &[f64], lambda: &[f64], rho: f64| -> Vec<f64> {
            (constraints.iter().zip(lambda).enumerate())
                .map(|(k, (c, l))| {
                    let t = l - rho * c.eval(x);
                    if k < self.inequalities.len() {
                        t.max(0.0)
                    } else {
                        t
                    }
                })
                .collect()
        };
        let merit = |x: &[f64], lambda: &[f64], rho: f64| -> f64 {
            let t = forces(x, lambda, rho);
            let paid: f64 = t.iter().zip(lambda).map(|(t, l)| t * t - l * l).sum();
            let f = self.objective.eval_upper(x) + paid / (2.0 * rho);
            if f.is_finite() { f } else { f64::INFINITY }
        };
        let (mut vals, mut vecs) = (vec![0.0; n], vec![0.0; n * n]);
        let mut lower = |x: &[f64], f: f64, lambda: &[f64], rho: f64| -> Option<(Vec<f64>, f64)> {
            let t = forces(x, lambda, rho);
            let mut g = vec![0.0; n];
            let mut h = vec![0.0; n * n];
            for (k, (dp, hp)) in grads.iter().zip(&hessians).enumerate() {
                let weight = if k == 0 { 1.0 } else { -t[k - 1] };
                if weight == 0.0 {
                    continue;
                }
                let d: Vec<f64> = dp.iter().map(|p| p.eval(x)).collect();
                for i in 0..n {
                    g[i] += weight * d[i];
                    for j in 0..n {
                        h[i * n + j] += weight * hp[i * n + j].eval(x);
                        if k > 0 {
                            h[i * n + j] += rho * d[i] * d[j];
                        }
                    }
                }
            }
            if !symmetric_eigen(&h, n, &mut vals, &mut vecs) {
                return None;
            }
            let top = vals.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            let mut step = vec![0.0; n];
            for (v, val) in vecs.chunks(n).zip(&vals) {
                let slope: f64 = v.iter().zip(&g).map(|(a, b)| a * b).sum();
                let size = slope / val.abs().max(1e-14 * top);
                step.iter_mut().zip(v).for_each(|(s, a)| *s -= size * a);
            }
            (0..MAX_HALVINGS).find_map(|k| {
                let t = 0.5_f64.powi(k as i32);
                let y: Vec<f64> = x.iter().zip(&step).map(|(a, s)| a + t * s).collect();
                let fy = merit(&y, lambda, rho);
                (fy < f).then_some((y, fy))
            })
        };
        let mut ends = Vec::new();
        for mut x in starts {
            let mut lambda = vec![0.0; constraints.len()];
            let (mut rho, mut before) = (PENALTY, f64::INFINITY);
            for _ in 0..MAX_ROUNDS {
                let mut f = merit(&x, &lambda, rho);
                for _ in 0..MAX_STEPS {
                    match lower(&x, f, &lambda, rho) {
                        Some(next) => (x, f) = next,
                        None => break,
                    }
                }
                // By how much each constraint is off, or has a force for nothing.
                let next = forces(&x, &lambda, rho);
                let off = |k: usize| (lambda[k] - next[k]).abs() / rho;
                let worst = (0..next.len()).map(off).fold(0.0, f64::max);
                let cost: f64 = (0..next.len()).map(|k| 2.0 * next[k].abs() * off(k)).sum();
                lambda = next;
                if worst <= FEASIBLE {
                    if f.is_finite() {
                        ends.push((x, cost));
                    }
                    break;
                }
                if worst > 0.1 * before {
                    rho *= PENALTY;
                }
                before = worst;
            }
        }
        ends
    }

    /// The program with `f` applied to each of its polynomials.
    fn map(&self, f: impl Fn(&Polynomial) -> Polynomial) -> PolyProblem {
        PolyProblem {
            n_vars: self.n_vars,
            objective: f(&self.objective),
            inequalities: self.inequalities.iter().map(&f).collect(),
            equalities: self.equalities.iter().map(&f).collect(),
        }
    }

    /// Per-variable affine map `xⱼ = shiftⱼ + scaleⱼ·uⱼ` normalizing every
    /// boxed variable's range onto `[−1, 1]`.
    ///
    /// A variable is boxed when the inequality list carries both a lower and an
    /// upper bound for it as standalone constraints (`xⱼ − l ≥ 0`, `u − xⱼ ≥ 0`
    /// and their scalar multiples); the tightest of each is used. Variables
    /// without a finite box, or with a degenerate one (`u ≤ l`), map by the
    /// identity `(0, 1)` here and take their scale from
    /// [`Self::unboxed_scales`]. The flags say which variables are boxed.
    ///
    /// This complements coefficient equilibration, which normalizes each
    /// polynomial's coefficients but leaves the *domain* alone. The moment
    /// matrix entries are monomials in `x`, so a wide box makes them span
    /// decades on their own: on gh #218's quartic over `x₁ ∈ [0,3]` the
    /// degree-8 moments span `3⁸ ≈ 6561` against `1`, and no amount of
    /// coefficient scaling touches that. Normalizing the domain moves the
    /// order-3 relaxation there from a frozen `IterationLimit` (no bound at
    /// all) to `OptimalInaccurate` at `−6.667`, a valid bound tighter than the
    /// trivial `−7`.
    ///
    /// The map is value- and minimizer-preserving: it is a bijection of the
    /// feasible set, so the minimum is unchanged and a recovered minimizer maps
    /// back through [`Rescaling::unmap`].
    fn domain_normalization(&self) -> (Vec<f64>, Vec<f64>, Vec<bool>) {
        let mut lower = vec![f64::NEG_INFINITY; self.n_vars];
        let mut upper = vec![f64::INFINITY; self.n_vars];
        for g in &self.inequalities {
            if let Some((j, v, is_upper)) = g.as_variable_bound() {
                if is_upper {
                    upper[j] = upper[j].min(v);
                } else {
                    lower[j] = lower[j].max(v);
                }
            } else if let Some((j, r)) = g.as_variable_square_bound() {
                lower[j] = lower[j].max(-r);
                upper[j] = upper[j].min(r);
            }
        }
        let mut shift = vec![0.0; self.n_vars];
        let mut scale = vec![1.0; self.n_vars];
        let mut boxed = vec![false; self.n_vars];
        for j in 0..self.n_vars {
            let (l, u) = (lower[j], upper[j]);
            if l.is_finite() && u.is_finite() && u > l {
                shift[j] = 0.5 * (l + u);
                scale[j] = 0.5 * (u - l);
                boxed[j] = true;
            }
        }
        (shift, scale, boxed)
    }

    /// Scales `rⱼ` for the variables without a box, so that `xⱼ = rⱼ·uⱼ` has
    /// the polynomials' coefficients balanced. Entries of boxed variables are
    /// `1` and unused.
    ///
    /// The size of such a variable is in its coefficients: `x⁴ − x²` has its
    /// minimizers at `1/√2`, and the same polynomial of a length given in
    /// kilometres instead of metres reads `10¹²·x⁴ − 10⁶·x²`. Dividing by the
    /// largest coefficient leaves `x⁴ − 10⁻⁶·x²`, whose minimum the solver's
    /// tolerance cannot tell from zero, and the relaxation came back
    /// `Optimal`, flat, and wrong. The hierarchy itself is the same problem
    /// under any such scaling, so the units only ever decide the conditioning.
    ///
    /// In logarithms, scaling adds `e·log r` to the coefficient of `uᵉ`, so
    /// the best balance is a least-squares fit, one free offset per
    /// polynomial. It is repeated with each term weighted by its scaled size:
    /// a term that is roundoff (`10⁻¹⁷·x`, left by an expansion) then stops
    /// counting. The repetition can settle on a balance of terms that do not
    /// matter, so it runs from the plain fit and from the caller's own units,
    /// and the scale whose sampled points reach the lower objective is taken.
    ///
    /// Balanced coefficients need not put the minimizer near one. The large
    /// terms of the Rosenbrock function, `100(y − x²)²`, are balanced by every
    /// `r_y = r_x²`, and the small ones chose `r = (1, 1/16)`, where the
    /// minimizer `(1, 1)` is at `(1, 16)` and its moments of degree 6 at `16⁶`.
    /// So the scale then grows for as long as that reaches a lower objective.
    /// Scales are rounded to powers of two, which leave coefficients exact.
    ///
    /// Going outwards pays only while the objective falls by more than a solve
    /// in the larger units can no longer resolve. Without that, a valley whose
    /// floor is level, as of `(1 + x² − y²)²`, was followed out to scales of
    /// `2⁴⁸` on nothing but round-off, where the bound was `-1e19` for a minimum
    /// of `0`.
    fn unboxed_scales(&self, free: &[usize]) -> Vec<f64> {
        /// `|log r|` at most this: `r⁸` stays finite.
        const MAX_LOG: f64 = 69.0;
        /// Scales within a factor `2²` of the caller's units stay `1`: the
        /// conditioning does not need them.
        const NEAR_ENOUGH: f64 = 2.0;
        /// Steps outwards, and the factors a step tries on two variables. A
        /// step along the valley `y = xᵏ` is `(2, 2ᵏ)`: a shorter one leaves it.
        const MAX_GROWTH: usize = 12;
        /// What a solve resolves of an objective, relative to its terms.
        const RESOLUTION: f64 = 1e-8;
        const GROW: [(f64, f64); 12] = [
            (2.0, 1.0),
            (1.0, 2.0),
            (2.0, 2.0),
            (2.0, 4.0),
            (4.0, 2.0),
            (2.0, 8.0),
            (8.0, 2.0),
            (2.0, 16.0),
            (16.0, 2.0),
            (-1.0, 1.0),
            (1.0, -1.0),
            (-1.0, -1.0),
        ];
        let n = self.n_vars;
        let nf = free.len();
        let PolyProblem {
            objective,
            inequalities: ineq,
            equalities: eq,
            ..
        } = self;
        // (exponents of the free variables, log |coefficient|) per polynomial.
        // The objective's constant only shifts its value.
        let logs = |p: &Polynomial, skip_constant: bool| -> Vec<(Vec<f64>, f64)> {
            p.terms
                .iter()
                .filter(|(e, _)| !(skip_constant && e.iter().all(|k| *k == 0)))
                .map(|(e, c)| (free.iter().map(|&j| e[j] as f64).collect(), c.abs().ln()))
                .collect()
        };
        let polys: Vec<Vec<(Vec<f64>, f64)>> = std::iter::once(logs(objective, true))
            .chain(ineq.iter().chain(eq).map(|p| logs(p, false)))
            .collect();
        let size = |(e, l): &(Vec<f64>, f64), t: &[f64]| -> f64 {
            l + e.iter().zip(t).map(|(a, b)| a * b).sum::<f64>()
        };
        // argmin_t Σ_p min_s Σ_e w_e (l_e + e·t − s)²
        let fit = |weights: &[Vec<f64>]| -> Vec<f64> {
            let mut m = vec![0.0; nf * nf];
            let mut q = vec![0.0; nf];
            for (p, w) in polys.iter().zip(weights) {
                let total: f64 = w.iter().sum();
                if p.len() < 2 || total <= 0.0 {
                    continue;
                }
                let mean = |f: &dyn Fn(&(Vec<f64>, f64)) -> f64| -> f64 {
                    p.iter().zip(w).map(|(t, wt)| wt * f(t)).sum::<f64>() / total
                };
                let el: f64 = mean(&|t| t.1);
                let ee: Vec<f64> = (0..nf).map(|j| mean(&|t| t.0[j])).collect();
                for ((e, l), wt) in p.iter().zip(w) {
                    for i in 0..nf {
                        q[i] -= wt * (e[i] - ee[i]) * (l - el);
                        for j in 0..nf {
                            m[i * nf + j] += wt * (e[i] - ee[i]) * (e[j] - ee[j]);
                        }
                    }
                }
            }
            let mut vals = vec![0.0; nf];
            let mut vecs = vec![0.0; nf * nf];
            let mut t = vec![0.0; nf];
            if !symmetric_eigen(&m, nf, &mut vals, &mut vecs) {
                return t;
            }
            let top = vals.last().copied().unwrap_or(0.0);
            for k in 0..nf {
                // A direction no polynomial sees keeps the caller's units.
                if vals[k] > 1e-9 * top && vals[k] > 0.0 {
                    let v = &vecs[k * nf..(k + 1) * nf];
                    let a = v.iter().zip(&q).map(|(x, y)| x * y).sum::<f64>() / vals[k];
                    for i in 0..nf {
                        t[i] += a * v[i];
                    }
                }
            }
            t
        };
        let refit = |mut t: Vec<f64>| -> Vec<f64> {
            for _ in 0..12 {
                let weights: Vec<Vec<f64>> = polys
                    .iter()
                    .map(|p| {
                        let s: Vec<f64> = p.iter().map(|c| size(c, &t)).collect();
                        let top = s.iter().fold(f64::NEG_INFINITY, |a, b| a.max(*b));
                        s.iter().map(|v| (v - top).exp().max(1e-12)).collect()
                    })
                    .collect();
                t = fit(&weights);
            }
            t.iter().map(|v| v.clamp(-MAX_LOG, MAX_LOG)).collect()
        };
        // The objective, plus what a solve in units of `x` cannot resolve of it.
        let value = |x: &[f64]| -> f64 {
            if ineq.iter().all(|g| g.eval(x) >= 0.0) {
                objective.eval(x) + RESOLUTION * objective.eval_magnitude(x)
            } else {
                f64::INFINITY
            }
        };
        // The lowest objective over sign patterns at a few multiples of the
        // scale, at points that satisfy the inequalities, and where it is.
        let reached = |t: &[f64]| -> (f64, Vec<f64>) {
            let mut best = (f64::INFINITY, vec![0.0; n]);
            for mult in [0.25, 0.5, 1.0, 2.0] {
                for signs in 0..(1usize << nf.min(5)) {
                    let mut x = vec![0.0; n];
                    for (i, &j) in free.iter().enumerate() {
                        let up = signs >> (i % 5) & 1 == 0;
                        x[j] = if up { mult } else { -mult } * t[i].exp();
                    }
                    let f = value(&x);
                    if f < best.0 {
                        best = (f, x);
                    }
                }
            }
            best
        };
        let ones: Vec<Vec<f64>> = polys.iter().map(|p| vec![1.0; p.len()]).collect();
        let balanced = refit(fit(&ones));
        let as_given = refit(vec![0.0; nf]);
        let (from_balanced, from_given) = (reached(&balanced), reached(&as_given));
        let (mut t, (mut lowest, mut x)) = if from_given.0 < from_balanced.0 {
            (as_given, from_given)
        } else {
            (balanced, from_balanced)
        };
        // Follow the objective outwards from the best sample. Two variables move
        // at a time, since on `y = x²` neither can move alone. The samples say
        // nothing about an equality.
        for _ in 0..MAX_GROWTH {
            if !eq.is_empty() || !lowest.is_finite() {
                break;
            }
            let mut next = None;
            for (a, &i) in free.iter().enumerate() {
                for &j in &free[a..] {
                    for (fi, fj) in GROW {
                        let mut y = x.clone();
                        y[i] *= fi;
                        if j != i {
                            y[j] *= fj;
                        }
                        let f = value(&y);
                        if f < lowest {
                            lowest = f;
                            next = Some(y);
                        }
                    }
                }
            }
            match next {
                Some(y) => x = y,
                None => break,
            }
        }
        for (i, &j) in free.iter().enumerate() {
            t[i] = t[i].max(x[j].abs().ln()).min(MAX_LOG);
        }
        let mut r = vec![1.0; n];
        for (i, &j) in free.iter().enumerate() {
            let two_to = (t[i] / std::f64::consts::LN_2).round();
            if two_to.abs() > NEAR_ENOUGH {
                r[j] = two_to.exp2();
            }
        }
        r
    }
}

/// The change of variables [`PolyProblem::equilibrated`] applied, and how to
/// undo it on a recovered bound and minimizer.
struct Rescaling {
    /// The objective's coefficient scale: a bound computed on the equilibrated
    /// problem is multiplied by this to recover the original one.
    s_obj: f64,
    /// Per-variable `xⱼ = shiftⱼ + scaleⱼ·uⱼ` (`shiftⱼ = 0` when unboxed).
    shift: Vec<f64>,
    scale: Vec<f64>,
    /// Whether *every* variable was boxed, so the normalized feasible set is
    /// contained in `[−1, 1]ⁿ`. This is the precondition for a rigorous bound
    /// (see [`certified_slack`]); with even one variable unbounded, the
    /// residual polynomial cannot be bounded over the feasible set at all.
    boxed: bool,
}

impl Rescaling {
    /// Map a point from the normalized `u` coordinates back to the caller's `x`.
    fn unmap(&self, u: &[f64]) -> Vec<f64> {
        u.iter()
            .enumerate()
            .map(|(j, v)| self.shift[j] + self.scale[j] * v)
            .collect()
    }
}

/// Result of the SOS relaxation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SosBound {
    /// The certified global lower bound `γ* ≤ min_x p(x)`.
    pub lower_bound: f64,
    /// Solve status of the underlying SDP.
    pub status: QpStatus,
}

/// All monomial exponent vectors over `n` variables with total degree
/// `≤ max_deg`, in a fixed (recursive) order.
fn monomials(n: usize, max_deg: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    let mut cur = vec![0usize; n];
    fn rec(pos: usize, remaining: usize, cur: &mut [usize], out: &mut Vec<Vec<usize>>) {
        if pos == cur.len() {
            out.push(cur.to_vec());
            return;
        }
        for e in 0..=remaining {
            cur[pos] = e;
            rec(pos + 1, remaining - e, cur, out);
        }
        cur[pos] = 0;
    }
    rec(0, max_deg, &mut cur, &mut out);
    out
}

/// Build and solve the unconstrained SOS lower-bound SDP for `p`, returning
/// the certified global lower bound. See the module docs for the model.
pub fn sos_lower_bound<F>(p: &Polynomial, mut make_backend: F) -> SosBound
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    sos_lower_bound_opts(p, &sos_opts(), &mut make_backend)
}

/// [`sos_lower_bound`] with explicit solver options.
pub fn sos_lower_bound_opts<F>(p: &Polynomial, opts: &QpOptions, make_backend: F) -> SosBound
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    sos_constrained_lower_bound_opts(&PolyProblem::new(p.clone()), None, opts, make_backend)
}

/// SOS / Lasserre lower bound for a **constrained** polynomial program
/// `min p s.t. gᵢ ≥ 0, hⱼ = 0` at relaxation order `order` (defaults to the
/// minimum admissible). Uses Putinar's representation
///
/// ```text
///   p(x) − γ = σ₀(x) + Σᵢ σᵢ(x) gᵢ(x) + Σⱼ λⱼ(x) hⱼ(x),
/// ```
///
/// with `σ₀, σᵢ` SOS (PSD Gram blocks; the *localizing* multipliers `σᵢ`
/// use the smaller basis of degree `d − ⌈deg gᵢ/2⌉`) and `λⱼ` free
/// polynomials. The returned `γ*` is a certified lower bound on `min p` over
/// the feasible set; raising `order` tightens it (the Lasserre hierarchy).
pub fn sos_constrained_lower_bound<F>(
    prob: &PolyProblem,
    order: Option<usize>,
    make_backend: F,
) -> SosBound
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    sos_constrained_lower_bound_opts(prob, order, &sos_opts(), make_backend)
}

/// Default solver options for an SOS/moment SDP — the base a caller should
/// build on (`QpOptions { tol: 1e-6, ..sos_opts() }`) rather than starting from
/// [`QpOptions::default`], so the HSDE choice below is preserved.
///
/// SOS relaxations are *degenerate by design*: an exact relaxation has a
/// rank-deficient optimal moment matrix sitting on the PSD-cone boundary, where
/// the Nesterov–Todd scaling has unbounded dynamic range. The infeasible-start
/// symmetric driver stalls or diverges there (e.g. the order-3 trace-penalty
/// refinement ran to the iteration limit and drifted to a `-6e7` "bound");
/// the homogeneous self-dual embedding stays well-conditioned on the same
/// problems (≈10 iterations), so SOS solves default to it.
pub fn sos_opts() -> QpOptions {
    QpOptions {
        use_hsde: true,
        ..QpOptions::default()
    }
}

/// The moment-side bookkeeping needed to recover the solution from the SDP
/// dual: the σ₀ monomial basis (= the moment-matrix index set) and the map
/// from a monomial `α` to the coefficient-matching equality whose dual
/// multiplier is the moment `y_α`.
struct MomentInfo {
    n_vars: usize,
    d: usize,
    basis0: Vec<Vec<usize>>,
    row_of: HashMap<Vec<usize>, usize>,
    /// Each SOS block's `(column base in x, basis dimension)`, in build order:
    /// σ₀ first, then one localizing block per inequality. Used to read the
    /// Gram matrices back out of the primal for [`certified_slack`].
    psd_blocks: Vec<(usize, usize)>,
}

/// A rigorous bound on how far the computed SOS certificate misses the exact
/// polynomial identity, given that the feasible set lies inside the unit box.
///
/// The SDP asks for `p − γ = σ₀ + Σᵢ σᵢ gᵢ + Σⱼ λⱼ hⱼ`, one linear equation per
/// monomial. A converged interior-point solve satisfies those equations only to
/// its tolerance, and its Gram matrices are only *approximately* PSD — so the
/// `γ` it reports can, and on gh #218's order-4 relaxation does, sit slightly
/// **above** the true minimum. That is the one genuinely unsound failure mode
/// for a lower bound, and no tightening of the solve removes it: it is a
/// property of finite precision, not of convergence.
///
/// The fix is to stop trusting the identity and measure it. Project every Gram
/// block onto the PSD cone (clamp negative eigenvalues to zero) so the `σ` are
/// *exactly* SOS, then evaluate the residual of the coefficient-matching system
/// at the projected point: `e = b − A·x'`. As polynomials that says
///
/// ```text
///   p(u) − γ = σ₀(u) + Σᵢ σᵢ(u) gᵢ(u) + Σⱼ λⱼ(u) hⱼ(u) + e(u),
/// ```
///
/// where every term but `e` is nonnegative on the feasible set — the `σ` are
/// SOS by construction now, the `gᵢ` are nonnegative there by definition, and
/// the `hⱼ` vanish there. Hence `p ≥ γ + e` on the feasible set, and with
/// `|u^α| ≤ 1` on `[−1,1]ⁿ` the crudest possible bound on `e` is already enough:
///
/// ```text
///   p(u) ≥ γ − Σ_α |e_α|   for all u in the feasible set.
/// ```
///
/// This function returns that `Σ_α |e_α|`. Subtracting it turns a bound that is
/// merely accurate into one that is *valid*, and it costs one eigendecomposition
/// per block plus a sparse matvec — no extra solve.
///
/// The `|u^α| ≤ 1` step is what requires the unit box, which is why
/// certification is available only when every variable is boxed (see
/// [`Rescaling::boxed`]). On an unbounded domain a nonzero residual cannot be
/// bounded at all: a residual with a negative leading coefficient is unbounded
/// below, so no finite correction exists. Certifying there needs the residual
/// driven to *exactly* zero in exact arithmetic (rational Gram recovery), which
/// is a different technique entirely.
fn certified_slack(qp: &QpProblem, mi: &MomentInfo, x: &[f64]) -> Option<f64> {
    let mut xp = x.to_vec();
    for &(col_base, bn) in &mi.psd_blocks {
        let sd = bn * (bn + 1) / 2;
        // svec -> dense symmetric (off-diagonals carry a √2 in svec).
        let mut m = vec![0.0; bn * bn];
        crate::cones::psd::smat(&xp[col_base..col_base + sd], bn, &mut m);
        let mut vals = vec![0.0; bn];
        let mut vecs = vec![0.0; bn * bn];
        if !symmetric_eigen(&m, bn, &mut vals, &mut vecs) {
            return None;
        }
        // Already PSD to working precision: leave the block untouched so a
        // clean solve pays nothing for the projection's round-off.
        if vals[0] >= 0.0 {
            continue;
        }
        // Q₊ = Σ max(λ_k, 0) v_k v_kᵀ, rebuilt straight back into svec.
        let r2 = std::f64::consts::SQRT_2;
        for i in 0..bn {
            for j in 0..=i {
                let mut acc = 0.0;
                for k in 0..bn {
                    if vals[k] > 0.0 {
                        acc += vals[k] * vecs[k * bn + i] * vecs[k * bn + j];
                    }
                }
                let scale = if i == j { 1.0 } else { r2 };
                xp[col_base + svec_index(bn, i, j)] = scale * acc;
            }
        }
    }

    // e = b − A·x' over the coefficient-matching rows, summed in absolute value.
    let mut ax = vec![0.0; qp.b.len()];
    for t in &qp.a {
        ax[t.row] += t.val * xp[t.col];
    }
    Some(qp.b.iter().zip(&ax).map(|(bi, axi)| (bi - axi).abs()).sum())
}

/// Build the SOS / Putinar SDP for `prob` at the given (clamped) order,
/// returning the conic program, its cones, and the moment bookkeeping.
///
/// `refine` selects the objective. `None` builds the ordinary lower-bound SDP
/// (`max γ` s.t. `p − γ` is in the Putinar cone) whose dual moments are the
/// analytic-center optimum. `Some(ε)` builds the **facial-reduction** SDP: the
/// objective polynomial is perturbed to `p + ε·θ` with the trace polynomial
/// `θ = Σ_{|β|≤d} x^{2β}`. Its dual moments then minimize `L(p) + ε·L(θ)` —
/// i.e. they pick the minimum-trace (lowest-rank) moment matrix among the
/// near-optimal ones, a standard nuclear-norm/low-rank surrogate. Because
/// `p + ε·θ` is coercive this stays as well-conditioned as the unperturbed
/// solve (unlike pinning `L(p)=γ*`, which is degenerate when `γ*≈0`), and the
/// recovered moment matrix is flat even when the optimum is non-unique. The
/// reported bound still comes from the unperturbed solve.
/// The smallest relaxation order that can represent `prob`: every polynomial
/// must fit inside the degree-`2d` window, so `d ≥ ⌈deg/2⌉` for each of them.
/// A term whose coefficients add up to zero is not one.
fn min_relaxation_order(prob: &PolyProblem) -> usize {
    std::iter::once(&prob.objective)
        .chain(&prob.inequalities)
        .chain(&prob.equalities)
        .flat_map(|p| p.coeff_map())
        .filter(|(_, c)| *c != 0.0)
        .map(|(e, _)| e.iter().sum::<usize>().div_ceil(2))
        .max()
        .unwrap_or(0)
}

fn build_sos_sdp(
    prob: &PolyProblem,
    order: Option<usize>,
    refine: Option<f64>,
) -> (QpProblem, Vec<ConeSpec>, MomentInfo) {
    let n = prob.n_vars;
    let r2 = std::f64::consts::SQRT_2;

    // Minimum relaxation order, then honor a user-requested (larger) order.
    let d_min = min_relaxation_order(prob);
    let d = order.map_or(d_min, |o| o.max(d_min));
    let basis0 = monomials(n, d); // σ₀ basis = moment-matrix index set

    // Column layout: x = (γ, svec(Q₀), svec(Q₁)…, free λ coefficients…).
    let mut col = 1usize;
    let mut cones: Vec<ConeSpec> = Vec::new();
    let mut g_rows: Vec<Triplet> = Vec::new();
    let mut g_h: Vec<f64> = Vec::new();
    // BTreeMap (not HashMap) so the coefficient-matching rows below are emitted
    // in a deterministic, sorted-by-monomial order. With a HashMap the SDP's row
    // ordering — and hence the solver's floating-point path and results — varied
    // run-to-run (M22).
    let mut by_mono: BTreeMap<Vec<usize>, Vec<(usize, f64)>> = BTreeMap::new();
    let mut psd_blocks: Vec<(usize, usize)> = Vec::new();
    let unit = [(vec![0usize; n], 1.0)]; // weight ≡ 1 for σ₀

    // PSD (SOS) blocks: σ₀ (weight 1, basis degree d), then one localizing
    // multiplier per inequality (weight gᵢ, basis degree d − ⌈deg gᵢ/2⌉).
    let psd_specs = std::iter::once((d, &unit[..])).chain(
        prob.inequalities
            .iter()
            .map(|g| (d - g.degree().div_ceil(2), &g.terms[..])),
    );
    for (deg, weight) in psd_specs {
        let basis = monomials(n, deg);
        let bn = basis.len();
        let col_base = col;
        for i in 0..bn {
            for j in 0..=i {
                let coef0 = if i == j { 1.0 } else { r2 };
                let qcol = col_base + svec_index(bn, i, j);
                let base: Vec<usize> = basis[i].iter().zip(&basis[j]).map(|(a, b)| a + b).collect();
                for (delta, wc) in weight {
                    let alpha: Vec<usize> = base.iter().zip(delta).map(|(a, dd)| a + dd).collect();
                    by_mono.entry(alpha).or_default().push((qcol, coef0 * wc));
                }
            }
        }
        let sd = bn * (bn + 1) / 2;
        for k in 0..sd {
            let r = g_h.len();
            g_rows.push(Triplet::new(r, col_base + k, -1.0));
            g_h.push(0.0);
        }
        cones.push(ConeSpec::Psd(bn));
        psd_blocks.push((col_base, bn));
        col += sd;
    }

    // Free multipliers λⱼ for equalities: a free coefficient per monomial of
    // degree ≤ 2d − deg(hⱼ), contributing (× hⱼ's terms) with no cone.
    for h in &prob.equalities {
        let basis = monomials(n, 2 * d - h.degree());
        for nu in &basis {
            let lcol = col;
            col += 1;
            for (delta, hc) in &h.terms {
                let alpha: Vec<usize> = nu.iter().zip(delta).map(|(a, dd)| a + dd).collect();
                by_mono.entry(alpha).or_default().push((lcol, *hc));
            }
        }
    }

    let n_x = col;

    // Coefficient-matching RHS: the objective `p`, perturbed by `ε·θ` (with the
    // trace polynomial `θ = Σ_b x^{2b}`) when doing the facial-reduction solve.
    let pc = prob.objective.coeff_map();
    let mut rhs = pc.clone();
    if let Some(eps) = refine {
        for b in &basis0 {
            let dbl: Vec<usize> = b.iter().map(|e| 2 * e).collect();
            *rhs.entry(dbl).or_insert(0.0) += eps;
        }
    }

    // One coefficient-matching equality per distinct monomial; record the
    // monomial→row map so the equality duals can be read back as moments.
    let zero_exp = vec![0usize; n];
    let mut a: Vec<Triplet> = Vec::new();
    let mut b: Vec<f64> = Vec::new();
    let mut row_of: HashMap<Vec<usize>, usize> = HashMap::new();
    for (alpha, terms) in &by_mono {
        let row = b.len();
        for &(c, coef) in terms {
            a.push(Triplet::new(row, c, coef));
        }
        if *alpha == zero_exp {
            a.push(Triplet::new(row, 0, 1.0)); // + γ
        }
        b.push(rhs.get(alpha).copied().unwrap_or(0.0));
        row_of.insert(alpha.clone(), row);
    }

    // Objective: maximize γ  ⇔  minimize −γ. (The refinement biases the dual
    // moments toward low trace purely through the perturbed RHS above.)
    let mut c = vec![0.0; n_x];
    c[0] = -1.0;

    let qp = QpProblem {
        n: n_x,
        p_lower: Vec::new(),
        c,
        a,
        b,
        g: g_rows,
        h: g_h,
        lb: Vec::new(),
        ub: Vec::new(),
    };
    (
        qp,
        cones,
        MomentInfo {
            n_vars: n,
            d,
            basis0,
            row_of,
            psd_blocks,
        },
    )
}

/// [`sos_constrained_lower_bound`] with explicit solver options.
pub fn sos_constrained_lower_bound_opts<F>(
    prob: &PolyProblem,
    order: Option<usize>,
    opts: &QpOptions,
    mut make_backend: F,
) -> SosBound
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    let d_min = min_relaxation_order(prob);
    let d = order.map_or(d_min, |o| o.max(d_min));
    let solved = Relaxation::solve(prob, d, opts, &mut make_backend);
    // The change of variables is value-preserving, so undoing the objective
    // scale is all a bound-only solve needs.
    SosBound {
        lower_bound: solved.bound(),
        status: solved.sol.status,
    }
}

/// The result of [`sos_minimize`]: the certified bound plus, when the moment
/// matrix is **flat** (exact relaxation), the global minimizer(s).
///
/// `is_exact` is a *sufficient* exactness certificate: when it holds,
/// `lower_bound` is provably the global minimum and `minimizers` are the
/// global optimizers. For a constrained program it is only set once the
/// extracted atoms have been checked to lie in the feasible set — flat
/// truncation of the moment matrix `M_d` alone does not guarantee that (see
/// [`sos_minimize`]), so an atom that violates a constraint withdraws the
/// certificate (`is_exact = false`) while `lower_bound` stays a valid bound.
///
/// An interior-point solver returns the **maximum-rank** (analytic-center)
/// optimal moment matrix, which is flat only when the optimal moment matrix is
/// unique — so a non-unique optimum would defeat flat truncation. To recover
/// these cases [`sos_minimize`] applies **facial reduction**: when the central
/// moment matrix is not flat it re-solves with a small trace penalty (a
/// low-rank surrogate) that collapses the spurious rank, so a non-unique but
/// exact optimum still certifies and all of its minimizers are extracted.
/// `is_exact` can still be `false` — e.g. when the relaxation order is too low
/// for flatness to be attainable (the moment-matrix rank exceeds the lower
/// basis dimension), or for a genuinely non-SOS-exact relaxation — but
/// `lower_bound` is a valid lower bound regardless.
///
/// All of this is as accurate as the solve. Only a [`certified`](Self::certified)
/// bound is proved.
#[derive(Debug, Clone, PartialEq)]
pub struct SosSolution {
    /// Certified global lower bound `γ*` (= the global minimum when `is_exact`).
    pub lower_bound: f64,
    /// `OptimalInaccurate` also where the SDP converged but the bound is off by
    /// much more than `tol`, as far as can be told without a box: from a value
    /// that the objective attains, or else from the SDP's own moments.
    pub status: QpStatus,
    /// `true` when the moment matrix is flat (`rank M_d = rank M_{d-1}`): the
    /// relaxation is then exact, so `lower_bound` is the global minimum.
    pub is_exact: bool,
    /// Number of global minimizers (the flat moment-matrix rank) when exact.
    ///
    /// **May under-report.** When the relaxation is not flat at the analytic
    /// center, the low-rank re-solve can collapse a multi-atom optimal measure
    /// onto fewer atoms; the survivors are validated against the certified
    /// bound (so they are genuine minimizers) but siblings can be missed.
    /// Himmelblau's function at order 2 reports 1 of its 4. Treat this as a
    /// lower bound on the number of global minimizers, not a count.
    pub num_minimizers: usize,
    /// The extracted global minimizers (all `num_minimizers` atoms) when the
    /// moment matrix is flat; recovered via the self-adjoint multiplication
    /// operators in the moment inner product (symmetric eigensolver only).
    pub minimizers: Vec<Vec<f64>>,
    /// Whether `lower_bound` is **rigorous**: proved to be a true lower bound,
    /// not merely accurate to the solver's tolerance.
    ///
    /// An uncertified bound is the raw `γ` the SDP reported. It is normally
    /// correct to several digits, but it can — and on hard relaxations does —
    /// land slightly *above* the true minimum, which makes it not a lower bound
    /// at all. A certified bound has the identity's measured residual
    /// subtracted, so it is valid no matter how the solve went.
    ///
    /// Certification requires the feasible set to lie in a box readable from
    /// the constraints; it is `false` for an unbounded feasible set (an
    /// unconstrained problem, say) where no finite correction can exist.
    pub certified: bool,
    /// The relaxation order that actually produced `lower_bound`.
    ///
    /// Normally the requested order. It is *lower* when that order failed to
    /// converge and a coarser one produced a **certified** bound — see
    /// [`sos_minimize`], which falls back rather than discard a rigorous bound
    /// it already proved. A coarser *uncertified* bound is never substituted
    /// (gh #345), so when this is below the requested order the returned bound
    /// is certified. Always check this before reading a converged result as a
    /// statement about the order you asked for.
    pub order: usize,
}

/// Solve `prob` by the SOS/Lasserre relaxation **and** recover the solution
/// from the moment matrix: certify exactness via flat truncation and extract
/// the global minimizer when it is unique. See [`SosSolution`].
///
/// If the requested order does not converge, successively coarser orders are
/// tried down to the minimum admissible one, and the first that converges to a
/// **certified** bound is returned with its own [`order`](SosSolution::order). A
/// certified bound from a lower order is a *rigorous* bound on the same problem
/// — just a weaker one — so discarding it would throw away a certificate already
/// computed (gh #218).
///
/// The fallback is gated on certification (gh #345). A coarser *uncertified*
/// bound is **not** substituted for a requested order that failed to converge:
/// for an unbounded feasible set the reported value is only accurate to the
/// solve, and a coarser one can be arbitrarily loose (the unconstrained Motzkin
/// polynomial converges at its minimal order to a bound three orders of
/// magnitude below the truth while higher orders stall). Silently returning that
/// under `status = Optimal` would present a plausible-looking number as a clean
/// success while hiding that the requested relaxation never converged — so when
/// no coarser order yields a *certified* bound, the requested order's own
/// (non-converged) verdict is what comes back, exactly as without the fallback.
/// The fallback costs extra solves only on a failure.
pub fn sos_minimize<F>(prob: &PolyProblem, order: Option<usize>, make_backend: F) -> SosSolution
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    sos_minimize_opts(prob, order, &sos_opts(), make_backend)
}

/// [`sos_minimize`] with explicit solver options.
///
/// Only `tol` and `max_iter` are worth touching; the rest of [`QpOptions`] is
/// fixed by [`sos_opts`] because a moment SDP needs the homogeneous self-dual
/// embedding to stay conditioned. Loosening `tol` can rescue a relaxation that
/// would otherwise not converge, at the cost of a weaker certificate — the
/// bound stays *valid* either way when it is certified, since the certification
/// slack measures the actual miss rather than assuming the solve converged.
pub fn sos_minimize_opts<F>(
    prob: &PolyProblem,
    order: Option<usize>,
    opts: &QpOptions,
    mut make_backend: F,
) -> SosSolution
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    let d_min = min_relaxation_order(prob);
    let requested = order.map_or(d_min, |o| o.max(d_min));

    let requested_result = sos_minimize_at(prob, requested, opts, &mut make_backend);
    if requested_result.status == QpStatus::Optimal {
        return requested_result;
    }
    for d in (d_min..requested).rev() {
        let sol = sos_minimize_at(prob, d, opts, &mut make_backend);
        // Only substitute a coarser order's bound for the failed request when it
        // is *certified* (rigorous). An uncertified coarser bound can be
        // arbitrarily loose, and handing it back as `Optimal` would disguise the
        // requested order's non-convergence as a clean success (gh #345).
        if sol.status == QpStatus::Optimal && sol.certified {
            return sol;
        }
    }
    // Nothing converged to a certified bound: report the order the caller
    // actually asked for, with its own verdict, exactly as it would have been
    // without the fallback.
    requested_result
}

/// The lowest objective value found at a point of the feasible set, and the
/// point. Nothing until there is one.
struct Lowest {
    value: f64,
    at: Vec<f64>,
}

/// How much larger the objective's coefficients are in the units of a box than
/// in the caller's before a solve allows for it ([`box_allowance`]).
const WIDE_BOX: f64 = 1e3;

/// What `tol` and [`ATOM_OBJ_TOL`] are to be multiplied by for an objective that
/// `resc` has scaled, at most one.
///
/// Both are relative to the largest coefficient in the units of the SDP. On the
/// box `|x| ≤ 80`, `x⁴` has the coefficient `4·10⁷` there, whatever its value is
/// at the minimizer. A bound solved to `10⁻⁸` of it was `0.1` too low, and a
/// point `0.5` above the minimum was taken for a minimizer.
fn box_allowance(prob: &PolyProblem, resc: &Rescaling) -> f64 {
    let wider = resc.s_obj / prob.objective.coeff_inf_norm();
    if resc.boxed && wider > WIDE_BOX {
        WIDE_BOX / wider
    } else {
        1.0
    }
}

/// The relaxation of a [`PolyProblem`] at one order, and the solution of its SDP.
struct Relaxation {
    /// The program in the units of the SDP, and how to undo them.
    prob: PolyProblem,
    resc: Rescaling,
    qp: QpProblem,
    mi: MomentInfo,
    sol: QpSolution,
    /// The tolerance of the solve.
    tol: f64,
    /// See [`box_allowance`].
    allowance: f64,
}

impl Relaxation {
    /// Solve the relaxation of `prob` at order `d ≥` [`min_relaxation_order`].
    ///
    /// The units of variables without a box are a guess, made before anything is
    /// known of the solution. The guess can put it far from the origin, or need
    /// large coefficients to reach it: about zero, `(x − 1000)² + (y + 3)²` has
    /// terms of `10⁶`, and an SDP solved to `tol` leaves an error of `10⁶·tol`.
    /// The moments of the first solve say where the solution is, so where that
    /// promises to gain two digits the relaxation is solved once more with its
    /// origin there.
    ///
    /// The bound cannot be above a value the objective attains. Where it is
    /// above the lowest one found, by more than `tol` is worth, the relaxation is
    /// solved again about that point, in units of how far from it the moments
    /// still reach. That narrows a steep valley to the part where the solution
    /// is, whose coefficients are smaller, and so is the error of a solve. It is
    /// repeated for as long as the error falls.
    ///
    /// An answer whose error is still well above `tol` is not `Optimal`. A box
    /// needs none of this: it gives the units, and a bound that is certified. In
    /// a wide one the solve is to a tighter `tol` if it gets there
    /// ([`box_allowance`]).
    fn solve<F>(prob: &PolyProblem, d: usize, opts: &QpOptions, make_backend: &mut F) -> Self
    where
        F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
    {
        /// The least gain, by [`Self::error_scale`], worth a second solve.
        const GAIN: f64 = 100.0;
        /// How far from a value the objective attains a bound may be, over `tol`,
        /// relative to that value. Where the moments give the minimizers there is
        /// nothing else to gain, and it may be as far as a solve to `tol` leaves
        /// open. On dense quartics in four to eight variables that saves half of
        /// the time.
        const ABOVE: f64 = 10.0;
        /// Solves about the lowest point. Most gains are in the first.
        const ROUNDS: usize = 6;
        /// The largest [`Self::error`] of an `Optimal` answer, over `tol` in the
        /// better units of the first and the last solve. It was chosen for
        /// [`Self::miss`]: of random steep valleys solved once, 113 of the 124
        /// answers above it were wrong, and from `10` to `50` half of them.
        const TRUSTED: f64 = 50.0;
        /// No solve gets much closer than this.
        const CLOSEST: f64 = 1e-12;

        let units = prob.equilibrated();
        let allowance = box_allowance(prob, &units.1);
        if allowance < 1.0 {
            let tight = QpOptions {
                tol: (opts.tol * allowance).max(CLOSEST.min(opts.tol)),
                ..*opts
            };
            let mut close = Self::solve_in(units, d, &tight, make_backend);
            close.allowance = allowance;
            if close.sol.status == QpStatus::Optimal {
                return close;
            }
        }
        let mut best = Self::solve_in(prob.equilibrated(), d, opts, make_backend);
        best.allowance = allowance;
        if best.resc.boxed || d == 0 || !(best.converged() || best.gave_up()) {
            return best;
        }
        let coefficients = best.resc.s_obj;
        let mut lowest = Lowest {
            value: f64::INFINITY,
            at: Vec::new(),
        };
        best.search(prob, &mut lowest);
        let place = best.place();
        if best.sol.status == QpStatus::Optimal
            && place.iter().all(|(mean, dev)| (mean + dev).is_finite())
        {
            let about: Vec<(f64, f64)> = (place.iter().zip(&best.resc.scale))
                .map(|(&(mean, dev), r)| {
                    // To no more digits than are known, or are of use: a short
                    // number leaves less round-off, and zero none.
                    let digit = (mean.abs() / 2048.0).max(dev / 8.0).max(r * 1e-6);
                    let digit = digit.log2().floor().exp2();
                    ((mean / digit).round() * digit, dev)
                })
                .collect();
            let units = prob.equilibrated_about(Some(&about));
            if Self::error_scale(&best.resc, &place, d)
                >= GAIN * Self::error_scale(&units.1, &place, d)
            {
                let again = Self::solve_in(units, d, opts, make_backend);
                if again.sol.status == QpStatus::Optimal {
                    again.search(prob, &mut lowest);
                    if again.error(&lowest, opts.tol) <= best.error(&lowest, opts.tol) {
                        best = again;
                    }
                }
            }
        }
        for _ in 0..ROUNDS {
            let settled = best.sol.status == QpStatus::Optimal && {
                let above = best.bound() - lowest.value;
                let open = best.resc.s_obj;
                let mut least = ABOVE * (1.0 + lowest.value.abs());
                if best.has_minimizers() {
                    least = least.max(open);
                }
                // Further below than a solve leaves open is for the relaxation,
                // not the units.
                above.abs() <= opts.tol * least || above < -opts.tol * open
            };
            if settled || lowest.at.is_empty() {
                break;
            }
            let units = best.units_about(prob, &lowest.at);
            let again = Self::solve_in(units, d, opts, make_backend);
            if again.sol.status != QpStatus::Optimal {
                break;
            }
            again.search(prob, &mut lowest);
            if again.error(&lowest, opts.tol) >= best.error(&lowest, opts.tol) {
                break;
            }
            best = again;
        }
        if best.sol.status == QpStatus::Optimal
            && best.error(&lowest, opts.tol)
                > TRUSTED * opts.tol * best.resc.s_obj.min(coefficients)
        {
            best.sol.status = QpStatus::OptimalInaccurate;
        }
        // What is left is within what a solve can tell, and a bound above a value
        // that is attained is none.
        if let Some(gamma) = best.sol.x.first_mut() {
            *gamma = gamma.min(lowest.value / best.resc.s_obj);
        }
        best
    }

    fn solve_in<F>(
        (prob, resc): (PolyProblem, Rescaling),
        d: usize,
        opts: &QpOptions,
        make_backend: &mut F,
    ) -> Self
    where
        F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
    {
        let (qp, cones, mi) = build_sos_sdp(&prob, Some(d), None);
        let sol = solve_socp_ipm_as_scaled(&qp, &cones, opts, make_backend);
        Relaxation {
            prob,
            resc,
            qp,
            mi,
            sol,
            tol: opts.tol,
            allowance: 1.0,
        }
    }

    /// The bound, in the units of the SDP.
    fn gamma(&self) -> f64 {
        self.sol.x.first().copied().unwrap_or(f64::NEG_INFINITY)
    }

    /// The bound, in the caller's units.
    fn bound(&self) -> f64 {
        self.gamma() * self.resc.s_obj
    }

    /// Whether the minimizers can be read off the moments.
    fn has_minimizers(&self) -> bool {
        self.recover(&self.mi, &self.sol.y).is_exact
    }

    /// The minimizers, from the moments `y` of this solve or of a perturbed one.
    fn recover(&self, mi: &MomentInfo, y: &[f64]) -> Recovery {
        recover_from_moments(&self.prob, mi, y, self.gamma(), self.allowance)
    }

    fn converged(&self) -> bool {
        matches!(
            self.sol.status,
            QpStatus::Optimal | QpStatus::OptimalInaccurate
        )
    }

    /// Whether the solve ended without an answer that stands once a point of the
    /// feasible set is known: a bound above every number says that there is none.
    fn gave_up(&self) -> bool {
        matches!(
            self.sol.status,
            QpStatus::IterationLimit | QpStatus::NumericalFailure | QpStatus::DualInfeasible
        )
    }

    /// The moment of `xᵅ`, of a measure of mass one.
    fn moment(&self, alpha: &[usize]) -> f64 {
        let y = |alpha: &[usize]| self.sol.y[self.mi.row_of[alpha]];
        y(alpha) / y(&vec![0; self.mi.n_vars])
    }

    /// Mean and standard deviation of each variable under the optimal measure,
    /// in the caller's units.
    fn place(&self) -> Vec<(f64, f64)> {
        (0..self.mi.n_vars)
            .map(|j| {
                let power = |k: usize| {
                    let mut alpha = vec![0; self.mi.n_vars];
                    alpha[j] = k;
                    self.moment(&alpha)
                };
                let (mean, r) = (power(1), self.resc.scale[j]);
                let dev = (power(2) - mean * mean).max(0.0).sqrt();
                (self.resc.shift[j] + r * mean, r * dev)
            })
            .collect()
    }

    /// Look for a value of the objective below `lowest`, from where the optimal
    /// measure has its mass (its mean, and a standard deviation to either side
    /// along each axis of its covariance) and from points about the origin of
    /// the SDP. The second kind finds the lower of two wells where the solve
    /// ended in the other.
    fn search(&self, prob: &PolyProblem, lowest: &mut Lowest) {
        /// Distances from the origin, and how many variables get a sign each.
        const SIZES: [f64; 5] = [0.25, 0.5, 1.0, 2.0, 4.0];
        const SIGNS: usize = 4;
        let n = self.mi.n_vars;
        let power = |ks: &[usize]| {
            let mut alpha = vec![0; n];
            ks.iter().for_each(|&k| alpha[k] += 1);
            self.moment(&alpha)
        };
        let mean: Vec<f64> = (0..n).map(|j| power(&[j])).collect();
        let cov: Vec<f64> = (0..n * n)
            .map(|k| power(&[k / n, k % n]) - mean[k / n] * mean[k % n])
            .collect();
        let mut starts = Vec::new();
        for size in SIZES {
            for signs in 0..1usize << n.min(SIGNS) {
                let sign = |j: usize| {
                    if signs >> (j % SIGNS) & 1 == 0 {
                        1.0
                    } else {
                        -1.0
                    }
                };
                starts.push((0..n).map(|j| size * sign(j)).collect());
            }
        }
        let (mut vals, mut vecs) = (vec![0.0; n], vec![0.0; n * n]);
        if cov.iter().all(|v| v.is_finite()) && symmetric_eigen(&cov, n, &mut vals, &mut vecs) {
            for (axis, var) in vecs.chunks(n).zip(&vals) {
                let dev = var.max(0.0).sqrt();
                for t in [dev, -dev] {
                    starts.push(mean.iter().zip(axis).map(|(m, a)| m + t * a).collect());
                }
            }
            starts.push(mean);
        }
        for (u, cost) in self.prob.descend(starts) {
            let x = self.resc.unmap(&u);
            let value = prob.objective.eval_upper(&x) + cost * self.resc.s_obj;
            if value < lowest.value {
                *lowest = Lowest { value, at: x };
            }
        }
    }

    /// `prob` about `centre`, in units of how far the optimal measure is from it,
    /// or as much smaller as it takes to have no larger coefficients than this
    /// solve had. Larger ones make a larger error, and where the moments are off
    /// they can put the measure a thousand units away.
    fn units_about(&self, prob: &PolyProblem, centre: &[f64]) -> (PolyProblem, Rescaling) {
        /// The least scale over the largest, and the grid the origin is on over
        /// the scale: a short number leaves less round-off.
        const NARROWEST: f64 = 1e-3;
        const GRID: f64 = 1.0 / 1024.0;
        let far: Vec<f64> = (self.place().iter().zip(centre))
            .map(|((mean, dev), x)| (mean - x).hypot(*dev))
            .collect();
        let most = far.iter().fold(0.0_f64, |m, v| m.max(*v));
        let mut scale: Vec<f64> = if most > 0.0 && far.iter().all(|v| v.is_finite()) {
            far.iter()
                .map(|v| v.max(NARROWEST * most).log2().ceil().exp2())
                .collect()
        } else {
            self.resc.scale.clone()
        };
        let about = |scale: &[f64]| {
            let shift = (centre.iter().zip(scale))
                .map(|(x, r)| (x / (GRID * r)).round() * GRID * r)
                .collect();
            prob.about(shift, scale.to_vec())
        };
        let mut units = about(&scale);
        while units.1.s_obj > self.resc.s_obj {
            scale.iter_mut().for_each(|r| *r *= 0.5);
            let smaller = about(&scale);
            // The constant is there in any units.
            if smaller.1.s_obj >= units.1.s_obj {
                break;
            }
            units = smaller;
        }
        units
    }

    /// About how far off [`Self::bound`] is: how far it is from the lowest value
    /// found. A bound above that is wrong by at least the difference. One below
    /// can be right, as the relaxation need not be exact, so the difference
    /// counts up to what the solve leaves open, which is [`Self::miss`] or what
    /// `tol` is worth in its units. With nothing found it is [`Self::miss`].
    fn error(&self, lowest: &Lowest, tol: f64) -> f64 {
        if !self.converged() {
            return f64::INFINITY;
        }
        let miss = self.miss() * self.resc.s_obj;
        if lowest.at.is_empty() {
            return miss;
        }
        let above = self.bound() - lowest.value;
        above.max((-above).min(miss.max(tol * self.resc.s_obj)))
    }

    /// What the error of a solve in the units `resc` is proportional to, for a
    /// solution at `place`: the objective's scale times the largest moment.
    fn error_scale(resc: &Rescaling, place: &[(f64, f64)], d: usize) -> f64 {
        let far = place
            .iter()
            .zip(resc.shift.iter().zip(&resc.scale))
            .map(|((mean, dev), (s, r))| ((mean - s).powi(2) + dev * dev) / (r * r))
            .fold(1.0, f64::max);
        resc.s_obj * far.powi(d as i32)
    }

    /// About how far off [`Self::gamma`] is.
    ///
    /// The SDP's identity `p − γ = σ₀ + …` holds only up to a residual
    /// polynomial `e`, so all it proves is `p(u) ≥ γ + e(u)`. Without a box
    /// nothing bounds `e` (see [`certified_slack`]), but where it matters is at
    /// the minimizers, and there the moments say how large each `u^α` is.
    fn miss(&self) -> f64 {
        let mut e = self.qp.b.clone();
        for t in &self.qp.a {
            e[t.row] -= t.val * self.sol.x[t.col];
        }
        let at_zero = self.sol.y[self.mi.row_of[&vec![0; self.mi.n_vars]]];
        let sum: f64 = e.iter().zip(&self.sol.y).map(|(e, y)| (e * y).abs()).sum();
        sum / at_zero.abs()
    }
}

/// One [`sos_minimize`] attempt at a fixed relaxation order `d`.
fn sos_minimize_at<F>(
    prob: &PolyProblem,
    d: usize,
    opts: &QpOptions,
    mut make_backend: F,
) -> SosSolution
where
    F: FnMut() -> Box<dyn SparseSymLinearSolverInterface>,
{
    let solved = Relaxation::solve(prob, d, opts, &mut make_backend);
    let gamma = solved.gamma();
    let Relaxation {
        prob,
        resc,
        qp,
        mi,
        sol,
        tol,
        ..
    } = &solved;

    // Make the bound rigorous where that is possible: subtract the measured
    // miss in the SOS identity, so `lower_bound` is a true lower bound rather
    // than one that merely converged (see `certified_slack`). Only the reported
    // value moves — the moments, and hence exactness and the minimizers, are
    // read from the unmodified solve.
    let slack = if resc.boxed && sol.status == QpStatus::Optimal {
        certified_slack(qp, mi, &sol.x)
    } else {
        None
    };
    let certified = slack.is_some();
    let lower_bound = (gamma - slack.unwrap_or(0.0)) * resc.s_obj;
    if sol.status != QpStatus::Optimal {
        return SosSolution {
            lower_bound,
            status: sol.status,
            is_exact: false,
            num_minimizers: 0,
            minimizers: Vec::new(),
            certified: false,
            order: d,
        };
    }

    let mut rec = solved.recover(mi, &sol.y);

    // Facial reduction. The interior-point solver lands on the analytic-center
    // (maximum-rank) optimal moment matrix, which is flat only when the optimum
    // is unique; a non-unique optimum (free moment directions, or spurious
    // pseudo-moments invisible to a finite relaxation) inflates the rank and
    // defeats flat truncation. Re-solve with a small trace penalty `ε·θ` on the
    // objective (a low-rank / nuclear-norm surrogate): its moments collapse the
    // spurious rank, so an exact relaxation now certifies and the minimizers
    // can be extracted. The reported bound stays the unperturbed `γ*`.
    if !rec.is_exact {
        const TRACE_EPS: f64 = 1e-4;
        let (qp2, cones2, mi2) = build_sos_sdp(prob, Some(d), Some(TRACE_EPS * solved.allowance));
        let inner = QpOptions { tol: *tol, ..*opts };
        let sol2 = solve_socp_ipm_as_scaled(&qp2, &cones2, &inner, &mut make_backend);
        if sol2.status == QpStatus::Optimal {
            // Validate the re-solve's atoms against the UNPERTURBED, uncertified
            // `γ`: the trace penalty changes the moment matrix, not the value
            // being certified, and the certification slack is a reporting
            // correction that must not move the exactness test.
            let rec2 = solved.recover(&mi2, &sol2.y);
            if rec2.is_exact {
                rec = rec2;
            }
        }
    }

    SosSolution {
        lower_bound,
        status: sol.status,
        certified,
        is_exact: rec.is_exact,
        num_minimizers: rec.num_minimizers,
        // Atoms are extracted in the normalized `u` coordinates the SDP was
        // built in; report them in the caller's `x`.
        minimizers: rec.minimizers.iter().map(|u| resc.unmap(u)).collect(),
        order: d,
    }
}

/// Flat-truncation test + minimizer extraction from an SDP solution's moments.
struct Recovery {
    is_exact: bool,
    num_minimizers: usize,
    minimizers: Vec<Vec<f64>>,
}

/// Read the moment matrix out of the equality duals `y` (`y_α = y[row_of(α)]`,
/// with `y_0 = 1` by γ-stationarity up to a global sign), test flat truncation
/// (`rank M_d = rank M_{d−1}`), and extract the global minimizers when flat.
///
/// For a *constrained* program the flat-truncation rank test on the moment
/// matrix `M_d` alone is only sufficient for a representing measure on `ℝⁿ`; its
/// atoms need not lie in the feasible set `K`. When some constraint has
/// `dg = ⌈deg/2⌉ > 1` (degree > 2), the `rank M_d = rank M_{d−1}` window is a
/// strictly weaker condition than the `rank M_d = rank M_{d−dg}` window that
/// Curto–Fialkow/Henrion–Lasserre require to pin the atoms to `K`, so a flat
/// `M_d` can yield atoms outside `K` (M21). We therefore validate the extracted
/// atoms against `prob`'s constraints and withdraw the exactness certificate if
/// any atom is infeasible — `lower_bound` remains a valid lower bound.
fn recover_from_moments(
    prob: &PolyProblem,
    mi: &MomentInfo,
    y: &[f64],
    // `bound_scaled` is the certified bound in the EQUILIBRATED space: `prob`
    // here is the scaled problem, so the user-units bound must be divided by
    // `s_obj` before it can be compared against `prob.objective.eval`.
    bound_scaled: f64,
    // See [`box_allowance`].
    allowance: f64,
) -> Recovery {
    let moment = |alpha: &[usize]| -> f64 { y[mi.row_of[alpha]] };
    let zero = vec![0usize; mi.n_vars];
    let sign = if moment(&zero) < 0.0 { -1.0 } else { 1.0 };

    // Moment matrix M_d[i][j] = y_{basis0ᵢ + basis0ⱼ} (row-major).
    let big_n = mi.basis0.len();
    let mut m = vec![0.0; big_n * big_n];
    for i in 0..big_n {
        for j in 0..big_n {
            let a: Vec<usize> = mi.basis0[i]
                .iter()
                .zip(&mi.basis0[j])
                .map(|(p, q)| p + q)
                .collect();
            m[i * big_n + j] = sign * moment(&a);
        }
    }
    let rank_full = psd_rank(&m, big_n);

    // Flat truncation: compare with the rank on the degree-≤(d−1) sub-basis.
    let is_exact = if mi.d == 0 {
        true // a constant objective is trivially exact
    } else {
        let lower_idx: Vec<usize> = (0..big_n)
            .filter(|&i| mi.basis0[i].iter().sum::<usize>() < mi.d)
            .collect();
        let sub_n = lower_idx.len();
        let mut sub = vec![0.0; sub_n * sub_n];
        for (a, &ia) in lower_idx.iter().enumerate() {
            for (b, &ib) in lower_idx.iter().enumerate() {
                sub[a * sub_n + b] = m[ia * big_n + ib];
            }
        }
        psd_rank(&sub, sub_n) == rank_full
    };

    let mut minimizers = if is_exact && rank_full >= 1 && mi.d >= 1 {
        extract_atoms(mi, rank_full, |alpha| sign * y[mi.row_of[alpha]])
    } else {
        Vec::new()
    };

    // Atom-feasibility guard (M21). The flat-truncation test above certifies a
    // representing measure on ℝⁿ but not that its atoms lie in K; for a
    // constrained program an extracted atom may violate a constraint (this is
    // exactly the gap when some gᵢ has degree > 2). If any recovered atom is
    // infeasible the exactness certificate is unsound, so withdraw it: report
    // is_exact = false with no minimizers. The lower bound is unaffected (it is
    // a valid lower bound regardless of flatness).
    const FEAS_TOL: f64 = 1e-4;
    let atoms_feasible = (mi.d >= 1)
        && !minimizers.is_empty()
        && minimizers.iter().all(|x| prob.is_feasible(x, FEAS_TOL));
    let mut is_exact = is_exact && (minimizers.is_empty() || atoms_feasible);

    // Atom-objective guard. Feasibility is not enough: an extracted atom must
    // also *attain* the certified bound, i.e. `p(atom) ≈ γ*`. When it does not,
    // the moment matrix we read is not the optimal measure and the exactness
    // certificate is unsound.
    //
    // This is not hypothetical. The low-rank (min-trace) re-solve above exists
    // to collapse rank inflated by spurious pseudo-moments, but it selects the
    // *lowest-rank* near-optimal moment matrix — and when the true optimal
    // measure has several atoms, a rank-1 matrix concentrated on a single
    // non-minimizing point can be near-optimal too. The relaxation then reports
    // `is_exact = true` with `num_minimizers = 1` and hands back the measure's
    // mean rather than a minimizer. Himmelblau's function (four global
    // minimizers) is the reference case: it returned one "minimizer" whose
    // objective drifted from 4e-2 to 3e+1 as the order rose, while the bound
    // stayed correct at ~0.
    //
    // The bound is a valid lower bound regardless, so withdrawing exactness
    // costs nothing that was sound to begin with.
    if is_exact && !minimizers.is_empty() {
        let attains = minimizers.iter().all(|x| {
            let mag = prob.objective.eval_magnitude(x).max(allowance);
            (prob.objective.eval(x) - bound_scaled).abs() <= ATOM_OBJ_TOL * mag
        });
        if !attains {
            is_exact = false;
        }
    }

    if !is_exact {
        minimizers.clear();
    }
    let num_minimizers = if is_exact { rank_full } else { 0 };

    Recovery {
        is_exact,
        num_minimizers,
        minimizers,
    }
}

/// Extract the `r` global minimizers (atoms of the optimal measure) from a
/// flat moment matrix, using only the symmetric eigensolver.
///
/// Multiplication by a real variable `x_k` is **self-adjoint** in the moment
/// inner product `⟨f,g⟩ = L(fg)`, so whitening the degree-≤(d−1) moment
/// matrix `M` (`Wᵀ M W = I_r`) turns each multiplication operator into a
/// symmetric `r×r` matrix `B_k = Wᵀ M^{(k)} W`, where `M^{(k)}_{ij} =
/// y_{βᵢ+βⱼ+eₖ}` (a shifted moment matrix, available because flatness keeps
/// the degree ≤ 2d−1). The `B_k` commute, so a generic combination
/// `Σ cₖ Bₖ` is symmetric with the *common* eigenvectors `q_t`; the atoms'
/// coordinates are the Rayleigh quotients `x*_{t,k} = q_tᵀ Bₖ q_t`.
fn extract_atoms(mi: &MomentInfo, r: usize, moment: impl Fn(&[usize]) -> f64) -> Vec<Vec<f64>> {
    let n = mi.n_vars;
    // Quotient basis: monomials of degree ≤ d−1 (flatness ⇒ these span it).
    let sub: Vec<Vec<usize>> = mi
        .basis0
        .iter()
        .filter(|b| b.iter().sum::<usize>() < mi.d)
        .cloned()
        .collect();
    let s = sub.len();
    if s < r || r == 0 {
        return Vec::new();
    }
    let mono = |i: usize, j: usize, shift: Option<usize>| -> Vec<usize> {
        (0..n)
            .map(|t| sub[i][t] + sub[j][t] + usize::from(shift == Some(t)))
            .collect()
    };

    // M (s×s) and its top-r eigenpairs → whitening W (s×r), Wᵀ M W = I_r.
    let mut m = vec![0.0; s * s];
    for i in 0..s {
        for j in 0..s {
            m[i * s + j] = moment(&mono(i, j, None));
        }
    }
    let mut vals = vec![0.0; s];
    let mut vecs = vec![0.0; s * s]; // column-major eigenvectors, ascending
    if !symmetric_eigen(&m, s, &mut vals, &mut vecs) {
        return Vec::new();
    }
    // W column t ← eigenvector (s−1−t) scaled by 1/√λ.
    let mut w = vec![0.0; s * r]; // row-major s×r
    for t in 0..r {
        let e = s - 1 - t;
        let scale = 1.0 / vals[e].max(1e-12).sqrt();
        for i in 0..s {
            w[i * r + t] = vecs[e * s + i] * scale;
        }
    }

    // Whitened multiplication matrices B_k = Wᵀ M^{(k)} W  (r×r, symmetric).
    let mut bk: Vec<Vec<f64>> = Vec::with_capacity(n);
    for k in 0..n {
        let mut mk = vec![0.0; s * s];
        for i in 0..s {
            for j in 0..s {
                mk[i * s + j] = moment(&mono(i, j, Some(k)));
            }
        }
        // B = Wᵀ Mk W.
        let mut mw = vec![0.0; s * r]; // Mk · W
        for i in 0..s {
            for t in 0..r {
                let mut acc = 0.0;
                for j in 0..s {
                    acc += mk[i * s + j] * w[j * r + t];
                }
                mw[i * r + t] = acc;
            }
        }
        let mut b = vec![0.0; r * r];
        for a in 0..r {
            for c in 0..r {
                let mut acc = 0.0;
                for i in 0..s {
                    acc += w[i * r + a] * mw[i * r + c];
                }
                b[a * r + c] = acc;
            }
        }
        bk.push(b);
    }

    // Generic combination Σ cₖ Bₖ; its eigenvectors are the common atoms'
    // directions (cₖ = √(k+1) generically separates the combined eigenvalues).
    let mut comb = vec![0.0; r * r];
    for (k, b) in bk.iter().enumerate() {
        let ck = ((k + 1) as f64).sqrt();
        for idx in 0..r * r {
            comb[idx] += ck * b[idx];
        }
    }
    let mut cvals = vec![0.0; r];
    let mut cvecs = vec![0.0; r * r];
    if !symmetric_eigen(&comb, r, &mut cvals, &mut cvecs) {
        return Vec::new();
    }

    // Atom t: coordinate k = q_tᵀ B_k q_t (q_t orthonormal).
    let mut atoms = Vec::with_capacity(r);
    for t in 0..r {
        let q: Vec<f64> = (0..r).map(|i| cvecs[t * r + i]).collect();
        let atom: Vec<f64> = bk
            .iter()
            .map(|b| {
                let mut acc = 0.0;
                for a in 0..r {
                    for c in 0..r {
                        acc += q[a] * b[a * r + c] * q[c];
                    }
                }
                acc
            })
            .collect();
        atoms.push(atom);
    }
    atoms
}

/// Numerical rank of a symmetric PSD matrix (row-major `n×n`) for flat
/// truncation, by the **largest spectral gap**.
///
/// A fixed relative threshold is fragile here: a flat moment matrix has a few
/// `O(1)` eigenvalues (one per atom) and a noise floor set by the solver's
/// dual accuracy, but where that floor lands varies with the driver — the
/// homogeneous self-dual embedding leaves an `O(1e-5)` residual while the
/// symmetric driver reaches `O(1e-7)`, straddling any single cutoff. What is
/// invariant is the *gap*: there are many orders of magnitude between the
/// smallest true eigenvalue and the largest noise eigenvalue. So we sort the
/// eigenvalues descending and cut at the largest consecutive ratio, searching
/// only within the plausible band `(1e-9, 1e-2)·λ_max` — above the band an
/// eigenvalue is certainly real, below it is certainly numerical zero. With no
/// gap in the band the matrix is effectively full rank over that band.
/// Tolerance for the atom-objective guard, relative to the objective's
/// magnitude at the atom (`eval_magnitude`, the cancellation scale — a bare
/// absolute test is meaningless for a polynomial whose terms cancel to ~0).
///
/// Chosen from measurement, not taste. Across every extraction-exercising test
/// that *asserts* exactness, the relative residual of a genuine minimizer is
/// `4e-10 … 2.3e-7`, the worst being the rank-4 `facial_reduction_four_
/// minimizers_2d_order_three` at `2.35e-7`. Non-minimizing atoms that were
/// wrongly certified exact measure far higher: boxed Rosenbrock-2D
/// (gh #281) lands at `1.05e-5 … 1.26e-5`, Himmelblau at `6.4e-5 … 7.3e-2`,
/// Goldstein-Price's conditioning-limited atom at `2.5e-5`.
///
/// An earlier `1e-3` was ~7x below the worst *far* bogus atom but sat far
/// ABOVE Rosenbrock's, whose flat "banana" valley makes a point `0.26` from
/// the true minimizer `(1, 1)` still read `f ≈ 0` — precisely the case the
/// objective test must catch. `1e-6` is ~4x above the worst genuine case and
/// ~10x below Rosenbrock's, cleanly separating them (both are deterministic
/// for the test backend). When it fires, `is_exact` is withdrawn and the
/// (still valid) lower bound is returned with no minimizers — the safe
/// failure — rather than a confidently wrong point.
const ATOM_OBJ_TOL: f64 = 1e-6;

fn psd_rank(mat: &[f64], n: usize) -> usize {
    if n == 0 {
        return 0;
    }
    let mut vals = vec![0.0; n];
    let mut vecs = vec![0.0; n * n];
    if !symmetric_eigen(mat, n, &mut vals, &mut vecs) {
        return n;
    }
    // Eigenvalues descending, floored at 0 (PSD; tiny negatives are noise),
    // normalized by λ_max so the bands below are absolute.
    let mut d: Vec<f64> = vals.iter().rev().map(|&v| v.max(0.0)).collect();
    let max = d[0];
    if max <= 1e-12 {
        return 0;
    }
    for v in &mut d {
        *v /= max;
    }
    const HI: f64 = 1e-2; // ≥ HI ⇒ certainly a real eigenvalue
    const LO: f64 = 1e-9; // ≤ LO ⇒ certainly numerical zero
    const MIN_GAP: f64 = 1e2; // a real rank cut spans ≥ this ratio
    let r_certain = d.iter().filter(|&&v| v >= HI).count();
    let r_possible = d.iter().filter(|&&v| v > LO).count();
    if r_certain == r_possible {
        return r_certain; // nothing in the ambiguous band
    }
    // Cut at the largest consecutive ratio gap within the ambiguous band; if no
    // gap clears MIN_GAP, keep every eigenvalue above the numerical-zero floor.
    let mut rank = r_possible;
    let mut best = MIN_GAP;
    for i in r_certain.max(1)..r_possible {
        let ratio = d[i - 1] / d[i].max(1e-300);
        if ratio > best {
            best = ratio;
            rank = i;
        }
    }
    rank
}

#[cfg(test)]
mod tests {
    use super::*;
    use pounce_feral::FeralSolverInterface;

    fn backend() -> Box<dyn SparseSymLinearSolverInterface> {
        Box::new(FeralSolverInterface::new())
    }

    /// The box `|x| ≤ 42` puts a coefficient of `10⁶` on `x⁴`, and `tol` of that
    /// is no small number beside the minimum. The bound of `well` was
    /// `0.006` too low, with the local maximum `0`, `0.49` above it, as the exact
    /// minimizer; that of `slope` was `0.1` too low with the minimizer `0.003`
    /// above the minimum.
    #[test]
    fn a_wide_box_costs_no_digits() {
        let on_box = |p: &[(usize, f64)], half: f64| {
            let poly = |t: &[(usize, f64)]| {
                Polynomial::new(1, t.iter().map(|&(e, c)| (vec![e], c)).collect())
            };
            PolyProblem {
                n_vars: 1,
                objective: poly(p),
                inequalities: vec![poly(&[(0, half * half), (2, -1.0)])],
                equalities: vec![],
            }
        };
        // Two minimizers, `±1.0281`, which one order cannot tell apart.
        let well = on_box(&[(0, 0.6236), (2, -0.9274), (4, 0.4387)], 42.0);
        let least = 0.6236 - 0.9274_f64.powi(2) / (4.0 * 0.4387);
        let slope = on_box(&[(1, -1.0), (2, 0.5), (4, 1.0)], 80.0);
        // 4x³ + x = 1 at one half.
        let lowest = -0.5 + 0.125 + 0.0625;
        for (prob, value) in [(well, least), (slope, lowest)] {
            let sol = sos_minimize(&prob, None, backend);
            assert!(sol.status == QpStatus::Optimal && sol.certified, "{sol:?}");
            let short = value - sol.lower_bound;
            assert!((0.0..1e-4).contains(&short), "{short} below {value}");
            for x in &sol.minimizers {
                let above = prob.objective.eval(x) - value;
                assert!(above < 1e-4, "{x:?} is {above} above {value}");
            }
        }
    }

    #[test]
    fn himmelblau_never_returns_a_non_minimizing_atom() {
        // Himmelblau's function: f = (x²+y−11)² + (x+y²−7)², four global
        // minimizers with f* = 0. The moment relaxation is not flat at the
        // analytic center here, so the low-rank re-solve collapses it to rank 1
        // — and the resulting single "minimizer" drifted further from a true one
        // as the order ROSE: f(atom) = 4e-2, 4.2, then 30. `is_exact` was true
        // throughout, so a caller reading `minimizers[0]` got a non-minimizer
        // with no signal. The bound stayed correct (~0) the whole time.
        //
        // The guarantee asserted here is the one that matters: whatever comes
        // back is validated against the certified bound, so a reported
        // minimizer really is one. Under-reporting the COUNT is a known
        // remaining limitation (see `SosSolution::num_minimizers`).
        let p = Polynomial::new(
            2,
            vec![
                (vec![4, 0], 1.0),
                (vec![0, 4], 1.0),
                (vec![2, 1], 2.0),
                (vec![1, 2], 2.0),
                (vec![2, 0], -21.0),
                (vec![0, 2], -13.0),
                (vec![1, 0], -14.0),
                (vec![0, 1], -22.0),
                (vec![0, 0], 170.0),
            ],
        );
        let prob = PolyProblem::new(p);
        let himmelblau = |x: f64, y: f64| (x * x + y - 11.0).powi(2) + (x + y * y - 7.0).powi(2);

        for order in [2usize, 3, 4] {
            let r = sos_minimize(&prob, Some(order), backend);
            assert_eq!(r.status, QpStatus::Optimal, "order {order}: {:?}", r.status);

            // The bound stays a valid lower bound at every order — this never
            // regressed, and the fix must not cost it.
            assert!(
                r.lower_bound <= 1e-4,
                "order {order}: bound {} exceeds the true global minimum of 0",
                r.lower_bound
            );

            // Every returned minimizer must be near a TRUE one. Distance is the
            // meaningful test rather than f alone: Himmelblau is steep near its
            // minima, so a legitimately approximate atom at a low relaxation
            // order still carries a visible objective value (order 2 lands
            // 0.033 away, f = 4e-2). The failure being guarded against is not
            // imprecision but a point that is nowhere near any minimizer —
            // orders 3 and 4 previously returned atoms 1.0 and 2.0 away.
            const TRUE_MINIMIZERS: [(f64, f64); 4] = [
                (3.0, 2.0),
                (-2.805118, 3.131312),
                (-3.779310, -3.283186),
                (3.584428, -1.848126),
            ];
            for m in &r.minimizers {
                let nearest = TRUE_MINIMIZERS
                    .iter()
                    .map(|(a, b)| ((m[0] - a).powi(2) + (m[1] - b).powi(2)).sqrt())
                    .fold(f64::INFINITY, f64::min);
                assert!(
                    nearest < 0.1,
                    "order {order}: reported minimizer ({}, {}) is {nearest:.3} from the \
                     nearest true minimizer (f = {:.3e})",
                    m[0],
                    m[1],
                    himmelblau(m[0], m[1])
                );
            }
            // And exactness must not be claimed with an unvalidated set.
            if r.is_exact {
                assert_eq!(
                    r.num_minimizers,
                    r.minimizers.len(),
                    "order {order}: num_minimizers disagrees with the returned atoms"
                );
            }
        }
    }

    /// The Motzkin polynomial `x⁴y² + x²y⁴ − 3x²y² + 1` is nonnegative and, less
    /// any constant, not a sum of squares: no order has a bound to give. An SDP
    /// solved to a tolerance finds one all the same, by moments that grow until
    /// they outweigh it (-1880, -32 and -3 at orders 3, 4 and 5 with
    /// `tol = 1e-6`). None of them is `Optimal`.
    #[test]
    fn motzkin_uncertified_fallback_is_not_disguised_as_optimal() {
        let prob = PolyProblem::new(poly(&[
            ([4, 2], 1.0),
            ([2, 4], 1.0),
            ([2, 2], -3.0),
            ([0, 0], 1.0),
        ]));
        for (order, tol) in [(3, 1e-6), (3, 1e-8), (4, 1e-6)] {
            let opts = QpOptions { tol, ..sos_opts() };
            let r = sos_minimize_opts(&prob, Some(order), &opts, backend);
            assert_ne!(r.status, QpStatus::Optimal, "tol {tol}: {r:?}");
            assert_eq!(r.order, order, "tol {tol}: {r:?}");
        }
    }

    /// gh #345: a coarser order whose bound is not certified does not stand in
    /// for the requested one. Order 2 converges in 8 iterations and order 4 needs
    /// more than 10. Without the gate the answer to order 4 is order 2's, as
    /// `Optimal`, and nothing says that order 4 failed.
    #[test]
    fn an_uncertified_coarser_order_does_not_stand_in_for_a_failed_one() {
        let prob = PolyProblem::new(poly(&[
            ([4, 0], 1.0),
            ([0, 4], 1.0),
            ([2, 0], -2.0),
            ([0, 2], -1.0),
            ([1, 1], 0.5),
            ([1, 0], 0.3),
        ]));
        let opts = QpOptions {
            max_iter: 9,
            ..sos_opts()
        };
        let coarse = sos_minimize_opts(&prob, Some(2), &opts, backend);
        assert_eq!(coarse.status, QpStatus::Optimal, "{coarse:?}");
        assert!(!coarse.certified, "{coarse:?}");
        let r = sos_minimize_opts(&prob, Some(4), &opts, backend);
        assert_ne!(r.status, QpStatus::Optimal, "{r:?}");
        assert_eq!(r.order, 4, "{r:?}");
    }

    #[test]
    fn monomial_count_is_binomial() {
        // #monomials over n vars of degree ≤ d is C(n+d, d).
        assert_eq!(monomials(1, 2).len(), 3); // 1, x, x²
        assert_eq!(monomials(2, 1).len(), 3); // 1, x, y
        assert_eq!(monomials(2, 2).len(), 6); // 1,x,y,x²,xy,y²
        assert_eq!(monomials(3, 2).len(), 10);
    }

    #[test]
    fn univariate_quartic_known_minimum() {
        // p(x) = x⁴ − 2x² + 3.  p' = 4x³ − 4x = 0 ⇒ x = 0, ±1; min at ±1 is
        // 1 − 2 + 3 = 2.  p − 2 = (x² − 1)² is SOS, so the bound is exact.
        let p = Polynomial::new(1, vec![(vec![4], 1.0), (vec![2], -2.0), (vec![0], 3.0)]);
        let r = sos_lower_bound(&p, backend);
        assert_eq!(r.status, QpStatus::Optimal, "{:?}", r.status);
        assert!(
            (r.lower_bound - 2.0).abs() < 1e-5,
            "bound = {}",
            r.lower_bound
        );
    }

    #[test]
    fn shifted_paraboloid_two_vars() {
        // p(x,y) = (x−1)² + y² = x² − 2x + 1 + y².  Min 0 at (1, 0); SOS-exact.
        let p = Polynomial::new(
            2,
            vec![
                (vec![2, 0], 1.0),
                (vec![1, 0], -2.0),
                (vec![0, 0], 1.0),
                (vec![0, 2], 1.0),
            ],
        );
        let r = sos_lower_bound(&p, backend);
        assert_eq!(r.status, QpStatus::Optimal, "{:?}", r.status);
        assert!(r.lower_bound.abs() < 1e-5, "bound = {}", r.lower_bound);
    }

    #[test]
    fn goldstein_price_wide_coefficient_range() {
        // gh #124. The degree-8 Goldstein-Price benchmark has coefficients
        // spanning 144..23616. On the *raw* polynomial the moment SDP is so
        // ill-conditioned it returns no usable bound (numerical_failure /
        // iteration_limit, NaN). With internal coefficient equilibration it
        // solves and certifies the exact global minimum f* = 3.0 at (0, −1).
        let f = Polynomial::new(
            2,
            vec![
                (vec![0, 0], 600.0),
                (vec![0, 1], 720.0),
                (vec![1, 0], 720.0),
                (vec![0, 2], 3060.0),
                (vec![1, 1], -4680.0),
                (vec![2, 0], 1260.0),
                (vec![0, 3], 12288.0),
                (vec![1, 2], -19296.0),
                (vec![2, 1], 7344.0),
                (vec![3, 0], -1072.0),
                (vec![0, 4], 14346.0),
                (vec![1, 3], -23616.0),
                (vec![2, 2], 7776.0),
                (vec![3, 1], 5784.0),
                (vec![4, 0], -2454.0),
                (vec![0, 5], 1944.0),
                (vec![1, 4], -11880.0),
                (vec![2, 3], 5040.0),
                (vec![3, 2], 9840.0),
                (vec![4, 1], -7680.0),
                (vec![5, 0], 1344.0),
                (vec![0, 6], -4428.0),
                (vec![1, 5], -1188.0),
                (vec![2, 4], 8730.0),
                (vec![3, 3], 1240.0),
                (vec![4, 2], -5370.0),
                (vec![5, 1], -168.0),
                (vec![6, 0], 952.0),
                (vec![0, 7], -648.0),
                (vec![1, 6], 1944.0),
                (vec![2, 5], 3672.0),
                (vec![3, 4], -3480.0),
                (vec![4, 3], -4080.0),
                (vec![5, 2], 2592.0),
                (vec![6, 1], 1344.0),
                (vec![7, 0], -768.0),
                (vec![0, 8], 729.0),
                (vec![1, 7], 972.0),
                (vec![2, 6], -1458.0),
                (vec![3, 5], -1836.0),
                (vec![4, 4], 1305.0),
                (vec![5, 3], 1224.0),
                (vec![6, 2], -648.0),
                (vec![7, 1], -288.0),
                (vec![8, 0], 144.0),
            ],
        );
        let r = sos_minimize(&PolyProblem::new(f), Some(0), backend);
        // The #124 contract: a *usable finite bound* instead of NaN. The bound is
        // the stable, reproducible quantity — across runs it lands within ~6e-4 of
        // the true minimum 3.0 (the SDP's relative tolerance, amplified by the
        // scale-back factor max|coef| ≈ 2.4e4). Exactness / minimizer extraction
        // reads the moment matrix's near-null space, which on this
        // conditioning-limited degree-8 problem is sensitive to floating-point
        // nondeterminism (the flat-truncation rank test occasionally flips), so it
        // is *not* asserted here — it usually succeeds, but the bound is the
        // guarantee.
        assert_eq!(r.status, QpStatus::Optimal, "{:?}", r.status);
        assert!(r.lower_bound.is_finite(), "bound = {}", r.lower_bound);
        assert!(
            (r.lower_bound - 3.0).abs() < 5e-3,
            "bound = {}",
            r.lower_bound
        );
    }

    #[test]
    fn equilibration_preserves_a_well_scaled_bound() {
        // The coefficient equilibration (gh #124) must be a no-op on the *value*:
        // an already O(1)-scaled polynomial returns the same bound it did before.
        // p(x) = x² − 4x + 5 has min 1 at x = 2; its max|coef| is 5, so the
        // internal scale-and-unscale round-trip must still report 1.0.
        let p = Polynomial::new(1, vec![(vec![2], 1.0), (vec![1], -4.0), (vec![0], 5.0)]);
        let r = sos_lower_bound(&p, backend);
        assert_eq!(r.status, QpStatus::Optimal);
        assert!(
            (r.lower_bound - 1.0).abs() < 1e-5,
            "bound = {}",
            r.lower_bound
        );
    }

    #[test]
    fn constant_polynomial() {
        // p ≡ 7: the global minimum (and SOS bound) is 7.
        let p = Polynomial::new(1, vec![(vec![0], 7.0)]);
        let r = sos_lower_bound(&p, backend);
        assert_eq!(r.status, QpStatus::Optimal);
        assert!(
            (r.lower_bound - 7.0).abs() < 1e-6,
            "bound = {}",
            r.lower_bound
        );
    }

    #[test]
    fn quadratic_lower_bound() {
        // p(x) = x² − 4x + 5 = (x−2)² + 1.  Min 1; basis degree d = 1.
        let p = Polynomial::new(1, vec![(vec![2], 1.0), (vec![1], -4.0), (vec![0], 5.0)]);
        let r = sos_lower_bound(&p, backend);
        assert_eq!(r.status, QpStatus::Optimal);
        assert!(
            (r.lower_bound - 1.0).abs() < 1e-5,
            "bound = {}",
            r.lower_bound
        );
    }

    /// Lasserre, *SIAM J. Optim.* 11(3):796–817 (2001), Example 5 — the gh #218
    /// constrained quartic. `min −x₁−x₂` over two quartics and the box
    /// `[0,3]×[0,4]`; true global minimum −5.50801.
    fn lasserre_ex5() -> PolyProblem {
        let obj = Polynomial::new(2, vec![(vec![1, 0], -1.0), (vec![0, 1], -1.0)]);
        let g1 = Polynomial::new(
            2,
            vec![
                (vec![4, 0], 2.0),
                (vec![3, 0], -8.0),
                (vec![2, 0], 8.0),
                (vec![0, 0], 2.0),
                (vec![0, 1], -1.0),
            ],
        );
        let g2 = Polynomial::new(
            2,
            vec![
                (vec![4, 0], 4.0),
                (vec![3, 0], -32.0),
                (vec![2, 0], 88.0),
                (vec![1, 0], -96.0),
                (vec![0, 0], 36.0),
                (vec![0, 1], -1.0),
            ],
        );
        PolyProblem::new(obj)
            .ge(g1)
            .ge(g2)
            .ge(Polynomial::new(2, vec![(vec![1, 0], 1.0)]))
            .ge(Polynomial::new(
                2,
                vec![(vec![0, 0], 3.0), (vec![1, 0], -1.0)],
            ))
            .ge(Polynomial::new(2, vec![(vec![0, 1], 1.0)]))
            .ge(Polynomial::new(
                2,
                vec![(vec![0, 0], 4.0), (vec![0, 1], -1.0)],
            ))
    }

    #[test]
    fn affine_substitute_preserves_values() {
        // Substitution is only sound if the rewritten polynomial is the *same
        // function* under the change of variables: q(u) = p(shift + scale·u).
        // Check that pointwise on a polynomial with cross terms and a variable
        // appearing at several degrees.
        let p = Polynomial::new(
            2,
            vec![
                (vec![3, 0], 2.0),
                (vec![2, 1], -1.5),
                (vec![1, 1], 4.0),
                (vec![0, 2], 0.5),
                (vec![1, 0], -3.0),
                (vec![0, 0], 7.0),
            ],
        );
        let shift = [1.5, -2.0];
        let scale = [0.5, 3.0];
        let q = p.affine_substitute(&shift, &scale);
        for &(u0, u1) in &[
            (0.0, 0.0),
            (1.0, -1.0),
            (-1.0, 1.0),
            (0.37, 0.62),
            (-0.8, -0.25),
        ] {
            let x = [shift[0] + scale[0] * u0, shift[1] + scale[1] * u1];
            assert!(
                (q.eval(&[u0, u1]) - p.eval(&x)).abs() < 1e-9,
                "q({u0},{u1}) = {} but p({},{}) = {}",
                q.eval(&[u0, u1]),
                x[0],
                x[1],
                p.eval(&x)
            );
        }
    }

    #[test]
    fn domain_normalization_reports_minimizers_in_original_coordinates() {
        // gh #218. Domain normalization solves the SDP in `u ∈ [−1,1]²`, so a
        // recovered atom must be mapped back or the caller silently receives a
        // point in the wrong coordinate system.
        //
        // The boxes here are deliberately wide, off-center, and *different per
        // variable* (x: [0,10] ⇒ shift 5 scale 5; y: [−5,1] ⇒ shift −2 scale 3),
        // so a transposed or shared map lands visibly wrong rather than
        // coincidentally right.
        //
        // min (x−8)² + (y+3)² s.t. x ∈ [0,10], y ∈ [−5,1] ⇒ min 0 at (8, −3),
        // interior to the box so the box does not distort the optimum.
        let obj = Polynomial::new(
            2,
            vec![
                (vec![2, 0], 1.0),
                (vec![1, 0], -16.0),
                (vec![0, 2], 1.0),
                (vec![0, 1], 6.0),
                (vec![0, 0], 73.0),
            ],
        );
        let prob = PolyProblem::new(obj)
            .ge(Polynomial::new(2, vec![(vec![1, 0], 1.0)]))
            .ge(Polynomial::new(
                2,
                vec![(vec![0, 0], 10.0), (vec![1, 0], -1.0)],
            ))
            .ge(Polynomial::new(
                2,
                vec![(vec![0, 1], 1.0), (vec![0, 0], 5.0)],
            ))
            .ge(Polynomial::new(
                2,
                vec![(vec![0, 0], 1.0), (vec![0, 1], -1.0)],
            ));

        let r = sos_minimize(&prob, None, backend);
        assert_eq!(r.status, QpStatus::Optimal, "{:?}", r.status);
        assert!(r.lower_bound.abs() < 1e-4, "bound = {}", r.lower_bound);
        assert!(r.is_exact, "relaxation should be exact here");
        assert_eq!(r.num_minimizers, 1);
        let m = &r.minimizers[0];
        assert!(
            (m[0] - 8.0).abs() < 1e-3 && (m[1] + 3.0).abs() < 1e-3,
            "minimizer {m:?} is not (8, -3) — coordinates left un-mapped?"
        );
    }

    #[test]
    fn lasserre_ex5_hierarchy_converges_to_the_global_minimum() {
        // gh #218's acceptance criterion, verbatim: "a finite bound ≤ −5.50801,
        // tightening toward it as the order rises."
        //
        // Every order must converge (no `nan`, no iteration limit), every bound
        // must be a valid lower bound, the sequence must be monotone, and the
        // hierarchy must actually reach the optimum rather than plateau.
        const TRUE_MIN: f64 = -5.508013;
        let prob = lasserre_ex5();
        let mut prev = f64::NEG_INFINITY;
        let mut bounds = Vec::new();
        for order in [2usize, 3, 4] {
            let r = sos_constrained_lower_bound(&prob, Some(order), backend);
            assert_eq!(r.status, QpStatus::Optimal, "order {order}: {:?}", r.status);
            // Soundness first: a lower bound may never exceed the true minimum.
            assert!(
                r.lower_bound <= TRUE_MIN + 1e-5,
                "order {order}: bound {} exceeds the true minimum {TRUE_MIN}",
                r.lower_bound
            );
            assert!(
                r.lower_bound >= prev - 1e-6,
                "order {order}: bound {} is looser than order {}'s {prev}",
                r.lower_bound,
                order - 1
            );
            prev = r.lower_bound;
            bounds.push(r.lower_bound);
        }
        // Order 4 is where the hierarchy becomes exact for this problem; before
        // the degenerate-face fix it stalled with no usable bound at all.
        assert!(
            (bounds[2] - TRUE_MIN).abs() < 1e-4,
            "order 4 bound {} should reach the global minimum {TRUE_MIN}; got the sequence {bounds:?}",
            bounds[2]
        );
        // And the hierarchy must genuinely tighten, not sit at the trivial box
        // bound: order 2 is −7 (the quartics barely participate there).
        assert!(
            bounds[0] < bounds[1] - 1e-3 && bounds[1] < bounds[2] - 1e-3,
            "hierarchy did not tighten: {bounds:?}"
        );
    }

    #[test]
    fn certified_bound_is_a_true_lower_bound_not_merely_an_accurate_one() {
        // The soundness fix. A converged SDP reports a `γ` that is accurate but
        // not necessarily *below* the minimum: on this problem at order 4 the
        // raw value came back 2.2e-7 ABOVE the true minimum, which makes it not
        // a lower bound at all — the one genuinely unsound failure mode for
        // this API, and one no amount of solver tolerance removes.
        //
        // The certified value subtracts the SOS identity's measured miss, so it
        // is valid however the solve went. `TRUE_MIN` here is not the issue's
        // quoted figure but an independently computed one (400-start SLSQP),
        // and the assertion is strict — no tolerance slack — because the whole
        // point is that the bound must genuinely be below it.
        const TRUE_MIN: f64 = -5.508013271595;
        let prob = lasserre_ex5();
        for order in [2usize, 3, 4, 5] {
            let r = sos_minimize(&prob, Some(order), backend);
            assert_eq!(r.status, QpStatus::Optimal, "order {order}");
            assert!(
                r.certified,
                "order {order}: a fully boxed problem must certify"
            );
            assert!(
                r.lower_bound <= TRUE_MIN,
                "order {order}: certified bound {} is ABOVE the true minimum {TRUE_MIN} \
                 — not a lower bound",
                r.lower_bound
            );
            // Validity must not come from being uselessly loose: order 4 still
            // has to land within 1e-4 of the optimum.
            if order >= 4 {
                assert!(
                    r.lower_bound >= TRUE_MIN - 1e-4,
                    "order {order}: bound {} is valid but far too loose",
                    r.lower_bound
                );
            }
        }
    }

    #[test]
    fn certification_is_withheld_when_the_domain_is_unbounded() {
        // Certification rests on `|u^α| ≤ 1` over the feasible set, so it needs
        // a box. Without one the residual polynomial cannot be bounded below at
        // all, and claiming a certificate would be a lie — the flag must say so
        // rather than the bound silently pretending.
        let p = Polynomial::new(1, vec![(vec![2], 1.0), (vec![1], -4.0), (vec![0], 5.0)]);
        let r = sos_minimize(&PolyProblem::new(p), None, backend);
        assert_eq!(r.status, QpStatus::Optimal);
        assert!(!r.certified, "an unconstrained problem cannot be certified");
    }

    #[test]
    fn square_box_idiom_is_recognized_for_certification() {
        // `1 − x² ≥ 0` is the idiomatic way to write a box in an SOS model, and
        // bounds x just as surely as the linear pair does. Missing it would
        // leave obviously-bounded textbook problems uncertifiable.
        // min −x s.t. 1 − x² ≥ 0  ⇒  min = −1 at x = 1.
        let prob = PolyProblem::new(Polynomial::new(1, vec![(vec![1], -1.0)]))
            .ge(Polynomial::new(1, vec![(vec![0], 1.0), (vec![2], -1.0)]));
        let r = sos_minimize(&prob, None, backend);
        assert_eq!(r.status, QpStatus::Optimal);
        assert!(r.certified, "the `c − a·x² ≥ 0` idiom should be recognized");
        assert!(
            r.lower_bound <= -1.0,
            "certified bound {} is above the true minimum -1",
            r.lower_bound
        );
        assert!(
            r.lower_bound >= -1.0 - 1e-6,
            "bound {} too loose",
            r.lower_bound
        );
    }

    #[test]
    fn loosening_tol_costs_tightness_but_never_validity() {
        // The knob gh #218 asked for. Loosening `tol` is the escape hatch for a
        // relaxation that will not converge — and because certification measures
        // the actual miss rather than trusting the solve, a sloppier solve buys
        // a weaker bound, never an invalid one.
        const TRUE_MIN: f64 = -5.508013271595;
        let prob = lasserre_ex5();
        let mut prev_gap = 0.0;
        for tol in [1e-10, 1e-8, 1e-6] {
            let opts = QpOptions { tol, ..sos_opts() };
            let r = sos_minimize_opts(&prob, Some(4), &opts, backend);
            assert_eq!(r.status, QpStatus::Optimal, "tol {tol:e}");
            assert!(r.certified, "tol {tol:e}");
            assert!(
                r.lower_bound <= TRUE_MIN,
                "tol {tol:e}: bound {} is above the true minimum",
                r.lower_bound
            );
            // Looser tolerance ⇒ larger measured residual ⇒ looser bound.
            let gap = TRUE_MIN - r.lower_bound;
            assert!(
                gap >= prev_gap,
                "tol {tol:e}: gap {gap:e} should not be tighter than the stricter tolerance's {prev_gap:e}"
            );
            prev_gap = gap;
        }
    }

    #[test]
    fn a_failed_order_falls_back_to_a_coarser_proved_bound() {
        // gh #218 suggestion 2. `sos_minimize` must not answer "no bound" at a
        // high order when it already proved one at a lower order — a coarser
        // bound is still valid, just weaker.
        //
        // Driven through the public entry point on a problem that converges at
        // every order, so what is asserted is the contract that survives: the
        // reported `order` identifies which relaxation produced the bound, and
        // that bound is always valid.
        let prob = lasserre_ex5();
        for requested in [2usize, 3, 4] {
            let r = sos_minimize(&prob, Some(requested), backend);
            assert_eq!(r.status, QpStatus::Optimal, "order {requested}");
            assert!(
                r.order <= requested,
                "reported order {} exceeds the requested {requested}",
                r.order
            );
            assert!(
                r.lower_bound <= -5.508013 + 1e-5,
                "order {requested} (solved at {}): bound {} exceeds the true minimum",
                r.order,
                r.lower_bound
            );
        }
    }

    #[test]
    fn a_term_that_is_zero_does_not_raise_the_order() {
        let p = poly(&[
            ([2, 0], 1.0),
            ([0, 2], 1.0),
            ([1, 0], -2.0),
            ([4, 0], 0.0),
            ([0, 6], 1.5),
            ([0, 6], -1.5),
        ]);
        let r = sos_minimize(&PolyProblem::new(p), None, backend);
        assert_eq!((r.order, r.status), (1, QpStatus::Optimal));
        assert!((r.lower_bound + 1.0).abs() < 1e-6, "{r:?}");
    }

    #[test]
    fn requested_order_below_the_minimum_admissible_is_raised_not_rejected() {
        // The fallback walks down to the minimum admissible order, so that
        // floor has to be right: the quartic constraints force d >= 2, and
        // asking for 1 must be silently raised rather than looping or building
        // a degree-deficient SDP.
        let prob = lasserre_ex5();
        assert_eq!(min_relaxation_order(&prob), 2);
        let r = sos_minimize(&prob, Some(1), backend);
        assert_eq!(r.status, QpStatus::Optimal);
        assert_eq!(
            r.order, 2,
            "order should be raised to the admissible minimum"
        );
    }

    #[test]
    fn degenerate_moment_sdp_converges_in_a_sane_iteration_count() {
        // gh #218. This relaxation's moment SDP sits on a degenerate face. The
        // affine direction points almost straight out of the PSD cone there, so
        // Mehrotra's σ came back near zero — no centering, exactly where
        // centering was needed — and the step collapsed geometrically until the
        // iterate froze, burning the entire `max_iter` budget to change no digit
        // of the objective.
        //
        // With the centering fallback it converges outright, so assert the
        // strong property rather than the weak one: a real solve in a sane
        // iteration count, nowhere near the budget it used to exhaust.
        let (prob, _resc) = lasserre_ex5().equilibrated();
        let (qp, cones, _mi) = build_sos_sdp(&prob, Some(3), None);
        let opts = QpOptions {
            max_iter: 5000,
            ..sos_opts()
        };
        let sol = solve_socp_ipm_as_scaled(&qp, &cones, &opts, backend);
        assert_eq!(sol.status, QpStatus::Optimal, "{:?}", sol.status);
        assert!(
            sol.iters < 100,
            "took {} of {} iterations",
            sol.iters,
            opts.max_iter
        );
    }

    #[test]
    fn constrained_linear_lower_bound() {
        // min x s.t. x − 1 ≥ 0  ⇒  min = 1 (the constraint binds).
        let prob = PolyProblem::new(Polynomial::new(1, vec![(vec![1], 1.0)]))
            .ge(Polynomial::new(1, vec![(vec![1], 1.0), (vec![0], -1.0)]));
        let r = sos_constrained_lower_bound(&prob, None, backend);
        assert_eq!(r.status, QpStatus::Optimal, "{:?}", r.status);
        assert!(
            (r.lower_bound - 1.0).abs() < 1e-5,
            "bound = {}",
            r.lower_bound
        );
    }

    #[test]
    fn constrained_nonconvex_box() {
        // min −x s.t. 1 − x² ≥ 0  (x ∈ [−1,1])  ⇒  min = −1 at x = 1.
        // The localizing multiplier σ₁ (a nonneg scalar) makes the bound
        // exact — a nonconvex feasible-set bound from the SDP.
        let prob = PolyProblem::new(Polynomial::new(1, vec![(vec![1], -1.0)]))
            .ge(Polynomial::new(1, vec![(vec![0], 1.0), (vec![2], -1.0)]));
        let r = sos_constrained_lower_bound(&prob, None, backend);
        assert_eq!(r.status, QpStatus::Optimal, "{:?}", r.status);
        assert!(
            (r.lower_bound + 1.0).abs() < 1e-5,
            "bound = {}",
            r.lower_bound
        );
    }

    #[test]
    fn constrained_equality_lower_bound() {
        // min x² + y² s.t. x + y − 2 = 0  ⇒  min = 2 at (1,1), via a free
        // multiplier λ(x,y) for the equality.
        let obj = Polynomial::new(2, vec![(vec![2, 0], 1.0), (vec![0, 2], 1.0)]);
        let prob = PolyProblem::new(obj).eq(Polynomial::new(
            2,
            vec![(vec![1, 0], 1.0), (vec![0, 1], 1.0), (vec![0, 0], -2.0)],
        ));
        let r = sos_constrained_lower_bound(&prob, None, backend);
        assert_eq!(r.status, QpStatus::Optimal, "{:?}", r.status);
        assert!(
            (r.lower_bound - 2.0).abs() < 1e-5,
            "bound = {}",
            r.lower_bound
        );
    }

    #[test]
    fn extract_unique_minimizer_1d() {
        // p(x) = x² − 4x + 5 = (x−2)² + 1.  Unique min x* = 2, value 1.
        let p = Polynomial::new(1, vec![(vec![2], 1.0), (vec![1], -4.0), (vec![0], 5.0)]);
        let s = sos_minimize(&PolyProblem::new(p), None, backend);
        assert_eq!(s.status, QpStatus::Optimal);
        assert!(s.is_exact, "should be flat/exact");
        assert_eq!(s.num_minimizers, 1);
        assert_eq!(s.minimizers.len(), 1);
        assert!(
            (s.minimizers[0][0] - 2.0).abs() < 1e-4,
            "x* = {:?}",
            s.minimizers[0]
        );
        assert!((s.lower_bound - 1.0).abs() < 1e-5);
    }

    #[test]
    fn extract_unique_minimizer_2d() {
        // p(x,y) = (x−1)² + (y−2)².  Unique min (1, 2), value 0.
        let p = Polynomial::new(
            2,
            vec![
                (vec![2, 0], 1.0),
                (vec![1, 0], -2.0),
                (vec![0, 2], 1.0),
                (vec![0, 1], -4.0),
                (vec![0, 0], 5.0),
            ],
        );
        let s = sos_minimize(&PolyProblem::new(p), None, backend);
        assert_eq!(s.status, QpStatus::Optimal);
        assert!(s.is_exact);
        assert_eq!(s.num_minimizers, 1);
        let x = &s.minimizers[0];
        assert!(
            (x[0] - 1.0).abs() < 1e-4 && (x[1] - 2.0).abs() < 1e-4,
            "x* = {x:?}"
        );
    }

    #[test]
    fn extracts_two_global_minimizers() {
        // p(x) = x⁴ − 2x² + 3 has TWO global minimizers x = ±1 (value 2).
        // The relaxation is flat (moment-matrix rank 2) and the multi-atom
        // extraction recovers both points.
        let p = Polynomial::new(1, vec![(vec![4], 1.0), (vec![2], -2.0), (vec![0], 3.0)]);
        let s = sos_minimize(&PolyProblem::new(p), None, backend);
        assert_eq!(s.status, QpStatus::Optimal);
        assert!(s.is_exact, "flat truncation should hold");
        assert_eq!(s.num_minimizers, 2, "two atoms at ±1");
        assert_eq!(s.minimizers.len(), 2);
        let mut roots: Vec<f64> = s.minimizers.iter().map(|m| m[0]).collect();
        roots.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert!((roots[0] + 1.0).abs() < 1e-3, "min root {}", roots[0]);
        assert!((roots[1] - 1.0).abs() < 1e-3, "max root {}", roots[1]);
        assert!((s.lower_bound - 2.0).abs() < 1e-5);
    }

    #[test]
    fn facial_reduction_recovers_nonunique_minimizers() {
        // p(x,y) = (x²−1)² + y², global min 0 at (±1, 0). The objective is
        // SOS so the bound is exact (0), but the optimum is non-unique: the
        // interior-point solver lands on the analytic-center moment matrix,
        // whose rank is inflated by a spurious pseudo-moment direction
        // (L(y⁴) > 0 while L(y²) = 0), so plain flat truncation fails. The
        // facial-reduction (minimum-trace) re-solve collapses that rank and
        // recovers both minimizers.
        let p = Polynomial::new(
            2,
            vec![
                (vec![4, 0], 1.0),
                (vec![2, 0], -2.0),
                (vec![0, 0], 1.0),
                (vec![0, 2], 1.0),
            ],
        );
        let s = sos_minimize(&PolyProblem::new(p), None, backend);
        assert_eq!(s.status, QpStatus::Optimal);
        assert!(s.lower_bound.abs() < 1e-5, "bound = {}", s.lower_bound);
        assert!(s.is_exact, "facial reduction should certify exactness");
        assert_eq!(s.num_minimizers, 2, "two atoms at (±1, 0)");
        let mut xs: Vec<f64> = s.minimizers.iter().map(|m| m[0]).collect();
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert!((xs[0] + 1.0).abs() < 1e-2, "x⁻ = {}", xs[0]);
        assert!((xs[1] - 1.0).abs() < 1e-2, "x⁺ = {}", xs[1]);
        for atom in &s.minimizers {
            assert!(atom[1].abs() < 1e-2, "y = {}", atom[1]);
        }
    }

    #[test]
    fn facial_reduction_three_minimizers_degree_six() {
        // p(x) = x²(x−1)²(x+1)² = x⁶ − 2x⁴ + x², a nonnegative sextic with
        // THREE global minima (value 0) at x = −1, 0, 1. The order-3 relaxation
        // is degenerate (a boundary-rank optimum); the HSDE driver solves it and
        // facial reduction recovers all three atoms.
        let p = Polynomial::new(1, vec![(vec![6], 1.0), (vec![4], -2.0), (vec![2], 1.0)]);
        let s = sos_minimize(&PolyProblem::new(p), None, backend);
        assert_eq!(s.status, QpStatus::Optimal, "{:?}", s.status);
        assert!(s.lower_bound.abs() < 1e-5, "bound = {}", s.lower_bound);
        assert!(s.is_exact, "facial reduction should certify exactness");
        assert_eq!(s.num_minimizers, 3, "three atoms at −1, 0, 1");
        let mut roots: Vec<f64> = s.minimizers.iter().map(|m| m[0]).collect();
        roots.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert!((roots[0] + 1.0).abs() < 1e-2, "{roots:?}");
        assert!(roots[1].abs() < 1e-2, "{roots:?}");
        assert!((roots[2] - 1.0).abs() < 1e-2, "{roots:?}");
    }

    #[test]
    fn facial_reduction_four_minimizers_2d_order_three() {
        // p(x,y) = (x²−1)² + (y²−1)², four global minima (value 0) at (±1, ±1).
        // Four atoms need moment-matrix rank 4, which cannot stabilize against
        // the 3-dimensional degree-≤1 subspace until order 3 — a larger, more
        // degenerate SDP that only the HSDE driver carries to optimality.
        let p = Polynomial::new(
            2,
            vec![
                (vec![4, 0], 1.0),
                (vec![2, 0], -2.0),
                (vec![0, 4], 1.0),
                (vec![0, 2], -2.0),
                (vec![0, 0], 2.0),
            ],
        );
        let s = sos_minimize(&PolyProblem::new(p), Some(3), backend);
        assert_eq!(s.status, QpStatus::Optimal, "{:?}", s.status);
        assert!(s.lower_bound.abs() < 1e-5, "bound = {}", s.lower_bound);
        assert!(s.is_exact, "facial reduction should certify exactness");
        assert_eq!(s.num_minimizers, 4, "four atoms at (±1, ±1)");
        for atom in &s.minimizers {
            assert!((atom[0].abs() - 1.0).abs() < 2e-2, "x = {}", atom[0]);
            assert!((atom[1].abs() - 1.0).abs() < 2e-2, "y = {}", atom[1]);
        }
        // All four quadrants present.
        let mut quad = [false; 4];
        for atom in &s.minimizers {
            quad[usize::from(atom[0] > 0.0) + 2 * usize::from(atom[1] > 0.0)] = true;
        }
        assert!(
            quad.iter().all(|&q| q),
            "missing a quadrant: {:?}",
            s.minimizers
        );
    }

    #[test]
    fn sdp_row_order_is_deterministic() {
        // M22: the coefficient-matching rows were emitted in `HashMap`
        // iteration order, so the SDP's row ordering — and hence the solver's
        // floating-point path and results — varied run-to-run. Rust seeds each
        // `HashMap` differently, so building the *same* problem twice in one
        // process exposes it: with a `HashMap` the two builds disagree on row
        // order; with the `BTreeMap` they are identical. Assert determinism via
        // both the RHS vector order and the monomial→row map.
        let p = Polynomial::new(
            2,
            vec![
                (vec![4, 0], 1.0),
                (vec![0, 4], 1.0),
                (vec![2, 2], -1.0),
                (vec![1, 0], -2.0),
                (vec![0, 1], 3.0),
                (vec![0, 0], 5.0),
            ],
        );
        let prob = PolyProblem::new(p);
        let (qp1, _, mi1) = build_sos_sdp(&prob, None, None);
        let (qp2, _, mi2) = build_sos_sdp(&prob, None, None);
        assert!(qp1.b.len() > 1, "need several rows to detect a permutation");
        assert_eq!(qp1.b, qp2.b, "RHS row order differs between builds");
        assert_eq!(
            mi1.row_of, mi2.row_of,
            "monomial→row assignment differs between builds"
        );
    }

    #[test]
    fn constrained_overclaim_rejected_when_atom_infeasible() {
        // min (x+1)²  s.t.  x³ ≥ 0  (feasible set x ≥ 0).  The constrained
        // minimum is 1 at x = 0; the *unconstrained* minimum is 0 at x = −1.
        // At order 2 the localizing constraint is the single scalar L(x³) ≥ 0,
        // far too weak to pin the relaxation's atom to the feasible set: the
        // degree-3 constraint has dg = ⌈3/2⌉ = 2, so the d−1 flat-truncation
        // window is *weaker* than the d−dg window Curto–Fialkow/Henrion–Lasserre
        // require to certify atoms in K. Flat truncation on M_d alone fires and
        // would extract a single atom at x ≈ −0.72 — INFEASIBLE (x³ ≈ −0.37 < 0)
        // — while reporting the unconstrained bound 0 as the exact constrained
        // optimum (M21). The atom-feasibility guard must reject this: is_exact
        // is false, no minimizers, and lower_bound stays a valid lower bound
        // (0 ≤ 1).
        let prob = PolyProblem::new(Polynomial::new(
            1,
            vec![(vec![2], 1.0), (vec![1], 2.0), (vec![0], 1.0)],
        ))
        .ge(Polynomial::new(1, vec![(vec![3], 1.0)]));
        let s = sos_minimize(&prob, Some(2), backend);
        assert_eq!(s.status, QpStatus::Optimal, "{:?}", s.status);
        assert!(
            !s.is_exact,
            "flat M_d truncation extracted an infeasible atom; the certificate \
             must be rejected, got is_exact=true with minimizers {:?}",
            s.minimizers
        );
        assert_eq!(s.num_minimizers, 0);
        assert!(s.minimizers.is_empty());
        // The reported bound is still a valid lower bound on the constrained min.
        assert!(
            s.lower_bound <= 1.0 + 1e-6,
            "bound {} must not exceed the true constrained min 1",
            s.lower_bound
        );
    }

    #[test]
    fn boxed_rosenbrock_never_certifies_a_non_minimizing_atom() {
        // gh #281. Boxed Rosenbrock-2D  f = (1−x)² + 100(y−x²)²  over [−2, 2]²
        // has a unique global minimizer (1, 1) with f* = 0. At orders 2–4 the
        // moment relaxation is not flat at the true measure: the first moments
        // the SDP returns are ≈ (0.86, 0.74), a point that lies in the flat
        // "banana" valley — 0.26 from (1, 1) yet with f ≈ 0.017–0.020, close to
        // the (correct) lower bound of ~0. The relaxation used to report this
        // point with is_exact = true, num_minimizers = 1: a confidently wrong
        // minimizer. The objective residual there (≈1e-5 in equilibrated units)
        // is ~45x the worst genuine extraction, so the tightened atom-objective
        // guard now withdraws exactness and returns the (still valid) bound with
        // no minimizers — the safe failure.
        let f = Polynomial::new(
            2,
            vec![
                (vec![0, 0], 1.0),
                (vec![1, 0], -2.0),
                (vec![2, 0], 1.0),
                (vec![0, 2], 100.0),
                (vec![2, 1], -200.0),
                (vec![4, 0], 100.0),
            ],
        );
        let rosen = |x: &[f64]| (1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0] * x[0]).powi(2);
        // Box [−2, 2]² as standalone variable bounds.
        let prob = PolyProblem::new(f.clone())
            .ge(Polynomial::new(
                2,
                vec![(vec![1, 0], 1.0), (vec![0, 0], 2.0)],
            ))
            .ge(Polynomial::new(
                2,
                vec![(vec![1, 0], -1.0), (vec![0, 0], 2.0)],
            ))
            .ge(Polynomial::new(
                2,
                vec![(vec![0, 1], 1.0), (vec![0, 0], 2.0)],
            ))
            .ge(Polynomial::new(
                2,
                vec![(vec![0, 1], -1.0), (vec![0, 0], 2.0)],
            ));

        for order in [2usize, 3, 4] {
            let r = sos_minimize(&prob, Some(order), backend);
            assert_eq!(r.status, QpStatus::Optimal, "order {order}: {:?}", r.status);

            // The lower bound must remain sound (≤ the true minimum of 0).
            assert!(
                r.lower_bound <= 1e-4,
                "order {order}: bound {} exceeds the true global minimum 0",
                r.lower_bound
            );

            // The core invariant (gh #281): is_exact ⇒ every reported minimizer
            // attains the lower bound. A point with f ≈ 0.02 while the bound is
            // ~0 must NEVER be handed back as an exact minimizer.
            if r.is_exact {
                for m in &r.minimizers {
                    let fx = rosen(m);
                    assert!(
                        (fx - r.lower_bound).abs() <= 1e-3,
                        "order {order}: is_exact=true but minimizer {m:?} has \
                         f = {fx:e}, missing the lower bound {} — a confidently \
                         wrong point",
                        r.lower_bound
                    );
                    // If it truly attains the bound it must also be near (1, 1).
                    assert!(
                        (m[0] - 1.0).hypot(m[1] - 1.0) < 1e-2,
                        "order {order}: exact minimizer {m:?} is not (1, 1)",
                    );
                }
                assert_eq!(
                    r.num_minimizers,
                    r.minimizers.len(),
                    "order {order}: num_minimizers disagrees with the returned atoms",
                );
            } else {
                // The safe failure: no exactness claim ⇒ no minimizers reported.
                assert_eq!(
                    r.num_minimizers, 0,
                    "order {order}: num_minimizers must be 0 when not exact",
                );
                assert!(
                    r.minimizers.is_empty(),
                    "order {order}: minimizers must be empty when not exact",
                );
            }
        }
    }

    /// `prob` with `xⱼ = unitsⱼ·x'ⱼ`: the same problem in other units.
    fn in_units(prob: &PolyProblem, units: &[f64]) -> PolyProblem {
        let zero = vec![0.0; prob.n_vars];
        let sub = |p: &Polynomial| p.affine_substitute(&zero, units);
        PolyProblem {
            n_vars: prob.n_vars,
            objective: sub(&prob.objective),
            inequalities: prob.inequalities.iter().map(sub).collect(),
            equalities: prob.equalities.iter().map(sub).collect(),
        }
    }

    fn poly<const N: usize>(terms: &[([usize; N], f64)]) -> Polynomial {
        Polynomial::new(N, terms.iter().map(|(e, c)| (e.to_vec(), *c)).collect())
    }

    /// Variables without a box, in units from 1e-6 to 1e6 and different ones
    /// for each variable. A quartic of a length in kilometres came back
    /// `Optimal` and `is_exact` with the bound 360 times too high.
    #[test]
    fn the_answer_does_not_depend_on_the_units_of_unboxed_variables() {
        // x⁴ + y⁴ − 2x² − y² + xy/2 + 0.3x, one global minimizer
        let quartic = poly(&[
            ([4, 0], 1.0),
            ([0, 4], 1.0),
            ([2, 0], -2.0),
            ([0, 2], -1.0),
            ([1, 1], 0.5),
            ([1, 0], 0.3),
        ]);
        let free = PolyProblem::new(quartic.clone());
        // inside a disc no box can be read from
        let disc = PolyProblem::new(quartic.clone()).ge(poly(&[
            ([0, 0], 0.5),
            ([2, 0], -1.0),
            ([0, 2], -1.0),
            ([1, 1], -0.1),
        ]));
        // on a parabola
        let curve = PolyProblem::new(quartic).eq(poly(&[([0, 1], 1.0), ([2, 0], -0.7)]));
        for (name, prob) in [("free", free), ("disc", disc), ("curve", curve)] {
            let base = sos_minimize(&prob, None, backend);
            assert!(base.is_exact, "{name}: {base:?}");
            for units in [
                [1e-3, 1e-3],
                [1e3, 1e3],
                [1e6, 1e6],
                [1e-6, 1e-6],
                [1e-4, 1e3],
            ] {
                // x = units·x', so the minimizer reads x / units
                let r = sos_minimize(&in_units(&prob, &units), None, backend);
                assert_eq!(r.status, QpStatus::Optimal, "{name} {units:?}");
                assert!(r.is_exact, "{name} {units:?}");
                assert!(
                    (r.lower_bound - base.lower_bound).abs() < 1e-6,
                    "{name} {units:?}: {} against {}",
                    r.lower_bound,
                    base.lower_bound
                );
                for j in 0..2 {
                    let (x, x0) = (r.minimizers[0][j] * units[j], base.minimizers[0][j]);
                    assert!(
                        (x - x0).abs() < 1e-3,
                        "{name} {units:?}: x[{j}] = {x}, not {x0}"
                    );
                }
            }
        }
    }

    /// `100(y − x²)² + (a − x)²`: every `r_y = r_x²` balances the large terms,
    /// and the scale the small ones chose put the minimizer `(1, 1)` at
    /// `(1, 16)`. The third relaxation then returned no bound at the default
    /// tolerance, and `Optimal` at `0.072`, above the minimum of `0`, at a
    /// tolerance of `1e-6`. In other units the scale has to grow along the
    /// valley, on which neither variable can move alone.
    #[test]
    fn the_scale_follows_a_curved_valley() {
        for a in [1.0, 1.7] {
            let rosenbrock = PolyProblem::new(poly(&[
                ([0, 0], a * a),
                ([1, 0], -2.0 * a),
                ([2, 0], 1.0),
                ([0, 2], 100.0),
                ([2, 1], -200.0),
                ([4, 0], 100.0),
            ]));
            assert_eq!(rosenbrock.equilibrated().1.scale, [1.0, 1.0]);
            for units in [[1.0, 1.0], [1e-3, 1e-3], [1e2, 1e-2]] {
                let prob = in_units(&rosenbrock, &units);
                for order in [2, 3] {
                    for tol in [1e-6, 1e-8] {
                        let at = format!("a {a}, units {units:?}, order {order}, tol {tol}");
                        let opts = QpOptions { tol, ..sos_opts() };
                        let r = sos_minimize_opts(&prob, Some(order), &opts, backend);
                        assert_eq!(r.status, QpStatus::Optimal, "{at}");
                        assert!(r.lower_bound.abs() < 1e-3, "{at}: {}", r.lower_bound);
                    }
                }
            }
        }
    }

    /// The same on `100(y − x³)² + (1 − x)²`, whose valley takes steps of
    /// `(2, 8)`. With none longer than `(2, 4)` the bounds were up to `0.18`, for
    /// a minimum of `0`, or missing.
    #[test]
    fn the_scale_follows_a_cubic_valley() {
        let valley = PolyProblem::new(poly(&[
            ([0, 0], 1.0),
            ([1, 0], -2.0),
            ([2, 0], 1.0),
            ([0, 2], 100.0),
            ([3, 1], -200.0),
            ([6, 0], 100.0),
        ]));
        for units in [[1.0, 1.0], [1e-3, 1e-3], [1e3, 1e-2], [10.0, 1e3]] {
            let prob = in_units(&valley, &units);
            for tol in [1e-6, 1e-8] {
                let at = format!("units {units:?}, tol {tol}");
                let opts = QpOptions { tol, ..sos_opts() };
                let r = sos_minimize_opts(&prob, Some(3), &opts, backend);
                assert_eq!(r.status, QpStatus::Optimal, "{at}");
                assert!(r.lower_bound.abs() < 1e-3, "{at}: {}", r.lower_bound);
            }
        }
    }

    /// Roundoff-sized terms, left behind by expanding a product, do not steer
    /// the scale: neither a small low-order one nor a small leading one.
    #[test]
    fn a_roundoff_coefficient_does_not_set_the_scale() {
        for extra in [([1, 0], 1e-17), ([1, 2], -1e-17), ([4, 2], 1e-17)] {
            let p = poly(&[
                ([4, 0], 1.0),
                ([0, 4], 1.0),
                ([2, 0], -1.0),
                ([0, 2], -1.0),
                extra,
            ]);
            let r = sos_minimize(&PolyProblem::new(p), None, backend);
            assert_eq!(r.status, QpStatus::Optimal, "{extra:?}");
            assert!(
                (r.lower_bound + 0.5).abs() < 1e-6,
                "{extra:?}: {}",
                r.lower_bound
            );
        }
    }

    /// `(1.08 − 0.21x² + 0.28y²)²` is zero on a hyperbola, along which only
    /// round-off changes. The scale followed it out to `2¹⁴` or `2⁴⁸`, where the
    /// polynomial itself is below the tolerance of the solve: the bound was
    /// `-984930` at order 2 and `506747` at order 3, both `is_exact`.
    #[test]
    fn a_level_valley_is_not_followed_outwards() {
        let square = |a: f64, b: f64, c: f64| {
            poly(&[
                ([0, 0], a * a),
                ([2, 0], 2.0 * a * b),
                ([0, 2], 2.0 * a * c),
                ([4, 0], b * b),
                ([2, 2], 2.0 * b * c),
                ([0, 4], c * c),
            ])
        };
        for p in [square(1.0815, -0.2055, 0.2785), square(1.0, 1.0, -1.0)] {
            let prob = PolyProblem::new(p);
            assert!(prob.equilibrated().1.scale.iter().all(|r| *r <= 16.0));
            for order in [2, 3] {
                let r = sos_minimize(&prob, Some(order), backend);
                assert_eq!(r.status, QpStatus::Optimal, "order {order}");
                assert!(
                    r.lower_bound.abs() < 1e-6,
                    "order {order}: {}",
                    r.lower_bound
                );
            }
        }
    }

    /// Minimizers far from the origin, where the terms of the polynomial are
    /// much larger than its values: the bounds were up to 12 too high, for a
    /// minimum of `0`, and those of the quadratic and the sum were `is_exact`.
    #[test]
    fn a_far_minimizer_does_not_cost_accuracy() {
        // (x − a)^k as coefficients of x⁰ …
        let far = |a: f64, k: usize| -> Vec<f64> {
            (0..k).fold(vec![1.0], |c, _| {
                let mut d = vec![0.0; c.len() + 1];
                for (i, v) in c.iter().enumerate() {
                    d[i] -= a * v;
                    d[i + 1] += v;
                }
                d
            })
        };
        // (x − a)^k + (y − b)²
        let sum = |a: f64, k: usize, b: f64| {
            let mut terms: Vec<([usize; 2], f64)> = (far(a, k).iter().enumerate())
                .map(|(i, c)| ([i, 0], *c))
                .collect();
            terms.extend(far(b, 2).iter().enumerate().map(|(i, c)| ([0, i], *c)));
            poly(&terms)
        };
        for (p, at) in [
            (sum(1000.0, 2, -3.0), [1000.0, -3.0]),
            (sum(50.0, 4, -30.0), [50.0, -30.0]),
        ] {
            let base = PolyProblem::new(p);
            for units in [[1.0, 1.0], [1e-3, 1e-3], [1e2, 1e-2]] {
                let prob = in_units(&base, &units);
                for (order, tol) in [(2, 1e-6), (2, 1e-8), (3, 1e-6), (3, 1e-8)] {
                    let case = format!("{at:?}, units {units:?}, order {order}, tol {tol}");
                    let opts = QpOptions { tol, ..sos_opts() };
                    let r = sos_minimize_opts(&prob, Some(order), &opts, backend);
                    assert_eq!(r.status, QpStatus::Optimal, "{case}");
                    assert!(r.lower_bound.abs() < 1e-4, "{case}: {}", r.lower_bound);
                    let b = sos_constrained_lower_bound_opts(&prob, Some(order), &opts, backend);
                    assert_eq!((b.lower_bound, b.status), (r.lower_bound, r.status));
                    for x in &r.minimizers {
                        for j in 0..2 {
                            let x = x[j] * units[j];
                            assert!((x - at[j]).abs() < 0.1, "{case}: {x} not {}", at[j]);
                        }
                    }
                }
            }
        }
        // The constraints move with the origin.
        let p = sum(1000.0, 2, -3.0);
        let half_plane = poly(&[([0, 0], 900.0), ([1, 0], -1.0), ([0, 1], -1.0)]);
        let line = poly(&[([0, 0], -1000.0), ([1, 0], 1.0), ([0, 1], -1.0)]);
        for (prob, min, at) in [
            (
                PolyProblem::new(p.clone()).ge(half_plane),
                97.0 * 97.0 / 2.0,
                [951.5, -51.5],
            ),
            (PolyProblem::new(p).eq(line), 4.5, [998.5, -1.5]),
        ] {
            let r = sos_minimize(&prob, None, backend);
            assert!(r.is_exact, "{r:?}");
            assert!((r.lower_bound - min).abs() < 1e-5, "{r:?}");
            for j in 0..2 {
                assert!((r.minimizers[0][j] - at[j]).abs() < 1e-2, "{r:?}");
            }
        }
    }

    /// `w(x) + steep·(y − q(x))²`, with coefficients from the constant up.
    fn valley(w: &[f64], steep: f64, q: &[f64]) -> PolyProblem {
        let mut terms: Vec<([usize; 2], f64)> =
            (w.iter().enumerate()).map(|(i, c)| ([i, 0], *c)).collect();
        terms.push(([0, 2], steep));
        for (i, a) in q.iter().enumerate() {
            terms.push(([i, 1], -2.0 * steep * a));
            terms.extend((q.iter().enumerate()).map(|(j, b)| ([i + j, 0], steep * a * b)));
        }
        PolyProblem::new(poly(&terms))
    }

    /// `c·((x − a)(x − b))² + e·x`, from the constant up.
    fn two_wells(c: f64, a: f64, b: f64, e: f64) -> [f64; 5] {
        let (s, m) = (a + b, a * b);
        let square = [m * m, -2.0 * m * s, s * s + 2.0 * m, -2.0 * s, 1.0];
        let mut w = square.map(|v| c * v);
        w[1] += e;
        w
    }

    /// The minimizer is far along a steep valley: every bound was up to `25` too
    /// high or missing, some as `Optimal`. The units of the first solve have to
    /// reach along the valley, and no solve to `tol` in those is accurate.
    #[test]
    fn a_steep_valley_has_the_right_bound() {
        for (a, steep, q) in [
            (5.0_f64, 100.0, &[0.0, 0.0, 1.0][..]),
            (5.0, 1000.0, &[0.0, 0.0, 1.0]),
            (-4.7, 2300.0, &[-1.4, 3.6, -2.4]),
            // This one takes two more solves. After one it is still inaccurate.
            (3.0, 3000.0, &[0.0, -1.0, 0.0, 2.0]),
        ] {
            let prob = valley(&[a * a, -2.0 * a, 1.0], steep, q);
            let at = [a, q.iter().rev().fold(0.0, |f, c| f * a + c)];
            for (order, tol) in [(2, 1e-6), (2, 1e-8), (3, 1e-6), (3, 1e-8)] {
                let case = format!("steep {steep}, order {order}, tol {tol}");
                let opts = QpOptions { tol, ..sos_opts() };
                let r = sos_minimize_opts(&prob, Some(order), &opts, backend);
                assert_eq!(r.status, QpStatus::Optimal, "{case}: {r:?}");
                assert!(r.lower_bound < 1e-6, "{case}: {r:?}");
                assert!(r.lower_bound > -1e-2, "{case}: {r:?}");
                for x in &r.minimizers {
                    assert!((x[0] - at[0]).abs() < 0.1, "{case}: {r:?}");
                    assert!((x[1] - at[1]).abs() < 1.0, "{case}: {r:?}");
                }
            }
        }
    }

    /// Two wells on the floor of a steep valley. The first solve ended at the
    /// higher one, or with no answer: the bounds were `-0.61` and `1.33`, as
    /// `Optimal`.
    #[test]
    fn the_lower_of_two_wells_is_found() {
        for (w, steep, q) in [
            (two_wells(0.7, 0.3, 3.6, -1.7), 175.0, [0.06, 0.31, -0.46]),
            (
                two_wells(1.3, 3.8, -2.9, -0.46),
                1600.0,
                [-0.04, 0.22, 0.62],
            ),
        ] {
            let min = (-60_000..60_000)
                .map(|i| i as f64 * 1e-4)
                .map(|x| w.iter().rev().fold(0.0, |f, c| f * x + c))
                .fold(f64::INFINITY, f64::min);
            let prob = valley(&w, steep, &q);
            for (order, tol) in [(2, 1e-6), (2, 1e-8), (3, 1e-6), (3, 1e-8)] {
                let case = format!("minimum {min}, order {order}, tol {tol}");
                let opts = QpOptions { tol, ..sos_opts() };
                let r = sos_minimize_opts(&prob, Some(order), &opts, backend);
                assert_eq!(r.status, QpStatus::Optimal, "{case}: {r:?}");
                assert!((r.lower_bound - min).abs() < 1e-4, "{case}: {r:?}");
            }
        }
    }

    /// The minimizer `(5, 25)` of a steep valley with a constraint through it. On
    /// `y = 5x` the valley has a second well, at the origin, whose value `25` was
    /// the bound. On `x + y = 30` the relaxation was called unbounded. Under
    /// `y ≥ x + 20` the other well is at `(-4, 16)`, and only a search that can
    /// follow the constraint finds the lower one.
    #[test]
    fn a_steep_valley_with_a_constraint_has_the_right_bound() {
        let free = |steep: f64| valley(&[25.0, -10.0, 1.0], steep, &[0.0, 0.0, 1.0]);
        let through = poly(&[([1, 0], 5.0), ([0, 1], -1.0)]);
        let across = poly(&[([1, 0], 1.0), ([0, 1], 1.0), ([0, 0], -30.0)]);
        let above = poly(&[([1, 0], -1.0), ([0, 1], 1.0), ([0, 0], -20.0)]);
        for (name, prob, order, tol) in [
            ("y = 5x", free(1000.0).eq(through.clone()), 2, 1e-6),
            ("y = 5x", free(1000.0).eq(through), 3, 1e-6),
            ("x + y = 30", free(1000.0).eq(across.clone()), 2, 1e-8),
            ("x + y = 30", free(100.0).eq(across), 3, 1e-6),
            ("y >= x + 20", free(100.0).ge(above.clone()), 2, 1e-8),
            ("y >= x + 20", free(1000.0).ge(above), 2, 1e-6),
        ] {
            let opts = QpOptions { tol, ..sos_opts() };
            let r = sos_minimize_opts(&prob, Some(order), &opts, backend);
            let case = format!("{name}, order {order}, tol {tol}: {r:?}");
            assert_eq!(r.status, QpStatus::Optimal, "{case}");
            assert!(r.lower_bound.abs() < 1e-3, "{case}");
        }
    }

    /// A bound that is as good as a solve to `tol` leaves it is not solved for
    /// again where the minimizers are known, which doubled the time of a dense
    /// quartic. Where they are not, as on this valley, it is. Nor is one far
    /// below every value, as the relaxation of the last polynomial is not exact:
    /// its second solve is the one with a trace penalty.
    #[test]
    fn a_solve_that_gives_the_minimizer_is_not_repeated() {
        let count = |prob: &PolyProblem, order: usize| {
            let mut solves = 0;
            let r = sos_minimize(prob, Some(order), || {
                solves += 1;
                backend()
            });
            assert_eq!(r.status, QpStatus::Optimal, "{r:?}");
            (solves, r.is_exact)
        };
        // Squares of a·x² + b·xy + c·y² + d·x + e·y − (a + b + c + d + e), and
        // (x − 1)² + (y − 1)².
        let mut terms = vec![([2, 0], 1.0), ([0, 2], 1.0), ([0, 0], 2.0)];
        terms.extend([([1, 0], -2.0), ([0, 1], -2.0)]);
        for c in [[-4.0, -3.0, 3.0, 0.0, -9.0], [2.0, 4.0, -4.0, -5.0, -1.0]] {
            let mut q: Vec<_> = [[2, 0], [1, 1], [0, 2], [1, 0], [0, 1]]
                .into_iter()
                .zip(c)
                .collect();
            q.push(([0, 0], -c.iter().sum::<f64>()));
            for (e, v) in &q {
                terms.extend((q.iter()).map(|(f, w)| ([e[0] + f[0], e[1] + f[1]], v * w)));
            }
        }
        assert_eq!(count(&PolyProblem::new(poly(&terms)), 2), (1, true));
        let valley = valley(&[1.0, -2.0, 1.0], 100.0, &[0.0, 0.0, 1.0]);
        assert_eq!(count(&valley, 2), (3, true));
        let motzkin = [([4, 2], 1.0), ([2, 4], 1.0), ([2, 2], -3.0), ([0, 0], 1.0)];
        let bounded = [&motzkin[..], &[([6, 0], 0.01), ([0, 6], 0.01)]].concat();
        assert_eq!(count(&PolyProblem::new(poly(&bounded)), 3), (2, false));
    }

    /// The first solve of [`the_lower_of_two_wells_is_found`] is done in ten
    /// iterations, and the ones about the lower well are not. Its bound is then
    /// known to be above that well, and nothing better is known.
    #[test]
    fn a_bound_above_an_attained_value_is_not_optimal() {
        let w = two_wells(0.7, 0.3, 3.6, -1.7);
        let prob = valley(&w, 175.0, &[0.06, 0.31, -0.46]);
        let opts = QpOptions {
            tol: 1e-6,
            max_iter: 10,
            ..sos_opts()
        };
        let r = sos_minimize_opts(&prob, Some(3), &opts, backend);
        assert_eq!(r.status, QpStatus::OptimalInaccurate, "{r:?}");
        assert!((r.lower_bound + 6.2091).abs() < 1e-3, "{r:?}");
        assert!(!r.is_exact, "{r:?}");
    }

    /// A square whose zeros `y = −x/3`, `z = 0` reach out to infinity, with the
    /// rest of `xz + 3y² + xy = 0`. Far out the value is what rounding leaves of
    /// large terms, and a search that took it as it came went down to `-1e7`.
    #[test]
    fn a_level_valley_is_not_searched_for_rounding() {
        let q = [([1, 0, 1], 1.0), ([0, 2, 0], 3.0), ([1, 1, 0], 1.0)];
        let square = q.map(|(e, v)| q.map(|(f, w)| ([0, 1, 2].map(|k| e[k] + f[k]), v * w)));
        let prob = PolyProblem::new(poly(&square.concat()));
        for tol in [1e-6, 1e-8] {
            let opts = QpOptions { tol, ..sos_opts() };
            let r = sos_minimize_opts(&prob, Some(2), &opts, backend);
            assert_eq!(r.status, QpStatus::Optimal, "{r:?}");
            assert!(r.lower_bound.abs() < 1e-5, "{r:?}");
        }
    }

    /// Each of five variables has a well at `±1`. In the lowest one the first is
    /// at `+1` and the others are at `−1`, or also the other way round. No fixed
    /// start has that pattern, since the signs repeat after four variables. The
    /// moments have to give it, and with two of them their mean is no help.
    #[test]
    fn the_search_starts_from_the_moments_too() {
        let unit = |j: usize, k: usize| std::array::from_fn(|i| if i == j { k } else { 0 });
        let wells = (0..5).flat_map(|j| [(unit(j, 4), 1.0), (unit(j, 2), -2.0)]);
        let wells: Vec<([usize; 5], f64)> = wells.collect();
        let tilt = (0..5).map(|j| (unit(j, 1), if j == 0 { -0.3 } else { 0.3 }));
        let pairs = (1..5).map(|j| (std::array::from_fn(|i| usize::from(i == 0 || i == j)), 0.3));
        for rest in [tilt.collect::<Vec<_>>(), pairs.collect()] {
            let prob = PolyProblem::new(poly(&[wells.clone(), rest].concat()));
            let solved = Relaxation::solve_in(prob.equilibrated(), 2, &sos_opts(), &mut backend);
            let mut lowest = Lowest {
                value: f64::INFINITY,
                at: Vec::new(),
            };
            solved.search(&prob, &mut lowest);
            let at = &lowest.at;
            assert!(at[1..].iter().all(|x| x * at[0] < -0.9), "{at:?}");
        }
    }

    /// [`PolyProblem::descend`] ends at points of the feasible set only, with
    /// what an active constraint is still off by priced in.
    #[test]
    fn a_descent_ends_in_the_feasible_set() {
        let bowl = || PolyProblem::new(poly(&[([2, 0], 1.0), ([0, 2], 1.0)]));
        let line = |c: f64| poly(&[([1, 0], 1.0), ([0, 1], 1.0), ([0, 0], c)]);
        let starts = || vec![vec![0.3, -0.7], vec![4.0, 4.0]];
        for (prob, min) in [
            (bowl(), 0.0),
            (bowl().ge(line(1.0)), 0.0),
            (bowl().ge(line(-1.0)), 0.5),
            (bowl().eq(line(-1.0)), 0.5),
        ] {
            let ends = prob.descend(starts());
            assert_eq!(ends.len(), 2);
            for (x, cost) in ends {
                let f = prob.objective.eval(&x);
                assert!((f - min).abs() < 1e-8, "{f} at {x:?}, not {min}");
                assert!(f + cost >= min - 1e-15, "{f} + {cost} at {x:?}, not {min}");
            }
        }
        // x + y ≥ 1 and x + y ≤ −1.
        let empty = poly(&[([1, 0], -1.0), ([0, 1], -1.0), ([0, 0], -1.0)]);
        let none = bowl().ge(line(-1.0)).ge(empty);
        assert!(none.descend(starts()).is_empty());
    }

    /// The fallback the scale comes from: with nothing to balance it is the
    /// caller's units, and a boxed variable keeps its box.
    #[test]
    fn unboxed_scales_are_ones_where_there_is_nothing_to_balance() {
        for p in [
            poly(&[([2, 0], 1e-9), ([0, 2], 1e-9)]),
            poly(&[([0, 0], 3.0)]),
            poly::<2>(&[]),
        ] {
            let prob = PolyProblem::new(p);
            let (_, r) = prob.equilibrated();
            assert_eq!(r.scale, [1.0, 1.0]);
        }
        let half = PolyProblem::new(poly(&[([2, 0], 1.0), ([0, 4], 1e12), ([0, 2], -1e6)]))
            .ge(poly(&[([1, 0], 1.0), ([0, 0], 3.0)]))
            .ge(poly(&[([1, 0], -1.0), ([0, 0], 5.0)]));
        let (_, r) = half.equilibrated();
        assert_eq!((r.shift[0], r.scale[0], r.boxed), (1.0, 4.0, false));
        assert!((1e-4..1e-2).contains(&r.scale[1]), "{}", r.scale[1]);
    }
}
