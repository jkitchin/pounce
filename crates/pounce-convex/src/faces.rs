//! Which face of its cone each block's slack is on, read without units.
//!
//! A cone block has no active rows, but it does have complementary pairs. In
//! the frame that `s` and `z` share, a second-order or PSD block is a list of
//! eigenvalue pairs, the smallest of `s` with the largest of `z` and so on, and
//! each behaves like an orthant row: one of the two is zero at the solution, or
//! both are and the block is weakly active. How many slack halves are zero *is*
//! the face:
//!
//! | zero | second-order | `Psd(n)` |
//! |---|---|---|
//! | none | interior | interior |
//! | some | boundary | rank `n − k` |
//! | all | apex | apex |
//!
//! The exponential and power cones have no eigenvalues. They get two pairs that
//! play the same part: how far `s` is inside the facet with the multiplier on
//! it, and the length of `s` with the depth of `z` inside the dual cone.
//!
//! So a pair is read by the rule that reads an orthant row ([`crate::held`]),
//! from the same step towards complementarity. The alternative, comparing `s`
//! with some length, has no right length to offer: at the apex of a cone with
//! `h = 0` both `s` and `Gx` are round-off, and nothing in the primal says so.
//! A length of one says it in one system of units. Written in others, points on
//! a boundary were pinned to the apex and refused, or served with a derivative
//! that is wrong.

use crate::cones::ConeSpec;
use crate::cones::psd::smat;
use crate::held::{
    Extent, NEGLIGIBLE_REL, Scales, StepRow, is_held, relative, relative_row_force, weak_by_share,
};
use crate::sensitivity::combine_rows;
use pounce_linalg::symmetric_eigen;

/// Slack relative to the terms it is the difference of, below which it counts
/// as zero when its multiplier is zero and no step can be taken. Also how far
/// inside the dual cone, relative to its size, a multiplier has to be for a
/// slack that is exactly zero to be at the apex.
const ZERO_REL: f64 = 1e-8;

/// Product of a pair's slack and multiplier, as a fraction of the objective,
/// above which the two do not complement. Loose, because it separates different
/// kinds of input and not two nearby numbers: a converged pair is at round-off.
const NOT_COMPLEMENTARY_REL: f64 = 1e-4;

/// One complementary pair of a cone block.
#[derive(Debug, Clone)]
struct Pair {
    /// The pair's direction, as a row in `x` coordinates.
    row: Vec<(usize, f64)>,
    slack: f64,
    dual: f64,
}

/// What a pair is doing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PairState {
    /// The slack half is zero: the block is held in this direction.
    Held,
    /// The multiplier half is zero.
    Free,
    /// Both are, so the derivative is two-valued.
    Weak,
    /// Neither is. This is not an optimum of this problem with these cones.
    NotComplementary,
}

/// The pairs of one cone block and what else its scaling contributes to the
/// step.
pub(crate) struct BlockPairs {
    pairs: Vec<Pair>,
    /// Directions between the pairs, `ds = −compliance · dz` with nothing to
    /// remove.
    ties: Vec<StepRow>,
    /// Eigenvectors of a PSD block's common frame, column `k` belonging to pair
    /// `k`. Empty for the other families.
    pub frame: Vec<f64>,
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|a| a * a).sum::<f64>().sqrt()
}

/// `v` divided by its norm, or zero.
fn unit(v: &[f64]) -> Vec<f64> {
    let n = norm(v);
    let f = if n > 0.0 { 1.0 / n } else { 0.0 };
    v.iter().map(|a| a * f).collect()
}

/// `Σslack / Σdual` of two pairs: the compliance of the direction that rotates
/// one into the other. `None` where no multiplier resists it.
fn tie(slack: f64, dual: f64) -> Option<f64> {
    (dual > 0.0).then(|| slack / dual)
}

impl BlockPairs {
    /// Read a block's pairs, or `None` when an eigensolve fails.
    pub(crate) fn read(
        spec: &ConeSpec,
        s: &[f64],
        z: &[f64],
        g_rows: &[Vec<(usize, f64)>],
    ) -> Option<BlockPairs> {
        match *spec {
            _ if s.is_empty() => Some(BlockPairs {
                pairs: Vec::new(),
                ties: Vec::new(),
                frame: Vec::new(),
            }),
            ConeSpec::Nonneg(_) => Some(BlockPairs {
                pairs: Vec::new(),
                ties: Vec::new(),
                frame: Vec::new(),
            }),
            ConeSpec::SecondOrder(_) => Some(second_order(s, z, g_rows)),
            ConeSpec::Psd(n) => psd(n, s, z, g_rows),
            ConeSpec::Exponential => {
                Some(facet_and_tip(exp_facet(s), exp_dual_depth(z), s, z, g_rows))
            }
            ConeSpec::Power(alpha) => Some(facet_and_tip(
                power_facet(alpha, s),
                power_dual_depth(alpha, z),
                s,
                z,
                g_rows,
            )),
        }
    }

    /// Each pair's slack and multiplier.
    pub(crate) fn values(&self) -> impl Iterator<Item = (f64, f64)> {
        self.pairs.iter().map(|p| (p.slack, p.dual))
    }

    /// Append this block's rows of the step to `rows`.
    pub(crate) fn step_rows(&self, rows: &mut Vec<StepRow>) {
        for p in self.pairs.iter().filter(|p| p.dual > 0.0) {
            rows.push(StepRow::Pair {
                row: p.row.clone(),
                slack: p.slack,
                dual: p.dual,
            });
        }
        rows.extend(self.ties.iter().cloned());
    }

    /// The state of every pair, from the shares of the rows this block appended
    /// (`None`: there is no step). Advances `shares` past them.
    pub(crate) fn states(
        &self,
        shares: &mut Option<std::slice::Iter<'_, f64>>,
        forces: &[f64],
        scales: &Scales<'_>,
        extent: Extent,
        active_tol: f64,
    ) -> Vec<PairState> {
        let states = self
            .pairs
            .iter()
            .map(|p| {
                let share = match shares {
                    Some(it) if p.dual > 0.0 => it.next().copied(),
                    Some(_) => Some(f64::NAN),
                    None => None,
                };
                pair_state(p, forces, scales, extent, active_tol, share)
            })
            .collect();
        if let Some(it) = shares {
            it.by_ref().take(self.ties.len()).for_each(drop);
        }
        states
    }
}

/// `share` is the pair's part of the step (see [`crate::held::Shares`]), and
/// `extent` the size of the terms the block's slacks are the difference of.
fn pair_state(
    p: &Pair,
    forces: &[f64],
    scales: &Scales<'_>,
    extent: Extent,
    active_tol: f64,
    share: Option<f64>,
) -> PairState {
    let sizes = scales.relative(p.slack.abs(), p.dual.max(0.0), extent);
    if sizes.is_some_and(|[slack, dual, _]| slack <= NEGLIGIBLE_REL && dual > NEGLIGIBLE_REL) {
        // Binding, whatever the step says. It cannot speak where the feasible
        // set has no interior: the multipliers have no one value there.
        return PairState::Held;
    }
    let complements = sizes.is_none_or(|[_, _, product]| product <= NOT_COMPLEMENTARY_REL);
    let or_wrong = |state| {
        if complements {
            state
        } else {
            PairState::NotComplementary
        }
    };
    match weak_by_share(share) {
        Some(true) => return or_wrong(PairState::Weak),
        // The step removes the multiplier and leaves the slack alone, so the
        // multiplier is small in the only sense that matters.
        Some(false) => return PairState::Free,
        None => {}
    }
    let slack = relative(p.slack.abs(), extent.size);
    let force = relative_row_force(&p.row, forces, p.dual.max(0.0));
    if is_held(force, slack, active_tol, share) {
        return or_wrong(PairState::Held);
    }
    // No multiplier, or one with no step to read it by.
    if slack <= ZERO_REL || !extent.from_data {
        PairState::Weak
    } else {
        or_wrong(PairState::Free)
    }
}

/// Whether `z` is inside the dual cone by an appreciable part of its size.
pub(crate) fn dual_is_interior(spec: &ConeSpec, z: &[f64]) -> bool {
    let depth = match *spec {
        ConeSpec::Nonneg(_) => return false,
        ConeSpec::SecondOrder(_) => z[0] - norm(&z[1..]),
        ConeSpec::Psd(n) => eigen(z, n).map_or(0.0, |(vals, _)| vals[0]),
        ConeSpec::Exponential => exp_dual_depth(z),
        ConeSpec::Power(alpha) => power_dual_depth(alpha, z),
    };
    depth > ZERO_REL * norm(z)
}

/// `λ = s₀ ∓ ‖s₁‖` along `(1, ∓u)/√2`, with `u` the direction of the tail that
/// `s` and `−z` share. Everything perpendicular to `u` is a tie.
fn second_order(s: &[f64], z: &[f64], g_rows: &[Vec<(usize, f64)>]) -> BlockPairs {
    let r = std::f64::consts::FRAC_1_SQRT_2;
    let (s_tail, z_tail) = (norm(&s[1..]), norm(&z[1..]));
    if s.len() == 1 {
        return BlockPairs {
            pairs: vec![Pair {
                row: g_rows[0].clone(),
                slack: s[0],
                dual: z[0],
            }],
            ties: Vec::new(),
            frame: Vec::new(),
        };
    }
    // Each in its own units, so that neither drowns the other.
    let (su, zu) = (unit(s), unit(z));
    let mut u = unit(
        &su[1..]
            .iter()
            .zip(&zu[1..])
            .map(|(a, b)| a - b)
            .collect::<Vec<_>>(),
    );
    if u.iter().all(|v| *v == 0.0) {
        u[0] = 1.0;
    }
    let along = |sign: f64| {
        let w: Vec<f64> = std::iter::once(r)
            .chain(u.iter().map(|v| sign * r * v))
            .collect();
        combine_rows(&w, g_rows)
    };
    let pairs = vec![
        Pair {
            row: along(-1.0),
            slack: r * (s[0] - s_tail),
            dual: r * (z[0] + z_tail),
        },
        Pair {
            row: along(1.0),
            slack: r * (s[0] + s_tail),
            dual: r * (z[0] - z_tail),
        },
    ];
    // The directions perpendicular to `u` are all alike, so they are every tail
    // row less the one along `u`. That keeps the block's own sparsity.
    let mut ties = Vec::new();
    if s.len() > 2
        && let Some(compliance) = tie(s[0].abs(), z[0])
    {
        let row = |row: Vec<(usize, f64)>, compliance: f64| StepRow::Tie { row, compliance };
        ties.extend(g_rows[1..].iter().map(|g| row(g.clone(), compliance)));
        ties.push(row(combine_rows(&u, &g_rows[1..]), -compliance));
    }
    BlockPairs {
        pairs,
        ties,
        frame: Vec::new(),
    }
}

/// Ascending eigenvalues of `smat(v)`, and its eigenvectors by column.
fn eigen(v: &[f64], n: usize) -> Option<(Vec<f64>, Vec<f64>)> {
    let mut m = vec![0.0; n * n];
    smat(v, n, &mut m);
    let (mut vals, mut vecs) = (vec![0.0; n], vec![0.0; n * n]);
    symmetric_eigen(&m, n, &mut vals, &mut vecs).then_some((vals, vecs))
}

/// The eigenvalues of `S`, ascending, with those of `Z`, descending, along the
/// eigenvectors of `S/‖S‖ − Z/‖Z‖`: the frame the two share when they commute,
/// which either alone determines only where it is not zero.
fn psd(n: usize, s: &[f64], z: &[f64], g_rows: &[Vec<(usize, f64)>]) -> Option<BlockPairs> {
    let (s_vals, _) = eigen(s, n)?;
    let (z_vals, _) = eigen(z, n)?;
    let joint: Vec<f64> = unit(s).iter().zip(unit(z)).map(|(a, b)| a - b).collect();
    let (_, frame) = eigen(&joint, n)?;
    let vector = |k: usize| &frame[k * n..(k + 1) * n];
    let mut w = vec![0.0; s.len()];
    let mut along = |i: usize, j: usize| {
        crate::sensitivity::svec_sym_outer(vector(i), vector(j), n, &mut w);
        combine_rows(&w, g_rows)
    };
    let dual = |k: usize| z_vals[n - 1 - k];
    let mut pairs = Vec::with_capacity(n);
    let mut ties = Vec::new();
    for i in 0..n {
        pairs.push(Pair {
            row: along(i, i),
            slack: s_vals[i],
            dual: dual(i),
        });
        for j in 0..i {
            let slack = s_vals[i].abs() + s_vals[j].abs();
            if let Some(c) = tie(slack, dual(i).max(0.0) + dual(j).max(0.0)) {
                ties.push(StepRow::Tie {
                    row: along(i, j),
                    // `svec_sym_outer` returns a vector of norm `1/√2` here.
                    compliance: 0.5 * c,
                });
            }
        }
    }
    Some(BlockPairs { pairs, ties, frame })
}

/// The smooth facet `φ(s) = 0` of a non-symmetric cone: `φ`, its gradient, and
/// `κ`, `v` with `∇²φ = −κ·v·vᵀ`.
pub(crate) struct Facet {
    pub phi: f64,
    pub grad: [f64; 3],
    pub kappa: f64,
    pub v: [f64; 3],
}

/// The multiplier on the facet: the length of `z` along `∇φ`.
pub(crate) fn facet_multiplier(facet: &Facet, z: &[f64]) -> f64 {
    let g2: f64 = facet.grad.iter().map(|g| g * g).sum();
    z.iter().zip(&facet.grad).map(|(a, b)| a * b).sum::<f64>() / g2
}

/// `φ(x, y, z) = y·log(z/y) − x`; `None` where it is not smooth.
pub(crate) fn exp_facet(s: &[f64]) -> Option<Facet> {
    let (x, y, z) = (s[0], s[1], s[2]);
    (y > 0.0 && z > 0.0).then(|| Facet {
        phi: y * (z / y).ln() - x,
        grad: [-1.0, (z / y).ln() - 1.0, y / z],
        kappa: 1.0 / y,
        v: [0.0, 1.0, -y / z],
    })
}

/// `φ(x, y, z) = yᵅ z¹⁻ᵅ − |x|`; `None` where it is not smooth.
pub(crate) fn power_facet(alpha: f64, s: &[f64]) -> Option<Facet> {
    let (x, y, z) = (s[0], s[1], s[2]);
    (y > 0.0 && z > 0.0).then(|| {
        let g = y.powf(alpha) * z.powf(1.0 - alpha);
        Facet {
            phi: g - x.abs(),
            grad: [-x.signum(), alpha * g / y, (1.0 - alpha) * g / z],
            kappa: alpha * (1.0 - alpha) * g,
            v: [0.0, 1.0 / y, -1.0 / z],
        }
    })
}

/// How far `(u, v, w)` is inside `K_exp* = {u < 0, w ≥ −u·e^{v/u − 1}}`, to
/// first order; zero on its boundary and outside.
fn exp_dual_depth(z: &[f64]) -> f64 {
    let (u, v, w) = (z[0], z[1], z[2]);
    if u >= 0.0 {
        return 0.0;
    }
    let e = (v / u - 1.0).exp();
    let slope = norm(&[e * (v / u - 1.0), e, 1.0]);
    depth(&[-u, (w + u * e) / slope])
}

/// How far `(u, v, w)` is inside
/// `K_α* = {|u| ≤ (v/α)ᵅ (w/(1−α))¹⁻ᵅ, v, w ≥ 0}`.
fn power_dual_depth(alpha: f64, z: &[f64]) -> f64 {
    let (u, v, w) = (z[0], z[1], z[2]);
    if v <= 0.0 || w <= 0.0 {
        return 0.0;
    }
    let g = (v / alpha).powf(alpha) * (w / (1.0 - alpha)).powf(1.0 - alpha);
    let slope = norm(&[1.0, alpha * g / v, (1.0 - alpha) * g / w]);
    depth(&[v, w, (g - u.abs()) / slope])
}

fn depth(distances: &[f64]) -> f64 {
    let least = distances.iter().fold(f64::INFINITY, |m, d| m.min(*d));
    if least.is_finite() && least > 0.0 {
        least
    } else {
        0.0
    }
}

/// The two pairs of a non-symmetric block: the facet first, then the tip.
///
/// The tip resists every direction alike, with the depth of `z` inside the dual
/// cone over the length of `s`. Its row is `s/‖s‖`, the direction it is reached
/// in, and the other two are ties.
fn facet_and_tip(
    facet: Option<Facet>,
    depth: f64,
    s: &[f64],
    z: &[f64],
    g_rows: &[Vec<(usize, f64)>],
) -> BlockPairs {
    let length = norm(s);
    let mut ties = Vec::new();
    let mut push = |row: Vec<(usize, f64)>, compliance: f64| {
        ties.push(StepRow::Tie { row, compliance });
    };
    let on_facet = match facet {
        Some(f) => {
            let nu = facet_multiplier(&f, z);
            if nu > 0.0 && f.kappa > 0.0 {
                push(combine_rows(&f.v, g_rows), 1.0 / (nu * f.kappa));
            }
            Pair {
                row: combine_rows(&f.grad, g_rows),
                slack: f.phi,
                dual: nu,
            }
        }
        // `s` is at `y = 0` or `z = 0`, or past it. Nothing to linearize.
        None => Pair {
            row: Vec::new(),
            slack: 0.0,
            dual: 0.0,
        },
    };
    let mut ray = unit(s);
    if length == 0.0 {
        ray[0] = 1.0;
    }
    if let Some(compliance) = tie(length, depth) {
        for g in g_rows {
            push(g.clone(), compliance);
        }
        push(combine_rows(&ray, g_rows), -compliance);
    }
    BlockPairs {
        pairs: vec![
            on_facet,
            Pair {
                row: combine_rows(&ray, g_rows),
                slack: length,
                dual: depth,
            },
        ],
        ties,
        frame: Vec::new(),
    }
}
