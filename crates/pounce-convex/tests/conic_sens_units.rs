//! Which face of its cone a block is on, and the derivative there, in several
//! systems of units.
//!
//! The rule under test (`src/faces.rs`) reads a cone block one complementary
//! pair at a time, as `src/held.rs` reads an orthant row. Every family has a
//! fixture for every face it can be on, because the rule branches on both. Each
//! is solved once and then restated in other units of the variables, the cone's
//! rows and the objective, so the only thing that differs between the arms is
//! the units the rule reads.
//!
//! `build` has a guard of its own, for a conic solution handed over without its
//! cones. The same solutions in the same units are its refusal side, and
//! ordinary QPs its acceptance side.
//!
//! What was here before took a slack as zero below `1e-8` of the largest slack
//! or of one, whichever was larger. Of the 11 systems it refused the right face
//! or returned the wrong one in 4 or 5 for every facet, and served a wrong
//! derivative without a word in up to 3.

use pounce_convex::cones::ConeSpec;
use pounce_convex::ipm::{solve_qp_ipm, solve_socp_ipm};
use pounce_convex::qp::{QpProblem, QpSolution, QpStatus, Triplet};
use pounce_convex::sensitivity::{ConeBlockKind, QpSensitivity};
use pounce_convex::{QpOptions, SensError};
use pounce_feral::FeralSolverInterface;
use pounce_linsol::SparseSymLinearSolverInterface;

use ConeBlockKind::{Apex, Boundary, Interior};

fn backend() -> Box<dyn SparseSymLinearSolverInterface> {
    Box::new(FeralSolverInterface::new())
}

fn tri(row: usize, col: usize, val: f64) -> Triplet {
    Triplet { row, col, val }
}

fn opts() -> QpOptions {
    QpOptions {
        tol: 1e-9,
        ..QpOptions::default()
    }
}

struct Fixture {
    name: &'static str,
    prob: QpProblem,
    cone: ConeSpec,
    face: ConeBlockKind,
}

/// The cone block is the first `dim` variables, a spare one is tied to it by an
/// equality, and the objective is `½‖x‖² + cᵀx`. `P` has unequal entries so that
/// no two variables respond alike.
fn fixture(name: &'static str, cone: ConeSpec, face: ConeBlockKind, c: &[f64]) -> Fixture {
    let dim = cone.dim();
    let mut c = c.to_vec();
    c.push(0.0);
    let prob = QpProblem {
        n: dim + 1,
        p_lower: (0..=dim)
            .map(|j| tri(j, j, 1.0 + 0.25 * j as f64))
            .collect(),
        c,
        a: vec![tri(0, 0, 1.0), tri(0, 1, 1.0), tri(0, dim, 1.0)],
        b: vec![1.0],
        g: (0..dim).map(|j| tri(j, j, -1.0)).collect(),
        h: vec![0.0; dim],
        lb: vec![],
        ub: vec![],
    };
    Fixture {
        name,
        prob,
        cone,
        face,
    }
}

fn fixtures() -> Vec<Fixture> {
    use ConeSpec::{Exponential, Power, Psd, SecondOrder};
    vec![
        fixture("soc facet", SecondOrder(3), Boundary, &[0.5, -2.0, -1.0]),
        fixture("soc apex", SecondOrder(3), Apex, &[6.0, 1.0, 2.0]),
        fixture("soc interior", SecondOrder(3), Interior, &[-5.0, -0.5, 0.3]),
        fixture("psd2 facet", Psd(2), Boundary, &[-5.0, 0.0, 1.0]),
        fixture("psd2 apex", Psd(2), Apex, &[5.0, 0.5, 4.0]),
        fixture("psd2 interior", Psd(2), Interior, &[-3.0, 0.5, -2.0]),
        fixture(
            "psd3 rank 1",
            Psd(3),
            Boundary,
            &[-5.0, 0.3, 0.2, 1.0, 0.1, 2.0],
        ),
        fixture(
            "psd3 rank 2",
            Psd(3),
            Boundary,
            &[-5.0, 0.3, 0.2, -4.0, 0.1, 2.0],
        ),
        fixture("exp facet", Exponential, Boundary, &[-2.0, -1.0, -1.0]),
        fixture("exp apex", Exponential, Apex, &[-1.0, 3.0, 2.0]),
        fixture("exp interior", Exponential, Interior, &[2.0, -1.0, -3.0]),
        fixture("pow facet", Power(0.6), Boundary, &[-4.0, -1.0, -1.0]),
        fixture("pow apex", Power(0.6), Apex, &[0.5, 3.0, 2.0]),
        fixture("pow interior", Power(0.6), Interior, &[-0.5, -2.0, -2.0]),
    ]
}

/// Factors for each `x`, for the cone's rows (one: a cone is not invariant to
/// more), and for the objective.
struct Units {
    x: Vec<f64>,
    g: f64,
    f: f64,
}

fn unit_systems(n: usize) -> Vec<Units> {
    let cycle = |vals: &[f64]| (0..n).map(|i| vals[i % vals.len()]).collect::<Vec<_>>();
    [
        (vec![1.0; n], 1.0, 1.0),
        (vec![1.0; n], 1.0, 1e9),
        (vec![1.0; n], 1.0, 1e-9),
        (vec![1.0; n], 1e9, 1.0),
        (vec![1.0; n], 1e-9, 1.0),
        (vec![1e-9; n], 1.0, 1.0),
        (vec![1e9; n], 1.0, 1.0),
        (vec![1e-9; n], 1e-9, 1e-9),
        (vec![1e9; n], 1e9, 1e9),
        (cycle(&[1e-5, 1e4, 1.0]), 1e-3, 1e-4),
        (cycle(&[1e4, 1e-5, 1.0]), 1e5, 1e6),
    ]
    .into_iter()
    .map(|(x, g, f)| Units { x, g, f })
    .collect()
}

fn restate(p: &QpProblem, s: &QpSolution, u: &Units) -> (QpProblem, QpSolution) {
    let mut q = p.clone();
    for t in &mut q.p_lower {
        t.val *= u.f / u.x[t.row] / u.x[t.col];
    }
    for (c, x) in q.c.iter_mut().zip(&u.x) {
        *c *= u.f / x;
    }
    for t in &mut q.a {
        t.val /= u.x[t.col];
    }
    for t in &mut q.g {
        t.val *= u.g / u.x[t.col];
    }
    for h in &mut q.h {
        *h *= u.g;
    }
    let mut t = s.clone();
    for (j, x) in u.x.iter().enumerate() {
        t.x[j] *= x;
    }
    for z in &mut t.z {
        *z *= u.f / u.g;
    }
    for y in &mut t.y {
        *y *= u.f;
    }
    t.obj *= u.f;
    (q, t)
}

fn solved(p: &QpProblem, cone: &ConeSpec) -> QpSolution {
    solve_socp_ipm(p, std::slice::from_ref(cone), &opts(), backend)
}

fn build(p: &QpProblem, cone: &ConeSpec, s: &QpSolution) -> Result<QpSensitivity, SensError> {
    QpSensitivity::build_conic(p, std::slice::from_ref(cone), s, &opts(), 1e-7, backend)
}

/// `dx/db` by central difference of re-solves, the one number here that the
/// sensitivity did not produce.
fn resolved(f: &Fixture) -> Vec<f64> {
    let d = 1e-2;
    let at = |b: f64| {
        let mut q = f.prob.clone();
        q.b[0] = b;
        solved(&q, &f.cone).x
    };
    let (hi, lo) = (at(1.0 + d), at(1.0 - d));
    hi.iter()
        .zip(&lo)
        .map(|(a, b)| (a - b) / (2.0 * d))
        .collect()
}

fn inf_norm(v: impl IntoIterator<Item = f64>) -> f64 {
    v.into_iter().fold(0.0, |m, a| m.max(a.abs()))
}

/// Largest difference between `v`, stated in the units `x`, and `want`.
fn error(v: &[f64], x: &[f64], want: &[f64]) -> f64 {
    inf_norm(v.iter().zip(x).zip(want).map(|((v, x), w)| v / x - w))
}

/// Every family, on every face it has, in every system of units: the same face
/// and the same derivative, which a re-solve confirms.
#[test]
fn every_face_is_read_in_any_units() {
    for f in fixtures() {
        let sol = solved(&f.prob, &f.cone);
        let want = resolved(&f);
        let mut base = Vec::new();
        for (k, u) in unit_systems(f.prob.n).iter().enumerate() {
            let at = format!("{} in system {k}", f.name);
            let (q, s) = restate(&f.prob, &sol, u);
            let mut sens = build(&q, &f.cone, &s).unwrap_or_else(|e| panic!("{at}: {e:?}"));
            assert_eq!(sens.cone_block_kinds(), [(0, f.face)], "{at}");
            assert!(!sens.ill_conditioned(), "{at}");
            let dx = sens.parametric_step(&[0], &[1.0]);
            if k == 0 {
                base = dx.clone();
            }
            let (moved, wrong) = (error(&dx, &u.x, &base), error(&dx, &u.x, &want));
            assert!(moved < 1e-6, "{at}: moved by {moved:e}");
            assert!(wrong < 5e-4, "{at}: {wrong:e} from the re-solve");
        }
    }
}

/// The same with the problem solved in those units and not just restated, so
/// that the slack and the multiplier carry the error a solve leaves there.
///
/// The conic solver holds its residuals to an absolute tolerance, so in some of
/// these systems it does not resolve the point. Those arms say nothing about
/// the rule and are left out; the count keeps them from being all.
#[test]
fn every_face_is_read_from_a_solve_in_those_units() {
    for f in fixtures() {
        let sol = solved(&f.prob, &f.cone);
        let want = resolved(&f);
        let mut compared = 0;
        for (k, u) in unit_systems(f.prob.n).iter().enumerate() {
            let at = format!("{} in system {k}", f.name);
            let (q, _) = restate(&f.prob, &sol, u);
            let s = solved(&q, &f.cone);
            let dual_units = vec![u.f / u.g; s.z.len()];
            if s.status != QpStatus::Optimal
                || error(&s.x, &u.x, &sol.x) > 1e-4
                || error(&s.z, &dual_units, &sol.z) > 1e-3
            {
                continue;
            }
            let mut sens = build(&q, &f.cone, &s).unwrap_or_else(|e| panic!("{at}: {e:?}"));
            assert_eq!(sens.cone_block_kinds(), [(0, f.face)], "{at}");
            let dx = sens.parametric_step(&[0], &[1.0]);
            let wrong = error(&dx, &u.x, &want);
            assert!(wrong < 1e-3, "{at}: {wrong:e} from the re-solve");
            compared += 1;
        }
        assert!(
            compared >= 5,
            "{}: only {compared} solves to compare",
            f.name
        );
    }
}

/// `x` as the unconstrained minimizer of a [`fixture`], so that the cone block
/// touches the solution without pushing on it.
fn untouched(name: &'static str, cone: ConeSpec, x: &[f64]) -> Fixture {
    let mut f = fixture(name, cone, Boundary, &vec![0.0; x.len()]);
    let spare = f.prob.b[0] - x[0] - x[1];
    for (j, v) in x.iter().chain([&spare]).enumerate() {
        f.prob.c[j] = -f.prob.p_lower[j].val * v;
    }
    f
}

/// Where the slack and the multiplier vanish together there is no single
/// derivative, and no system of units may produce one.
#[test]
fn a_weakly_active_block_is_refused_in_any_units() {
    use ConeSpec::{Exponential, Power, Psd, SecondOrder};
    let e = std::f64::consts::E;
    for (name, cone, facet) in [
        ("soc", SecondOrder(3), vec![1.0, 0.6, 0.8]),
        ("psd2", Psd(2), vec![1.0, 2.0_f64.sqrt(), 1.0]),
        ("psd3", Psd(3), vec![1.0, 0.0, 0.0, 2.0, 0.0, 0.0]),
        ("exp", Exponential, vec![1.0, 1.0, e]),
        ("pow", Power(0.6), vec![1.0, 1.0, 1.0]),
    ] {
        for x in [facet.clone(), vec![0.0; facet.len()]] {
            let f = untouched(name, cone, &x);
            let sol = solved(&f.prob, &f.cone);
            assert_eq!(sol.status, QpStatus::Optimal, "{name} at {x:?}");
            // The solver's point, and the exact one.
            let mut exact = sol.clone();
            let spare = 1.0 - x[0] - x[1];
            exact.x = x.iter().copied().chain([spare]).collect();
            exact.y = vec![0.0];
            exact.z = vec![0.0; x.len()];
            for (which, s) in [("solved", &sol), ("exact", &exact)] {
                for (k, u) in unit_systems(f.prob.n).iter().enumerate() {
                    let (q, s) = restate(&f.prob, s, u);
                    let at = format!("{name} at {x:?}, {which}, in system {k}");
                    match build(&q, &f.cone, &s) {
                        // A solve ends within round-off of the tip, and on which
                        // side of the power cone's flat faces is up to its sign.
                        Err(SensError::NonsmoothConePoint { block: 0, what }) => assert!(
                            what.contains("collapsed")
                                || what.contains("strict complementarity")
                                || (which == "solved"
                                    && x.iter().all(|v| *v == 0.0)
                                    && what.contains("no single normal")),
                            "{at}: {what}"
                        ),
                        Err(e) => panic!("{at}: {e:?}"),
                        Ok(sens) => panic!("{at}: served as {:?}", sens.cone_block_kinds()),
                    }
                }
            }
        }
    }
}

/// A conic solution handed to `build`, which knows of no cones. Its rows do not
/// complement one by one, and that must show in every system of units.
///
/// The power cone's interior point is the exception, and rightly: `s > 0` in
/// every row and no multiplier make it a solution of the orthant problem too.
#[test]
fn a_conic_solution_is_not_an_orthant_one_in_any_units() {
    for f in fixtures().iter().filter(|f| f.name != "pow interior") {
        let sol = solved(&f.prob, &f.cone);
        for (k, u) in unit_systems(f.prob.n).iter().enumerate() {
            let (q, s) = restate(&f.prob, &sol, u);
            match QpSensitivity::build(&q, &s, &opts(), 1e-7, backend) {
                Err(SensError::NotOrthantComplementary { .. }) => {}
                Err(e) => panic!("{} in system {k}: {e:?}", f.name),
                Ok(_) => panic!("{} in system {k} was accepted", f.name),
            }
        }
    }
}

/// The other side of that guard. The rows cover what makes a slack or a
/// multiplier hard to size up: one that holds with `h = 0`, one far from
/// binding, and one on a variable that is zero, has no cost and appears nowhere
/// else, so that the only force on it is the solver's round-off.
#[test]
fn an_orthant_solution_is_accepted_in_any_units() {
    let prob = QpProblem {
        n: 4,
        p_lower: vec![tri(0, 0, 1.0), tri(1, 1, 2.0), tri(3, 3, 1.0)],
        c: vec![1.0, -2.0, 0.0, 0.5],
        a: vec![tri(0, 1, 1.0), tri(0, 3, 1.0)],
        b: vec![1.0],
        g: vec![
            tri(0, 0, -1.0),
            tri(1, 1, 1.0),
            tri(2, 2, 1.0),
            tri(3, 2, -1.0),
        ],
        h: vec![0.0, 50.0, 1.0, 1.0],
        lb: vec![],
        ub: vec![],
    };
    let sol = solve_qp_ipm(&prob, &opts(), backend);
    assert_eq!(sol.status, QpStatus::Optimal);
    let mut base = Vec::new();
    for (k, u) in unit_systems(prob.n).iter().enumerate() {
        let (q, s) = restate(&prob, &sol, u);
        let mut sens = QpSensitivity::build(&q, &s, &opts(), 1e-7, backend)
            .unwrap_or_else(|e| panic!("system {k}: {e:?}"));
        let dx = sens.parametric_step(&[0], &[1.0]);
        if k == 0 {
            base = dx.clone();
        }
        let moved = error(&dx, &u.x, &base);
        assert!(moved < 1e-9, "system {k}: moved by {moved:e}");
    }
}

/// How far a row may be from an orthant one. `½(x₀ − 2)²` under `x₀ ≤ 1` ends at
/// `x₀ = 1` with a multiplier of one; the points handed over are next to that,
/// as a solve would leave them, or are no solution.
#[test]
fn the_guard_lets_a_solves_error_through_and_no_more() {
    let prob = QpProblem {
        n: 1,
        p_lower: vec![tri(0, 0, 1.0)],
        c: vec![-2.0],
        a: vec![],
        b: vec![],
        g: vec![tri(0, 0, 1.0)],
        h: vec![1.0],
        lb: vec![],
        ub: vec![],
    };
    let sol = solve_qp_ipm(&prob, &opts(), backend);
    for (k, u) in unit_systems(1).iter().enumerate() {
        for (x, z, refused) in [
            (1.0, 1.0, None),
            (1.0 + 1e-3, 1.0, None),
            (1.0 - 1e-3, 1.0, None),
            (0.5, -1e-3, None),
            (1.1, 1.0, Some("slack is negative")),
            (0.5, -0.2, Some("multiplier is negative")),
            (-1.0, 3.0, Some("both away from zero")),
        ] {
            let mut at = sol.clone();
            (at.x[0], at.z[0]) = (x, z);
            let (q, s) = restate(&prob, &at, u);
            match (
                QpSensitivity::build(&q, &s, &opts(), 1e-7, backend),
                refused,
            ) {
                (Ok(_), None) => {}
                (Err(SensError::NotOrthantComplementary { row: 0, what }), Some(want)) => {
                    assert!(what.contains(want), "x {x}, z {z}, system {k}: {what}")
                }
                (Err(e), _) => panic!("x {x}, z {z}, system {k}: {e:?}"),
                (Ok(_), Some(_)) => panic!("x {x}, z {z}, system {k} was accepted"),
            }
        }
    }
}

/// Pairs whose two halves are far apart, with a multiplier so small that the
/// step's error is as large: a slack of size one and `z ≈ 1e-11`, next to
/// multipliers of size one. `1 + dz/z` is then round-off, and read as it stands
/// it puts such a pair anywhere between held and free. LPs have them, because
/// nothing but the active constraints bounds `dz`.
///
/// The models are random because no one of them shows it: the share is wrong by
/// chance, in a few percent of them.
#[test]
fn a_free_pair_is_not_read_off_the_steps_round_off() {
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut random = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        2.0 * ((state >> 11) as f64 / (1u64 << 53) as f64) - 1.0
    };
    let cones = [ConeSpec::Nonneg(3), ConeSpec::SecondOrder(3)];
    let (n, m) = (5, 6);
    let (mut compared, mut free_rows, mut free_blocks) = (0, 0, 0);
    for case in 0..300 {
        let x0: Vec<f64> = (0..n).map(|_| random()).collect();
        let a: Vec<f64> = (0..n).map(|_| random()).collect();
        let g: Vec<Vec<f64>> = (0..m).map(|_| (0..n).map(|_| random()).collect()).collect();
        let dot = |r: &[f64], x: &[f64]| r.iter().zip(x).map(|(r, x)| r * x).sum::<f64>();
        // `x0` is strictly feasible.
        let inside = [0.5, 0.5, 0.5, 1.0, 0.3, 0.4];
        let prob = QpProblem {
            n,
            p_lower: vec![],
            c: (0..n).map(|_| 3.0 * random()).collect(),
            a: (0..n).map(|j| tri(0, j, a[j])).collect(),
            b: vec![dot(&a, &x0)],
            g: (0..m)
                .flat_map(|i| (0..n).map(move |j| (i, j)))
                .map(|(i, j)| tri(i, j, g[i][j]))
                .collect(),
            h: (0..m).map(|i| dot(&g[i], &x0) + inside[i]).collect(),
            lb: vec![-2.0; n],
            ub: vec![2.0; n],
        };
        let sol = solve_socp_ipm(&prob, &cones, &opts(), backend);
        let slack: Vec<f64> = (0..m).map(|i| prob.h[i] - dot(&g[i], &sol.x)).collect();
        let radius = |v: &[f64]| (v[1] * v[1] + v[2] * v[2]).sqrt();
        let (s, z) = (&slack[3..], &sol.z[3..]);
        let bounds = (0..n)
            .flat_map(|j| [(sol.x[j] + 2.0, sol.z_lb[j]), (2.0 - sol.x[j], sol.z_ub[j])])
            .collect::<Vec<_>>();
        let pairs = (0..3)
            .map(|i| (slack[i], sol.z[i]))
            .chain([(s[0] - radius(s), z[0] + radius(z))])
            .chain([(s[0] + radius(s), z[0] - radius(z))])
            .chain(bounds);
        // Leave out the few that are near a kink, or not solved.
        let apart = pairs.fold(f64::INFINITY, |m, (s, z)| m.min(s.max(z)));
        if sol.status != QpStatus::Optimal || apart < 1e-2 {
            continue;
        }
        compared += 1;
        free_rows += (0..3).filter(|&i| slack[i] > 1e-2).count();
        free_blocks += usize::from(s[0] - radius(s) > 1e-2);

        let sens = QpSensitivity::build_conic(&prob, &cones, &sol, &opts(), 1e-7, backend)
            .unwrap_or_else(|e| panic!("case {case}: {e:?}"));
        assert!(
            sens.weakly_active_ineq().is_empty() && sens.weakly_active_bound_vars().is_empty(),
            "case {case}: rows {:?} and bounds {:?} with slacks {slack:?} and multipliers {:?}",
            sens.weakly_active_ineq(),
            sens.weakly_active_bound_vars(),
            sol.z
        );
        let want = if s[0] - radius(s) > 1e-2 {
            Interior
        } else {
            Boundary
        };
        if s[0] > 1e-2 {
            assert_eq!(sens.cone_block_kinds(), [(1, want)], "case {case}");
        }
    }
    println!("{compared} compared, {free_rows} free rows, {free_blocks} free blocks");
    assert!(compared >= 200 && free_rows >= 200 && free_blocks >= 40);
}

/// Blocks with many pairs, some close together. The old rule refused the first
/// two in ordinary units.
#[test]
fn a_larger_block_is_read_too() {
    use ConeSpec::{Psd, SecondOrder};
    for (cone, stride) in [
        (Psd(12), 37),
        (Psd(16), 41),
        (Psd(8), 37),
        (SecondOrder(60), 37),
    ] {
        let c: Vec<f64> = (0..cone.dim())
            .map(|i| ((i * stride % 17) as f64 - 8.0) / 8.0)
            .collect();
        let f = fixture("larger", cone, Boundary, &c);
        let sol = solved(&f.prob, &f.cone);
        let mut sens = build(&f.prob, &f.cone, &sol).unwrap_or_else(|e| panic!("{cone:?}: {e:?}"));
        assert_eq!(sens.cone_block_kinds(), [(0, Boundary)], "{cone:?}");
        let dx = sens.parametric_step(&[0], &[1.0]);
        let off = error(&dx, &vec![1.0; f.prob.n], &resolved(&f));
        assert!(off < 1e-3, "{cone:?}: off by {off:e}");
    }
}
