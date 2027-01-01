//! A walked step ends at the re-solve, or says that there is none.
//!
//! For a QP the walk is exact: between two breakpoints the solution is
//! affine in the parameter. What it has to get right is every breakpoint,
//! and the ones here are the kind the other fixtures do not have: a bound
//! reached where the bounds already held and the equality rows leave the
//! coordinate no room. One of those has to leave as the new one enters, and
//! where none can, the target is infeasible.
//!
//! The named models are small enough to check by hand. The sweep takes the
//! same walk over random models with small integer data, which put
//! breakpoints on top of each other and targets exactly on a bound, and
//! compares it with a solve of the perturbed model.

use pounce_convex::QpOptions;
use pounce_convex::ipm::solve_qp_ipm;
use pounce_convex::qp::{QpProblem, QpSolution, QpStatus, Triplet};
use pounce_convex::sensitivity::{QpSensitivity, SensError};
use pounce_feral::FeralSolverInterface;
use pounce_linsol::SparseSymLinearSolverInterface;
use pounce_sens_core::boundcheck::PathSegment;

const INF: f64 = f64::INFINITY;

fn backend() -> Box<dyn SparseSymLinearSolverInterface> {
    Box::new(FeralSolverInterface::new())
}

fn rows(m: &[&[f64]]) -> Vec<Triplet> {
    let mut out = Vec::new();
    for (row, r) in m.iter().enumerate() {
        for (col, &val) in r.iter().enumerate().filter(|(_, v)| **v != 0.0) {
            out.push(Triplet { row, col, val });
        }
    }
    out
}

/// `min 1/2 x'Dx + c'x` over `A x = b`, `G x <= h` and a box.
struct Model<'a> {
    d: &'a [f64],
    c: &'a [f64],
    a: &'a [&'a [f64]],
    b: &'a [f64],
    g: &'a [&'a [f64]],
    h: &'a [f64],
    lb: &'a [f64],
    ub: &'a [f64],
}

impl Model<'_> {
    fn at(&self, db: &[f64]) -> QpProblem {
        QpProblem {
            n: self.d.len(),
            p_lower: (self.d.iter().enumerate())
                .map(|(i, &val)| Triplet {
                    row: i,
                    col: i,
                    val,
                })
                .collect(),
            c: self.c.to_vec(),
            a: rows(self.a),
            b: self.b.iter().zip(db).map(|(b, d)| b + d).collect(),
            g: rows(self.g),
            h: self.h.to_vec(),
            lb: self.lb.to_vec(),
            ub: self.ub.to_vec(),
        }
    }

    fn solve(&self, db: &[f64]) -> QpSolution {
        let opts = QpOptions {
            tol: 1e-11,
            ..QpOptions::default()
        };
        solve_qp_ipm(&self.at(db), &opts, backend)
    }

    /// The walk from the solution at `b` to `b + db`.
    fn walk(&self, db: &[f64]) -> Result<(Vec<f64>, Vec<PathSegment>), SensError> {
        let (prob, sol) = (
            self.at(&vec![0.0; db.len()]),
            self.solve(&vec![0.0; db.len()]),
        );
        assert_eq!(sol.status, QpStatus::Optimal);
        let mut sens = QpSensitivity::build(&prob, &sol, &QpOptions::default(), 1e-7, backend)
            .expect("a sensitivity");
        let pins: Vec<usize> = (0..db.len()).collect();
        let (dx, segments) = sens.parametric_step_path(&pins, db, 64)?;
        Ok((
            sol.x.iter().zip(&dx).map(|(a, d)| a + d).collect(),
            segments,
        ))
    }
}

fn distance(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(0.0, |m, (a, b)| m.max((a - b).abs()))
}

#[test]
fn a_bound_enters_as_a_row_leaves() {
    // x0 + 2 x1 = -1/2 - 3t. The row x0 - x1 <= 1 is reached at t = 1/6 and
    // held; with the equality it leaves nothing free, and at t = 1/2 they
    // bring x1 to its bound. Both cannot be held past it, and the row's
    // multiplier is the one the bound takes to zero.
    let m = Model {
        d: &[2.0, 1.0],
        c: &[-2.0, -2.0],
        a: &[&[-1.0, -2.0]],
        b: &[0.5],
        g: &[&[1.0, -1.0]],
        h: &[1.0],
        lb: &[-INF, -1.0],
        ub: &[INF, INF],
    };
    let (x, segments) = m.walk(&[3.0]).expect("the target is feasible");
    assert!(distance(&x, &[-1.5, -1.0]) < 1e-7, "{x:?}");
    let events: Vec<(f64, bool)> = segments.iter().map(|s| (s.at, s.pinned)).collect();
    let want = [(1.0 / 6.0, true), (0.5, false), (0.5, true)];
    assert_eq!(events.len(), want.len(), "{segments:?}");
    for ((at, pinned), (want_at, want_pinned)) in events.into_iter().zip(want) {
        assert!(
            (at - want_at).abs() < 1e-7 && pinned == want_pinned,
            "{segments:?}"
        );
    }
}

#[test]
fn a_target_no_point_reaches_is_an_error() {
    // 2 x0 + x1 = 1/2 + 3t in the unit box has no point past t = 5/6, where
    // both variables are at their upper bound.
    let m = Model {
        d: &[2.0, 1.0],
        c: &[-1.0, -2.0],
        a: &[&[-2.0, -1.0]],
        b: &[-0.5],
        g: &[],
        h: &[],
        lb: &[-1.0; 2],
        ub: &[1.0; 2],
    };
    assert_eq!(m.solve(&[-3.0]).status, QpStatus::PrimalInfeasible);
    let err = match m.walk(&[-3.0]) {
        Ok((x, segments)) => panic!("returned {x:?}, {segments:?}"),
        Err(e) => format!("{e:?}"),
    };
    assert!(
        err.contains("no point satisfies every bound past fraction 0.8333"),
        "{err}"
    );
}

#[test]
fn a_target_on_the_last_corner_is_reached() {
    // x0 + x1 = 2t ends at the corner (1, 1): at t = 1 the second bound is
    // reached with nothing left to leave, and with nowhere left to go.
    let m = Model {
        d: &[1.0, 1.0],
        c: &[-1.0, 0.0],
        a: &[&[-1.0, -1.0]],
        b: &[0.0],
        g: &[],
        h: &[],
        lb: &[-1.0; 2],
        ub: &[1.0; 2],
    };
    let (x, _) = m.walk(&[-2.0]).expect("the target is feasible");
    assert!(distance(&x, &[1.0, 1.0]) < 1e-7, "{x:?}");
}

#[test]
fn a_limit_in_place_twice_leaves_twice() {
    // x0 + x1 = 1/2 - t with x0 <= 1 as a bound and as a row, both active.
    // x1 reaches its lower bound at t = 1/2. One copy of the limit gone
    // leaves x0 where it is, so both go.
    let m = Model {
        d: &[1.0, 2.0],
        c: &[-2.0, 2.0],
        a: &[&[1.0, 1.0]],
        b: &[0.5],
        g: &[&[1.0, 0.0]],
        h: &[1.0],
        lb: &[-INF, -1.0],
        ub: &[1.0, INF],
    };
    let (x, segments) = m.walk(&[-1.0]).expect("the target is feasible");
    assert!(distance(&x, &[0.5, -1.0]) < 1e-7, "{x:?}");
    let pinned: Vec<bool> = segments.iter().map(|s| s.pinned).collect();
    assert_eq!(pinned, [false, false, true], "{segments:?}");
}

#[test]
fn a_bound_with_no_part_in_a_corner_does_not_leave_for_it() {
    // x0 + x1 = -1/2 + 2t ends at the corner (1/2, 1, 1): x1 <= 1 and the
    // row are held and x2 reaches its bound at t = 1. The row decides x2;
    // x1 does not, and the rate of its multiplier is rounding error.
    let m = Model {
        d: &[1.0, 2.0, 1.0],
        c: &[1.0, -2.0, 0.0],
        a: &[&[-1.0, -1.0, 0.0]],
        b: &[0.5],
        g: &[&[2.0, 2.0, -2.0]],
        h: &[1.0],
        lb: &[-INF, -1.0, -1.0],
        ub: &[1.0; 3],
    };
    let (x, _) = m.walk(&[-2.0]).expect("the target is feasible");
    assert!(distance(&x, &[0.5, 1.0, 1.0]) < 1e-7, "{x:?}");
}

#[test]
fn a_fixed_variable_neither_leaves_its_bounds_nor_arrives_at_one() {
    // x0 = 1/2 or x2 = 1/2. The multiplier of either of its bounds can run
    // through zero on the way, and nothing happens where it does.
    let first = Model {
        d: &[1.0, 2.0, 2.0, 2.0],
        c: &[-1.0, 0.0, 1.0, 2.0],
        a: &[&[1.0, 0.0, -2.0, 1.0]],
        b: &[1.0],
        g: &[],
        h: &[],
        lb: &[0.5, -1.0, -1.0, -1.0],
        ub: &[0.5, 1.0, 1.0, 1.0],
    };
    let last = Model {
        d: &[2.0, 1.0, 2.0],
        c: &[-1.0, 0.0, -2.0],
        a: &[&[-2.0, -1.0, 1.0]],
        b: &[1.0],
        g: &[],
        h: &[],
        lb: &[-1.0, -1.0, 0.5],
        ub: &[1.0, 1.0, 0.5],
    };
    for (m, db, want) in [
        (&first, 2.0, vec![0.5, 0.0, -1.0, 0.5]),
        (&last, 1.0, vec![-1.0 / 3.0, -5.0 / 6.0, 0.5]),
    ] {
        let (x, segments) = m.walk(&[db]).expect("the target is feasible");
        assert!(distance(&x, &want) < 1e-7, "{x:?}, {segments:?}");
        let fixed = m.lb.iter().position(|&v| v == 0.5).unwrap();
        assert!(segments.iter().all(|s| s.var_row != fixed), "{segments:?}");
    }
}

/// Rank of `m`, by elimination.
fn rank(mut m: Vec<Vec<f64>>) -> usize {
    let cols = m.first().map_or(0, Vec::len);
    let mut r = 0;
    for c in 0..cols {
        let Some(p) = (r..m.len()).max_by(|&i, &j| m[i][c].abs().total_cmp(&m[j][c].abs())) else {
            break;
        };
        if m[p][c].abs() < 1e-9 {
            continue;
        }
        m.swap(r, p);
        for i in r + 1..m.len() {
            let f = m[i][c] / m[r][c];
            for k in c..cols {
                m[i][k] -= f * m[r][k];
            }
        }
        r += 1;
    }
    r
}

#[test]
fn random_targets_end_at_the_resolve_or_are_infeasible() {
    let mut state = 20270101_u64;
    let mut pick = |lo: i64, hi: i64| {
        // splitmix64
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (lo + (z % (hi - lo + 1) as u64) as i64) as f64
    };
    let (mut reached, mut infeasible, mut exchanged) = (0, 0, 0);
    let mut wrong = Vec::new();
    for k in 0..COUNT {
        let n = pick(2, 4) as usize;
        let me = pick(1, n.min(2) as i64) as usize;
        let mi = pick(0, 1) as usize;
        let mut vec = |len: usize, lo, hi| (0..len).map(|_| pick(lo, hi)).collect::<Vec<f64>>();
        let (d, c) = (vec(n, 1, 2), vec(n, -2, 2));
        let a: Vec<Vec<f64>> = (0..me).map(|_| vec(n, -2, 2)).collect();
        let g: Vec<Vec<f64>> = (0..mi).map(|_| vec(n, -2, 2)).collect();
        let b: Vec<f64> = vec(me, -2, 2).iter().map(|b| b / 2.0).collect();
        let side = |v: Vec<f64>, at| {
            v.iter()
                .map(|&s| if s < 3.0 { at } else { at * INF })
                .collect()
        };
        let (mut lb, mut ub): (Vec<f64>, Vec<f64>) =
            (side(vec(n, 0, 3), -1.0), side(vec(n, 0, 3), 1.0));
        // A variable both its bounds fix.
        if n > 2 && k % 4 == 0 {
            (lb[k / 4 % n], ub[k / 4 % n]) = (0.5, 0.5);
        }
        let db = vec(me, -3, 3);
        let (a, g): (Vec<&[f64]>, Vec<&[f64]>) = (
            a.iter().map(Vec::as_slice).collect(),
            g.iter().map(Vec::as_slice).collect(),
        );
        let m = Model {
            d: &d,
            c: &c,
            a: &a,
            b: &b,
            g: &g,
            h: &vec![1.0; mi],
            lb: &lb,
            ub: &ub,
        };
        let base = m.solve(&vec![0.0; me]);
        if base.status != QpStatus::Optimal {
            continue;
        }
        // The walk starts from one active set. A base point on a kink, or
        // with multipliers that are not unique, has several.
        let mut normals: Vec<Vec<f64>> = a.iter().map(|r| r.to_vec()).collect();
        let mut kink = false;
        let mut side = |slack: f64, z: f64, normal: Vec<f64>| {
            kink |= slack.abs().max(z) < 1e-3;
            if z > 1e-3 {
                normals.push(normal);
            }
        };
        let unit = |j| (0..n).map(|i| f64::from(i == j)).collect::<Vec<_>>();
        for j in 0..n {
            if lb[j] == ub[j] {
                side(0.0, 1.0, unit(j));
                continue;
            }
            side(base.x[j] - lb[j], base.z_lb[j], unit(j));
            side(ub[j] - base.x[j], base.z_ub[j], unit(j));
        }
        for (i, r) in g.iter().enumerate() {
            let gx: f64 = r.iter().zip(&base.x).map(|(g, x)| g * x).sum();
            side(1.0 - gx, base.z[i], r.to_vec());
        }
        let held = normals.len();
        if kink || rank(normals) < held {
            continue;
        }

        let target = m.solve(&db);
        let got = m.walk(&db);
        match (&got, target.status) {
            (Ok((x, segments)), QpStatus::Optimal) if distance(x, &target.x) < 1e-5 => {
                reached += 1;
                let pairs = segments.windows(2);
                exchanged += usize::from(
                    pairs
                        .into_iter()
                        .any(|w| w[0].at == w[1].at && !w[0].pinned && w[1].pinned),
                );
            }
            (Err(e), QpStatus::PrimalInfeasible)
                if format!("{e:?}").contains("no point satisfies every bound") =>
            {
                infeasible += 1;
            }
            _ => wrong.push(format!(
                "model {k}: D {d:?} c {c:?} A {a:?} b {b:?} G {g:?} box {lb:?} {ub:?} db {db:?}: \
                 {got:?}, want {:?} {:?}",
                target.status, target.x
            )),
        }
    }
    assert!(
        wrong.is_empty(),
        "{} wrong:\n{}",
        wrong.len(),
        wrong[..wrong.len().min(8)].join("\n")
    );
    // Each outcome is one the sweep is here for.
    assert!(
        reached > 100 && infeasible > 20 && exchanged > 5,
        "{reached} {infeasible} {exchanged}"
    );
}

/// Models the sweep draws.
const COUNT: usize = 1000;
