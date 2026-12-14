//! gh#1355 - rounding residue left by one presolve substitution was read as
//! structure by a later pass, on small integer LPs that have an optimum.
//!
//! Each LP below is a pure LP with integer data and a finite optimum,
//! certified by hand in the issue. Presolve used to turn them into a wrong
//! `Optimal` (288 for 228), a "proved unbounded" verdict, and a "proved
//! infeasible" one. Without presolve every one solves correctly, so the
//! reduction is the defect, not the engines.
//!
//! The mechanism: implied-free substitution, doubleton aggregation and the
//! free-column-singleton substitution each compute `v - f*w` into a
//! coefficient, a cost or a right-hand side. Where that cancels in exact
//! arithmetic the computed value is a residue of a few ULPs, and the next
//! round took it for structure. On `wrong`, a redundant row came out as
//! `2.2e-16*x0 = 7.1e-15`, a "singleton" that fixed `x0 = 32`; on `unb`, a free
//! column was left with cost `8.9e-16`, a "ray". Each substitution now snaps a
//! result within `CANCEL_TOL` of the terms that produced it to zero.

use pounce_convex::presolve::{
    ImpliedBounds, PresolveOutcome, presolve, presolve_until_with, solve_with_presolve,
};
use pounce_convex::{
    ActiveSetOverrides, QpOptions, QpProblem, QpSolution, QpStatus, Triplet, solve_qp_active_set,
    solve_qp_ipm,
};
use pounce_feral::FeralSolverInterface;
use pounce_linsol::SparseSymLinearSolverInterface;

const INF: f64 = f64::INFINITY;

fn backend() -> Box<dyn SparseSymLinearSolverInterface> {
    Box::new(FeralSolverInterface::new())
}

/// `min c.x  s.t.  A x = b,  lb <= x <= ub`, with dense `A`.
fn lp(c: &[f64], a: &[&[f64]], b: &[f64], lb: &[f64], ub: &[f64]) -> QpProblem {
    let mut trip = Vec::new();
    for (i, row) in a.iter().enumerate() {
        for (j, &v) in row.iter().enumerate() {
            if v != 0.0 {
                trip.push(Triplet::new(i, j, v));
            }
        }
    }
    QpProblem {
        n: c.len(),
        p_lower: vec![],
        c: c.to_vec(),
        a: trip,
        b: b.to_vec(),
        g: vec![],
        h: vec![],
        lb: lb.to_vec(),
        ub: ub.to_vec(),
    }
}

/// The issue's three LPs and the active-set one from its last paragraph,
/// each with its optimal objective.
fn cases() -> Vec<(&'static str, QpProblem, f64)> {
    vec![
        (
            "wrong",
            lp(
                &[-36.0, 3.0, -4.0, 26.0],
                &[
                    &[0.0, -3.0, 2.0, 0.0],
                    &[3.0, 2.0, -1.0, -2.0],
                    &[9.0, 0.0, 1.0, -6.0],
                ],
                &[16.0, -30.0, -58.0],
                &[-INF, -4.0, -INF, 4.0],
                &[INF; 4],
            ),
            228.0,
        ),
        (
            "unb",
            lp(
                &[17.0, -1.0, 13.0],
                &[&[3.0, -11.0, 3.0], &[2.0, 8.0, 1.0]],
                &[15.0, 9.0],
                &[-INF; 3],
                &[INF; 3],
            ),
            81.0,
        ),
        (
            "inf",
            lp(
                &[36.0, 12.0, 45.0, -51.0],
                &[
                    &[12.0, 4.0, 6.0, -9.0],
                    &[0.0, 0.0, -7.0, 6.0],
                    &[12.0, 4.0, 20.0, -21.0],
                ],
                &[-78.0, 40.0, -158.0],
                &[-INF, -INF, -INF, -INF],
                &[-4.0, INF, -4.0, INF],
            ),
            -390.0,
        ),
        (
            "active-set",
            lp(
                &[8.0, 24.0, 4.0],
                &[&[2.0, 5.0, -6.0], &[0.0, 1.0, 7.0]],
                &[-42.0, 26.0],
                &[-4.0, -INF, -INF],
                &[INF; 3],
            ),
            -64.0,
        ),
    ]
}

/// Presolve must not claim a verdict on any of them.
#[test]
fn presolve_claims_no_verdict() {
    for (name, prob, _) in cases() {
        match presolve(&prob) {
            PresolveOutcome::Reduced(_) => {}
            PresolveOutcome::Unbounded => panic!("{name}: presolve claimed unbounded"),
            PresolveOutcome::Infeasible(t) => panic!("{name}: presolve claimed infeasible: {t}"),
        }
    }
}

/// Presolved interior-point solve, as `solve_qp(qp_presolve=True)` and the
/// CLI's default route run it.
fn ipm_presolved(prob: &QpProblem) -> QpSolution {
    solve_with_presolve(prob, |red| {
        solve_qp_ipm(red, &QpOptions::default(), backend)
    })
}

/// Presolved active-set solve, with the presolve the active-set route uses
/// (implied bounds kept, no implied-free substitution).
fn active_set_presolved(prob: &QpProblem) -> QpSolution {
    match presolve_until_with(prob, None, ImpliedBounds::Keep) {
        PresolveOutcome::Reduced(ps) => {
            let red = solve_qp_active_set(
                &ps.reduced,
                &QpOptions::default(),
                &ActiveSetOverrides::default(),
                &mut backend,
            );
            ps.postsolve(&red)
        }
        PresolveOutcome::Unbounded => panic!("active-set presolve claimed unbounded"),
        PresolveOutcome::Infeasible(t) => panic!("active-set presolve claimed infeasible: {t}"),
    }
}

/// `None` when `sol` is optimal at `fstar` and feasible in `prob`, otherwise
/// what is wrong with it.
fn defect(prob: &QpProblem, sol: &QpSolution, fstar: f64) -> Option<String> {
    if sol.status != QpStatus::Optimal {
        return Some(format!("status {:?}, obj={}", sol.status, sol.obj));
    }
    if (sol.obj - fstar).abs() > 1e-6 * (1.0 + fstar.abs()) {
        return Some(format!("obj={} expected {fstar}, x={:?}", sol.obj, sol.x));
    }
    let mut r = prob.b.clone();
    for t in &prob.a {
        r[t.row] -= t.val * sol.x[t.col];
    }
    let worst = r.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    (worst > 1e-6).then(|| format!("equality residual {worst:e}"))
}

/// And the presolved solve must reach the optimum on both routes, the
/// wrong-objective case above all: it used to exit `Optimal` at 288.
#[test]
fn presolved_solve_reaches_the_optimum() {
    for (name, prob, fstar) in cases() {
        if let Some(d) = defect(&prob, &ipm_presolved(&prob), fstar) {
            panic!("{name}, interior point: {d}");
        }
        if let Some(d) = defect(&prob, &active_set_presolved(&prob), fstar) {
            panic!("{name}, active set: {d}");
        }
    }
}

/// A cancellation that is *not* exact must survive: a cost of `1e-6` left on
/// a free column after substitution is a real ray, and presolve must still
/// prove the LP unbounded. `min (3+1e-6)*x0 + ... ` with `c` one part in 3e6
/// off a combination of the rows.
#[test]
fn a_real_residual_cost_is_still_a_ray() {
    let mut prob = cases().swap_remove(1).1;
    assert_eq!(prob.c, vec![17.0, -1.0, 13.0]);
    // `c` = 3*row 0 + 4*row 1 exactly; perturb it off the row space.
    prob.c[0] += 1e-6;
    let sol = ipm_presolved(&prob);
    assert_eq!(sol.status, QpStatus::DualInfeasible, "obj={}", sol.obj);
}

/// A tiny xorshift, so the sweep is the same on every machine.
struct Rng(u64);

impl Rng {
    fn int(&mut self, lo: i64, hi: i64) -> i64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        lo + (self.0 % ((hi - lo + 1) as u64)) as i64
    }
}

/// A random LP of the issue's class, with integer data and an optimum known
/// by construction: `x*` integer, `b = A x*`, every bound either away from
/// `x*` or active at it, and `c = A'y + z` with `z` signed to match the active
/// bounds, so `(x*, y, z)` satisfies the KKT conditions. Half the time a
/// redundant row (an integer combination of the first two) is appended,
/// which is the shape that cancels exactly.
fn random_lp(rng: &mut Rng) -> (QpProblem, f64) {
    let n = rng.int(2, 5) as usize;
    let m = rng.int(1, (n as i64 - 1).max(1)) as usize;
    let xs: Vec<f64> = (0..n).map(|_| rng.int(-5, 5) as f64).collect();
    let mut a: Vec<Vec<f64>> = (0..m)
        .map(|_| {
            (0..n)
                .map(|_| {
                    if rng.int(0, 3) == 0 {
                        0.0
                    } else {
                        rng.int(-12, 12) as f64
                    }
                })
                .collect()
        })
        .collect();
    if m >= 2 && rng.int(0, 1) == 0 {
        let (p, q) = (rng.int(-3, 3) as f64, rng.int(-3, 3) as f64);
        let row = (0..n).map(|j| p * a[0][j] + q * a[1][j]).collect();
        a.push(row);
    }
    let b: Vec<f64> = a
        .iter()
        .map(|r| r.iter().zip(&xs).map(|(u, v)| u * v).sum())
        .collect();
    let mut lb = vec![-INF; n];
    let mut ub = vec![INF; n];
    let mut z = vec![0.0; n];
    for j in 0..n {
        match rng.int(0, 4) {
            0 => {
                lb[j] = xs[j];
                z[j] = rng.int(0, 5) as f64;
            }
            1 => {
                ub[j] = xs[j];
                z[j] = -(rng.int(0, 5) as f64);
            }
            2 => lb[j] = xs[j] - rng.int(1, 4) as f64,
            3 => ub[j] = xs[j] + rng.int(1, 4) as f64,
            _ => {}
        }
    }
    let y: Vec<f64> = (0..a.len()).map(|_| rng.int(-6, 6) as f64).collect();
    let c: Vec<f64> = (0..n)
        .map(|j| a.iter().zip(&y).map(|(r, yi)| r[j] * yi).sum::<f64>() + z[j])
        .collect();
    let fstar = c.iter().zip(&xs).map(|(u, v)| u * v).sum();
    let rows: Vec<&[f64]> = a.iter().map(|r| r.as_slice()).collect();
    (lp(&c, &rows, &b, &lb, &ub), fstar)
}

/// The class, not the four instances. Measured on 20 000 LPs from this
/// generator before the fix: 129 false unbounded, 35 false infeasible, 4
/// wrong `Optimal` and 1 non-optimal on the interior-point route, and 1
/// failure on the active-set route; after it, none. The test runs the first
/// 5 000, which fail before the fix.
#[test]
fn random_integer_lps_with_known_optimum() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut checked = 0;
    let mut failures = Vec::new();
    for k in 0..5_000 {
        let (prob, fstar) = random_lp(&mut rng);
        for (route, sol) in [
            ("interior point", ipm_presolved(&prob)),
            ("active set", active_set_presolved(&prob)),
        ] {
            checked += 1;
            if let Some(d) = defect(&prob, &sol, fstar) {
                failures.push(format!("#{k} {route}: {d}"));
            }
        }
    }
    assert_eq!(checked, 10_000);
    assert!(
        failures.is_empty(),
        "{} failures, first: {:?}",
        failures.len(),
        &failures[..failures.len().min(5)]
    );
}
