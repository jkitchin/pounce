//! Peak memory of the convex presolve on a large synthetic LP (gh#1246).
//!
//! The large Mittelmann LPs (`dlr1`, `dlr2`, `thk_48`, `thk_63`, `Dual2_5000`)
//! ran out of memory inside presolve. This builds a stand-in whose bounds
//! propagate along long chains, so the fixpoint runs many layers, and whose
//! remaining rows are short random equalities and inequalities, so every round
//! walks a large row set. It reports the presolve's peak resident memory above
//! the baseline (the input problem already built), in multiples of the input's
//! triplet size.
//!
//! ```text
//! cargo run --release -p pounce-convex --example presolve_memory -- [cols] [chain]
//! cargo run --release -p pounce-convex --example presolve_memory -- model.mps
//! ```
//!
//! Given an `.mps` / `.qps` file instead, it presolves that LP or QP. Rows are
//! mapped the plain way (`l = u` an equality, each finite side of anything else
//! an inequality), which is close to, but not exactly, what the CLI's
//! extraction builds; it measures presolve, not the CLI.
//!
//! Linux only: peak memory is read from `/proc/self/status` (`VmHWM`), after
//! resetting it through `/proc/self/clear_refs`.

use pounce_convex::presolve::{PresolveOutcome, presolve_until};
use pounce_convex::qp::{QpProblem, Triplet};
use std::time::Instant;

fn status_kb(key: &str) -> usize {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    s.lines()
        .find(|l| l.starts_with(key))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(0)
}

/// A deterministic linear congruential generator: the model must be the same
/// on every run so two builds' numbers are comparable.
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn below(&mut self, k: usize) -> usize {
        (self.next() % k as u64) as usize
    }
    fn unit(&mut self) -> f64 {
        self.next() as f64 / (1u64 << 31) as f64
    }
}

fn build(n: usize, chain: usize) -> QpProblem {
    let mut rng = Lcg(0x1246);
    let (mut a, mut b, mut g, mut h) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    // Chains x_{i+1} ≤ x_i with x_0 ≤ 1: bound propagation moves one link per
    // round, so the fixpoint runs to its layer cap.
    for j in 0..n {
        if j % chain != 0 {
            let r = h.len();
            g.push(Triplet::new(r, j, 1.0));
            g.push(Triplet::new(r, j - 1, -1.0));
            h.push(0.0);
        }
    }
    // Random rows of four columns, satisfied by x = 0.5.
    let rows = n / 2;
    for i in 0..rows {
        let mut cols = [0usize; 4];
        for c in cols.iter_mut() {
            *c = rng.below(n);
        }
        let mut s = 0.0;
        let vals: Vec<f64> = (0..4)
            .map(|_| {
                let v = (1.0 + rng.unit()) * if rng.below(2) == 0 { 1.0 } else { -1.0 };
                s += 0.5 * v;
                v
            })
            .collect();
        if i % 3 == 0 {
            let r = b.len();
            for (c, v) in cols.iter().zip(&vals) {
                a.push(Triplet::new(r, *c, *v));
            }
            b.push(s);
        } else {
            let r = h.len();
            for (c, v) in cols.iter().zip(&vals) {
                g.push(Triplet::new(r, *c, *v));
            }
            h.push(s + 1.0);
        }
    }
    let ub = (0..n)
        .map(|j| if j % chain == 0 { 1.0 } else { f64::INFINITY })
        .collect();
    QpProblem {
        n,
        p_lower: vec![],
        c: (0..n).map(|_| rng.unit() - 0.5).collect(),
        a,
        b,
        g,
        h,
        lb: vec![0.0; n],
        ub,
    }
}

/// Every bit of the reduced problem, so two builds can be checked to hand the
/// solver the same model.
fn checksum(p: &QpProblem) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    let mut mix = |v: u64| {
        h ^= v;
        h = h.wrapping_mul(0x100000001b3);
    };
    mix(p.n as u64);
    for m in [&p.p_lower, &p.a, &p.g] {
        mix(m.len() as u64);
        for t in m.iter() {
            mix(t.row as u64);
            mix(t.col as u64);
            mix(t.val.to_bits());
        }
    }
    for v in [&p.c, &p.b, &p.h, &p.lb, &p.ub] {
        mix(v.len() as u64);
        for x in v.iter() {
            mix(x.to_bits());
        }
    }
    h
}

/// The parser writes an absent side as `±NLP_UPPER_BOUND_INF` (1e19), which the
/// convex problem would take as a finite bound (its own sentinel is 1e20).
const NLP_INF: f64 = pounce_common::types::NLP_UPPER_BOUND_INF;

/// An `.mps` / `.qps` file as a [`QpProblem`].
fn read(path: &str) -> QpProblem {
    let text = std::fs::read_to_string(path).expect("read the model file");
    let m = pounce_qp::qps::parse_qps(&text).expect("parse the model file");
    drop(text);
    let sign = if m.minimize { 1.0 } else { -1.0 };
    let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); m.m];
    for k in 0..m.a_val.len() {
        rows[m.a_irow[k] as usize - 1].push((m.a_jcol[k] as usize - 1, m.a_val[k]));
    }
    let (mut a, mut b, mut g, mut h) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (i, row) in rows.iter().enumerate() {
        let (l, u) = (m.bl[i], m.bu[i]);
        if l == u {
            let r = b.len();
            a.extend(row.iter().map(|&(c, v)| Triplet::new(r, c, v)));
            b.push(u);
            continue;
        }
        if u < NLP_INF {
            let r = h.len();
            g.extend(row.iter().map(|&(c, v)| Triplet::new(r, c, v)));
            h.push(u);
        }
        if l > -NLP_INF {
            let r = h.len();
            g.extend(row.iter().map(|&(c, v)| Triplet::new(r, c, -v)));
            h.push(-l);
        }
    }
    let p_lower = (0..m.h_val.len())
        .map(|k| {
            let (i, j) = (m.h_irow[k] as usize - 1, m.h_jcol[k] as usize - 1);
            Triplet::new(i.max(j), i.min(j), sign * m.h_val[k])
        })
        .collect();
    QpProblem {
        n: m.n,
        p_lower,
        c: m.g.iter().map(|v| sign * v).collect(),
        a,
        b,
        g,
        h,
        lb: m
            .xl
            .iter()
            .map(|&v| if v <= -NLP_INF { f64::NEG_INFINITY } else { v })
            .collect(),
        ub: m
            .xu
            .iter()
            .map(|&v| if v >= NLP_INF { f64::INFINITY } else { v })
            .collect(),
    }
}

/// `--solve`: solve the reduced problem with the convex IPM at its defaults,
/// postsolve, and print the KKT residuals of the postsolved point against the
/// original problem, beside those of a solve without presolve.
fn solve_and_check(prob: &QpProblem, ps: &pounce_convex::presolve::Presolve) {
    let o = pounce_convex::QpOptions::default();
    let backend = || -> Box<dyn pounce_linsol::SparseSymLinearSolverInterface> {
        Box::new(pounce_feral::FeralSolverInterface::new())
    };
    let show = |what: &str, against: &QpProblem, sol: &pounce_convex::QpSolution, secs: f64| {
        let r = sol.kkt_residuals_above_floor(against);
        println!(
            "{what}: {:?} in {} its, {secs:.1} s, obj {:.12e}; above floor: primal {:.2e} \
             bound {:.2e} dual {:.2e} compl {:.2e}",
            sol.status,
            sol.iters,
            sol.obj,
            r.primal_infeasibility,
            r.bound_violation,
            r.dual_infeasibility,
            r.complementarity
        );
    };
    let t = Instant::now();
    let red = pounce_convex::solve_qp_ipm(&ps.reduced, &o, backend);
    let sol = ps.postsolve(&red);
    show("postsolved", prob, &sol, t.elapsed().as_secs_f64());
    show("reduced   ", &ps.reduced, &red, 0.0);
    if ps.reduced.n == prob.n {
        // Same columns: where did postsolve move the point, and how does the
        // reduced point sit against the original box?
        let (mut moved, mut worst, mut above_ub, mut below_lb) = (0, 0.0f64, 0.0f64, 0.0f64);
        for j in 0..prob.n {
            let d = (sol.x[j] - red.x[j]).abs();
            if d > 0.0 {
                moved += 1;
                worst = worst.max(d);
            }
            above_ub = above_ub.max(red.x[j] - prob.ub_of(j));
            below_lb = below_lb.max(prob.lb_of(j) - red.x[j]);
        }
        println!(
            "postsolve moved {moved} of x (largest {worst:.2e}); reduced x vs original box: \
             above ub by {above_ub:.2e}, below lb by {below_lb:.2e}"
        );
    }
    let t = Instant::now();
    let plain = pounce_convex::solve_qp_ipm(prob, &o, backend);
    show("unreduced ", prob, &plain, t.elapsed().as_secs_f64());
}

fn main() {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let file = raw
        .iter()
        .find(|a| a.to_ascii_lowercase().ends_with("ps"))
        .cloned();
    let args: Vec<usize> = raw.iter().filter_map(|a| a.parse().ok()).collect();
    let n = args.first().copied().unwrap_or(1_000_000);
    let chain = args.get(1).copied().unwrap_or(40);
    let prob = match &file {
        Some(f) => read(f),
        None => build(n, chain),
    };
    let n = prob.n;
    let nnz = prob.a.len() + prob.g.len() + prob.p_lower.len();
    let input = nnz * std::mem::size_of::<Triplet>()
        + 8 * (prob.c.len() + prob.b.len() + prob.h.len() + prob.lb.len() + prob.ub.len());
    // Reset the high-water mark so it measures presolve alone.
    let _ = std::fs::write("/proc/self/clear_refs", "5");
    let base_kb = status_kb("VmRSS:");
    let t = Instant::now();
    let out = presolve_until(&prob, None);
    let secs = t.elapsed().as_secs_f64();
    let peak_kb = status_kb("VmHWM:");
    let extra = (peak_kb.saturating_sub(base_kb)) * 1024;
    println!(
        "n={n} m_eq={} m_ineq={} nnz={nnz} input={:.1} MB",
        prob.b.len(),
        prob.h.len(),
        input as f64 / 1e6
    );
    let solve = raw.iter().any(|a| a == "--solve");
    match out {
        PresolveOutcome::Reduced(ps) => {
            if solve {
                solve_and_check(&prob, &ps);
            }
            let s = ps.stats();
            println!("checksum: {:016x}", checksum(&ps.reduced));
            println!(
                "reduced: {} -> {} vars, {} -> {} rows, {} layers, exit {}, folded {} vars / {} rows",
                s.orig_vars,
                s.reduced_vars,
                s.orig_rows,
                s.reduced_rows,
                s.rounds,
                s.exit,
                s.folded_cols,
                s.folded_rows
            );
        }
        PresolveOutcome::Infeasible(t) => println!("infeasible: {t}"),
        PresolveOutcome::Unbounded => println!("unbounded"),
    }
    println!(
        "presolve: {secs:.2} s, peak above baseline {:.1} MB = {:.2}x input",
        extra as f64 / 1e6,
        extra as f64 / input as f64
    );
}
