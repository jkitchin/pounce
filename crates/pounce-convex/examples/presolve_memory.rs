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
//! ```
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

fn main() {
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .filter_map(|a| a.parse().ok())
        .collect();
    let n = args.first().copied().unwrap_or(1_000_000);
    let chain = args.get(1).copied().unwrap_or(40);
    let prob = build(n, chain);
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
    match out {
        PresolveOutcome::Reduced(ps) => {
            let s = ps.stats();
            println!("checksum: {:016x}", checksum(&ps.reduced));
            println!(
                "reduced: {} -> {} vars, {} -> {} rows, {} layers, exit {}",
                s.orig_vars, s.reduced_vars, s.orig_rows, s.reduced_rows, s.rounds, s.exit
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
