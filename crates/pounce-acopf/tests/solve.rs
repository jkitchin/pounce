//! Both engines against the published optima, each other, and the check.
#![allow(clippy::unwrap_used)]

use pounce_acopf::{CaseError, Engine, Network, Options, Report, residuals, solve};

const CASE5: &str = include_str!("data/pglib_opf_case5_pjm.m");
const CASE118: &str = include_str!("data/pglib_opf_case118_ieee.m");

fn with(net: &Network, engine: Engine) -> Report {
    let mut options = Options::default();
    options.engines = vec![engine];
    solve(net, &options).unwrap()
}

fn read(text: &str) -> Network {
    Network::from_matpower("case", text).unwrap()
}

/// Same cost, voltages and prices from both, and the published cost.
fn engines_agree(net: &Network, published: Option<f64>) {
    let (a, b) = (with(net, Engine::Specialized), with(net, Engine::Pounce));
    assert!(a.solved && b.solved, "{:?}\n{:?}", a.attempts, b.attempts);
    assert!(
        (a.cost - b.cost).abs() < 1e-5 * b.cost.abs(),
        "{} {}",
        a.cost,
        b.cost
    );
    if let Some(p) = published {
        // PGLIB prints five digits.
        assert!((a.cost - p).abs() < 1e-4 * p, "{} vs {p}", a.cost);
    }
    let close = |x: &[f64], y: &[f64], tol: f64| {
        for (i, (x, y)) in x.iter().zip(y).enumerate() {
            assert!((x - y).abs() < tol, "entry {i}: {x} vs {y}");
        }
    };
    close(&a.point.vm, &b.point.vm, 1e-3);
    close(&a.point.va, &b.point.va, 1e-3);
    let steepest = b
        .point
        .lambda_p
        .iter()
        .fold(1.0, |m: f64, v| m.max(v.abs()));
    close(&a.point.lambda_p, &b.point.lambda_p, 1e-3 * steepest);
}

#[test]
fn case5_matches_the_published_optimum_with_both_engines() {
    engines_agree(&read(CASE5), Some(1.7552e4));
}

#[test]
fn case118_matches_the_published_optimum_with_both_engines() {
    engines_agree(&read(CASE118), Some(9.7214e4));
}

#[test]
fn islands_parallel_and_unlimited_branches() {
    // Two copies of the network. The second has no reference bus, one branch
    // without any limit, and one split into two parallel halves of which one
    // is written from the other end.
    let one = read(CASE5);
    let mut net = one.clone();
    let n = one.buses.len();
    net.buses.extend(one.buses.iter().cloned().map(|mut b| {
        b.id += 100;
        b.reference = false;
        b
    }));
    net.generators
        .extend(one.generators.iter().cloned().map(|mut g| {
            g.bus += n;
            g
        }));
    net.branches
        .extend(one.branches.iter().cloned().map(|mut b| {
            b.from += n;
            b.to += n;
            b
        }));
    let k = one.branches.len();
    net.branches[k].smax = f64::INFINITY;
    net.branches[k].dmin = f64::NEG_INFINITY;
    net.branches[k].dmax = f64::INFINITY;
    let mut half = net.branches[k + 1].clone();
    half.smax /= 2.0;
    half.flow.iter_mut().flatten().for_each(|v| *v /= 2.0);
    net.branches[k + 1] = half.clone();
    std::mem::swap(&mut half.from, &mut half.to);
    (half.dmin, half.dmax) = (-half.dmax, -half.dmin);
    let [pf, qf, pt, qt] = half.flow;
    half.flow = [pt, qt, pf, qf];
    net.branches.push(half);
    engines_agree(&net, None);
}

#[test]
fn an_impossible_network_is_reported_unsolved_by_every_run() {
    let mut net = read(CASE5);
    for b in &mut net.buses {
        b.pd *= 10.0;
    }
    let report = solve(&net, &Options::default()).unwrap();
    assert!(!report.solved && report.engine.is_none());
    assert!(report.cost.is_nan() && report.point.vm.is_empty());
    let engines: Vec<_> = report.attempts.iter().map(|a| a.engine).collect();
    use Engine::{Pounce, Specialized};
    assert_eq!(engines, [Specialized, Pounce]);
    // Without its restoration phase POUNCE would say `RestorationFailed`.
    let verdict = &report.attempts[1].outcome;
    assert!(verdict == "InfeasibleProblemDetected", "{verdict}");
}

#[test]
fn pounce_takes_over_when_the_specialized_engine_gives_up() {
    // Concave costs: outside what the specialized engine handles.
    let mut net = read(CASE5);
    for g in &mut net.generators {
        g.c2 = -100.0;
    }
    let report = solve(&net, &Options::default()).unwrap();
    assert!(report.solved, "{:?}", report.attempts);
    assert_eq!(report.engine, Some(Engine::Pounce));
    assert_eq!(report.attempts.len(), 2);
}

#[test]
fn the_check_sees_each_way_a_point_can_be_wrong() {
    let net = read(CASE5);
    let good = with(&net, Engine::Specialized).point;
    let r = residuals(&net, &good);
    assert!(r.within(1e-5, 1e-3), "{r:?}");
    let bent = |f: &dyn Fn(&mut pounce_acopf::Point)| {
        let mut p = good.clone();
        f(&mut p);
        residuals(&net, &p)
    };
    // Balance, voltage limit, stationarity, multiplier signs, NaN.
    assert!(bent(&|p| p.pg[0] += 0.01).primal > 5e-3);
    assert!(bent(&|p| p.vm[2] = 1.2).primal > 0.05);
    assert!(bent(&|p| p.lambda_p[1] += 100.0).dual > 1e-2);
    assert!(bent(&|p| p.mu_s[0][0] = -100.0).dual > 1e-2);
    assert!(bent(&|p| p.mu_angle[3] = 100.0).dual > 1e-2);
    for p in [
        bent(&|p| p.va[1] = f64::NAN),
        bent(&|p| p.lambda_q[4] = f64::NAN),
    ] {
        assert!(!p.within(1.0, 1.0), "{p:?}");
    }
}

#[test]
fn cases_outside_the_model_are_refused_not_approximated() {
    let refuse = |from: &str, to: &str| {
        assert!(CASE5.contains(from), "fixture changed: {from}");
        Network::from_matpower("bad", &CASE5.replacen(from, to, 1)).unwrap_err()
    };
    let unsupported = |e| matches!(e, CaseError::Unsupported(_));
    let malformed = |e| matches!(e, CaseError::Malformed(_));
    // A piecewise linear cost, and a cubic one.
    let cost = CASE5
        .lines()
        .find(|l| l.starts_with("\t2\t 0.0\t 0.0\t 3"))
        .unwrap();
    assert!(unsupported(refuse(cost, "\t1\t0\t0\t2\t0\t0\t10\t100;")));
    assert!(unsupported(refuse(cost, "\t2\t0\t0\t4\t1\t0\t14\t0;")));
    assert!(malformed(refuse(cost, "\t2\t0\t0\t9\t1\t0\t14\t0;")));
    assert!(unsupported(refuse(
        "mpc.bus =",
        "mpc.dcline = [\n1 2 1 10;\n];\nmpc.bus ="
    )));
    assert!(malformed(refuse("mpc.baseMVA", "mpc.other")));
    assert!(malformed(refuse("mpc.branch", "mpc.other")));
    assert!(malformed(refuse("300.0", "3oo")));
    // A cost with no terms, and equipment at a bus that does not exist.
    assert!(malformed(refuse(cost, "\t2\t0\t0\t0\t1\t0\t14\t0;")));
    let line = CASE5.lines().find(|l| l.contains("0.00281")).unwrap();
    assert!(malformed(refuse(line, &line.replacen("1", "77", 1))));
    assert!(malformed(refuse("\t2\t 1\t", "\t1\t 1\t")));
}

#[test]
fn hand_built_networks_are_validated() {
    let mut net = read(CASE5);
    net.branches[0].to = 99;
    assert!(solve(&net, &Options::default()).is_err());
}

fn from(net: &Network, start: &Report) -> Report {
    let mut options = Options::default();
    options.start = Some(start.point.clone());
    solve(net, &options).unwrap()
}

fn same_answer(a: &Report, b: &Report) {
    assert!(a.solved && b.solved, "{:?}\n{:?}", a.attempts, b.attempts);
    assert!((a.cost - b.cost).abs() < 1e-5 * b.cost, "{a:?}\n{b:?}");
}

#[test]
fn a_similar_network_is_solved_faster_from_the_solution() {
    let mut net = read(CASE118);
    let first = solve(&net, &Options::default()).unwrap();
    assert!(!first.attempts[0].warm);
    for (i, b) in net.buses.iter_mut().enumerate() {
        let factor = if i % 2 == 0 { 1.01 } else { 0.99 };
        b.pd *= factor;
        b.qd *= factor;
    }
    let (cold, warm) = (
        solve(&net, &Options::default()).unwrap(),
        from(&net, &first),
    );
    same_answer(&warm, &cold);
    assert_eq!(warm.attempts.len(), 1);
    assert!(warm.attempts[0].warm);
    let (w, c) = (warm.attempts[0].iterations, cold.attempts[0].iterations);
    assert!(2 * w <= c, "{w} warm, {c} cold");
}

#[test]
fn a_start_with_another_reference_bus_is_shifted() {
    let mut net = read(CASE118);
    let first = solve(&net, &Options::default()).unwrap();
    let old = net.buses.iter().position(|b| b.reference).unwrap();
    net.buses[old].reference = false;
    net.buses[0].reference = true;
    assert!(first.point.va[0].abs() > 0.01);
    let warm = from(&net, &first);
    same_answer(&warm, &first);
    assert!(warm.attempts[0].warm && warm.point.va[0].abs() < 1e-6);
}

#[test]
fn a_start_that_leads_nowhere_costs_an_attempt_not_the_answer() {
    let net = read(CASE118);
    let mut first = solve(&net, &Options::default()).unwrap();
    let cost = first.cost;
    for (i, v) in first.point.va.iter_mut().enumerate() {
        *v = 1.7 * i as f64;
    }
    first.point.lambda_p.iter_mut().for_each(|v| *v = -1e9);
    first.point.mu_s.iter_mut().for_each(|v| *v = [1e9; 2]);
    let r = from(&net, &first);
    let runs: Vec<_> = r.attempts.iter().map(|a| (a.engine, a.warm)).collect();
    let special = Engine::Specialized;
    assert_eq!(
        runs,
        [(special, true), (special, false)],
        "{:?}",
        r.attempts
    );
    assert!(r.solved && (r.cost - cost).abs() < 1e-5 * cost);
}

#[test]
fn a_start_that_does_not_fit_is_refused() {
    let net = read(CASE5);
    let good = solve(&net, &Options::default()).unwrap();
    let refused = |point| {
        let mut options = Options::default();
        options.start = Some(point);
        matches!(solve(&net, &options), Err(CaseError::Malformed(_)))
    };
    assert!(refused(Default::default()));
    assert!(refused(
        solve(&read(CASE118), &Options::default()).unwrap().point
    ));
    let mut nan = good.point.clone();
    nan.mu_angle[2] = f64::NAN;
    assert!(refused(nan));
}

#[test]
fn many_networks_at_once_from_any_kind_of_thread() {
    let net = read(CASE118);
    let cost = solve(&net, &Options::default()).unwrap().cost;
    let mut options = Options::default();
    options.threads = Some(1);
    std::thread::scope(|s| {
        for _ in 0..8 {
            s.spawn(|| assert_eq!(solve(&net, &options).unwrap().cost, cost));
        }
    });
    // Solves that share a pool wait for each other's tasks.
    for options in [Options::default(), options] {
        rayon::scope(|s| {
            for _ in 0..16 {
                let (net, options) = (&net, options.clone());
                s.spawn(move |_| assert_eq!(solve(net, &options).unwrap().cost, cost));
            }
        });
    }
}
