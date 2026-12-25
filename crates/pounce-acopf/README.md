# pounce-acopf

A specialized solver for AC optimal power flow, built on
[POUNCE](https://github.com/jkitchin/pounce). Experimental and not published.

```bash
cargo run --release -p pounce-acopf -- case.m
```

It reads MATPOWER version 2 cases. `--json FILE` writes voltages, dispatch and
prices. As a library:

```rust
use pounce_acopf::{Network, Options, solve};

let net = Network::from_matpower("case", &text)?;
let report = solve(&net, &Options::default())?;
println!("{} {:?}", report.cost, report.engine);
```

To begin from the solution of a similar network, set `options.start`; see
[Starting from a solution](#starting-from-a-solution). From Python, see [`pounce-acopf-py`](../pounce-acopf-py).

## How it works

1. **Specialized engine.** An interior point method for this one problem.
   Slacks, limits, generators and branch flows are eliminated by formula. What
   is left is a 4x4 block per bus, factored on the network's own graph. Each
   factorization serves two solves, a predictor and a corrector.
2. **Check.** Whatever the engine says, its point is measured against the
   original network: balances, limits, stationarity and complementarity.
3. **Fallback.** With no answer, or one that fails the check, POUNCE solves the
   same problem with exact derivatives. Its answer gets the same check.

`Report::attempts` lists every run, so a fallback is never silent.

## Results

PGLIB-OPF v23.07, typical operating conditions, 4 cores. Every cost matches the
published one to its five digits. Seconds are for the solve, without reading
the file.

| Network | Specialized | POUNCE | Ratio |
| --- | --- | --- | --- |
| 2869_pegase | 0.19 | 4.4 | 23 |
| 10192_epigrids | 0.73 | 16.1 | 22 |
| 13659_pegase | 1.1 | 36.3 | 33 |
| 19402_goc | 2.0 | 40.4 | 20 |
| 30000_goc | 3.5 | not run | |
| 78484_epigrids | 8.3 | not run | |
| 6470_rte | gives up | 12.7 | |

Best of three runs for the specialized engine, one run for POUNCE; the machine
varied by about 20%.

The specialized engine solved 14 of the 15 networks tried; `6470_rte` needs the
fallback. Its settings were chosen on these networks. Of 100 others, five
smaller networks with random loads that played no part in that, it solved 84.
POUNCE solves one of the rest, reports 14 infeasible, and had not finished the
last after several minutes.

## Starting from a solution

With `Options::start` the specialized engine begins from an earlier solution
instead of flat. The power balance shows how well the solution fits the new
network, and that sets how far it is first moved off its limits. If the run
does not converge in 40 iterations, the flat start follows, then POUNCE.

Speedup over the flat start on four networks of 10480 to 24464 buses, three
random changes of each kind, counting those the flat start solves. The networks
played no part in choosing the rules, except for the limit of 40:

| Change | Median | Range |
| --- | --- | --- |
| Each load, up to 1% | 3.9 | 2.3 to 15 |
| Each load, up to 5% | 1.7 | 1.2 to 3.2 |
| Each load, up to 10% | 1.3 | 0.5 to 1.5 |
| All loads, -10% | 1.2 | 1.1 to 1.5 |
| Each cost, up to 1% | 2.6 | 1.6 to 4.3 |
| Each cost, up to 10% | 1.0 | 0.5 to 1.4 |
| One generator out | 3.9 | 2.3 to 6.0 |
| One line out | 2.9 | 1.9 to 4.0 |

The gain is for small changes. When the start leads nowhere, it is a loss: up
to 40 iterations come on top, as in 5 of the 22 solves with 10% changes to each
load or cost.

## Many networks at once

One core per network does more per second than all cores on one network after
another. Python has `solve_many`; in Rust, call `solve` from several threads
with `Options::threads` set to 1. Seconds from Python on 4 cores, each load
changed by up to 1%, better of two runs:

| Networks | One by one | At once | At once, from one solution |
| --- | --- | --- | --- |
| 400 of 118_ieee | 1.09 | 0.30 | 0.17 |
| 24 of 2869_pegase | 4.85 | 1.65 | 1.15 |
| 12 of 10192_epigrids | 6.16 | 4.16 | 0.99 |
| 8 of 24464_goc | 11.35 | 6.83 | 2.43 |

Large networks gain less because one of them already uses all cores well. Each
network being solved needs its own memory.

## Limits

- Costs up to quadratic. Piecewise linear costs, in-service DC lines and
  zero-impedance branches are refused, not approximated.
- Flow limits are on apparent power, at both ends (rate A).
- Solutions are local, and no answer proves infeasibility.
- POUNCE, the fallback, does not use a start.

## Other problem families

`block_ldl::BlockLdl<B>` knows nothing about power: it factors any symmetric
matrix with a `B`x`B` block per node of a graph. A solver for another network
would reuse it, the check-then-fall-back order and POUNCE, and bring its own
model, elimination and starting point.

The two cases in `tests/data` are from
[PGLIB-OPF](https://github.com/power-grid-lib/pglib-opf), under CC BY 4.0.

Licensed under EPL-2.0.
