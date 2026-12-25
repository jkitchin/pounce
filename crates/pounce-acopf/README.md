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

From Python, see [`pounce-acopf-py`](../pounce-acopf-py).

## How it works

1. **Specialized engine.** An interior point method for this one problem.
   Slacks, limits, generators and branch flows are eliminated by formula. What
   is left is a 4x4 block per bus, factored on the network's own graph.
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
| 2869_pegase | 0.33 | 4.4 | 13 |
| 10192_epigrids | 1.1 | 16.1 | 15 |
| 13659_pegase | 1.5 | 36.3 | 24 |
| 19402_goc | 3.6 | 40.4 | 11 |
| 30000_goc | 6.8 | not run | |
| 78484_epigrids | 17.3 | not run | |
| 6470_rte | gives up after 2.5 | 12.7 | |

The specialized engine solved 14 of the 15 networks tried; `6470_rte` needs the
fallback. Its settings were chosen on these networks. On 60 variants of five
smaller ones with random loads it solved 58, and POUNCE reports the other two
as infeasible.

## Limits

- Costs up to quadratic. Piecewise linear costs, in-service DC lines and
  zero-impedance branches are refused, not approximated.
- Flow limits are on apparent power, at both ends (rate A).
- Solutions are local, and no answer proves infeasibility.
- The specialized engine always starts flat; there is no warm start.

## Other problem families

`block_ldl::BlockLdl<B>` knows nothing about power: it factors any symmetric
matrix with a `B`x`B` block per node of a graph. A solver for another network
would reuse it, the check-then-fall-back order and POUNCE, and bring its own
model, elimination and starting point.

The two cases in `tests/data` are from
[PGLIB-OPF](https://github.com/power-grid-lib/pglib-opf), under CC BY 4.0.

Licensed under EPL-2.0.
