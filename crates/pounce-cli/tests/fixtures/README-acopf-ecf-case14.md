# `acopf_ecf_case14.nl` (kkt_system=condensed)

AC optimal power flow on the 14-bus IEEE case in the equivalent-circuit
formulation, written by

    python3 benchmarks/grid_ecf/ecf_nl_export.py case14_ieee --out-dir <dir>

**Why it is here.** Its equality rows become linearly dependent at the
iterates near the solution, on a model that otherwise solves in 18
iterations. `kkt_system=condensed` factors a shifted matrix that hides such a
dependency; before that was handled the same run took between 125 and 1457
iterations. `crates/pounce-cli/tests/kkt_system_condensed.rs` pins it.

**Provenance.** The network data is `pglib_opf_case14_ieee.m` from PGLib-OPF
(https://github.com/power-grid-lib/pglib-opf), copyright (c) 1999 Richard D.
Christie, University of Washington Electrical Engineering, licensed CC BY 4.0
(http://creativecommons.org/licenses/by/4.0/) and modified here. The model
form and the `.nl` encoding are this repository's.
