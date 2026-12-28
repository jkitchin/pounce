# `capacity_br_a.nl`

A best response in a capacity expansion game, from A. Chapman's
[CapacityEquilibriaBenchmarks.jl](https://github.com/archiechapman/CapacityEquilibriaBenchmarks.jl)
at `b1f157a6` (BSD-3-Clause, see the license file here), as
`capacity_equilibria/nl/br_A_root3_base_corner.nl` of the benchmark data. The
Pyomo transcription that wrote it is POUNCE's. The global optimum is -46.3333,
from an exact scan that does not use POUNCE.

It is here because some of its variables start at a zero that rounding left,
`2.2e-16`, beside others near 10. The driver took that for a size and gave up
the answer for one of 0.
