# `overdetermined_*.nl`

Models with more equality rows than free variables. The iteration cannot start
on one as written, so POUNCE (like Ipopt) refused them all with
`Not_Enough_Degrees_Of_Freedom`; `overdetermined_fallback` now tries other ways.
`crates/pounce-cli/tests/overdetermined_fallback.rs` pins what each one gets.

| Fixture | Variables (free), equalities | Answered by |
|---|---|---|
| `linear` | 2, 3 | dropping redundant linear rows |
| `penalty` | 2, 4 | the l1 penalty |
| `widened` | 2, 3 | widening each equality to a narrow range |
| `ex9_2_8` | 4 (2), 5 | dropping redundant linear rows |
| `orth_d3m6_pl` | 42, 67 | the l1 penalty |
| `pooling_foulds3stp`, `pooling_foulds4stp` | 832, 1040 | the l1 penalty |
| `pooling_foulds5stp` | 704, 1032 | the l1 penalty |
| `lewispol` | 6, 9 | nothing: it is still refused |

`lewispol` does have a feasible point (objective 3), and no step reaches it from
its start. It is here so that a refusal stays what it was. Widening its rows a
little further than `overdetermined_fallback` does "solves" it at 2.755, which is
below the optimum and so uses up the tolerance rather than finding a solution.

**Provenance.** `linear` is written by hand; `penalty` and `widened` are random
quadratic rows through a planted point. The other six are from the GEKKO
benchmark suite: the distinct models POUNCE refused among 72 continuous ones that
GEKKO's CPOPT solves and plain Ipopt fails on. The whole suite has 16 refused
models, and the option solves 14 of them.

    https://github.com/BYU-PRISM/GEKKO-bench
    commit ab938b914fb609e80b49418fefb03f5fd6c4d24c, MIT License, (c) 2026 BYU PRISM

They were converted from its Python scripts (`problems/N2/lewispol.py`,
`problems/N5/ex9_2_8.py`, `problems/X2/*.py`), which in turn were converted from
CUTE (`lewispol`), GLOBALLib (`ex9_2_8`) and MINLPLib (the other four). The suite
keeps each library's own terms. The CUTE source,

    https://vanderbei.princeton.edu/ampl/nlmodels/cute/lewispol.mod
    sha256 26bfa3ad00ca18859b7983b74e80bb2c47858a35596a5cab3de57adcc5c1367f

carries this notice, which its terms ask to be reproduced:

    AMPL Model by Hande Y. Benson

    Copyright (C) 2001 Princeton University
    All Rights Reserved

    Permission to use, copy, modify, and distribute this software and
    its documentation for any purpose and without fee is hereby
    granted, provided that the above copyright notice appear in all
    copies and that the copyright notice and this
    permission notice appear in all supporting documentation.
