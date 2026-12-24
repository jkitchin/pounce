# AC-OPF at 78 484 buses: where the time goes, and what condensing would buy

`pglib_opf_case78484_epigrids` (PGLib-OPF v23.07) in the PowerModels / rosetta-opf
form: 674 562 variables, 1 039 062 constraints counting the fixed reference
angle. Published objective 1.5316e7. The model comes from
`benchmarks/grid_ecf/flow_nl_export.py`.

Machine: 4-vCPU cloud VM (Xeon, 2.3 GHz nominal), 15 GB. One run per cell; two
single-thread POUNCE runs differed by about 5%. `tol=1e-8`, flat start. POUNCE
0.24.1 (feral 0.27.0), MadNLP 0.12.1 with ExaModels 0.15.1, Ipopt 3.14.20.

## Time (seconds in the solver, one thread)

| | MadNLP `CondensedPreset` | POUNCE | Ipopt MA57 (*) | Ipopt MA27 (*) |
|---|---|---|---|---|
| derivatives from | ExaModels | .nl | ASL (.nl) | ExaModels |
| iterations | 110 | 104 | 104 | 104 |
| initialization | 11 | 18 | 18 | 7 |
| function evaluations | 25 | 87 | 165 | 26 |
| build KKT + factorize | 85 | 489 (**) | 495 | 528 |
| remaining solves | 131 | 30 (**) | 96 | 112 |
| total | 289 | 712 | 823 | 763 |

With 4 threads: POUNCE 413, MadNLP 262.

(*) **Not a fair Ipopt baseline.** The HSL code in the public IDAES binaries
(3.4.2 and 4.0.0rc3) is compiled at `-O0`. Check any HSL library with
`objdump --disassemble=ma27od_` before timing with it. Redo these two columns
with an optimized CoinHSL. The rows of a column do not add up to its total;
initialization overlaps the others and the remainder is not listed.

(**) POUNCE's factorization timer also covers assembly and the first back-solve
after each factorization. FERAL's own factor time in the 4-thread run was 177 s
of the 264 s in that bucket.

## Solution quality

Recomputed from the MATPOWER data, independently of every solver (per unit):

| | objective | power mismatch | thermal, \|S\| over rating | bounds |
|---|---|---|---|---|
| Ipopt MA27 | 15315885.6665 | 4.1e-11 | 2.0e-08 | 1.3e-07 |
| POUNCE | 15315885.6676 | 4.1e-11 | 7.0e-08 | 1.3e-07 |
| MadNLP | 15315885.6725 | 2.1e-10 | 2.0e-08 | 1.3e-07 |

The same solution: voltages agree to about 2e-6. The Ipopt MA57 point was not
kept; its reported objective is 15315885.6648.

## Condensing the KKT system

MadNLP eliminates the slacks and, through a dual shift of 1e-8 on the equality
rows, the multipliers. That leaves `H + Sigma + J' D J`, which is positive
definite, and refinement on the unshifted system removes the effect of the shift.

Measured offline on POUNCE's own KKT matrix at iteration 95 (`--dump kkt:95`),
one thread, refactorization with the analysis reused:

| matrix | n | nnz(L) | FERAL | CHOLMOD |
|---|---|---|---|---|
| augmented | 2 091 248 | 39.1 M | 2.22 s | - |
| condensed (delta = 1e-8, symmetrically scaled) | 674 142 | 17.6 M | 0.64 s | 0.62 s |

The condensed matrix had the right inertia, and with the CHOLMOD factor the
residual on the *augmented* system was 1e-12 relative after the first solve and
4e-16 after one refinement step. So FERAL is not what separates the solvers
here; the matrix it is given is. Forming the condensed matrix took 0.56 s with
generic sparse products, against 0.15 s per factorization in MadNLP.

This is one matrix from one model, late in a solve that needed no
regularization. Not tested: iterates that need inertia correction, degenerate
constraints, or a full solve. The condensed form also needs a fill gate, since
one dense Jacobian row makes it dense; MadNLP has one (`dense_row_fallback`).
`AugSystemSolver` is the seam, as `research/robot-abc-per-iteration-cost.md`
already argues for inequality rows.

## Two traps met on the way

- The case has six out-of-service buses. Exporting their free angles gives a
  zero KKT row, regularization at every step, and a stall in restoration in
  both POUNCE and Ipopt. `flow_nl_export.py` drops them; `ecf_nl_export.py`
  still emits them, which no default case of that suite exercises.
- Loading an HSL library built against METIS 4 next to METIS 5 makes MA57 print
  `Input Error: Incorrect objective type` and continue with a bad ordering.
