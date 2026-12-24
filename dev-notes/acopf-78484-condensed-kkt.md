# AC-OPF at 78 484 buses: where the time goes, and what condensing buys

`pglib_opf_case78484_epigrids` (PGLib-OPF v23.07) in the PowerModels / rosetta-opf
form: 674 562 variables, 1 039 062 constraints counting the fixed reference
angle. Published objective 1.5316e7. The model comes from
`benchmarks/grid_ecf/flow_nl_export.py`.

**Motivation.** A LinkedIn post reported this case, the largest in PGLib-OPF,
at 145.7 s for Ipopt with MA27 (its CPU baseline, citing Tasseff et al. [1])
and 92.5 s for MadNLP with `CondensedPreset` on the same CPU. No published
source for those two times was found; they are quoted from the post. This note
sets the case up, asks where each solver spends its time, and measures the
condensed KKT system in POUNCE (`kkt_system=condensed`).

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

**Do not compare this table with the POUNCE runs below.** The same binary and
file took 529 s when rerun later on the same VM, not 712 s. Only runs from one
session are comparable, and the MadNLP and Ipopt runs were not repeated.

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

That was one matrix. The full solves follow.

## `kkt_system=condensed` in POUNCE

One session, one run per cell, seconds in the solver. Every run takes the same
104 iterations to the same objective (to 13 digits).

| | 1 thread | 4 threads | factorize (1) | back-solve (1) | peak memory (1) |
|---|---|---|---|---|---|
| default | 529 | 335 | 366 | 19 | 3.5 GB |
| `feral_refine=no` | 466 | - | 288 | 32 | 3.4 GB |
| `kkt_system=condensed` | 396 | 284 | 144 | 59 | 4.3 GB |

So 1.34x on one thread and 1.18x on four, of which `feral_refine=no` alone gives
1.14x on one thread. FERAL refines inside every back-solve by default; the
condensed path turns that off, because it would converge on the shifted matrix.
With it left on, a run took 627 s and spent 250 s in back-solves.

One of 112 matrices fell back to the full system. Before the retry with a 1e-6
shift was added, eight did: seven because the backend called the condensed
matrix singular late in the solve.

## Where it helps, and where it does not

**Mittelmann ampl-nlp**, 13 of the 47 models. The robot files come from
`gen_robot_nl.py`; the rest are a Pyomo transcription of the public `.mod`
sources, not AMPL's own `.nl` (variable and constraint counts match, apart from
two substituted-out variables in `steering_12800`). One thread, one run each,
seconds for the whole run. `fallbacks` is out of the matrices tried in the final
solve. All runs end in `SolveSucceeded` at matching objectives.

| model | default | `feral_refine=no` | condensed | fallbacks |
|---|---|---|---|---|
| robot_a | 194.5 | 148.6 | 65.6 | 0 / 161 |
| robot_b | 158.3 | 157.8 | 86.8 | 0 / 179 |
| robot_c | 99.9 | 96.3 | 58.9 | 2 / 154 |
| svanberg | 14.9 | 14.0 | 7.6 | 0 / 34 |
| cont5_1_l | 27.4 | 22.5 | 30.4 | 0 / 14 |
| cont5_2_2_l | 77.9 | 69.8 | 79.3 | off after 3 |
| ex1_160 | 8.5 | 6.3 | 8.9 | 2 / 17 |
| ex1_320 | 42.2 | 35.9 | 50.1 | off after 3 |
| ex4_2_160 | 12.1 | 10.4 | 13.4 | off after 3 |
| ex4_2_320 | 74.9 | 66.7 | 77.5 | off after 3 |
| steering_12800 | 4.9 | 3.7 | 9.0 | 9 / 47 |
| dtoc2 | 10.6 | 7.7 | 12.7 | off after 3 |
| clnlbeam | 309.5 | 53.9 | 278.7 | see below |

The four gains are the four models whose rows are all inequalities, where the
elimination is exact. `robot_a/b/c` go from a matrix of 105 027 rows to one of
1 001, and factorization drops from tens of seconds to about one; function
evaluation is what is left. The other models are equality constrained: the 1e-8
shift often cannot be refined away, the factor is not much smaller, and all but
`clnlbeam` are slower condensed.

`clnlbeam` is a comparison of paths, not of linear algebra: its first solve took
2388, 494 and 678 iterations in the three columns. Its default and condensed runs
also shared the machine with each other.

Ten of these models are solved twice, because the scale audit (gh#983) re-solves
from the returned point. An earlier version of this table counted only the second
solve.

**Fixture sweep with the option forced on** (it diffs empty with the option
off). Degenerate models do worse: `infeasible_square_scaled_1em4` ends in
`ErrorInStepComputation` instead of a verdict; `cresc4`, `discs` and `deb7` need
a rescue re-solve; `pooling_rt2stp` and `mpcc_worse_local_solution` stop at worse
local optima. That is why the option is off by default.

## Two traps met on the way

- The case has six out-of-service buses. Exporting their free angles gives a
  zero KKT row, regularization at every step, and a stall in restoration in
  both POUNCE and Ipopt. `flow_nl_export.py` drops them; `ecf_nl_export.py`
  still emits them, which no default case of that suite exercises.
- Loading an HSL library built against METIS 4 next to METIS 5 makes MA57 print
  `Input Error: Incorrect objective type` and continue with a bad ordering.

## References

1. B. Tasseff, C. Coffrin, A. Wächter, C. Laird. Exploring benefits of linear
   solver parallelism on modern nonlinear optimization applications.
   arXiv:1909.08104 (2019).
2. S. Babaeinejadsarookolaee et al. The Power Grid Library for benchmarking AC
   optimal power flow algorithms. arXiv:1908.02788 (2019).
3. J. M. Snodgrass. Tractable algorithms for constructing electric power network
   models. Ph.D. thesis, University of Wisconsin-Madison (2021). Source of the
   network; the case file asks users to cite it.
4. S. Shin, M. Anitescu, F. Pacaud. Accelerating optimal power flow with GPUs:
   SIMD abstraction of nonlinear programs and condensed-space interior-point
   methods. Electric Power Systems Research 236, 110651 (2024).
   doi:10.1016/j.epsr.2024.110651
5. F. Pacaud, S. Shin, A. Montoison, M. Schanen, M. Anitescu. Condensed
   interior-point methods for scalable nonlinear programming on GPUs.
   Mathematical Programming Computation (2026). arXiv:2405.14236
6. S. Regev et al. HyKKT: a hybrid direct-iterative method for solving KKT
   linear systems. Optimization Methods and Software 38(2), 332-355 (2023).
   doi:10.1080/10556788.2022.2124990
7. G. H. Golub, C. Greif. On solving block-structured indefinite linear systems.
   SIAM J. Sci. Comput. 24(6), 2076-2092 (2003). doi:10.1137/S1064827500375096
8. R. J. Vanderbei. Symmetric quasidefinite matrices. SIAM J. Optim. 5(1),
   100-113 (1995). doi:10.1137/0805005
9. H. D. Mittelmann. AMPL-NLP benchmark. https://plato.asu.edu/ftp/ampl-nlp.html
