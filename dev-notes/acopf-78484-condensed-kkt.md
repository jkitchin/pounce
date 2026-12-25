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
4e-16 after one refinement step. Forming the condensed matrix took 0.56 s with
generic sparse products, against 0.15 s per factorization in MadNLP.

**The CHOLMOD time in that table is not what MadNLP gets.** It was measured
through Julia's standard interface. MadNLP permutes the matrix once, marks the
factor as naturally ordered so that CHOLMOD makes no permuted copy per
factorization, and uses 32-bit indices. Measured that way on condensed matrices
saved from the solve, one thread, typical medians:

| | refactor | solve |
|---|---|---|
| FERAL | 0.60 s | 0.11 s |
| CHOLMOD, standard Julia interface | 0.6 to 0.8 s | 0.10 s |
| CHOLMOD, as MadNLP calls it | 0.28 s | 0.08 s |

So condensing gives FERAL a much cheaper matrix, but FERAL then takes about twice
as long on it as MadNLP does. Over the 110 or so factorizations of a solve that
is about 35 s. The pivot search is not the reason (`with_sqd_mode` was no
faster), and small fronts alone are not either: the 767 fronts of more than 128
rows take 36% of the time, about 70% of CHOLMOD's total. The measurements by
front size are in jkitchin/feral#271.

The full solves follow.

## `kkt_system=condensed` in POUNCE

78 484 buses, one thread, one run per cell. Each row was timed back to back; the
rows are hours apart. Every run takes 104 iterations to the same objective (13
digits).

| | without | `kkt_system=condensed` | gain |
|---|---|---|---|
| defaults | 525 | 469 | 1.12x |
| `feral_refine=no` | 488 | 412 | 1.19x |

`feral_refine` does not act on the condensed matrix, and only one of 111
matrices fell back, so the two condensed runs did almost the same work: the 57 s
between them is mostly timing noise. The gain is real but not known better than
that.

**Head to head, one session, one thread** (in the order MadNLP, `auto`, default,
MadNLP, `feral_refine=no`; nothing else running):

| | seconds | iterations | factorize | back-solve | function evaluations |
|---|---|---|---|---|---|
| MadNLP 0.12.1 `CondensedPreset` | 211, 222 | 110 | - | - | 17 |
| POUNCE `kkt_system=auto feral_refine=no` | 337 | 104 | 119 | 56 | 56 |
| POUNCE `feral_refine=no` | 429 | 104 | 268 | 27 | - |
| POUNCE default | 469 | 104 | 321 | 22 | - |

So `auto` is 1.39x faster than the default, 1.27x faster than `feral_refine=no`,
and MadNLP is still 1.5x to 1.6x faster. Hessian evaluation alone was 41 s here
against 7 s there, before gh#1452 (tapes read from `.nl` against ExaModels' compiled kernels).

**Later session, same case.** With the faster Hessian (gh#1452) and the diagonal
scaling below, again one thread and nothing else running:

| | seconds | factorize | back-solve | function evaluations |
|---|---|---|---|---|
| MadNLP 0.12.1 `CondensedPreset` | 211 | 55 | 42 | 17 |
| POUNCE `auto`, both changes | 377, 382 | 136, 138 | 78, 80 | 44, 45 |
| POUNCE `auto`, faster Hessian only | 423, 389 | 167, 155 | 79, 71 | 43, 38 |
| POUNCE `auto`, neither (the binary of the table above) | 435 | 156 | 74 | - |

The last row took 337 s in the earlier session, so POUNCE ran about 1.3x slower
on this VM that day while MadNLP did not. The cause is unknown. Within the
session the two changes together save about 13%, and MadNLP is 1.8x faster; the
ratio across sessions is not comparable.

The first version measured 396 s against 529 s (1.34x) by accepting less
accurate steps, which was not safe (next section). FERAL's own refinement is off
for the condensed matrix because it would converge on the shifted one; with it
left on a run took 627 s and spent 250 s in back-solves.

## Three defects in the first version

A 190-model smoke run in review found `grid_ecf` models that stopped solving:
`case1888_rte` ended at 3000 iterations against 166, `case10000_goc` took 1078
against 99. The iteration counts moved because the steps were wrong, for three
separate reasons.

1. **Dependent equality rows were hidden.** The 1e-8 shift makes a rank-deficient
   `J_c` factorable, so the solver never reported the singularity that the
   perturbation handler answers with `delta_c`. When a later right-hand side
   would not refine, the full-space factorization said "singular" from
   `resolve`, where the caller cannot regularize and drops the whole direction.
   `case14_ieee` then went into restoration at iteration 15. On `case1888_rte`,
   47 of 110 wrong-inertia verdicts of `K` were a singular augmented matrix.
   Now the full-space solver confirms every wrong inertia of a shifted `K`, a
   singular verdict turns condensing off for good, and a singularity found on
   `resolve` keeps the refined condensed step.
2. **Residuals were accepted at 1e-8.** The caller's own target is 1e-10. On
   polar `case1888_rte`, with the start `mu` nudged by parts per million, 1e-8
   gave 128 to 561 iterations and twice a worse local optimum
   (1464750 against 1402531); 1e-10 gave 121 to 132 and the right one, all 12
   times.
3. **Refinement stopped at 1e-10,** well short of what the pivoted factorization
   delivers. `cresc4`, whose elimination is exact, needed three solves. The
   target is now 1e-14, or as far as refinement still halves the residual.

A control helps here: rerun the default with `feral_refine=no`, which changes
only rounding. Models that move under that too (the ECF `case1888_rte` takes 151
to 386 iterations under the same `mu` nudges) say nothing about condensing.

## Measurements

One thread, one run each, whole-run seconds. The first and third columns ran
together, as did the second and fourth, and had wall-time limits of 150 s and
200 s. `feral_refine=no` is the baseline to beat, since it is usually faster than
the default at no cost in verdicts (0 of 190 changed in the smoke run). `work
ratio` is FERAL's predicted factorization flops for the augmented matrix over
those for the condensed one.

**Mittelmann ampl-nlp**, regenerated models (`gen_robot_nl.py`, otherwise a
Pyomo transcription of the public `.mod` sources). Two iteration counts mean the
scale audit (gh#983) solved the model again.

| model | default | `feral_refine=no` | condensed | condensed + `feral_refine=no` | iterations (`feral_refine=no` / condensed) | fallbacks | work ratio |
|---|---|---|---|---|---|---|---|
| robot_a | >150.0 | 129.0 | 59.3 | 60.3 | 160 + 160 / 160 + 142 | 0 of 200 | 11.7 |
| robot_b | >150.0 | 135.0 | 80.7 | 86.5 | 264 + 156 / 269 + 156 | 0 of 179 | 11.7 |
| robot_c | 114.5 | 94.3 | 62.6 | 54.9 | 145 + 117 / 145 + 119 | 2 of 153 | 11.7 |
| svanberg | 14.0 | 15.1 | 7.4 | 8.1 | 27 / 27 | 0 of 34 | 1.6 |
| cont5_1_l | 25.0 | 23.1 | 28.1 | 28.3 | 16 + 12 / 16 + 12 | 0 of 14 | 1.8 |
| cont5_2_2_l | 78.2 | 65.6 | 83.7 | 72.8 | 48 + 44 / 48 + 44 | 3 of 8, off | 1.8 |
| ex1_160 | 7.7 | 6.4 | 7.9 | 8.4 | 10 + 15 / 10 + 15 | 2 of 17 | 1.0 |
| ex1_320 | 51.7 | 40.9 | 57.1 | 52.7 | 9 + 15 / 9 + 15 | 3 of 4, off | 1.0 |
| ex4_2_160 | 12.2 | 9.9 | 12.6 | 12.8 | 21 + 21 / 21 + 21 | 3 of 5, off | 1.0 |
| ex4_2_320 | 73.5 | 71.8 | 75.2 | 75.3 | 18 + 25 / 18 + 25 | 3 of 3, off | 1.0 |
| steering_12800 | 5.3 | 4.0 | 6.5 | 4.5 | 20 / 20 | 3 of 6, off | 0.8 |
| dtoc2 | 10.9 | 8.0 | 10.8 | 9.5 | 5 / 5 | 1 of 3, off | 1.1 |

**PGLib-OPF** in three formulations: `flow_nl_export.py` (flow), and
`ecf_nl_export.py` as polar and ECF.

| model | default | `feral_refine=no` | condensed | condensed + `feral_refine=no` | iterations (`feral_refine=no` / condensed) | fallbacks | work ratio |
|---|---|---|---|---|---|---|---|
| flow 1354_pegase | 2.5 | 2.7 | 1.8 | 2.2 | 50 / 50 | 0 of 52 | 1.9 |
| flow 1888_rte | 14.2 | 15.2 | 16.0 | 14.0 | 217 / 214 | 8 of 29, off | 1.8 |
| flow 2000_goc | 3.6 | 3.5 | 2.7 | 2.8 | 43 / 43 | 1 of 45 | 2.1 |
| flow 4661_sdet | 13.1 | 11.6 | 11.6 | 12.9 | 57 / 59 | 14 of 66 | 1.7 |
| flow 10000_goc | 32.7 | 39.8 | 22.6 | 27.4 | 85 / 85 | 0 of 87 | 2.3 |
| polar 1354_pegase | 2.7 | 3.0 | 2.2 | 2.7 | 41 / 41 | 0 of 43 | 1.7 |
| polar 1888_rte | 11.7 | 13.9 | 11.5 | 13.2 | 131 / 130 | 13 of 41, off | 1.5 |
| polar 2000_goc | 5.1 | 6.3 | 4.5 | 5.4 | 44 / 44 | 0 of 46 | 1.5 |
| polar 4661_sdet | 53.3 | 107.1 | 57.8 | 66.7 | 84 + 265 / 91 + 125 | 6 of 10, off | 0.6 |
| polar 10000_goc | 47.9 | 49.9 | 45.5 | 49.0 | 85 / 85 | 4 of 15, off | 1.0 |
| ecf 1354_pegase | 2.2 | 2.7 | 1.9 | 2.3 | 47 / 47 | 7 of 49 | 1.5 |
| ecf 1888_rte | 18.3 | 17.9 | 25.9 | 25.1 | 172 / 214 | 1 of 21, off | 1.5 |
| ecf 2000_goc | 5.1 | 5.6 | 6.0 | 6.7 | 44 / 44 | 1 of 7, off | 1.4 |
| ecf 4661_sdet | 74.7 | 44.3 | 36.9 | 49.6 | 124 + 69 / 112 + 122 | 3 of 8, off | 0.6 |
| ecf 10000_goc | 46.3 | 45.7 | 55.4 | 63.5 | 99 / 99 | 1 of 14, off | 1.1 |

`clnlbeam` and `laptime` hit the limit on every path, so their effect is unknown.

Of the 48 smaller cases in those formulations, and the 158 CLI fixtures, 179 of
206 take identical iteration counts. No model lost a solve.

**What predicts a gain.** Per iteration, against `feral_refine=no`:

- work ratio 2 or more (the robots, flow `2000_goc` and `10000_goc`, and the
  78 484-bus case at 2.2): all gain, 1.19x to 2.0x. `laptime` is at 3.3 and did
  about as many iterations per second either way before its time limit;
- 1.5 to 2: `svanberg` (inequality rows only) gains 1.9x; models with equality
  rows run from 0.82x to 1.26x;
- below 1.5: 0.72x to 1.08x, so nothing worth having.

## Where the condensed solve spends its time

Sampling profile of the 78 484-bus solve (`auto feral_refine=no`, one thread,
gperftools at 100 Hz), as shares of the whole run:

| | share |
|---|---|
| triangular solves | 22% |
| FERAL factorization, without scaling | 20% |
| Hessian and other function evaluations | 10% |
| FERAL scaling | 7% |
| refinement residuals and expansion | 8% |
| norms in refinement | 3% |
| forming the condensed matrix | 1% |

- **Scaling.** FERAL's default equilibrates by up to ten passes over the matrix
  and stops at 1e-8, which it rarely reaches. If `K` is positive definite,
  `1/sqrt(K_ii)` gets there in one pass: every row's largest entry is then
  exactly 1. That took FERAL's factorization time from 128-143 s to 104-106 s.
- **Small models keep FERAL's scaling.** With the diagonal one the `deb7` fixture
  ended in `Restoration_Failed` on 14 of 70 starts (`mu_init` nudged by parts per
  million), against none before and 14 with the augmented system. There is no
  time to gain below 10 000 rows, so it is not used there.

  Measured more widely afterwards, with the floor removed in a test build:
  `kkt_system=condensed` on the 131 models of the smoke set below 10 000 rows
  and the 159 CLI fixtures, 290 in all. Total time 230 s with the floor and
  229 s without. Two statuses changed: `cresc100` went from `SolveSucceeded`
  in 687 iterations to `InfeasibleProblemDetected` in 251, and `ssebnln` from
  `Solved_To_Acceptable_Level` to `SolveSucceeded`. Of the rest, 127 moved
  (iterations down on 17 and up on 10, `gausselm` 1598 to 931, `waterx` 212 to
  421) and 161 did not. So the floor stays: below it, scaling changes the
  path and saves no time.
- **Back-solves.** About five refinement steps per factorization. The first
  step gains two to three digits, later ones often only one. Stopping at 1e-12
  saved about 10 s of 420: the outer refinement makes up for part of it. Not
  adopted. Conjugate gradients on the same factor is untried.

## `kkt_system=auto`

The rule: condense when the work ratio is at least 2, or at least 1.5 with no
equality rows, and leave models under 10 000 augmented rows alone. The first
regular matrix is factored in augmented form, so its work is known; the
condensed matrix gets a symbolic analysis only. When `auto` declines, every step
is the default's, up to the first restoration: that phase has a solver of its own,
which decides for its own matrices. A singular first matrix with equality rows declines at once
(ECF `1888_rte`, `2000_goc`, `10000_goc`). The extra analysis took at most 1 s on
the models here up to 230 000 rows.

A first condensed matrix that falls back ends it. On the models here that gained,
the first one always held and any fallback came late; on `rocket_12800`,
`gasoil_3200` and `bratu` the first one failed, and none was ever used.

**The 190-model smoke set** (a 14-core machine under load, at `8fc14cf4`, before
that rule: `auto` gave up after three failures). `auto feral_refine=no` against
`feral_refine=no`: no status changes; 17 models condensed, 655 s against 679 s in
total (defaults: 841 s). `robot_c` went from 211 iterations to 117,
`camshape_6400` took half the time, and `gaslib40_dynamic` (0.88x) and `corkscrw`
(0.79x) were slower. `condensed` alone took 744 s, with no status changes against
the defaults. `brainpc1` moved although the main phase had declined, which is
restoration condensing by itself.

**One decision per solve, once it has failed.** `brainpc1` also showed that
every new solver decided again: one per restoration entry, and one for each
re-solve of the whole problem (the gh#983 scale audit, the mu-strategy
fallback). There were 12 decisions in one solve, and restoration condensed 277
matrices with 30 fallbacks over 2 entries. A solver that records into a sink
whose last solver condensed and gave up now does not try again. One that only
declined does not stop the next, which sees other matrices. On the 59 models
of the smoke set where `auto` does anything, only `brainpc1` moved: it now
reaches the 6.6e-7 objective `condensed` reaches, through a promoted
mu-strategy fallback (43 iterations).

The report had the same gap. A declined re-solve put back the base attempt's
point and statistics but not the linear-solver summary, so
`linear_solver.condensed` described the discarded attempt: on `brainpc1`,
`work_ratio` 2.555 and 5 condensed factors, where the reported attempt's main
phase had declined at 1.109. That was true of every `linear_solver` counter,
on the default path too (`meyer3`: 768 factorizations reported, 266 in the
attempt returned).

The thresholds were fitted to the models above. The check is twelve PGLib cases
in the flow formulation that were not used for that, one thread, seconds, all
runs `SolveSucceeded` with the same iteration count (one forced run took one
more):

| model | work ratio | default | `feral_refine=no` | `auto` + `feral_refine=no` | condensing forced |
|---|---|---|---|---|---|
| 2383wp_k | 2.14 | 4.3 | 3.6 | 3.2 | - |
| 3012wp_k | 2.10 | 5.3 | 4.8 | 4.9 | - |
| 2742_goc | 2.39 | 14.7 | 13.0 | 10.6 | - |
| 2869_pegase | 1.92 | 6.9 | 6.0 | 6.1 (stayed augmented) | 5.7 |
| 3970_goc | 2.30 | 11.1 | 10.2 | 7.7 | - |
| 4837_goc | 2.37 | 11.8 | 10.2 | 8.2 | - |
| 5658_epigrids | 2.40 | 13.2 | 11.1 | 9.4 | - |
| 6468_rte | 1.80 | 39.4 | 30.9 | 31.8 (stayed augmented) | 29.8 |
| 7336_epigrids | 2.06 | 15.4 | 13.7 | 11.5 | - |
| 8387_pegase | 1.45 | 31.0 | 27.1 | 27.3 (stayed augmented) | 26.3 |
| 9241_pegase | 1.47 | 35.2 | 27.4 | 27.8 (stayed augmented) | 31.8 |
| 13659_pegase | 1.50 | 43.1 | 36.5 | 37.4 (stayed augmented) | 38.6 |

Against `feral_refine=no`, the seven it switched ran 0.98x to 1.32x as fast. On
the five it declined, forcing condensing gave 0.86x to 1.05x. These are all of
one formulation; inequality-only models beyond the four above are untested.

**Fixture sweep with the option forced on.** Every verdict is kept. `deb7` and
the declared-pair `ralph1` end at the acceptable level instead of optimal, and
`circle_parabola_t0p5` at a worse local optimum (10.43 against 8.16); `deb7` and
`circle_parabola_t0p5` also move under `feral_refine=no`. With the option off the
sweep diffs empty.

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
