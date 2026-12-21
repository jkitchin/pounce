# POUNCE Benchmark Report

Generated: 2026-12-21 17:41:17

## Provenance

| Component | Version / Detail |
|-----------|------------------|
| POUNCE | v0.23.0 (bench/0.24.0 @ 7ef95d99) |
| POUNCE binary | pounce 0.23.0 (commit 7ef95d99+dirty, built 2026-12-21T21:24:29Z) |
| POUNCE linear solver | feral (default) |
| Ipopt | Ipopt 3.14.20 (Darwin arm64), ASL(20241202) |
| Ipopt linear solver | ma57 (via ref/Ipopt/install-ma57) |
| Platform | Darwin 25.6.0 arm64 |

> **0.24.0 sweep.** Every suite ran at `ac4cf964` on 2026-12-21, then the
> L-BFGS suite (exact and limited-memory legs) was rerun at `7ef95d99`
> after #1418. #1418 is the only change between the two commits, and it
> acts only on limited-memory solves where `hessian_diagonal_scaling`
> fires; in these suites that is `gasoil_3200` alone. `7ef95d99` is the
> 0.24.0 release's code before its version bump, so the binary reports
> 0.23.0. `+dirty` is this report, uncommitted when the binary was built.

POUNCE results were produced this run by `make -C benchmarks
<suite>-run` (pounce only). The Ipopt column is a saved reference
(`make -C benchmarks ipopt-reference`), rerun only when explicitly
regenerated — generated 2026-06-11 21:49:49 EDT on Johns-Mac-mini.local (Darwin 25.5.0 arm64), git 659d98a, timelimit 300s. Ipopt solve *times* are
from that reference machine and only comparable to POUNCE when this
report is generated on the same host.

The GAMS solver-link path is exercised separately as a liveness
smoke check (`make -C benchmarks gams-bench`) and is not aggregated here.

> **Threading & timing.** POUNCE runs were **not** pinned to a single compute thread in every suite, as recorded
> by the runner: CHO (`RAYON_NUM_THREADS`=14; `OMP_NUM_THREADS` unset, `OPENBLAS_NUM_THREADS` unset, `VECLIB_MAXIMUM_THREADS` unset); Electrolyte (`RAYON_NUM_THREADS`=14; `OMP_NUM_THREADS` unset, `OPENBLAS_NUM_THREADS` unset, `VECLIB_MAXIMUM_THREADS` unset); Gas (`RAYON_NUM_THREADS`=14; `OMP_NUM_THREADS` unset, `OPENBLAS_NUM_THREADS` unset, `VECLIB_MAXIMUM_THREADS` unset); Grid (`RAYON_NUM_THREADS`=14; `OMP_NUM_THREADS` unset, `OPENBLAS_NUM_THREADS` unset, `VECLIB_MAXIMUM_THREADS` unset); LP (`RAYON_NUM_THREADS`=14; `OMP_NUM_THREADS` unset, `OPENBLAS_NUM_THREADS` unset, `VECLIB_MAXIMUM_THREADS` unset); LPopt (`RAYON_NUM_THREADS`=14; `OMP_NUM_THREADS` unset, `OPENBLAS_NUM_THREADS` unset, `VECLIB_MAXIMUM_THREADS` unset); LargeScale (`RAYON_NUM_THREADS`=14; `OMP_NUM_THREADS` unset, `OPENBLAS_NUM_THREADS` unset, `VECLIB_MAXIMUM_THREADS` unset); Mittelmann (`RAYON_NUM_THREADS`=14; `OMP_NUM_THREADS` unset, `OPENBLAS_NUM_THREADS` unset, `VECLIB_MAXIMUM_THREADS` unset); QP (`RAYON_NUM_THREADS`=14; `OMP_NUM_THREADS` unset, `OPENBLAS_NUM_THREADS` unset, `VECLIB_MAXIMUM_THREADS` unset); Vanderbei (`RAYON_NUM_THREADS`=14; `OMP_NUM_THREADS` unset, `OPENBLAS_NUM_THREADS` unset, `VECLIB_MAXIMUM_THREADS` unset); Water (`RAYON_NUM_THREADS`=14; `OMP_NUM_THREADS` unset, `OPENBLAS_NUM_THREADS` unset, `VECLIB_MAXIMUM_THREADS` unset).
> POUNCE's dense linear algebra (`faer`/`rayon`) parallelizes across cores, so those suites' times are
> multi-threaded and **not** comparable to the single-threaded Ipopt reference.
> The Ipopt reference column carries no thread record of its own; its pinning is asserted by the procedure that
> generated it, not verified here.

> **Time limits.** The saved Ipopt reference ran at `max_cpu_time` = 300s unless overridden below. The POUNCE arm carries no time-limit flag — it is wrapped in `timeout $BENCH_TIMELIMIT` and a kill is recorded as `Maximum_CpuTime_Exceeded` — but the limit in force is stamped per suite into `<suite>/pounce.env.json` and is read from there below.
> Override — **mittelmann**: Ipopt reference at 1800s (regenerated 2026-08-07, threads pinned to 1 (OMP/OPENBLAS/VECLIB/RAYON)).
> Reason given: the 300s max_cpu_time in the base stamp was reached at ~90s wall on unpinned multithreaded BLAS, leaving 6 instances truncated; see dev-notes/research/mittelmann-post-546-sweep.md
> POUNCE ran this suite at 300s (recorded in `pounce.env.json`) against the reference's 1800s, so the two columns are **not** held to the same clock here.

## Executive Summary

| Metric | POUNCE | Ipopt |
|--------|--------|-------|
| Optimal (strict) | **1309/1345** (97.3%) | **1260/1345** (93.7%) |
| Acceptable (informational, *not* counted as solved) | 5 | 24 |
| Solved exclusively (strict Optimal) | 52 | 3 |
| Both Optimal | 1257 | |
| Matching objectives (< 0.01%) | 1192/1257 | |

> **Note:** All headline counts use strict Optimal status only. `Acceptable`
> means the iterate met relaxed tolerances but not the requested tolerance —
> per CLAUDE.md's "Honesty in Benchmarks" rule it is reported separately and
> never folded into the pass rate. See the "Acceptable (not Optimal)" and
> "Different Local Minima" sections below.

## Performance Profiles

[Dolan & Moré (2002)](https://doi.org/10.1007/s101070100263) performance profiles pooled over every suite with an Ipopt reference. ρ_s(τ) is the fraction of problems a solver solves within a factor τ of the fastest solver on each problem: the **height at τ=1** is how often it was the quickest, and the **right-hand plateau** is its overall robustness (fraction solved at all). A problem counts as solved only at strict/acceptable success; failures and timeouts are charged infinite cost. Regenerate or slice these with `python3 scripts/perf_profile.py <suite…> [--metric iters] [--mode data]`.

![**Performance profile by wall-clock time.** Valid because POUNCE and Ipopt-MA57 were run interleaved on this host (see Provenance).](figures/profile_performance_time.png)

**Performance profile by wall-clock time.** Valid because POUNCE and Ipopt-MA57 were run interleaved on this host (see Provenance).
  
_1314 problems; solvers: pounce, ipopt._

![**Performance profile by iteration count** — machine-independent, so it stays comparable across hosts and reruns.](figures/profile_performance_iters.png)

**Performance profile by iteration count** — machine-independent, so it stays comparable across hosts and reruns.
  
_1314 problems; solvers: pounce, ipopt._

![**Data profile (absolute-time ECDF).** Fraction of problems solved within a given wall-clock budget, without best-solver normalization — reads directly as “how many by 1 s? by 10 s?”.](figures/profile_data_time.png)

**Data profile (absolute-time ECDF).** Fraction of problems solved within a given wall-clock budget, without best-solver normalization — reads directly as “how many by 1 s? by 10 s?”.
  
_1345 problems; solvers: pounce, ipopt._

## Per-Suite Summary

| Suite | Problems | POUNCE Optimal | Ipopt Optimal | POUNCE only | Ipopt only | Both Optimal | Match |
|-------|----------|---------------|--------------|-------------|------------|--------------|-------|
| Vanderbei | 733 | 704 (96.0%) | 683 (93.2%) | 23 | 2 | 681 | 656/681 |
| Electrolyte | 13 | 13 (100.0%) | 13 (100.0%) | 0 | 0 | 13 | 13/13 |
| Grid | 22 | 22 (100.0%) | 22 (100.0%) | 0 | 0 | 22 | 22/22 |
| CHO | 1 | 1 (100.0%) | 1 (100.0%) | 0 | 0 | 1 | 1/1 |
| Water | 6 | 6 (100.0%) | 6 (100.0%) | 0 | 0 | 6 | 3/6 |
| Gas | 4 | 3 (75.0%) | 3 (75.0%) | 0 | 0 | 3 | 3/3 |
| LargeScale | 6 | 6 (100.0%) | 6 (100.0%) | 0 | 0 | 6 | 6/6 |
| Mittelmann | 47 | 46 (97.9%) | 41 (87.2%) | 5 | 0 | 41 | 37/41 |
| QP | 138 | 138 (100.0%) | 133 (96.4%) | 5 | 0 | 133 | 125/133 |
| LP | 371 | 368 (99.2%) | 352 (94.9%) | 17 | 1 | 351 | 326/351 |
| LPopt | 4 | 2 (50.0%) | 0 (0.0%) | 2 | 0 | 0 | 0/1 |

## Vanderbei Reference Cross-Check

Per-problem status from R. Vanderbei's `cute_table.pdf` (`vanderbei/cute_table_status.json`). The meaningful denominator is the **expected-solvable** set — problems with a documented finite optimum — not all 733: the CUTE collection deliberately includes unbounded, infeasible, and no-solver-finishes problems.

| cute_table status | problems | POUNCE solved | meaning |
|---|---|---|---|
| optimum | 684 | 669 | finite reference optimum exists (expected-solvable) |
| hard | 14 | 8 | in table, but SNOPT+NITRO+LOQO all hit time/iter limits |
| infeasible | 3 | 0 | a reference solver declared infeasibility |
| unbounded | 1 | 0 | unbounded below |
| untabulated | 31 | 27 | not in cute_table — no reference datum |

**POUNCE solved 669 / 684 expected-solvable (97.8%).** The hard / infeasible / unbounded / untabulated rows above are excluded from this denominator — a POUNCE failure there is shared with the commercial reference solvers and is not counted as a miss.

**Genuine misses — expected-solvable but POUNCE did not reach Optimal (15):**

> coshfun cresc132 cresc50 deconvb flosp2hh grouping himmelbj nonmsqrt orthrds2 palmer5e polak3 sineali ssebnln steenbrc steenbrf

**Objective disagreements vs. cute_table reference (21)** — POUNCE converged but to a different value than the agreed reference optimum (possible wrong basin or misread problem):

| Problem | POUNCE obj | reference obj | rel. diff |
|---|---|---|---|
| broydn7d | 3.450050e+02 | 3.823419e+00 | 8.9e+01 |
| liswet9 | 1.963305e+03 | 2.499976e+01 | 7.8e+01 |
| liswet8 | 7.144874e+02 | 2.499977e+01 | 2.8e+01 |
| liswet7 | 4.987922e+02 | 2.499979e+01 | 1.9e+01 |
| eigenbco | 4.732879e-19 | 9.000000e+00 | 1.0e+00 |
| liswet10 | 4.948391e+01 | 2.499967e+01 | 9.8e-01 |
| orthregd | 1.523900e+03 | 4.245801e+04 | 9.6e-01 |
| orthrgds | 1.523900e+03 | 2.603509e+04 | 9.4e-01 |
| bt4 | -3.704768e+00 | -4.551055e+01 | 9.2e-01 |
| camel6 | -2.154638e-01 | -1.031628e+00 | 7.9e-01 |
| liswet1 | 3.612062e+01 | 2.500304e+01 | 4.4e-01 |
| fletcher | 1.165685e+01 | 1.952537e+01 | 4.0e-01 |
| liswet12 | -3.314381e+03 | -5.026353e+03 | 3.4e-01 |
| cresc100 | 7.443588e-01 | 5.676027e-01 | 1.8e-01 |
| hs044 | -1.300000e+01 | -1.500000e+01 | 1.3e-01 |
| avgasb | -4.483219e+00 | -4.132819e+00 | 8.5e-02 |
| steenbre | 2.851495e+04 | 2.745916e+04 | 3.8e-02 |
| haldmads | 3.303041e-02 | 1.223712e-04 | 3.3e-02 |
| errinros | 4.040449e+01 | 3.990415e+01 | 1.3e-02 |
| twirism1 | -1.001902e+00 | -1.006758e+00 | 4.8e-03 |
| trainh | 1.231197e+01 | 1.236996e+01 | 4.7e-03 |

## Vanderbei Suite — Performance

On 681 commonly-solved problems:

| Metric | POUNCE | Ipopt |
|--------|--------|-------|
| Median time | 33.2ms | 44.3ms |
| Total time | 258.46s | 234.88s |
| Mean iterations | 45.2 | 47.2 |
| Median iterations | 15 | 16 |

- **Geometric mean speedup**: 1.1x
- **Median speedup**: 1.2x
- POUNCE faster: 519/681 (76%)
- POUNCE 10x+ faster: 1/681
- Ipopt faster: 162/681

## Electrolyte Suite — Performance

On 13 commonly-solved problems:

| Metric | POUNCE | Ipopt |
|--------|--------|-------|
| Median time | 29.6ms | 37.6ms |
| Total time | 389.1ms | 503.3ms |
| Mean iterations | 9.6 | 12.2 |
| Median iterations | 7 | 10 |

- **Geometric mean speedup**: 1.3x
- **Median speedup**: 1.3x
- POUNCE faster: 13/13 (100%)
- POUNCE 10x+ faster: 0/13
- Ipopt faster: 0/13

## Grid Suite — Performance

On 22 commonly-solved problems:

| Metric | POUNCE | Ipopt |
|--------|--------|-------|
| Median time | 188.0ms | 88.5ms |
| Total time | 29.37s | 27.54s |
| Mean iterations | 41.1 | 59.7 |
| Median iterations | 36 | 36 |

- **Geometric mean speedup**: 0.7x
- **Median speedup**: 0.7x
- POUNCE faster: 5/22 (23%)
- POUNCE 10x+ faster: 0/22
- Ipopt faster: 17/22

## CHO Suite — Performance

On 1 commonly-solved problems:

| Metric | POUNCE | Ipopt |
|--------|--------|-------|
| Median time | 2.04s | 1.76s |
| Total time | 2.04s | 1.76s |
| Mean iterations | 31.0 | 33.0 |
| Median iterations | 31 | 33 |

- **Geometric mean speedup**: 0.9x
- **Median speedup**: 0.9x
- POUNCE faster: 0/1 (0%)
- POUNCE 10x+ faster: 0/1
- Ipopt faster: 1/1

## Water Suite — Performance

On 6 commonly-solved problems:

| Metric | POUNCE | Ipopt |
|--------|--------|-------|
| Median time | 91.4ms | 122.5ms |
| Total time | 692.3ms | 696.0ms |
| Mean iterations | 233.5 | 205.2 |
| Median iterations | 197 | 209 |

- **Geometric mean speedup**: 1.0x
- **Median speedup**: 0.9x
- POUNCE faster: 2/6 (33%)
- POUNCE 10x+ faster: 0/6
- Ipopt faster: 4/6

## Gas Suite — Performance

On 3 commonly-solved problems:

| Metric | POUNCE | Ipopt |
|--------|--------|-------|
| Median time | 79.3ms | 113.3ms |
| Total time | 266.8ms | 374.0ms |
| Mean iterations | 39.7 | 39.7 |
| Median iterations | 20 | 20 |

- **Geometric mean speedup**: 1.4x
- **Median speedup**: 1.4x
- POUNCE faster: 3/3 (100%)
- POUNCE 10x+ faster: 0/3
- Ipopt faster: 0/3

## LargeScale Suite — Performance

On 6 commonly-solved problems:

| Metric | POUNCE | Ipopt |
|--------|--------|-------|
| Median time | 1.81s | 1.27s |
| Total time | 217.51s | 119.55s |
| Mean iterations | 377.5 | 295.2 |
| Median iterations | 10 | 6 |

- **Geometric mean speedup**: 0.9x
- **Median speedup**: 0.7x
- POUNCE faster: 2/6 (33%)
- POUNCE 10x+ faster: 0/6
- Ipopt faster: 4/6

## Mittelmann Suite — Performance

On 41 commonly-solved problems:

| Metric | POUNCE | Ipopt |
|--------|--------|-------|
| Median time | 8.90s | 6.88s |
| Total time | 890.79s | 2634.84s |
| Mean iterations | 87.7 | 121.5 |
| Median iterations | 35 | 55 |

- **Geometric mean speedup**: 1.2x
- **Median speedup**: 0.8x
- POUNCE faster: 18/41 (44%)
- POUNCE 10x+ faster: 4/41
- Ipopt faster: 23/41

## QP Suite — Performance

On 133 commonly-solved problems:

| Metric | POUNCE | Ipopt |
|--------|--------|-------|
| Median time | 65.6ms | 92.9ms |
| Total time | 54.01s | 172.97s |
| Mean iterations | 19.1 | 75.6 |
| Median iterations | 18 | 24 |

- **Geometric mean speedup**: 1.5x
- **Median speedup**: 1.2x
- POUNCE faster: 99/133 (74%)
- POUNCE 10x+ faster: 3/133
- Ipopt faster: 34/133

## LP Suite — Performance

On 351 commonly-solved problems:

| Metric | POUNCE | Ipopt |
|--------|--------|-------|
| Median time | 100.1ms | 156.3ms |
| Total time | 87.41s | 418.75s |
| Mean iterations | 24.6 | 106.8 |
| Median iterations | 24 | 56 |

- **Geometric mean speedup**: 1.6x
- **Median speedup**: 1.3x
- POUNCE faster: 291/351 (83%)
- POUNCE 10x+ faster: 15/351
- Ipopt faster: 60/351

## Failure Analysis

### Vanderbei Suite

| Failure Mode | POUNCE | Ipopt |
|-------------|--------|-------|
| Acceptable | 4 | 6 |
| Diverging_Iterates | 3 | 0 |
| Infeasible_Problem_Detected | 2 | 4 |
| Invalid_Number_Detected | 1 | 3 |
| Maximum_CpuTime_Exceeded | 2 | 8 |
| Maximum_Iterations_Exceeded | 12 | 16 |
| Not_Enough_Degrees_Of_Freedom | 2 | 0 |
| Restoration_Failed | 1 | 3 |
| Search_Direction_Becomes_Too_Small | 0 | 1 |
| Solver_Error | 2 | 2 |
| Unknown_Error | 0 | 7 |

### Gas Suite

| Failure Mode | POUNCE | Ipopt |
|-------------|--------|-------|
| Infeasible_Problem_Detected | 1 | 1 |

### Mittelmann Suite

| Failure Mode | POUNCE | Ipopt |
|-------------|--------|-------|
| Maximum_CpuTime_Exceeded | 1 | 2 |
| Maximum_Iterations_Exceeded | 0 | 3 |
| Solver_Error | 0 | 1 |

### QP Suite

| Failure Mode | POUNCE | Ipopt |
|-------------|--------|-------|
| Acceptable | 0 | 4 |
| Maximum_CpuTime_Exceeded | 0 | 1 |

### LP Suite

| Failure Mode | POUNCE | Ipopt |
|-------------|--------|-------|
| Acceptable | 1 | 14 |
| Infeasible_Problem_Detected | 2 | 1 |
| Maximum_CpuTime_Exceeded | 0 | 1 |
| Maximum_Iterations_Exceeded | 0 | 1 |
| Restoration_Failed | 0 | 1 |
| Unknown_Error | 0 | 1 |

### LPopt Suite

| Failure Mode | POUNCE | Ipopt |
|-------------|--------|-------|
| Maximum_CpuTime_Exceeded | 2 | 4 |

## Regressions (Ipopt Optimal, POUNCE not Optimal)

| Problem | Suite | n | m | POUNCE status | Ipopt obj |
|---------|-------|---|---|--------------|-----------|
| orthrds2 | Vanderbei | 203 | 100 | Acceptable | 1.544297e+03 |
| pilot | LP | 3652 | 1441 | Acceptable | -5.574897e+02 |
| ssebnln | Vanderbei | 194 | 96 | Acceptable | 1.617060e+07 |

## Wins (POUNCE Optimal, Ipopt not Optimal) — 52 problems

| Problem | Suite | n | m | Ipopt status | POUNCE obj |
|---------|-------|---|---|-------------|------------|
| BOYD1 | QP | 93261 | 18 | Acceptable | -6.173522e+07 |
| BOYD2 | QP | 93263 | 186531 | Maximum_CpuTime_Exceeded | 2.125677e+01 |
| QPILOTNO | QP | 2172 | 975 | Acceptable | 4.728587e+06 |
| QRECIPE | QP | 180 | 91 | Acceptable | -2.666160e+02 |
| QSCORPIO | QP | 358 | 388 | Acceptable | 1.880510e+03 |
| aa4 | LP | 7195 | 426 | Acceptable | 2.587761e+04 |
| air05 | LP | 7195 | 426 | Acceptable | 2.587761e+04 |
| bore3d | LP | 315 | 233 | Acceptable | 1.373080e+03 |
| brainpc0 | Vanderbei | 6905 | 6900 | Restoration_Failed | 1.499639e-03 |
| brainpc1 | Vanderbei | 6905 | 6900 | Restoration_Failed | 4.077592e-04 |
| brainpc2 | Vanderbei | 13805 | 13800 | Maximum_CpuTime_Exceeded | 4.116990e-04 |
| brainpc5 | Vanderbei | 6905 | 6900 | Maximum_CpuTime_Exceeded | 3.750403e-04 |
| brainpc7 | Vanderbei | 6905 | 6900 | Maximum_CpuTime_Exceeded | 3.927065e-04 |
| britgas | Vanderbei | 450 | 360 | Maximum_Iterations_Exceeded | -1.594129e-07 |
| bt8 | Vanderbei | 5 | 2 | Acceptable | 1.000000e+00 |
| co5 | LP | 7993 | 5715 | Acceptable | 7.144696e+05 |
| complex | LP | 1408 | 1023 | Acceptable | -9.966667e+01 |
| coolhans | Vanderbei | 9 | 0 | Unknown_Error | 0.000000e+00 |
| cq5 | LP | 7530 | 5025 | Acceptable | 4.001338e+05 |
| cresc100 | Vanderbei | 6 | 200 | Infeasible_Problem_Detected | 7.443588e-01 |
| csfi2 | Vanderbei | 5 | 4 | Acceptable | 5.501760e+01 |
| cvxqp3 | Vanderbei | 10000 | 7500 | Maximum_CpuTime_Exceeded | 1.157111e+08 |
| dallasl | Vanderbei | 906 | 667 | Invalid_Number_Detected | -2.026041e+05 |
| dallasm | Vanderbei | 196 | 151 | Invalid_Number_Detected | -4.819819e+04 |
| dallass | Vanderbei | 46 | 31 | Invalid_Number_Detected | -3.239323e+04 |
| de063155 | LP | 1488 | 852 | Restoration_Failed | 9.883094e+09 |
| drcav2lq | Vanderbei | 10816 | 816 | Maximum_CpuTime_Exceeded | 1.066177e-03 |
| drcavty2 | Vanderbei | 10816 | 816 | Maximum_CpuTime_Exceeded | 1.066177e-03 |
| eigenc2 | Vanderbei | 462 | 231 | Unknown_Error | 7.718095e+02 |
| finnis | LP | 614 | 497 | Acceptable | 1.727911e+05 |
| flosp2th | Vanderbei | 691 | 0 | Maximum_Iterations_Exceeded | 1.000000e+01 |
| greenbea | LP | 5405 | 2389 | Maximum_Iterations_Exceeded | -7.255525e+07 |
| greenbeb | LP | 5405 | 2389 | Acceptable | -4.302260e+06 |
| manne | Vanderbei | 1094 | 730 | Acceptable | -9.745728e-01 |
| maros | LP | 1443 | 845 | Acceptable | -5.806374e+04 |
| nql180 | Mittelmann | 129601 | 130080 | Solver_Error | -9.277211e-01 |
| palmer7e | Vanderbei | 8 | 0 | Maximum_Iterations_Exceeded | 1.015390e+01 |
| pilot.ja | LP | 1988 | 940 | Acceptable | -6.113136e+03 |
| pilotnov | LP | 2172 | 975 | Acceptable | -4.497276e+03 |
| polak6 | Vanderbei | 5 | 4 | Unknown_Error | -4.400000e+01 |
| qap15 | LPopt | 22275 | 6330 | Maximum_CpuTime_Exceeded | 1.040994e+03 |
| qcqp1500-1nc | Mittelmann | 1500 | 10508 | Maximum_CpuTime_Exceeded | 4.778480e+06 |
| recipe | LP | 180 | 91 | Acceptable | -2.666160e+02 |
| robot_a | Mittelmann | 1001 | 52013 | Maximum_Iterations_Exceeded | 1.043201e+00 |
| robot_b | Mittelmann | 1001 | 52013 | Maximum_Iterations_Exceeded | 2.333105e+00 |
| robot_c | Mittelmann | 1001 | 52013 | Maximum_Iterations_Exceeded | 1.405969e+00 |
| scfxm1-2r-27 | LP | 6189 | 4088 | Acceptable | 2.886965e+03 |
| scorpion | LP | 358 | 388 | Acceptable | 1.878125e+03 |
| scrs8-2r-256 | LP | 9765 | 7196 | Maximum_CpuTime_Exceeded | 1.144161e+03 |
| steenbre | Vanderbei | 540 | 126 | Acceptable | 2.851495e+04 |
| steenbrg | Vanderbei | 540 | 126 | Acceptable | 2.747128e+04 |
| supportcase10 | LPopt | 14630 | 165684 | Maximum_CpuTime_Exceeded | 3.383924e+00 |

## Acceptable (not Optimal) — 5 problems

These problems converged within relaxed tolerances but not strict tolerances.

| Problem | Suite | n | m | Ipopt status | POUNCE obj | Ipopt obj |
|---------|-------|---|---|-------------|------------|-----------|
| orthrds2 | Vanderbei | 203 | 100 | Optimal | 1.461041e+03 | 1.544297e+03 |
| pilot | LP | 3652 | 1441 | Optimal | -5.574897e+02 | -5.574897e+02 |
| ssebnln | Vanderbei | 194 | 96 | Optimal | 1.617060e+07 | 1.617060e+07 |
| steenbrc | Vanderbei | 540 | 126 | Unknown_Error | 2.536280e+04 | 2.597624e+04 |
| steenbrf | Vanderbei | 468 | 108 | Acceptable | 4.697689e+02 | 1.321652e+03 |

## POUNCE-Only Suite Details

These suites currently run POUNCE only — no Ipopt-side comparison is captured in their result files. Per-problem timing and iteration counts are shown so users can inspect the whole picture.

### LPopt

| Problem | n | m | Status | Objective | Iters | Time |
|---------|---|---|--------|-----------|-------|------|
| ex10 | 17,680 | 69,608 | Maximum_CpuTime_Exceeded | N/A | 0 | 300.07s |
| irish-electricity | 61,728 | 104,259 | Maximum_CpuTime_Exceeded | N/A | 1104 | 300.05s |
| qap15 | 22,275 | 6,330 | Optimal | 1.0410e+03 | 28 | 3.03s |
| supportcase10 | 14,630 | 165,684 | Optimal | 3.3839e+00 | 32 | 50.78s |

POUNCE: **2/4 Optimal** in 653.93s total

## Dedicated Convex Solver vs. General NLP (head-to-head)

The same LP / convex-QP `.nl` problems solved twice by the **same**
pounce binary: once routed to the dedicated convex interior-point
solver (`pounce-convex`, via `solver_selection=lp-ipm` / `qp-ipm`) and
once through the general NLP filter-IPM (`solver_selection=nlp`). This
quantifies the speedup the dedicated solver buys on its home turf. It
is a pounce-vs-pounce comparison and is independent of the Ipopt
reference used by the suites above.

> **The Ipopt-MA57 reference is a status and timing reference, not an
> objective oracle.** It carries Ipopt's `bound_relax_factor` widening,
> which changes the answer on constraint-degenerate models by `delta`
> times the bound's multiplier. On the `LISWET*` / `YAO` families POUNCE
> disagrees with it by tens of percent and POUNCE is correct: scored on
> the published Maros-Meszaros optima (DOC 97/6) the convex arm is
> 138/138 and Ipopt-MA57 misses 8. Score an objective disagreement
> against DOC 97/6 (`compare_qp_four_way.py`) before calling it a
> regression -- gh #744 was filed by not doing that.

### LP — convex vs NLP

| Metric | pounce-convex | pounce-nlp |
|--------|---------------|------------|
| Optimal | 367/371 (98.9%) | 360/371 (97.0%) |
| Solved exclusively | 9 | 2 |
| Both Optimal | 358 | |
| Matching objectives (< 0.01%) | 333/358 | |

On 358 problems solved by both arms:

| Metric | pounce-convex | pounce-nlp |
|--------|---------------|------------|
| Median time | 98.3ms | 171.5ms |
| Total time | 89.72s | 491.36s |
| Mean iterations | 24.8 | 112.1 |
| Median iterations | 24 | 56 |

- **Geometric-mean speedup (pounce-convex over pounce-nlp)**: 1.8x
- **Median speedup**: 1.4x
- pounce-convex faster: 306/358 (85%)
- pounce-convex 10x+ faster: 15/358
- pounce-nlp faster: 52/358

### QP — convex vs NLP

| Metric | pounce-convex | pounce-nlp |
|--------|---------------|------------|
| Optimal | 137/138 (99.3%) | 138/138 (100.0%) |
| Solved exclusively | 0 | 1 |
| Both Optimal | 137 | |
| Matching objectives (< 0.01%) | 129/137 | |

On 137 problems solved by both arms:

| Metric | pounce-convex | pounce-nlp |
|--------|---------------|------------|
| Median time | 67.2ms | 87.5ms |
| Total time | 181.20s | 426.43s |
| Mean iterations | 20.1 | 82.3 |
| Median iterations | 18 | 24 |

- **Geometric-mean speedup (pounce-convex over pounce-nlp)**: 1.2x
- **Median speedup**: 1.0x
- pounce-convex faster: 82/137 (60%)
- pounce-convex 10x+ faster: 3/137
- pounce-nlp faster: 55/137

### Mittelmann — exact vs L-BFGS

| Metric | exact Hessian | L-BFGS |
|--------|---------------|------------|
| Optimal | 46/47 (97.9%) | 33/47 (70.2%) |
| Solved exclusively | 14 | 1 |
| Both Optimal | 32 | |
| Matching objectives (< 0.01%) | 30/32 | |

On 32 problems solved by both arms:

| Metric | exact Hessian | L-BFGS |
|--------|---------------|------------|
| Median time | 8.60s | 9.85s |
| Total time | 462.79s | 614.53s |
| Mean iterations | 67.1 | 359.1 |
| Median iterations | 35 | 60 |

- **Geometric-mean speedup (exact Hessian over L-BFGS)**: 1.7x
- **Median speedup**: 2.0x
- exact Hessian faster: 22/32 (69%)
- exact Hessian 10x+ faster: 2/32
- L-BFGS faster: 10/32

## Complementarity (MPCC)

Judged by the returned point, not by status: `min(G, H)` and what the
pairs encode are recomputed by each suite's own check. Ipopt refuses
declared pairs; on the `G·H <= 0` rewrite it reports `Optimal` at
points whose pairs are not complementary, counted below as
*converged, check failed*.

**MacMPEC** (`make -C benchmarks macmpec-run`, results of 2026-12-21, 178 problems, against best-known objectives): 4 pass, 158 at, 7 BETTER, 5 worse, 4 note; 6735 iterations, 1038.1 s.

**mpcc-compare** (`make -C benchmarks mpcc-compare`; pounce `/Users/jkitchin/projects/pounce-bench-v0240/target/release/pounce`, Ipopt `/Users/jkitchin/.local/bin/ipopt-ma57` (ma57), CCOpt 0.1.0 (registered), MadNLP 0.10.3, defaults):

| suite | arm | answer | local | FAIL | converged, check failed | at best | iterations | wall (s) |
|---|---|---|---|---|---|---|---|---|
| mpcc_opf | pounce-mpcc | 37 | 0 | 0 | 0 | 37 | 4986 | 1.2 |
| mpcc_opf | ipopt-nlp | 20 | 0 | 17 | 17 | 20 | 1563 | 1.0 |
| mpcc_opf | pounce-nlp | 20 | 0 | 17 | 17 | 20 | 1563 | 0.5 |
| mpcc_opf | ccopt-relax | 11 | 0 | 26 | 24 | 11 | 1913 | 0.1 |
| mpcc_opf | ccopt-penalty | 37 | 0 | 0 | 0 | 37 | 979 | 0.0 |
| capacity_equilibria | pounce-mpcc | 32 | 4 | 0 | 0 | 28 | 4750 | 1.1 |
| capacity_equilibria | ipopt-nlp | 28 | 8 | 0 | 0 | 24 | 1599 | 0.9 |
| capacity_equilibria | pounce-nlp | 28 | 8 | 0 | 0 | 24 | 1557 | 0.4 |
| capacity_equilibria | ccopt-relax | 24 | 12 | 0 | 0 | 20 | 1153 | 0.0 |
| capacity_equilibria | ccopt-penalty | 30 | 6 | 0 | 0 | 26 | 819 | 0.0 |
| mpcc_opf_transmission | pounce-mpcc | 59 | 0 | 0 | 0 | 58 | 51763 | 253.0 |
| mpcc_opf_transmission | ipopt-nlp | 7 | 0 | 52 | 51 | 7 | 4363 | 11.9 |
| mpcc_opf_transmission | pounce-nlp | 8 | 0 | 51 | 51 | 7 | 4122 | 31.5 |
| mpcc_opf_transmission | ccopt-relax | 0 | 0 | 58 | 36 | 0 | 100049 | 337.2 |
| mpcc_opf_transmission | ccopt-penalty | 24 | 0 | 34 | 0 | 23 | 38205 | 96.1 |
| relu_nn | pounce-mpcc | 32 | 10 | 0 | 0 | 29 | 22042 | 98.9 |
| relu_nn | ipopt-nlp | 23 | 19 | 0 | 0 | 14 | 10142 | 245.4 |
| relu_nn | pounce-nlp | 23 | 18 | 1 | 1 | 15 | 10349 | 238.2 |
| relu_nn | ccopt-relax | 27 | 12 | 3 | 3 | 23 | 1945 | 2.0 |
| relu_nn | ccopt-penalty | 27 | 12 | 3 | 0 | 23 | 10790 | 10.0 |

*answer*: feasible to the suite's gate (or the proven verdict on a
certified-infeasible case); *at best*: within 1e-6 relative of the best
objective any arm or reference reached at residual <= 1e-7. Sources and
licences: `$POUNCE_BENCH_DATA/SOURCES.md`.

---
*Generated by benchmark_report.py*