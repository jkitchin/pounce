# gh #1460: an inertia count that is right by chance

Follow-up to `issue-540-eigena2-inertia-noise.md`. Measured on x86_64, one
thread. "Before" is 42bbfd20 with FERAL 0.27.0, "after" is this change with
FERAL 0.28.1 and `merge_zero_fill` off, which has the same pivots.

## Problem

The gh#540 trust test looked at the pivot floor only when the negative count
was *wrong*. Near the solution of `eigena2` about 50 pivots are at rounding
level, so the count is noise, and it equals the expected 55 now and then. The
factor was then accepted with `δ_c = δ_x = 0`. Example (constraint order 8 of
the script in the issue): FERAL counts 55, LAPACK finds 40 on the dumped matrix,
and the step has length 14, right after one of length 2.5e-7. The line search
cuts it to nothing and the solve stops at the acceptable level.

Which runs meet this depends on rounding. Listing the same constraints in
another order is enough: 29 of 200 orders stop short, against 0 of 200 with
Ipopt 3.14.19 and MUMPS.

## Rule

If the count matches but the gh#540/gh#1003 test calls it noise, compute the
curvature of the step, `(dxᵀ(W + Σ_x + δ_x)dx + dsᵀ(Σ_s + δ_s)ds) / ‖(dx, ds)‖²`.
If its magnitude is below 1e-11, answer as for `Singular`. A step that runs off
along a direction the matrix does not determine has no curvature, and that is
the failure to catch. A step the Hessian does not act on (`W dx = 0`) is
accepted: in a linear program the only curvature comes from the barrier, and a
long step does no harm because the linear model is exact. A flat step is also
accepted when its barrier curvature `dxᵀ Σ_x dx + dsᵀ Σ_s ds` exceeds
`|dxᵀ W dx|` (gh #1462, below). The quantity is the
one `neg_curv_test_tol` tests (Zavala and Chiang 2014), and 1e-11 is the upper
end of the range recommended there.

Curvature of the steps at noise matches, before the change:

| runs | curvature |
|---|---|
| `eigena2`, 60 constraint orders, 58 of 61 steps | 7e-16 to 5e-13 |
| the other 3 | 3e+01 and up |
| `ssebnln`, exact Hessian | 1.5e-17 to 6e-12 |
| the 20 other legs of `tests/fixtures` that meet one (`deb7` on L-BFGS timed out) | 1.9e-6 and up |

## Rejected

- **Refuse every noise match.** Also solves all 200 orders, but most noise
  matches give a sound step. `square_flowsheet_resto` on the L-BFGS leg then
  needs six attempts and 14,339 iterations instead of one attempt and 314.
- **Refuse negative curvature as well**, which is the test `neg_curv_test_tol`
  makes. Same result on `eigena2`, and the fixture sweep barely shows a
  difference, but 7 tests fail. In `issue884_promotion_gate_reads_the_answer`
  the complementarity model ends at -1.2 instead of -13.0. The right inertia
  promises positive curvature along the constraints only, so a step that also
  moves toward them can have negative curvature and be sound.
- **Refuse steps in linear programs as well.** With `tol=1e-20 mu_min=1e-11`,
  `lp_afiro` had a step refused in every iteration from 24 on, and 3 tests that
  compare the convex and the NLP answer failed.
- **Try `δ_c` once and return to the first factor if the count stays noise.**
  No effect on `eigena2`: `δ_c` repairs the 45 lost constraint directions, but 9
  pivots of the reduced Hessian stay under the floor and need `δ_x`. Same cost
  on `square_flowsheet_resto`.

## The barrier exemption (gh #1462)

The rule first shipped without it, and the benchmark sweep on arm64 then showed
`brainpc2`, `ex9.1.8` and `ex9.1.10` stopping at the acceptable level where they
had solved. The refused steps are as flat as `eigena2`'s, so no value of the
tolerance separates them. Where the curvature comes from does:

| step refused (rule without the exemption) | `\|dxᵀWdx\|/‖·‖²` | barrier part |
|---|---|---|
| `eigena2`, 200 orders | 1e-15 to 2e-13 | 0 |
| `ex9.1.8`, first two iterations | 9e-17, 9e-16 | 3e-15, 4e-12 |
| `tap-09`, before any `δ_x` | 3e-23 to 5e-19 | 4e-16 to 7e-13 |
| `tap-15`, first iteration | 2e-19 | 5e-16 |

`Σ` is positive by construction. Where it outweighs the Hessian the curvature is
positive whatever the inertia count says, and it fixes the length of the step.
That is the argument that already exempted linear programs, which only held for
`W dx = 0` exactly. The lowered solve of a complementarity model with linear
rows misses that by the products of its pairs.

Strict solves on x86_64, over starts whose `bound_push` differs by a relative
1e-12. These are the MacMPEC models that met a refusal and finish in 60 s:

| model (starts) | no rule | rule without the exemption | with it |
|---|---:|---:|---:|
| `ex9.1.8` (40) | 37 | 26 | 40 |
| `ex9.1.10` (40) | 37 | 26 | 40 |
| `ex9.1.5` (40) | 25 | 25 | 23 |
| `ex9.2.2` (40) | 28 | 27 | 28 |
| `monteiro` (20) | 19 | 17 | 19 |
| `monteiroB` (20) | 16 | 20 | 18 |
| `tap-09` (12) | 11 | 8 | 11 |
| `tap-15` (24) | 14 | 14 | 13 |
| 8 others (320), same count for all three | 315 | 315 | 315 |
| all (556) | 502 | 478 | 507 |

Only `ex9.1.8` and `ex9.1.10` separate the columns. On the rest a single run says
nothing about the rule:

- `tap-15` was reported as a gain, from Acceptable in 423 iterations to Solved in
  76. The 24 starts show none.
- `siouxfls` is the reverse. It takes about 9 minutes, so it had three starts.
  Two met a refusal, and those solve without the exemption and stop at the
  acceptable level with it, at the same objective. The refused step is of the
  same kind as on `ex9.1.8` (barrier 5e-12, Hessian 9e-13) and comes at iteration
  972 of 4,900.
- `brainpc2` was not reproduced. In 13 starts on x86_64, from a Pyomo rewrite of
  the model, all solve without the exemption and one meets refusals: 21, the count seen on
  arm64. The barrier outweighs the Hessian in 18 of them, the first included.
  With the exemption that start stops at the acceptable level, as it does without
  the rule. The arm64 run still has to be repeated.

`eigena2` keeps its gain: over 1000 further orders all solve, in 27,188
iterations with and without the exemption. In the fixture sweep `ssebnln` returns
to 158 iterations, its count before the rule, and no other line of the old corpus
moves. The sweep described below is from before the exemption.

## Result (without the exemption)

| | before | after |
|---|---:|---:|
| 200 orders of the issue, not solved | 29 | 0 |
| 1000 other orders, not solved | 142 | 2 |
| 1000 starts moved by 1e-6, solved to tolerance | 524 | 564 |

Fixture sweep (`scripts/sweep-fixtures.sh`, 332 lines): one line moves,
`ssebnln` on the exact leg, from 158 to 154 iterations with the same status and
objective. It is also the only one that moves with `solver_selection=nlp`,
which sends the convex models through this code as well.

## Not settled

- The 2 orders that still stop short (13 and 509) meet no noise match. All 46
  factorizations accepted in each have the exact count, but the matrix is
  singular to rounding: smallest eigenvalue 2.8e-12, norm 540. The moved starts
  that were checked (8 failing runs) have exact counts too. Ipopt solves 70 of
  200 moved starts, POUNCE 108 before this change.
- Of the 1000 moved starts, 44 that stopped short now solve, and 4 that solved
  now stop at the acceptable level. Those 4 were not traced.
- The Schur and block factorizations (`schur.rs`, `block.rs`) do not classify a
  matching count, just as they do not certify a `Singular` (gh#981).
