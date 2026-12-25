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
long step does no harm because the linear model is exact. The quantity is the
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

## Result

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
