# Wide LPs: columns eliminated from the KKT (gh#1407)

## What changed

The convex HSDE factors one symmetric indefinite matrix per iteration, over
the columns and the rows together. With the bound rows already folded onto the
`(x, x)` diagonal (`dev-notes/kkt-bound-row-elimination.md`), an LP's `(x, x)`
block `H` is a positive diagonal, so its columns can be pivoted on exactly:

    S = C − B H⁻¹ Bᵀ

`S` has one row per constraint. On gh#1407's 800 × 100 000 set-partitioning
model that is 800 rows instead of 100 800. The code is
`crates/pounce-convex/src/kkt_reduce.rs`; the HSDE driver reaches it through
`KktFactor`, which holds either matrix.

What stays the same:

- **The step.** This is block elimination on the same matrix, and iterative
  refinement still measures its residual on the full KKT.
- **The inertia test.** Every eliminated pivot is checked to be positive, so by
  Haynsworth's formula `S` has all of the full matrix's negative eigenvalues.

`S` is factored as a dense matrix (a blocked, parallel Cholesky of `−S`) when
at least 40% of its lower triangle is nonzero and it has at most 4000 rows,
and by FERAL otherwise.

## Which columns stay

- One with an off-diagonal Hessian entry.
- One with only the regularization on its diagonal: a free column, or one
  whose bound rows were not folded. `1/H` would be about `1e10`.
- One much denser than the rest (over 40 entries and over 10 times the mean),
  which alone would fill `S`.

General inequality rows are rows of `S`, like equalities.

## When it is used

`qp_kkt_col_elim` (`QpOptions::kkt_col_elim`):

- `auto` (default): at least 2000 eliminated columns, at least 4 per row of the
  reduced matrix, and an estimated size no larger than the matrix it replaces
  (4 times as large when `S` will be dense, where an entry costs far less).
- `yes`: whenever a column can be eliminated.
- `no`: never. This factors what 0.23.0 factored.

Both `auto` and `yes` decline when forming `S` would take more than 64
products per nonzero of the matrix it replaces.

Never used with a second-order or PSD cone, in the direct driver
(`qp_hsde=no`), in the exponential/power-cone HSDE, or in the reusable
`QpFactorization`.

## Going back

`S` squares the conditioning of `B`, so it can break down where the full
matrix does not. On the first singular factor, wrong inertia or solve that
refinement cannot bring below `DYN_REG_RES_TOL`, the driver switches to the
full matrix at the same regularization, for the rest of the solve. Only then
does its regularization ladder start. The defect may belong to the reduction,
and every escalation biases the step.

## Evidence

- `kkt_reduce::tests`: each kind of column kept or eliminated, dense and sparse
  `S`, inequality rows, each reason to decline, refused pivots, the Cholesky
  across its block sizes, a solve carried to the end by the reduction, one that
  goes back, and that the default engages on a wide model and not a narrow one.
- `pounce-cli/tests/issue_1407_wide_lp_column_elimination.rs`: a 60 × 3000
  model under all three settings, against the HiGHS optimum.
- Fixture sweep, both legs, against `main` at `1d0a07c4`, before that model
  joined the corpus: `auto` and `no` diff empty. For `auto` that says only that
  no other fixture is wide enough to reach it.
- The same sweep with `yes`: 7 of 162 fixtures move, alike on both legs. No
  status or engine changes.
  - `convex_qp_powell20_n2000`: 28 → 25 iterations.
  - `feasible_x0_extreme_row`, `feasible_x0_sentinel_bound`: 26 → 28.
  - `lp_etamacro`: 30 → 31.
  - `scaled_feasible_b`: 35 → 40.
  - `convex_qp_sens`, `issue745_netlib_problem`: same iterations; the objective
    moves by less than `1e-17` on optima of about `4e-29` and `-1e-9`.
- `benchmarks/qp` (138), `benchmarks/lp` (23) and `benchmarks/lpopt` (1), one
  thread per solve and 10 solves at a time on a shared machine, so the times
  are rough:
  - `auto` engages on four models. The objective of the other 158 is
    unchanged to the last bit.
    - `BOYD1`: 50 → 49 iterations, 75.9 → 13.7 s.
    - `HUESTIS`: 43 → 44 iterations, 2.3 → 0.15 s.
    - `HUES-MOD`: same iterations, 2.5 → 0.16 s.
    - `QSCSD8`: same iterations, 0.44 → 0.39 s.
  - Statuses are the same in all 162 (159 solved, `BOYD2` over the 100 s limit
    before and after, `model8` and `iprob` infeasible). Objectives agree to
    `3e-13` relative.
  - `yes` also changes no status. It moves 10 models by one to three iterations,
    except `POWELL20` (27 → 39) and `STADAT1` (35 → 27). That is why `auto`
    asks for a wide model.

gh#1407's models, `main` at `1d0a07c4` against this change and the presolve
change below:

Three runs each through the CLI on a 14-core Apple laptop, best time shown;
the spread was under 6%. HiGHS 1.16.0 is IPX without crossover, run alternately
with the final build. The `main` times are from an earlier session on the same
machine. Every pounce build takes the same iterations and agrees on the
objective to `1e-13` or better.

- 800 × 20 000: 1.02 → 0.37 s, HiGHS 0.44 s.
- 800 × 100 000: 5.17 → 1.72 s, HiGHS 1.81 s.
- 200 × 250 000: 9.07 → 3.49 s, HiGHS 3.45 s.
- 800 × 250 000: 14.09 → 3.62 s, HiGHS 6.59 s.

## Presolve

The column elimination alone left 200 × 250 000 at 6.36 s, against 2.2 s with
`qp_presolve=no`. Its rows are thousands of entries long, the fixpoint runs
about 30 rounds that only narrow boxes, and two passes did work in every round
that such a round cannot make worthwhile. Both fixes leave the reduction
unchanged: the reduced solves return bit-identical solutions on all four models.

- **`linear_eq_plan::build_plan`** merged each row's terms by searching the
  terms so far, which is quadratic in the row length. `add_term` now remembers
  where each variable was put. The NLP presolve uses the same planner.
- **`implied_free_once`** regrouped every row and column to learn that no entry
  could be a pivot. The tests that decide this (row length, pivot size,
  Markowitz count, absence from `P`) do not read the box, so after such an
  answer the pass is skipped until something other than a box changes. An
  answer of "possible pivots, none implied free yet" is not skipped, because a
  narrower box can change it.

`linear_eq_plan::tests::add_term_matches_a_linear_search` and
`presolve::substitution_skip_tests` compare each with the old behaviour.

## What is left

On 200 × 250 000 presolve still takes about a third of the solve, with no
single dominant cost: the rounds themselves (`presolve_once`), then the
matrix-vector products of iterative refinement.
