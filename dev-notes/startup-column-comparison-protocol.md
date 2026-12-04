# Startup column: POUNCE vs Ipopt, comparison protocol

Status: **approved 2026-12-04, then stopped the same day** after the first
40 of 96 cells, in favour of one demo problem solved three ways
(`docs/src/startup-column.md`, "One problem, three routes"). Gate 3 of
gh#776 asks for a validated case and an honest account of POUNCE's own
routes, not a contest with Ipopt. The harness in `benchmarks/startup_column/`
is kept; the success test's bound tolerance was made relative 1e-8 (both
solvers relax bounds by that much by default), and its P1 holdup check is
suspect (a class S point with onsets within 0.0007 min of the oracle's read
1.6 mol off) and was not used. Kept as written below for the record. Written before any
run, so that the starts, settings and success test are fixed before the
results are seen. Everything measured on the column before this protocol
(`docs/src/startup-column.md`, "POUNCE against Ipopt") is preliminary: Ipopt
3.11.9, no penalty formulation, and a model, mesh and starts chosen while
watching POUNCE. That comparison is superseded by this one.

## The claim under test

With the complementarity pairs declared and nothing else, POUNCE reaches
exactly complementary solutions of the column's simulation and reflux
problems, confirmed by an independent simulation, **at least as often as
Ipopt 3.14 with the standard MPCC reformulations an expert would use**,
and labels each answer with its stationarity class.

What would refute it: an Ipopt formulation that reaches verified solutions
on more starts than POUNCE, on either problem. What would weaken it to
parity: a formulation that matches POUNCE's count. Both are reported as
found.

## Frozen inputs

- **Code.** POUNCE at the commit that adds the harness (recorded in the
  results), with no driver change after this protocol is approved. The
  model is `pounce.examples.startup_column` as of that commit, unchanged
  for the duration.
- **Column.** `Column(n_trays=...)`, Elgue et al. anchoring as documented,
  lossless (`ua_reboiler = ua_tray = 0`), duty `Q_REF`.
- **Scaling.** `Transcription.scaling()` constraint scales, passed to both
  solvers as user scaling (`nlp_scaling_method = user-scaling`). No
  variable scaling.

## Problems and starts

Each start is built by a function in the harness from the frozen model,
seeded where random; no start is chosen after a run.

**P1, startup simulation** (duty fixed, objective zero, the MPCC is the
simulation).

| case | trays | horizon | mesh (stage element counts) | starts |
| --- | ---: | ---: | --- | --- |
| P1a | 1 | 60 min | (4, 1, 8, 6), 19 elements | oracle guess; oracle guess with 5% multiplicative lognormal noise on every variable with a nonnegative lower bound (clipped to bounds), seeds 1-4 |
| P1b | 5 | 75 min | (3, 1, 1, 1, 1, 1, 22, 8), 38 elements, as in the docs | oracle guess |

The oracle guess is `initial_guess` on the transcription with its element
lengths pinned to the oracle's onsets plus a split (52 min for P1a, 56 min
for P1b, the values used for the documented results): mesh stage durations
`diff([0, onsets..., split, horizon])`. States come from the independent
simulation, not from a solve, and are not complementary on the
transcription. The solved problem has the lengths free.

**P2, reflux optimization.** One tray, 120 min, stages (4, 1, 8, 12),
`reflux = (0, 1)`, `product_weight = 1`, `purity = 0.78`.

| starts | |
| --- | --- |
| simulated, `r0` in {0.7, 0.8, 0.9} | the collocation march at constant reflux `r0`: feasible and complementary |
| oracle guess, `r0` in {0.7, 0.8, 0.9} | `initial_guess(reflux=r0)` without the march: infeasible |

Mesh stage durations as for P1, with the split at 60 min.

Six starts. The 0.78 spec and the mesh are the ones already used; they are
not re-chosen.

## Solvers

Where: the Mac mini that holds the reference Ipopt build
(`benchmarks/ipopt_ma57.provenance.json`), BLAS threads pinned to 1, at most
three jobs at once.

Shared options for every run: `tol = 1e-8`, `max_iter = 3000`,
`max_wall_time = 3600` s, `linear_solver = ma57` (the same HSL library for
both solvers), user scaling as above, every other option at the solver's
default (so `mu_strategy = monotone` for both; the preliminary runs used
`adaptive`).

Secondary, reported separately and not used for the decision: each solver
at its own default linear solver (POUNCE `feral`, Ipopt MUMPS if the build
has it), on the P2 starts only.

**POUNCE**: the transcription with `complementarity` declared, default
`complementarity_strategy` and lifting.

**Ipopt 3.14.20** (the reference build at `ref/Ipopt/install-ma57`, through
cyipopt built against it; versions recorded).
The same transcription, each pair `(G(x), v)` reformulated with a slack
`s = G(x)`, `s >= 0`, for every pair: the standard practice
(Baumrucker, Renfro and Biegler 2008), and the reformulation POUNCE applies
itself to wide rows. Formulations, all fixed here:

| id | formulation | settings |
| --- | --- | --- |
| I-NCP | `s·v <= 0` | one solve |
| I-REG | Scholtes, `s·v <= eps` | `eps` = 1e-1 down to 1e-8 by 10x, each solve warm from the last (`warm_start_init_point = yes`); the 1e-8 point is evaluated |
| I-PEN | penalty, `f + rho·Σ s·v` | `rho` in {1, 10, 100, 1000}, each cold from the start; best verified of the four counts |
| I-PEN-inc | penalty, increasing | `rho` = 1, 10, ..., up to 1e6, warm, stopping once complementarity <= 1e-8 |

That is seven Ipopt solve sequences per start (I-NCP 1, I-REG 1, I-PEN 4, I-PEN-inc 1). No setting is changed per
start or per problem after this protocol is approved.

## Success test

Applied identically to every returned point, whatever status the solver
reported:

1. **Feasible.** Scaled constraint violation <= 1e-6 and bounds held, on the
   original transcription (slacks removed).
2. **Exactly complementary.** `max |G·v|` <= 1e-8 over every declared pair.
3. **Confirmed by the oracle.**
   - P1: every boiling onset within 0.01 min of the oracle's, and the final
     holdups within 1e-3 mol.
   - P2: the oracle re-run under the returned reflux policy and element
     lengths reaches purity >= 0.78 - 1e-4, and its methanol agrees with
     the transcription's to 0.05 mol.

Each run is classed **verified** (all three), **false success** (the solver
reported success and the test fails) or **failed**. For P2 the verified
objective is recorded; two verified answers within 1e-3 relative are the
same optimum.

## What is recorded and reported

Per run: solver, formulation, problem, start, status, class, objective,
violation, complementarity, iterations, wall time, POUNCE certificate class,
the oracle-check numbers. Every run is reported, POUNCE failures included.
Wall times are indicative (shared host, up to three jobs at once);
iterations and outcomes are the comparison.

Summary table: verified / false success / failed per solver and
formulation, per problem.

## Decision rules, fixed in advance

- POUNCE verified on more starts than every Ipopt formulation, on a
  problem: "POUNCE solves it where the standard reformulations do not",
  for that problem.
- An Ipopt formulation matches POUNCE's count: "POUNCE matches the best
  expert reformulation from a plain declaration, and certifies the
  answer". No "better" claim.
- An Ipopt formulation beats POUNCE: that is the result, and it goes in
  the docs.
- A false success counts against the solver that reported it, in the text,
  separately from the count.

## Deviations

Any change after approval (a start that cannot be built, an Ipopt build
that fails, a setting found to be wrong) is recorded below as a dated
amendment with its reason, before the affected runs are repeated. Results
from runs before an amendment are kept and reported.

## Out of scope, and why

- **The energy objective.** Measured flat to about 1% with or without wall
  losses, and the optimizer's points failed the oracle; not a useful test.
- **MacMPEC against Ipopt 3.14.** The recognized benchmark for the general
  claim. Running Ipopt on its `complements` models needs a reformulation
  step not built here. Whether that can be done fairly is to be scoped
  separately and reported before it is run; POUNCE's own MacMPEC result is
  in `benchmarks/macmpec/README.md`.

## Amendments

None.
