# Cold Startup of a Tray Column as a Dynamic MPCC

Gate 3 of [gh#776](https://github.com/jkitchin/pounce/issues/776) is a
methanol-water batch column started from cold. Its trays go from dry to wet
and from subcooled to boiling, and the transcription must not change size
while they do. This page builds that column in two steps, one tray and then
five, under a total condenser at total reflux, and checks each against an
independent simulation. It then poses two startup objectives, the least
reboiler heat and the most methanol drawn under a reflux policy, and
solves the second by three routes, Ipopt among them. The
model is in `pounce.examples.startup_column`; the tests are in
`python/tests/test_startup_column.py`.

The formulation follows Raghunathan, Diaz and Biegler,
["An MPEC formulation for dynamic optimization of distillation operations"](https://doi.org/10.1016/j.compchemeng.2004.03.015)
(2004): phase pairs on every stage, a weir pair on every tray, and trays that
start dry. The physical parameters follow Elgue, Prat, Cabassud, Le Lann and
Cezerac, "Dynamic models for start-up operations of batch distillation
columns with experimental validation" (Comput. Chem. Eng. 28:2735, 2004;
[HAL hal-03602711](https://hal.science/hal-03602711)), a methanol-water pilot column started cold at total reflux.

## The reference column

| quantity | value | source |
| --- | --- | --- |
| charge | 1760 mol (39 l), 18 mol% methanol, 27 C | Elgue et al., run 1 |
| column | 100 mm Oldershaw plates | Elgue et al. |
| VLE | NRTL, `A12 = -243.55`, `A21 = 872.81` cal/mol, `alpha = 0.2994` | Elgue et al., Table 2 (DECHEMA) |
| weir law | Francis: `M = (a / v) [h_w + 1.41 (L v / (sqrt(g) l_w))^(2/3)]` | Elgue et al., eq. 17 |
| weir height, length | 10 mm, 50 mm | estimated |
| glass heat capacity | 10 kJ/K (vessel), 0.2 kJ/K per plate | estimated |
| reboiler duty `Q_REF` | 160 kJ/min (2.7 kW) | chosen to match their 50 min heat-up |
| trays | 5 (theirs: 20) | reduced instance |

Elgue et al. give the diameter and not the weir, and they fit their wall
mass rather than tabulate it, so those are estimates. Their reboiler is a
thermosiphon heated by oil, not a fixed duty. `Q_REF` is the constant duty
that heats this charge to its 82.6 C bubble point in their measured time,
about 50 min (8024 kJ).

Against the 1 atm data usually tabulated for this system, the NRTL
parameters reproduce the vapor composition to 0.009 and the bubble point to
0.18 K. Taken in the wrong component order they give 0.032 and 1.9 K, which
is how the order was settled. Wilson, used before the anchoring, gave 0.007
and 0.6 K.

The Francis law, solved for the outflow, is the weir law here:

```text
L = k_d (M - M_min)^1.5,   M_min = a h_w / v,   k_d = 60 sqrt(g) l_w sqrt(v) / (1.41 a)^1.5
```

Both constants depend on composition through the liquid molar volume `v`.
At 18% methanol a tray holds 3.54 mol below its weir; at 95% it holds 1.98.

## The model

Every stage carries component holdups `N`, an internal energy `U` that
counts its glass, and Gate 1's flash rows and pairs at its own temperature:

```text
U = sum(N) [(1 - beta) h_L(x, T) + beta h_V(y, T)] + C (T - T_ref)
0 <= beta   _|_  1 - Sy >= 0
0 <= gamma  _|_  1 - Sx >= 0          gamma = 1 - beta
```

Vapor leaves a stage through a valve, `V = k_v beta sum(N)`, so the vapor
holdup has a residence time of `1 / k_v` (1 s). Liquid leaves a tray over
its weir only above `M_min`. Raghunathan et al.'s two slacks `M+ _|_ M-`
become one pair:

```text
0 <= w  _|_  w^2 - (M_L - M_min) >= 0,        L = k_d w^3
```

Above the weir `w = sqrt(M_L - M_min)`, so `L = k_d (M_L - M_min)^1.5`, the
Francis law; below it `w = 0`. The cube keeps `L` twice differentiable at
the threshold, where the 1.5 power is not. The top tray's vapor is condensed
and returned to it as liquid at 30 C.

Enthalpies are ideal-solution, with constant heat capacities and the latent
heat at Antoine's own normal boiling points. The heat of mixing, a few
hundred J/mol for this pair, is neglected.

### Why the model keeps a vapor holdup

With no vapor holdup the vapor flow is the multiplier of the bubble-point
condition, so the model is index 2 while a stage boils and index 1 while it
is subcooled. Raghunathan et al. reduce the index by differentiating the
summation equation, and say that route is "unnecessarily difficult" for a
liquid-only stage approaching its bubble point. That is a cold tray's
entire startup. Their full model is index 1 because it keeps a vapor holdup
with a pressure-driven outflow. The valve law is the simplest such holdup,
and the no-holdup model is its limit `k_v -> infinity`.

### The dry tray

A composition needs a holdup (`z = N / sum(N)`), so a dry tray starts with a
trace of the charge, 1e-3 mol, 0.03% of its weir holdup. Raghunathan et al.
start theirs at zero holdup with the feed's composition. The condensate
swamps the trace within seconds.

## What happens

Nothing in the model schedules these events. Under `Q_REF`, with five trays:

| event | oracle [min] |
| --- | ---: |
| reboiler reaches its bubble point and boils | 50.151 |
| trays 1 to 5 boil, bottom to top | 50.225, 50.299, 50.374, 50.449, 50.524 |
| top tray reaches its weir; liquid falls back | 51.18 |
| bottom tray reaches its weir | 53.67 |

For 50 minutes the reboiler only heats. Once it boils, its vapor condenses
on the cold glass of the tray above, which boils about 4.5 s later; the
boiling front climbs the five trays in 18 s. Only then do the trays fill. Reflux
fills the top tray first, and the weirs open from the top down over the next
2.5 min. At steady total reflux the top tray holds 98.6% methanol at
64.8 C and the bottom tray boils at 72.0 C.

That matches Elgue et al.'s column qualitatively: the boiling front reaches
the top before the plates fill, and their plates settle near 65 C at the top
with the bottom plate near 72 C. Their front climbs more slowly, about
0.3 min per plate against 0.075 here. A 20-plate column has more glass to
heat, and its wall mass is the estimate here.

With one tray the sequence is the same: the reboiler boils at 50.151, the
tray at 50.225, and its weir opens at 50.811.

## Checking it without the MPCC

`simulate` integrates the same column with SciPy (BDF, element by element).
At every step it takes each stage's temperature and phase split from an
**oracle**: the energy is solved for `T`, and the flash at `T` is a tie-line
calculation (a binary at fixed `T` and `P` has one tie line, whatever its
feed). The regime then comes from `beta` falling inside `(0, 1)` or outside
it. There is no complementarity anywhere in the oracle. `oracle_onsets`
event-locates each stage's boiling onset on that integration.

### The switch-aligned mesh

The mesh is the one of [the vented drum](dynamic-flash.md#the-switch-aligned-mesh).
Mesh stages have free durations summing to the horizon, and each element
carries one cross-complementarity pair per column stage,
`sum beta _|_ sum (1 - Sy)`, so each boiling onset sits on an element
boundary. The five-tray instance uses eight mesh stages, (3, 1, 1, 1, 1, 1,
22, 8) elements over 75 min: the heat-up, one element between consecutive
onsets, fine elements while the trays fill, and coarse ones to the end.

On a uniform mesh the transcription fails at the first onset, and the reason
is physical. The reboiler's onset is a near-step in the tray's inflow. A
polynomial through a step inside an element dips, and the dip drives the
dry tray's 1e-3 mol negative. The weir has no cross pair. Its outflow
`k_d w^3` is smooth enough across its threshold, and its onset falls inside
an element.

### An exact solution by marching

`simulate_collocation` solves the transcription element by element with
Newton and an active set. Each pair holds whichever side it currently
satisfies, and flips if the other side turns the wrong sign: a simulation by
the transcription's own equations, with regimes chosen by sign alone.

Given which stage boils at the end of each mesh stage, it also **locates the
events**. It holds that stage subcooled at every point of the mesh stage and
root-finds the mesh stage's duration so that the stage's incipient vapor
sums to one exactly at its end. The bubble point then falls on the boundary,
and every pair holds, cross pairs included. The result is an exact solution
of the aligned MPCC, not a relaxation of one.

Three numerical points were needed for five trays:

* The Newton step is solved in scaled rows and variables. Unscaled, a
  1760 mol reboiler beside a 1e-3 mol dry tray leaves the tray's composition
  in directions a least-squares solve truncates.
* A tray that heats through 45 K inside one element, condensing the vapor of
  the tray below, is out of Newton's reach from its starting state. The
  element is retried from the oracle's guess at its points.
* The trays boil 4.5 s apart, so the lower bound on an element's length is
  1e-5 of the horizon, not 1e-3.

### Results

| trays | elements | violation | complementarity | onset gap to oracle [min] | max gap, N [mol] | U [kJ] | mole drift |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 19 | 2.4e-11 | 2.1e-13 | 2.3e-4 | 0.012 | 0.15 | 2.2e-11 |
| 5 | 38 | 2.3e-10 | 1.7e-12 | 2.5e-4 | 0.013 | 0.13 | 4.5e-11 |

* **The MPCC is the simulation.** Every stage boils at one element boundary,
  within 15 ms of the oracle's onset, and the regimes are the oracle's at
  every point.
* **Conservation.** Total moles stay at their initial value to 5e-11 through
  every regime.
* **The end state is the oracle's**, to 8e-10 mol with one tray and 4e-7
  with five.
* **The gap to the oracle is a boundary layer.** It is largest just after
  the reboiler starts boiling, while its vapor holdup fills over its 1 s
  residence time, which is shorter than any element here. On the earlier
  10 mol instance a 10 s residence time, which those meshes resolved, made
  the gap converge under refinement (1.9e-3 mol on 20 elements, 1.6e-4 on
  40), and a ten times shorter one (0.1 s) moved the onsets by at most
  0.016 min.
* **The energy is checked against the oracle's.** Radau collocation
  integrates `dU/dt` with the same weights a quadrature check would use, so
  the MPCC's own energy balance closes to rounding by construction and
  proves nothing. The independent check is `U` against the oracle's,
  0.15 kJ out of an 8000 kJ rise.

POUNCE, started from the one-tray march with `complementarity_strategy=exact`,
returns status 0 with the class S certificate, violation 2.7e-11 and
complementarity 9.1e-9, in 394 iterations (546 s). With the duty fixed the
objective is zero, so that certificate is not evidence of anything here:
any feasible point is stationary with zero multipliers.

POUNCE also solves it without the march. From the oracle guess (60 min, 19
elements, `nlp_scaling_method=user-scaling`) with the default
`complementarity_strategy=both`, it returns status 0, class S, violation
7e-15 and complementarity 9.2e-9, with every onset at the oracle's. It takes
17 solves of its MPCC ladder and 7620 iterations (972 s). Without user
scaling the infeasibility at that guess starts at 5.6e5 and the first
relaxed solve wanders; with it, the ladder gets there. The march is still the
cheap route, and `solve_startup` takes it.

## The startup objective

`transcribe(..., energy_weight=1, top_purity=0.95)` frees the duty in every
element (`0 <= q <= 400` kJ/min) and minimizes the total reboiler heat
`sum h_k q_k`, with the top tray's liquid at least 95% methanol at the
horizon. An optional `q_weight` adds `sum h_k q_k^2` as a regularizer.

The oracle already says how much there is to gain. Run at a constant duty
until the top tray reaches 95%:

| duty [kJ/min] | spec reached [min] | total heat [kJ] | after the bubble point [kJ] |
| ---: | ---: | ---: | ---: |
| 80 | 112.1 | 8970 | 946 |
| 120 | 75.0 | 8995 | 971 |
| 160 | 56.4 | 9019 | 995 |
| 240 | 37.8 | 9063 | 1039 |
| 400 | 22.9 | 9143 | 1119 |

Of every total, 8024 kJ only heats the charge to its bubble point and is the
same at every duty: with no heat losses in the model, energy cannot be saved
there. What a duty profile can change is the heat spent after boiling
starts, and slower boiling spends less of it, 18% less at 80 kJ/min than at
400. With a 75 min deadline the best constant duty is about 120 kJ/min,
which meets the spec just at the deadline, 24 kJ (0.3%) below `Q_REF`.

The objective is therefore nearly flat in the duty, and its optimum sits on
the deadline.

### What the optimizer found: nothing it could keep

The oracle bounds what a duty profile can save. Heat at full duty to the
bubble point, then boil at a constant duty:

| boiling duty [kJ/min] | heat after the bubble point [kJ] |
| ---: | ---: |
| 80 | 945.9 |
| 40 | 917.3 |
| 20 | 900.5 |
| 10 | 890.4 (spec at 109 min, past the deadline) |

Each halving saves less, and within 75 min the floor is about 895 kJ after
the bubble point, about 8920 kJ in all. That is 50 kJ (0.5%) below the best
constant duty.

The free-duty optimization on five trays did not find a point that survives
the oracle:

* **On the coarse mesh** it reached about 800 kJ after the bubble point, 90
  kJ under the oracle's floor for any constant boiling duty. A time-varying
  duty cannot plausibly gain that much on a curve this flat.
* **On a finer mesh** it stopped at 8953 kJ, showing exactly 95.00% at the top.
  Re-run in the oracle under the same duty profile, the top tray reaches
  94.72% at 75 min, and the holdups differ by up to 0.28 mol. The optimizer
  boils late (about 120 kJ/min to 67 min, then 150 kJ/min), moves the free
  element lengths so that the coarse elements cover the fastest transient,
  and puts a sawtooth in the duty where the element length jumps. Those are
  features of the mesh, not of the column.

So the signal, about 50 kJ, is the size of the discretization error, about
20 kJ equivalent at the purity spec. Wall losses do not change that.
`Column(ua_reboiler=..., ua_tray=...)` adds them, and `LOSSY_UA` holds
estimates for this column (11 kJ/min from the reboiler at its bubble point,
7% of `Q_REF`). The oracle sweep with losses, 95% spec, 75 min:

| policy | heat [kJ] |
| --- | ---: |
| constant 120 kJ/min | 9486 (misses the deadline) |
| constant 160 kJ/min | 9380 |
| constant 240 kJ/min | 9300 |
| constant 400 kJ/min, the best constant | 9283 |
| idle cold, heat at 400, boil at 240 | 9222 |
| idle cold, heat at 400, boil at 160 | 9202 |
| idle cold, heat at 400, boil at 120 | 9203 |
| idle cold, heat at 400, boil at 40 | 9407 |

The best profile saves 83 kJ (0.9%) over the best constant duty. Heating
fast already avoids most of the losses, and idling cold costs nothing, so the
start time is not determined. With total reflux and only the duty to
control, this column has about 1% to optimize. The energy objective stays
in the code as a measured negative result.

## Reflux control

The lever that does move the product is the reflux.
`transcribe(..., reflux=(0, 1), product_weight=1, purity=spec)` adds a reflux
fraction `r_k` per element. The condenser returns `r V` and draws `(1 - r) V`
as distillate. The distillate's methanol and total are Radau quadratures of
the top vapor, so they add no states. The objective maximizes the methanol
drawn, and one row holds the cumulative distillate at `spec` or better.

The case run here is one tray, `Q_REF`, a 120 min horizon on stages
`(4, 1, 8, 12)`, and a 0.78 purity spec. The start is the simulation at a
constant `r = 0.8`, which draws 53 mol.

POUNCE returns status 0, class S (strongly stationary), with violation
2.7e-13 and complementarity 6.5e-14, after 5 solves and 7532 iterations
(about 540 s; two runs, identical). Its point draws 41.40 mol of methanol in
53.07 mol at the 0.78 spec. Re-run in the oracle under the same policy it
gives 41.397 mol in 53.074 at 0.78000. The policy:

* before the reboiler boils there is no vapor, and `r` has no effect;
* total reflux for the half minute while the tray fills to its weir;
* a one-element dip, then `r` near 0.81, rising slowly to 0.816.

The best constant reflux that meets the spec, from the oracle, is
`r = 0.8125` (0.812 gives 41.37 mol at 0.77991, 0.814 gives 40.95 at
0.78028), about 41.27 mol. The optimal policy gains 0.13 mol (0.3%) over
it, verified in the oracle. So the optimum is close to constant reflux, as
expected for a fixed purity on the cumulative product, and the gain is
real but small.

The answer depends on the solver's path. An earlier run, identical but for
a Hessian callback that differentiated forward over forward and agreed with
the current one to 1e-13, ended its first solve at a different point. It
then stopped at a relaxed point (products to 1e-6, 41.61 mol) that the
oracle puts just short of the spec, at 0.77955, and returned status 1,
uncertified: correct, but not an answer. Expect the same sensitivity on
this column's other instances.

## One problem, three routes

The reflux problem above is the demo: one tray, cold start, the tray going
dry to wet, and an optimum the oracle can check. It is solved here from the
marched `r = 0.8` simulation by three routes, each solver at its default
linear solver, `tol = 1e-8`, `max_iter = 3000`, user scaling
(`benchmarks/startup_column/`, case `P2-sim-r0.8`):

* **POUNCE with the pairs declared**, which picks the formulation itself;
* **POUNCE on the plain lifted NCP**: a slack `s = G(x)` per pair and the
  row `s·v <= 0`, the standard reformulation (Baumrucker, Renfro and
  Biegler 2008), written out by hand;
* **Ipopt 3.14.20 (conda-forge, MUMPS) on the same lifted NCP**, as an
  outside reference.

| route | status | iterations | time | methanol [mol] | oracle | stationarity |
| --- | --- | ---: | ---: | ---: | --- | --- |
| Ipopt, lifted NCP | success | 114 | 13 s | 41.400 | agrees (41.400 at 0.77999) | not classified |
| POUNCE, lifted NCP | success | 125 | 16 s | 41.400 | agrees | not classified |
| POUNCE, declared pairs, `complementarity_lift=yes` | success | 19285 | 1615 s | 41.398 | agrees (41.399 at 0.77999) | S, 66 biactive |
| POUNCE, declared pairs, default | acceptable | 25629 | 2123 s | 41.609 | rejects (purity 0.77955) | none |

The plain lifted NCP is the fast route, for either solver. POUNCE's
declared route adds the strongly stationary certificate, which the plain
NLP cannot give (every pair violates the constraint qualifications, so its
multipliers are not MPCC multipliers), but only with every pair lifted, and
at a hundred times the cost. At the default it does not answer.

Two POUNCE defects came out of this, both fixed:

* **The product rows were unscaled.** `MpccTnlp` fixed every product row's
  scale at 1. Under user scaling that leaves the product out of scale with
  the row it pairs. On the lifted NCP, with the product rows at their rows'
  factors the solve takes 125 iterations, with those factors halved or
  doubled 245 and 230, and at 1 it hits the iteration limit, in POUNCE and
  in Ipopt 3.14 alike, although the factors dropped lie only between 0.28
  and 1. A product row now takes `d_g[row]·d_x[var]`.
* **The cold exact solve never tried the inequality after a failure.** It
  solved `G·H = 0` and moved to `G·H <= 0` only if the equality was refused.
  On the lifted NCP the equality form fails (2910 iterations, violation
  0.022) where the inequality converges. The inequality now also runs after
  a failed equality. With every pair lifted it converges in 592 iterations,
  complementary to 1e-12.

Neither fixture corpus can reach the first fix: no MPCC fixture and none of
the 167 MacMPEC models carries scaling factors, so the fixture sweep diffs
empty and the two unit tests in `mpcc.rs` are the evidence for the scaled
branch. The second moves three `cc:` fixture lines (one more solve each,
same verdict and objective) and one MacMPEC model (`flp4-1`: the new
`<= 0` solve converges and its point wins, so the class S answer moves from
the Scholtes continuation to the exact product, objective 1.2e-11 to
1.6e-13, ladder iterations 551 to 698). The costs are recorded in
`dev-notes/known-limitations.md`.

What still fails is the default lifting. `complementarity_lift=auto` lifts
only rows with 8 or more Jacobian entries, and this column's paired rows
are narrower, so most pairs stay unlifted and the declared route ends at a
relaxed point. With `yes` it answers. Changing the default moves MacMPEC,
where `auto` was chosen, and needs its own measurement
(`dev-notes/known-limitations.md`).

An earlier comparison on this column against Ipopt 3.11.9 is withdrawn: it
did not scale Ipopt's product rows as its rows, and the fixed-protocol
comparison planned to replace it
(`dev-notes/startup-column-comparison-protocol.md`) was stopped in favour
of this one problem.

### The ladder fix this column prompted

The ladder sized each stage's iteration budget from the iterations spent so
far, counting solves that had failed. On this column a failed continuation
(2020 iterations) and exact finishes at the limit (3000 each) grew every
later budget, and a later stage that could not succeed spent that budget in
full. Budgets now count only the iterations of converged solves
(`mpcc_driver::converged_iterations`). Measured against the previous
driver, same starts:

| run | iterations before | after | answer |
| --- | ---: | ---: | --- |
| simulation, from the oracle guess | 13651 (1861 s) | 7620 (972 s) | unchanged, class S |
| reflux | 14292 (2597 s) | 9599 (1702 s) | unchanged relaxed point, status 1 |
| MacMPEC, 167 models | 76972 | 76804 | no status, objective or iteration count moved |
| fixture sweep, 306 lines | | | one line moved: `lbfgs cc:design_cent_3`, 9550 to 5383 ladder iterations, same answer |

The wall times ran with other jobs on the same machine; the iteration
counts are the comparison. In MacMPEC 60 models reach a budgeted stage after a failed solve; two moved
inside the ladder (`bem-milanc30-s` 1477 to 1341, `incid-set2c-8` 1431 to
1399 ladder iterations), with the same final answer.

## What is not done yet

* **The declared route at the default lifting.** See above. Also slow with
  `yes`: most of its iterations go to ladder stages that end at their
  iteration limit before the cold exact solve, which alone would answer.
* **Ten or twenty trays.** `Column(n_trays=...)` builds them; five have been
  solved. Each tray adds one onset and one short mesh stage.
* **A published trajectory.** The comparison with Elgue et al. is
  qualitative: the order of events and the steady temperatures. Their
  measured temperature curves would need their reboiler model and wall
  masses. Wang et al. (2003), the issue's other reference, could not be
  obtained in full.
