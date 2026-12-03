# Cold Startup of a Tray Unit as a Dynamic MPCC

Gate 3 of [gh#776](https://github.com/jkitchin/pounce/issues/776) is a
methanol-water batch column started from cold. Its trays go from dry to wet
and from subcooled to boiling, and the transcription must not change size
while they do. This page is the first step: the smallest unit with every one
of those mechanisms, a reboiler and one tray under a total condenser, at
total reflux. Here it is simulated, not yet optimized. The duty is fixed and
the transcription's solution is the trajectory, with every regime chosen by
its complementarity pairs. The model is in
`pounce.examples.startup_column` and accepts any number of trays; the tests
are in `python/tests/test_startup_column.py`.

The formulation follows Raghunathan, Diaz and Biegler,
["An MPEC formulation for dynamic optimization of distillation operations"](https://doi.org/10.1016/j.compchemeng.2004.03.015)
(2004): phase pairs on every stage, a weir pair on every tray, and trays that
start dry.

## The unit

A reboiler holds 10 mol of 40% methanol at 293.15 K. The tray above it is dry
and at the same temperature. The reboiler is heated at 30 kJ/min (500 W).
Every stage carries component holdups `N`, an internal energy `U` that counts
its metal, and Gate 1's flash rows and pairs at its own temperature:

```text
U = sum(N) [(1 - beta) h_L(x, T) + beta h_V(y, T)] + C (T - T_ref)
0 <= beta   _|_  1 - Sy >= 0
0 <= gamma  _|_  1 - Sx >= 0          gamma = 1 - beta
```

Vapor leaves a stage through a valve, `V = k_v beta sum(N)`, so the vapor
holdup has a residence time of `1 / k_v` (1 s). Liquid leaves the tray over
its weir only above a minimum holdup, as in Raghunathan et al.'s eq. 24-25.
Their pair of slacks `M+ _|_ M-` becomes one pair here:

```text
0 <= w  _|_  w^2 - (M_L - M_min) >= 0,        L = k_d w^3
```

Above the weir `w = sqrt(M_L - M_min)`, so `L = k_d (M_L - M_min)^1.5`, their
law; below it `w = 0`. The cube keeps `L` twice differentiable at the
threshold, where the 1.5 power is not. Vapor rising from the tray is
condensed and returned to it as liquid at 303 K.

Thermodynamics is modified Raoult's law at 1 atm, with NIST Antoine vapor
pressures and Wilson activity coefficients. Enthalpies are ideal-solution,
with constant heat capacities and the latent heat at Antoine's own normal
boiling points.

### Why the model keeps a vapor holdup

With no vapor holdup the vapor flow is the multiplier of the bubble-point
condition, so the model is index 2 while a stage boils and index 1 while it
is subcooled. Raghunathan et al. reduce the index by differentiating the
summation equation, and say that route is "unnecessarily difficult" for a
liquid-only stage approaching its bubble point. That is the cold tray's
entire startup. Their full model is index 1 because it keeps a vapor holdup
with a pressure-driven outflow. The valve law is the simplest such holdup,
and the no-holdup model is its limit `k_v -> infinity`.

### The dry tray

A composition needs a holdup (`z = N / sum(N)`), so the dry tray starts with
a trace of the charge, 1e-3 mol, 0.3% of its weir holdup. Raghunathan et al.
start theirs at zero holdup with the feed's composition. Changing the trace
tenfold either way moves the weir onset by at most 0.012 min and the tray's
boiling onset by at most 0.002 min, and leaves the final state unchanged.

## What happens

Nothing in the model schedules these events. The oracle (below) and the
MPCC both produce them:

| event | oracle [min] |
| --- | ---: |
| reboiler reaches its bubble point and boils | 5.153 |
| condensate on the tray reaches the weir; liquid falls back | 5.559 |
| tray reaches its bubble point; vapor reaches the condenser | 5.847 |

For 5 minutes the reboiler only heats, by sensible heat. Once it boils, its
vapor condenses on the cold tray. That heats the tray's metal and fills it
with a liquid of 72% methanol, nearly the vapor's composition. The tray
overflows before it is hot enough to boil. Within a minute of the tray
boiling, the unit is at steady total reflux: the tray holds 0.377 mol at
342.2 K and the reboiler boils at 349.2 K.

## Checking it without the MPCC

`simulate` integrates the same unit with SciPy (BDF, element by element). At
every step it takes each stage's temperature and phase split from an
**oracle**: the energy is solved for `T`, and the flash at `T` is a tie-line
calculation (a binary at fixed `T` and `P` has one tie line, whatever its
feed). The regime then comes from `beta` falling inside `(0, 1)` or outside
it. There is no complementarity anywhere in the oracle.

The MPCC is solved by `solve_startup` in three steps:

1. **Oracle guess.** The oracle trajectory is sampled at the collocation
   points.
2. **Feasible start.** `simulate_collocation` marches that guess to an exact
   solution of the transcription, element by element. It uses Newton with an
   active set: each pair holds whichever side it currently satisfies, and
   flips if the other side turns the wrong sign. This step is itself a
   simulation by the transcription's own equations, with regimes chosen by
   sign alone.
3. **POUNCE solve.** POUNCE solves the switch-aligned MPCC from that point,
   with the stage durations free.

That feasible start matters. From the oracle guess alone, POUNCE's initial
push of the variables away from their bounds turns `beta = 0` into a vapor
flow of several mol/min from a cold reboiler. The infeasibility starts at
115, and the run ended at the iteration limit, infeasible.

### The switch-aligned mesh

The mesh is the one of [the vented drum](dynamic-flash.md#the-switch-aligned-mesh).
Three mesh stages, (5, 4, 11) elements, with free durations summing to
10 min. Each element has one cross-complementarity pair per column stage,
`sum beta _|_ sum (1 - Sy)`, so each boiling onset sits on an element
boundary.

On a uniform mesh the transcription fails at the first onset, and the reason
is physical. The reboiler's onset is a near-step in the tray's inflow, from
zero to 0.6 mol/min within seconds. A polynomial through a step inside an
element dips, and the dip drives the dry tray's 1e-3 mol negative. The weir
has no cross pair. Its outflow `k_d w^3` is smooth enough across its
threshold, and its onset falls inside an element.

### Results

| elements | exit status | POUNCE iterations | reboiler onset [min] | tray onset [min] | max gap to oracle, N [mol] | U [kJ] |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 1 | 70 | 5.153259 | 5.846709 | 5.0e-4 | 0.032 |
| 40 | 0 | 11 | 5.153259 | 5.846712 | 1.9e-4 | 0.028 |
| 80 | 0 | 379 | 5.153259 | 5.846712 | 5.9e-4 | 0.033 |

* **The MPCC is the simulation.** Every solve ends feasible with
  every pair complementary, and both onsets land inside the oracle's
  0.002 min brackets. The regimes are the oracle's at every point. Each run
  has exactly two biactive points, the onsets.
* **Conservation.** Total moles stay at their initial value to 3e-10 through
  every regime.
* **The gap to the oracle is a boundary layer.** It does not shrink with
  refinement, and it is largest in the minute after the reboiler starts
  boiling. That is where the reboiler's vapor holdup fills, over its 1 s
  residence time, which is shorter than any element here. It then decays,
  to 3e-10 mol by 10 min.

  Two measurements support that. A tighter oracle (rtol 1e-12, step
  0.002 min) gives the same gap. With a 10 s residence time, which these
  meshes resolve, the gap converges: 1.9e-3 mol on 20 elements and 1.6e-4 on
  40. Resolving the 1 s layer would take elements shorter than a second at
  the onset.
* **The residence time is close to its limit.** Against a ten times shorter
  residence time (0.1 s), the oracle's onsets move by at most 0.016 min. The
  tray's final holdup moves by 0.012 mol, 3%, most of it the vapor holdup
  itself.
* **The energy is checked against the oracle's.** Radau collocation
  integrates `dU/dt` with the same weights a quadrature check would use, so
  the MPCC's own energy balance closes to rounding by construction and proves
  nothing. The independent check is `U` against the oracle's, 0.03 kJ out of
  a 176 kJ rise.

### What the certificate says here

With the duty fixed the objective is zero, so any feasible point is
stationary with zero multipliers. The class POUNCE reports, S on 20 elements
and `not_searched` above that, is therefore not evidence of anything here.

The same goes for the exit status. On 20 elements the primal settles to
1e-13 while the multipliers at the two biactive onsets run away, and POUNCE's
gh#884 check downgrades the exit to "Solved To Acceptable Level". It reports
the divergence correctly: MPCC multipliers need not exist at a biactive
point. Two runs of that solve took 70 and 147 iterations to reach the same
trajectory, so the iteration counts in the table are indicative.
It reads `not_searched` above 20 elements because the multiplier set is not
unique (the phase-balance rows repeat the active summation rows) and is too
large to search. For a simulation the evidence is feasibility plus
complementarity. Stationarity starts to matter once there is an objective.

## What is not done yet

* **An objective.** The duty is fixed. Gate 3 asks for a startup objective,
  such as time or energy to a product specification, and Raghunathan et al.
  maximize the product rate under a purity constraint. The duty is already a
  per-element variable, so the transcription takes an objective as it
  stands.
* **More trays.** `Column(n_trays=...)` builds them, but only one tray has
  been solved.
* **Validation against a published trajectory.** The reference model of the
  issue is Wang et al. (2003), methanol-water. This unit uses its system, not
  its column or its data.
