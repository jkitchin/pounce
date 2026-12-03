# A Vented Flash Drum as a Dynamic MPCC

This is Gate 2 of [gh#776](https://github.com/jkitchin/pounce/issues/776).
[Gate 1](flash-mpcc.md) put one equilibrium stage at a fixed temperature into
complementarity form. Gate 2 puts the same stage inside a dynamic optimization:
the flash is solved at every collocation point of a simultaneous transcription,
vapor appears and disappears along the optimal trajectory, and the objective is
a real one.

The reusable implementation is `pounce.examples.dynamic_flash`.
`python/tests/test_dynamic_flash.py` checks the transcription without solving
it, and its `slow` tests solve the 12-element drum and check it against an
independent simulation and an energy balance.
`pounce.examples.dynamic_flash_discopt` and
`python/tests/test_dynamic_flash_discopt.py` cross-check a reduced version
against DiscOpt's global solves.

## The process

A drum at 10 bar holds 1 mol of equimolar ethane/n-butane liquid (Gate 1's
mixture, Peng-Robinson, `k_ij = 0`) at 250 K, 18.9 K below its bubble point. The
drum temperature `T(t)` is the control, moved at a bounded rate. Vapor that
forms is vented through a valve whose flow is proportional to the vapor held:

```text
dN_i/dt = -k_v N beta y_i          N = N_ethane + N_butane,  k_v = 10 /h
dT/dt   =  u                       |u| <= 60 K/h,  250 <= T <= 320 K
```

`beta`, `x` and `y` come from Gate 1's flash of the drum contents at every
instant, with Gate 1's rows and pairs unchanged:

```text
0 <= beta   _|_  1 - Sy >= 0
0 <= gamma  _|_  1 - Sx >= 0       gamma = 1 - beta
```

While the drum is subcooled, `beta = 0` and `y` is the incipient vapor of
Michelsen's stability test, so nothing is vented. Past the bubble point the
vapor pair releases, `beta > 0`, and venting begins. Venting strips ethane,
which raises the bubble point of what is left.

## The optimization

Within 2 h, strip the liquid to at most 25% ethane while losing as little
n-butane as possible, and finish all liquid with a stability margin:

```text
minimize    N_butane(0) - N_butane(t_f)  +  1e-7 * integral u^2 dt
subject to  N_ethane(t_f) <= 0.25 N(t_f)
            1 - Sy(t_f) >= 0.02
```

The trade is physical. A hotter drum boils faster, but at lower relative
volatility (`K_ethane / K_butane` falls from 14.9 at 270 K to 9.9 at 300 K;
for a binary at fixed pressure it depends on `T` alone in the two-phase
region), so more butane leaves with the ethane. The terminal margin forces the
drum to be cooled below the final liquid's bubble point, so vapor must first
appear and then disappear. The `u^2` term regularizes the control between the
switches. At the optimum it contributes 1.8e-4 mol-equivalent, about 0.4% of
the objective, so it is a small trade rather than a pure tie-break, and the
tables below report butane lost on its own.

### Why the temperature is the control

With `T` a state driven by the control, the flash rows determine
`beta, x, y, gamma` from `(N, T)` at every point, and the model is index 1.
With the heater duty as the control and an energy balance, the bubble-point
condition `Sy(N, T) = 1` would constrain the states only while boiling and the
vent flow would be index 2 on that arc. That version is deliberately left for
later. The duty this profile needs can be computed from it afterwards.

## The transcription

Radau IIA collocation, three points per element on a uniform mesh, with `u`
piecewise constant per element. Each point carries nine variables
`(N_ethane, N_butane, T, beta, x, y, gamma)` and ten rows (three collocation
rows, Gate 1's seven flash rows). Two terminal rows complete it. On 12 elements
that is 336 variables, 362 rows and 72 declared pairs.

Every nonlinear term sits at one collocation point, so the Jacobian is a
constant sparse part plus 10x9 point blocks, and the Lagrangian Hessian is
block diagonal in 9x9 blocks. Both are evaluated batched with JAX. The point
Hessian is forward-over-forward, for the accuracy reason
[Gate 1](flash-mpcc.md) records. The pairs are passed as
`Problem(..., complementarity=...)`, so POUNCE's driver picks the formulation
and certifies the point.

The start comes from `initial_guess`: the oracle flash at every collocation
point under a guessed heat-hold-cool profile, with the states marched by
explicit Euler. It costs one oracle flash per point (about 11 s on 12
elements) and puts every point on the correct side of the bubble point.
Finer meshes start from the coarser solution via `interpolate`.

### One fix this needed in the Peng-Robinson root

`phase_envelope.cubic_real_root` picked the liquid and vapor roots with
`jnp.min`/`jnp.max`. Their JVP divides by the count of entries equal to the
extremum. Under `jit(vmap(jacfwd(.)))`, XLA's fused recomputation of the three
roots matched none of them bitwise, giving a finite `Z` with a NaN derivative
at a few points of a batch that were each finite on their own. The first solve
of this model stopped at iteration 0 on it. The trigonometric roots are ordered
by construction (largest at `k = 0`, smallest at `k = 2`), so the root is now
picked by index. Values are bitwise unchanged (checked on 20,000 random
cubics), and the test file pins both the fix and a batch on which the old
selection fails.

## Results

Every mesh solves to `Solve_Succeeded` with an S-stationarity certificate and
no biactive pairs. Both terminal rows bind.

| elements | butane lost [mol] | vapor appears in [h] | vapor gone in [h] | accepted by |
| ---: | ---: | --- | --- | --- |
| 6 | 0.051518 | (0.215, 0.333] | (1.718, 1.882] | Scholtes continuation |
| 12 | 0.051059 | (0.274, 0.333] | (1.859, 1.941] | Scholtes continuation |
| 24 | 0.050873 | (0.304, 0.333] | (1.930, 1.970] | Scholtes continuation |
| 48 | 0.050786 | (0.298, 0.319] | (1.965, 1.985] | exact product |

The brackets are the collocation points on either side of the switch.

The heat-hold-cool start loses 0.089 mol. The optimal policy instead heats at
the rate limit to the bubble point, then raises `T` at about 19 K/h. That rate
is just fast enough to keep a small vapor fraction (`beta` falls from 0.047 to
0.023) as the remaining liquid's bubble point climbs. Near `t_f` it cools at
the rate limit to reach the stability margin.

### Checked against evidence the MPCC did not produce

* **Forward simulation with the oracle.** `simulate` integrates the drum
  under the optimal `T(t)` with SciPy (LSODA, element by element), taking
  `beta` and `y` from Gate 1's oracle flash: stability tests plus
  Rachford-Rice, with no complementarity anywhere. On 12 elements the final
  holdups agree to 4e-5 mol (ethane) and 2e-6 mol (butane). On 24 elements
  they agree to 9e-5 and 2e-5, and on 48 elements to 1.4e-5 and 5e-6. On
  6 elements the gap is 8e-4 mol of ethane: the coarse mesh's
  discretization error, not a disagreement about the physics. The 12-, 24- and 48-element simulations all end liquid, with
  `1 - Sy` between 0.0199 and 0.0203 and ethane fractions between 0.2499
  and 0.2500.
* **Switch times.** The oracle simulation's phase changes, located by
  bisection on its regime, fall inside the collocation intervals where the
  MPCC switches: 0.3148 h and 1.9238 h on 12 elements, 0.3148 h and
  1.9646 h on 24, and 0.3148 h and 1.9800 h on 48.
* **The appearance time is known exactly.** Nothing is vented before vapor
  forms, so the drum is still the feed and vapor first appears at the feed's
  bubble point, 268.8896 K (Gate 1). Heating at 60 K/h from 250 K reaches it
  at 0.3148 h, which every mesh brackets.
* **Component balance.** The holdup lost equals the vent flow integrated
  with the Radau weights, to 1e-12 mol.

### Convergence, and what it measures

On the uniform mesh the butane lost falls by 4.6e-4, 1.9e-4 and 0.9e-4 from 6
to 12, 24 and 48 elements: first order in the element length. An earlier
version of this page put that down to the switches falling inside elements.
**That was wrong, and is retracted.** The oracle simulation separates the two
effects. It integrates each mesh's optimal control without collocation, and
the controls really do lose 0.051057, 0.050895 and 0.050780 mol. Against
that, the collocation's own error in the butane lost is 2e-6 to 2e-5. So the
first-order decrease is the **control** converging: `u` is constant per
element, and a finer mesh is also a finer control. The state discretization is
an order of magnitude below it on every mesh. The switches inside elements do
cost accuracy, as the [switch-aligned mesh](#the-switch-aligned-mesh) below
measures, but not at the size of the objective's movement.

The problem also has more than one S-stationary point. Started from its own
certified 12-element optimum, a re-solve ended at another certified point
that loses 0.05110 mol instead of 0.05106.

## Heater duty and energy

The model has no energy balance: `T(t)` is the control. The duty that realizes
it follows afterwards, from the drum's open-system balance at constant pressure:

```text
dH/dt = Q - h_V F            H = N [(1 - beta) h_L(x) + beta h_V(y)],  F = k_v N beta
```

`dynamic_flash.duty` evaluates `Q = dH/dt + h_V F` at every collocation point.

* **Enthalpy.** Peng-Robinson: ideal-gas enthalpy from the Reid, Prausnitz
  and Poling heat capacities (4th ed., Appendix A), plus the residual
  enthalpy `-R T^2 sum_i w_i d(ln phi_i)/dT` from the same fugacity routine
  the flash uses. The reference is each component as an ideal gas at
  298.15 K. Components are conserved, so the reference cancels from every
  balance. That is also why the vented enthalpy below is negative: the vapor
  leaves below 298 K.
* **dH/dt.** The chain rule. The states move by the model. The flash
  variables move by implicit differentiation of the flash rows at
  `(N, T)`, holding whichever side of each pair is active
  (`dynamic_flash.point_rates`).

On 12 elements the duty is about 1.7-1.8 W per mol of charge while the
subcooled liquid is heated at 60 K/h. It steps to 6.7 W at the first point
with vapor, because the same heating rate now also boils. It falls to about
1 W through the slow stripping ramp, and is negative (-0.7 W) for the final
cool-down. The total heat put in is 9432 J per mol of charge: an enthalpy
rise of 10122 J and -690 J of enthalpy vented.

### Checks

* **The enthalpy model, on its own.** The residual enthalpy matches the
  closed-form Peng-Robinson departure function, with `da/dT` written out by
  hand, to 2e-14 relative. Pure ethane's latent heat at 10 bar
  (`T_sat = 241.06 K`) is 11900.77 J/mol from the enthalpy difference and
  from Clapeyron (`T dv dP_sat/dT`, using the PR saturation curve alone).
  The two agree to 2e-9.
* **The flash rates.** `point_rates` matches central differences of Gate 1's
  oracle flash along the same `(dN/dt, dT/dt)` to 1e-10. This holds at a
  two-phase point and at a subcooled one, where `beta` stays 0 and the
  incipient vapor moves.
* **Energy, element by element.** The Radau quadrature of the pointwise duty
  is compared with the change in `H` between element ends plus the enthalpy
  vented. In every element that holds no switch they agree, to 1.3e-4 J
  out of 9400 J on 12 elements, 1.4e-5 J on 24 and 6e-6 J on 48. In the two
  elements that contain a switch they do not:

  | elements | appearance element [J] | disappearance element [J] |
  | ---: | ---: | ---: |
  | 12 | 12 | 38 |
  | 24 | 175 | 52 |
  | 48 | 142 | 31 |

  That is up to 1.9% of the total. The duty genuinely jumps at a switch
  (latent heat turns on or off), and a 3-point rule cannot integrate a step
  inside an element. The error is bounded by `h` times the jump, but where
  the switch lands in its element sets the size, so it does not fall
  monotonically. The switch-aligned mesh removes it.
* **Energy against the oracle.** `oracle_energy` integrates the vented
  enthalpy alongside the oracle simulation and takes `H` from the oracle's
  own phase split. Its cumulative heat at every element end matches the
  MPCC's `H(t_k) - H(0) + vented`:

  | elements | total heat in [J] | oracle [J] | largest gap at an element end [J] |
  | ---: | ---: | ---: | ---: |
  | 12 | 9432.13 | 9431.77 | 0.59 |
  | 24 | 9426.49 | 9427.81 | 1.32 |
  | 48 | 9423.82 | 9423.56 | 0.26 |

  Each gap enters in an element holding a switch and then stays constant, so
  it is discretization error at the switch, not drift. The total heat
  converges with the mesh: successive differences are 5.6 J and 2.7 J.

The 6.7 W peak sits at a collocation point just past the bubble point, where
the true duty steps. Its size is set by the point, not by the process.

## The switch-aligned mesh

`transcribe(drum, n_elements, stages=(2, 9, 1))` makes the element lengths
variables. Elements within a stage stay equal, the stages sum to `t_f`, and
every element carries two cross-complementarity pairs over its three points
and its start point:

```text
0 <= sum beta   _|_  sum (1 - Sy) >= 0
0 <= sum gamma  _|_  sum (1 - Sx) >= 0
```

The first says an element is either free of vapor at every point or at the
vapor's stability bound at every point. So a phase change can only happen at
an element boundary, and the stage durations move to put one there. This is
the cross-complementarity of finite elements with switch detection (Baumrucker
and Biegler 2009; Nurkanovic, Sperl, Albrecht and Diehl 2024), applied to the
flash's own pairs. The pointwise pairs still decide which phases exist. The
point at each switch is biactive (`beta = 0` and `Sy = 1`), and POUNCE still
certifies S-stationarity with exactly those two biactive points. The uniform
mesh is the one-stage case of the same code.

Warm-started from the uniform solution, with stage durations only roughly at
the switches, the 12-element mesh moves its boundaries to 0.314828 h and
1.979930 h. The first is the bubble-point time, 0.31483 h, now located to the
integrator's accuracy instead of within an element.

| elements | butane lost [mol] | N(t_f) error vs oracle [mol] | heat in vs oracle [J] | worst element energy residual [J] |
| ---: | ---: | ---: | ---: | ---: |
| 12 uniform | 0.051059 | 4.3e-5 | 0.59 | 38 |
| 12 aligned | 0.051059 | 4.6e-6 | 0.19 | 0.005 |
| 24 uniform | 0.050873 | 9.2e-5 | 1.32 | 175 |
| 24 aligned | 0.050848 | 1.7e-7 | 0.020 | 0.0004 |
| 48 uniform | 0.050786 | 1.4e-5 | 0.26 | 142 |
| 48 aligned | 0.050843 | 1.8e-7 | 0.020 | 0.0004 |

What alignment buys is **accuracy, not objective**. The states match the
oracle 9 to 500 times more closely at the same element count, the cumulative
heat matches to 0.02 J of 9426 J on 24 elements, and the energy balance
closes in every element, including the ones on either side of a switch. On
the aligned mesh the point that closes a vapor-bearing element is biactive,
and its rate is taken one-sided, from the element it closes; without that
the balance missed by 11 J in that element.

The objective does not reliably improve. At 48 elements the element pairs
lose 0.050842 mol under the oracle, against 0.050780 for uniform. Each switch
only has to land on *some* element boundary, so which boundary is a local
choice, and the 48-element solve put
the appearance switch inside a long first stage: 8 elements of 0.157 h over
the start of the stripping ramp, where the uniform mesh has about 22 of
0.042 h.

`transcribe(..., stages, cross="stage")` removes that freedom. The two pairs
then sum over each *stage* (its points and the point before it), so a stage is
one regime throughout and a switch can only sit on a stage boundary. With
stages sized from the switch times, every element stays near nominal length:
`(8, 39, 1)` at 48 elements gives lengths of 0.039 to 0.043 h. The switches
land at the same times, and only the two switch points are biactive.

| elements | uniform | element pairs | stage pairs |
| ---: | ---: | ---: | ---: |
| 24 | 0.050895 | 0.050848 | 0.050884 |
| 48 | 0.050780 | 0.050842 | 0.050798 |

Each entry is butane lost in mol, from the oracle simulation under that
mesh's control; the uniform values are the ones in the convergence section.
The stage-pair solutions match the oracle's final holdups to 4.2e-7 mol (24
elements) and 1.2e-8 mol (48).

So stage pairs fix the lopsided mesh, but neither aligned mesh beats uniform
consistently: both do at 24 elements, and neither does at 48. None should be
expected to. The spread is at most 1e-4 mol
(0.2%), and it is not discretization error: every aligned mesh matches the
oracle to 4e-7 mol, and the uniform mesh's own objective error is 2e-6 to
2e-5 mol. What differs is where a piecewise-constant control may change, and
which local optimum the solve reaches. Element pairs at 24 elements found a
better one than stage pairs did. The objective is set by the control
parametrization; alignment buys the accuracy of the states, the switch times
and the energy balance.

## A DiscOpt cross-check on a reduced model

The certificate above is S-stationarity, a local statement, and the drum has
more than one S-stationary point. [DiscOpt](https://github.com/jkitchin/discopt)
can say more: it encodes each pair exactly, as a disjunction (`method="gdp"`)
or a special ordered set (`method="sos1"`), and certifies a global optimum by
spatial branch and bound. Global branch and bound through the Peng-Robinson
roots at every collocation point is out of reach, so the cross-check uses a
reduced model that both solvers see:

* **Thermodynamics.** `Drum(k_values=REDUCED_K)` replaces Peng-Robinson with
  composition-free K-values, `ln K_i = A_i - B_i / T`, fitted to the
  Peng-Robinson `y_i / x_i` along the 12-element optimum (within 0.7% and
  1.0% in K). It is a different model, not an approximation whose answers
  should match Peng-Robinson's. Its behavior is the same: vapor appears, the
  vent strips ethane, and the drum is cooled back below its bubble point.
  On 12 elements it loses 0.05110 mol of butane, against 0.05106.
* **Mesh.** Two or three uniform Radau elements.

`pounce.examples.dynamic_flash_discopt` builds the same transcription in
DiscOpt, row for row. It rewrites two families without changing the feasible
set: the phase balance multiplied through by `sum(N)`, and `y_i = K_i x_i` for
the log form. At POUNCE's solution DiscOpt's equality rows have a largest
residual of 5.0e-9, the same as POUNCE's own.

| case | DiscOpt | objective | bound | nodes | wall |
|---|---|---|---|---|---|
| 2 elements, control free, cold | GDP, certified | 0.0548024674 | 0.0548024146 | 239 | 1194 s |
| 2 elements, control free, cold | SOS1, time limit | 0.0548024692 | 0.0544712 | 36337 | 3600 s |
| 3 elements, control fixed, min | SOS1, certified | 0.0552740579 | 0.0552740214 | 447 | 177 s |
| 3 elements, control fixed, min | GDP, certified | 0.0552740586 | 0.0552740205 | 451 | 2097 s |
| 3 elements, control fixed, max | SOS1, not certified | 0.0552740586 | 0.0552742249 | 2093 | 878 s |
| 3 elements, control fixed, max | GDP, not certified | 0.0552740586 | 0.0552741652 | 2009 | 1218 s |
| 3 elements, control free, cold | SOS1, time limit | 0.0552740574 | 0.0076595 | 8089 | 3600 s |
| 3 elements, control free, warm | SOS1, time limit | 0.0552740568 | 0.0078630 | 5725 | 3600 s |
| 3 elements, control free, warm | GDP, time limit | 0.0552740568 | 0.0148520 | 30419 | 3600 s |

Wall times are from up to six runs sharing four cores, so they are
comparable between rows only roughly. The gap tolerances were 1e-6 relative and 1e-8
absolute. The POUNCE values are 0.0548024674 (2 elements) and 0.0552740586
(3 elements).

* **On two elements POUNCE's local point is the global optimum.** GDP
  certifies it with no warm start and the same control, `u = [46.53, 0.43]`
  K/h, and the same regime at every point (`LVVVLL`: liquid only, vapor at
  three points, liquid only).
* **On three elements, under POUNCE's control, the trajectory is pinned.**
  Both encodings certify the minimum over every trajectory the transcription
  admits, regimes free, at POUNCE's value and regimes (`LVVVVVVLL`). Both
  maximizations close their trees but stop short of the 1e-6 gap: DiscOpt's
  incumbent repair withdraws the certificate at a 3e-6 relative gap. Their
  upper bounds are still bounds, so no trajectory under that control loses
  more than 1.4e-7 mol beyond POUNCE's. This rules out a second regime
  sequence with a materially different objective. It is not a proof of
  uniqueness.
* **The failure boundary is three free controls.** With the control free on
  three elements, neither encoding certifies in an hour, cold or warm. The
  incumbent is POUNCE's point every time; the bound reaches 0.0077 to 0.0149
  against an optimum of 0.0553. Seeding the incumbent from POUNCE does not
  help, because the bound, not the incumbent, is what is missing. GDP did better than SOS1 with the control free (2
  elements) and worse with it fixed (3 elements), where it spent most of its
  time in the root LOA step.

The warm rows seed DiscOpt with POUNCE's point. Before
[jkitchin/discopt#2418](https://github.com/jkitchin/discopt/pull/2418), which
fixed [jkitchin/discopt#2417](https://github.com/jkitchin/discopt/issues/2417),
DiscOpt dropped that seed: its repair of the selector binaries ran out of
budget above about 16 pairs. The warm rows were run on DiscOpt `2363990`, which
includes the fix; the others on `bf153e9`.

`python/tests/test_dynamic_flash_discopt.py` checks the reduced model's
derivatives and flash, and that the DiscOpt model matches the transcription.
Its `slow` tests repeat the two certifications and the bound on the maximum;
they need DiscOpt and skip without it.

## What is not shown

* **A tray model.** This is one stage. A two-tray column adds vapor and
  liquid flows between stages and a second pair per tray.
* **A global certificate for the Peng-Robinson drum.** The cross-check
  certifies the reduced model on two and three elements. The Peng-Robinson
  drum on 12 or more elements remains a local result.
