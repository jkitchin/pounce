# Running Solves

The `pounce` command-line driver solves built-in TNLPs and AMPL `.nl`
files. Its console output mirrors upstream `ipopt`'s banner,
per-iteration table, and final summary, so anyone used to reading
`ipopt` logs can read `pounce` logs unchanged.

## Basic usage

```sh
pounce problem.nl
pounce problem.nl print_level=8 max_iter=500 tol=1e-10
pounce problem.nl linear_solver=ma57            # with --features ma57
pounce problem.nl --options-file tuned.opt      # upstream-format options file
pounce problem.nl option_file_name=tuned.opt   # the Ipopt spelling; same thing
pounce problem.nl --no-options-file            # ignore ./pounce.opt, ./ipopt.opt
```

Trailing `KEY=VALUE` pairs follow the same syntax and semantics as the
upstream Ipopt CLI; they override values loaded from the options file.
With no options file named, `./pounce.opt` or `./ipopt.opt` is read if
present, as `ipopt` reads `./ipopt.opt`. See
[Solver Options](options.md).

## Built-in problems

```sh
pounce --list-problems
pounce --problem quadratic
pounce --problem rosenbrock
```

- `quadratic` — `min (x[0]-3)² + (x[1]-4)²` (unconstrained, optimum
  `(3, 4)`).
- `rosenbrock` — `min 100·(x[1]-x[0]²)² + (1-x[0])²` (unconstrained,
  optimum `(1, 1)`).
- `bounded-quadratic` — `quadratic` with box bounds `0 ≤ x ≤ 2`
  (optimum at the upper corner `(2, 2)`).
- `eq-quadratic` — `min x[0]² + x[1]²` s.t. `x[0] + x[1] = 1`
  (a single equality).
- `circle` — `min x[0]` s.t. `x[0]² + x[1]² = 1` (a nonlinear equality).
- `infeasible-eq` — two contradictory equalities (`x[0]+x[1]=1` and
  `=2`); exercises the infeasibility-detection path.

Run `pounce --list-problems` for the authoritative list.

Built-in problems have no `.nl` stub, so they only write a `.sol` file
when `--sol-output` is given explicitly.

## Degenerate / MPCC NLPs — the ℓ₁-exact penalty-barrier wrapper

If the complementarity is written as AMPL `complements` (or Pyomo `mpec`),
the `.nl` carries the pairs and POUNCE handles them itself — formulation,
fallbacks and a stationarity certificate — with nothing to set; see
[Complementarity Constraints](complementarity.md). The wrapper below is for
a model whose degeneracy is not declared: complementarity written by hand
as `G·H = 0`, or degenerate equalities.

For problems where the standard IPM thrashes in restoration because
LICQ fails at the iterate (degenerate equalities, MPCC-like
complementarity), enable the Thierry–Biegler ℓ₁-exact penalty-barrier
wrapper:

```sh
pounce problem.nl l1_exact_penalty_barrier=yes
```

The wrapper turns every equality row `c_i(x) = g_i` into a
slack-relaxed `c_i(x) − p_i + n_i = g_i` with `(p_i, n_i) ≥ 0`,
augments the objective by `ρ · Σ(p + n)`, and runs a
Byrd–Nocedal–Waltz outer loop that escalates `ρ` until the slacks
collapse (constraints satisfied) or saturate (locally infeasible
problem detected). The user-visible `(x*, λ*)` are reported in the
original variable space.

For everyday use, the simpler form is an auto-fallback:

```sh
pounce problem.nl l1_fallback_on_restoration_failure=yes
```

POUNCE first runs the standard solve. If it terminates in
`Restoration_Failed`, `Infeasible_Problem_Detected`,
`Solved_To_Acceptable_Level`, or `Maximum_Iterations_Exceeded`, or in
`Not_Enough_Degrees_Of_Freedom` with `overdetermined_fallback=no` (see
[below](#more-equations-than-variables)), the wrapper is invoked transparently
and the result is promoted to `Solve_Succeeded` only if the retry
succeeds. Otherwise the original status is preserved.

The tuning knobs are listed under [Solver Options](options.md).

### More equations than variables

The iteration cannot start on a model with more equality constraints than free
variables, and Ipopt stops there with `Not_Enough_Degrees_Of_Freedom`. The count
does not say the equations disagree, though: some may repeat others, or a
nonlinear system may be written with more of them than it needs. POUNCE tries
three things before it refuses, in this order:

1. drop the linear equations presolve can prove redundant;
2. solve with the ℓ₁ penalty above;
3. solve with each equality widened to a range of `5e-7` either side (relative
   to a right-hand side above 1, or half of `acceptable_tol` if that is less).

An answer counts only if it satisfies the equations as you wrote them. The third
step misses them by up to the width, so it usually ends in
`Solved_To_Acceptable_Level`. A `WARNING:` line, also in the JSON report's
`statistics.warnings`, names the step that answered.

If none of them gets there, the exit is `Not_Enough_Degrees_Of_Freedom` and
there is no answer to read. That does not mean the model is infeasible, only that
no local solve from this start found a point. The attempts take time, up to
`max_wall_time`, where the refusal alone was immediate.

`overdetermined_fallback=no` restores Ipopt's behavior, and so does
`second_opinion=off`. The fallback does not run when the solve feeds a
sensitivity or reduced-Hessian computation, under the debugger, or inside the
complementarity driver, which need the model's own equations.

## AMPL / Pyomo solver mode

AMPL drivers — and Pyomo's ASL interface — invoke a solver as
`solver problem.nl -AMPL`. Pass `-AMPL` to run `pounce` that way:

```sh
pounce problem.nl -AMPL
```

It changes nothing about the solve itself; it switches the process to
the AMPL exit-code contract (see below), so the driver reads the
termination from the `.sol` file rather than the exit status. The
[`pyomo-pounce`](pyomo.md) package builds on top of this mode.

### Dual sign conventions

Two different quantities are in play, and they differ by a sign. Getting
them confused is easy, so pounce names them differently:

| Surface | Quantity | Meaning |
|---|---|---|
| `.sol` dual block, Pyomo `model.dual` | **marginal** | `d obj / d b` — the shadow price |
| `mult_g` (Python API, JSON `solution.lambda`) | **Lagrange multiplier** | the `λ` of `L = f + λ'g − z_L(x−x_L) + z_U(x−x_U)` |

They are related by `marginal = −λ`. The `.sol` writer performs this
negation, so a `.sol` (and therefore Pyomo's `model.dual`) carries shadow
prices with the same sign Ipopt, glpk, CBC and CONOPT report. For
`min x₀²+x₁² s.t. x₀+x₁ = b` the optimum is `b²/2`, so a `.sol` written at
`b = 2` reports `+2`.

The Python API's `mult_g` keeps the Lagrange-multiplier convention, which
matches cyipopt and satisfies the stationarity identity above directly.
If you are comparing a `mult_g` against a `model.dual` for the same solve,
expect them to differ by a sign — that is by design, not a bug.

> Before v0.9.0 the `.sol` writer emitted the Lagrange multiplier without
> converting it, so every AMPL/Pyomo dual came back negated relative to
> every other solver ([#271](https://github.com/jkitchin/pounce/issues/271)).
> Objectives and primal solutions were never affected.

For a `maximize` model the JSON `solution.lambda`
is `σ·λ` with `σ = −1`: the multipliers of the internal minimization, flipped
into the model's declared sense, as the `.sol` writer already does (gh#959).
The [report schema](schema/solve-report-v1.md) carries the same note on the
`lambda` row.

## Exit codes

- `0` — `Solve_Succeeded`, `Solved_To_Acceptable_Level`, or
  `Feasible_Point_Found`. These are exactly the statuses whose
  [`solve_result_num`](solution-output.md#reading-solve_result_num) falls in
  the `0`–`99` solved band, and the two channels are held to that by a test:
  the exit code and the `.sol` a run writes can never disagree about whether
  the solve succeeded.
- non-zero — any other `ApplicationReturnStatus`.

In AMPL solver mode (`-AMPL`) the exit code instead follows the AMPL
contract: `0` for any solve that ran and produced a `.sol` file —
limit-reached, infeasible, even a failed solve — since the termination
is carried by the file's `solve_result_num`. Genuine startup failures
(unreadable `.nl`, bad option) still exit non-zero.

## Diagnostics & introspection

```sh
pounce --about                                   # version, build info, features, backends
pounce problem.nl --dump kkt:5-10 --dump iterate # dump per-iteration diagnostics
pounce problem.nl --dump kkt --dump-dir /tmp/d   # override the dump root
```

- `--about` — print version, build info, enabled features, and linear-solver
  backends, then exit.
- `--dump <cat>[:<spec>]` — write the diagnostic category to per-iteration
  files (JSONL). Wired categories are `kkt` and `iterate`; an optional
  `:<spec>` selects iterations (e.g. `kkt:5`, `kkt:2-10`, `iterate:all`).
- `--dump-dir <path>` — override the dump root (default
  `./pounce-dump-<timestamp>`).
- `--dump-format <fmt>` — dump format (default `jsonl`).

## Help

```sh
pounce --help
pounce --version          # also -v, -V
```
