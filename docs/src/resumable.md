# Resumable Solves and Batched Multistart

> **Prototype (gh#1284).** The API below may change before it is
> declared stable.

`pounce.ResumableSolver` turns the interior-point solve inside out. In
`Problem.solve`, the solver owns the loop and calls your functions. In a
resumable solve, the solver runs until it needs a value, hands you a
request saying what it needs and where, and waits. You compute the value
however you like and hand it back, and the solver continues.

That inversion is what makes three things possible:

* **Batched multistart.** Step many solves to their next request and
  answer all of them with one vectorized call, on a GPU, a neural
  surrogate, or a simulator with a batch API.
* **Pausing a solve.** A solve that is waiting for a value holds its
  whole state: iterate, multipliers, barrier parameter, filter,
  line-search and quasi-Newton memory. You can leave it and come back.
  `race_starts(resume="native")` uses this to continue promising starts
  instead of restarting them.
* **Evaluation you schedule yourself**, such as asynchronous or remote
  evaluation, or a cache shared across solves.

A solve answered this way is the same computation as `Problem.solve` on
the same model and options: the Python tests hold the two to bitwise
identical results, for exact Hessians and for L-BFGS.

## One solve

The loop is `step()` for the next request, then `provide()` for the
answer, until the request kind is `"done"`. This is HS071:

```python
import numpy as np
import pounce

def f(x): return x[0]*x[3]*(x[0] + x[1] + x[2]) + x[2]
def grad_f(x):
    return np.array([x[0]*x[3] + x[3]*(x[0] + x[1] + x[2]), x[0]*x[3],
                     x[0]*x[3] + 1.0, x[0]*(x[0] + x[1] + x[2])])
def g(x): return np.array([np.prod(x), np.dot(x, x)])
def jac_g(x):  # dense, row-major: the default structure
    return np.concatenate([[np.prod(x) / xi for xi in x], 2*x])

s = pounce.ResumableSolver(4, 2, x_l=[1]*4, x_u=[5]*4,
                           g_l=[25, 40], g_u=[1e19, 40],
                           options={"print_level": 0})
s.start(np.array([1.0, 5.0, 5.0, 1.0]))

answer = {"f": f, "grad_f": grad_f, "g": g, "jac_g": jac_g}
while (req := s.step()).kind != "done":
    s.provide(answer[req.kind](req.x))

x, info = s.result()
print(info["status_msg"], info["obj_val"], info["iter_count"])
# Solve_Succeeded 17.014017... 10
```

A request has a `kind` and the point `x` to evaluate at:

| `kind` | reply |
|---|---|
| `"f"` | the objective, a float |
| `"grad_f"` | the gradient, length `n` |
| `"g"` | the constraint values, length `m` |
| `"jac_g"` | the Jacobian values, in `jac_structure` order |
| `"hess"` | the Lagrangian Hessian values, in `hess_structure` order, for `req.obj_factor` and `req.lagrange` |
| `"iteration"` | `True` to continue, `False` to stop (only with `yield_iterations=True`) |
| `"done"` | none: call `result()` |

Reply `None` to an evaluation request to report that it failed at that
point. The solver treats it as a failed evaluation: in a line search,
it cuts the step back and tries again.

Without `hess_structure`, the solve uses L-BFGS and never asks for
`"hess"`, matching what `Problem.solve` does when there is no Hessian
callback. `result()` returns `(x, info)` with the `info` keys of
`Problem.solve` that apply here, plus `offer_hits`, described below.

Only the NLP arm is resumable: `solver_selection` is pinned to `"nlp"`,
and any other value is rejected when the solver is built.

## Watching and stopping at iteration boundaries

With `yield_iterations=True`, the solver also stops after every
iteration with an `"iteration"` request. `req.iteration` holds the
iteration counter, `restoration`, `obj_value`, `inf_pr`, `inf_du`, `mu`,
`alpha_pr` and `alpha_du`. Add `iterate_in_iterations=True` and it also
holds the live iterate as `req.iteration["iterate"]`: `x`, `obj_val`,
`g`, `mult_g`, `mult_x_L` and `mult_x_U`, at no extra evaluation
(`None` during restoration).

Replying `False` stops the solve with `User_Requested_Stop`:

```python
s = pounce.ResumableSolver(4, 2, x_l=[1]*4, x_u=[5]*4,
                           g_l=[25, 40], g_u=[1e19, 40],
                           options={"print_level": 0},
                           yield_iterations=True, iterate_in_iterations=True)
s.start(np.array([1.0, 5.0, 5.0, 1.0]))
while (req := s.step()).kind != "done":
    if req.kind == "iteration":
        it = req.iteration
        # Keep going until feasible, and for at least 5 iterations.
        s.provide(it["inf_pr"] > 1e-6 or it["iter"] < 5)
    else:
        s.provide(answer[req.kind](req.x))

x, info = s.result()
print(info["status_msg"], it["iter"], it["iterate"]["obj_val"])
# User_Requested_Stop 7 17.01402055...
```

Not answering is also allowed: a solve can sit at any request for as
long as you like, and you can step other solves in the meantime.

## Many solves, batched evaluations

`pounce.solve_lockstep(solvers, x0s, evaluate)` runs one solver per
start. Each round it steps every live solver to its next request, groups
the requests by kind and shape, and calls

```python
evaluate(kind, starts, X)
```

once per group. `starts` holds the indices of the solvers in the group
and `X` their points, one row each. Return one result per row: a float
for `"f"`, a 1-D array for the rest, or `None` for an evaluation that
failed at that point. For `"hess"`, `evaluate` also receives
`obj_factor` (shape `(k,)`) and `lagrange` (shape `(k, m)`) as keyword
arguments.

Each solver is still an independent solve with its own iterate,
barrier parameter, line search and stopping test, and ends exactly
where it ends when stepped alone. Only the evaluation is shared. Solvers
may differ in size, bounds and sparsity.

Here are 50 starts of a constrained Rosenbrock with a vectorized
objective:

```python
def ros(X):   return (1 - X[:, 0])**2 + 100*(X[:, 1] - X[:, 0]**2)**2
def ros_g(X): return np.stack([-2*(1 - X[:, 0]) - 400*X[:, 0]*(X[:, 1] - X[:, 0]**2),
                               200*(X[:, 1] - X[:, 0]**2)], axis=1)
def con(X):   return (X**2).sum(axis=1, keepdims=True)
def con_j(X): return 2*X

table = {"f": ros, "grad_f": ros_g, "g": con, "jac_g": con_j}

def evaluate(kind, starts, X):
    return table[kind](X)

x0s = np.random.default_rng(0).uniform(-1.5, 1.5, size=(50, 2))
solvers = [pounce.ResumableSolver(2, 1, x_l=[-2, -2], x_u=[2, 2],
                                  g_l=[0], g_u=[1.5],
                                  options={"print_level": 0})
           for _ in x0s]
results, stats = pounce.solve_lockstep(solvers, x0s, evaluate)
# results[i] is solver i's (x, info)
```

`stats` counts the `rounds`, the `calls` to `evaluate`, the `points`
requested per kind, and the `offer_hits`. Here the 50 solves made 1,100
`evaluate` calls for 10,762 requested points.

### Answering ahead with offers

The solver asks for values in pairs at the same point: `"f"` then `"g"`
at a trial point, `"grad_f"` then `"jac_g"` at an accepted one. If your
model computes several of them together, return a dict keyed by kind
instead of a single result. The requested kind is used as the answer,
and the others are *offered*: when a solver next needs one of them at
exactly that point, it takes the offered value instead of asking.

```python
def evaluate_all(kind, starts, X):
    return {k: fn(X) for k, fn in table.items()}
```

On the same 50 starts:

| | `evaluate` calls | points requested | offer hits |
|---|---|---|---|
| one kind per call | 1,100 | 10,762 | 0 |
| all four kinds per call | 216 | 3,370 | 7,392 |

Every solve reaches the same point either way: an offer changes which
values are requested, never the values the solver uses. An offer at a
different point is ignored, as is an offer the solver never needs. A
single solve takes offers through `ResumableSolver.offer(kind, x,
value)`, or through `provide(value, extras={kind: value, ...})`.

## Racing starts without restarting them

`pounce.race_starts(..., policy="halving")` runs a field of starts for a
few iterations, drops the worst, and gives the survivors more budget
(see [Initialization and Warm Starts](initialization.md)). By default a
survivor continues through a warm start: a fresh solve seeded with its
iterate, multipliers and barrier parameter. The filter, the line-search
state and the quasi-Newton memory are lost at every rung.

`resume="native"` holds each candidate as a paused resumable solve
instead, so a survivor continues the very solve it paused:

```python
best = pounce.race_starts(fun, starts, jac=jac, bounds=bounds,
                          constraints=cons, iters=20,
                          policy="halving", resume="native")
```

On the racing test suite in `python/tests/test_starts_racing.py`, all
three policies reach the same answers. Total calls to the user's
functions, including finishing the winner:

| model | `fixed` | halving, warm start | halving, native |
|---|---|---|---|
| `_hs71` | 1,843 | 1,396 | 1,201 |
| `_rastrigin_eq` | 855 | 855 | 714 |
| `_double_well` | 389 | 445 | 340 |
| total | 3,087 | 2,696 | 2,255 |

Native resume is the cheapest on every model, including `_double_well`,
where warm-start halving costs more than the fixed budget. Two
differences from warm-start halving:

* A paused candidate is ranked on the solver's own scaled `inf_pr` and
  `inf_du`, not an unscaled KKT check.
* `mu_strategy_fallback` is off: a solve that is re-run with another
  barrier strategy cannot be paused and resumed.

`race_starts` still evaluates each candidate separately; it does not yet
batch across candidates the way `solve_lockstep` does.

## Limits

* **One thread.** A resumable solve is pinned to the thread that
  created it. Interleaving solves on that thread is supported, and the
  GIL is released while a solve runs between requests.
* **Memory.** Each paused solve keeps about 0.8 MB of state.
* **Interleaving overhead.** Stepping many solves in turn costs more per
  step than stepping them one after another: measured on a 5-variable
  Rosenbrock, about 80 µs per step with 10 live solves and 250 µs with
  200, against 70 µs sequentially. This matters only when an
  evaluation is cheap; when it is expensive, batching dominates.
* **Platforms.** The coroutine library underneath supports x86 and
  x86-64 (Linux, macOS, Windows), and ARM64, ARM, RISC-V and LoongArch
  on Unix. Elsewhere, including WebAssembly (Pyodide), POWER, s390x and
  Windows on ARM, `pounce` still installs and works
  but leaves the resumable solve out: `ResumableSolver(...)` raises
  `NotImplementedError`, and so does `race_starts(..., resume="native")`.
  The Linux wheels are tested; the macOS and Windows wheels build but
  are not yet tested.

## From Rust

The Python class wraps the `pounce-resumable` crate (not yet published
to crates.io). `ResumableSolve::new(spec, config, pipeline)` takes a
`TnlpSpec` (sizes, bounds, starting point, sparsity), a
`ResumableConfig`, and a closure that runs the solve, normally
`StandardPipeline::run`. `advance(reply)` returns the next `Request`,
and `offer(kind, x, value)` answers ahead. The crate's
`tests/parity.rs` shows complete solves and holds them to bitwise
identical iterates with a direct solve of the same model.
