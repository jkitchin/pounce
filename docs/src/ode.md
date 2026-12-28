# ODE / DAE Initial Value Problems

`pounce.ode.solve_ivp` integrates stiff initial value problems

```text
M y' = f(t, y),    y(t0) = y0
```

as a **drop-in** for [`scipy.integrate.solve_ivp`][scipy-ivp] with the
implicit `Radau` method. It implements the 3-stage **Radau IIA** collocation
scheme (order 5, L-stable) — the same method SciPy's `Radau` uses, and the
classic `RADAU5` of Hairer & Wanner. Each step's coupled stage system is
solved by a simplified Newton iteration whose Jacobian is factored with
[FERAL][feral]'s sparse LU.

Two things set it apart from SciPy:

* **Mass matrix / DAEs.** Pass `mass=M` to integrate `M y' = f`. When `M` is
  **singular** this is an **index-1 differential-algebraic equation** —
  something `scipy.integrate.solve_ivp` cannot do at all.
* **Differentiability.** `pounce.jax.odeint` and `pounce.torch.odeint`
  integrate on a fixed mesh and return the trajectory differentiably with
  respect to the ODE parameters **and** the initial condition, via the
  implicit-function theorem on the collocation system (no per-step adjoint,
  no unrolled tape).

`solve_ivp` only implements `method="Radau"` — the implicit, stiff/DAE
capable method that is pounce's niche. For non-stiff explicit integration,
SciPy or [diffrax][diffrax] are the right tools, and `solve_ivp` raises for
those methods rather than silently substituting.

[scipy-ivp]: https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html
[feral]: https://github.com/jkitchin/feral
[diffrax]: https://github.com/patrick-kidger/diffrax

> A SciPy speed/accuracy comparison, a DAE example, and a differentiability
> demo are in `python/examples/ode_scipy_compare.py`.

## Drop-in stiff solve

```python
import numpy as np
import pounce.ode as po

# Van der Pol, mu = 1000 (very stiff)
mu = 1000.0
def f(t, y):
    return [y[1], mu * (1 - y[0]**2) * y[1] - y[0]]

res = po.solve_ivp(f, (0.0, 3000.0), [2.0, 0.0],
                   method="Radau", rtol=1e-6, atol=1e-8, dense_output=True)

print(res.t.shape, res.y.shape)   # (nsteps,) (2, nsteps)
ys = res.sol(np.linspace(0, 3000, 1000))   # continuous extension
```

The call signature and the returned object match SciPy: `res.t`, `res.y`
`(n, n_points)`, `res.sol` (when `dense_output=True`), `res.nfev` /
`res.njev` / `res.nlu`, `res.status` / `res.message` / `res.success`. The
result is also dict-subscriptable like SciPy's `Bunch`, so `res["y"]` and
`"success" in res` work too.

Provide an analytic Jacobian with `jac=...` (else it is estimated by JAX
autodiff or finite differences), and the usual `t_eval`, `args`,
`first_step`, `max_step`, `rtol`, `atol` controls. As in SciPy, `jac` may be a
constant dense or `scipy.sparse` matrix, or a callable returning either.

A sparse `jac` (or a sparse `mass=`) keeps the per-step linear algebra sparse:
the stage and error systems are factored with SuperLU instead of being
densified. That is the case to use for method-of-lines PDEs, where the
Jacobian is banded:

```python
import numpy as np, scipy.sparse as sp
import pounce.ode as po

n = 1500
dx = 1 / (n + 1)
L = sp.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(n, n), format="csc") / dx**2
y0 = np.sin(np.pi * np.linspace(dx, 1 - dx, n))
res = po.solve_ivp(lambda t, y: L @ y, (0, 0.1), y0, jac=L)
```

Passing `L.toarray()` instead gives the same answer one to two orders of
magnitude more slowly at this size.

## Index-1 DAE via a mass matrix

A singular mass matrix turns the same solver into a DAE integrator. Robertson
kinetics, written with the conservation law as an algebraic constraint:

```python
import numpy as np
import pounce.ode as po

k1, k2, k3 = 0.04, 3e7, 1e4
def f(t, y):
    return [-k1*y[0] + k3*y[1]*y[2],
             k1*y[0] - k3*y[1]*y[2] - k2*y[1]**2,
             y[0] + y[1] + y[2] - 1.0]      # 0 = ...  (algebraic)

M = np.diag([1.0, 1.0, 0.0])                # third equation is algebraic
res = po.solve_ivp(f, (0, 1e4), [1.0, 0.0, 0.0], mass=M,
                   rtol=1e-6, atol=1e-8)
```

The algebraic constraint is satisfied to round-off at every accepted step.

### Inconsistent initial conditions

The algebraic components of `y0` are **determined** by the differential ones,
so passing a rough guess for them is the normal case. When `M` is singular,
`solve_ivp` projects `y0` onto the algebraic manifold `0 = f` before
integrating — the same `IDA_YA_YDP_INIT` projection `solve_dae` uses — so
`res.y[:, 0]` is always a state the model admits:

```python
# 0 = y1 - y0**2  =>  a consistent IC with y0 = 1 needs y1 = 1. Pass y1 = 5.
f = lambda t, y: [-y[0], y[1] - y[0] ** 2]
M = np.diag([1.0, 0.0])
r = po.solve_ivp(f, (0.0, 2.0), [1.0, 5.0], mass=M)
print(r.y[:, 0])                 # [1. 1.]  — projected onto the manifold
```

Pass `consistent="assume"` to opt out and use `y0` verbatim (the old
behavior) when you know it is already consistent and rely on `res.y[:, 0]`
echoing your input. `consistent` is ignored for a non-singular `mass` (a plain
ODE has no manifold to project onto).

### On-manifold output points

Radau IIA is stiffly accurate, so the constraint holds exactly at the solver's
own accepted steps — but the dense-output polynomial only *interpolates* it
between them. For a **linear** conservation law (mass, atom, charge, or site
balance, `sum(x) = 1`) the interpolant satisfies the constraint exactly, so
there is nothing to fix. For a **nonlinear** algebraic constraint the
interpolated residual is small but nonzero. Pass `project_output=True` to
Newton-polish the algebraic components of every requested output point
(`res.sol(t)` and `res.y` at `t_eval`) back onto the manifold:

```python
te = np.linspace(0, 2, 100)
r = po.solve_ivp(f, (0, 2), [1.0, 1.0], mass=M, t_eval=te,
                 project_output=True)      # nonlinear 0 = y1 - y0**2
# max|y1 - y0**2| over te drops from ~5e-9 to ~1e-10
```

This is **off by default**, is skipped automatically for affine constraints
(where it buys nothing), and changes only what you read back — never the
trajectory, step sequence, or error control. See
`python/examples/dae_manifold_gap.py` to measure the interpolation gap on your
own DAE.

## Differentiable integration (JAX / PyTorch)

For gradient-based work — fitting ODE parameters, neural ODEs, optimal
control — use the autodiff frontends. They integrate on a **fixed mesh**
`t` (make it fine enough to resolve the dynamics) and return the trajectory
differentiably w.r.t. the parameters `theta`, the initial condition `y0`
*and* the mesh `t` itself, a free final time for instance:

```python
import jax, jax.numpy as jnp
import pounce.jax as pj

def f(t, y, theta):           # dy/dt, JAX-traceable
    k = theta[0]
    return jnp.array([-k * y[0]])

t = jnp.linspace(0.0, 2.0, 81)

def y_final(k):
    sol = pj.odeint(f, jnp.array([1.0]), t, jnp.array([k]))
    return sol.y[0, -1]

val  = y_final(0.7)            # = exp(-0.7 * 2)
grad = jax.grad(y_final)(0.7)  # exact d/dk via the implicit-function theorem
```

Forward mode works too: `jax.jvp` and `jax.jacfwd` go through the same
implicit-function rule, one sparse linear solve per tangent against the
collocation Jacobian at the solution. For parameter fitting, with a few
parameters and many residuals, `jax.jacfwd` of the residual vector is the
cheap way to get a Gauss–Newton Jacobian: it costs one solve per parameter,
where `jax.jacrev` costs one per residual. Both compose with `jax.vmap` and
`jax.jit`.

The PyTorch mirror is `pounce.torch.odeint`, with `theta`/`y0`/`t` as tensors
and `.backward()` filling their `.grad`. A tensor that `f` closes over is a
constant to the solve and gets no gradient from it, with a warning if it
requires one: pass it through `theta`. Both return a solution whose
`y` is `(n, m)` in SciPy layout and carries the autodiff graph; `sol` is a
(detached) cubic-Hermite interpolant for plotting.

Under the hood an IVP on a fixed mesh is just a boundary value problem with
`bc(ya, yb) = ya - y0`, so the differentiable path reuses pounce's
Hermite–Simpson collocation and the same FERAL sparse-LU implicit-diff
back-solve as [`pounce.jax.solve_bvp`](bvp.md). The result is the collocation
solution on the mesh you pass, and its gradients are **exact** for that
discretisation.

`tol` is relative to the largest value each state takes on the mesh, so the
answer does not depend on the units of `y` or `t`. If the collocation system
cannot be solved, usually because the mesh is too coarse, `odeint` raises an
error.

## Performance

`pounce.ode` runs the *same* algorithm as `scipy.integrate.solve_ivp(method=
"Radau")` (a faithful RADAU5), so it takes essentially the same number of steps
and reaches the same accuracy. The wall-clock difference is implementation
overhead: pounce's stepper is pure Python, SciPy's inner loop is compiled.

Practical guidance:

* **Small / few-state stiff systems** (state dimension up to roughly 10–20):
  pounce is **at or below SciPy's wall-clock**. There is effectively no speed
  penalty for a single solve — and you get DAE support and differentiability on
  top.
* **Large stiff systems** (hundreds of states, e.g. a method-of-lines PDE):
  pounce is currently **~3–4× slower** than SciPy in absolute terms, but still
  sub-second. That gap matters only when solving such a system many thousands
  of times in a loop — and if you need the *differentiable* path, SciPy is not
  an option at all.

Illustrative single-solve timings (best of 7; relative ratios are stable, the
absolute milliseconds are machine-dependent):

| problem | states | `pounce.ode` | SciPy `Radau` |
|---|---|---|---|
| Van der Pol, μ=1000, t∈[0, 3000] | 2 | ~100 ms | ~105 ms |
| Brusselator (method-of-lines) | 100 | ~80 ms | ~24 ms |
| Brusselator (method-of-lines) | 300 | ~410 ms | ~94 ms |

These reflect three optimisations in the stepper, none of which change accuracy
or the public API: a RADAU5 **stage predictor** (warm-start each step's Newton
from the previous step's collocation polynomial), a **wider step-size hold band**
(reuse the cached factor across more steps), and **reusing the LU pattern**
across refactors (build FERAL's symbolic analysis once per solve, refactor in
place). The last is what makes the large-`n` cost scale sensibly.

## What it is and isn't

* It is a faithful, L-stable Radau IIA(5) implementation that tracks SciPy's
  `Radau` step-for-step on stiff problems and adds DAE and differentiability
  support SciPy lacks.
* It is **not** a general non-stiff integrator: only `method="Radau"` is
  implemented.
* Event detection (`events=`) is supported, matching SciPy: each event is a
  callable `g(t, y)` with optional `terminal` (`bool` / count) and `direction`
  attributes; crossings are root-found on the dense output and returned in
  `t_events` / `y_events` (a terminal event stops with `status=1`). A zero
  exactly at `t0` counts, as in SciPy; give the event a `direction` if a
  trajectory that starts on it should not stop there. Unlike SciPy, a zero that
  falls on the end of a step is recorded once, not twice.
* `t_eval` must be sorted and lie inside `t_span`. Only the points the
  integration reached come back, so after a terminal event `res.t` is shorter
  than `t_eval`.
* The state is real. A complex `y0` raises `NotImplementedError`; integrate the
  real and imaginary parts.
* The differentiable layer is **fixed-mesh** (the mesh keeps `theta → y`
  smooth); the adaptive solver is the non-differentiable `solve_ivp`.
