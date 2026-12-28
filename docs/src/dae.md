# Fully-implicit DAEs

`pounce.ode.solve_dae` integrates a **fully-implicit, index-1**
differential-algebraic equation

\\[ F(t, y, y') = 0 \\]

with the same Radau IIA(5) collocation as [`solve_ivp`](./ode.md), written in
residual form. This is a pounce extension: `scipy.integrate.solve_ivp` has no
fully-implicit DAE solver (its closest relative, the mass-matrix form
`M y' = f`, is also available via `solve_ivp(..., mass=M)`).

```python
import numpy as np
from pounce.ode import solve_dae

# Robertson kinetics as an index-1 DAE: two rate equations + a conservation law.
k1, k2, k3 = 0.04, 3.0e7, 1.0e4
def F(t, y, yp):
    return np.array([
        yp[0] - (-k1*y[0] + k3*y[1]*y[2]),
        yp[1] - ( k1*y[0] - k3*y[1]*y[2] - k2*y[1]**2),
        y[0] + y[1] + y[2] - 1.0,            # algebraic constraint (no y')
    ])

res = solve_dae(F, (0.0, 1e4), y0=[1.0, 0.0, 0.0], rtol=1e-8, atol=1e-10)
print(res.y[:, -1], res.y[:, -1].sum())     # constraint held to round-off
```

## Consistent initial conditions

A DAE solve needs `(y0, y'0)` with `F(t0, y0, y'0) = 0`. By default
(`consistent="project"`) `solve_dae` computes them for you: it detects which
variables are **algebraic** (those that `F` does not depend on `y'` for — a
zero column of `∂F/∂y'`, to round-off beside its largest entry, so a
capacitance of 1e-12 still makes a differential variable) and Newton-projects onto the constraint
manifold, holding the differential `y` and algebraic `y'` fixed and solving for
the differential `y'` and algebraic `y` (the IDA `IDA_YA_YDP_INIT` computation).
So a rough `y0` (even one off the constraint) and `yp0=None` are fine:

```python
# y0 violates the constraint (sum = 1.5) and no derivative guess is given —
# both are projected to a consistent state before integrating.
solve_dae(F, (0.0, 1e4), y0=[1.0, 0.0, 0.5], yp0=None)
```

Pass `consistent="assume"` with an explicit `yp0` to skip the projection (you
guarantee `F(t0, y0, yp0) == 0`).

## On-manifold output points

Radau IIA is stiffly accurate, so `F_alg = 0` holds at every accepted step, but
the dense output only *interpolates* the constraint between steps. For an affine
constraint the cubic satisfies it exactly; for a **nonlinear** one the
interpolated residual is small but nonzero at intermediate `res.sol(t)` /
`t_eval` points. Pass `project_output=True` to Newton-polish the algebraic
components of each requested output point back onto `0 = F_alg`, holding the
differential components fixed:

```python
te = np.linspace(0.0, 2.0, 100)
res = solve_dae(F, (0.0, 2.0), y0=[1.0, 1.0], t_eval=te, project_output=True)
```

Off by default; skipped automatically when the algebraic rows are affine (it
buys nothing there — see [`solve_ivp`](./ode.md)'s DAE section and gh #216). It
changes only what you read from `res.sol` / `res.y`, not the trajectory or step
control.

## Jacobians

`jac(t, y, yp) -> (∂F/∂y, ∂F/∂y')` is optional; both blocks are
finite-differenced (`2n` evaluations) when omitted. Supplying them avoids the
FD cost and improves robustness on stiff problems.

Either block may be a `scipy.sparse` matrix, and `jac` may also be a constant
`(F_y, F_y')` pair for a linear DAE. If either block is sparse, the stage
systems are assembled sparse and factored with SuperLU rather than densified.

## Scope

- **Index-1 only.** The stage matrix `I₃⊗∂F/∂y' + h(A⊗∂F/∂y)` stays nonsingular
  for index-1 problems; higher index needs index reduction (not done here).
- Same adaptive Radau engine as `solve_ivp` — stiff-capable, sparse-LU stage
  solve, dense output (`dense_output=True` / `t_eval=`), `args=`.
- Events are not supported.

## Differentiable integration (JAX / PyTorch)

`pounce.jax.daeint` / `pounce.torch.daeint` integrate `F(t, y, y', theta) = 0`
on a **fixed mesh** and return the node trajectory differentiable w.r.t. the
parameters `theta`, the initial condition `y0` **and** the mesh `t`, via the
implicit-function theorem on the collocation system. As with
`pounce.jax.odeint`, the mesh is fixed (keeping the solution map smooth);
accuracy is controlled by the mesh. The default scheme is **BDF2** (`order=2`,
L-stable, second-order); pass `order=1` for backward Euler. `F` must be
framework-traceable.

```python
import jax, jax.numpy as jnp
from pounce.jax import daeint

def F(t, y, yp, theta):                 # y0' + theta*y0 - y1 = 0 ; y0 + y1 = 1
    return jnp.array([yp[0] + theta*y[0] - y[1], y[0] + y[1] - 1.0])

t  = jnp.linspace(0.0, 2.0, 81)
y0 = jnp.array([0.5, 0.5])
loss = lambda th: daeint(F, y0, t, th)[0, -1] ** 2
g = jax.grad(loss)(1.3)                  # exact for the discretisation
```

The forward solve and the `R_y` / `R_yᵀ` linear solves run on the host (FERAL
sparse LU); the parameter terms are taken by framework autodiff of the
collocation residual at the converged nodes. In JAX, `jax.jvp` / `jax.jacfwd`
work as well as `jax.grad` / `jax.jacrev`. Gradients are validated against
finite differences in the test suite (`python/tests/test_dae.py`).

`tol` is relative to the largest value each variable has taken so far, so the
answer does not depend on units. A node whose Newton iteration does not converge
raises an error.
