"""Differentiable ODE integration on a fixed mesh (JAX frontend).

``pounce.jax.odeint`` integrates ``dy/dt = f(t, y, theta)`` and returns the
trajectory on a user-supplied mesh ``t`` differentiably w.r.t. the ODE
parameters ``theta`` **and** the initial condition ``y0``.

An initial value problem on a fixed mesh is just a boundary value problem
whose boundary condition pins the left end, ``bc(ya, yb) = ya - y0``, so this
reuses pounce's 4th-order Hermite--Simpson collocation and its
implicit-function-theorem differentiation verbatim (see
:mod:`pounce.bvp._core`). The converged node states solve the *square*
collocation root-find ``R(z, p) = 0`` with ``p = [theta; y0]``; gradients
fall out of ``dz*/dp = -(dR/dz)^{-1}(dR/dp)`` with the same FERAL sparse-LU
solve used by the BVP layer — no per-step adjoint, no unrolled tape. The
rule is a ``jax.custom_jvp`` (gh#1229), so forward mode (``jvp`` /
``jacfwd``) and reverse mode (``grad`` / ``jacrev``, by transposition) both
work.

This is the *differentiable* counterpart to the adaptive, stiff/DAE
:func:`pounce.ode.solve_ivp`: the result here is the collocation solution on
the mesh you pass (make it fine enough to resolve the dynamics), and its
gradients are exact for that discretisation. ``f`` must be JAX-traceable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np

from ..bvp import _core
from ..bvp._jac import CollocationJacobian, ad_blocks
from ..bvp._solve import _make_spline, ift_solve_lanes
from ..ode._solve import mesh_initial_guess
from ._host import host_blocks, host_jit
from ._ift import make_ift_root


@dataclass
class JaxODESolution:
    """Differentiable IVP solution on the mesh ``t``.

    ``t`` ``(m,)`` and ``y`` ``(n, m)`` (SciPy ``solve_ivp`` layout). ``y``
    is differentiable w.r.t. ``theta``, ``y0`` and ``t`` in both modes:
    ``jax.jvp`` / ``jax.jacfwd`` (one tangent solve per parameter — the
    cheap direction for fitting a few parameters to many residuals) as well
    as ``jax.grad`` / ``jax.jacrev``, and under ``jax.vmap`` (gh#1229). ``yp`` (``dy/dt`` at the
    nodes) and ``sol`` (a cubic-Hermite interpolant) are **non-differentiable**
    diagnostics — both are detached, so only ``y`` should appear in a loss.
    """

    t: jnp.ndarray
    y: jnp.ndarray
    yp: jnp.ndarray
    sol: Callable


def odeint(fun, y0, t, theta=None, *, tol=1e-8):
    """Differentiably integrate ``dy/dt = f(t, y, theta)`` on the mesh ``t``.

    Parameters
    ----------
    fun : callable
        ``fun(t, y, theta) -> dy/dt`` (``(n,)``), or ``fun(t, y)`` when
        ``theta`` is ``None``. Scalar ``t``, state ``y`` ``(n,)``.
        JAX-traceable.
    y0 : array (n,)
        Initial state. Differentiable.
    t : array (m,)
        Output / collocation mesh (monotonic). The solution is returned at
        these points; refine it to resolve the dynamics.
        May be traced (built under ``jax.jit``, a jitted argument, or
        vmapped) and is differentiable: the gradient is the
        implicit-function derivative of the collocation solution w.r.t.
        the node times.
    theta : array-like or None
        ODE parameters threaded into ``fun``. Differentiable.
    tol : float
        Collocation Newton tolerance, relative to the largest magnitude each
        state takes on the mesh.

    Returns
    -------
    JaxODESolution
        ``y`` ``(n, m)`` differentiable w.r.t. ``theta`` and ``y0``.
    """
    y0 = jnp.asarray(y0, dtype=jnp.float64).ravel()
    n = int(y0.shape[0])
    tj = jnp.asarray(t, dtype=jnp.float64)
    m = int(tj.shape[0])
    # ``t`` is a callback operand, never read as numpy at trace time, so it
    # may be a tracer (built under ``jax.jit``, a jitted argument, vmapped).

    has_theta = theta is not None
    if has_theta:
        theta = jnp.asarray(theta, dtype=jnp.float64)
        theta_shape = theta.shape
        theta_flat = theta.ravel()
        ntheta = int(theta_flat.shape[0])
    else:
        theta_shape = ()
        theta_flat = jnp.zeros(0, dtype=jnp.float64)
        ntheta = 0

    combined = jnp.concatenate([theta_flat, y0])

    def _split(p):
        th = p[:ntheta].reshape(theta_shape) if has_theta else None
        return th, p[ntheta:]

    def _vec_rhs(xx, YY, th):
        # xx (m',), YY (n, m'); evaluate the scalar-t RHS column-wise.
        def col(xi, yi):
            return fun(xi, yi, th) if has_theta else fun(xi, yi)
        return jax.vmap(col, in_axes=(0, 1), out_axes=1)(xx, YY)

    # The host Newton loop evaluates the RHS outside any enclosing jit trace;
    # compile it once per solve instead of dispatching op by op (gh#1241).
    _vec_rhs_host = host_jit(_vec_rhs)
    _vec_jac_host, _ = host_blocks(
        lambda xx, YY, _pp, th: _vec_rhs(xx, YY, th), None
    )

    def residual_jax(z, p, t_):
        th, y0v = _split(p)
        nfun = lambda xx, YY, pp: _vec_rhs(xx, YY, th)
        nbc = lambda ya, yb, pp: ya - y0v
        Y = z[: n * m].reshape(n, m)
        pp = z[n * m:]
        return _core.collocation_residual(nfun, nbc, t_, Y, pp, jnp.concatenate)

    def _np_callables(p_np):
        th, y0v = _split(p_np)
        th = None if not has_theta else np.asarray(th)
        y0v = np.asarray(y0v, dtype=np.float64)

        def nfun(xx, YY, pp):
            return np.asarray(_vec_rhs_host(xx, YY, th), dtype=np.float64)

        def nbc(ya, yb, pp):
            return np.asarray(ya, dtype=np.float64) - y0v
        blocks = ad_blocks(
            nfun, nbc,
            lambda xx, YY, pp: _vec_jac_host(xx, YY, pp, th),
            lambda ya, yb, pp: (np.eye(n), np.zeros((n, n)), np.zeros((n, 0))),
        )
        return nfun, nbc, *blocks

    def _host_solve(p_np, t_np):
        from ..bvp._newton import (
            STATUS_CONVERGED, newton_failure, newton_solve_scaled,
        )
        p_np = np.asarray(p_np, dtype=np.float64)
        t_np = np.asarray(t_np, dtype=np.float64)
        nfun, nbc, *blocks = _np_callables(p_np)
        y0v = p_np[ntheta:]

        def fun_np(ti, yi):
            return nfun(np.array([ti]), np.asarray(yi)[:, None], None)[:, 0]

        Yg = mesh_initial_guess(fun_np, t_np, y0v, n, m)
        z0 = Yg.reshape(-1)

        def residual_fn(z):
            return _core.residual_of_z(z, nfun, nbc, t_np, n, m, 0, np.concatenate)

        jac = CollocationJacobian(nfun, nbc, t_np, n, m, 0, *blocks)
        z_star, _it, status, rnorm = newton_solve_scaled(
            residual_fn, jac, z0, n, m, 0, tol=float(tol),
        )
        # Returning a non-converged z* would yield a wrong trajectory *and*
        # IFT gradients about a point where R(z) != 0. There is no status
        # surface on the solution object, so fail loudly instead.
        if status != STATUS_CONVERGED:
            raise newton_failure(
                "pounce.jax.odeint", status, rnorm,
                "The fixed mesh `t` is likely too coarse to resolve the "
                "dynamics — refine it.",
            )
        return np.asarray(z_star, dtype=np.float64)

    def _host_lin(z_star_np, p_np, t_np, v_np, transpose):
        # broadcast_all lanes may carry distinct primals (an outer vmap over
        # parameters or meshes), not just distinct (co)tangents; see gh#1049.
        return ift_solve_lanes(
            lambda pl: _np_callables(np.asarray(pl, np.float64)),
            t_np, n, m, 0, z_star_np, p_np, v_np, 1, transpose=transpose,
        )

    N = n * m

    def _forward(p, t_):
        return jax.pure_callback(
            _host_solve, jax.ShapeDtypeStruct((N,), jnp.float64), p, t_,
            vmap_method="sequential",
        )

    def _lin_solve(z_star, args, b, transpose):
        p, t_ = args
        return jax.pure_callback(
            lambda zz, pp, tt, bb: _host_lin(zz, pp, tt, bb, transpose),
            jax.ShapeDtypeStruct((N,), jnp.float64),
            z_star, p, t_, b, vmap_method="broadcast_all",
        )

    # A custom_jvp on the implicit-function theorem (gh#1229): jvp / jacfwd
    # directly, grad / jacrev by transposition. The collocation solution at
    # fixed nodes depends on where the nodes are, so t is differentiated too.
    solve_fn = make_ift_root(_forward, residual_jax, _lin_solve)

    z_star = solve_fn(combined, tj)
    Y_star = z_star.reshape(n, m)
    th, _ = _split(combined)
    # yp / sol are non-differentiable diagnostics. yp is recomputed outside
    # the custom-VJP boundary, so left attached it would carry a spurious
    # direct df/dtheta term inconsistent with the true converged sensitivity
    # (which flows only through Y_star); stop_gradient makes that explicit.
    yp = jax.lax.stop_gradient(_vec_rhs(tj, Y_star, th))
    sol = _make_spline(tj, jax.lax.stop_gradient(Y_star), yp)

    return JaxODESolution(t=tj, y=Y_star, yp=yp, sol=sol)
