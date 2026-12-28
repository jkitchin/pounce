"""Compiled host-side evaluation of user callables (gh#1241).

``odeint``, ``daeint`` and ``solve_bvp(method="newton")`` run their Newton
loop on the host, inside a ``jax.pure_callback``, and evaluate the user's
RHS / residual there with concrete numpy operands — dozens to hundreds of
times per solve (residuals, plus a finite-difference column Jacobian). That
evaluation sits *outside* any enclosing ``jax.jit`` trace, so calling the
user's function as-is dispatches every JAX primitive in it one at a time.
For RHS code written the usual way (one term per reaction, ``.at[].add()``
updates) that measured 50x slower than the same solve with ``jax.jit(rhs)``.

:func:`host_jit` compiles the callable once per input shape and reuses it
for every host evaluation of a solve. It is built per solve call, not cached
globally on the function object, so a function closing over mutable state
sees the state as of each call — exactly what eager evaluation saw.

Eager evaluation also accepted functions that branch in Python on a concrete
value (``if t > 0.5:``), which ``jax.jit`` rejects. Such a function falls
back to eager evaluation for the rest of the solve rather than failing.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

# Errors raised when a function that worked eagerly cannot be traced:
# Python control flow on a value, or numpy conversion of a traced array.
_UNTRACEABLE = (
    jax.errors.ConcretizationTypeError,      # incl. TracerBoolConversionError
    jax.errors.TracerArrayConversionError,
    jax.errors.TracerIntegerConversionError,
)


def host_jit(fn):
    """Return ``fn`` compiled with ``jax.jit``, falling back to ``fn`` itself
    (eagerly, from then on) if it turns out not to be traceable."""
    jitted = jax.jit(fn)
    eager = False

    def call(*args):
        nonlocal eager
        if not eager:
            try:
                return jitted(*args)
            except _UNTRACEABLE:
                eager = True
        return fn(*args)

    return call


def trace_only(fn, *args):
    """Trace ``fn`` without running it, for the errors it raises about shapes. A
    function that is not traceable is left alone."""
    try:
        jax.eval_shape(fn, *args)
    except _UNTRACEABLE:
        pass


def host_blocks(fun, bc):
    """Compiled exact Jacobian blocks of a collocation system.

    ``fun(x, Y, p, aux) -> (n, mq)`` acts node by node on ``Y`` ``(n, mq)`` and
    ``bc(ya, yb, p, aux)`` is the boundary residual. Returns ``(df, dbc)`` with
    the same arguments: ``df`` gives ``(df/dy (mq, n, n), df/dp (mq, n, k))`` and
    ``dbc`` the three boundary Jacobians, as
    :func:`pounce.bvp._jac.ad_blocks` expects them.
    """
    def df(xx, YY, pp, aux):
        n, mq = YY.shape
        # Nodes do not couple, so one tangent per state covers the whole mesh.
        def along(e):
            tangent = jnp.broadcast_to(e[:, None], YY.shape)
            return jax.jvp(lambda Y: fun(xx, Y, pp, aux), (YY,), (tangent,))[1]

        J = jnp.moveaxis(jax.vmap(along)(jnp.eye(n, dtype=YY.dtype)), 0, 2)
        K = (
            jax.jacfwd(lambda q: fun(xx, YY, q, aux))(pp)
            if pp.shape[0] else jnp.zeros((n, mq, 0))
        )
        return jnp.swapaxes(J, 0, 1), jnp.swapaxes(K, 0, 1)

    def dbc(ya, yb, pp, aux):
        b = bc(ya, yb, pp, aux)
        dp = (
            jax.jacfwd(lambda q: bc(ya, yb, q, aux))(pp)
            if pp.shape[0] else jnp.zeros((b.shape[0], 0))
        )
        return (*jax.jacfwd(lambda a, c: bc(a, c, pp, aux), (0, 1))(ya, yb), dp)

    return host_jit(df), host_jit(dbc)
