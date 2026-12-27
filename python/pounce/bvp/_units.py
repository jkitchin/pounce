"""Units in which the variables and rows of a collocation system are of order one.

The interior-point method compares residuals, bounds and gradients with fixed
tolerances. A guess need not know how large the solution is (it is often zero, or
one in the wrong units), so the sizes come from the equations themselves.
"""

from __future__ import annotations

import numpy as np

from .._scaled_lu import ScaledLU
from . import _core
from ._jac import CollocationJacobian


def unit(size):
    """The power of two nearest ``size``; one where it is within a factor of a
    hundred of one (or not a size at all), so that an ordinary problem is solved
    as it was written."""
    size = np.asarray(size, dtype=np.float64)
    usable = np.isfinite(size) & (size > 0)
    size = np.where(usable, size, 1.0)
    return np.where(
        (size > 1e-2) & (size < 1e2), 1.0, np.exp2(np.round(np.log2(size)))
    )


def _least_norm_step(rows, cols, vals, R, N):
    """The smallest ``dz`` with ``J dz = -R``, in the units ``J`` suggests.

    ``J`` may have fewer rows than columns. Its equilibration supplies the norm,
    so the step does not favour a variable for being written in small units.
    """
    nr = R.shape[0]
    k_rows = np.concatenate([rows + N, cols, np.arange(N + nr)])
    k_cols = np.concatenate([cols, rows + N, np.arange(N + nr)])
    a = np.abs(vals)
    r, c = np.ones(nr), np.ones(N)
    for _ in range(10):
        b = a * r[rows] * c[cols]
        big_r, big_c = np.zeros(nr), np.zeros(N)
        np.maximum.at(big_r, rows, b)
        np.maximum.at(big_c, cols, b)
        r /= np.sqrt(np.where(big_r > 0, big_r, 1.0))
        c /= np.sqrt(np.where(big_c > 0, big_c, 1.0))
    v = vals * r[rows] * c[cols]
    lu = ScaledLU(N + nr, k_rows, k_cols)
    lu.factor(np.concatenate([v, v, np.ones(N), np.full(nr, -1e-12)]))
    return c * lu.solve(np.concatenate([np.zeros(N), -R * r]))[:N], c


def in_units(nfun, nbc, w, wp, rb):
    """``fun`` and ``bc`` for states in units ``w`` ``(n,)`` and parameters in
    units ``wp`` ``(k,)``, the boundary rows multiplied by ``rb``."""
    W = w[:, None]
    return (
        lambda x, Y, p: np.asarray(nfun(x, W * Y, wp * p), dtype=np.float64) / W,
        lambda a, b, p: np.asarray(nbc(w * a, w * b, wp * p), dtype=np.float64) * rb,
    )


def blocks_in_units(df_blocks, dbc_block, w, wp, rb):
    """The caller's Jacobian blocks, those of the functions of :func:`in_units`."""
    W = w[:, None]
    df = dbc = None
    if df_blocks is not None:
        def df(xq, Yq, p, fq):
            J, K = df_blocks(xq, W * Yq, wp * p, fq)
            return J * w / W, None if K is None else K * wp / W
    if dbc_block is not None:
        def dbc(ya, yb, p, b0):
            dya, dyb, dp = dbc_block(w * ya, w * yb, wp * p, b0)
            return tuple(rb[:, None] * d * u for d, u in ((dya, w), (dyb, w), (dp, wp)))
    return df, dbc


def sizes(z, n, m):
    """The largest magnitude of each state on the mesh, and of each parameter."""
    a = np.abs(z)
    return np.concatenate([a[: n * m].reshape(n, m).max(axis=1), a[n * m :]])


def predict(nfun, nbc, x, n, m, k, bc_len, z):
    """``(size, z + dz)``: how large each state and parameter is where the
    linearized equations hold.
    """
    N, n_eq = n * m + k, n * (m - 1) + bc_len
    size = sizes(z, n, m)
    size = np.where(size > 0, size, 1.0)
    target = z
    for _ in range(3):
        for grow in (1.0, 1e4, 1e8, 1e12):
            # Exact units, not `unit`: only a derivative is wanted here, and
            # its difference step has to show against the constants of `bc`.
            w, wp = size[:n] * grow, size[n:] * grow
            f_, b_ = in_units(nfun, nbc, w, wp, np.ones(bc_len))
            jac = CollocationJacobian(f_, b_, x, n, m, k, bc_len=bc_len)
            flat = np.concatenate([np.repeat(w, m), wp])
            R = _core.residual_of_z(z / flat, f_, b_, x, n, m, k, np.concatenate)
            Y_, p_ = _core.unpack_z(z / flat, n, m)
            vals = jac.values(Y_, p_)
            rows, cols = jac.structure()
            big = np.zeros(n_eq)
            np.maximum.at(big, rows, np.abs(vals))
            if not np.any((big == 0) & (R != 0)):
                break
        if not (np.all(np.isfinite(R)) and np.all(np.isfinite(vals))):
            break
        try:
            step, column = _least_norm_step(rows, cols, vals, R, N)
        except (RuntimeError, ValueError):
            break
        target = z + flat * step
        if not np.all(np.isfinite(target)):
            target = z
            break
        # A variable that comes out zero is given the size its neighbours
        # imply, through the units the Jacobian relates them by.
        implied = sizes(flat * column, n, m)
        new = sizes(target, n, m)
        new = np.maximum(new, 1e-6 * implied * np.max(new / implied))
        if not np.any(new > 0):
            break
        new = np.where(new > 0, new, size)
        done = np.all(np.abs(np.log(new / size)) < 1.0)
        size = new
        if done:
            break
    return size, target


def off_by(size, z, n, m):
    """The sizes at ``z``, and which of them ``size`` misses by a factor of a
    hundred."""
    found = sizes(z, n, m)
    known = np.where(found > 0, found, size)
    return found, np.abs(np.log10(known / size)) > 2


def square_units(nfun, nbc, x, n, m, k, size, z):
    """``(w, wp, rb)`` for a square system: units for variables of the given
    ``size``, and the boundary rows by their derivatives at ``z``."""
    w, wp = unit(size[:n]), unit(size[n:])
    f_, b_ = in_units(nfun, nbc, w, wp, np.ones(n + k))
    jac = CollocationJacobian(f_, b_, x, n, m, k)
    Y, p = _core.unpack_z(z / np.concatenate([np.repeat(w, m), wp]), n, m)
    big = np.zeros(n * m + k)
    np.maximum.at(big, jac.structure()[0], np.abs(jac.values(Y, p)))
    return w, wp, 1.0 / unit(big[n * (m - 1) :])


def flat_units(w, wp, rb, m):
    """``(z_unit, row_factor)`` over the whole vector of unknowns and of rows."""
    return (
        np.concatenate([np.repeat(w, m), wp]),
        np.concatenate([np.repeat(1.0 / w, m - 1), rb]),
    )


def predicted_flat_units(nfun, nbc, x, n, m, k, z):
    """:func:`flat_units` for a square system, from a guess ``z`` alone."""
    with np.errstate(all="ignore"):
        size, target = predict(nfun, nbc, x, n, m, k, n + k, z)
        return flat_units(*square_units(nfun, nbc, x, n, m, k, size, target), m)
