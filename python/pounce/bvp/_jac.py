"""Exact sparse Jacobian of the Hermite--Simpson collocation residual.

The dense finite-difference Jacobian of the *whole* residual costs ``N+1``
residual evaluations (each ``O(N)``) per interior-point iteration and forces
a dense ``N x N`` factorisation — ``O(N^2)`` to build, ``O(N^3)`` to factor,
with ``N = n*m + k``. That is what made the NumPy ``solve_bvp`` scale badly
in the mesh size ``m``.

This module assembles the analytic Jacobian instead. Each collocation block
couples only the two endpoints of its interval (and the unknown parameters);
the boundary block couples only the two domain ends (and the parameters). So
the global Jacobian is **sparse** (``O(m)`` nonzeros), and the per-node
blocks ``df/dy`` / ``df/dp`` are obtained either from a user ``fun_jac`` /
``bc_jac`` or by finite differences that perturb each *state component across
the whole mesh at once* — ``O(n)`` vectorised ``fun`` calls, not ``O(n*m)``.

Index convention matches :mod:`pounce.bvp._core` (state-major flatten):

* variable column for ``Y[a, i]`` is ``a*m + i``; for ``p[l]`` it is
  ``n*m + l``;
* residual row for ``col_res[a, i]`` is ``a*(m-1) + i``; for boundary
  residual ``t`` it is ``n*(m-1) + t``.

The collocation derivative formulas are the standard bvp4c ones
(cf. Kierzenka & Shampine; identical to SciPy's ``construct_global_jac``):

    y_mid_i      = (y_i + y_{i+1})/2 - h_i/8 (f_{i+1} - f_i)
    d r_i/d y_i      = -I - h_i/6 (J_i  + 4 J_mid (I/2 + h_i/8 J_i))
    d r_i/d y_{i+1}  =  I - h_i/6 (J_{i+1} + 4 J_mid (I/2 - h_i/8 J_{i+1}))
    d r_i/d p        = -h_i/6 (K_i + K_{i+1} + 4 K_mid
                               - (h_i/2) J_mid (K_{i+1} - K_i))

with ``J_* = df/dy`` and ``K_* = df/dp`` at the node / midpoint.
"""

from __future__ import annotations

import numpy as np

_FD_EPS = np.sqrt(np.finfo(np.float64).eps)


# A change this small against the value it was taken from has few correct digits
# (``_FAINT``) or hardly any (``_LOST``).
_FAINT, _LOST = 1e-9, 1e-12
# A quantity smaller than this takes a difference step of its own size.
_SMALL = 1e-2


def _differences(change, f0, value, size):
    """Finite-difference derivatives with respect to one variable.

    ``change(step)`` is the function with the variable, now at ``value``, moved by
    ``step``; ``f0`` is the function as it stands.

    The usual step is ``sqrt(eps) * max(1, |value|)``. To a variable of a small
    ``size``, say a concentration of order ``1e-12``, that is a huge step, so it is
    moved in proportion to its size. An entry in which that hardly shows gets the
    usual step: the variable may be small only at this point.
    """
    step = _FD_EPS * np.maximum(1.0, np.abs(value))
    if not 1e-200 < size < _SMALL:
        return (np.asarray(change(step), dtype=np.float64) - f0) / step
    own = _FD_EPS * size
    diff = np.asarray(change(own), dtype=np.float64) - f0
    out = diff / own
    faint = np.abs(diff) <= _FAINT * np.abs(f0)
    if np.any(faint):
        with np.errstate(all="ignore"):
            usual = (np.asarray(change(step), dtype=np.float64) - f0) / step
        out = np.where(faint & np.isfinite(usual), usual, out)
    return out


def _fd_df_dy(nfun, xq, Yq, p, fq):
    """Finite-difference ``df/dy`` at the given points.

    ``xq`` ``(mq,)``, ``Yq`` ``(n, mq)``, ``fq = nfun(xq, Yq, p)`` ``(n, mq)``.
    Returns ``(mq, n, n)`` with ``J[i, a, b] = df_a/dy_b`` at point ``i``.
    """
    n, mq = Yq.shape
    J = np.empty((mq, n, n), dtype=np.float64)

    def moved(step):
        Yb = Yq.copy()
        Yb[b] += step
        return nfun(xq, Yb, p)

    for b in range(n):
        J[:, :, b] = _differences(moved, fq, Yq[b], np.max(np.abs(Yq[b]))).T
    return J


def _fd_df_dp(nfun, xq, Yq, p, fq):
    """Finite-difference ``df/dp`` at the given points -> ``(mq, n, k)``."""
    n, mq = Yq.shape
    k = p.shape[0]
    K = np.empty((mq, n, k), dtype=np.float64)

    def moved(step):
        pl = p.copy()
        pl[l] += step
        return nfun(xq, Yq, pl)

    for l in range(k):
        K[:, :, l] = _differences(moved, fq, p[l], abs(p[l])).T
    return K


def _fd_dbc(nbc, ya, yb, p, b0, y_size=None):
    """Finite-difference boundary Jacobians.

    Returns ``(dbc_dya, dbc_dyb, dbc_dp)`` of shapes ``(n+k, n)``,
    ``(n+k, n)``, ``(n+k, k)``. ``y_size`` ``(n,)`` is the size of each state on
    the mesh; it may well be zero at both ends.

    A condition that is not met but seems to depend on nothing is one in which
    the step was lost to round-off, as in ``y - 1e12`` at a guess of zero. The
    differences are then taken again with longer steps.
    """
    args = (ya, yb, p)
    if y_size is None:
        y_size = np.ones(ya.shape[0])
    size = (y_size, y_size, np.abs(p))
    blocks = [np.empty((b0.shape[0], v.shape[0]), dtype=np.float64) for v in args]

    def moved(step):
        at = [v.copy() for v in args]
        at[which][j] += step
        return nbc(*at)

    for which, v in enumerate(args):
        for j in range(v.shape[0]):
            blocks[which][:, j] = _differences(moved, b0, v[j], size[which][j])

    for longer in (1e4, 1e8, 1e12):
        step = _FD_EPS * longer
        reach = np.zeros(b0.shape[0])
        for block, v in zip(blocks, args):
            if v.size:
                moves = _FD_EPS * np.maximum(1.0, np.abs(v)) * longer / 1e4
                reach = np.maximum(reach, np.max(np.abs(block) * moves, axis=1))
        lost = reach <= _LOST * np.abs(b0)
        if not np.any(lost & (b0 != 0)):
            break
        for which, v in enumerate(args):
            for j in range(v.shape[0]):
                s = step * max(1.0, abs(v[j]))
                diff = (np.asarray(moved(s), dtype=np.float64) - b0) / s
                blocks[which][lost, j] = diff[lost]
    return tuple(blocks)


def ad_blocks(nfun, nbc, df_ad, dbc_ad):
    """``(df_blocks, dbc_block)`` for :class:`CollocationJacobian` from a
    framework's autodiff.

    A finite-difference step has to know the size of what it perturbs, and
    ``max(1, |y|)`` is the wrong one for a state of order ``1e-9``; the
    derivative of the converged solution is only as good as this Jacobian.
    ``df_ad(xq, Yq, p)`` and ``dbc_ad(ya, yb, p)`` return the same blocks
    exactly. A callable they cannot differentiate, or whose derivative is not
    finite there, falls back to differences.
    """
    def exact(ad, args):
        try:
            blocks = tuple(np.asarray(b, dtype=np.float64) for b in ad(*args))
        except Exception:
            return None
        return blocks if all(np.all(np.isfinite(b)) for b in blocks) else None

    def df_blocks(xq, Yq, p, fq):
        blocks = exact(df_ad, (xq, Yq, p))
        if blocks is None:
            blocks = _fd_df_dy(nfun, xq, Yq, p, fq), _fd_df_dp(nfun, xq, Yq, p, fq)
        return blocks

    def dbc_block(ya, yb, p, b0):
        blocks = exact(dbc_ad, (ya, yb, p))
        return _fd_dbc(nbc, ya, yb, p, b0) if blocks is None else blocks

    return df_blocks, dbc_block


class CollocationJacobian:
    """Sparse Jacobian of the collocation residual w.r.t. ``z = [vec(Y); p]``.

    The sparsity pattern (``rows``, ``cols``) is fixed and built once;
    :meth:`values` recomputes only the nonzero values at a given ``z``.
    """

    def __init__(self, nfun, nbc, x, n, m, k, df_blocks=None, dbc_block=None,
                 bc_len=None):
        self._nfun = nfun
        self._nbc = nbc
        self._x = np.asarray(x, dtype=np.float64)
        self._n = n
        self._m = m
        self._k = k
        # Number of boundary residuals. Defaults to n + k (a fully
        # determined BVP); the constrained solver may pass fewer (an
        # under-determined system whose remaining freedom an objective
        # resolves — an optimal-control collocation).
        self._bc_len = (n + k) if bc_len is None else bc_len
        self._df_blocks = df_blocks   # callable(xq, Yq, p, fq) -> (J (mq,n,n), K (mq,n,k)) or None
        self._dbc_block = dbc_block   # callable(ya, yb, p, b0) -> (dya, dyb, dp) or None
        self._I = np.eye(n, dtype=np.float64)
        self._last = None
        self._build_structure()

    # -- fixed sparsity pattern ------------------------------------------
    def _build_structure(self):
        n, m, k = self._n, self._m, self._k
        rows = []
        cols = []

        # Collocation blocks: for each interval i and (row a, col b),
        # left -> col y_i = b*m + i ; right -> col y_{i+1} = b*m + i + 1.
        I, A, B = np.meshgrid(
            np.arange(m - 1), np.arange(n), np.arange(n), indexing="ij"
        )
        col_row = (A * (m - 1) + I).ravel()
        rows.append(col_row)                          # left
        cols.append((B * m + I).ravel())
        rows.append(col_row)                          # right
        cols.append((B * m + I + 1).ravel())

        if k > 0:
            Ip, Ap, L = np.meshgrid(
                np.arange(m - 1), np.arange(n), np.arange(k), indexing="ij"
            )
            rows.append((Ap * (m - 1) + Ip).ravel())  # d r_i / d p
            cols.append((n * m + L).ravel())

        # Boundary block: rows n*(m-1)+t, cols y_0 / y_{m-1} / p.
        nb = self._bc_len
        T, Bb = np.meshgrid(np.arange(nb), np.arange(n), indexing="ij")
        bc_row = (n * (m - 1) + T).ravel()
        rows.append(bc_row)                           # d bc / d ya
        cols.append((Bb * m + 0).ravel())
        rows.append(bc_row)                           # d bc / d yb
        cols.append((Bb * m + (m - 1)).ravel())
        if k > 0:
            Tp, Lp = np.meshgrid(np.arange(nb), np.arange(k), indexing="ij")
            rows.append((n * (m - 1) + Tp).ravel())   # d bc / d p
            cols.append((n * m + Lp).ravel())

        self._rows = np.concatenate(rows).astype(np.int64)
        self._cols = np.concatenate(cols).astype(np.int64)

    def structure(self):
        return self._rows, self._cols

    def row_sizes(self, z):
        """``|J| |z|``: the size of the terms each row adds up, with the
        Jacobian evaluated last."""
        nm = self._n * self._m
        if self._last is None:
            self.values(z[:nm].reshape(self._n, self._m), z[nm:])
        return np.bincount(
            self._rows, np.abs(self._last) * np.abs(z)[self._cols],
            minlength=nm + self._k,
        )

    # -- nonzero values at z ---------------------------------------------
    def values(self, Y, p):
        n, m, k = self._n, self._m, self._k
        x = self._x
        Im = self._I

        f_nodes = np.asarray(self._nfun(x, Y, p), dtype=np.float64)   # (n, m)
        h = x[1:] - x[:-1]                                            # (m-1,)
        y_mid = 0.5 * (Y[:, 1:] + Y[:, :-1]) - 0.125 * h * (
            f_nodes[:, 1:] - f_nodes[:, :-1]
        )
        x_mid = x[:-1] + 0.5 * h
        f_mid = np.asarray(self._nfun(x_mid, y_mid, p), dtype=np.float64)

        if self._df_blocks is not None:
            J_nodes, K_nodes = self._df_blocks(x, Y, p, f_nodes)
            J_mid, K_mid = self._df_blocks(x_mid, y_mid, p, f_mid)
        else:
            J_nodes = _fd_df_dy(self._nfun, x, Y, p, f_nodes)         # (m, n, n)
            J_mid = _fd_df_dy(self._nfun, x_mid, y_mid, p, f_mid)     # (m-1, n, n)
            if k > 0:
                K_nodes = _fd_df_dp(self._nfun, x, Y, p, f_nodes)     # (m, n, k)
                K_mid = _fd_df_dp(self._nfun, x_mid, y_mid, p, f_mid)
            else:
                K_nodes = K_mid = None

        h3 = (h / 6.0)[:, None, None]
        h8 = (h / 8.0)[:, None, None]
        Ji = J_nodes[:-1]                                            # (m-1, n, n)
        Jip1 = J_nodes[1:]
        Jmid = J_mid

        # d r_i / d y_i  and  d r_i / d y_{i+1}
        D_left = -Im[None] - h3 * Ji - 4.0 * h3 * (Jmid @ (0.5 * Im[None] + h8 * Ji))
        D_right = Im[None] - h3 * Jip1 - 4.0 * h3 * (Jmid @ (0.5 * Im[None] - h8 * Jip1))

        vals = [D_left.ravel(), D_right.ravel()]

        if k > 0:
            Ki = K_nodes[:-1]
            Kip1 = K_nodes[1:]
            h2 = (h / 2.0)[:, None, None]
            D_p = -h3 * (Ki + Kip1 + 4.0 * K_mid - h2 * (Jmid @ (Kip1 - Ki)))
            vals.append(D_p.ravel())

        # Boundary block.
        ya = Y[:, 0]
        yb = Y[:, -1]
        b0 = np.asarray(self._nbc(ya, yb, p), dtype=np.float64)
        if self._dbc_block is not None:
            dbc_dya, dbc_dyb, dbc_dp = self._dbc_block(ya, yb, p, b0)
        else:
            dbc_dya, dbc_dyb, dbc_dp = _fd_dbc(
                self._nbc, ya, yb, p, b0, np.max(np.abs(Y), axis=1)
            )
        vals.append(np.asarray(dbc_dya, dtype=np.float64).ravel())
        vals.append(np.asarray(dbc_dyb, dtype=np.float64).ravel())
        if k > 0:
            vals.append(np.asarray(dbc_dp, dtype=np.float64).ravel())

        self._last = np.concatenate(vals)
        return self._last
