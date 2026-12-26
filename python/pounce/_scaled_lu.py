"""FERAL's sparse LU behind an equilibration.

The factorization judges pivots against fixed magnitudes, and the entries of a
collocation Jacobian carry units (residual units over state units). Factoring
``R J C`` with both scalings chosen to bring every row and column to order one
makes the answer independent of them.
"""

from __future__ import annotations

import numpy as np

from ._pounce import SparseLU

_EQUILIBRATION_PASSES = 10


def _inverse_root(big):
    """The power of two nearest ``1 / sqrt(big)``; one where ``big`` is zero."""
    ok = big > 0
    return np.where(ok, np.exp2(np.round(-0.5 * np.log2(np.where(ok, big, 1.0)))), 1.0)


class ScaledLU:
    """:class:`pounce._pounce.SparseLU` for a matrix in arbitrary units.

    Same interface, plus :meth:`row_sizes`. The scale factors are powers of two,
    so scaling is exact.
    """

    def __init__(self, n, rows, cols):
        self._n = n
        self._rows = np.asarray(rows, dtype=np.int64)
        self._cols = np.asarray(cols, dtype=np.int64)
        self._lu = SparseLU(n, self._rows, self._cols)
        self._vals = None

    def factor(self, vals):
        vals = np.asarray(vals, dtype=np.float64)
        if not np.all(np.isfinite(vals)):
            raise RuntimeError("the matrix to factor is not finite")
        r, c = np.ones(self._n), np.ones(self._n)
        scaled = vals
        for _ in range(_EQUILIBRATION_PASSES):
            a = np.abs(scaled)
            big_r, big_c = np.zeros(self._n), np.zeros(self._n)
            np.maximum.at(big_r, self._rows, a)
            np.maximum.at(big_c, self._cols, a)
            dr, dc = _inverse_root(big_r), _inverse_root(big_c)
            if np.all(dr == 1.0) and np.all(dc == 1.0):
                break
            r, c = r * dr, c * dc
            scaled = vals * r[self._rows] * c[self._cols]
        self._lu.factor(scaled)
        self._vals, self._r, self._c = vals, r, c

    def row_sizes(self, x):
        """``|J| |x|``: the size of the terms each row adds up."""
        out = np.zeros(self._n)
        np.add.at(out, self._rows, np.abs(self._vals) * np.abs(x)[self._cols])
        return out

    # J^-1 = C (R J C)^-1 R, and the transpose swaps the two scalings.
    def solve(self, b):
        return self._c * np.asarray(self._lu.solve(self._r * b))

    def solve_transpose(self, b):
        return self._r * np.asarray(self._lu.solve_transpose(self._c * b))

    def solve_many(self, B):
        """Solve for each row of ``B`` ``(nrhs, n)``."""
        out = self._lu.solve_many((B * self._r).reshape(-1), B.shape[0])
        return np.asarray(out).reshape(B.shape) * self._c

    def solve_transpose_many(self, B):
        """Transposed solve for each row of ``B`` ``(nrhs, n)``."""
        out = self._lu.solve_transpose_many((B * self._c).reshape(-1), B.shape[0])
        return np.asarray(out).reshape(B.shape) * self._r
