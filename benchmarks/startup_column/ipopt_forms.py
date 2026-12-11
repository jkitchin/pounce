"""Ipopt's side: the transcription with every pair lifted onto a slack.

Each declared pair is a row ``G(x) = c_r(x) >= 0`` against a variable
``v >= 0``. The standard reformulation (Baumrucker, Renfro and Biegler 2008)
adds a slack ``s = G(x)``, ``s >= 0``, so every complementarity term is the
bilinear ``s·v``. On top of that:

* ``ncp``: rows ``s·v <= 0``;
* ``reg``: rows ``s·v <= eps`` (one solve; the Scholtes sequence warm-starts
  a series of these);
* ``pen``: no rows, ``rho·Σ s·v`` added to the objective.

The lifted rows reuse the paired row's scale, the product rows too (``s``
carries the row's units).
"""

from __future__ import annotations

import time
from typing import Dict, Optional

import numpy as np


class Lifted:
    """A cyipopt problem object over ``[x, s]``."""

    def __init__(self, tr, mode: str, param: float = 0.0):
        assert mode in ("ncp", "reg", "pen")
        self.tr, self.mode, self.param = tr, mode, float(param)
        pj = np.asarray(tr.complementarity, dtype=int)
        self.rows, self.vars = pj[:, 0], pj[:, 1]
        assert np.all(tr.cl[self.rows] == 0.0) and np.all(np.isinf(tr.cu[self.rows]))
        assert np.all(tr.lb[self.vars] == 0.0)
        self.n0, self.m0, self.P = tr.n, tr.m, len(pj)
        self.n = self.n0 + self.P
        self.m = self.m0 + (self.P if mode in ("ncp", "reg") else 0)
        self.lb = np.concatenate([tr.lb, np.zeros(self.P)])
        self.ub = np.concatenate([tr.ub, np.full(self.P, np.inf)])
        cl, cu = tr.cl.copy(), tr.cu.copy()
        cl[self.rows] = cu[self.rows] = 0.0  # c_r(x) - s = 0
        if self.m > self.m0:
            cap = 0.0 if mode == "ncp" else self.param
            cl = np.concatenate([cl, np.full(self.P, -np.inf)])
            cu = np.concatenate([cu, np.full(self.P, cap)])
        self.cl, self.cu = cl, cu
        r0, c0 = tr.jacobianstructure()
        idx = np.arange(self.P)
        jr = [np.asarray(r0), self.rows, ]
        jc = [np.asarray(c0), self.n0 + idx]
        if self.m > self.m0:
            jr += [self.m0 + idx, self.m0 + idx]
            jc += [self.n0 + idx, self.vars]
        self._jr, self._jc = np.concatenate(jr), np.concatenate(jc)
        h0r, h0c = tr.hessianstructure()
        # The bilinear term's only second derivative: d2(s_i v_i)/ds_i dv_i.
        # Lower triangle: s_i's index exceeds every original variable's.
        self._hr = np.concatenate([np.asarray(h0r), self.n0 + idx])
        self._hc = np.concatenate([np.asarray(h0c), self.vars])
        self.iterations = 0

    def split(self, z):
        return z[: self.n0], z[self.n0 :]

    def lift(self, x):
        """``[x, s]`` with each slack at its row's value, floored at 0."""
        c = self.tr.constraints(x)
        return np.concatenate([x, np.maximum(c[self.rows], 0.0)])

    def objective(self, z):
        x, s = self.split(z)
        f = float(self.tr.objective(x))
        if self.mode == "pen":
            f += self.param * float(np.dot(s, x[self.vars]))
        return f

    def gradient(self, z):
        x, s = self.split(z)
        g = np.concatenate([np.asarray(self.tr.gradient(x), dtype=float), np.zeros(self.P)])
        if self.mode == "pen":
            g[self.vars] += self.param * s
            g[self.n0 :] += self.param * x[self.vars]
        return g

    def constraints(self, z):
        x, s = self.split(z)
        c = np.asarray(self.tr.constraints(x), dtype=float).copy()
        c[self.rows] -= s
        if self.m > self.m0:
            c = np.concatenate([c, s * x[self.vars]])
        return c

    def jacobianstructure(self):
        return self._jr, self._jc

    def jacobian(self, z):
        x, s = self.split(z)
        parts = [np.asarray(self.tr.jacobian(x), dtype=float), -np.ones(self.P)]
        if self.m > self.m0:
            parts += [x[self.vars], s]
        return np.concatenate(parts)

    def hessianstructure(self):
        return self._hr, self._hc

    def hessian(self, z, lagrange, obj_factor):
        x, _ = self.split(z)
        h0 = np.asarray(self.tr.hessian(x, np.asarray(lagrange)[: self.m0], obj_factor), dtype=float)
        if self.mode == "pen":
            w = np.full(self.P, obj_factor * self.param)
        else:
            w = np.asarray(lagrange)[self.m0 :]
        return np.concatenate([h0, w])

    def intermediate(self, alg_mod, iter_count, *args):
        self.iterations = int(iter_count)
        return True

    def g_scaling(self, gs):
        out = gs.copy()
        if self.m > self.m0:
            out = np.concatenate([out, gs[self.rows]])
        return out


def _solve(tr, mode, param, z0, gs, options, warm: Optional[Dict] = None):
    """One Ipopt solve of one lifted formulation. ``warm`` carries multipliers."""
    import cyipopt

    nlp = Lifted(tr, mode, param)
    prob = cyipopt.Problem(n=nlp.n, m=nlp.m, problem_obj=nlp, lb=nlp.lb, ub=nlp.ub,
                           cl=nlp.cl, cu=np.where(np.isfinite(nlp.cu), nlp.cu, 1e20))  # fmt: skip
    prob.set_problem_scaling(obj_scaling=1.0, g_scaling=nlp.g_scaling(gs))
    opts = dict(options)
    if warm is not None:
        opts["warm_start_init_point"] = "yes"
    for k, v in opts.items():
        prob.add_option(k, v)
    t0 = time.time()
    if warm is None:
        z, info = prob.solve(z0)
    else:
        z, info = prob.solve(z0, lagrange=warm["mult_g"], zl=warm["mult_x_L"], zu=warm["mult_x_U"])
    return {
        "x": np.asarray(z[: tr.n], dtype=float),
        "z": np.asarray(z, dtype=float),
        "status": int(info["status"]),
        "status_msg": info["status_msg"].decode() if isinstance(info["status_msg"], bytes) else str(info["status_msg"]),
        "iterations": nlp.iterations,
        "seconds": time.time() - t0,
        "info": info,
    }


def complementarity(tr, x) -> float:
    pj = np.asarray(tr.complementarity, dtype=int)
    c = tr.constraints(x)
    return float(np.max(np.abs(c[pj[:, 0]] * x[pj[:, 1]])))


#: Each formulation's sequence, fixed by the protocol.
FORMULATIONS = ["I-NCP", "I-REG", "I-PEN-1", "I-PEN-10", "I-PEN-100", "I-PEN-1000", "I-PEN-inc"]


def run(form: str, tr, x0, gs, options):
    """Run one protocol formulation from ``x0``. Returns the evaluated point
    and the record of every solve in the sequence."""
    z0 = Lifted(tr, "ncp").lift(x0)
    steps = []

    def rec(r, mode, param):
        steps.append({"mode": mode, "param": param, "status": r["status"],
                      "status_msg": r["status_msg"], "iterations": r["iterations"],
                      "seconds": round(r["seconds"], 2), "complementarity": complementarity(tr, r["x"])})  # fmt: skip

    if form == "I-NCP":
        r = _solve(tr, "ncp", 0.0, z0, gs, options)
        rec(r, "ncp", 0.0)
        final = r
    elif form == "I-REG":
        z, warm, final = z0, None, None
        for eps in [10.0 ** -k for k in range(1, 9)]:
            r = _solve(tr, "reg", eps, z, gs, options, warm)
            rec(r, "reg", eps)
            final = r
            z, warm = r["z"], r["info"]
        # The 1e-8 point is the one evaluated, whatever the earlier steps did.
    elif form.startswith("I-PEN-") and form != "I-PEN-inc":
        rho = float(form.split("-")[-1])
        r = _solve(tr, "pen", rho, z0, gs, options)
        rec(r, "pen", rho)
        final = r
    elif form == "I-PEN-inc":
        z, warm, final = z0, None, None
        for k in range(0, 7):
            rho = 10.0**k
            r = _solve(tr, "pen", rho, z, gs, options, warm)
            rec(r, "pen", rho)
            final = r
            z, warm = r["z"], r["info"]
            if complementarity(tr, r["x"]) <= 1e-8:
                break
    else:
        raise KeyError(form)
    return final, steps
