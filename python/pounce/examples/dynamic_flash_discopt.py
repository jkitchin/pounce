"""A DiscOpt GDP/SOS1 cross-check of the dynamic drum, on a reduced model.

`pounce.examples.dynamic_flash` solves the vented drum as an MPCC: one local
interior-point solve whose phase regimes come out of the complementarity
pairs, certified S-stationary. That certificate is local, and the drum has
more than one S-stationary point. This module asks DiscOpt to settle it on a
case small enough for global branch and bound: it encodes every pair exactly
(``method="gdp"`` as a disjunction, ``method="sos1"`` as a special ordered set)
and certifies the global optimum of the same transcription. Agreement means
POUNCE's local point *is* the global optimum, regime by regime.

Two reductions make that tractable, and both apply to both solvers:

* **Thermodynamics.** Peng-Robinson's cubic roots are replaced with
  composition-free K-values ``ln K_i = A_i - B_i / T`` (`REDUCED_K`, fitted to
  Peng-Robinson along the drum's own trajectory). POUNCE solves the reduced
  model through ``Drum(k_values=REDUCED_K)``, so the two solvers see the same
  problem; this is not a comparison against the Peng-Robinson optimum.
* **Mesh.** Two or three uniform Radau IIA elements.

The rows match `pounce.examples.dynamic_flash.transcribe` one for one, with
two rewrites that leave the feasible set unchanged and give branch and bound
tighter relaxations: the phase balance is multiplied through by ``sum(N)``
(positive), and ``ln x_i + ln K_i - ln y_i = 0`` is written ``y_i = K_i x_i``
(``x, y > 0``). Mole-fraction bounds are ``[MOLE_FLOOR, 1]`` where POUNCE uses
``1 / MOLE_FLOOR``; the stability rows ``1 - Sx >= 0`` and ``1 - Sy >= 0``
already imply them.

DiscOpt is optional: importing this module does not import it.
"""

from __future__ import annotations

import dataclasses
import time
from typing import Dict, Optional

import numpy as np

from pounce.examples.dynamic_flash import (
    ABSENT,
    I_BETA,
    I_GAMMA,
    I_N0,
    I_N1,
    I_T,
    I_X0,
    I_X1,
    I_Y0,
    I_Y1,
    MOLE_FLOOR,
    NV,
    REDUCED_K,
    Drum,
    Transcription,
    collocation_matrix,
)

#: The reduced drum both solvers see.
REDUCED_DRUM = Drum(k_values=REDUCED_K)

#: A point has vapor when ``beta`` exceeds this, else it is liquid-only: the
#: same threshold as `pounce.examples.dynamic_flash.ABSENT`.
REGIME_TOL = ABSENT


@dataclasses.dataclass
class DiscoptDrum:
    """The DiscOpt model and handles to its variables, each of shape ``(NE, 3)``."""

    model: object
    pairs: list
    drum: Drum
    n_elements: int
    u: object
    n: tuple
    t: object
    beta: object
    x: tuple
    y: object


def build(
    drum: Drum = REDUCED_DRUM,
    n_elements: int = 3,
    u_fixed=None,
    sense: str = "min",
) -> DiscoptDrum:
    """The uniform-mesh transcription as a DiscOpt model with declared pairs.

    ``u_fixed`` pins the control (bounds ``lb = ub``), leaving the states and
    the regimes the only unknowns. ``sense="max"`` maximizes the objective
    instead; with ``u`` pinned, certified min and max that agree prove the
    transcription has one solution under that control.
    """
    if drum.k_values is None:
        raise ValueError("the cross-check needs the reduced model: Drum(k_values=...)")
    import discopt.modeling as dm
    from discopt.mpec import complementarity

    ne = n_elements
    h = drum.t_final_h / ne
    d = collocation_matrix()
    (a0, b0), (a1, b1) = drum.k_values
    lo_t, hi_t = drum.t_bounds_k

    m = dm.Model(f"dynamic_drum_{ne}")
    if u_fixed is None:
        u = m.continuous("u", shape=ne, lb=-drum.u_max, ub=drum.u_max)
    else:
        u_fixed = np.asarray(u_fixed, dtype=float)
        u = m.continuous("u", shape=ne, lb=u_fixed, ub=u_fixed)
    shape = (ne, 3)
    n0 = m.continuous("N_0", shape=shape, lb=1e-6, ub=1.0)
    n1 = m.continuous("N_1", shape=shape, lb=1e-6, ub=1.0)
    t = m.continuous("T", shape=shape, lb=lo_t, ub=hi_t)
    beta = m.continuous("beta", shape=shape, lb=0.0, ub=1.0)
    gamma = m.continuous("gamma", shape=shape, lb=0.0, ub=1.0)
    x0 = m.continuous("x_0", shape=shape, lb=MOLE_FLOOR, ub=1.0)
    x1 = m.continuous("x_1", shape=shape, lb=MOLE_FLOOR, ub=1.0)
    y0 = m.continuous("y_0", shape=shape, lb=MOLE_FLOOR, ub=1.0)
    y1 = m.continuous("y_1", shape=shape, lb=MOLE_FLOOR, ub=1.0)

    pairs = []
    start = (drum.n0[0], drum.n0[1], drum.t0_k)
    for k in range(ne):
        for i in range(3):
            total = n0[k, i] + n1[k, i]
            vent = drum.k_vent * total * beta[k, i]
            # Collocation: sum_j D[i, j] X_j = h f(X_i), X_0 the element's start.
            for state, init, rate in ((n0, start[0], -vent * y0[k, i]),
                                      (n1, start[1], -vent * y1[k, i]),
                                      (t, start[2], u[k])):  # fmt: skip
                s0 = init if k == 0 else state[k - 1, 2]
                lhs = d[i, 0] * s0 + sum(d[i, j + 1] * state[k, j] for j in range(3))
                m.subject_to(lhs == h * rate)
            # Phase balance, times sum(N): (1 - beta) x + beta y = z.
            for xi, yi, ni in ((x0, y0, n0), (x1, y1, n1)):
                m.subject_to(((1 - beta[k, i]) * xi[k, i] + beta[k, i] * yi[k, i]) * total
                             == ni[k, i])  # fmt: skip
            # Equilibrium: y_i = K_i(T) x_i.
            m.subject_to(y0[k, i] == dm.exp(a0 - b0 / t[k, i]) * x0[k, i])
            m.subject_to(y1[k, i] == dm.exp(a1 - b1 / t[k, i]) * x1[k, i])
            m.subject_to(beta[k, i] + gamma[k, i] == 1)
            pairs.append(complementarity(beta[k, i], 1 - y0[k, i] - y1[k, i],
                                         name=f"vapor_{k}_{i}"))  # fmt: skip
            pairs.append(complementarity(gamma[k, i], 1 - x0[k, i] - x1[k, i],
                                         name=f"liquid_{k}_{i}"))  # fmt: skip
    last = ne - 1
    m.subject_to(1 - y0[last, 2] - y1[last, 2] >= drum.delta)
    m.subject_to((1 - drum.x_spec) * n0[last, 2] - drum.x_spec * n1[last, 2] <= 0)
    objective = drum.n0[1] - n1[last, 2] + drum.u_weight * h * dm.sum(u * u)
    if sense == "min":
        m.minimize(objective)
    elif sense == "max":
        m.maximize(objective)
    else:
        raise ValueError("sense must be 'min' or 'max'")
    return DiscoptDrum(m, pairs, drum, ne, u, (n0, n1), t, beta, (x0, x1), (y0, y1))


def warm_start(dd: DiscoptDrum, tr: Transcription, v) -> Dict[object, np.ndarray]:
    """A POUNCE solution of the same mesh, keyed by the DiscOpt variables."""
    pts = tr.points(v).reshape(dd.n_elements, 3, NV)
    out = {dd.u: np.asarray(v[: dd.n_elements], dtype=float)}
    for var, j in ((dd.n[0], I_N0), (dd.n[1], I_N1), (dd.t, I_T), (dd.beta, I_BETA),
                   (dd.x[0], I_X0), (dd.x[1], I_X1), (dd.y[0], I_Y0), (dd.y[1], I_Y1)):  # fmt: skip
        out[var] = np.clip(pts[:, :, j], var.lb, var.ub)
    gamma = next(v_ for v_ in dd.model._variables if v_.name == "gamma")
    out[gamma] = np.clip(pts[:, :, I_GAMMA], 0.0, 1.0)
    return out


def regimes(beta: np.ndarray, tol: float = REGIME_TOL) -> str:
    """Point regimes in time order: ``V`` vapor present, ``L`` liquid only."""
    return "".join("V" if b > tol else "L" for b in np.ravel(beta))


def solve(
    dd: DiscoptDrum,
    method: str = "gdp",
    time_limit: float = 600.0,
    initial_solution: Optional[Dict] = None,
) -> Dict[str, object]:
    """Solve exactly with DiscOpt; returns the certificate and the point that matters."""
    from discopt.mpec import solve_mpec

    t0 = time.perf_counter()
    res = solve_mpec(
        dd.model,
        dd.pairs,
        method=method,
        time_limit=float(time_limit),
        gap_tolerance=1e-6,
        abs_gap_tolerance=1e-8,
        deterministic=True,
        initial_solution=initial_solution,
    )
    wall = time.perf_counter() - t0
    out = {
        "method": method,
        "status": str(res.status),
        "objective": res.objective,
        "bound": res.bound,
        "gap_certified": bool(res.gap_certified),
        "nodes": res.node_count,
        "wall_s": wall,
        "result": res,
    }
    if res.x is not None:
        out["u"] = np.asarray(res.value(dd.u), dtype=float)
        out["beta"] = np.asarray(res.value(dd.beta), dtype=float)
        out["T"] = np.asarray(res.value(dd.t), dtype=float)
        out["regimes"] = regimes(out["beta"])
    return out


__all__ = ["REDUCED_DRUM", "REGIME_TOL", "DiscoptDrum", "build", "warm_start", "regimes", "solve"]
