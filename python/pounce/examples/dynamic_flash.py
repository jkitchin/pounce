"""A vented flash drum as a dynamic MPCC: the gh#776 Gate 2 model.

Gate 1 (`flash_mpcc`) is one equilibrium stage at a fixed temperature.
Gate 2 asks for the same phase logic inside a dynamic optimization: an
index-1 model transcribed simultaneously in time, with at least one genuine
phase-presence transition, a real objective, and evidence of conservation
and mesh convergence across the switch.

The process
-----------

A closed drum at constant pressure holds a subcooled ethane/n-butane liquid
(the Gate 1 mixture and pressure). Its temperature ``T(t)`` is the control,
moved at a bounded rate. Vapor that forms is vented through a valve whose
flow is proportional to the vapor held in the drum::

    dN_i/dt = -k_v * N * beta * y_i        N = N_1 + N_2
    dT/dt   =  u                           |u| <= u_max

where ``beta``, ``x`` and ``y`` are Gate 1's flash of the drum contents
``z = N_i / N`` at ``T``, with exactly Gate 1's rows and complementarity
pairs (see `flash_mpcc` for why those pairs, and not ``L _|_ V``)::

    z_i = (1 - beta) x_i + beta y_i
    ln x_i + ln phi_i^L(x/Sx) = ln y_i + ln phi_i^V(y/Sy)
    0 <= beta   _|_  1 - Sy >= 0      (vapor present, or stable without it)
    0 <= gamma  _|_  1 - Sx >= 0      gamma = 1 - beta

While the drum is subcooled, ``beta = 0`` and nothing is vented; ``y`` is
Michelsen's trial phase. Heating past the bubble point makes vapor appear and
venting begins. Venting strips ethane, which raises the bubble point.

The optimization
----------------

Starting at 250 K, 18.9 K below the feed's bubble point, strip the drum to a
final liquid ethane fraction of at most ``x_spec`` within ``t_f``, losing as
little n-butane as possible, and finish **all liquid with a stability
margin**: ``1 - Sy(t_f) >= delta``. The trade is physical. Hotter boils
faster but at a lower relative volatility, so more butane goes with the
ethane; and the terminal condition forces a cool-down below the final
bubble point, so vapor must first appear and then disappear.

The objective is ``N_butane(0) - N_butane(t_f)`` plus a small penalty on
``u**2`` that regularizes the control (1.8e-4 of the 0.051 optimum).

Why the model is index 1
------------------------

The flash rows determine ``beta, x, y, gamma`` from the states ``(N, T)``,
and ``T`` is a state driven by the control rather than an algebraic
unknown. Had the heater duty been the control with an energy balance, the
bubble-point condition ``Sy(N, T) = 1`` would constrain states only while
boiling and the vent flow would be index 2. That version is deliberately
left for later.

The transcription
-----------------

Radau IIA collocation with three points per element on a uniform mesh,
the control ``u`` piecewise constant per element. Every nonlinear term sits
at one collocation point, so the constraint Jacobian and the Lagrangian
Hessian are assembled from 9-variable point blocks plus a constant linear
part: sparse by construction, with forward-over-forward point Hessians for
the reason `flash_mpcc` documents. The complementarity pairs are declared
to POUNCE, two per collocation point, so POUNCE's driver chooses the
formulation and certifies the point.

Checking it without the MPCC
----------------------------

`simulate` integrates the same drum forward under a given ``T(t)`` with
SciPy, taking ``beta`` and ``y`` from Gate 1's *oracle* flash (stability
tests plus Rachford-Rice), which knows nothing about complementarity. The
optimum is verified against that simulation, not against itself.
"""

from __future__ import annotations

import dataclasses
from typing import Dict, List, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from pounce.examples.flash_mpcc import (
    ETHANE_N_BUTANE,
    MOLE_FLOOR,
    flash,
    log_fugacity_coefficients,
)
from pounce.examples.phase_envelope import PengRobinsonMixture

jax.config.update("jax_enable_x64", True)

#: Radau IIA collocation points on (0, 1].
RADAU3 = np.array([(4.0 - np.sqrt(6.0)) / 10.0, (4.0 + np.sqrt(6.0)) / 10.0, 1.0])

#: Variables at one collocation point, in order.
POINT_VARS = ("N_0", "N_1", "T", "beta", "x_0", "x_1", "y_0", "y_1", "gamma")
#: Rows at one collocation point, in order.
POINT_ROWS = (
    "coll_N_0", "coll_N_1", "coll_T", "balance_0", "balance_1",
    "isofug_0", "isofug_1", "H_vapor", "H_liquid", "link",
)  # fmt: skip
NV = len(POINT_VARS)
NR = len(POINT_ROWS)
I_N0, I_N1, I_T, I_BETA, I_X0, I_X1, I_Y0, I_Y1, I_GAMMA = range(NV)
R_HV, R_HL = 7, 8


@dataclasses.dataclass(frozen=True)
class Drum:
    """The vented drum and its operating problem. Time in h, T in K, N in mol."""

    mixture: PengRobinsonMixture = ETHANE_N_BUTANE
    pressure_pa: float = 1.0e6
    n0: Tuple[float, float] = (0.5, 0.5)
    t0_k: float = 250.0
    t_final_h: float = 2.0
    k_vent: float = 10.0  # [1/h] vent flow per mol of vapor held
    t_bounds_k: Tuple[float, float] = (250.0, 320.0)
    u_max: float = 60.0  # [K/h]
    x_spec: float = 0.25  # final liquid ethane fraction, at most
    delta: float = 0.02  # terminal stability margin on 1 - Sy
    u_weight: float = 1.0e-7  # regularizes u; about 0.4% of the optimum

    def rhs(self, n, beta, y):
        """dN/dt: the vent takes ``k_vent * N * beta`` mol/h of vapor ``y``."""
        return -self.k_vent * (n[0] + n[1]) * beta * y


def collocation_matrix(c: np.ndarray = RADAU3) -> np.ndarray:
    """``D[i, j] = l_j'(c_i)`` for the Lagrange basis on ``[0, c_1, c_2, c_3]``."""
    nodes = np.concatenate([[0.0], c])
    m = len(nodes)
    d = np.zeros((len(c), m))
    for j in range(m):
        others = [nodes[k] for k in range(m) if k != j]
        denom = np.prod([nodes[j] - o for o in others])
        poly = np.poly1d(np.poly(others) / denom)
        dpoly = poly.deriv()
        d[:, j] = dpoly(c)
    return d


def _point_residual(w, h, drum: Drum):
    """Nonlinear part of a point's 10 rows. Linear collocation terms are added outside."""
    n = w[I_N0 : I_N1 + 1]
    t = w[I_T]
    beta = w[I_BETA]
    x = w[I_X0 : I_X1 + 1]
    y = w[I_Y0 : I_Y1 + 1]
    gamma = w[I_GAMMA]
    sx = jnp.sum(x)
    sy = jnp.sum(y)
    z = n / jnp.sum(n)
    f = drum.rhs(n, beta, y)
    ln_phi_l = log_fugacity_coefficients(
        x / sx, t, drum.pressure_pa, drum.mixture, largest=False
    )
    ln_phi_v = log_fugacity_coefficients(
        y / sy, t, drum.pressure_pa, drum.mixture, largest=True
    )
    # Gate 1's rows, with the normalization inside phi only.
    balance = (1.0 - beta) * x + beta * y - z
    isofug = jnp.log(x) + ln_phi_l - jnp.log(y) - ln_phi_v
    return jnp.concatenate(
        [
            -h * f,
            jnp.zeros(1),
            balance,
            isofug,
            jnp.array([1.0 - sy, 1.0 - sx, beta + gamma - 1.0]),
        ]
    )


@dataclasses.dataclass
class Transcription:
    """The discretized MPCC as a cyipopt-style callback object."""

    drum: Drum
    n_elements: int
    n: int
    m: int
    lb: np.ndarray
    ub: np.ndarray
    cl: np.ndarray
    cu: np.ndarray
    complementarity: List[Tuple[int, int]]
    _lin: object = None  # constant linear part as (rows, cols, vals)
    _const: np.ndarray = None
    _jac_rows: np.ndarray = None
    _jac_cols: np.ndarray = None
    _hess_rows: np.ndarray = None
    _hess_cols: np.ndarray = None
    _f: object = None
    _jf: object = None
    _hf: object = None

    # -- layout ----------------------------------------------------

    @property
    def h(self) -> float:
        return self.drum.t_final_h / self.n_elements

    def u_index(self, k: int) -> int:
        return k

    def var_index(self, k: int, i: int, v: int) -> int:
        """Variable ``v`` at collocation point ``i`` (0..2) of element ``k``."""
        return self.n_elements + (3 * k + i) * NV + v

    def row_index(self, k: int, i: int, r: int) -> int:
        return (3 * k + i) * NR + r

    @property
    def terminal_rows(self) -> Tuple[int, int]:
        base = 3 * self.n_elements * NR
        return base, base + 1  # (stability margin, ethane spec)

    def points(self, v) -> np.ndarray:
        """All point vectors, shape ``(3 * n_elements, 9)``."""
        return np.asarray(v[self.n_elements :], dtype=float).reshape(-1, NV)

    def times(self) -> np.ndarray:
        k = np.repeat(np.arange(self.n_elements), 3)
        return self.h * (k + np.tile(RADAU3, self.n_elements))

    # -- callbacks -------------------------------------------------

    def objective(self, v):
        u = np.asarray(v[: self.n_elements])
        n_but_final = v[self.var_index(self.n_elements - 1, 2, I_N1)]
        return (
            self.drum.n0[1] - n_but_final + self.drum.u_weight * self.h * float(u @ u)
        )

    def gradient(self, v):
        g = np.zeros(self.n)
        g[: self.n_elements] = 2.0 * self.drum.u_weight * self.h * np.asarray(
            v[: self.n_elements]
        )
        g[self.var_index(self.n_elements - 1, 2, I_N1)] = -1.0
        return g

    def _lin_apply(self, v):
        rows, cols, vals = self._lin
        out = np.zeros(self.m)
        np.add.at(out, rows, vals * np.asarray(v)[cols])
        return out

    def constraints(self, v):
        w = jnp.asarray(self.points(v))
        nl = np.asarray(self._f(w), dtype=float).reshape(-1)
        c = self._lin_apply(v) + self._const
        c[: nl.size] += nl
        return c

    def jacobianstructure(self):
        return self._jac_rows, self._jac_cols

    def jacobian(self, v):
        w = jnp.asarray(self.points(v))
        blocks = np.asarray(self._jf(w), dtype=float)  # (P, NR, NV)
        _, _, lin_vals = self._lin
        return np.concatenate([lin_vals, blocks.reshape(-1)])

    def hessianstructure(self):
        return self._hess_rows, self._hess_cols

    def hessian(self, v, lagrange, obj_factor):
        w = jnp.asarray(self.points(v))
        lam = jnp.asarray(np.asarray(lagrange)[: 3 * self.n_elements * NR]).reshape(-1, NR)
        blocks = np.asarray(self._hf(w, lam), dtype=float)  # (P, NV, NV)
        r, c = np.tril_indices(NV)
        u_diag = np.full(self.n_elements, 2.0 * obj_factor * self.drum.u_weight * self.h)
        return np.concatenate([u_diag, blocks[:, r, c].reshape(-1)])


def transcribe(drum: Drum, n_elements: int) -> Transcription:
    """Build the collocation MPCC for ``drum`` on ``n_elements`` uniform elements."""
    ne = n_elements
    npts = 3 * ne
    n = ne + npts * NV
    m = npts * NR + 2
    h = drum.t_final_h / ne
    d = collocation_matrix()

    tr = Transcription(
        drum=drum, n_elements=ne, n=n, m=m,
        lb=np.zeros(n), ub=np.zeros(n), cl=np.zeros(m), cu=np.zeros(m),
        complementarity=[],
    )  # fmt: skip

    # Bounds.
    lb = tr.lb
    ub = tr.ub
    lb[:ne], ub[:ne] = -drum.u_max, drum.u_max
    point_lb = np.array(
        [1e-6, 1e-6, drum.t_bounds_k[0], 0.0, MOLE_FLOOR, MOLE_FLOOR, MOLE_FLOOR, MOLE_FLOOR, 0.0]
    )
    point_ub = np.array(
        [1.0, 1.0, drum.t_bounds_k[1], 1.0, 1 / MOLE_FLOOR, 1 / MOLE_FLOOR,
         1 / MOLE_FLOOR, 1 / MOLE_FLOOR, 1.0]
    )  # fmt: skip
    lb[ne:] = np.tile(point_lb, npts)
    ub[ne:] = np.tile(point_ub, npts)

    # Row bounds: equalities except H_vapor, H_liquid (>= 0) and the terminal rows.
    cu = tr.cu
    for p in range(npts):
        cu[p * NR + R_HV] = np.inf
        cu[p * NR + R_HL] = np.inf
    stab_row, spec_row = tr.terminal_rows
    tr.cl[stab_row], cu[stab_row] = drum.delta, np.inf
    tr.cl[spec_row], cu[spec_row] = -np.inf, 0.0

    # Linear part: sum_j D[i, j] s_j for the three states, -h u for T, terminal rows.
    rows, cols, vals = [], [], []
    const = np.zeros(m)
    for k in range(ne):
        for i in range(3):
            for s, (state, r_off) in enumerate(((I_N0, 0), (I_N1, 1), (I_T, 2))):
                row = tr.row_index(k, i, r_off)
                for j in range(4):
                    coef = d[i, j]
                    if j == 0:
                        if k == 0:
                            start = (drum.n0[0], drum.n0[1], drum.t0_k)[s]
                            const[row] += coef * start
                        else:
                            rows.append(row)
                            cols.append(tr.var_index(k - 1, 2, state))
                            vals.append(coef)
                    else:
                        rows.append(row)
                        cols.append(tr.var_index(k, j - 1, state))
                        vals.append(coef)
            rows.append(tr.row_index(k, i, 2))
            cols.append(tr.u_index(k))
            vals.append(-h)
    last = ne - 1
    # 1 - Sy at t_f, as the linear rows 1 - y_0 - y_1 >= delta.
    const[stab_row] = 1.0
    # N_eth - x_spec (N_eth + N_but) <= 0 at t_f.
    for row, v_idx, coef in (
        (stab_row, I_Y0, -1.0),
        (stab_row, I_Y1, -1.0),
        (spec_row, I_N0, 1.0 - drum.x_spec),
        (spec_row, I_N1, -drum.x_spec),
    ):
        rows.append(row)
        cols.append(tr.var_index(last, 2, v_idx))
        vals.append(coef)
    tr._lin = (np.array(rows), np.array(cols), np.array(vals, dtype=float))
    tr._const = const

    # Point blocks: every (row, var) of a point is a structural entry. The dense
    # 10 x 9 block over-reports a few zeros, which costs nothing and cannot
    # drop a nonzero.
    pr, pc = np.meshgrid(np.arange(NR), np.arange(NV), indexing="ij")
    blk_r = np.concatenate([p * NR + pr.reshape(-1) for p in range(npts)])
    blk_c = np.concatenate([ne + p * NV + pc.reshape(-1) for p in range(npts)])
    tr._jac_rows = np.concatenate([tr._lin[0], blk_r])
    tr._jac_cols = np.concatenate([tr._lin[1], blk_c])

    hr, hc = np.tril_indices(NV)
    tr._hess_rows = np.concatenate(
        [np.arange(ne)] + [ne + p * NV + hr for p in range(npts)]
    )
    tr._hess_cols = np.concatenate(
        [np.arange(ne)] + [ne + p * NV + hc for p in range(npts)]
    )

    def point(w):
        return _point_residual(w, h, drum)

    def point_lag(w, lam):
        return jnp.dot(lam, point(w))

    tr._f = jax.jit(jax.vmap(point))
    tr._jf = jax.jit(jax.vmap(jax.jacfwd(point)))
    # Forward-over-forward, as in flash_mpcc: reverse mode loses this
    # model's Hessian near the cubic's discriminant boundary.
    tr._hf = jax.jit(jax.vmap(jax.jacfwd(jax.jacfwd(point_lag, argnums=0), argnums=0)))

    tr.complementarity = [
        (p * NR + R_HV, ne + p * NV + I_BETA) for p in range(npts)
    ] + [(p * NR + R_HL, ne + p * NV + I_GAMMA) for p in range(npts)]
    return tr


# -- the independent check ---------------------------------------------------


def oracle_state(drum: Drum, n, t_k) -> Dict[str, object]:
    """Gate 1's oracle flash of the drum contents: regime, ``beta``, vapor ``y``."""
    n = np.asarray(n, dtype=float)
    res = flash(float(t_k), drum.pressure_pa, drum.mixture, z=n / n.sum())
    y = np.asarray(res.y, dtype=float)
    beta = float(res.beta) if res.regime in ("two_phase", "vapor") else 0.0
    return {"regime": res.regime, "beta": beta, "y": y / y.sum(), "result": res}


def temperature_profile(drum: Drum, u: Sequence[float]):
    """``T(t)`` for a piecewise-constant rate ``u`` on a uniform mesh."""
    u = np.asarray(u, dtype=float)
    h = drum.t_final_h / len(u)
    knots = drum.t0_k + np.concatenate([[0.0], np.cumsum(u * h)])

    def temp(t):
        k = min(int(t // h), len(u) - 1)
        return knots[k] + u[k] * (t - k * h)

    return temp


def simulate(drum: Drum, u: Sequence[float], t_eval=None, rtol: float = 1e-10):
    """Integrate the drum under ``u`` with the oracle flash; no complementarity anywhere.

    Returns ``(sol, temp)``: SciPy's dense solution for ``N(t)`` and ``T(t)``.
    Each element is integrated separately so the kinks in ``T(t)`` are mesh
    points of the integrator, not something it has to find.
    """
    from scipy.integrate import solve_ivp

    temp = temperature_profile(drum, u)
    h = drum.t_final_h / len(u)

    def f(t, n):
        st = oracle_state(drum, n, temp(t))
        return drum.rhs(n, st["beta"], st["y"])

    n = np.asarray(drum.n0, dtype=float)
    ts, ns = [0.0], [n.copy()]
    for k in range(len(u)):
        grid = None
        if t_eval is not None:
            grid = [t for t in t_eval if k * h < t <= (k + 1) * h]
        sol = solve_ivp(
            f, (k * h, (k + 1) * h), n, method="LSODA", rtol=rtol, atol=1e-12,
            t_eval=grid if grid else None,
        )  # fmt: skip
        if not sol.success:
            raise RuntimeError(f"forward simulation failed in element {k}: {sol.message}")
        ts.extend(sol.t[1:] if grid is None else sol.t)
        ns.extend(sol.y.T[1:] if grid is None else sol.y.T)
        n = sol.y[:, -1]
    return np.array(ts), np.array(ns), temp


def initial_guess(tr: Transcription, u: Sequence[float]) -> np.ndarray:
    """A start under rate ``u``: the oracle flash at every point, flash variables included.

    The states are marched point to point with explicit Euler, one oracle
    flash per collocation point. That is a crude integrator, but it puts
    every point on the right side of the bubble point with consistent
    ``x``, ``y`` and ``beta``, which is what the start is for, at a cost of
    ``3 * n_elements`` flashes rather than an integration.
    """
    drum = tr.drum
    u = np.asarray(u, dtype=float)
    temp = temperature_profile(drum, u)
    v = np.zeros(tr.n)
    v[: tr.n_elements] = u
    pts = v[tr.n_elements :].reshape(-1, NV)
    n = np.asarray(drum.n0, dtype=float)
    t_prev = 0.0
    st = oracle_state(drum, n, temp(0.0))
    for p, t in enumerate(tr.times()):
        n = np.maximum(n + (t - t_prev) * drum.rhs(n, st["beta"], st["y"]), 1e-6)
        t_prev = t
        st = oracle_state(drum, n, temp(t))
        res = st["result"]
        # The oracle's x and y are exactly the MPCC's variables, the trial
        # phase scaled by its sum Y in a single-phase regime.
        beta = float(np.clip(st["beta"], 1e-8, 1 - 1e-8))
        x, y = np.asarray(res.x, float), np.asarray(res.y, float)
        pts[p] = [n[0], n[1], temp(t), beta, x[0], x[1], y[0], y[1], 1.0 - beta]
    return v


def interpolate(tr_from: Transcription, v, tr_to: Transcription) -> np.ndarray:
    """Carry a solution onto another mesh: a warm start for mesh refinement.

    Point variables are interpolated linearly in time (held constant before
    the first point); the rate ``u`` is read at each new element's midpoint.
    """
    src_t = np.concatenate([[0.0], tr_from.times()])
    src = tr_from.points(v)
    first = src[0].copy()
    first[[I_N0, I_N1, I_T]] = (*tr_from.drum.n0, tr_from.drum.t0_k)
    src = np.vstack([first, src])
    out = np.zeros(tr_to.n)
    mids = tr_to.h * (np.arange(tr_to.n_elements) + 0.5)
    k_from = np.minimum((mids // tr_from.h).astype(int), tr_from.n_elements - 1)
    out[: tr_to.n_elements] = np.asarray(v[: tr_from.n_elements])[k_from]
    dst = out[tr_to.n_elements :].reshape(-1, NV)
    for j in range(NV):
        dst[:, j] = np.interp(tr_to.times(), src_t, src[:, j])
    return out


def report(tr: Transcription, v) -> Dict[str, object]:
    """Read a solution back: trajectories, regimes, switch times, final state."""
    pts = tr.points(v)
    t = tr.times()
    sy = pts[:, I_Y0] + pts[:, I_Y1]
    beta = pts[:, I_BETA]
    vapor = beta > 1e-6
    switches = [
        float(t[i]) for i in range(1, len(t)) if vapor[i] != vapor[i - 1]
    ]
    nf = pts[-1, [I_N0, I_N1]]
    return {
        "t": t,
        "T": pts[:, I_T],
        "N": pts[:, [I_N0, I_N1]],
        "beta": beta,
        "sum_y": sy,
        "u": np.asarray(v[: tr.n_elements]),
        "switches_at_points": switches,
        "butane_lost": tr.drum.n0[1] - float(nf[1]),
        "final_ethane_fraction": float(nf[0] / nf.sum()),
        "final_stability_slack": float(1.0 - sy[-1]),
    }


__all__ = [
    "Drum",
    "POINT_ROWS",
    "POINT_VARS",
    "RADAU3",
    "Transcription",
    "collocation_matrix",
    "initial_guess",
    "interpolate",
    "oracle_state",
    "report",
    "simulate",
    "temperature_profile",
    "transcribe",
]
