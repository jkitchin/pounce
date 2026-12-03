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

The heater duty
---------------

There is no energy balance in the model. `duty` computes the duty that
realizes the optimal ``T(t)`` afterwards, ``Q = dH/dt + h_V F`` with a
Peng-Robinson enthalpy, and `energy_balance` and `oracle_energy` check it.

Checking it without the MPCC
----------------------------

`simulate` integrates the same drum forward under a given ``T(t)`` with
SciPy, taking ``beta`` and ``y`` from Gate 1's *oracle* flash (stability
tests plus Rachford-Rice), which knows nothing about complementarity. The
optimum is verified against that simulation, not against itself.
"""

from __future__ import annotations

import dataclasses
from typing import Dict, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from pounce.examples.flash_mpcc import (
    ETHANE_N_BUTANE,
    MOLE_FLOOR,
    flash,
    log_fugacity_coefficients,
)
from pounce.examples.phase_envelope import R, PengRobinsonMixture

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
    #: ``((A_0, B_0), (A_1, B_1))`` replaces Peng-Robinson with composition-free
    #: K-values ``ln K_i = A_i - B_i / T``; ``None`` keeps Peng-Robinson. The
    #: reduced model exists for the DiscOpt cross-check (`REDUCED_K`).
    k_values: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None

    def ln_k(self, t):
        """``ln K_i(T)`` of the reduced model; only defined when ``k_values`` is set."""
        a = jnp.array([c[0] for c in self.k_values])
        b = jnp.array([c[1] for c in self.k_values])
        return a - b / t

    def rhs(self, n, beta, y):
        """dN/dt: the vent takes ``k_vent * N * beta`` mol/h of vapor ``y``."""
        return -self.k_vent * (n[0] + n[1]) * beta * y


#: ``ln K_i = A_i - B_i / T`` for the reduced model, least squares on the
#: Peng-Robinson ``y_i / x_i`` at the 36 points of the 12-element optimum
#: (250-300 K, 10 bar). The fit is within 0.7% (ethane) and 1.0% (n-butane) in
#: K over those points. It is a different model, not an approximation whose
#: answers should match Peng-Robinson's; it exists so that both POUNCE and
#: DiscOpt can solve the same problem (see `pounce.examples.dynamic_flash_discopt`).
REDUCED_K = ((5.7022, 1363.53), (7.1200, 2477.14))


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
    if drum.k_values is not None:
        ln_phi_l, ln_phi_v = drum.ln_k(t), jnp.zeros(2)
    else:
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


#: Variables of one element block: its rate, its length, its three points.
NE_VARS = 2 + 3 * NV
#: Rows of one element block: its three points' rows.
NE_ROWS = 3 * NR


def _element_residual(e, drum: Drum):
    """Nonlinear part of one element's 30 rows, from ``e = [u, h, w_1, w_2, w_3]``.

    The element length ``h`` multiplies the right-hand side of every
    collocation row, which is why it lives in the block: on a mesh whose
    lengths are variables that product is the only place they enter
    nonlinearly.
    """
    u, h = e[0], e[1]
    rows = []
    for i in range(3):
        w = e[2 + i * NV : 2 + (i + 1) * NV]
        r = _point_residual(w, h, drum)
        rows.append(r.at[2].set(-h * u))
    return jnp.concatenate(rows)


@dataclasses.dataclass
class Transcription:
    """The discretized MPCC as a cyipopt-style callback object.

    Variables, in order: the rates ``u`` (one per element), the element
    lengths ``h`` (one per element), the point vectors (nine per collocation
    point), and on a switch-aligned mesh two cross-complementarity
    variables per element. See `transcribe`.
    """

    drum: Drum
    n_elements: int
    stages: Tuple[int, ...]
    switch_aligned: bool
    n: int
    m: int
    lb: np.ndarray
    ub: np.ndarray
    cl: np.ndarray
    cu: np.ndarray
    complementarity: List[Tuple[int, int]]
    #: Point groups ``[(element, point), ...]`` of the cross pairs, one per
    #: element (``cross="element"``) or per stage (``cross="stage"``).
    cross_groups: List[List[Tuple[int, int]]] = dataclasses.field(default_factory=list)
    _lin: object = None  # constant linear part as (rows, cols, vals)
    _const: np.ndarray = None
    _blk_cols: np.ndarray = None  # (n_elements, NE_VARS) global columns
    _jac_rows: np.ndarray = None
    _jac_cols: np.ndarray = None
    _hess_rows: np.ndarray = None
    _hess_cols: np.ndarray = None
    _f: object = None
    _jf: object = None
    _hf: object = None

    # -- layout ----------------------------------------------------

    @property
    def n_points(self) -> int:
        return 3 * self.n_elements

    def u_index(self, k: int) -> int:
        return k

    def h_index(self, k: int) -> int:
        return self.n_elements + k

    @property
    def point_offset(self) -> int:
        return 2 * self.n_elements

    def var_index(self, k: int, i: int, v: int) -> int:
        """Variable ``v`` at collocation point ``i`` (0..2) of element ``k``."""
        return self.point_offset + (3 * k + i) * NV + v

    def sigma_index(self, k: int, vapor: bool) -> int:
        """Cross-complementarity variable of group ``k`` (switch-aligned only).

        A group is an element, or a stage with ``cross="stage"``."""
        base = self.point_offset + self.n_points * NV
        return base + 2 * k + (0 if vapor else 1)

    def row_index(self, k: int, i: int, r: int) -> int:
        return (3 * k + i) * NR + r

    @property
    def terminal_rows(self) -> Tuple[int, int]:
        base = self.n_points * NR
        return base, base + 1  # (stability margin, ethane spec)

    def points(self, v) -> np.ndarray:
        """All point vectors, shape ``(3 * n_elements, 9)``."""
        start = self.point_offset
        return np.asarray(v[start : start + self.n_points * NV], dtype=float).reshape(-1, NV)

    def lengths(self, v) -> np.ndarray:
        """Element lengths [h]."""
        return np.asarray(v[self.n_elements : 2 * self.n_elements], dtype=float)

    def nominal_lengths(self, stage_durations: Optional[Sequence[float]] = None) -> np.ndarray:
        """Element lengths for given stage durations (uniform stages by default)."""
        if stage_durations is None:
            stage_durations = [self.drum.t_final_h * s / self.n_elements for s in self.stages]
        return np.concatenate(
            [np.full(s, d / s) for s, d in zip(self.stages, stage_durations)]
        )

    def edges(self, v) -> np.ndarray:
        """Element boundaries ``[0, t_1, ..., t_f]`` [h]."""
        return np.concatenate([[0.0], np.cumsum(self.lengths(v))])

    def times(self, v) -> np.ndarray:
        """Collocation times [h]."""
        edges, lengths = self.edges(v), self.lengths(v)
        return (edges[:-1, None] + lengths[:, None] * RADAU3[None, :]).reshape(-1)

    def _blocks(self, v) -> np.ndarray:
        return np.asarray(v, dtype=float)[self._blk_cols]

    # -- callbacks -------------------------------------------------

    def objective(self, v):
        u = np.asarray(v[: self.n_elements])
        n_but_final = v[self.var_index(self.n_elements - 1, 2, I_N1)]
        integral = float(np.dot(self.lengths(v), u * u))
        return self.drum.n0[1] - n_but_final + self.drum.u_weight * integral

    def gradient(self, v):
        g = np.zeros(self.n)
        u, h = np.asarray(v[: self.n_elements]), self.lengths(v)
        g[: self.n_elements] = 2.0 * self.drum.u_weight * h * u
        g[self.n_elements : 2 * self.n_elements] = self.drum.u_weight * u * u
        g[self.var_index(self.n_elements - 1, 2, I_N1)] = -1.0
        return g

    def _lin_apply(self, v):
        rows, cols, vals = self._lin
        out = np.zeros(self.m)
        np.add.at(out, rows, vals * np.asarray(v)[cols])
        return out

    def constraints(self, v):
        nl = np.asarray(self._f(jnp.asarray(self._blocks(v))), dtype=float).reshape(-1)
        c = self._lin_apply(v) + self._const
        c[: nl.size] += nl
        return c

    def jacobianstructure(self):
        return self._jac_rows, self._jac_cols

    def jacobian(self, v):
        blocks = np.asarray(self._jf(jnp.asarray(self._blocks(v))), dtype=float)
        _, _, lin_vals = self._lin
        return np.concatenate([lin_vals, blocks.reshape(-1)])

    def hessianstructure(self):
        return self._hess_rows, self._hess_cols

    def hessian(self, v, lagrange, obj_factor):
        lam = np.asarray(lagrange)[: self.n_points * NR].reshape(self.n_elements, NE_ROWS)
        sigma = np.full(self.n_elements, float(obj_factor))
        blocks = np.asarray(
            self._hf(jnp.asarray(self._blocks(v)), jnp.asarray(lam), jnp.asarray(sigma)),
            dtype=float,
        )
        r, c = np.tril_indices(NE_VARS)
        return blocks[:, r, c].reshape(-1)


def _cross_groups(stages: Tuple[int, ...], cross: str) -> List[List[Tuple[int, int]]]:
    """The points each cross pair sums over: a group's points and the point before it."""
    if cross == "element":
        spans = [(k, k + 1) for k in range(sum(stages))]
    elif cross == "stage":
        ends = np.cumsum((0,) + tuple(stages))
        spans = list(zip(ends[:-1], ends[1:]))
    else:
        raise ValueError(f"cross must be 'element' or 'stage', not {cross!r}")
    groups = []
    for a, b in spans:
        members = [(k, i) for k in range(int(a), int(b)) for i in range(3)]
        groups.append(members + ([(int(a) - 1, 2)] if a > 0 else []))
    return groups


def transcribe(
    drum: Drum,
    n_elements: int,
    stages: Optional[Sequence[int]] = None,
    cross: str = "element",
) -> Transcription:
    """Build the collocation MPCC for ``drum``.

    With ``stages=None`` the mesh is uniform: ``n_elements`` equal elements
    of fixed total length. The element lengths are still variables, pinned
    by linear rows, so the uniform and switch-aligned meshes share one code
    path.

    With ``stages`` -- element counts summing to ``n_elements`` -- the mesh
    is **switch-aligned**. Each stage's duration is free (its elements stay
    equal to one another, and the stages sum to ``t_f``), and every element
    carries two cross-complementarity pairs over its three points and its
    start point::

        0 <= sum beta    _|_  sum (1 - Sy) >= 0
        0 <= sum gamma   _|_  sum (1 - Sx) >= 0

    Each pair says the element is either vapor-free at every point or at the
    vapor's stability bound at every point, so a phase change can only
    happen at an element boundary, and the free stage durations move the
    boundaries onto the switches. This is the cross-complementarity of
    finite elements with switch detection (Baumrucker and Biegler 2009;
    Nurkanovic, Sperl, Albrecht and Diehl 2024), here on the flash's own
    pairs. Three stages and a fixed ``t_f`` leave two free durations, one
    per switch, so the mesh carries no spare degree of freedom.

    With ``cross="stage"`` the pairs sum over each *stage* (its points and the
    point before it) instead of each element. A stage is then one regime
    throughout, and a switch can happen only at a stage boundary, never at a
    boundary inside a stage. Stages sized near the regime durations then keep
    every element near its nominal length; the element pairs leave the
    solver free to put a switch on any element boundary, including one that
    stretches a stage's elements far from nominal.
    """
    if cross not in ("element", "stage"):
        raise ValueError(f"cross must be 'element' or 'stage', not {cross!r}")
    ne = n_elements
    stages = (ne,) if stages is None else tuple(int(s) for s in stages)
    if sum(stages) != ne or min(stages) < 1:
        raise ValueError(f"stages {stages} must be positive and sum to {ne}")
    aligned = len(stages) > 1
    groups = _cross_groups(stages, cross) if aligned else []
    npts = 3 * ne
    n_sigma = 2 * len(groups)
    n = 2 * ne + npts * NV + n_sigma
    n_mesh = (ne - len(stages)) + 1
    n_cross = 4 * len(groups)
    m = npts * NR + 2 + n_mesh + n_cross
    d = collocation_matrix()

    tr = Transcription(
        drum=drum, n_elements=ne, stages=stages, switch_aligned=aligned, n=n, m=m,
        lb=np.zeros(n), ub=np.zeros(n), cl=np.zeros(m), cu=np.zeros(m),
        complementarity=[], cross_groups=groups,
    )  # fmt: skip
    off = tr.point_offset

    # Bounds.
    lb, ub, cl, cu = tr.lb, tr.ub, tr.cl, tr.cu
    lb[:ne], ub[:ne] = -drum.u_max, drum.u_max
    lb[ne : 2 * ne], ub[ne : 2 * ne] = 1e-3 * drum.t_final_h, drum.t_final_h
    point_lb = np.array(
        [1e-6, 1e-6, drum.t_bounds_k[0], 0.0, MOLE_FLOOR, MOLE_FLOOR, MOLE_FLOOR, MOLE_FLOOR, 0.0]
    )
    point_ub = np.array(
        [1.0, 1.0, drum.t_bounds_k[1], 1.0, 1 / MOLE_FLOOR, 1 / MOLE_FLOOR,
         1 / MOLE_FLOOR, 1 / MOLE_FLOOR, 1.0]
    )  # fmt: skip
    lb[off : off + npts * NV] = np.tile(point_lb, npts)
    ub[off : off + npts * NV] = np.tile(point_ub, npts)
    if aligned:
        for g, members in enumerate(groups):
            for vapor in (True, False):
                # At most one beta (or gamma) of 1 per member point.
                lb[tr.sigma_index(g, vapor)] = 0.0
                ub[tr.sigma_index(g, vapor)] = float(len(members))

    # Row bounds: equalities except H_vapor, H_liquid (>= 0) and the terminal rows.
    for p in range(npts):
        cu[p * NR + R_HV] = np.inf
        cu[p * NR + R_HL] = np.inf
    stab_row, spec_row = tr.terminal_rows
    cl[stab_row], cu[stab_row] = drum.delta, np.inf
    cl[spec_row], cu[spec_row] = -np.inf, 0.0

    rows, cols, vals = [], [], []
    const = np.zeros(m)

    def put(row, col, val):
        rows.append(row)
        cols.append(col)
        vals.append(val)

    # Collocation: sum_j D[i, j] s_j, the start being the previous element's end.
    for k in range(ne):
        for i in range(3):
            for s, (state, r_off) in enumerate(((I_N0, 0), (I_N1, 1), (I_T, 2))):
                row = tr.row_index(k, i, r_off)
                for j in range(4):
                    if j == 0 and k == 0:
                        const[row] += d[i, 0] * (drum.n0[0], drum.n0[1], drum.t0_k)[s]
                    elif j == 0:
                        put(row, tr.var_index(k - 1, 2, state), d[i, 0])
                    else:
                        put(row, tr.var_index(k, j - 1, state), d[i, j])
    last = ne - 1
    # 1 - Sy(t_f) >= delta, and N_eth - x_spec (N_eth + N_but) <= 0 at t_f.
    const[stab_row] = 1.0
    for row, v_idx, coef in (
        (stab_row, I_Y0, -1.0),
        (stab_row, I_Y1, -1.0),
        (spec_row, I_N0, 1.0 - drum.x_spec),
        (spec_row, I_N1, -drum.x_spec),
    ):
        put(row, tr.var_index(last, 2, v_idx), coef)

    # Mesh: equal lengths within a stage, and the lengths sum to t_f.
    row = spec_row + 1
    k = 0
    for size in stages:
        for _ in range(size - 1):
            put(row, tr.h_index(k), 1.0)
            put(row, tr.h_index(k + 1), -1.0)
            row += 1
            k += 1
        k += 1
    for k in range(ne):
        put(row, tr.h_index(k), 1.0)
    cl[row] = cu[row] = drum.t_final_h
    row += 1

    # Cross complementarity over each element's points and its start point.
    cross_pairs = []
    if aligned:
        for k, members in enumerate(groups):
            for vapor in (True, False):
                link, bound = row, row + 1
                share, sums = (I_BETA, (I_Y0, I_Y1)) if vapor else (I_GAMMA, (I_X0, I_X1))
                put(link, tr.sigma_index(k, vapor), 1.0)
                for kk, i in members:
                    put(link, tr.var_index(kk, i, share), -1.0)
                    for idx in sums:
                        put(bound, tr.var_index(kk, i, idx), -1.0)
                const[bound] = float(len(members))
                cu[bound] = np.inf
                cross_pairs.append((bound, tr.sigma_index(k, vapor)))
                row += 2
    assert row == m

    tr._lin = (np.array(rows), np.array(cols), np.array(vals, dtype=float))
    tr._const = const

    # Element blocks: columns [u_k, h_k, its 27 point variables], rows its 30
    # point rows. Dense 30 x 29 per element, which over-reports a few zeros
    # and cannot drop a nonzero.
    blk = np.zeros((ne, NE_VARS), dtype=int)
    for k in range(ne):
        blk[k, 0] = tr.u_index(k)
        blk[k, 1] = tr.h_index(k)
        blk[k, 2:] = off + 3 * k * NV + np.arange(3 * NV)
    tr._blk_cols = blk
    er, ec = np.meshgrid(np.arange(NE_ROWS), np.arange(NE_VARS), indexing="ij")
    blk_r = np.concatenate([k * NE_ROWS + er.reshape(-1) for k in range(ne)])
    blk_c = np.concatenate([blk[k][ec.reshape(-1)] for k in range(ne)])
    tr._jac_rows = np.concatenate([tr._lin[0], blk_r])
    tr._jac_cols = np.concatenate([tr._lin[1], blk_c])

    # Local order u_k < h_k < points is also global order, so the block's
    # lower triangle is the global lower triangle.
    hr, hc = np.tril_indices(NE_VARS)
    tr._hess_rows = np.concatenate([blk[k][hr] for k in range(ne)])
    tr._hess_cols = np.concatenate([blk[k][hc] for k in range(ne)])

    def element(e):
        return _element_residual(e, drum)

    def element_lag(e, lam, sigma):
        # The u**2 regularization is per element too: u_weight * h * u**2.
        return sigma * drum.u_weight * e[1] * e[0] ** 2 + jnp.dot(lam, element(e))

    tr._f = jax.jit(jax.vmap(element))
    tr._jf = jax.jit(jax.vmap(jax.jacfwd(element)))
    # Forward-over-forward, as in flash_mpcc: reverse mode loses this
    # model's Hessian near the cubic's discriminant boundary.
    tr._hf = jax.jit(jax.vmap(jax.jacfwd(jax.jacfwd(element_lag, argnums=0), argnums=0)))

    tr.complementarity = (
        [(p * NR + R_HV, off + p * NV + I_BETA) for p in range(npts)]
        + [(p * NR + R_HL, off + p * NV + I_GAMMA) for p in range(npts)]
        + cross_pairs
    )
    return tr


# -- the independent check ---------------------------------------------------


def oracle_state(drum: Drum, n, t_k) -> Dict[str, object]:
    """Gate 1's oracle flash of the drum contents: regime, ``beta``, vapor ``y``."""
    n = np.asarray(n, dtype=float)
    if drum.k_values is not None:
        return k_value_flash(drum, n / n.sum(), t_k)
    res = flash(float(t_k), drum.pressure_pa, drum.mixture, z=n / n.sum())
    y = np.asarray(res.y, dtype=float)
    beta = float(res.beta) if res.regime in ("two_phase", "vapor") else 0.0
    return {"regime": res.regime, "beta": beta, "y": y / y.sum(), "result": res}


def k_value_flash(drum: Drum, z, t_k) -> Dict[str, object]:
    """The reduced model's flash: Rachford-Rice with ``K_i(T)``, in `oracle_state`'s form.

    ``result.x`` and ``result.y`` follow the MPCC's convention: in a
    single-phase regime the absent phase is the trial phase, ``K z`` or
    ``z / K``, not normalized.
    """
    from types import SimpleNamespace

    from scipy.optimize import brentq

    z = np.asarray(z, dtype=float)
    k = np.exp(np.asarray(drum.ln_k(float(t_k))))
    if k @ z <= 1.0:
        regime, beta, x, y = "liquid", 0.0, z, k * z
    elif (z / k).sum() <= 1.0:
        regime, beta, x, y = "vapor", 1.0, z / k, z
    else:
        rr = lambda b: np.sum(z * (k - 1.0) / (1.0 + b * (k - 1.0)))  # noqa: E731
        beta = brentq(rr, 0.0, 1.0, xtol=1e-15, rtol=1e-15)
        regime = "two_phase"
        x = z / (1.0 + beta * (k - 1.0))
        y = k * x
    res = SimpleNamespace(regime=regime, beta=beta, x=x, y=y)
    return {"regime": regime, "beta": beta, "y": y / y.sum(), "result": res}


def _edges(drum: Drum, n_elements: int, lengths=None) -> np.ndarray:
    if lengths is None:
        lengths = np.full(n_elements, drum.t_final_h / n_elements)
    return np.concatenate([[0.0], np.cumsum(np.asarray(lengths, dtype=float))])


def temperature_profile(drum: Drum, u: Sequence[float], lengths=None):
    """``T(t)`` for a piecewise-constant rate ``u`` (uniform elements by default)."""
    u = np.asarray(u, dtype=float)
    edges = _edges(drum, len(u), lengths)
    knots = drum.t0_k + np.concatenate([[0.0], np.cumsum(u * np.diff(edges))])

    def temp(t):
        k = int(np.clip(np.searchsorted(edges, t, side="right") - 1, 0, len(u) - 1))
        return knots[k] + u[k] * (t - edges[k])

    return temp


def simulate(
    drum: Drum,
    u: Sequence[float],
    t_eval=None,
    rtol: float = 1e-10,
    energy: bool = False,
    lengths=None,
):
    """Integrate the drum under ``u`` with the oracle flash; no complementarity anywhere.

    Returns ``(t, N, temp)``: the integrator's times, the holdups there, and
    the ``T(t)`` callable. With ``energy=True`` a fourth array is returned,
    the enthalpy vented up to each time, ``integral h_V F dt`` [J], integrated
    alongside the holdups. Each element is integrated separately so the kinks
    in ``T(t)`` are mesh points of the integrator, not something it has to
    find. ``lengths`` gives the elements' lengths (uniform by default).
    """
    from scipy.integrate import solve_ivp

    if energy:
        _require_peng_robinson(drum, "simulate(energy=True)")
    temp = temperature_profile(drum, u, lengths)
    edges = _edges(drum, len(u), lengths)

    def f(t, state):
        n = state[:2]
        st = oracle_state(drum, n, temp(t))
        dn = drum.rhs(n, st["beta"], st["y"])
        if not energy:
            return dn
        flow = drum.k_vent * n.sum() * st["beta"]
        h_v = phase_enthalpy(st["y"], temp(t), drum, vapor=True) if flow > 0 else 0.0
        return np.concatenate([dn, [flow * h_v]])

    state = np.asarray(drum.n0, dtype=float)
    if energy:
        state = np.concatenate([state, [0.0]])
    ts, ns = [0.0], [state.copy()]
    for k in range(len(u)):
        grid = None
        if t_eval is not None:
            grid = [t for t in t_eval if edges[k] < t <= edges[k + 1]]
        sol = solve_ivp(
            f, (edges[k], edges[k + 1]), state, method="LSODA", rtol=rtol, atol=1e-12,
            t_eval=grid if grid else None,
        )  # fmt: skip
        if not sol.success:
            raise RuntimeError(f"forward simulation failed in element {k}: {sol.message}")
        if grid is None:
            ts.extend(sol.t[1:])
            ns.extend(sol.y.T[1:])
        elif grid:
            ts.extend(sol.t)
            ns.extend(sol.y.T)
        # An element holding none of the requested times contributes nothing.
        state = sol.y[:, -1]
    ts, ns = np.array(ts), np.array(ns)
    if energy:
        return ts, ns[:, :2], temp, ns[:, 2]
    return ts, ns, temp


def initial_guess(tr: Transcription, u: Sequence[float], lengths=None) -> np.ndarray:
    """A start under rate ``u``: the oracle flash at every point, flash variables included.

    The states are marched point to point with explicit Euler, one oracle
    flash per collocation point. That is a crude integrator, but it puts
    every point on the right side of the bubble point with consistent
    ``x``, ``y`` and ``beta``, which is what the start is for, at a cost of
    ``3 * n_elements`` flashes rather than an integration. ``lengths`` are
    the element lengths to start from (`Transcription.nominal_lengths` by
    default).
    """
    drum = tr.drum
    u = np.asarray(u, dtype=float)
    lengths = tr.nominal_lengths() if lengths is None else np.asarray(lengths, float)
    temp = temperature_profile(drum, u, lengths)
    v = np.zeros(tr.n)
    v[: tr.n_elements] = u
    v[tr.n_elements : 2 * tr.n_elements] = lengths
    pts = v[tr.point_offset : tr.point_offset + tr.n_points * NV].reshape(-1, NV)
    n = np.asarray(drum.n0, dtype=float)
    t_prev = 0.0
    st = oracle_state(drum, n, temp(0.0))
    for p, t in enumerate(tr.times(v)):
        n = np.maximum(n + (t - t_prev) * drum.rhs(n, st["beta"], st["y"]), 1e-6)
        t_prev = t
        st = oracle_state(drum, n, temp(t))
        res = st["result"]
        # The oracle's x and y are exactly the MPCC's variables, the trial
        # phase scaled by its sum Y in a single-phase regime.
        beta = float(np.clip(st["beta"], 1e-8, 1 - 1e-8))
        x, y = np.asarray(res.x, float), np.asarray(res.y, float)
        pts[p] = [n[0], n[1], temp(t), beta, x[0], x[1], y[0], y[1], 1.0 - beta]
    _fill_sigma(tr, v)
    return v


def _fill_sigma(tr: Transcription, v) -> None:
    """Set the cross-complementarity variables consistent with the points."""
    if not tr.switch_aligned:
        return
    pts = tr.points(v)
    for k, group in enumerate(tr.cross_groups):
        members = [3 * e + i for e, i in group]
        v[tr.sigma_index(k, True)] = pts[members, I_BETA].sum()
        v[tr.sigma_index(k, False)] = pts[members, I_GAMMA].sum()


def interpolate(tr_from: Transcription, v, tr_to: Transcription, lengths=None) -> np.ndarray:
    """Carry a solution onto another mesh: a warm start for refinement or alignment.

    Point variables are interpolated linearly in time (held constant before
    the first point); the rate ``u`` is read at each new element's midpoint.
    ``lengths`` are the new mesh's element lengths (its nominal ones by
    default).
    """
    src_t = np.concatenate([[0.0], tr_from.times(v)])
    src = tr_from.points(v)
    first = src[0].copy()
    first[[I_N0, I_N1, I_T]] = (*tr_from.drum.n0, tr_from.drum.t0_k)
    src = np.vstack([first, src])
    out = np.zeros(tr_to.n)
    lengths = tr_to.nominal_lengths() if lengths is None else np.asarray(lengths, float)
    out[tr_to.n_elements : 2 * tr_to.n_elements] = lengths
    new_edges = np.concatenate([[0.0], np.cumsum(lengths)])
    mids = 0.5 * (new_edges[:-1] + new_edges[1:])
    old_edges = tr_from.edges(v)
    k_from = np.clip(np.searchsorted(old_edges, mids, side="right") - 1, 0, tr_from.n_elements - 1)
    out[: tr_to.n_elements] = np.asarray(v[: tr_from.n_elements])[k_from]
    start = tr_to.point_offset
    dst = out[start : start + tr_to.n_points * NV].reshape(-1, NV)
    for j in range(NV):
        dst[:, j] = np.interp(tr_to.times(out), src_t, src[:, j])
    _fill_sigma(tr_to, out)
    return out


# -- the heater duty -----------------------------------------------------------
#
# The model has no energy balance: T(t) is the control. The duty that realizes
# a T(t) follows from it afterwards. At constant pressure the drum's open-system
# balance is
#
#     dH/dt = Q - h_V F,        H = N [(1 - beta) h_L(x) + beta h_V(y)],
#
# with F = k_vent N beta the vent flow. H is Peng-Robinson: ideal-gas
# enthalpy plus the residual enthalpy -R T^2 sum_i w_i d(ln phi_i)/dT, from
# the same fugacity routine the flash uses, so the duty is consistent with the
# phase equilibrium it is computed along.

#: Ideal-gas heat capacity ``Cp = A + B T + C T^2 + D T^3`` [J mol^-1 K^-1],
#: rows ethane and n-butane. Reid, Prausnitz and Poling, *The Properties of
#: Gases and Liquids*, 4th ed. (1987), Appendix A. At 298.15 K these give
#: 52.6 and 98.3 J/mol/K.
CP_IDEAL_GAS = np.array(
    [
        [5.409, 1.781e-1, -6.938e-5, 8.713e-9],
        [9.487, 3.313e-1, -1.108e-4, -2.822e-9],
    ]
)
#: Enthalpy reference: each pure component as an ideal gas at 298.15 K.
#: Components are conserved, so the reference cancels from every balance.
T_REF_K = 298.15


def ideal_gas_enthalpy(t_k):
    """Pure-component ideal-gas enthalpies relative to ``T_REF_K`` [J/mol]."""
    a, b, c, d = (jnp.asarray(col) for col in CP_IDEAL_GAS.T)

    def integral(t):
        return a * t + b * t**2 / 2 + c * t**3 / 3 + d * t**4 / 4

    return integral(t_k) - integral(T_REF_K)


def _require_peng_robinson(drum: Drum, what: str) -> None:
    """Refuse the energy side on a reduced drum: its enthalpy is Peng-Robinson only.

    A K-value drum has no enthalpy model of its own, and Peng-Robinson
    enthalpies at its compositions would give plausible numbers that mean
    nothing.
    """
    if drum.k_values is not None:
        raise ValueError(
            f"{what} needs the Peng-Robinson drum; a reduced Drum(k_values=...) has no enthalpy"
        )


def _phase_enthalpy(w, t_k, pressure_pa, mixture, vapor: bool):
    wn = w / jnp.sum(w)
    dlnphi_dt = jax.jacfwd(
        lambda t: log_fugacity_coefficients(wn, t, pressure_pa, mixture, largest=vapor)
    )(t_k)
    h_res = -R * t_k**2 * jnp.dot(wn, dlnphi_dt)
    return jnp.dot(wn, ideal_gas_enthalpy(t_k)) + h_res


def phase_enthalpy(w, t_k, drum: Drum, vapor: bool) -> float:
    """Molar enthalpy [J/mol] of a phase of composition ``w`` (normalized here)."""
    _require_peng_robinson(drum, "phase_enthalpy")
    return float(
        _phase_enthalpy(
            jnp.asarray(w, dtype=float), t_k, drum.pressure_pa, drum.mixture, vapor
        )
    )


def _holdup_enthalpy(w, drum: Drum):
    """``H`` [J] of one collocation point vector ``w``."""
    n = w[I_N0] + w[I_N1]
    t = w[I_T]
    beta = w[I_BETA]
    h_l = _phase_enthalpy(w[I_X0 : I_X1 + 1], t, drum.pressure_pa, drum.mixture, False)
    h_v = _phase_enthalpy(w[I_Y0 : I_Y1 + 1], t, drum.pressure_pa, drum.mixture, True)
    return n * ((1.0 - beta) * h_l + beta * h_v)


#: ``beta`` (or ``gamma``) at or below this is a phase that is absent.
ABSENT = 1e-7


def point_rates(
    w,
    u: float,
    drum: Drum,
    vapor_present: Optional[bool] = None,
    liquid_present: Optional[bool] = None,
) -> np.ndarray:
    """``dw/dt`` at one point on the continuous trajectory through it.

    The states move by the model. The flash variables follow from the flash
    rows held at ``(N, T)``: balance, isofugacity, the link, and from each
    pair whichever side is active -- ``1 - Sy = 0`` with vapor present,
    ``beta = 0`` without it, and the same for the liquid. That system is
    differentiated implicitly. It is square but for the balance rows' sum,
    which repeats ``Sx = Sy = 1`` in two-phase, so it is solved in least
    squares; it is consistent, and the residual is checked.

    Which side is active is read from ``beta`` and ``gamma`` unless given.
    At a switch point both sides are active and the rate is one-sided; the
    caller then says which side it wants (`duty` takes the side of the
    element the point closes).
    """
    w = np.asarray(w, dtype=float)
    jac = np.asarray(jax.jacfwd(lambda q: _point_residual(q, 1.0, drum))(jnp.asarray(w)))
    rows = jac[3:].copy()  # balance(2), isofug(2), H_vapor, H_liquid, link
    if vapor_present is None:
        vapor_present = w[I_BETA] > ABSENT
    if liquid_present is None:
        liquid_present = w[I_GAMMA] > ABSENT
    if not vapor_present:
        rows[R_HV - 3] = np.eye(NV)[I_BETA]
    if not liquid_present:
        rows[R_HL - 3] = np.eye(NV)[I_GAMMA]
    n = w[[I_N0, I_N1]]
    dp = np.concatenate([drum.rhs(n, w[I_BETA], w[[I_Y0, I_Y1]]), [u]])
    alg = slice(I_BETA, NV)
    rhs = -rows[:, :I_BETA] @ dp
    da, *_ = np.linalg.lstsq(rows[:, alg], rhs, rcond=None)
    if np.linalg.norm(rows[:, alg] @ da - rhs) > 1e-8 * (1.0 + np.linalg.norm(rhs)):
        raise RuntimeError("flash rows are inconsistent at this point")
    return np.concatenate([dp, da])


def duty(tr: Transcription, v) -> Dict[str, np.ndarray]:
    """Heater duty at every collocation point of a solution.

    Returns times [h], ``H`` [J], ``dH/dt`` and ``h_V F`` [J/h], and the duty
    ``Q = dH/dt + h_V F`` both in J/h and in W (per mol of initial charge).
    """
    drum = tr.drum
    _require_peng_robinson(drum, "duty")
    pts = tr.points(v)
    u = np.repeat(np.asarray(v[: tr.n_elements], dtype=float), 3)
    grad_h = jax.jit(jax.grad(lambda w: _holdup_enthalpy(w, drum)))
    enth = jax.jit(lambda w: _holdup_enthalpy(w, drum))
    hv = jax.jit(
        lambda y, t: _phase_enthalpy(y, t, drum.pressure_pa, drum.mixture, True)
    )
    big_h, dhdt, vented = (np.zeros(len(pts)) for _ in range(3))
    # On a switch-aligned mesh an element is one regime throughout, and the
    # point that closes it -- biactive at a switch -- takes that regime's
    # one-sided rate. On a uniform mesh each point is read on its own.
    vapor_el = (pts[:, I_BETA] > ABSENT).reshape(-1, 3).any(axis=1)
    liquid_el = (pts[:, I_GAMMA] > ABSENT).reshape(-1, 3).any(axis=1)
    for p, w in enumerate(pts):
        wj = jnp.asarray(w)
        big_h[p] = float(enth(wj))
        sides = (vapor_el[p // 3], liquid_el[p // 3]) if tr.switch_aligned else (None, None)
        rates = point_rates(w, u[p], drum, *sides)
        dhdt[p] = float(np.dot(np.asarray(grad_h(wj)), rates))
        flow = drum.k_vent * (w[I_N0] + w[I_N1]) * w[I_BETA]
        if w[I_BETA] > ABSENT:
            vented[p] = flow * float(hv(wj[I_Y0 : I_Y1 + 1], wj[I_T]))
    q = dhdt + vented
    return {
        "t": tr.times(v),
        "H": big_h,
        "dH_dt": dhdt,
        "vented": vented,
        "Q": q,
        "Q_W": q / 3600.0,
    }


def initial_enthalpy(drum: Drum) -> float:
    """``H(0)`` [J]: the subcooled feed, all liquid."""
    n0 = np.asarray(drum.n0, dtype=float)
    return n0.sum() * phase_enthalpy(n0, drum.t0_k, drum, vapor=False)


def radau_weights() -> np.ndarray:
    """Radau IIA quadrature weights on ``(0, 1]``, exact for degree 4."""
    vand = np.vander(RADAU3, 3, increasing=True)
    return np.linalg.solve(vand.T, 1.0 / np.arange(1, 4))


def energy_balance(tr: Transcription, v, q: Optional[Dict] = None) -> Dict[str, object]:
    """Close the energy balance element by element on a solution.

    The heat in, by quadrature of the pointwise duty, against the enthalpy
    change plus the enthalpy vented. Both sides use the same quadrature for
    the vent term, so the residual measures one thing: how well the
    quadrature of the chain-rule ``dH/dt`` reproduces the change in ``H``
    between element ends. That is where a switch inside an element shows.
    """
    q = duty(tr, v) if q is None else q
    ne, h = tr.n_elements, tr.lengths(v)
    b = radau_weights()
    h_ends = np.concatenate([[initial_enthalpy(tr.drum)], q["H"][2::3]])
    heat_in = h * (q["Q"].reshape(ne, 3) @ b)
    vented = h * (q["vented"].reshape(ne, 3) @ b)
    residual = heat_in - (np.diff(h_ends) + vented)
    return {
        "heat_in": heat_in,
        "vented": vented,
        "dH": np.diff(h_ends),
        "residual": residual,
        "total_heat_in": float(heat_in.sum()),
        "total_vented": float(vented.sum()),
        "total_dH": float(h_ends[-1] - h_ends[0]),
        "total_residual": float(residual.sum()),
    }


def _oracle_enthalpy(drum: Drum, n, t_k) -> float:
    st = oracle_state(drum, n, t_k)
    res = st["result"]
    if st["beta"] > 0:
        h = (1.0 - st["beta"]) * phase_enthalpy(res.x, t_k, drum, False)
        h += st["beta"] * phase_enthalpy(res.y, t_k, drum, True)
    else:
        h = phase_enthalpy(n, t_k, drum, vapor=False)
    return float(np.sum(n)) * h


def oracle_energy(
    drum: Drum, u: Sequence[float], rtol: float = 1e-8, lengths=None
) -> Dict[str, np.ndarray]:
    """Cumulative heat in at every element end, from the oracle simulation alone.

    ``H(t_k) - H(0) + integral_0^t_k h_V F dt`` with the holdups, phase split
    and enthalpies all from the oracle flash along SciPy's trajectory: no
    collocation, no complementarity, no duty profile.
    """
    _require_peng_robinson(drum, "oracle_energy")
    u = np.asarray(u, dtype=float)
    ends = _edges(drum, len(u), lengths)[1:]
    ts, ns, temp, e_vent = simulate(
        drum, u, t_eval=ends, rtol=rtol, energy=True, lengths=lengths
    )
    h0 = initial_enthalpy(drum)
    big_h = np.array([_oracle_enthalpy(drum, n, temp(t)) for t, n in zip(ts[1:], ns[1:])])
    return {
        "t": ts[1:],
        "N": ns[1:],
        "dH": big_h - h0,
        "vented": e_vent[1:],
        "heat_in": big_h - h0 + e_vent[1:],
    }


def cumulative_heat(tr: Transcription, v, q: Optional[Dict] = None) -> np.ndarray:
    """The MPCC's cumulative heat in at element ends, ``H(t_k) - H(0) + vented``."""
    eb = energy_balance(tr, v, q)
    return np.cumsum(eb["dH"] + eb["vented"])


def switch_times(tr: Transcription, v) -> List[float]:
    """Element boundaries where vapor appears or disappears, on a switch-aligned mesh.

    An element is vapor-bearing when its points have ``beta > ABSENT``. On a
    switch-aligned solution each element is one or the other throughout, so
    the switches are exactly the boundaries between elements of different
    kind. A uniform mesh has no such boundaries -- its switches fall inside
    elements -- so it is refused; `report`'s ``switches_at_points`` brackets
    them there.
    """
    if not tr.switch_aligned:
        raise ValueError("switch_times needs a switch-aligned mesh (transcribe(..., stages=...))")
    vapor = (tr.points(v)[:, I_BETA] > ABSENT).reshape(-1, 3).any(axis=1)
    edges = tr.edges(v)
    return [float(edges[k]) for k in range(1, tr.n_elements) if vapor[k] != vapor[k - 1]]


def report(tr: Transcription, v) -> Dict[str, object]:
    """Read a solution back: trajectories, regimes, switch times, final state."""
    pts = tr.points(v)
    t = tr.times(v)
    sy = pts[:, I_Y0] + pts[:, I_Y1]
    beta = pts[:, I_BETA]
    vapor = beta > ABSENT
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
        "lengths": tr.lengths(v),
        "edges": tr.edges(v),
        "switches_at_points": switches,
        "butane_lost": tr.drum.n0[1] - float(nf[1]),
        "final_ethane_fraction": float(nf[0] / nf.sum()),
        "final_stability_slack": float(1.0 - sy[-1]),
    }


__all__ = [
    "ABSENT",
    "CP_IDEAL_GAS",
    "T_REF_K",
    "duty",
    "cumulative_heat",
    "energy_balance",
    "ideal_gas_enthalpy",
    "initial_enthalpy",
    "oracle_energy",
    "phase_enthalpy",
    "point_rates",
    "radau_weights",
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
    "switch_times",
    "simulate",
    "temperature_profile",
    "transcribe",
]
